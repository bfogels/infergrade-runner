"""Experimental offline document-chat model comparison (infergrade.file_choice).

All fixtures are SYNTHETIC (invented values, "synthetic": true). No model, runtime, network or subprocess.
"""

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import ast
import copy
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import tempfile
import unittest

from infergrade import file_choice as fc

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "file_choice"
FILE_WORD = re.compile(r"\bfiles?\b", re.IGNORECASE)


def fixture(name):
    return json.loads((FIXTURES / name).read_text())


def file_words(text, allowed=("session JSON file", "session file")):
    """'file' wording a person sees, other than for the session JSON itself."""
    text = " ".join(text.split())
    for phrase in allowed:
        text = text.replace(phrase, "")
    return FILE_WORD.findall(text)


class Cli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def run_cli(self, data=None, raw=None, json_mode=False):
        path = os.path.join(self.tmp.name, "session.json")
        with open(path, "wb") as handle:
            handle.write(raw if raw is not None else json.dumps(data).encode())
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = fc.main([path] + (["--json"] if json_mode else []))
        return code, out.getvalue(), err.getvalue()

    def result(self, data):
        code, out, err = self.run_cli(data, json_mode=True)
        self.assertEqual((code, err), (0, ""))
        return json.loads(out)

    def text(self, data):
        code, out, err = self.run_cli(data)
        self.assertEqual((code, err), (0, ""))
        return out


class ReaderExamples(Cli):
    """The five reader acceptance examples from the interactive roadmap."""

    def test_split_trade_off(self):
        out = self.text(fixture("split.json"))
        self.assertIn("Model A (Example 4B Q4_K_M) starts 1.0 s sooner. Model B (Example 4B Q8_0) responds 0.3 s sooner on "
                      "follow-ups. Which matters more depends on how you work.", out)
        self.assertIn("First question   1.20 (1.19-1.21)", out)

    def test_sooner_for_both(self):
        self.assertIn("Model A (Example 4B Q4_K_M) responded sooner for both questions on this machine in these tests. "
                      "Median paired savings: 1.0 s on the first question, 0.3 s on follow-ups.",
                      self.text(fixture("sooner_both.json")))

    def test_deferred_keeps_the_standalone_result(self):
        out = self.text(fixture("deferred.json"))
        self.assertIn("Model A (Example 4B Q4_K_M) has a result. Model B (Example 4B Q8_0) has no result (memory pressure). "
                      "No comparison yet.", out)
        self.assertIn("Next: Retry Model B (Example 4B Q8_0) after memory pressure subsides.", out)
        self.assertIn("First question   1.20 (1.19-1.21)", out)
        self.assertEqual(self.result(fixture("deferred.json"))["verdict"], "no_comparison")

    def test_other_runtime_is_not_compared(self):
        out = self.text(fixture("runtime_mismatch.json"))
        self.assertIn("Next: Match the runtime before comparing models.", out)
        self.assertIn("Differs     runtime: Model A llama.cpp b10069, Model B llama.cpp b9050", out)
        self.assertIn("1.20 (1.19-1.21)", out)  # each file's waits are still shown
        self.assertNotIn("sooner", out.split("Result:")[1].split("\n")[0])

    def test_reversed_follow_up_block_withholds_the_overall_verdict(self):
        out = self.text(fixture("inconsistent_follow_up.json"))
        self.assertIn("No overall speed verdict: follow-up inconsistent.", out)
        self.assertIn("Follow-up: Model A sooner in 2, Model B sooner in 1 of 3 matched blocks", out)
        self.assertIn("First question: Model A sooner in 3, Model B sooner in 0 of 3", out)

    def test_every_output_is_labelled_and_says_quality_is_unknown(self):
        for name in sorted(p.name for p in FIXTURES.glob("*.json")):
            with self.subTest(name):
                out = self.text(fixture(name))
                self.assertIn("SYNTHETIC FIXTURE: invented values, not a measurement.", out)
                self.assertIn("Answer quality unknown", out)
                self.assertIn("Not independently verified.", out)
                self.assertEqual(sum(line.startswith("Next: ") for line in out.splitlines()), 1)
                self.assertTrue(fixture(name)["synthetic"])
                self.assertEqual(self.result(fixture(name))["quality"], "unknown")
        real = dict(fixture("split.json"), synthetic=False)
        self.assertNotIn("SYNTHETIC", self.text(real))


def swap_roles(data):
    data = copy.deepcopy(data)
    flip = {"A": "B", "B": "A"}
    for f in data["files"]:
        f["role"] = flip[f["role"]]
    data["files"].reverse()
    for b in data["blocks"]:
        b["order"] = [flip[r] for r in b["order"]]
        for w in b["waits"]:
            w["file"] = flip[w["file"]]
    return data


class OrderAndIdentity(Cli):
    def test_swapped_roles_keep_each_physical_files_advantage(self):
        for name in ("split.json", "sooner_both.json"):
            with self.subTest(name):
                original, swapped = self.result(fixture(name)), self.result(swap_roles(fixture(name)))
                for step in ("first_question", "follow_up"):
                    self.assertEqual(original["comparison"][step]["faster_sha256"], swapped["comparison"][step]["faster_sha256"])
                    self.assertNotEqual(original["comparison"][step]["faster"], swapped["comparison"][step]["faster"])
                self.assertEqual(original["verdict"], swapped["verdict"])
        out = self.text(swap_roles(fixture("split.json")))
        self.assertIn("Model B (Example 4B Q4_K_M) starts 1.0 s sooner. Model A (Example 4B Q8_0) responds 0.3 s sooner", out)

    def test_one_order_only_withholds(self):
        data = fixture("sooner_both.json")
        for b in data["blocks"]:
            b["order"] = ["A", "B"]
        result = self.result(data)
        self.assertEqual(result["verdict"], "withheld")
        self.assertEqual(result["comparison"]["follow_up"]["status"], "one_order_only")
        self.assertEqual(result["next_action"], "Run a matched block with the models in the opposite order for the first question.")

    def test_too_few_matched_blocks(self):
        data = fixture("sooner_both.json")
        data["blocks"] = data["blocks"][:2]
        result = self.result(data)
        self.assertEqual(result["comparison"]["first_question"]["status"], "too_few_blocks")
        self.assertEqual(result["comparison"]["follow_up"]["status"], "too_few_blocks")
        self.assertEqual(result["verdict"], "withheld")
        self.assertEqual(result["next_action"], "Run 1 more matched block with both models for the first question.")

    def test_missing_first_question_is_supported(self):
        data = fixture("sooner_both.json")
        for b in data["blocks"]:
            b["waits"] = [w for w in b["waits"] if w["step"] != "first_question"]
        result = self.result(data)
        self.assertEqual(result["verdict"], "one_step_only")
        self.assertEqual(result["comparison"]["first_question"]["status"], "not_measured")
        self.assertIn("responded sooner on the follow-up in these tests. The first-question wait was not measured.",
                      self.text(data))

    def test_one_file_reuse_is_separate_from_the_first_question(self):
        out = self.text(fixture("one_file_reuse.json"))
        self.assertIn("Model A reusing the unchanged document: follow-up 0.17 s vs 2.79 s fresh (reuse sooner in 5 of 5 blocks).", out)
        self.assertIn("First question   Not measured", out)
        self.assertIn("Next: To compare models, measure Model A and Model B in one session, alternating their order "
                      "across matched blocks.", out)

    def test_condition_mismatches_and_disclosed_template(self):
        for key, value in (("context_tokens", 8192), ("machine", "M2 Max 32 GiB"), ("workload", "other-chat"),
                           ("generation", "sampled-64"), ("backend", "cpu")):
            with self.subTest(key):
                data = fixture("sooner_both.json")
                data["files"][1]["conditions"][key] = value
                result = self.result(data)
                self.assertEqual((result["verdict"], result["condition_differences"]), ("not_comparable", [key]))
                self.assertNotIn("comparison", result)
        data = fixture("sooner_both.json")
        data["files"][0]["conditions"]["template"] = "chatml-v1"
        result = self.result(data)
        self.assertEqual((result["verdict"], result["disclosed_differences"]), ("sooner_for_both", ["template"]))
        self.assertIn("Note        template differs between the models (disclosed, not matched).", self.text(data))


    def test_deferred_file_with_a_declared_difference_keeps_its_retry(self):
        data = fixture("deferred.json")
        data["files"][1]["conditions"]["runtime"] = "llama.cpp b9050"
        result, out = self.result(data), self.text(data)
        self.assertEqual((result["verdict"], result["condition_differences"]), ("no_comparison", ["runtime"]))
        self.assertIn("Model B (Example 4B Q8_0) has no result (memory pressure). No comparison yet. The declared runtime "
                      "also differs between the models.", out)
        self.assertIn("Next: Retry Model B (Example 4B Q8_0) after memory pressure subsides, with the runtime matched "
                      "between the models.", out)
        self.assertIn("Differs     runtime: Model A llama.cpp b10069, Model B llama.cpp b9050", out)
        self.assertIn("First question   1.20 (1.19-1.21)", out)
        self.assertNotIn("ran under", out)
        data["files"][1].update(status="failed", reason="load_failed")
        self.assertEqual(self.result(data)["next_action"], "Rerun Model B (Example 4B Q8_0), with the runtime matched "
                                                           "between the models; it did not complete (load failed).")


def build(a, b, blocks=4):
    """SYNTHETIC session: (first_question, follow_up) waits per file, order alternating AB, BA, AB, ..."""
    data = fixture("sooner_both.json")
    data["blocks"] = []
    for i in range(1, blocks + 1):
        order = ["A", "B"] if i % 2 else ["B", "A"]
        data["blocks"].append({"block": i, "order": order, "waits": [
            {"file": r, "step": s, "first_visible_s": v}
            for r in order for s, v in zip(("first_question", "follow_up"), {"A": a, "B": b}[r])]})
    return data


def withhold(data, block, role, step, why="timeout"):
    for w in data["blocks"][block - 1]["waits"]:
        if (w["file"], w["step"]) == (role, step):
            del w["first_visible_s"]
            w["withheld"] = why
    return data


def drop(data, block, role, step):
    data["blocks"][block - 1]["waits"] = [w for w in data["blocks"][block - 1]["waits"]
                                          if (w["file"], w["step"]) != (role, step)]
    return data


def drop_step(data, step):
    for b in data["blocks"]:
        b["waits"] = [w for w in b["waits"] if w["step"] != step]
    return data


def result_line(out):
    return out.split("Result: ")[1].split("\n")[0]


class Withholding(Cli):
    """V1 F1: an attempted step with a withheld or absent wait is never compared on the remaining blocks."""

    def test_a_timeout_never_promotes_either_file(self):
        for role, label in (("A", "Model A (Example 4B Q4_K_M)"), ("B", "Model B (Example 4B Q8_0)")):  # faster, then slower
            with self.subTest(role):
                data = withhold(build((1.2, 0.1), (2.2, 0.4)), 4, role, "follow_up")
                result, out = self.result(data), self.text(data)
                follow = result["comparison"]["follow_up"]
                self.assertEqual((result["verdict"], follow["status"]), ("withheld", "incomplete"))
                self.assertNotIn("faster", follow)
                self.assertEqual(follow["affected"], [{"file": role, "step": "follow_up", "withheld": {"timeout": 1},
                                                       "missing": 0}])
                self.assertEqual(result_line(out), "Observed waits are shown. No overall speed verdict: follow-up "
                                 "incomplete. %s had 1 of 4 follow-up waits withheld (timeout)." % label)
                self.assertIn("Follow-up: not compared. Valid waits: Model A %d, Model B %d of 4 blocks." % (
                    (3, 4) if role == "A" else (4, 3)), out)
                self.assertNotIn("Follow-up: Model A sooner", out)
                self.assertEqual(result["next_action"], "Repeat the session with both models; comparing the follow-up "
                                                        "needs a valid wait from each model in every block.")
                kept = result["files"][role]["steps"]["follow_up"]
                self.assertEqual((kept["stats"]["n"], kept["withheld"]), (3, {"timeout": 1}))  # standalone values kept

    def test_withheld_on_both_steps_in_later_blocks(self):
        data = build((1.2, 0.1), (2.2, 0.4), blocks=6)
        for block in (4, 5, 6):
            withhold(withhold(data, block, "A", "first_question"), block, "A", "follow_up")
        result = self.result(data)
        self.assertEqual(result["verdict"], "withheld")
        self.assertEqual({c["status"] for c in result["comparison"].values()}, {"incomplete"})
        self.assertIn("No overall speed verdict: first question incomplete, follow-up incomplete. Model A (Example 4B Q4_K_M) "
                      "had 3 of 6 first-question waits withheld (timeout). Model A (Example 4B Q4_K_M) had 3 of 6 follow-up "
                      "waits withheld (timeout).", result["statement"])

    def test_every_wait_withheld_is_not_reported_as_not_measured(self):
        data = build((1.2, 0.1), (2.2, 0.4))
        for block in (1, 2, 3, 4):
            withhold(data, block, "A", "follow_up", "no_visible_text" if block == 2 else "timeout")
        result = self.result(data)
        self.assertEqual((result["verdict"], result["comparison"]["follow_up"]["status"]), ("withheld", "incomplete"))
        self.assertIn("had 4 of 4 follow-up waits withheld (1 no visible text, 3 timeout).", result["statement"])
        self.assertNotIn("not measured", result["statement"])

    def test_a_missing_file_or_block_withholds(self):
        data = build((1.2, 0.1), (2.2, 0.4))
        for block in (1, 2, 3, 4):
            drop(data, block, "B", "follow_up")
        result = self.result(data)
        self.assertEqual(result["comparison"]["follow_up"]["status"], "incomplete")
        self.assertIn("Model B (Example 4B Q8_0) has no follow-up wait in 4 of 4 blocks.", result["statement"])
        data = drop(drop(build((1.2, 0.1), (2.2, 0.4)), 4, "A", "first_question"), 4, "B", "first_question")
        result = self.result(data)
        self.assertEqual((result["verdict"], result["comparison"]["first_question"]["status"]), ("withheld", "incomplete"))
        self.assertIn("Model A (Example 4B Q4_K_M) has no first-question wait in 1 of 4 blocks. Model B (Example 4B Q8_0) has no "
                      "first-question wait in 1 of 4 blocks.", result["statement"])

    def test_swapped_roles_name_the_same_physical_file(self):
        data = withhold(build((1.2, 0.1), (2.2, 0.4)), 4, "A", "follow_up")
        result = self.result(swap_roles(data))
        self.assertIn("Model B (Example 4B Q4_K_M) had 1 of 4 follow-up waits withheld (timeout).", result["statement"])

    def test_one_file_reuse_is_withheld_when_a_wait_is_withheld_or_absent(self):
        data = fixture("one_file_reuse.json")
        withhold(data, 5, "A", "follow_up_fresh")
        drop(data, 4, "A", "follow_up")
        result, out = self.result(data), self.text(data)
        self.assertEqual(result["files"]["A"]["reuse_vs_fresh"]["status"], "incomplete")
        self.assertIn("Model A reuse vs fresh follow-up: not compared. Model A has no follow-up wait in 1 of 5 blocks. "
                      "Model A had 1 of 5 fresh follow-up waits withheld (timeout).", out)
        self.assertNotIn("reuse sooner in", out)
        complete = self.result(fixture("one_file_reuse.json"))["files"]["A"]["reuse_vs_fresh"]
        self.assertEqual((complete["status"], complete["reuse_sooner"], complete["blocks"]), ("compared", 5, 5))

    def test_columns_never_run_together(self):
        out = self.text(withhold(build((1.2, 0.1), (2.2, 0.4)), 4, "A", "follow_up"))
        self.assertIn("  Follow-up        0.10 (0.10-0.10) +1 withheld   0.40 (0.40-0.40)", out)
        table = out.split("over valid blocks:\n")[1].split("\n\n")[0].splitlines()
        column = table[0].index("Model B")
        self.assertTrue(all(line[column - 3:column] == "   " and line[column] != " " for line in table))
        for name in sorted(p.name for p in FIXTURES.glob("*.json")):
            with self.subTest(name):
                self.assertNotRegex(self.text(fixture(name)), r"(?m)withheld\d|\)\d|\S +$")


class DisplayThreshold(Cli):
    """V1 F2: provisional display threshold, max(0.1 s, 10% of the slower file's median), fixed before real data."""

    def test_tiny_consistent_gaps_confer_no_direction_and_no_equivalence(self):
        for a, b in (((1.2, 0.1), (1.203, 0.103)), ((1.2, 0.103), (1.203, 0.1))):  # same way, then the 0.00 s split
            with self.subTest(a=a, b=b):
                data = build(a, b)
                result, out = self.result(data), self.text(data)
                self.assertEqual(result["verdict"], "below_display_threshold")
                for step in ("first_question", "follow_up"):
                    self.assertEqual(result["comparison"][step]["status"], "below_display_threshold")
                    self.assertNotIn("faster_sha256", result["comparison"][step])
                self.assertEqual(result_line(out), "Too close to call: the median difference was below the display "
                                 "threshold (first question 0.003 s, follow-up 0.003 s). This does not show that "
                                 "Model A and Model B are equally fast.")
                self.assertIn("First question: median difference 0.003 s over 4 matched blocks (orders AB, BA), below "
                              "the 0.120 s display threshold. No direction shown.", out)
                self.assertNotIn("0.00 s", out)
                self.assertNotRegex(out.split("Result: ")[1], r"[AB] sooner in [1-9]|same|equal speed")
                swapped = self.result(swap_roles(data))
                self.assertEqual((swapped["verdict"], swapped["statement"]), (result["verdict"], result["statement"]))

    def test_exact_boundaries_meet_the_threshold(self):
        # 0.7 - 0.6 and 1.7 - 1.53 fall just short in binary floating point; as recorded decimals they are exact.
        cases = [((1.2, 0.6), (2.2, 0.7), "follow_up", "consistent", 0.1),
                 ((1.2, 0.601), (2.2, 0.7), "follow_up", "below_display_threshold", 0.1),
                 ((1.53, 0.1), (1.7, 0.4), "first_question", "consistent", 0.17),
                 ((1.531, 0.1), (1.7, 0.4), "first_question", "below_display_threshold", 0.17)]
        for a, b, step, status, threshold in cases:
            with self.subTest(a=a, b=b):
                c = self.result(build(a, b))["comparison"][step]
                self.assertEqual((c["status"], c["display_threshold_s"]), (status, threshold))
                self.assertEqual(c.get("faster"), "A" if status == "consistent" else None)

    def test_threshold_uses_the_slower_files_median(self):
        c = self.result(build((2.0, 0.1), (2.21, 0.4)))["comparison"]["first_question"]  # 0.21 < 10% of 2.21
        self.assertEqual((c["status"], c["slower_median_s"], c["display_threshold_s"]),
                         ("below_display_threshold", 2.21, 0.221))
        c = self.result(build((2.21, 0.1), (2.0, 0.4)))["comparison"]["first_question"]
        self.assertEqual((c["status"], c["slower_median_s"]), ("below_display_threshold", 2.21))

    def test_one_step_clears_the_threshold_and_the_other_does_not(self):
        result = self.result(build((1.2, 0.1), (2.2, 0.103)))
        self.assertEqual(result["verdict"], "one_step_only")
        self.assertEqual(result["statement"], "Model A (Example 4B Q4_K_M) responded sooner on the first question in these "
                         "tests. The follow-up difference (0.003 s) was below the display threshold, so that step is too "
                         "close to call.")

    def test_below_threshold_with_an_absent_step(self):
        data = build((1.2, 0.1), (1.203, 0.103))
        for block in data["blocks"]:
            block["waits"] = [w for w in block["waits"] if w["step"] != "first_question"]
        result = self.result(data)
        self.assertEqual((result["verdict"], result["comparison"]["first_question"]["status"]),
                         ("below_display_threshold", "not_measured"))
        self.assertEqual(result["statement"], "Too close to call: the median difference was below the display "
                         "threshold (follow-up 0.003 s). The first-question wait was not measured. This does not show "
                         "that Model A and Model B are equally fast.")

    def test_small_inconsistent_gaps_stay_unresolved(self):
        data = build((1.2, 0.1), (1.203, 0.103))
        data["blocks"][3]["waits"][2]["first_visible_s"] = 1.21  # block 4 runs B then A: A's first question, reversed
        result = self.result(data)
        self.assertEqual((result["verdict"], result["comparison"]["first_question"]["status"]), ("withheld", "inconsistent"))

    def test_the_threshold_is_explained_as_provisional(self):
        out = self.text(fixture("split.json"))
        self.assertIn("Display threshold: sooner in every block, by a median of at least 0.1 s or 10% of the slower "
                      "model's median.\nIt is a provisional display choice, not a measured limit of what people notice.",
                      out)
        self.assertEqual(self.result(fixture("split.json"))["display_threshold"],
                         {"min_s": 0.1, "fraction_of_slower_median": 0.1,
                          "basis": "provisional display choice, not measured perception"})
        self.assertNotIn("Display threshold", self.text(fixture("deferred.json")))


class InvalidInputs(Cli):
    def reject(self, data=None, raw=None, where=""):
        code, out, err = self.run_cli(data, raw=raw)
        self.assertEqual((code, out), (2, ""))
        self.assertIn(where, err)
        self.assertIn("Nothing was compared.", err)
        return err

    def mutate(self, change, where):
        data = fixture("split.json")
        change(data)
        return self.reject(data, where=where)

    def test_malformed_files(self):
        self.reject(raw=b"{not json", where="not valid UTF-8 JSON")
        self.reject(raw=b"[]", where="must be a JSON object")
        self.reject(raw=b'{"format": 1, "format": 2}', where="duplicate key 'format'")
        good = json.dumps(fixture("split.json"))
        self.reject(raw=good.replace("1.21", "NaN", 1).encode(), where="non-finite")
        self.reject(raw=b" " * (fc.MAX_BYTES + 1), where="larger than 1 MiB")
        self.reject(raw=b"\xff\xfe", where="not valid UTF-8 JSON")

    def test_invalid_structure(self):
        cases = [
            (lambda d: d.update(format="other"), "format: must be"),
            (lambda d: d.pop("synthetic"), "missing field 'synthetic'"),
            (lambda d: d.update(synthetic="yes"), "synthetic: must be true"),
            (lambda d: d.update(prompt="Summarize my contract"), "unknown field 'prompt'"),
            (lambda d: d["files"][0].update(label="../../etc/passwd"), "files[0].label"),
            (lambda d: d["files"][0].update(label="<script>x</script>"), "files[0].label"),
            (lambda d: d["files"][0]["conditions"].update(runtime="/opt/llama/bin"), "files[0].conditions.runtime"),
            (lambda d: d["files"][1].update(sha256="A" * 64), "files[1].sha256"),
            (lambda d: d["files"][1].update(sha256="a" * 64), "Model A and Model B have the same sha256"),
            (lambda d: d["files"][1].update(role="A"), "files[1].role"),
            (lambda d: d["files"][0].update(size_bytes=0), "files[0].size_bytes"),
            (lambda d: d["files"][0].update(size_bytes=True), "files[0].size_bytes"),
            (lambda d: d["files"][1].update(status="deferred"), "files[1].reason"),
            (lambda d: d["files"][0].update(reason="memory_pressure"), "files[0].reason"),
            (lambda d: d["files"][0]["conditions"].pop("runtime"), "missing field 'runtime'"),
            (lambda d: d["files"][0]["conditions"].update(context_tokens="4096"), "context_tokens"),
            (lambda d: d["blocks"][1].update(block=5), "blocks[1].block"),
            (lambda d: d["blocks"][0].update(order=["A"]), "blocks[0].order"),
            (lambda d: d["blocks"][0].update(order=["A", "A"]), "blocks[0].order"),
            (lambda d: d["blocks"][0].update(order=["A", 1]), "blocks[0].order"),
            (lambda d: d["blocks"][0].update(order=[{"x": 1}, {"y": 2}]), "blocks[0].order"),
            (lambda d: d["blocks"][1].update(order=[None, "B"]), "blocks[1].order"),
            (lambda d: d["blocks"][0]["waits"].append(dict(d["blocks"][0]["waits"][0])), "at most one wait per step"),
            (lambda d: d["blocks"][0]["waits"][0].update(withheld="timeout"), "exactly one of first_visible_s or withheld"),
            (lambda d: d["blocks"][0]["waits"][0].update(step="answer"), "step: must be one of"),
            (lambda d: d["blocks"][0]["waits"][0].update(file="C"), "must name a measured model"),
            (lambda d: d["blocks"][0]["waits"][0].update(first_visible_s=0), "greater than 0"),
            (lambda d: d["blocks"][0]["waits"][0].update(first_visible_s=-1.0), "greater than 0"),
            (lambda d: d["blocks"][0]["waits"][0].update(first_visible_s=3601), "at most 3600"),
            (lambda d: d["blocks"][0]["waits"][0].update(first_visible_s=10 ** 400), "at most 3600"),
            (lambda d: d["blocks"][0]["waits"][0].update(first_visible_s=True), "first_visible_s"),
            (lambda d: d["blocks"][0]["waits"][0].update(text="the answer"), "unknown field 'text'"),
        ]
        for change, where in cases:
            with self.subTest(where):
                self.mutate(change, where)

    def test_wrong_types_anywhere_exit_cleanly(self):
        """V1 F3: every value replaced by a wrong type exits 0 or 2 with a message, never a traceback."""
        def paths(node, at=()):
            items = node.items() if isinstance(node, dict) else enumerate(node) if isinstance(node, list) else ()
            for key, child in items:
                yield at + (key,)
                yield from paths(child, at + (key,))

        for name in ("split.json", "deferred.json"):
            for at in paths(fixture(name)):
                for bad in (None, True, 1.5, "", "A", [], ["A", 1], [{"x": 1}], {}):
                    data = fixture(name)
                    node = data
                    for key in at[:-1]:
                        node = node[key]
                    node[at[-1]] = bad
                    code, out, err = self.run_cli(data)
                    if code != 0:
                        self.assertEqual((code, out), (2, ""), (name, at, bad))
                        self.assertTrue(err.startswith("Invalid session file: ") and err.endswith("Nothing was compared.\n"))

    def test_timings_for_an_unmeasured_file_are_rejected(self):
        data = fixture("split.json")
        data["files"][1].update(status="deferred", reason="memory_pressure")
        self.reject(data, where="blocks[0].order")

    def test_error_messages_do_not_echo_untrusted_names(self):
        data = fixture("split.json")
        data["<img src=x>"] = 1
        err = self.reject(data, where="unknown field (unprintable name)")
        self.assertNotIn("<img", err)

    def test_unreadable_path(self):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = fc.main([os.path.join(self.tmp.name, "missing.json")])
        self.assertEqual((code, out.getvalue()), (2, ""))
        self.assertIn("Cannot read the session file (FileNotFoundError).", err.getvalue())
        self.assertNotIn(self.tmp.name, err.getvalue())


class Wording(Cli):
    """People see Model A and Model B, models or quants, never 'file' except for the session JSON."""

    def variants(self):
        for name in sorted(p.name for p in FIXTURES.glob("*.json")):
            yield name, fixture(name)
        yield "below threshold", build((1.2, 0.1), (1.203, 0.103))
        yield "one step", build((1.2, 0.1), (2.2, 0.103))
        yield "first question absent", drop_step(build((1.2, 0.1), (2.2, 0.4)), "first_question")
        yield "incomplete", withhold(build((1.2, 0.1), (2.2, 0.4)), 4, "A", "follow_up")
        yield "missing", drop(build((1.2, 0.1), (2.2, 0.4)), 4, "B", "first_question")
        yield "too few", build((1.2, 0.1), (2.2, 0.4), blocks=2)
        one_order = build((1.2, 0.1), (2.2, 0.4))
        for b in one_order["blocks"]:
            b["order"] = ["A", "B"]
        yield "one order", one_order
        load_only = build((1.2, 0.1), (2.2, 0.4))
        for b in load_only["blocks"]:
            b["waits"] = [{"file": r, "step": "load", "first_visible_s": 2.0} for r in b["order"]]
        yield "load only", load_only
        deferred = fixture("deferred.json")
        deferred["files"][1]["conditions"]["runtime"] = "llama.cpp b9050"
        yield "deferred and different", deferred
        failed = fixture("deferred.json")
        failed["files"][1].update(status="failed", reason="load_failed")
        yield "failed", failed
        neither = fixture("deferred.json")
        neither["files"][0].update(status="deferred", reason="memory_pressure")
        neither["blocks"] = []
        yield "neither", neither
        alone = dict(neither, files=neither["files"][:1])
        yield "one deferred alone", alone
        reuse = withhold(fixture("one_file_reuse.json"), 5, "A", "follow_up_fresh")
        yield "reuse incomplete", reuse

    def test_every_result_names_models_not_files(self):
        verdicts = set()
        for name, data in self.variants():
            with self.subTest(name):
                out, result = self.text(data), self.result(data)
                verdicts.add(result["verdict"])
                for text in (out, result["statement"], result["next_action"]):
                    self.assertEqual(file_words(text), [], text)
                self.assertRegex(out, r"(?m)^Model A  ")
        self.assertEqual(verdicts, {"split", "sooner_for_both", "one_step_only", "below_display_threshold", "withheld",
                                    "no_comparison", "not_comparable", "single_file"})

    def test_plain_english_for_results_below_the_display_threshold(self):
        result = self.result(build((1.2, 0.1), (1.203, 0.103)))
        self.assertTrue(result["statement"].startswith("Too close to call: "))
        self.assertTrue(result["statement"].endswith("This does not show that Model A and Model B are equally fast."))
        self.assertNotIn("called sooner", result["statement"])
        self.assertIn("so that step is too close to call.", self.result(build((1.2, 0.1), (2.2, 0.103)))["statement"])
        self.assertEqual(self.result(fixture("split.json"))["next_action"], "Check answer quality on your own documents "
                         "before choosing. A faster reply says nothing about which model or quant answers better.")

    def test_help_and_errors_name_models(self):
        out = io.StringIO()
        with redirect_stdout(out), self.assertRaises(SystemExit):
            fc.main(["--help"])
        self.assertIn("Compare models for document chat", " ".join(out.getvalue().split()))
        self.assertEqual(file_words(out.getvalue()), [])
        cases = [
            (lambda d: d["files"].append(dict(d["files"][0], role="B")), "must list one or two models"),
            (lambda d: d["files"][1].update(sha256="a" * 64), "compare two different models or quants"),
            (lambda d: d["files"][0].update(reason="memory_pressure"), "a deferred or failed model"),
            (lambda d: [f.update(status="deferred", reason="memory_pressure") for f in d["files"]],
             "no model was measured"),
            (lambda d: d["blocks"][0].update(order=["A"]), "each measured model's role"),
            (lambda d: d["blocks"][0]["waits"][0].update(file="C"), "must name a measured model (A or B)"),
            (lambda d: d["blocks"][0]["waits"].append(dict(d["blocks"][0]["waits"][0])), "a model has at most one wait"),
        ]
        for change, expected in cases:
            with self.subTest(expected):
                data = fixture("split.json")
                change(data)
                code, _, err = self.run_cli(data)
                self.assertEqual(code, 2)
                problem = err.split(": ", 2)[2]  # after "Invalid session file: <field location>: "
                self.assertIn(expected, problem)
                self.assertEqual(file_words(problem), [])

    def test_labels_are_display_names_only(self):
        """No model, quant or lineage is read from a label: renaming the labels changes nothing else."""
        for name in ("split.json", "deferred.json", "runtime_mismatch.json", "one_file_reuse.json"):
            with self.subTest(name):
                original, renamed = fixture(name), fixture(name)
                text, derived = self.text(original), json.dumps(self.result(original))
                for f, label in zip(renamed["files"], ("Mystery build 1", "Mystery build 2")):
                    text, derived = text.replace(f["label"], label), derived.replace(f["label"], label)
                    f["label"] = label
                self.assertEqual(self.text(renamed), text)
                self.assertEqual(json.dumps(self.result(renamed)), derived)


class Privacy(Cli):
    def test_outputs_contain_no_paths_and_json_is_strict(self):
        for name in sorted(p.name for p in FIXTURES.glob("*.json")):
            with self.subTest(name):
                code, out, err = self.run_cli(fixture(name))
                self.assertNotIn(self.tmp.name, out)
                code, out, err = self.run_cli(fixture(name), json_mode=True)
                json.loads(out, parse_constant=lambda c: self.fail("non-finite"))
                self.assertNotIn(self.tmp.name, out)

    def test_module_is_offline(self):
        tree = ast.parse(Path(fc.__file__).read_text())
        imported = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import)
                    for alias in node.names} | {node.module.split(".")[0] for node in ast.walk(tree)
                                                 if isinstance(node, ast.ImportFrom) and node.module}
        self.assertLessEqual(imported, {"argparse", "fractions", "json", "math", "re", "statistics", "sys", "typing"})


if __name__ == "__main__":
    unittest.main()
