"""Experimental offline document-chat file comparison (infergrade.file_choice).

All fixtures are SYNTHETIC (invented values, "synthetic": true). No model, runtime, network or subprocess.
"""

import ast
import copy
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import unittest

from infergrade import file_choice as fc

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "file_choice"


def fixture(name):
    return json.loads((FIXTURES / name).read_text())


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
        self.assertIn("A (Example 4B Q4_K_M) starts 1.0 s sooner. B (Example 4B Q8_0) responds 0.3 s sooner on "
                      "follow-ups. Which matters more depends on how you work.", out)
        self.assertIn("First question   1.20 (1.19-1.21)", out)

    def test_sooner_for_both(self):
        self.assertIn("A (Example 4B Q4_K_M) responded sooner for both questions on this machine in these tests.",
                      self.text(fixture("sooner_both.json")))

    def test_deferred_keeps_the_standalone_result(self):
        out = self.text(fixture("deferred.json"))
        self.assertIn("A (Example 4B Q4_K_M) has a result. B (Example 4B Q8_0) has no result (memory pressure). "
                      "No comparison yet.", out)
        self.assertIn("Next: Retry B (Example 4B Q8_0) after memory pressure subsides.", out)
        self.assertIn("First question   1.20 (1.19-1.21)", out)
        self.assertEqual(self.result(fixture("deferred.json"))["verdict"], "no_comparison")

    def test_other_runtime_is_not_compared(self):
        out = self.text(fixture("runtime_mismatch.json"))
        self.assertIn("Next: Match the runtime before comparing files.", out)
        self.assertIn("Differs     runtime: A llama.cpp b10069, B llama.cpp b9050", out)
        self.assertIn("1.20 (1.19-1.21)", out)  # each file's waits are still shown
        self.assertNotIn("sooner", out.split("Result:")[1].split("\n")[0])

    def test_reversed_follow_up_block_withholds_the_overall_verdict(self):
        out = self.text(fixture("inconsistent_follow_up.json"))
        self.assertIn("No overall speed verdict: follow-up inconsistent.", out)
        self.assertIn("Follow-up: A sooner in 2, B sooner in 1 of 3 matched blocks", out)
        self.assertIn("First question: A sooner in 3, B sooner in 0 of 3", out)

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
        self.assertIn("B (Example 4B Q4_K_M) starts 1.0 s sooner. A (Example 4B Q8_0) responds 0.3 s sooner", out)

    def test_one_order_only_withholds(self):
        data = fixture("sooner_both.json")
        for b in data["blocks"]:
            b["order"] = ["A", "B"]
        result = self.result(data)
        self.assertEqual(result["verdict"], "withheld")
        self.assertEqual(result["comparison"]["follow_up"]["status"], "one_order_only")
        self.assertEqual(result["next_action"], "Run a matched block in the opposite file order for the first question.")

    def test_too_few_matched_blocks_and_withheld_waits(self):
        data = fixture("sooner_both.json")
        data["blocks"][2]["waits"][1] = {"file": "A", "step": "follow_up", "withheld": "timeout"}
        result = self.result(data)
        self.assertEqual(result["comparison"]["follow_up"]["status"], "too_few_blocks")
        self.assertEqual(result["comparison"]["first_question"]["status"], "consistent")
        self.assertEqual(result["verdict"], "withheld")
        self.assertEqual(result["next_action"], "Run 1 more matched block with both files for the follow-up.")
        self.assertEqual(result["files"]["A"]["steps"]["follow_up"]["withheld"], {"timeout": 1})
        self.assertIn("+1 withheld", self.text(data))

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
        self.assertIn("File A reusing the unchanged document: follow-up 0.17 s vs 2.79 s fresh (reuse sooner in 5 of 5 blocks).", out)
        self.assertIn("First question   Not measured", out)
        self.assertIn("Next: Measure both files in one session, alternating their order across matched blocks.", out)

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
        self.assertIn("Note        template differs between the files (disclosed, not matched).", self.text(data))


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
            (lambda d: d["files"][1].update(sha256="a" * 64), "the same exact file (sha256) appears twice"),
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
            (lambda d: d["blocks"][0]["waits"].append(dict(d["blocks"][0]["waits"][0])), "at most one wait per step"),
            (lambda d: d["blocks"][0]["waits"][0].update(withheld="timeout"), "exactly one of first_visible_s or withheld"),
            (lambda d: d["blocks"][0]["waits"][0].update(step="answer"), "step: must be one of"),
            (lambda d: d["blocks"][0]["waits"][0].update(file="C"), "must name a measured file"),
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
        self.assertLessEqual(imported, {"argparse", "json", "math", "re", "statistics", "sys", "typing"})


if __name__ == "__main__":
    unittest.main()
