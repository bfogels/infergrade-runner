"""capability-index-v0.2: the frozen file, and that its tiers alone decide how a question is asked.

What can go wrong with it: the file changes under its name; it differs from the draft in more than was decided; or two runs of one model
are kept apart, or taken together, for the wrong reason. No model, server or harness runs here.
"""

from __future__ import annotations

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import hashlib
import json
from pathlib import Path
import re
import shlex
import shutil
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).resolve().parent)]
import capability_index as index  # noqa: E402
from with_linux_servers import setUpModule, tearDownModule  # noqa: E402,F401
import capability_index_definition as definition  # noqa: E402
import make_capability_index_draft as script  # noqa: E402
from infergrade import capability_index_batches as batches  # noqa: E402
from infergrade import capability_index_deliver as deliver  # noqa: E402
from infergrade import public_harness as lane  # noqa: E402
import test_capability_index_v01 as v01  # noqa: E402 - its made-up runs with the settings that the lane records
import test_capability_index_v01_stable_ids as stable  # noqa: E402 - its stand-ins for a run, a queue and a memory

V02, DRAFT, CANDIDATE_16 = definition.V02, definition.DRAFT_STABLE_IDS, definition.LAST_CANDIDATE
FILE = definition.FOLDER / (V02 + ".json")
ONCE = [32768]
SHARED = v01.FIRST  # the four benchmarks of Standard, which Complete asks too
ESCALATED = [*SHARED, "mrcr", "bbeh_mini", "bfcl_single"]
# Every place in which v0.2 differs from the draft that it was made from. Nothing else may.
TEXTS = {"/admission/1", "/batches/pooled", "/changes/v0.1-stable-ids", "/changes/v0.2", "/extras/choose/1/seen", "/retirement",
         "/tiers/quick/for", "/tiers/standard/for", "/batches/limit", "/extras/what", "/known_limits", "/reasoning", "/components/bfcl_single/why_diagnostic", "/components/ifbench/tokens_guess_is_a_guess", "/components/mrcr/why_diagnostic",
         "/components/tau2_retail/note", "/components/tau2_retail/shown_below_that_because",
         *("/reply_limits/" + key for key in ("asked_once", "at_once", "cost", "escalating", "minutes/how", "observed/what", "tiers", "why", "why_not_every_doubling", "why_one_limit"))}
SETTINGS = {"/index", "/name", "/state", "/reply_limits/factor", "/reply_limits/by_tier/quick/limits", "/reply_limits/by_tier/quick/one_limit_where_it_fits", "/reply_limits/by_tier/standard/limits",
            *("/components/%s/%s" % (name, key) for name in ESCALATED for key in ("reply_limit_tokens", "reply_limit_escalates_to"))}


def differing(one, other, at=""):
    if isinstance(one, dict) and isinstance(other, dict):
        return {place for key in {*one, *other} for place in (differing(one[key], other[key], at + "/" + key) if key in one and key in other else {at + "/" + key})}
    if isinstance(one, list) and isinstance(other, list) and len(one) == len(other):
        return {place for number, pair in enumerate(zip(one, other)) for place in differing(*pair, "%s/%d" % (at, number))}
    return set() if one == other else {at}


class TheFile(unittest.TestCase):
    def setUp(self):
        self.new, self.draft, self.old = (json.loads((definition.FOLDER / (name + ".json")).read_text(encoding="utf-8")) for name in (V02, DRAFT, CANDIDATE_16))

    def test_its_name_never_points_to_another_file(self):
        """When this fails, somebody changed a frozen file. Put it back. A change is a new name with a file of its own, as v0.2.1 is."""
        digest, name = (FILE.parent / (FILE.name + ".sha256")).read_text(encoding="utf-8").split()
        self.assertEqual((name, hashlib.sha256(FILE.read_bytes()).hexdigest()), (FILE.name, digest))
        self.assertEqual(digest, "0202b2b9dcad3517eebe702f6b8a3bbc1003e7fbc35a003216b3f90ddf96fed5")
        self.assertEqual(definition.load(DRAFT)["sha256"], "194986dc768697736d1fbe57ff9bfd234b3b07711e1a4338f01494f15986d77e")
        self.assertEqual(definition.load(CANDIDATE_16)["sha256"], "fd498df6e31e565ad6250a588e3582af77cb88ebe3ca98d32b9d87fe4c4cba22")

    def test_it_is_the_draft_but_for_the_places_that_were_decided(self):
        self.assertEqual(differing(self.draft, self.new), TEXTS | SETTINGS | {"/components/%s/note" % name for name in ESCALATED})
        self.assertEqual((json.dumps(script.frozen(self.draft), indent=1, ensure_ascii=False) + "\n").encode("utf-8"), FILE.read_bytes())  # and the script says how it was made

    def test_its_tiers_ask_the_same_questions(self):
        def asked(found, tier):
            return {name: lane.load_panel(panel)["item_ids"] for name, panel in found["tiers"][tier]["panels"].items()}

        for tier in ("quick", "standard"):
            self.assertEqual(asked(self.new, tier), asked(self.draft, tier))
        self.assertEqual(asked(self.new, "quick"), asked(self.old, "quick"))
        self.assertEqual([definition.questions(definition.load(), tier) for tier in ("quick", "standard")], [160, 416])

    def test_both_tiers_have_one_limit_and_what_is_many_replies_keeps_its_own(self):
        found = definition.load()
        for tier in found["tiers"]:
            self.assertTrue(definition.asks_once(found, tier))
            self.assertFalse(definition.one_limit(found, tier))
            self.assertEqual({name: definition.ladder(found, name, tier) for name in found["components"]}, {name: ONCE if name in ESCALATED else [16384] if name == "scicode" else [8192] for name in found["components"]})
        self.assertFalse(any(definition.asks_once(definition.load(name), tier) for name in (DRAFT, CANDIDATE_16) for tier in ("quick", "standard")))

    def test_a_file_that_asks_once_and_goes_on_to_a_larger_limit_is_refused(self):
        for change in (lambda found: found["components"]["ifbench"].update(reply_limit_escalates_to=65536), lambda found: found["reply_limits"]["by_tier"]["quick"].update(one_limit_where_it_fits=True),
                       lambda found: found["reply_limits"]["by_tier"]["quick"].update(limits=[20000]), lambda found: found["reply_limits"]["by_tier"]["quick"].update(limits=[])):
            broken = json.loads(json.dumps(self.new))
            change(broken)
            self.assertIn("reply limits of the tier quick", definition.problem_in(broken, V02))

    def test_its_text_promises_no_second_asking_and_holds_no_figure_of_other_people(self):
        text = FILE.read_text(encoding="utf-8")
        for words in ("escalat", "is asked again with", "batch narrows it", "next limit", "last limit alone", "one_limit_where_it_fits", "ladder", "v0.1\\b(?!-stable)", "[Aa]rtificial ?[Aa]nalysis"):
            self.assertIsNone(re.search(words, text), words)
        for figure in ("86%", "85 to 86", "89%", "83%", "91%", "11 of 112", "a tenth of the information"):
            self.assertNotIn(figure, text)

    def test_what_a_tiers_index_can_show_is_the_reports_own_arithmetic(self):
        def reach(batch):
            rows = [(100 / 6, 50 * batch)] * 2 + [(100 / 3, 30 * batch)] * 2  # three categories, the first with two benchmarks
            value, low, high = index.together([(weight, 0.5, index.wilson(count / 2, count)) for weight, count in rows])
            return "%.1f to %.1f" % (low, high)

        self.assertIn("Examples of its 95%% interval, for a model that scores 50%% on each of the four: %s with one batch, %s with two, %s with three." % tuple(map(reach, (1, 2, 3))), self.new["tiers"]["quick"]["for"])
        # And no more than examples: a second batch that scores far from the first makes an interval wider.
        width = lambda right, asked: index.wilson(right, asked)[1] - index.wilson(right, asked)[0]  # noqa: E731
        self.assertGreater(width(50, 100), width(0, 50))

    def test_it_says_which_counted_benchmark_is_asked_otherwise(self):
        for text in (self.new["reply_limits"]["asked_once"], self.new["changes"]["v0.2"], self.new["tiers"]["standard"]["for"]):
            self.assertIn("36 conversations", text)
            self.assertIn("8,192 tokens", text)
        self.assertIn("ingle-reply question", self.new["reply_limits"]["asked_once"])

    def test_it_is_the_default_and_the_words_for_it_are_plain(self):
        self.assertEqual((definition.CURRENT, index.INDEX, definition.frozen(), definition.offered()), (V02, V02, (V02, definition.V021), (V02, definition.V021, definition.DRAFT, DRAFT, CANDIDATE_16)))
        self.assertEqual((definition.index_words(definition.load()), definition.state_words(definition.load())), ("capability index v0.2", "experimental"))
        self.assertEqual(definition.index_words(definition.load(DRAFT)), "capability index")


class HowItIsAsked(stable.NoStoredIdWhereAPersonReads):
    """The stray-id guard over all that v0.2 prints and writes, with the draft's own tests, and what a run records and pools."""
    OF, SHORT, LONG = V02, ONCE, ONCE
    TOGETHER = [(4, 8), (4, 8), (4, 4)]  # Complete too
    APART = "not in one queue: tau2 retail, because it is asked one at a time"

    def ran(self, name):
        return json.loads((self.root / name / "index-run.json").read_text())["setup"], json.loads((self.root / name / "index-report.json").read_text())

    def pooled(self, *names, code_is=0):
        code, said = self.said("pool", *(self.root / name for name in names), "--json", self.root / "pool.json")
        self.assertEqual(code, code_is, said)
        return said, json.loads((self.root / "pool.json").read_text())

    def test_one_setup_with_and_without_a_queue_at_four_and_at_eight(self):
        run, together, _ = self.with_a_queue()
        ways = {"queue-8": ("--one-queue",), "queue-4": ("--one-queue", "--slots", "4"), "alone-8": (), "alone-4": ("--slots", "4"), "alone-1": ("--slots", "1")}
        for name, words in ways.items():
            code, said = run(name, *words)
            self.assertEqual(code, 0, said)
            setup, report = self.ran(name)
            self.assertEqual((setup["asked_once"], setup["reply_limits"], [key for key in ("reply_ceilings", "reply_ladders", "escalation") if key in setup]), (True, dict.fromkeys(SHARED, 32768), []))
            self.assertEqual({tuple(row["reply_limits_asked"]) for row in report["components"]}, {(32768,)})
            contexts = {json.loads((self.root / name / "runs" / one / "report.json").read_text())["identity"]["server"]["context_tokens"] for one in SHARED}
            self.assertEqual(contexts, {40960}, name)  # LiveCodeBench alone would do with less, and would then be another setup than in a queue
        self.assertEqual(together, [(4, 8), (4, 4)])
        self.assertEqual({name: self.ran(name)[1]["components"][0]["slots"] for name in ways}, {"queue-8": 8, "queue-4": 4, "alone-8": 8, "alone-4": 4, "alone-1": 1})
        said, found = self.pooled(*ways)
        self.assertEqual((found["separated"], [len(one["runs"]) for one in found["components"]]), ([], [5] * 4), said)
        self.assertEqual(set(found["pooled_all_the_same"]["one queue"]), {"in one queue", "one after another"})
        self.assertIn("InferGrade capability index v0.2, pooled over 5 runs of one setup (experimental, %s)" % V02, said)
        self.said("compare", self.root / "queue-8", self.root / "alone-4", "--json", self.root / "compare.json")
        self.assertEqual(json.loads((self.root / "compare.json").read_text())["components_used"], SHARED)
        self.assertTrue(batches.same_run_setup(self.ran("queue-8")[0], self.ran("alone-4")[0]))  # by which `--batch next` finds what is held

    def test_how_a_run_was_asked_is_written_also_where_it_is_the_usual_way(self):
        run, _, _ = self.with_a_queue()
        for name, words, said in (("alone", (), {"one_queue": False, "slots_given": False, "at_once": {"chosen_by": "this_macs_free_memory", "most": 16}}),
                                  ("queue", ("--one-queue", "--slots", "4"), {"one_queue": True, "slots_given": True, "at_once": None})):
            self.assertEqual(run(name, *words)[0], 0)
            setup, report = self.ran(name)
            expected = {**said, "asked_once": True, "batch": None, "customer": None, "terminal_bench_turns": None}
            for one in (setup, report["setup"]):  # the folder's own record, and what a worker sends
                self.assertEqual({key: one[key] for key in expected}, expected, name)
                self.assertEqual((one["reasoning"]["level"], one["model"]["source"], "round" in one), ("the_templates_default", None, False))
        self.assertEqual(run("batch", "--batch", "2")[0], 0)
        self.assertEqual([self.ran("batch")[0][key] for key in ("batch", "round")], [2, 1])

    def older(self, name):
        """This run's folder as an earlier version left it: without the fields whose value was the usual one."""
        place = self.root / name / "index-run.json"
        saved = json.loads(place.read_text())
        gone = [key for key, usual in index.USUAL.items() if key in saved["setup"] and saved["setup"][key] == usual]
        for key in gone:
            del saved["setup"][key]
        del saved["setup"]["model"]["source"]
        place.write_text(json.dumps(saved))
        self.assertIn("one_queue", gone)
        return gone

    def test_a_folder_from_before_stays_without_them_and_matches_as_it_did(self):
        run, _, _ = self.with_a_queue()
        self.assertEqual(run("runs/old")[0], 0)
        gone = self.older("runs/old")
        shutil.rmtree(self.root / "runs/old/runs/ifbench")
        # Continued: it goes on, and what it did not record is not said for it now, in its record or in its report.
        code, said = run("runs/old")
        self.assertEqual((code, "another setup" in said), (0, False), said)
        for setup in (self.ran("runs/old")[0], self.ran("runs/old")[1]["setup"]):
            self.assertEqual((set(gone) & set(setup), "source" in setup["model"]), (set(), False))
        # What differs from the usual is still another setup, by the same words as before.
        for words, named in ((("--one-queue",), "one_queue"), (("--slots", "4"), "slots, at_once"), (("--batch", "2"), "batch")):
            code, said = run("runs/old", *words)
            self.assertEqual((code, "holds a run with another setup (%s" % named in said), (2, True), said)
        # `--batch next`: it holds batch 1 for a run by itself and, in this index, for one in a queue.
        self.assertEqual(run("runs/next", "--batch", "next")[0], 0)
        self.assertEqual(self.ran("runs/next")[0]["batch"], 2)
        self.assertEqual(run("runs/after", "--batch", "next", "--one-queue")[0], 0)
        self.assertEqual(self.ran("runs/after")[0]["batch"], 3)
        # `pool`: one setup with a new run, and how the older one was asked is not guessed.
        self.assertEqual(run("runs/new", "--one-queue")[0], 0)
        said, found = self.pooled("runs/old", "runs/new")
        self.assertEqual((found["separated"], [len(one["runs"]) for one in found["components"]]), ([], [2] * 4), said)
        self.assertEqual(set(found["pooled_all_the_same"]["one queue"]), {"not recorded", "in one queue"})

    def test_an_older_candidates_folder_is_told_from_a_queue_as_before(self):
        run, _, _ = self.with_a_queue()
        words = ("--index", CANDIDATE_16, "--tier", "quick")
        self.assertEqual(run("runs/old", *words)[0], 0)
        self.older("runs/old")
        self.assertEqual(run("runs/old", *words)[0], 0)
        self.assertEqual(run("runs/next", *words, "--batch", "next")[0], 0)
        self.assertEqual(run("runs/queue", *words, "--batch", "next", "--one-queue")[0], 0)  # there a queue is another setup, which holds nothing yet
        self.assertEqual([self.ran("runs/" + name)[0]["batch"] for name in ("next", "queue")], [2, 1])

    def test_what_was_asked_otherwise_is_not_pooled(self):
        self.with_a_queue()[0]("now")
        run = stable.WhatIsStoredAndShown.run_with_stand_ins(self)[0]
        self.assertEqual(run("smaller", "--reply-limit", "gpqa_diamond=8192")[0], 0)
        self.assertEqual(run("again", "--index", CANDIDATE_16, "--tier", "quick", "--slots", "1")[0], 0)  # one at a time candidate.16 asks again what ran out
        self.assertEqual(run("draft", "--index", DRAFT, "--slots", "1")[0], 0)
        _, found = self.pooled("now", "smaller", code_is=2)  # a limit by hand makes the whole run another setup
        self.assertEqual({(one["run"], one["component"]) for one in found["separated"]}, {("smaller", one) for one in SHARED})
        _, found = self.pooled("now", "smaller", "again", "draft", code_is=2)  # and each of the others was asked under another definition
        apart = {(one["run"], one["component"]): one["differs_in"] for one in found["separated"]}
        self.assertEqual(set(apart), {(name, one) for name in ("smaller", "again", "draft") for one in SHARED})
        self.assertTrue(all(any(part.startswith("reply limits") for part in parts) for parts in apart.values()), apart)
        row = next(one for one in self.ran("smaller")[1]["components"] if one["component"] == "gpqa_diamond")
        self.assertIn("asked with a reply limit of 8,192 tokens, where the definition asks once with 32,768: another measurement than the definition's", [one["words"] for one in row["caveats"]])

    def test_a_candidates_queue_is_still_kept_apart(self):
        one, setup = {"one_queue": {"replies": 1}}, {"asked_once": True}
        self.assertFalse(batches.queued_alike(one, {}))
        self.assertTrue(batches.queued_alike(one, {}, (setup, setup)))
        self.assertTrue(batches.queued_alike(one, {}, (setup, {})))  # a queue of v0.2 and a candidate that asked by itself: asked alike
        self.assertFalse(batches.queued_alike({}, one, (setup, {})))

    def test_memory_for_two_places_asks_two_at_once_and_each_once(self):
        run, together, _ = self.with_a_queue()
        with mock.patch.object(index.escalate, "free_mac_mib", lambda _seen: 7000.0):
            self.assertEqual(run("queue", "--one-queue")[0], 0)
            self.assertEqual(run("alone")[0], 0)
            self.assertEqual(run("older", "--index", CANDIDATE_16, "--tier", "quick")[0], 0)
        self.assertEqual(together, [(4, 2)])
        for name in ("queue", "alone"):
            self.assertEqual({(tuple(row["reply_limits_asked"]), row["slots"]) for row in self.ran(name)[1]["components"]}, {((32768,), 2)})
        self.assertEqual({tuple(row["reply_limits_asked"]) for row in self.ran("older")[1]["components"]}, {(8192, 32768)})  # what the free memory of that day decided there
        self.assertEqual(self.pooled("queue", "alone")[1]["separated"], [])

    def test_complete_shares_a_queue_and_a_standard_run_grows_into_it(self):
        run, together, _ = self.with_a_queue()
        self.assertEqual(run("complete", "--tier-name", "complete", "--one-queue")[0], 0)
        self.assertEqual(together, [(4, 8)])
        rows = {row["component"]: row for row in self.ran("complete")[1]["components"]}
        self.assertEqual({name: bool(row.get("one_queue")) for name, row in rows.items()}, {**dict.fromkeys(SHARED, True), "tau2_retail": False})
        self.assertEqual(rows["tau2_retail"]["reply_limits_asked"], [8192])
        # A Standard run and what `migrate` says is missing are, pooled, the whole of Complete.
        self.assertEqual(run("standard")[0], 0)
        found = self.told(self.root / "standard", "--to", "v0.2", "--tier-name", "complete")[1]["run"]
        self.assertEqual([(one["state"], one["to_ask"]) for one in found["benchmarks"]],
                         [("carries over, 50 of 100 questions", 50)] * 2 + [("carries over, 30 of 90 questions", 60)] * 2 + [("not asked in this run", 36)])
        names = []
        for line in found["top_up"]["commands"]:
            words = shlex.split(line)[2:]
            if words[0] == "run":
                names.append(words[words.index("--output") + 1])
                self.assertEqual(run(names[-1], *words[words.index("--model") + 2:words.index("--output")])[0], 0, line)
        whole = self.pooled("standard", *names)[1]
        self.assertEqual((whole["separated"], whole["index"]["estimated"], {one["component"]: one["questions"] for one in whole["components"]}),
                         ([], False, {"gpqa_diamond": 100, "mmlu_pro": 100, "ifbench": 90, "livecodebench": 90, "tau2_retail": 36}))

    def model_given(self, name, *words):
        """`run` with a model that Runner does not list, with what the line says of its thinking."""
        source = "https://huggingface.co/some/model/blob/%s/README.md" % ("a" * 40)
        return stable.WhatIsStoredAndShown.run_with_stand_ins(self)[0](name, "--slots", "4", *words, *(("--thinking-source", source) if "--thinking-levels" in words else ()))

    def test_the_level_is_the_highest_unless_another_is_named_and_is_recorded_and_shown(self):
        sent, plain = [], index.request_for
        with mock.patch.object(index, "request_for", side_effect=lambda *given, **named: sent.append(plain(*given, **named)) or sent[-1]):
            for name, words, level, told, server, asked in (
                    ("high", ("--thinking-levels", "low,medium,high"), "high", "thinking at high effort", "high", None), ("low", ("--thinking-levels", "low,medium,high", "--thinking", "low"), "low", "thinking at low effort", "low", None),
                    ("off", ("--thinking-levels", "low,medium,high", "--thinking", "off"), "off", "thinking off", None, "off"), ("on", ("--thinking-levels", "on"), "on", "thinking on", None, None),
                    ("none", ("--thinking-levels", "none"), "does_not_think", "a model that does not think", None, None),
                    ("undeclared", (), "the_templates_default", "thinking on at the template's default, its levels not declared", None, None)):
                sent.clear()
                code, said = self.model_given(name, *words)
                self.assertEqual(code, 0, said)
                self.assertEqual({(one["server"].get("reasoning_effort"), one.get("thinking")) for one in sent}, {(server, asked)}, name)
                setup, report = self.ran(name)
                self.assertEqual((setup["reasoning"]["level"], report["setup"]["reasoning"], setup["reasoning"]["levels"]), (level, setup["reasoning"], {"on": [], "none": [], "undeclared": None}.get(name, ["low", "medium", "high"])))
                self.assertIn("tier Standard · %s, the makers' sampler" % told, (self.root / name / "index-report.txt").read_text())
                self.assertIn(told[0].upper() + told[1:].replace("'", "&#x27;"), (self.root / name / "index-report.html").read_text())
                self.assertIn("Reasoning %s" % told, said)
        said, found = self.pooled("high", "low", "off", "on", "none", "undeclared", code_is=2)
        self.assertEqual({(one["run"], tuple(part.split(" (")[0] for part in one["differs_in"])) for one in found["separated"]}, {(name, ("reasoning",)) for name in ("low", "off", "on", "none", "undeclared")}, said)
        self.assertFalse(batches.same_run_setup(self.ran("high")[0], self.ran("off")[0]))
        code, said = self.said("compare", self.root / "high", self.root / "off")
        self.assertIn("were asked with other reasoning (thinking at high effort; thinking off)", said)
        self.assertNotIn("left out", said)

    def test_a_stopped_run_looks_at_the_memory_first_and_goes_on_as_it_was_begun(self):
        run, together, _ = self.with_a_queue()
        words = ("--thinking-levels", "low,high", "--thinking-source", "https://huggingface.co/some/model/blob/%s/README.md" % ("a" * 40))
        plain, seen = lane.run, {"cache_mib_per_token": 0.03, "other_mib": 3000.0, "working_set_mib": 27648.0, "processor_mib": 0.0}

        def goes_on(request, folder, cache, **named):  # the stand-in lane makes a folder anew
            shutil.rmtree(folder, ignore_errors=True)
            return plain(request, folder, cache, **named)

        def goes_on_together(asked, folder, cache, **named):
            for place in (folder, *(place for _, _, place in asked)):
                shutil.rmtree(place, ignore_errors=True)
            return queued(asked, folder, cache, **named)
        queued = index.queue.run
        for name, more in (("alone", ()), ("queue", ("--one-queue",))):
            self.assertEqual(run(name, *words, *more)[0], 0)
            folder = self.root / name / "runs/ifbench"
            shutil.rmtree(folder)
            (folder / "private").mkdir(parents=True)
            for log in (folder / "private/server.log", self.root / name / index.QUEUE / index.queue.LOG):
                log.parent.mkdir(exist_ok=True)
                log.write_text("loading")
            begun = {"state": "incomplete", "attempts": [{"asked": True}], "identity": {"concurrency": 8, **({"one_queue": True} if more else {}), "server": {"context_tokens": 40960, "reasoning_effort": "high"}, "limits": {"output_tokens_per_item": 32768}}}
            (folder / "run.json").write_text(json.dumps(begun))
            looks, sent, build = [], [], index.request_for
            with mock.patch.object(index.escalate, "memory_seen", lambda _log: dict(seen)), mock.patch.object(index, "BUSY_POLL", 0), mock.patch.object(index, "BUSY_MINUTES", 0), mock.patch.object(lane, "run", goes_on), mock.patch.object(index.queue, "run", goes_on_together), \
                    mock.patch.object(index, "request_for", side_effect=lambda *given, **said: sent.append(build(*given, **said)) or sent[-1]):
                with mock.patch.object(index.escalate, "free_mac_mib", lambda _seen: looks.append(1) or 6000.0):
                    together.clear()
                    code, said = run(name, *words, *more)
                self.assertEqual((code, bool(looks), together, json.loads((folder / "run.json").read_text())), (2, True, [], begun), said)  # nothing was started
                self.assertIn("it was begun with 8 questions at once, and a run keeps its number", self.ran(name)[1]["components"][2]["problem"])
                looks.clear()
                sent.clear()
                with mock.patch.object(index.escalate, "free_mac_mib", lambda _seen: looks.append(1) or 24000.0):  # room for more than 8 now
                    code, said = run(name, *words, *more)
            self.assertEqual((code, bool(looks), together), (0, True, [(1, 8)] if more else []), said)
            self.assertIn("this run goes on with 8 at once", said)
            asked = [one for one in sent if one.get("concurrency") == 8]
            self.assertEqual({(one["panel"], one["server"]["context_tokens"], one["server"]["reasoning_effort"], one["limits"]["output_tokens_per_item"]) for one in asked}, {("ifbench-30-v1", 40960, "high", 32768)})
            setup, report = self.ran(name)
            self.assertEqual((setup["reasoning"]["level"], {tuple(row["reply_limits_asked"]) for row in report["components"]}, report["components"][2]["slots"]), ("high", {(32768,)}, 8))

    def test_one_queue_that_nobody_watches_is_started_only_with_room(self):
        run, together, _ = self.with_a_queue()
        plain, free, looks = index.queue.run, [], []
        look = lambda _seen: looks.append(1) or (free.pop(0) if len(free) > 1 else free[0])  # noqa: E731
        complete = "run started, stopped before the next benchmark because the memory estimate exceeded available budget, 1 of 4 benchmarks complete (GPQA Diamond)"

        def first_alone(asked, folder, cache, **named):  # its server ends after the first benchmark
            ended = plain(asked[:1], folder, cache, **named)
            shutil.rmtree(folder)
            return {name: ended.get(name) for name, _, _ in asked}

        for name, words, enough, short in (("fit", (), 15200.0, 4500.0), ("given", ("--slots", "4"), 15200.0, 7000.0)):  # none at once; two, where four were asked for
            with mock.patch.object(index.escalate, "free_mac_mib", look):
                for steady in (0, 1):  # after its server said what it takes, and when the queue is to be started
                    together.clear()
                    free[:] = [enough] * steady + [short]
                    code, said = run("%s-%d" % (name, steady), "--one-queue", "--unattended", *words)
                    self.assertEqual((code, together, "capability index: %s: " % index.OVER_BUDGET in said, (self.root / ("%s-%d" % (name, steady)) / "index-report.json").exists()), (2, [], True, False), said)
                # Before it is started again after a breakdown. What was complete by then is kept, and the same command goes on.
                looks.clear()
                free[:] = [enough]
                with mock.patch.object(index.queue, "run", lambda *given, **named: free.__setitem__(0, short) or first_alone(*given, **named)):  # noqa: B023 - called here and now
                    code, said = run(name, "--one-queue", "--unattended", *words)
                at_once = 4 if words else 8
                self.assertEqual((code, together, "capability index: %s: " % complete in said), (2, [(1, at_once)], True), said)
                self.assertEqual([row["component"] for row in self.ran(name)[1]["components"] if row["state"] == "complete"], ["gpqa_diamond"])
                self.assertNotIn(index.OVER + '"', (self.root / name / "index-run.json").read_text())
                free[:] = [enough]
                code, said = run(name, "--one-queue", "--unattended", *words)
                self.assertEqual((code, together), (0, [(1, at_once), (3, at_once)]), said)
                self.assertNotIn("WARNING", said)

    def test_plan_names_the_kept_number_and_only_what_is_missing(self):
        here = {"accelerator": "metal", "system": "Darwin", "machine": "arm64", "os": "1", "chip": "Apple A", "gpus": [], "cpu_count": 8, "python": "3", "memory_bytes": 1 << 35}
        files, cache, model, pin = self.root / "files", self.root / "cache", index.MODELS["spark-x2.6-4b"], index.runtime_pin("metal")
        seen, free = {"cache_mib_per_token": 0.05, "other_mib": 3000.0, "working_set_mib": 27648.0, "processor_mib": 0.0}, [28000.0]
        prepared = [False]

        def verify(_home, spec, benchmarks=None, unfinished=False):
            if not prepared[0]:
                raise lane.HarnessError("the harness is not prepared")

        def plan(*words):
            code, said = self.said("plan", "--model", "spark-x2.6-4b", "--output", self.root / "runs/next", "--files", files, *words)
            self.assertEqual(code, 0, said)
            return said.splitlines()

        def placed(path, size):
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as handle:
                handle.truncate(size)  # a file of that length that takes no room on the disk
        with mock.patch.object(index, "accelerator", lambda: "metal"), mock.patch.object(index, "machine", lambda kind: dict(here)), mock.patch.object(lane, "default_cache", lambda: cache), \
                mock.patch.object(index.escalate, "mac_look", lambda: {"free": free[0], "others": 1000.0}), mock.patch.object(lane, "verify_prepared", verify):
            said = plan()
            self.assertTrue(said[0].endswith("at most 16 questions at once: as many as this Mac's free memory holds when the run starts, and of those the number that a short measurement then finds fastest"), said[0])
            self.assertIn("Downloads that a run here still needs: the model (2.6 GB), the pinned llama-server, about 1.2 GB of benchmark tools.", said)
            self.assertIn("Benchmark data that is fetched once, on first use: GPQA Diamond (2 MB), LiveCodeBench v6 (124 MB).", said)
            # The model, the server and what the server took are here now, and a measurement of up to eight at once is kept.
            placed(files / model["file"], model["bytes"])
            placed(files / (index.RUNTIMES["metal"] + ".tar.gz"), pin["size_bytes"])
            server = files / index.RUNTIMES["metal"] / "llama-server"
            placed(server, 5)
            (server.parent / ".infergrade-unpacked.json").write_text(json.dumps({"archive_sha256": pin["sha256"], "server": "llama-server"}))
            kept = cache / index.at_once_measured.KEPT
            kept.mkdir(parents=True)
            (kept / (index.TAKES % model["sha256"][:32])).write_text(json.dumps(seen))
            request = {"model": {"sha256": model["sha256"]}, "server": {"binary": str(server), "binary_sha256": pin["server_sha256"], "context_tokens": 40960, "gpu_layers": 99}}
            key = index.at_once_measured.key_of(request, here, index.at_once_measured.SETTINGS)
            (kept / ("%s.json" % lane._digest(key)[:32])).write_text(json.dumps({"key": key, "seconds": 90.0, "measured": "2026-12-28T10:11:12Z",
                                                                                "readings": {count: [50.0 * count, 50.1 * count, 50.2 * count] for count in (1, 2, 3, 4, 7, 8)}}))
            said = plan()
            self.assertTrue(said[0].endswith(", 8 at once is the number that this server wrote fastest with on this machine (kept, measured 2026-12-28). Memory holds more now, so a run first measures 11 as well. "
                                             "Fewer where memory holds fewer when the run starts"), said[0])
            self.assertTrue([line for line in said if line.startswith("Memory: 11 at once fit now")], said)
            self.assertIn("Downloads that a run here still needs: about 1.2 GB of benchmark tools.", said)
            free[0] = 21000.0
            self.assertIn("(kept, measured 2026-12-28). Fewer where memory holds fewer", plan()[0])
            self.assertIn("2 questions at once", plan("--slots", "2")[0])  # a number given by hand is that number
            self.assertFalse([line for line in plan("--slots", "2") if "WARNING" in line])
            # What speaks against a number given by hand: the memory rule, and the time of one reply by the kept speeds of this machine.
            free[0], kept_file = 9000.0, kept / ("%s.json" % lane._digest(key)[:32])
            fast, slow = json.loads(kept_file.read_text()), {1: 24.0, 2: 40.0, 3: 50.0, 4: 66.0, 7: 70.0, 8: 80.0}
            told = [line for line in plan("--slots", "16") if "WARNING" in line]
            self.assertEqual((len(told), told[0].startswith("WARNING: 16 at once does not fit in memory now, by the estimate that Runner goes by: ")), (1, True), told)
            free[0] = 21000.0
            kept_file.write_text(json.dumps({**fast, "readings": {count: [speed] * 3 for count, speed in slow.items()}}))
            told = [line for line in plan("--slots", "4") if "WARNING" in line]
            self.assertEqual((len(told), told[0].startswith("WARNING: 4 at once may be too many for the time one reply may take. By an estimate")), (1, True), told)
            self.assertFalse([line for line in plan("--slots", "2") if "WARNING" in line])
            self.assertIn("2 at once, limited by the time one reply may take: with 8 at once more is written in total", plan()[0])
            kept_file.unlink()  # without a speed nothing is said about time
            self.assertFalse([line for line in plan("--slots", "4") if "WARNING" in line])
            kept_file.write_text(json.dumps(fast))
            prepared[0] = True
            for name, panel in index.TIERS["quick"].items():
                pinned = lane.load_panel(panel)
                if "sha256" in pinned["dataset"]:
                    placed(lane.harness_home(lane.harness_pins(lane.load_pins(), pinned["harness"]), cache) / "scorers" / pinned["benchmark"] / pinned["dataset"]["file"], pinned["dataset"]["size_bytes"])
            said = plan()
            self.assertIn("Nothing needs downloading: the model, the server, the benchmark tools and their data are here.", said)
            self.assertFalse([line for line in said if line.startswith(("Downloads", "Benchmark data"))])
            placed(files / model["file"], 5)  # another file of that name
            self.assertIn("Downloads that a run here still needs: the model (2.6 GB).", plan())

    def test_a_measurement_is_no_look_at_the_memory(self):
        """Release Engineering's and Astra's case: the memory falls while the number at once is measured, and the measurement succeeds or fails."""
        run, together, _ = self.with_a_queue()
        burst, asked, plain = index.at_once_measured.burst, [], lane.run

        def alone(request, *given, **named):
            asked.append(request.get("concurrency", 1))
            return plain(request, *given, **named)

        for fails in (False, True):
            for left, places in ((15200.0, 1 if fails else 8), (7000.0, 1 if fails else 2), (6000.0, 1), (4500.0, 0), (None, 0)):  # by the figures of this stand-in: nine, two, one and none. And no reading at all
                for words in (("--one-queue",), ()):
                    with self.subTest((fails, left, words)):
                        measured = []

                        def reading(*given):
                            measured.append(1)  # noqa: B023 - called here and now
                            if fails:  # noqa: B023
                                raise OSError("the server went away")
                            return burst(*given)
                        together.clear()
                        asked.clear()
                        shutil.rmtree(self.root / "cache", ignore_errors=True)  # nothing is kept of the case before
                        name = "%s-%s-%d" % (fails, left, len(words))
                        with mock.patch.object(index.escalate, "free_mac_mib", lambda _seen: left if measured else 15200.0), mock.patch.object(index.at_once_measured, "burst", reading), mock.patch.object(lane, "run", alone):  # noqa: B023
                            code, said = run(name, "--unattended", "--measure-again", *words)
                        self.assertTrue(measured)
                        if not places:
                            self.assertEqual((code, together, asked, "capability index: %s" % (index.UNAVAILABLE if left is None else index.OVER_BUDGET + ": ") in said), (2, [], [], True), said)
                            continue
                        shared = [(4, places)] if words and places > 1 else []
                        self.assertEqual((code, together, asked), (0, shared, [] if shared else [places] * 4), said)
                        row, text = self.ran(name)[1]["components"][0], (self.root / name / "index-report.txt").read_text()
                        chosen = 1 if fails else 8  # nobody knows how fast this machine is then
                        capped = {"from": chosen, "to": places, "because": "less_memory_was_free_at_the_start"} if places < chosen and (shared or not words) else None
                        self.assertEqual((row["slots"], row["at_once_chosen"]["used"], row["at_once_chosen"].get("capped")), (places, places, capped))
                        self.assertEqual("GPQA Diamond %d instead of %d" % (places, chosen) in text, bool(capped))
                        self.assertEqual("GPQA Diamond %d instead of %d" % (places, chosen) in (self.root / name / "index-report.html").read_text(), bool(capped))

    def test_readings_that_rank_the_numbers_at_once_are_in_no_speed_and_no_time(self):
        run, _, _ = self.with_a_queue()
        found = {}
        for name, times in (("a", 1.0), ("b", 1000.0)):
            with mock.patch.object(index.at_once_measured, "burst", lambda _base, _sampler, count, *_: times * (100.0 * min(count, 8) - count)):  # noqa: B023 - called here and now
                self.assertEqual(run(name + "/one", "--measure-again")[0], 0)
            report = self.ran(name + "/one")[1]
            tried = [row.pop("at_once_chosen")["measurement"]["tried"] for row in report["components"]]
            self.assertEqual(max(one["tokens_per_second"] for one in tried[0]), times * 792)
            with mock.patch.object(index, "accelerator", lambda: "metal"), mock.patch.object(index.escalate, "mac_look", lambda: {"free": 5000.0, "others": 1000.0}):
                planned = self.said("plan", "--model", self.root / "model.gguf", "--sampler", "temperature=0.6,top_p=0.95", "--sampler-source", stable.made.CandidateFiveRunTests.SOURCE, "--output", self.root / name / "two")
            found[name] = {**report, "written": None}, (planned[0], planned[1].replace(str(self.root / name), "PLACE"))
        self.assertEqual(found["a"], found["b"])

    def test_a_level_that_the_model_does_not_have_is_refused_before_anything_is_asked(self):
        for words, sentence in ((("--thinking-levels", "low,high", "--thinking", "xhigh"), "has no level xhigh. --thinking takes highest, low, high, off"), (("--thinking", "high"), "nothing says which levels it has"),
                                (("--thinking-levels", "none", "--thinking", "off"), "does not think, so there is nothing to turn off"), (("--thinking-levels", "low,low"), "each once")):
            code, said = self.model_given("refused", *words)
            self.assertEqual((code, sentence in said, (self.root / "refused").exists()), (2, True, False), said)
        self.assertEqual(stable.WhatIsStoredAndShown.run_with_stand_ins(self)[0]("refused", "--thinking-levels", "low,high")[0], 2)  # without the page that says so
        self.assertIsNone(stable.parsed("run", "--index", CANDIDATE_16, "--model", "m", "--thinking", "off")[0])  # an index that says nothing of it

    def test_every_listed_model_says_how_it_thinks(self):
        for name, one in index.MODELS.items():
            if "reasoning" not in one:  # not declared, which a run says: test_capability_index_shortlist.py
                continue
            self.assertIsNone(index.reasoning_problem(one["reasoning"]), name)
            for wanted in (None, *(() if "no_off" in one["reasoning"] else ("off",))):  # what cannot be turned off: test_capability_index_shortlist.py
                lane._check_sampler(index.asked_to_think(index.load_model(name), wanted)["sampler"])
        self.assertEqual({name: index.asked_to_think(index.load_model(name), None)["thinking"]["level"] for name in ("lfm3-1.7b", "spark-x2.6-4b")}, {"lfm3-1.7b": "on", "spark-x2.6-4b": "high"})
        self.assertEqual(index.batch_folder(index.argparse.Namespace(tier="quick"), index.asked_to_think(index.load_model("lfm3-1.7b"), "off")), "index-runs/lfm3-1.7b-q4_k_m-v0.2-standard-thinking-off")
        listed = self.root / "listed.json"  # as a job of the worker writes one: the file is known by its digest
        listed.write_text(json.dumps({"label": "any", "path": "/m.gguf", "sha256": index.MODELS["spark-x2.6-4b"]["sha256"], "sampler": index.MODELS["spark-x2.6-4b"]["sampler"]}))
        self.assertEqual(index.load_model(str(listed))["reasoning"]["levels"], ["low", "high"])

    def test_replies_that_ran_out_are_counted_for_every_benchmark_by_where_the_limit_found_them(self):
        run = stable.WhatIsStoredAndShown.run_with_stand_ins(self)[0]
        plain = lane.run

        def cut(request, folder, cache, **named):
            report = plain(request, folder, cache, **named)
            for number, item in enumerate(report["items"][:3]):
                item.update(hit_token_cap=True, empty_answer=number < 2, reasoning_characters=900)
            for item in report["items"][3:]:
                item.update(hit_token_cap=False, empty_answer=False, reasoning_characters=900)
            stable.made.left_by_the_lane(folder, report, regrade=None)
            return report

        with mock.patch.object(lane, "run", cut):
            self.assertEqual(run("one", "--slots", "4")[0], 0)
        report = self.ran("one")[1]
        self.assertEqual({row["component"]: tuple(row["reply_budget"][key] for key in ("ran_out_of_tokens", "ran_out_while_thinking", "ran_out_while_answering")) for row in report["components"]}, dict.fromkeys(SHARED, (3, 2, 1)))
        self.assertEqual([(one["component"], one["ran_out"], one["of"], one["still_thinking"], one["answering"]) for one in report["index"]["ran_out"]], [(name, 3, 30 if name in ("ifbench", "livecodebench") else 50, 2, 1) for name in SHARED])
        self.assertIn("Cut off at the reply limit and graded as they stood: GPQA Diamond 3 of 50 (2 still thinking, 1 answering), MMLU-Pro 3 of 50", (self.root / "one/index-report.txt").read_text())
        self.assertIn("3 of 50 hit the reply limit, 2 still thinking", (self.root / "one/index-report.html").read_text())

    def test_the_context_is_the_same_in_a_queue_and_by_itself_also_with_a_limit_set_by_hand(self):
        run, together, _ = self.with_a_queue()
        words = ("--slots", "4", "--reply-limit", "gpqa_diamond=8192")
        self.assertEqual([run(name, *words, *more)[0] for name, more in (("queue", ("--one-queue",)), ("alone", ()))], [0, 0])
        contexts = [{one: json.loads((self.root / name / "runs" / one / "report.json").read_text())["identity"]["server"]["context_tokens"] for one in SHARED} for name in ("queue", "alone")]
        self.assertEqual(contexts, [dict.fromkeys(SHARED, 40960)] * 2)
        self.assertEqual((together, self.pooled("queue", "alone")[1]["separated"]), ([(4, 4)], []))
        code, said = run("larger", "--one-queue", "--slots", "4", "--reply-limit", "gpqa_diamond=65536")
        self.assertIn("not in one queue: GPQA Diamond, because its reply limit was set by hand and needs a larger context than the others have", said)
        self.assertEqual(together[1:], [(3, 4)])

    def test_the_first_lines_of_a_report_and_of_the_page(self):
        run = stable.WhatIsStoredAndShown.run_with_stand_ins(self)[0]
        code, said = run("one", "--slots", "4")
        text, page = ((self.root / "one" / name).read_text() for name in ("index-report.txt", "index-report.html"))
        self.assertEqual((code, text.splitlines()[0]), (0, "InferGrade capability index v0.2, experimental (%s): measured on this model file, on this machine" % V02), said)
        self.assertIn('<p class="eyebrow">InferGrade capability index v0.2 · experimental</p>', page)
        self.assertIn("\nExperimental. An interval covers", text)
        for word in ("candidate", "draft", "asked again", "escalat"):
            self.assertNotIn(word, (text + re.sub(r"<style>.*?</style>", "", page, flags=re.DOTALL)).lower())
        self.assertEqual(index.batch_folder(index.argparse.Namespace(tier="quick"), {"label": "m"}), "index-runs/m-v0.2-standard")
        self.assertEqual({key: value for key, value in deliver.described(index.read_run(self.root / "one"), index).items() if key in ("index", "tier", "reply_limits")}, {"index": V02, "tier": "quick"})

    def test_runs_of_candidate_16_are_read_as_they_were(self):
        run = stable.WhatIsStoredAndShown.run_with_stand_ins(self)[0]
        self.assertEqual(run("older", "--index", CANDIDATE_16, "--tier", "full", "--components", "gpqa_diamond,mmlu_pro")[0], 0)
        code, said = self.said("report", "--output", self.root / "older")
        self.assertEqual((said.splitlines()[0], "tier full" in said, "is read here with" in said), (
            "InferGrade capability index, experimental candidate (%s): measured on this model file, on this machine" % CANDIDATE_16, True, False), said)
        self.assertEqual(index.INDEX, V02)

    def test_plan_says_one_limit_and_no_second_asking(self):
        for kind in ("metal", "cuda", "cpu"):
            with mock.patch.object(index, "accelerator", lambda: kind):  # noqa: B023
                for tier in ("standard", "complete"):
                    code, said = self.said("plan", "--model", "spark-x2.6-4b", "--tier-name", tier)
                    self.assertEqual(code, 0, said)
                    self.assertIn("Every question is asked once, with the reply limit above.", said)
                    for words in ("escalate", "asked again", "re-ask", "last limit,", "65,536"):
                        self.assertNotIn(words, said)

    def test_the_word_standard_alone_is_refused_after_tier(self):
        args, said = stable.parsed("plan", "--model", "m", "--tier", "standard")
        self.assertEqual((args, "says two tiers of %s" % V02 in said, "asks 416" in said), (None, True, True), said)
        self.assertEqual([stable.parsed("run", "--model", "m", *words)[0].tier for words in ((), ("--tier-name", "standard"), ("--tier-name", "complete"), ("--tier", "quick"))], ["quick", "quick", "standard", "quick"])


class Migrating(v01.Runs):
    def at_level(self, folder, level):
        """This run's record with a level of reasoning, as a run under v0.2 writes one."""
        saved = json.loads((folder / "index-run.json").read_text())
        saved["setup"]["reasoning"] = {"asked": "highest", "level": level}
        (folder / "index-run.json").write_text(json.dumps(saved))
        return folder

    def test_nothing_of_an_earlier_index_carries_over_because_it_records_no_level(self):
        now = self.at_level(self.run_of("now", V02, "quick", ONCE, label="m"), index.TEMPLATES_OWN)
        older = self.run_of("older", CANDIDATE_16, "quick", ONCE, label="m")
        said, found = self.told(older, "--to", "v0.2")
        self.assertEqual([one["state"] for one in found["run"]["benchmarks"]], ["another measurement"] * 4)
        self.assertIn("reasoning: not recorded, now the_templates_default", said)
        self.said("pool", now, older, "--json", self.root / "pool.json")
        self.assertEqual([len(one["runs"]) for one in json.loads((self.root / "pool.json").read_text())["components"]], [1] * 4)
        code, said = self.said("compare", now, older)
        self.assertIn("left out of the differences", said)
        self.assertIn("reasoning that is not known to be the same", said)

    def test_what_carries_over_is_what_pool_takes_together(self):
        """Beside the level, a run of an earlier index is the same measurement where it asked once with 32,768 tokens, by itself and with the same context. Not where it asked again."""
        now = self.at_level(self.run_of("now", V02, "quick", ONCE, label="m"), index.TEMPLATES_OWN)
        for name, asked, limits, change, same in (("again", CANDIDATE_16, v01.SHORT, None, False), ("draft", DRAFT, v01.SHORT, None, False), ("once", CANDIDATE_16, ONCE, None, True), ("once-draft", DRAFT, ONCE, None, True),
                                                  ("queue", CANDIDATE_16, ONCE, lambda report: report["identity"].update(one_queue=True), False),
                                                  ("context", CANDIDATE_16, ONCE, lambda report: report["identity"]["server"].update(context_tokens=34816), False)):
            older = self.run_of(name, asked, "quick", limits, label="m", change={"gpqa_diamond": change} if change else None)
            self.at_level(older, index.TEMPLATES_OWN)
            state = self.told(older, "--to", "v0.2")[1]["run"]["benchmarks"][0]["state"]
            v01.as_one_definition(older, now)  # `pool` takes no two definitions together, and what else it goes by is what carries over
            self.said("pool", now, older, "--json", self.root / "pool.json")
            together = len(json.loads((self.root / "pool.json").read_text())["components"][0]["runs"]) == 2
            self.assertEqual((state == "carries over", together), (same, same), (name, state))

    def test_the_two_definitions_side_by_side(self):
        for older in ("candidate.16", "v0.1-stable-ids"):
            said, found = self.told("--from", older, "--to", "v0.2")
            self.assertEqual([one["same_number"] for one in found["indexes"]], [False, False])
            self.assertIn("reply limits: 8,192 then 32,768, now 32,768", said)
            rows = {row["component"]: row for row in found["benchmarks"]}
            self.assertEqual([rows[name]["status"] for name in (*SHARED, "tau2_retail", "scicode")], ["changed"] * 6)
            self.assertEqual({part["tier"]: [one["what"] for one in part["changed"]] for part in rows["gpqa_diamond"]["tiers"]}, {
                "quick": ["reply limits", "reasoning effort", "asked once with the last limit where the cards hold it"], "standard": ["reply limits", "reasoning effort"]})
            self.assertEqual([one["what"] for one in rows["tau2_retail"]["tiers"][-1]["changed"]], ["reasoning effort"])


if __name__ == "__main__":
    unittest.main()
