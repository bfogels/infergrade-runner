"""The capability index run: what it asks, and how it adds up what the lane reports.

No model, server or harness runs here. Reports are written by the test in the lane's shape.
"""

from __future__ import annotations

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import errno
import io
import itertools
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).resolve().parent)]
import capability_index as index  # noqa: E402
from infergrade import capability_index_deliver as delivery  # noqa: E402
import capability_index_batch as batch  # noqa: E402
import capability_index_definition as definition  # noqa: E402
from infergrade import capability_index_batches as batches  # noqa: E402
from infergrade import paired_difference  # noqa: E402
from infergrade import public_harness as lane  # noqa: E402
from infergrade import public_harness_automation as automation  # noqa: E402
from infergrade import public_harness_documents as documents  # noqa: E402
from infergrade import public_harness_tau2 as tau2  # noqa: E402
from candidate_16_is_current import setUpModule, tearDownModule  # noqa: E402, F401 - these tests are of that index
import test_public_harness_tau2 as conversations  # noqa: E402 - the lane's own way to make a conversation without a model

PREPARE = index.prepare  # the run's own preparation, for the classes below that put a stand-in in its place
FOUND = {"server": "/s", "server_sha256": "1" * 64, "model": "/m.gguf", "model_sha256": "2" * 64,
         "customer": "/c.gguf", "customer_sha256": "3" * 64, "customer_label": "spark-x2.6-4b-q4_k_m"}
# The quick tier asked 46 BBEH questions until candidate.3, and folders of that time are still read. The tests of the adding up
# keep their made-up runs on that panel: the arithmetic does not depend on which panel a tier names.
BBEH_46 = {"bbeh_mini": "bbeh-mini-46-v1"}
# A definition file is never edited. So a test that needs benchmarks to be what they were names the definition it means, and
# does not change when a benchmark is replaced: the tests of the machinery (what is asked, how a report adds up, how a run goes
# on) keep to candidate.4, and the tests of what candidate.5 brought keep to candidate.5. Only `DefinitionTests` and
# `TodaysIndexTests` go by whatever the current definition is.
EARLIER = "capability-index-v1.0-candidate.4"
CANDIDATE_5 = "capability-index-v1.0-candidate.5"
CANDIDATE_6 = "capability-index-v1.0-candidate.6"
MOST, AFTER_MOST = "The most a tier can write", "Not in these figures"  # where `plan`'s table of every tier begins, and the line that ends it


class WithTheEarlierDefinition:
    """Runs a class's tests with the index run working by the definition that the class names, and puts the current one back after."""

    DEFINITION = EARLIER

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        index.use(definition.load(cls.DEFINITION))

    @classmethod
    def tearDownClass(cls):
        index.use(definition.load())
        super().tearDownClass()


class WithCandidateFive(WithTheEarlierDefinition):
    DEFINITION = CANDIDATE_5


REAL_SERVER_FILES = index.server_files  # the runs of these tests have a stand-in for it
REAL_MODEL_FILE, REAL_FETCH = index.model_file, index.fetch


def lane_report(panel, metric, passed, tokens, limit, state="complete", slots=1, wall=100.0, thinking_left=0, unread=0, thought=None):
    """A report as the lane writes it, for `passed` right answers among replies of the given lengths."""
    ids = lane.load_panel(panel)["item_ids"]  # a report's rows carry the panel's own ids, in the panel's order
    items = [{"item_id": str(ids[number]) if number < len(ids) else str(number), "status": "graded", "output_tokens": length, "hit_token_cap": length >= limit, "inline_think_tag": number < thinking_left, "empty_answer": False,
              "grading_note": "invalid_response_format" if number >= len(tokens) - unread else None,
              "scores": {metric: 1.0 if number < passed else 0.0}} for number, length in enumerate(tokens)]
    total = len(ids)
    return {"state": state, "identity": {"panel_id": panel, "model": {"sha256": "2" * 64}, "limits": {"output_tokens_per_item": limit}, **({"concurrency": slots} if slots > 1 else {})},
            "thinking": {"verdict": "thinking_seen"}, "attempts": [{"outcome": "finished", "wall_seconds": wall}], "items": items,
            "summary": {"hit_token_cap": sum(item["hit_token_cap"] for item in items), "output_tokens": sum(tokens), "generation_seconds": wall,
                        "empty_answers": 0, "items_with_reasoning": len(items) if thought is None else thought,
                        "scores": {metric: {"passed": passed, "rate": passed / total, "wilson_95": index.wilson(passed, total)}} if state == "complete" else None}}


def regraded(folder, identical=True, authors=None):
    """What the lane's `rescore` leaves beside a finished run: a regrade that names the run's settings and its report as it is now."""
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    found = {"identity_sha256": report["identity_sha256"], "report_sha256": lane._digest(report), "harness_regrade_identical": identical, "authors_scorer_identical": authors}
    (folder / "rescore.json").write_text(json.dumps(found))
    return found


def sampled(report, request):
    """What the lane records of where a run sampled, for a server that does what it is asked."""
    on_card = bool(request["server"].get("sampling_on_card"))
    report["identity"]["server"] = {"sampling_on_card": True} if on_card else {}
    if on_card:
        report["sampling"] = {"asked": True, "ran_on": "card", "because": "asked", "requests": {}}


def served(folder, kind="f16"):
    """What a benchmark's server leaves beside its record: the line of its log that names the types of its KV cache. Returns the record's attempts, which say where to read."""
    (folder / "private").mkdir(parents=True, exist_ok=True)
    (folder / "private/server.log").write_text("0.00.284.356 I llama_kv_cache: size =  480.00 MiB ( 40960 cells,   6 layers,  1/1 seqs), K (%s):  240.00 MiB, V (%s):  240.00 MiB\n" % (kind, kind))
    return [{"asked": True, "server": {}, "server_log_start": 0}]


STARTS = itertools.count(1766000000)  # when an attempt began, as the lane records it: no two runs that were asked have one attempt


def left_by_the_lane(target, report, regrade=True, authors=None):
    """One component's folder as the lane leaves it: the report with the digest of its settings, which every report of the lane
    carries, and a regrade of that report. `regrade` says whether it gave the same grades; None leaves the folder without one."""
    target.mkdir(parents=True, exist_ok=True)
    for attempt in report["attempts"] if isinstance(report.get("attempts"), list) else ():
        attempt.setdefault("started_unix", next(STARTS))
    report.setdefault("identity_sha256", lane._digest(report.get("identity")))
    (target / "report.json").write_text(json.dumps(report), encoding="utf-8")
    if regrade is not None and report["state"] == "complete":
        regraded(target, regrade, authors)


class CandidateFiveDefinitionTests(WithCandidateFive, unittest.TestCase):
    """The index is one data file. What the run works with comes from it, and a file that does not hang together is refused.
    These are the tests of candidate.5 as it stands: `DefinitionTests` below has the current definition."""

    COUNTED = ["gpqa_diamond", "ifbench", "mrcr", "livecodebench", "tau2_retail"]  # in every index of the standard and the full tier
    SHOWN = ["mmlu_pro", "bbeh_mini", "scicode"]  # asked in the full tier, shown and never counted

    def test_the_run_asks_what_the_definition_says(self):
        found = definition.load(CANDIDATE_5)
        self.assertEqual((found["index"], found["protocol"], index.INDEX, index.PROTOCOL), (CANDIDATE_5, "reference_v1", CANDIDATE_5, "reference_v1"))
        self.assertEqual(index.index_of([])["definition_sha256"], found["sha256"])  # every report names the definition it was made with
        self.assertEqual(list(index.CATEGORIES), ["reasoning_and_knowledge", "context_and_instructions", "coding", "tool_use"])
        self.assertEqual(index.NOT_IN_THIS_RUN, {})  # every category has a counted benchmark
        sizes = {}
        for tier, panels in index.TIERS.items():
            for component, name in panels.items():  # every panel is one the lane has, of the benchmark, harness and metric the definition names
                panel, spec = lane.load_panel(name), index.COMPONENTS[component]
                self.assertEqual(panel["benchmark"], {"mrcr": "openai_mrcr", "livecodebench": "live_code_bench"}.get(component, component), (tier, component))
                self.assertEqual(panel["harness"], spec["harness"], (tier, component))
                self.assertIn(spec["metric"], lane.METRICS[panel["benchmark"]])
                self.assertEqual(spec["metric"] in lane._CONTINUOUS, bool(spec.get("continuous")))
                self.assertTrue(panel["benchmark"] in documents.SEVERAL_AT_ONCE or spec.get("one_at_a_time"), component)
                sizes[tier, component] = index.size_of(component, name)
        # The tiers as they were decided: the quick tier is the anchors only, and only the full tier asks what is merely shown.
        self.assertEqual({tier: {name: sizes[tier, name] for name in panels} for tier, panels in index.TIERS.items()}, {
            "quick": {"gpqa_diamond": 50, "ifbench": 30, "livecodebench": 30, "tau2_retail": 12},
            "standard": {"gpqa_diamond": 100, "ifbench": 100, "mrcr": 48, "livecodebench": 90, "tau2_retail": 36},
            "full": {"gpqa_diamond": 198, "ifbench": 300, "mrcr": 98, "livecodebench": 168, "tau2_retail": 114, "mmlu_pro": 200, "bbeh_mini": 115, "scicode": 83}})
        self.assertEqual(len(lane.load_panel(index.TIERS["full"]["scicode"])["item_ids"]), 20)  # 20 problems with 83 steps
        self.assertEqual(index.expected(), self.COUNTED)
        self.assertEqual([name for name, spec in index.COMPONENTS.items() if spec.get("diagnostic") and name in index.TIERS["full"]], self.SHOWN)
        self.assertEqual({tier: definition.left_out_by(found, tier) for tier in index.TIERS}, {"quick": ["mrcr"], "standard": [], "full": []})
        for name in self.COUNTED:  # each smaller panel is the start of the next; IFBench's two smaller ones are drawn from the complete one
            order = [lane.load_panel(index.TIERS[tier][name])["item_ids"] for tier in ("quick", "standard", "full") if name in index.TIERS[tier]]
            for small, large in zip(order, order[1:]):
                if name == "ifbench":
                    self.assertLessEqual(set(small), set(order[-1]))
                else:
                    self.assertEqual(small, large[:len(small)], name)
        # What runs only on request has one fixed panel and an option of its own. Terminal-Bench names its tasks on the command line.
        self.assertEqual(index.ON_REQUEST, {"bfcl_single": "bfcl-single-turn-40-v1", "bfcl": "bfcl-multi-turn-40-v1"})
        self.assertEqual([lane.load_panel(panel)["benchmark"] for panel in index.ON_REQUEST.values()], ["bfcl_single_turn", "bfcl_multi_turn"])
        self.assertEqual([index.flag_of(name) for name in found["on_request"]], ["bfcl_single_turn", "tool_use_diagnostic", "automation_bench", "terminal_bench"])
        # AutomationBench has a choice of three panels, which its option names. It is shown and not counted, with its second number beside the first.
        tasks = index.COMPONENTS["automation_bench"]
        self.assertEqual(found["on_request"]["automation_bench"]["panels"], {"12": "automation-bench-12-v1", "30": "automation-bench-30-v1", "102": "automation-bench-102-v1"})
        for size, panel in found["on_request"]["automation_bench"]["panels"].items():
            pinned = lane.load_panel(panel)
            self.assertEqual((pinned["benchmark"], pinned["harness"], len(pinned["item_ids"]), index.floor_of("automation_bench", panel)), (automation.BENCHMARK, tasks["harness"], int(size), 0.0))
            self.assertLessEqual(pinned["min_context_tokens"], tasks["context"])
        self.assertEqual((tasks["category"], tasks["diagnostic"], tasks["metric"], tasks["also_reported"], tasks["harness"], tasks["one_at_a_time"], tasks["context"], tasks["reply"],
                          tasks["replies_per_item"], index.unit_of("automation_bench")),
                         ("tool_use", True, automation.PASS, [automation.PARTIAL], automation.HARNESS, True, 65536, 8192, automation.TURNS, "task"))
        self.assertEqual(lane.METRICS[automation.BENCHMARK], (tasks["metric"], *tasks["also_reported"]))
        self.assertEqual(lane.harness_pins(lane.load_pins(), "automation")["python_min"], [3, 13])  # the note says so
        self.assertNotIn("automation_bench", index.expected())
        self.assertEqual(set(index.RUN_ORDER), set(index.COMPONENTS))
        self.assertLess(max(index.RUN_ORDER.index(name) for name in self.COUNTED), min(index.RUN_ORDER.index(name) for name in self.SHOWN))  # what counts is asked first
        # Written out in the file, short in the code; a diagnostic carries its reason.
        self.assertEqual((index.COMPONENTS["scicode"]["reply"], index.COMPONENTS["scicode"]["context"]), (16384, 49152))
        self.assertEqual(index.COMPONENTS["bfcl_single"]["floor_strata"], ("irrelevance", "live_irrelevance"))
        self.assertTrue(all(bool(one.get("diagnostic")) == bool(one.get("why_diagnostic")) for one in index.COMPONENTS.values()))
        # GPQA Diamond: its floor is in each panel file, and it may be asked several at once.
        # IFBench keeps 16,384 tokens for a reply, with the runs that showed why in its note, and its token figure says that it is a guess.
        following = index.COMPONENTS["ifbench"]
        self.assertEqual((following["reply"], following["tokens_guess"], definition.load(EARLIER)["components"]["ifbench"]["reply_limit_tokens"]), (16384, 11000, 16384))
        self.assertIn("had 11, a number that was not recorded, and 20 of the 30 replies cut off while the model was still thinking", following["note"])
        self.assertEqual(sorted(name for name, spec in index.COMPONENTS.items() if spec.get("tokens_guess_is_a_guess")), ["automation_bench", "gpqa_diamond", "ifbench", "livecodebench"])
        knowledge = index.COMPONENTS["gpqa_diamond"]
        self.assertEqual((knowledge["category"], knowledge["metric"], knowledge["reply"], bool(knowledge.get("one_at_a_time"))), ("reasoning_and_knowledge", "correct", 16384, False))
        self.assertEqual({index.floor_of("gpqa_diamond", index.TIERS[tier]["gpqa_diamond"]) for tier in index.TIERS}, {0.25})
        self.assertEqual({lane.load_panel(index.TIERS[tier]["gpqa_diamond"])["floor"] for tier in index.TIERS}, {knowledge["floor"]})
        # LiveCodeBench: the model's programs run in a sandbox and nowhere else, one problem at a time.
        coding = index.COMPONENTS["livecodebench"]
        self.assertEqual((coding["category"], coding["metric"], coding["model_code"], coding["one_at_a_time"], coding["reply"]), ("coding", "acc", "runs_in_a_sandbox", True, 16384))
        self.assertEqual([name for name, spec in index.COMPONENTS.items() if spec.get("model_code")], ["livecodebench"])
        # Tool use is counted with tau2 retail: whole conversations, one at a time, with a customer that the definition names.
        tools = index.COMPONENTS["tau2_retail"]
        self.assertEqual((tools["category"], bool(tools.get("diagnostic")), tools["conversations"], tools["needs_customer"], tools["one_at_a_time"], tools["context"]),
                         ("tool_use", False, True, True, True, 49152))
        self.assertEqual((index.CUSTOMER["model"], index.CUSTOMER["context_tokens"], index.CUSTOMER["threads"], index.CUSTOMER["memory_gb"]), ("spark-x2.6-4b", 16384, 4, 5))
        self.assertIn(index.CUSTOMER["model"], index.MODELS)  # a listed model, so its file is pinned
        self.assertEqual(found["customer"], definition.load(EARLIER)["customer"])  # the customer is as it was
        # Its floor is read from the panel: the tasks that pass when nothing is done, 0 of 12, 3 of 36 and 7 of 114.
        self.assertEqual([index.floor_of("tau2_retail", index.TIERS[tier]["tau2_retail"]) for tier in ("quick", "standard", "full")], [0.0, 3 / 36, 7 / 114])
        # MMLU-Pro's floor is named for each panel, also for the panels that only older run folders hold.
        self.assertEqual([index.floor_of("mmlu_pro", panel) for panel in ("mmlu-pro-28-v1", "mmlu-pro-compare-200-v1", "mmlu-pro-compare-1000-v1")], [0.1289, 0.1156, 0.1125])
        # What scores a floor, and how published numbers were made, are the definition's words for each benchmark.
        self.assertEqual({name: spec.get("without_the_skill", definition.GUESSING) for name, spec in index.COMPONENTS.items() if name in ("gpqa_diamond", "mrcr", "tau2_retail", "bfcl_single")},
                         {"gpqa_diamond": "guessing", "mrcr": "repeating any one of the eight answers", "tau2_retail": "doing nothing at all", "bfcl_single": "never calling a tool"})
        self.assertTrue(all(index.COMPONENTS[name].get("published_differs") for name in ("gpqa_diamond", "ifbench", "livecodebench", "tau2_retail", "mmlu_pro")))

    def test_the_count_of_model_cards_is_in_the_definition_with_its_date(self):
        found = definition.load(CANDIDATE_5)
        count = found["citation_count"]
        self.assertEqual((count["counted_on"], count["releases"], count["of"]), ("24 Dec 2026", 31, "open-weight releases since 14 Oct 2026"))
        self.assertEqual(count["cited_by"], {"automation_bench": 17, "gpqa_diamond": 11, "ifbench": 10, "livecodebench": 7, "mmlu_pro": 5, "scicode": 5, "mrcr": 2, "tau2_retail": 2, "bbeh_mini": 0})
        # Each benchmark carries its own line of the count and nothing else: no model is named that nobody checked.
        self.assertEqual(found["components"]["gpqa_diamond"]["cited_in_2026_cards"], ["24 Dec 2026: 11 of 31 open-weight releases since 14 Oct 2026"])
        self.assertEqual(found["components"]["bbeh_mini"]["cited_in_2026_cards"], ["24 Dec 2026: 0 of 31 open-weight releases since 14 Oct 2026"])
        for name, one in found["components"].items():
            self.assertEqual(one["cited_in_2026_cards"], [definition.cited_line(count, name)] if name in count["cited_by"] else [], name)
        self.assertIn("citation_count", found["retirement"])
        self.assertIn("candidate.5", found["changes"])
        self.assertEqual({name: text for name, text in found["changes"].items() if name != "candidate.5"}, definition.load(EARLIER)["changes"])

    def test_the_earlier_definitions_are_still_there_unchanged(self):
        # A report names its definition and that file's digest, so a file is never edited. Run folders made under them are still read.
        self.assertEqual(definition.load("capability-index-v1.0-candidate.3")["sha256"], "8ca10a8cd4de7d765b5be2a3fcc74a1c5e59dccf5a20f6ee943f044089a7ca1c")
        self.assertEqual(definition.load(EARLIER)["sha256"], "b5bf23cbfb44ab26e5ab463cb9e3b6379a4a9e65c48157bb66ea0ded507e1b61")
        self.assertEqual(definition.load(CANDIDATE_5)["sha256"], "d8501b044eceb56b52ebd35ff0bb2739417132691c9c5b42ffa7e33872b51beb")
        self.assertEqual(definition.load(CANDIDATE_6)["sha256"], "e60538b93c6f41eb25b8690e1f9306051122fefec90d759ce9c66b8a457c4438")
        # They say nothing of what scores a floor or how published numbers were made: those words were in the code then, and still reach them.
        earlier = definition.tables(definition.load(EARLIER))[0]
        self.assertEqual((earlier["tau2_retail"]["without_the_skill"], earlier["mrcr"]["without_the_skill"], earlier["bfcl_single"]["without_the_skill"]),
                         ("doing nothing at all", "repeating any one of the eight answers", "never calling a tool"))
        self.assertEqual(earlier["ifbench"]["published_differs"], "IFBench's authors run at temperature 0")
        self.assertNotIn("without_the_skill", earlier["mmlu_pro"])
        # Every component of an earlier definition is still one today, so no saved component is dropped from an older folder's report.
        for name in ("capability-index-v1.0-candidate.3", EARLIER, CANDIDATE_5):
            self.assertLessEqual(set(definition.load(name)["components"]), set(definition.load(definition.CURRENT)["components"]), name)

    def test_a_definition_that_does_not_hang_together_is_refused(self):
        good = json.loads((definition.FOLDER / (CANDIDATE_5 + ".json")).read_text())
        self.assertEqual(definition.problem_in(good, CANDIDATE_5), "")
        self.assertIn("not the definition", definition.problem_in(good, "capability-index-v9"))

        def broken(change):
            copy = json.loads(json.dumps(good))
            change(copy)
            return definition.problem_in(copy, CANDIDATE_5)

        self.assertIn("which the index does not have", broken(lambda d: d["components"]["ifbench"].update(category="speed")))
        self.assertIn("a diagnostic with the reason why", broken(lambda d: d["components"]["ifbench"].update(role="diagnostic")))
        self.assertIn("a diagnostic with the reason why", broken(lambda d: d["components"]["bfcl"].pop("why_diagnostic")))
        self.assertIn("does not say what it measures", broken(lambda d: d["components"]["mrcr"].pop("measures")))
        self.assertIn("is asked and is not a component", broken(lambda d: d["tiers"]["quick"]["panels"].update(automationbench="automationbench-1")))
        self.assertIn("in no tier and not on request", broken(lambda d: d["on_request"].pop("terminal_bench")))
        self.assertIn("both in a tier and on request", broken(lambda d: d["on_request"].update(ifbench={"flag": "--x"})))
        # A category must have something counted, or say why it has nothing: here tool use loses its counted benchmark and gains no reason.
        self.assertIn("needs a counted component, or the reason", broken(lambda d: d["components"]["tau2_retail"].update(role="diagnostic", why_diagnostic="x")))
        self.assertIn("needs a counted component, or the reason", broken(lambda d: d["categories"][3].update(no_counted_component="none yet")))
        self.assertIn("needs a counted component, or the reason", broken(lambda d: d["components"]["livecodebench"].update(role="diagnostic", why_diagnostic="x") or d["components"]["terminal_bench"].update(role="diagnostic", why_diagnostic="x")))
        # A benchmark that needs a customer needs the definition to name it, with all that a run has to know of it.
        self.assertIn("tau2_retail needs a customer model, and the definition has to name it", broken(lambda d: d.pop("customer")))
        for key in ("model", "context_tokens", "threads", "memory_gb", "why"):
            self.assertIn("needs a customer model", broken(lambda d: d["customer"].pop(key)), key)
        self.assertEqual(broken(lambda d: [d.pop("customer"), d["components"]["tau2_retail"].pop("needs_customer")] and None), "")
        # One floor for one panel: read from the panel, or named for it, not both, and read from the panel in one way.
        self.assertIn("tau2_retail takes its floor from the panel and names floors by panel as well",
                      broken(lambda d: d["components"]["tau2_retail"].update(floor_by_panel={"tau2-retail-12-v1": 0.1})))
        self.assertIn("gpqa_diamond takes its floor from the panel and names floors by panel as well",
                      broken(lambda d: d["components"]["gpqa_diamond"].update(floor_by_panel={"gpqa-diamond-50-v1": 0.3})))
        self.assertIn("gpqa_diamond takes its floor from the panel in two ways", broken(lambda d: d["components"]["gpqa_diamond"].update(floor_from_panel="floor")))
        # Programs that a model wrote run in a sandbox. No definition can ask for the open machine.
        self.assertEqual(broken(lambda d: d["components"]["livecodebench"].update(model_code="runs_on_this_machine")),
                         "livecodebench may run the model's programs in a sandbox and nowhere else: model_code can only be runs_in_a_sandbox")
        # A tier may leave a counted component out, as the quick tier leaves out MRCR. It may not leave out all of them.
        self.assertEqual(broken(lambda d: d["tiers"]["standard"]["panels"].pop("mrcr")), "")
        self.assertEqual(broken(lambda d: d["tiers"]["quick"].update(panels={"mmlu_pro": "mmlu-pro-28-v1"})), "the tier quick asks no counted component, so it has no index")
        # What runs on request with a fixed panel is brought by an option of its own.
        for flag in ("--tool-use-diagnostic", "tools", "--Tools", None):
            self.assertIn("bfcl_single runs on request, and needs a flag of its own", broken(lambda d: d["on_request"]["bfcl_single"].update(flag=flag)), flag)
        # With a choice of panels the option takes the choice, and an entry has one panel or a choice, not both.
        self.assertIn("automation_bench runs on request, and needs a flag of its own", broken(lambda d: d["on_request"]["automation_bench"].update(flag="--automation-bench")))
        self.assertEqual(broken(lambda d: d["on_request"]["automation_bench"].update(panel="automation-bench-12-v1")), "automation_bench runs on request with one panel or with a choice of several, not both")
        # The count of model cards and each benchmark's own line of it say the same.
        self.assertEqual(broken(lambda d: d["citation_count"]["cited_by"].update(automationbench=17)), "citation_count names automationbench, which is not a component")
        self.assertEqual(broken(lambda d: d["citation_count"]["cited_by"].update(gpqa_diamond=12)),
                         "gpqa_diamond does not say what citation_count says about it: 24 Dec 2026: 12 of 31 open-weight releases since 14 Oct 2026")
        self.assertEqual(broken(lambda d: d["components"]["terminal_bench"].update(cited_in_2026_cards=["Qwen3.5"])), "terminal_bench does not say what citation_count says about it: nothing")
        self.assertEqual(broken(lambda d: d.pop("citation_count") and None), "")  # a definition without a count, as the earlier ones are, is still one
        with self.assertRaises(definition.DefinitionError):
            definition.load("capability-index-v9")

    def test_the_index_can_be_read_as_a_tree(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(index.main(["describe"]), 0)
        text = out.getvalue()
        self.assertIn("capability-index-v1.0-candidate.5 (candidate)", text)
        self.assertIn("Tool use: Can it get something done with tools?", text)
        self.assertNotIn("no counted component", text)
        for words in ("  GPQA Diamond       counted\n", "  LiveCodeBench v6   counted\n", "  tau2 retail        counted\n", "  MMLU-Pro           diagnostic: it no longer tells the larger open models apart",
                      "  SciCode            diagnostic: it needs Docker", "quick gpqa-diamond-50-v1, standard gpqa-diamond-100-v1, full gpqa-diamond-198-v1",
                      "standard mrcr-8needle-32k-48-v1, full mrcr-8needle-32k-v1\n", "                     full mmlu-pro-compare-200-v1\n",
                      "cited in model cards, 24 Dec 2026: 11 of 31 open-weight releases since 14 Oct 2026", "on request, --bfcl-single-turn", "on request, --terminal-bench TASKS",
                      "  AutomationBench    diagnostic: it came into the lane on the day of this definition", "on request, --automation-bench TASKS (12, 30, 102)\n",
                      "Tier quick: The anchors only", "  counted and not asked in this tier: MRCR\nTier standard: A usable first number: every counted benchmark.\n",
                      "The customer of tau2 retail: spark-x2.6-4b, on the processor with 4 threads, a context of 16,384 tokens, about 5 GB of memory.",
                      "A benchmark is taken in when:"):
            self.assertIn(words, text)
        self.assertNotIn("quick mrcr", text)


def with_reply(sample, customer, place, **output):
    """Change how one reply of a made-up conversation ended, as the lane's own tests do."""
    events = [event for event in sample["events"] if event["event"] == "model" and (event.get("role") == "user") == customer]
    events[place]["output"]["choices"][0].update({name: value for name, value in output.items() if name == "stop_reason"})
    events[place]["output"]["usage"].update({name: value for name, value in output.items() if name != "stop_reason"})
    return sample


def tau2_report(samples, outcome="finished", limit=8192, wall=1200.0, panel="tau2-retail-12-v1"):
    """A report of tau2 retail as the lane writes one, for conversations in Inspect's log format.

    Nothing of it is made here: the lane's reader takes each conversation from the log, the lane's summary adds them up, and
    the identity is the lane's for the request that the index run sends. Only the names of the 12 tasks are stand-ins.
    """
    pinned = lane.load_panel(panel)
    request = index.request_for("tau2_retail", panel, index.MODELS["lfm3-1.7b"], FOUND, "cuda", 4, 1, limit, 12)
    with tempfile.TemporaryDirectory() as temporary, mock.patch.object(tau2, "_python", [Path(sys.executable)]):
        found = [tau2.facts(sample) for sample in samples]
        names = [sample["id"] for sample in samples] + ["not-asked-%d" % number for number in range(len(pinned["item_ids"]) - len(samples))]
        made = {"panel_id": "hand-made", "benchmark": tau2.BENCHMARK, "harness": "inspect", "item_ids": names, "strata": pinned["strata"], "min_context_tokens": 32768,
                "item_sha256": [one["item_sha256"] for one in found] + ["0" * 64] * (len(names) - len(samples)), "agent_sha256": found[0]["agent_sha256"][0]}
        conversations.write_log(Path(temporary) / "harness", samples)
        items = lane.ingest(Path(temporary) / "harness", "m", made, [], limit)
    summary = lane.summarize(items, lane.METRICS[tau2.BENCHMARK])
    state = "complete" if outcome == "finished" and summary["scores"] else "incomplete"
    if state != "complete":  # as the lane does: no score for a run that did not end as it should
        summary["scores"] = None
    return {"state": state, "model_label": "lfm3-1.7b-q4_k_m", "thinking": {"verdict": "thinking_observed"}, "attempts": [{"outcome": outcome, "wall_seconds": wall}],
            "identity": {"panel_id": panel, "model": {"sha256": "2" * 64}, "limits": request["limits"], "customer": tau2.identity(request, 4321)}, "items": items, "summary": summary,
            **({"caveats": lane.caveats(summary)} if lane.caveats(summary) else {}), **tau2.report_fields(pinned)}  # the floor under the score, as the lane writes it beside it


def twelve_conversations():
    """Twelve conversations of the quick tier: nine pass, three fail. What can make a pass or a fail doubtful is in there once each."""
    talk, failed = conversations.talk, "The retail database does not match the expected state."
    samples = [talk(str(number)) for number in range(5)]
    samples.append(with_reply(talk("5"), False, 1, stop_reason="max_tokens", output_tokens=8192))  # a reply of the model cut off, and still a pass
    samples.append(with_reply(talk("6"), False, 0, stop_reason="max_tokens", output_tokens=8192))
    samples.append(with_reply(talk("7"), True, 0, stop_reason="max_tokens", output_tokens=tau2.REPLY_LIMIT))  # a reply of the customer cut off
    samples.append(talk("8", rounds=(("Can I return this?", [], "No, the policy does not allow it."),)))  # passed without any tool call
    samples.append(talk("9", score="I", why=failed))
    samples.append(talk("10", score="I", why="The agent did not communicate the required information."))
    # The lane's limit of 200 replies struck: the harness grades the conversation as it stands and drops the turn.
    samples.append(talk("11", rounds=(("Go on.", [["find_user", {"name": "Ann"}]] * 5, None),), last=None, limit="turn", score="I", why=failed))
    return samples


class PlanTests(WithTheEarlierDefinition, unittest.TestCase):
    def test_every_tier_names_pinned_panels_of_the_right_benchmark_and_grows(self):
        sizes = {}
        for tier, panels in index.TIERS.items():
            # Terminal-Bench and the tool-use diagnostic are in no tier: they run only on request.
            self.assertEqual(set(panels), {name for name, spec in index.COMPONENTS.items() if not spec.get("agent") and name not in index.ON_REQUEST})
            for component, name in panels.items():
                panel = lane.load_panel(name)
                self.assertEqual(panel["benchmark"], {"mrcr": "openai_mrcr", "bfcl_single": "bfcl_single_turn"}.get(component, component))
                self.assertEqual(panel["harness"], index.COMPONENTS[component]["harness"])
                self.assertIn(index.COMPONENTS[component]["metric"], lane.METRICS[panel["benchmark"]])
                self.assertEqual(index.COMPONENTS[component]["metric"] in lane._CONTINUOUS, bool(index.COMPONENTS[component].get("continuous")))
                self.assertTrue(panel["benchmark"] in documents.SEVERAL_AT_ONCE or index.COMPONENTS[component].get("one_at_a_time"))
                sizes[tier, component] = len(panel["item_ids"])
        for component in index.TIERS["quick"]:
            self.assertLess(sizes["quick", component], sizes["standard", component])
            self.assertLess(sizes["standard", component], sizes["full", component])

    def test_the_mid_sized_panels_are_parts_of_the_complete_ones(self):
        for part, whole in (("ifbench-100-v1", "ifbench-300-v1"), ("bbeh-mini-115-v1", "bbeh-mini-460-v1"), ("mmlu-pro-compare-200-v1", "mmlu-pro-compare-1000-v1"),
                            ("mrcr-8needle-32k-24-v1", "mrcr-8needle-32k-48-v1"), ("mrcr-8needle-32k-48-v1", "mrcr-8needle-32k-v1"), ("scicode-20-v1", "scicode-59-v1"),
                            ("bfcl-single-turn-40-v1", "bfcl-single-turn-120-v1"), ("bfcl-single-turn-120-v1", "bfcl-single-turn-360-v1")):
            small, large = lane.load_panel(part), lane.load_panel(whole)
            self.assertLessEqual(set(small["item_ids"]), set(large["item_ids"]))
            order = [large["item_ids"].index(item) for item in small["item_ids"]]
            self.assertEqual(order, sorted(order))
            for listed in ("item_sha256", "sent_sha256", "strata"):
                if listed in large:
                    self.assertEqual(small[listed], [large[listed][position] for position in order])
        tasks = lane.load_panel("bbeh-mini-115-v1")["strata"]
        self.assertEqual({tasks.count(task) for task in set(tasks)}, {5})

    def test_a_request_is_one_the_lane_accepts_and_names_its_load_only_when_asked(self):
        model = index.MODELS["spark-x2.6-4b"]
        for slots in (1, 4):
            request = index.request_for("ifbench", "ifbench-100-v1", model, FOUND, "cuda", slots, 1, 16384, 12)
            checked = lane.validate_request(request)
            self.assertEqual(checked["protocol"], "reference_v1")
            self.assertEqual(checked["server"]["context_tokens"], 16384 + index.PROMPT_ROOM)
            self.assertEqual(request.get("concurrency"), None if slots == 1 else 4)
            self.assertIsNone(documents.with_load(checked, lane.load_panel("ifbench-100-v1"))[1])
        # llama-server rounds a slot's context up to a multiple of 256, and the lane refuses a server that reports another figure.
        self.assertEqual([index.context_for(reply) for reply in (64, 1024, 8192, 16384, 32768, 5000)], [9216, 9216, 16384, 24576, 40960, 13312])
        self.assertEqual(index.request_for("mmlu_pro", "mmlu-pro-28-v1", model, FOUND, "cpu", 1, 1, 8192, 1)["server"]["gpu_layers"], 0)
        # A long conversation gets a context for its length, with room for a model's own tokenizer, and is asked alone.
        long = index.request_for("mrcr", "mrcr-8needle-32k-24-v1", model, FOUND, "cuda", 4, 1, 8192, 12)
        longest = max(lane.load_panel("mrcr-8needle-32k-24-v1")["prompt_tokens"])
        self.assertNotIn("concurrency", long)
        self.assertGreaterEqual(long["server"]["context_tokens"], int(1.2 * longest) + 8192)
        self.assertEqual(long["server"]["context_tokens"] % 1024, 0)
        lane.validate_request(long)
        # SciCode holds a whole problem in one conversation, and its limits count steps, not problems.
        code = index.request_for("scicode", "scicode-20-v1", model, FOUND, "cuda", 4, 1, 8192, 12)
        self.assertEqual((code["server"]["context_tokens"], code["limits"]["total_output_tokens"], "concurrency" in code), (49152, (83 + 8) * 8192, False))
        lane.validate_request(code)
        # A sampler that draws nothing takes no seed.
        greedy = {**model, "sampler": {"settings": {"temperature": 0.0}, "source": model["sampler"]["source"]}}
        self.assertNotIn("seed", index.request_for("ifbench", "ifbench-30-v1", greedy, FOUND, "metal", 1, 1, 16384, 1))

    def test_a_conversation_with_a_customer_is_asked_as_the_lane_wants_it(self):
        model = index.MODELS["minicpm5-15b-a2.5b"]
        request = index.request_for("tau2_retail", "tau2-retail-12-v1", model, FOUND, "cuda", 4, 1, 8192, 12)
        checked = lane.validate_request(request)
        # The customer is the definition's: its file, its context and its threads. The lane refuses these panels without one.
        self.assertEqual(checked["customer"], {"label": "spark-x2.6-4b-q4_k_m", "path": "/c.gguf", "sha256": "3" * 64, "context_tokens": 16384, "threads": 4})
        self.assertIsNone(tau2.request_problem(checked, lane.load_panel("tau2-retail-12-v1")))
        self.assertIn("needs a customer", tau2.request_problem({key: value for key, value in checked.items() if key != "customer"}, lane.load_panel("tau2-retail-12-v1")))
        # One conversation at a time, in the context the panel needs, and with room in the run's limit for the 60 replies a conversation may take.
        self.assertEqual(("concurrency" in request, checked["server"]["context_tokens"], lane.load_panel("tau2-retail-12-v1")["min_context_tokens"]), (False, 32768, 32768))
        self.assertEqual((checked["limits"]["output_tokens_per_item"], checked["limits"]["total_output_tokens"]), (8192, (12 * 60 + 8) * 8192))
        # No other component gets a customer, which the lane would refuse there.
        for component, panel in index.TIERS["quick"].items():
            if component != "tau2_retail":
                self.assertNotIn("customer", index.request_for(component, panel, model, FOUND, "cuda", 4, 1, 8192, 12), component)

    def test_the_customer_needs_memory_beside_the_model_and_a_small_machine_is_told(self):
        large, small = index.MODELS["minicpm5-15b-a2.5b"], index.MODELS["lfm3-1.7b"]  # files of 9.1 and about 1.2 GB
        said = "this machine has 16 GB of memory, and the customer model beside this model needs about 19 GB"

        def room(kind, model, memory, shared=False):
            with mock.patch.object(index, "memory_gb", return_value=memory):
                return index.customer_problem(kind, model, shared)

        # A Mac or a processor holds the model under test in the same memory: 5 GB for the customer, 1.2 times the file, 4 GB for the system.
        self.assertEqual(room("metal", large, 16.0), said)
        self.assertEqual(room("cpu", large, 16.0), said)
        self.assertIsNone(room("metal", large, 24.0))
        self.assertIsNone(room("metal", small, 16.0))
        # On NVIDIA cards the model is elsewhere, so 9 GB are enough, whatever the model's size.
        self.assertIsNone(room("cuda", large, 64.0))
        self.assertIsNone(room("cuda", large, 9.0))
        self.assertEqual(room("cuda", large, 8.0), "this machine has 8 GB of memory, and the customer model beside this model needs about 9 GB")
        # A run that shares the machine leaves room for the other run's customer as well.
        self.assertIsNone(room("cuda", large, 14.0, shared=True))
        self.assertEqual(room("cuda", large, 13.0, shared=True), "this machine has 13 GB of memory, and the customer model beside this model and another run's customer needs about 14 GB")
        self.assertIsNone(room("metal", large, None))  # a machine that does not say how much it has is not refused
        self.assertGreater(index.memory_gb(), 1)

        # As with Docker: left out with a line when the tier brings it, refused when it was asked for by name.
        def planned(memory, *words, kind="metal"):
            out = io.StringIO()
            with redirect_stdout(out), redirect_stderr(out), mock.patch.object(index, "docker_ready", return_value=True), mock.patch.object(index, "accelerator", return_value=kind), \
                    mock.patch.object(index, "memory_gb", return_value=memory):
                return index.main(["plan", "--model", "minicpm5-15b-a2.5b", *words]), out.getvalue()

        code, text = planned(16.0)
        self.assertEqual(code, 0)
        self.assertIn("tau2 retail is left out and tool use is not measured: " + said, text)
        self.assertNotIn("tau2-retail-12-v1", text)
        self.assertNotIn("customer model (", text)  # nothing of it would be fetched
        code, text = planned(16.0, "--components", "ifbench,tau2_retail")
        self.assertEqual((code, text.strip().splitlines()[-1]), (2, "capability index: tau2 retail needs a second model as the customer, and " + said))
        code, text = planned(16.0, "--components", "ifbench")
        self.assertEqual((code, "left out" in text), (0, False))
        # A definition whose customer is no listed model is refused before anything else is done, in plan as in run.
        with mock.patch.dict(index.CUSTOMER, {"model": "some-other-model"}):
            code, text = planned(64.0)
        self.assertEqual((code, text.strip().splitlines()[-1]),
                         (2, "capability index: the index's definition names some-other-model as the customer, which is not a listed model with a pinned file"))
        # With room, the plan says who plays the customer and what that needs, and counts a conversation's tokens as a conversation's.
        code, text = planned(64.0, kind="cuda")
        self.assertEqual(code, 0)
        self.assertIn("tau2 retail        tau2-retail-12-v1                      12            8,192 120,000\n", text)  # 12 conversations of about 10,000 tokens, not 12 replies
        self.assertIn("tau2 retail is whole conversations with a customer, one at a time. A second model plays the customer: spark-x2.6-4b-q4_k_m, on the processor with 4 threads,\n"
                      "in about 5 GB of memory beside the model.", text)
        self.assertIn("Downloads that a run here still needs: the model (9.1 GB), the customer model (2.6 GB), the pinned llama-server, about 1.2 GB of benchmark tools.", text)
        code, text = planned(64.0, "--tool-use-diagnostic", kind="cuda")
        self.assertIn("BFCL multi-turn    bfcl-multi-turn-40-v1                  40            8,192 600,000\n", text)
        self.assertIn("BFCL multi-turn is a diagnostic: shown beside the index, never counted. Each of its replies reads the whole conversation again.", text)
        # When the model under test is the customer's own file, it is fetched once.
        out = io.StringIO()
        with redirect_stdout(out), mock.patch.object(index, "docker_ready", return_value=True), mock.patch.object(index, "accelerator", return_value="cuda"), \
                mock.patch.object(index, "memory_gb", return_value=64.0):
            self.assertEqual(index.main(["plan", "--model", "spark-x2.6-4b"]), 0)
        self.assertIn("Downloads that a run here still needs: the model (2.6 GB), the pinned llama-server, about 1.2 GB of benchmark tools.", out.getvalue())

    def test_a_large_file_is_asked_fewer_questions_at_once(self):
        self.assertEqual(index.default_slots("cuda", index.MODELS["spark-x2.6-4b"]), 4)
        self.assertEqual(index.default_slots("cuda", index.MODELS["ornith-1.5-35b-a3b"]), 2)
        self.assertEqual(index.default_slots("metal", index.MODELS["spark-x2.6-4b"]), 1)
        self.assertEqual(index.default_slots("cuda", {"path": "/no/such/file.gguf"}), 4)

    def test_every_listed_model_has_a_pinned_file_and_a_quoted_sampler(self):
        for name, model in index.MODELS.items():
            self.assertRegex(model["sha256"], r"^[0-9a-f]{64}$")
            self.assertTrue(model["url"].startswith("https://huggingface.co/") and "/resolve/" in model["url"], name)
            lane._check_sampler(model["sampler"])

    def test_a_listed_models_top_k_is_the_one_its_makers_state(self):
        """Read from the cards at the pinned revisions. MiniCPM5 names none for thinking mode, so it is sent as off."""
        sent = {name: lane.sampler({"protocol": index.PROTOCOL, "sampler": model["sampler"]})["top_k"] for name, model in index.MODELS.items()}
        self.assertEqual(sent, {"lfm3-1.7b": 50, "spark-x2.6-4b": 0, "minicpm5-15b-a2.5b": 0, "ornith-1.5-35b-a3b": 20,
                                # Of the shortlist: Cascade's card has -1, which it calls disabled. Minico's and Bolt's name none. The others name the number.
                                "minico-m2.1-1.7b": 0, "sage-a1.5-27b": 20, "llm-jp-4.2-8b-thinking": 64, "cascade-3-30b-a3b": 0, "cascade-3-30b-a3b-q4_0": 0, "muse-glimmer-1.5-30b": 64, "nanbeige4.3-3b": 20,
                                "qwen4-35b-a3b": 20, "qwen4-35b-a3b-q3_k_m": 20, "flint-1.1": 20, "flint-1.1-ud-q3_k_xl": 20, "ternary-bonsai-2.5-27b": 20, "nemotron-3.5-bolt-e2b": 0,
                                # NemoChonk's and OpenFrogNano's cards name none.
                                "agent-venus-35b-a3b": 20, "nemochonk-nano-95b-a7b-ud-q2_k_xl": 0, "muse-glimmer-1.5-30b-q3_k_m": 64, "openfrognano-4b": 0, "medgemma-2-26b-a4b": 64, "medgemma-2-e4b": 64,
                                "apriel-agent-26b-a4b": 64, "s5-nano": 20,
                                # Second files of three models, each with the card of the first.
                                "nanbeige4.3-3b-q8_0": 20, "cascade-3-30b-a3b-q8_0": 0, "nemochonk-nano-95b-a7b-ud-iq2_xxs": 0})
        self.assertNotIn("top_k", index.MODELS["minicpm5-15b-a2.5b"]["sampler"]["settings"])

    def test_a_gguf_file_takes_its_sampler_from_the_command_line(self):
        source = index.MODELS["spark-x2.6-4b"]["sampler"]["source"]
        with tempfile.TemporaryDirectory() as temporary:
            file = Path(temporary) / "My Model.Q4_K_M.gguf"
            file.write_bytes(b"gguf")
            model = index.load_model(str(file), "temperature=0.6, top_p=0.95,top_k=20", source)
            self.assertEqual((model["label"], model["sampler"]["settings"], model["cards"]), ("my-model.q4_k_m", {"temperature": 0.6, "top_p": 0.95, "top_k": 20}, "0"))
            lane._check_sampler(model["sampler"])
            self.assertEqual(index.load_model(str(file), "temperature=1", source, "other-name")["label"], "other-name")
            for sampler, link in ((None, None), ("temperature=0.6", None), ("warm", source)):
                with self.assertRaises(index.IndexError_):
                    index.load_model(str(file), sampler, link)
            out = io.StringIO()
            with redirect_stdout(out), mock.patch.object(index, "docker_ready", return_value=False):
                self.assertEqual(index.main(["plan", "--model", str(file), "--sampler", "temperature=0.6", "--sampler-source", source]), 0)
            self.assertIn("my-model.q4_k_m, tier quick", out.getvalue())

    def test_plan_prints_every_component_without_touching_anything(self):
        out = io.StringIO()
        with redirect_stdout(out), mock.patch.object(index, "docker_ready", return_value=True):
            self.assertEqual(index.main(["plan", "--model", "spark-x2.6-4b", "--tier", "standard", "--reply-limit", "ifbench=32768"]), 0)
        text = out.getvalue()
        for word in ("ifbench-100-v1", "mmlu-pro-compare-200-v1", "bbeh-mini-115-v1", "mrcr-8needle-32k-48-v1", "scicode-20-v1", "32,768"):
            self.assertIn(word, text)
        with mock.patch.object(index, "docker_ready", return_value=True):
            self.assertEqual(index.main(["plan", "--model", "spark-x2.6-4b", "--reply-limit", "nothing=1"]), 2)

    def test_the_server_is_unpacked_once_and_a_folder_in_use_is_never_written_over(self):
        import hashlib
        import tarfile
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "pack/build/bin").mkdir(parents=True)
            (root / "pack/build/bin/llama-server").write_bytes(b"server")
            (root / "pack/build/bin/libllama.dylib").write_bytes(b"library")
            archive = root / "runtime.tar.gz"
            with tarfile.open(archive, "w:gz") as bundle:
                bundle.add(root / "pack/build", arcname="build")
            digest, folder = hashlib.sha256(archive.read_bytes()).hexdigest(), root / "files/runtime"
            folder.parent.mkdir()
            server = index.unpacked_server(archive, folder, digest)
            self.assertEqual((server, server.read_bytes()), (folder / "build/bin/llama-server", b"server"))
            before = {path: path.stat().st_ino for path in (folder / "build").rglob("*") if path.is_file()}
            # A second run, and one from a version of this command that left no note, find the same files and write nothing.
            self.assertEqual(index.unpacked_server(archive, folder, digest), server)
            (folder / ".infergrade-unpacked.json").unlink()
            with mock.patch.object(index.packet, "unpack_server", side_effect=AssertionError("unpacked again")):
                self.assertEqual(index.unpacked_server(archive, folder, digest), server)
            self.assertEqual({path: path.stat().st_ino for path in before}, before)
            self.assertEqual(json.loads((folder / ".infergrade-unpacked.json").read_text())["archive_sha256"], digest)
            (folder / "build/bin/libllama.dylib").write_bytes(b"another")
            with self.assertRaisesRegex(index.IndexError_, "another or a damaged copy"):
                index.unpacked_server(archive, folder, digest)
            (folder / "build/bin/libllama.dylib").write_bytes(b"library")
            # A changed file is refused, not repaired in place.
            (folder / ".infergrade-unpacked.json").unlink()
            (folder / "build/bin/libllama.dylib").write_bytes(b"another")
            with self.assertRaisesRegex(index.IndexError_, "another or a damaged copy"):
                index.unpacked_server(archive, folder, digest)
            self.assertEqual((folder / "build/bin/libllama.dylib").read_bytes(), b"another")

    def test_two_runs_at_once_each_get_their_own_harness_folder(self):
        with mock.patch.dict(index.os.environ, {"INFERGRADE_HARNESS_CACHE_DIR": "/c/harness"}):
            self.assertEqual(index.cache_for("0", False), lane.default_cache())
            self.assertEqual(index.cache_for(None, True), lane.default_cache())
            first, second = index.cache_for("0", True), index.cache_for("1", True)
            self.assertEqual((first.name, second.name, first.parent), ("harness-cards-0", "harness-cards-1", lane.default_cache().parent))
            self.assertEqual(index.cache_for("0,1", True).name, "harness-cards-0-1")

    def test_the_lane_starts_beside_another_run_only_when_told(self):
        busy = {"system": "Linux", "pressure_level": None}
        with mock.patch.object(lane, "competing_benchmark", return_value=True):
            self.assertIn("another local model server", lane.readiness_problem(busy, lane.competing_benchmark()))
            self.assertIsNone(lane.readiness_problem(busy, False and lane.competing_benchmark()))
        import inspect
        self.assertIs(inspect.signature(lane.run).parameters["beside_others"].default, False)

    def test_terminal_bench_runs_only_on_request_and_only_where_it_can(self):
        from infergrade import agent_tasks
        model, arguments = index.MODELS["spark-x2.6-4b"], ["plan", "--model", "spark-x2.6-4b", "--terminal-bench", "sample_12"]
        request = index.request_for("terminal_bench", index.TERMINAL_BENCH + "sample_12", model, FOUND, "cuda", 4, 1, 8192, 12)
        checked = agent_tasks.validate_request(request)
        self.assertEqual((checked["tasks"], checked["trials"], checked["protocol"], checked["server"]["context_tokens"]), ("sample_12", 1, "reference_v1", 65536))
        self.assertEqual(checked["limits"]["total_output_tokens"], 12 * 208 * 8192)  # room for the agent's summaries and second asks
        self.assertEqual([index.size_of("terminal_bench", index.TERMINAL_BENCH + name) for name in ("sample_12", "sample_30", "all", "path-tracing")], [12, 30, 89, 1])
        out = io.StringIO()
        with redirect_stdout(out), mock.patch.object(index, "docker_ready", return_value=True):
            with mock.patch.object(index.platform, "system", return_value="Linux"), mock.patch.object(index.platform, "machine", return_value="x86_64"):
                self.assertEqual(index.main(arguments), 0)
                self.assertEqual(index.main(arguments[:-1] + ["no-such-task"]), 2)
            with mock.patch.object(index.platform, "system", return_value="Darwin"), mock.patch.object(index.platform, "machine", return_value="arm64"):
                self.assertEqual(index.main(arguments), 2)
        self.assertIn("terminal-bench-2.1:sample_12", out.getvalue())
        self.assertIn("each task runs until it is done or its own time is up", out.getvalue())
        with redirect_stdout(io.StringIO()), mock.patch.object(index, "docker_ready", return_value=False), \
                mock.patch.object(index.platform, "system", return_value="Linux"), mock.patch.object(index.platform, "machine", return_value="x86_64"):
            self.assertEqual(index.main(arguments), 2)  # asked for by name, so not quietly left out

    def test_the_quickest_components_are_asked_first_and_the_report_keeps_the_index_order(self):
        self.assertEqual(set(index.RUN_ORDER), set(index.COMPONENTS))
        args = index.argparse.Namespace(tier="standard", components=None, terminal_bench=None, tool_use_diagnostic=True)
        with mock.patch.object(index, "docker_ready", return_value=True):
            self.assertEqual(list(index.chosen(args)), ["mmlu_pro", "bfcl_single", "ifbench", "mrcr", "tau2_retail", "scicode", "bbeh_mini", "bfcl"])
            args.components = "bbeh_mini,ifbench,bfcl"  # an order that is named is kept
            self.assertEqual(list(index.chosen(args)), ["bbeh_mini", "ifbench", "bfcl"])

    def test_a_flag_and_the_list_of_components_must_agree(self):
        linux = (mock.patch.object(index.platform, "system", return_value="Linux"), mock.patch.object(index.platform, "machine", return_value="x86_64"))
        base = ["plan", "--model", "spark-x2.6-4b"]
        with redirect_stdout(io.StringIO()) as out, mock.patch.object(index, "docker_ready", return_value=True), linux[0], linux[1]:
            self.assertEqual(index.main(base + ["--terminal-bench", "sample_12", "--components", "ifbench"]), 2)       # the flag would be dropped
            self.assertEqual(index.main(base + ["--tool-use-diagnostic", "--components", "ifbench"]), 2)
            self.assertEqual(index.main(base + ["--components", "ifbench,terminal_bench"]), 2)                         # named without its flag
            self.assertEqual(index.main(base + ["--components", "bfcl"]), 2)
            self.assertEqual(index.main(base + ["--terminal-bench", "sample_12", "--components", "ifbench,terminal_bench"]), 0)
            self.assertEqual(index.main(base + ["--tool-use-diagnostic", "--components", "bfcl"]), 0)
        self.assertNotIn("mmlu-pro-28-v1", out.getvalue())

    def test_a_component_that_cannot_be_prepared_does_not_stop_the_others(self):
        panels = {"ifbench": "ifbench-30-v1", "mrcr": "mrcr-8needle-32k-24-v1", "scicode": "scicode-6-v1"}
        with mock.patch.object(index.lane, "prepare", return_value=Path("/home")) as harness, \
                mock.patch.object(index.scicode, "prepare", side_effect=lane.HarnessError("Docker has less than 8 GB")):
            self.assertEqual(index.prepare(panels, lambda line: None), {"scicode": "could not be prepared: Docker has less than 8 GB"})
        # Both harnesses' tools are installed first, then the data of each benchmark that is asked. MRCR's panel has a file of its own.
        self.assertEqual([call.kwargs for call in harness.call_args_list],
                         [{"name": "evalscope", "benchmarks": ()}, {"name": "inspect", "benchmarks": ()},
                          {"name": "evalscope", "panels": (), "benchmarks": ("ifbench",)},
                          {"name": "evalscope", "panels": ("mrcr-8needle-32k-24-v1",), "benchmarks": ("openai_mrcr",)}])
        self.assertEqual({call.args[1] for call in harness.call_args_list}, {None})  # no Python was named, so the lane looks for one
        # A Python named with --python is the one every harness is built with.
        with mock.patch.object(index.lane, "prepare", return_value=Path("/home")) as harness:
            self.assertEqual(index.prepare({"ifbench": "ifbench-30-v1", "mrcr": "mrcr-8needle-32k-24-v1"}, lambda line: None, python="/opt/python3.12"), {})
        self.assertEqual([call.args[1] for call in harness.call_args_list], ["/opt/python3.12"] * 3)

    def test_without_git_or_with_a_git_that_does_not_answer_the_version_is_unknown(self):
        import subprocess
        for fault in (FileNotFoundError(2, "No such file or directory: 'git'"), subprocess.TimeoutExpired("git", 60), PermissionError(13, "git")):
            with mock.patch.object(index.subprocess, "run", side_effect=fault):
                self.assertIsNone(index.commit(), fault)
        self.assertIn("Runner    unknown", index.text_report({"index": {"index": "x", "value": None}, "components": [], "setup": {
            "model": {"label": "m", "sha256": "2" * 64}, "machine": {"gpus": [], "system": "Linux"}, "tier": "quick", "seed": 1, "slots": 1, "cards": None, "runtime": "llama", "commit": None}}))

    def test_a_machine_without_a_python_for_the_benchmark_tools_is_told_what_to_do(self):
        import subprocess
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary)
            refuse = mock.patch.object(index.lane, "_python_for", side_effect=lane.HarnessError("the harness needs Python 3.11 to 3.13; pass one with --python"))
            # Stock Ubuntu 22.04: python3 is 3.10 and there is no newer one. The sentence says what is there, what will do, and how to name it.
            with refuse, mock.patch.object(index.sys, "version_info", (3, 10, 12, "final", 0)):
                said = index.harness_python_problem({"inspect", "evalscope"}, None, cache)
            self.assertEqual(said, "the benchmark tools (EvalScope) need Python 3.11 to 3.13 to be installed, and the Python that runs this command is 3.10 "
                                   "and there is no python3.11, python3.12 or python3.13 on the PATH. Any Python 3.11 to 3.13 will do, and it need not be the "
                                   "system's python3. Install one and run this again, or give the path of one that is there: --python /path/to/python3.13")
            # A --python that is too old, or no Python at all, is named as what it is.
            with refuse, mock.patch.object(index, "python_version", return_value="3.10"):
                self.assertIn("and --python /usr/bin/python3 is Python 3.10. Any Python 3.11 to 3.13 will do", index.harness_python_problem({"inspect"}, "/usr/bin/python3", cache))
            with refuse:
                self.assertIn("and --python /no/such/python is not a Python that runs.", index.harness_python_problem({"inspect"}, "/no/such/python", cache))
                self.assertIn("the benchmark tools (Harbor) need Python 3.12 to 3.13", index.harness_python_problem({"harbor"}, None, cache))
            self.assertEqual(index.python_version(sys.executable), "%d.%d" % sys.version_info[:2])
            self.assertIsNone(index.python_version("/no/such/python"))
            # A Python that fits and cannot make an environment: Debian and Ubuntu keep that in a package of its own.
            done = subprocess.CompletedProcess([], 1)
            with mock.patch.object(index.lane, "_python_for", return_value="/usr/bin/python3.11"), mock.patch.object(index.shutil, "which", return_value=None), \
                    mock.patch.object(index.subprocess, "run", return_value=done), mock.patch.object(index, "python_version", return_value="3.11"):
                said = index.harness_python_problem({"inspect"}, None, cache)
            self.assertIn("would be installed with /usr/bin/python3.11, but that Python cannot make an environment for them", said)
            self.assertIn("On Debian and Ubuntu that is the package python3.11-venv. Install it, or install uv", said)
            # With a Python that fits there is nothing to say, and a harness that is already installed needs none.
            with mock.patch.object(index.lane, "_python_for", return_value=sys.executable), mock.patch.object(index.shutil, "which", return_value="/usr/bin/uv"):
                self.assertIsNone(index.harness_python_problem({"inspect", "evalscope"}, None, cache))
            for name in ("inspect", "evalscope"):
                home = lane.harness_home(lane.harness_pins(lane.load_pins(), name), cache)
                home.mkdir(parents=True)
                (home / "ready.json").write_text("{}")
            with mock.patch.object(index.lane, "_python_for", side_effect=AssertionError("looked for a Python that nothing needs")):
                self.assertIsNone(index.harness_python_problem({"inspect", "evalscope"}, None, cache))

    def test_without_docker_the_coding_component_is_left_out_and_said_so_or_refused_when_asked_for(self):
        out = io.StringIO()
        with redirect_stdout(out), mock.patch.object(index, "docker_ready", return_value=False):
            self.assertEqual(index.main(["plan", "--model", "spark-x2.6-4b", "--tier", "standard"]), 0)
            self.assertEqual(index.main(["plan", "--model", "spark-x2.6-4b", "--components", "ifbench,scicode"]), 2)
        self.assertIn("Docker is not running here, so SciCode is left out and coding is not measured", out.getvalue())
        self.assertNotIn("scicode-20-v1", out.getvalue())


class ReportTests(WithTheEarlierDefinition, unittest.TestCase):
    def write(self, folder, component, report, regrade=True):
        (folder / "runs" / component).mkdir(parents=True)  # a folder is written once
        left_by_the_lane(folder / "runs" / component, report, regrade, True if component == "ifbench" else None)  # as the lane leaves it after `rescore`

    def save(self, folder, setup, notes=None):
        """A run folder as `run` leaves it: the saved run, and the report written from it."""
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "index-run.json").write_text(json.dumps({"version": index.VERSION, "setup": setup, "notes": notes or {}}), encoding="utf-8")
        return index.write_report(folder, setup, notes or {})

    def setup(self, tier="quick", components=("ifbench", "mmlu_pro", "bbeh_mini"), asked=None):
        """The saved setup of a made-up run. `asked` names a panel that the run asked in place of the tier's own."""
        panels = {name: (asked or {}).get(name, index.TIERS[tier][name]) for name in components if name in index.TIERS[tier]}
        return {"tier": tier, "panels": panels, "seed": 1, "slots": 4, "cards": "0", "runtime": "llama", "commit": "abc", "definition": {"index": index.INDEX, "sha256": index.DEFINITION["sha256"]},
                "reply_limits": {}, "model": {"label": "m", "sha256": "2" * 64}, "machine": {"gpus": [{"name": "RTX 4090"}], "system": "Linux"}}

    def test_the_index_is_the_weighted_mean_of_the_scored_components_and_says_what_it_covers(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            self.write(folder, "ifbench", lane_report("ifbench-30-v1", "prompt_level_loose", 15, [500] * 30, 16384))
            self.write(folder, "mmlu_pro", lane_report("mmlu-pro-28-v1", "correct", 21, [300] * 28, 8192))
            self.write(folder, "bbeh_mini", lane_report("bbeh-mini-46-v1", "correct", 23, [900] * 46, 16384))
            summary = index.write_report(folder, self.setup(asked=BBEH_46), {})
            self.assertEqual([(one["component"], one["regrade"]) for one in summary["components"]],
                             [("ifbench", "matches"), ("mmlu_pro", "matches"), ("bbeh_mini", "matches")])  # in the index's order
            # Two categories of equal weight: instructions is IFBench alone, reasoning is the mean of the other two.
            self.assertEqual(summary["index"]["value"], round((50.0 + (75.0 + 50.0) / 2) / 2, 1))
            self.assertEqual(summary["index"]["categories_measured"], 2)
            self.assertTrue(summary["index"]["complete"])
            low, high = summary["index"]["interval"]
            self.assertTrue(low < summary["index"]["value"] < high)
            self.assertEqual({name: one["value"] for name, one in summary["index"]["categories"].items()},
                             {"context_and_instructions": 50.0, "reasoning_and_knowledge": 62.5})
            text = (folder / "index-report.txt").read_text()
            self.assertIn("INDEX     56.2", text)
            self.assertIn("Mean of 2 of the index's 4 categories", text)
            self.assertIn("not measured (SciCode, Terminal-Bench)", text)
            self.assertIn("(not in this run: MRCR)", text)
            # MRCR joins IFBench in its category. Its score is a mean of similarities, with an error from their spread.
            similar = [1.0] * 6 + [0.5] * 12 + [0.0] * 6
            report = lane_report("mrcr-8needle-32k-24-v1", "mrcr_score", 0, [700] * 24, 8192)
            for item, value in zip(report["items"], similar):
                item["scores"] = {"mrcr_score": value}
            report["summary"]["scores"] = {"mrcr_score": {"mean": sum(similar) / 24}}
            self.write(folder, "mrcr", report)
            both = index.write_report(folder, self.setup(asked=BBEH_46, components=("ifbench", "mmlu_pro", "bbeh_mini", "mrcr")), {})
            long = next(one for one in both["components"] if one["component"] == "mrcr")
            self.assertEqual((long["score"], long["passed"], long["passed_within"]["1024"]), (0.5, None, 12.0))
            self.assertAlmostEqual(long["error"], (sum((value - 0.5) ** 2 for value in similar) / 23 / 24) ** 0.5)
            self.assertEqual(both["index"]["categories"]["context_and_instructions"], {"value": 50.0, "components": ["ifbench", "mrcr"]})
            self.assertEqual(both["index"]["value"], 56.2)
            self.assertNotIn("not in this run: MRCR", (folder / "index-report.txt").read_text())
            # Nothing doubtful about a row: what stands under "Read before using a score" is about the index alone.
            self.assertEqual({line.split()[0] for line in text.split("Read before using a score:\n")[1].split("\n\n")[0].splitlines()}, {"The"})

    def test_a_component_without_a_score_is_named_and_never_counted_as_zero(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            self.write(folder, "ifbench", lane_report("ifbench-30-v1", "prompt_level_loose", 15, [500] * 30, 16384))
            self.write(folder, "mmlu_pro", lane_report("mmlu-pro-28-v1", "correct", 3, [300] * 10, 8192, state="incomplete"))
            summary = index.write_report(folder, self.setup(), {"bbeh_mini": {"problem": "the model does not fit"}})
            self.assertEqual(summary["index"]["value"], 50.0)
            self.assertFalse(summary["index"]["complete"])
            self.assertEqual(summary["index"]["components_missing"], ["mmlu_pro", "bbeh_mini"])
            self.assertNotIn("mrcr", [one["component"] for one in summary["components"]])  # not asked for in this run
            text = (folder / "index-report.txt").read_text()
            self.assertIn("PARTIAL: missing mmlu_pro, bbeh_mini", text)
            self.assertIn("10 of 28 answered", text)
            self.assertIn("refused: the model does not fit", text)

    def test_scicode_counts_steps_and_takes_whole_problems_as_its_sample(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder, panel = Path(temporary), lane.load_panel("scicode-6-v1")
            # Problems of 6, 3, 3, 3, 4 and 4 steps. The model passes 4, 3, 0, 1, 0 and 2 of them: 10 of 23.
            passes, items = [4, 3, 0, 1, 0, 2], []
            for problem, steps, passed in zip(panel["item_ids"], panel["steps"], passes):
                rows = [{"item_id": "%s.%d" % (problem, number + 1), "status": "graded", "output_tokens": 900, "hit_token_cap": False,
                         "inline_think_tag": False, "scores": {"passed": float(number < passed)}} for number in range(steps)]
                items.append({"item_id": problem, "status": "graded", "steps": rows, "scores": {"subproblems": passed, "main_problem": float(passed == steps)},
                              "tests_out_of_time": 1 if problem == panel["item_ids"][0] else 0})
            check = {"in_doubt": 2, "rate_without_them": 8 / 23}
            report = {"state": "complete", "identity": {"limits": {"output_tokens_per_item": 8192}}, "thinking": {"verdict": "thinking_observed"},
                      "attempts": [{"outcome": "finished", "wall_seconds": 600.0}], "items": items,
                      "summary": {"hit_token_cap": 0, "output_tokens": 23 * 900, "generation_seconds": 500.0, "empty_answers": 0, "items_with_reasoning": 6,
                                  "scores": {"subproblems": {"passed": 10, "steps": 23, "rate": 10 / 23, "interval_95_by_problem": None, "infergrade_check": check},
                                             "main_problem": {"passed": 1, "rate": 1 / 6}}}}
            self.write(folder, "scicode", report)
            one = index.component_result("scicode", "scicode-6-v1", folder / "runs" / "scicode", {})
            self.assertEqual((one["questions"], one["answered"], one["groups"], one["passed"], one["problems_solved"]), (23, 23, 6, 10, 1))
            self.assertAlmostEqual(one["score"], 10 / 23)
            # The ratio estimate over problems: wider than if the 23 steps were independent.
            mean = 10 / 23
            expected = (sum((passed - mean * steps) ** 2 for passed, steps in zip(passes, panel["steps"])) * 6 / 5) ** 0.5 / 23
            self.assertAlmostEqual(one["error"], expected)
            self.assertGreater(one["error"], (mean * (1 - mean) / 23) ** 0.5)
            self.assertTrue(one["counted"])
            self.assertIn("2 passed steps may not have been tested", " ".join(one["remarks"]))
            self.assertIn("1 steps were stopped by the 5-minute test clock", " ".join(one["remarks"]))
            summary = index.write_report(folder, self.setup(components=("scicode",)), {})
            self.assertEqual(summary["index"]["categories"], {"coding": {"value": round(100 * mean, 1), "components": ["scicode"]}})
            self.assertIn("(not in this run: Terminal-Bench)", (folder / "index-report.txt").read_text())

    def test_terminal_bench_counts_tasks_and_a_task_without_tests_is_not_passed(self):
        def agent_report(rows, stopped_by=None, state="incomplete"):
            return {"state": state, "stopped_by": stopped_by, "wall_seconds": 7200.0, "trials": rows,
                    "identity": {"request": {"limits": {"output_tokens_per_reply": 8192}}},
                    "summary": {"scheduled": 12, "output_tokens": 480000, "out_of_time": 2, "turns": 600}}

        names = [task["name"] for task in __import__("infergrade.agent_tasks", fromlist=["x"]).chosen_tasks(
            __import__("infergrade.agent_tasks", fromlist=["x"]).load_tasks(), "sample_12")]
        rows = [{"task": name, "trial": 0, "status": "graded", "passed": number < 3, "ending": "finished", "output_tokens": 40000} for number, name in enumerate(names)]
        rows[5].update(status="ungraded", passed=None, ending="tests_did_not_start")
        panel = index.TERMINAL_BENCH + "sample_12"
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            self.write(folder, "terminal_bench", agent_report(rows), regrade=None)
            one = index.component_result("terminal_bench", panel, folder / "runs" / "terminal_bench", {})
            self.assertEqual((one["state"], one["score"], one["passed"], one["questions"], one["without_tests"], one["counted"]), ("complete", 0.25, 3, 12, 1, True))
            said = " ".join(one["remarks"])
            for words in ("graded once, by each task's own tests", "1 of 12 tasks ended without their tests running and count as not passed", "2 tasks ran out of their time"):
                self.assertIn(words, said)
            summary = index.write_report(folder, {**self.setup(components=()), "panels": {"terminal_bench": panel}}, {})
            self.assertEqual(summary["index"]["categories"], {"coding": {"value": 25.0, "components": ["terminal_bench"]}})
            self.assertIn("ok, graded once", (folder / "index-report.txt").read_text())
            # A benchmark without an offline regrade is measured and counted, and never verified: the index says which and why, in one line.
            self.assertEqual((one["measured"], one["verified"], one["not_verified"]), (True, False, [
                {"reason": "regrade_not_supported", "words": "this benchmark has no offline regrade: it was graded once, by each task's own tests in its container"}]))
            self.assertEqual((summary["index"]["verified"], [why["component"] for why in summary["index"]["not_verified"]]), (False, ["terminal_bench"]))
            self.assertIn("  The index        Not verified: Terminal-Bench: this benchmark has no offline regrade: it was graded once", (folder / "index-report.txt").read_text())
            # A stopped run, and one with tasks left, have no score.
            for report in (agent_report(rows, stopped_by="wall_time_limit"), agent_report(rows[:8])):
                self.write(folder / "x", "terminal_bench", report, regrade=None)
                other = index.component_result("terminal_bench", panel, folder / "x" / "runs" / "terminal_bench", {})
                self.assertEqual((other["state"], other["score"], other["counted"]), ("incomplete", None, False))
                __import__("shutil").rmtree(folder / "x")

    def test_single_requests_with_tools_are_shown_beside_the_index_and_not_counted(self):
        # Since candidate.3. The lane measures it like any benchmark; the index leaves it out because it does not tell models apart.
        for tier, floor in (("quick", 0.2), ("standard", 0.2), ("full", 80 / 359)):  # what a model scores that never calls a tool
            panel = index.TIERS[tier]["bfcl_single"]
            self.assertNotIn(lane.load_panel(panel)["benchmark"], lane.DIAGNOSTIC)
            self.assertAlmostEqual(index.floor_of("bfcl_single", panel), floor)
        panel = index.TIERS["quick"]["bfcl_single"]
        for reply in (8192, 2048):  # the panel names the least context it runs with, whatever the reply limit
            checked = lane.validate_request(index.request_for("bfcl_single", panel, index.MODELS["spark-x2.6-4b"], FOUND, "cuda", 4, 1, reply, 12))
            self.assertEqual((checked["server"]["context_tokens"], "concurrency" in checked), (lane.load_panel(panel)["min_context_tokens"], False))
        self.assertEqual(index.request_for("bfcl_single", panel, index.MODELS["spark-x2.6-4b"], FOUND, "cuda", 4, 1, 16384, 12)["server"]["context_tokens"], 24576)
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            self.write(folder, "ifbench", lane_report("ifbench-30-v1", "prompt_level_loose", 15, [500] * 30, 16384))
            self.write(folder, "bfcl_single", lane_report(panel, "correct", 30, [700] * 40, 8192))
            summary = index.write_report(folder, self.setup(components=("ifbench", "bfcl_single")), {})
            tools = next(one for one in summary["components"] if one["component"] == "bfcl_single")
            self.assertEqual((tools["score"], tools["counted"], tools["diagnostic"], tools["floor"], tools["passed_within"]["1024"]), (0.75, False, True, 0.2, 30.0))
            self.assertEqual((summary["index"]["value"], summary["index"]["complete"], summary["index"]["diagnostics"]), (50.0, True, ["bfcl_single"]))
            self.assertNotIn("tool_use", summary["index"]["categories"])
            text = (folder / "index-report.txt").read_text()
            self.assertIn("Tool use                       -   not measured (tau2 retail). Diagnostic only, not counted: BFCL single-turn 75.0%", text)
            self.assertIn("a diagnostic, shown and never counted: it does not tell models apart", text)
            # Tool use's counted benchmark is not in this run, so the index is an estimate: an asterisk, and what was not measured.
            self.assertEqual((summary["index"]["estimated"], summary["index"]["not_measured"][-1]), (True, "Tool use (not in this run)"))
            self.assertIn("INDEX     50.0*  (95% interval", text)
            self.assertIn("* Estimated from what was measured. Not measured: ", text)
            page = (folder / "index-report.html").read_text()
            self.assertIn('<p class="ci-value" title="50.0*, 95% interval ', page)  # the decimal is the headline's tooltip, and in "All figures"
            self.assertIn('">50*</p>', page)
            self.assertIn('<p class="note said">* Estimated: ', page)
            self.assertIn("<h3>The index</h3><ul class=\"notes\"><li>* Estimated from what was measured. Not measured: ", page)
            # Two benchmarks make no spider chart; three do, with a spoke for each and the diagnostic marked.
            self.assertNotIn("Across the benchmarks", page)
            self.write(folder / "three", "ifbench", lane_report("ifbench-30-v1", "prompt_level_loose", 15, [500] * 30, 16384))
            self.write(folder / "three", "mmlu_pro", lane_report("mmlu-pro-28-v1", "correct", 14, [500] * 28, 8192))
            self.write(folder / "three", "bfcl_single", lane_report(panel, "correct", 30, [700] * 40, 8192))
            index.write_report(folder / "three", self.setup(components=("ifbench", "mmlu_pro", "bfcl_single")), {})
            page = (folder / "three" / "index-report.html").read_text()
            self.assertEqual(page.count("<circle"), page.count("Within "))  # no chart of marks but the reply-limit curves: every benchmark is a bar
            self.assertEqual(page.count('<svg class="ci-bar"'), 3)
            self.assertIn('<b>BFCL single-turn</b><span class="meta">40 questions · diagnostic, not counted</span>', page)
            self.assertIn('<b>75.0%</b>', page)
            self.assertLess(page.index(">MMLU-Pro · 28 questions<"), page.index(">IFBench · 30 questions<"))  # rows follow the index's categories
            # A run of this diagnostic alone has no index, says why, and is not a failed run.
            self.write(folder / "alone", "bfcl_single", lane_report(panel, "correct", 30, [700] * 40, 8192))
            alone = index.write_report(folder / "alone", self.setup(components=("bfcl_single",)), {})
            self.assertEqual((alone["index"]["value"], alone["index"]["components_missing"]), (None, []))
            self.assertIn("INDEX     none: no component is counted (BFCL single-turn: a diagnostic)", (folder / "alone" / "index-report.txt").read_text())
            self.assertIn("No component is counted. BFCL single-turn: a diagnostic.", (folder / "alone" / "index-report.html").read_text())
            self.assertNotIn("has a score yet", (folder / "alone" / "index-report.html").read_text())
            # A category whose only benchmark is shown and not counted: its line says so, and the benchmark's own row beneath has the number.
            self.assertIn('<div class="ci-group"><span>Tool use</span><span class="meta">no counted score</span></div>', (folder / "index-report.html").read_text())
            self.assertIn('<b>BFCL single-turn</b><span class="meta">40 questions · diagnostic, not counted</span>', (folder / "index-report.html").read_text())
            self.assertNotIn("never calling a tool", text)
            # At the floor, the report says what the floor is: two of the ten categories want no call.
            self.write(folder / "low", "bfcl_single", lane_report(panel, "correct", 9, [700] * 40, 8192))
            index.write_report(folder / "low", self.setup(components=("bfcl_single",)), {})
            self.assertIn("not clearly above never calling a tool, which scores 20.0%", (folder / "low" / "index-report.txt").read_text())
            # Two replies that were cut off before any call pass a request that wants none. However few, the report says so,
            # and it says how often the server refused a reply and the harness asked again.
            report = lane_report(panel, "correct", 22, [8192] * 2 + [700] * 38, 8192)
            report["summary"]["conversations"] = {"failed_attempts": 5}
            self.write(folder / "cut", "bfcl_single", report)
            index.write_report(folder / "cut", self.setup(components=("bfcl_single",)), {})
            text = (folder / "cut" / "index-report.txt").read_text()
            self.assertIn("2 replies were cut off before any call and still pass, because their requests want no call. Without them the score is 50.0%", text)
            self.assertIn("5 requests failed at the server and were asked again", text)
            # A counted component that ran and has no score: the category says that, beside any diagnostic. No category has
            # both today, so this one is counted for the length of the case.
            self.write(folder / "none", "bfcl_single", lane_report(panel, "correct", 22, [700] * 20, 8192, state="incomplete"))
            self.write(folder / "none", "bfcl", lane_report(index.ON_REQUEST["bfcl"], "correct", 10, [9000] * 40, 8192))
            self.write(folder / "none", "ifbench", lane_report("ifbench-30-v1", "prompt_level_loose", 15, [500] * 30, 16384))
            setup = self.setup(components=("ifbench", "bfcl_single"))
            setup["panels"]["bfcl"] = index.ON_REQUEST["bfcl"]
            with mock.patch.dict(index.COMPONENTS["bfcl_single"], {"diagnostic": False}):
                index.write_report(folder / "none", setup, {})
            self.assertIn("not measured (no counted score: BFCL single-turn). Diagnostic only, not counted: BFCL multi-turn 25.0%", (folder / "none" / "index-report.txt").read_text())
            self.assertIn('<span class="meta">no counted score</span>', (folder / "none" / "index-report.html").read_text())
            self.assertRegex((folder / "none" / "index-report.html").read_text(), r'<b>BFCL multi-turn</b><span class="meta">\d+ questions · diagnostic, not counted</span>')

    def test_a_diagnostic_is_shown_and_can_never_be_counted(self):
        self.assertIn(lane.load_panel(index.ON_REQUEST["bfcl"])["benchmark"], lane.DIAGNOSTIC)
        request = index.request_for("bfcl", index.ON_REQUEST["bfcl"], index.MODELS["spark-x2.6-4b"], FOUND, "cuda", 4, 1, 8192, 12)
        checked = lane.validate_request(request)
        self.assertEqual((checked["server"]["context_tokens"], "concurrency" in checked, checked["limits"]["total_output_tokens"]), (49152, False, (40 * 40 + 8) * 8192))
        self.assertGreaterEqual(checked["server"]["context_tokens"], lane.load_panel(index.ON_REQUEST["bfcl"])["min_context_tokens"] + 8192)
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            self.write(folder, "ifbench", lane_report("ifbench-30-v1", "prompt_level_loose", 15, [500] * 30, 16384))
            self.write(folder, "bfcl", lane_report(index.ON_REQUEST["bfcl"], "correct", 30, [9000] * 40, 8192))
            setup = self.setup(components=("ifbench",))
            setup["panels"]["bfcl"] = index.ON_REQUEST["bfcl"]
            summary = index.write_report(folder, setup, {})
            tools = next(one for one in summary["components"] if one["component"] == "bfcl")
            self.assertEqual((tools["score"], tools["counted"], tools["diagnostic"], tools["passed_within"]), (0.75, False, True, {}))
            # The index is IFBench alone, complete, with no tool-use category in it.
            self.assertEqual((summary["index"]["value"], summary["index"]["complete"], summary["index"]["components_missing"], summary["index"]["diagnostics"]),
                             (50.0, True, [], ["bfcl"]))
            self.assertNotIn("tool_use", summary["index"]["categories"])
            text = (folder / "index-report.txt").read_text()
            self.assertIn("Tool use                       -   not measured (tau2 retail). Diagnostic only, not counted: BFCL multi-turn 75.0%", text)
            # The headline counts what is counted: one of the tier's six. Diagnostics are named apart.
            self.assertIn("1 of the tier's 6 counted components. Not in this run: MMLU-Pro, BBEH mini, MRCR, SciCode, tau2 retail\n", text)
            self.assertIn("  The index        Shown beside the index and never counted: BFCL multi-turn 75.0%\n", text)
            self.assertIn("  The index        A diagnostic of this tier is not in this run: BFCL single-turn\n", text)
            self.assertIn("diagnostic, not counted", text)
            self.assertIn("a diagnostic, shown and never counted", text)
            self.assertRegex((folder / "index-report.html").read_text(), r'<b>BFCL multi-turn</b><span class="meta">\d+ questions · diagnostic, not counted</span>')
            # Even a component that forgot to say so is held back by the lane's own list, and the report says who holds it back.
            forgot = {key: value for key, value in index.COMPONENTS["bfcl"].items() if key not in ("diagnostic", "why_diagnostic")}
            with mock.patch.dict(index.COMPONENTS, {"bfcl": forgot}):
                held = index.component_result("bfcl", index.ON_REQUEST["bfcl"], folder / "runs" / "bfcl", {})
                self.assertEqual((held["counted"], held["diagnostic"], held["score"]), (False, True, 0.75))
                self.assertEqual(held["remarks"][0], "a diagnostic, shown and never counted: the public benchmark lane holds it back: %s"
                                 % lane.DIAGNOSTIC["bfcl_multi_turn"])
                self.assertEqual(index.write_report(folder, setup, {})["index"]["components_counted"], ["ifbench"])
        out = io.StringIO()
        with redirect_stdout(out), mock.patch.object(index, "docker_ready", return_value=False):
            self.assertEqual(index.main(["plan", "--model", "spark-x2.6-4b", "--tool-use-diagnostic"]), 0)
        self.assertIn("bfcl-multi-turn-40-v1", out.getvalue())
        self.assertIn("never counted", out.getvalue())

    def test_what_makes_a_score_doubtful_is_said_and_only_a_regrade_that_differs_takes_it_out_of_the_index(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            # IFBench: 3 of 30 replies with thinking text in the answer. MMLU-Pro: at the floor, 4 unread, a regrade that gave other grades.
            # BBEH mini: 8 of 46 cut off, and no reply shows thinking.
            self.write(folder, "ifbench", lane_report("ifbench-30-v1", "prompt_level_loose", 15, [500] * 30, 16384, thinking_left=3))
            self.write(folder, "mmlu_pro", lane_report("mmlu-pro-28-v1", "correct", 4, [300] * 28, 8192, unread=4), regrade=False)
            self.write(folder, "bbeh_mini", lane_report("bbeh-mini-46-v1", "correct", 23, [900] * 38 + [16384] * 8, 16384, thought=0))
            summary = index.write_report(folder, self.setup(asked=BBEH_46), {})
            by_name = {one["component"]: one for one in summary["components"]}
            # Thinking text is a caveat: IFBench stays in the index. A regrade that gave other grades takes MMLU-Pro out.
            self.assertTrue(by_name["ifbench"]["counted"])
            self.assertEqual(summary["index"]["components_missing"], ["mmlu_pro"])
            self.assertEqual(summary["index"]["value"], 50.0)  # IFBench 50 for instructions, BBEH mini 50 for reasoning
            text = (folder / "index-report.txt").read_text()
            for words in ("3 of 30 replies hold thinking text inside the answer (10.0%), which the harness then grades as answer. The score can be off by that many questions",
                          "NOT COUNTED: the offline regrade gave other grades than the run",
                          "not clearly above guessing, which scores 12.9%", "4 replies had no readable answer",
                          "8 of 46 replies cut off at 16,384 tokens, so the limit may decide this score; 23 of the 38 that ended passed", "no reply shows any thinking"):
                self.assertIn(words, text)
            self.assertNotIn("NOT COUNTED: 3", text)

    def test_thinking_text_in_answers_never_takes_a_score_out_and_much_of_it_is_said_beside_the_index(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            # 300 questions. At every share the score is shown and counted, the row says the count and the share, and the score is not
            # verified. Until candidate_3 more than one answer in a hundred took the score out: 4 of 300, or 1 of the quick tier's 30.
            for leaked, share, beside in ((0, None, False), (1, "0.3%", False), (3, "1.0%", False), (4, "1.3%", False), (30, "10.0%", False), (31, "10.3%", True), (300, "100.0%", True)):
                self.write(folder / str(leaked), "ifbench", lane_report("ifbench-300-v1", "prompt_level_loose", 150, [500] * 300, 16384, thinking_left=leaked))
                summary = index.write_report(folder / str(leaked), self.setup(tier="full", components=("ifbench",)), {})
                one = summary["components"][0]
                self.assertEqual((one["counted"], one["measured"], one["score"], summary["index"]["value"]), (True, True, 0.5, 50.0), leaked)
                self.assertFalse(any("NOT COUNTED" in line for line in one["remarks"]), leaked)
                self.assertEqual((one["verified"], [why["reason"] for why in one["not_verified"]]), (not leaked, ["thinking_in_answers"] if leaked else []), leaked)
                text = (folder / str(leaked) / "index-report.txt").read_text()
                if leaked:
                    said = "%d of 300 replies %s thinking text inside the answer (%s)" % (leaked, "holds" if leaked == 1 else "hold", share)
                    self.assertEqual((one["not_verified"][0]["words"], one["remarks"][0]), (said, said + ", which the harness then grades as answer. The score can be off by that many questions"))
                    self.assertIn("Not verified: IFBench: " + said, text)
                # Above a tenth of the answers the index itself says so, as it does for replies cut off.
                page = __import__("html").unescape((folder / str(leaked) / "index-report.html").read_text())
                self.assertEqual((summary["index"]["thinking_much"], "THINKING TEXT: IFBench: " in text), (["IFBench: " + said] if beside else [], beside), leaked)
                # The page says it once, among IFBench's own notes with its count, and not a second time as a line of the index.
                self.assertEqual(("THINKING TEXT" in page, "thinking text inside the answer (%s)" % share in page), (False, bool(leaked)), leaked)
            # On the 30 questions of the quick tier a single such answer is counted too.
            self.write(folder / "quick", "ifbench", lane_report("ifbench-30-v1", "prompt_level_loose", 15, [500] * 30, 16384, thinking_left=1))
            one = index.component_result("ifbench", "ifbench-30-v1", folder / "quick" / "runs" / "ifbench", {})
            self.assertEqual((one["counted"], one["verified"], one["remarks"][0].split(",")[0]), (True, False, "1 of 30 replies holds thinking text inside the answer (3.3%)"))

    def test_many_empty_replies_are_a_mark_with_the_number_and_change_no_number(self):
        def hollow(report, ended, cut=0):
            """The last `ended` replies of a report ended by themselves with one token, and `cut` more were still thinking at the limit."""
            for place, item in enumerate(reversed(report["items"])):
                if place < ended:
                    item.update(empty_answer=True, output_tokens=1)
                elif place < ended + cut:
                    item.update(empty_answer=True, hit_token_cap=True)
            return report

        words = "Many empty replies (%s): this score may measure a serving fault, not the model"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            # 3 of 30 is a tenth and no mark, 4 is more. A reply that its limit ended is counted apart and never makes the mark.
            for ended, cut, many in ((0, 0, False), (3, 9, False), (4, 2, True)):
                folder = root / ("%d-%d" % (ended, cut))
                tools = 9 if many else 0  # BFCL single-turn is a diagnostic: its mark stays on its own row
                self.write(folder, "ifbench", hollow(lane_report("ifbench-30-v1", "prompt_level_loose", 15, [500] * 30, 16384), ended, cut))
                self.write(folder, "bfcl_single", hollow(lane_report("bfcl-single-turn-40-v1", "correct", 20, [700] * 40, 8192), tools))
                summary = self.save(folder, {**self.setup(components=("ifbench", "bfcl_single")), "protocol": "reference_v1", "model": {"label": folder.name, "sha256": "2" * 64}})
                (one, other), text = summary["components"], (folder / "index-report.txt").read_text()
                self.assertEqual({key: one["empty_replies"][key] for key in ("unit", "of", "empty", "explained_by_a_limit", "unexplained", "many")},
                                 {"unit": "reply", "of": 30, "empty": ended + cut, "explained_by_a_limit": cut, "unexplained": ended, "many": many})
                self.assertEqual((one["score"], one["counted"], one["verified"], summary["index"]["value"]), (0.5, True, True, 50.0))
                self.assertEqual(("many_empty_replies" in [caveat["caveat"] for caveat in one["caveats"]], one["remarks"][:1] == [words % "4 of 30"]), (many, many))
                self.assertEqual((other["counted"], other["remarks"][0] == words % "9 of 40"), (False, many))
                self.assertEqual([found["component"] for found in summary["index"]["empty_replies"]], ["ifbench"] if many else [])
                self.assertEqual([found["caveat"] for found in summary["index"]["says_first"]][:2], ["estimated", "many_empty_replies"] if many else (["estimated", "never_answered"] if cut else ["estimated"]))
                page = (folder / "index-report.html").read_text()
                self.assertEqual(("          " + words % "IFBench 4 of 30" in text, text.count("· many empty replies"), '<p class="note said">%s.</p>' % (words % "IFBench 4 of 30") in page,
                                  page.count('<span class="mark">Many empty replies: ')), (True, 2, True, 2) if many else (False, 0, False, 0))
            code, said = self.compared(root / "0-0", root / "4-2", "--json", root / "both.json", "--html", root / "both.html")
            line = "4-2: Many empty replies (IFBench 4 of 30, BFCL single-turn 9 of 40): these scores may measure a serving fault, not the model."
            self.assertEqual((code, said.count("Many empty replies"), line in said, line in (root / "both.html").read_text()), (0, 1, True, True))
            self.assertEqual([[found["component"] for found in run["many_empty_replies"]] for run in json.loads((root / "both.json").read_text())["runs"]], [[], ["ifbench", "bfcl_single"]])

    def test_the_empty_replies_of_a_conversation_are_read_from_what_the_lane_saved_of_it(self):
        spec = index.COMPONENTS["tau2_retail"]

        def found(lengths, empty=False, cut=0, context=0):
            told = index.emptiness({"empty_answer": empty, "reply_tokens": lengths, "replies_cut_by_the_context": context}, spec, cut > 0)
            return told["empty"], told["unexplained"], told["short"], told["said"]

        self.assertEqual(found([90, 40, 3]), (False, False, 0, 3))
        self.assertEqual(found([90, 1, 2]), (True, True, 2, 3))
        self.assertEqual(found([90, 40], empty=True), (True, True, 0, 2))  # one that holds only thinking: the lane marks the conversation
        self.assertEqual(found([90, 8192], empty=True, cut=1), (True, False, 0, 2))  # still thinking at its limit
        self.assertEqual((found([90, 1], empty=True, context=1), found([1, 1], empty=True, context=1)[1]), ((True, False, 1, 2), True))  # the context explains one
        self.assertEqual(found([90, None], empty=True), (True, True, None, None))
        rows = [index.emptiness({"empty_answer": place < 2, "reply_tokens": [50, 1 if place < 2 else 60]}, spec, False) for place in range(12)]
        told = index.empty_replies(rows, spec)
        self.assertEqual((told["unexplained"], told["of"], told["replies_of_at_most_2_tokens"], told["replies"], told["many"]), (2, 12, 2, 24, True))
        self.assertEqual(index.empty_caveat({"empty_replies": told})[0]["words"],
                         "Many empty replies (2 of 12 conversations, at least 2 of 24 replies): this score may measure a serving fault, not the model")
        # What a run did not record is not known, which is no zero.
        self.assertIsNone(index.empty_replies([index.emptiness({"output_tokens": 1}, {}, False)], {}))
        self.assertEqual(index.empty_caveat({"empty_replies": None}), [])

    def test_a_floor_can_differ_by_panel(self):
        # MMLU-Pro's questions have 3 to 10 choices, and each panel its own mix. Since candidate.4 the definition names each panel's floor.
        self.assertEqual((index.floor_of("mmlu_pro", "mmlu-pro-28-v1"), index.floor_of("mmlu_pro", "mmlu-pro-compare-1000-v1")), (0.1289, 0.1125))
        with tempfile.TemporaryDirectory() as temporary:
            # 7 of 28 right: Wilson's low end is 12.7%, above 11.25% and not above the 12.89% that guessing scores on these 28.
            self.write(Path(temporary), "mmlu_pro", lane_report("mmlu-pro-28-v1", "correct", 7, [300] * 28, 8192))
            one = index.component_result("mmlu_pro", "mmlu-pro-28-v1", Path(temporary) / "runs" / "mmlu_pro", {})
            self.assertEqual((one["floor"], one["remarks"]), (0.1289, ["not clearly above guessing, which scores 12.9%"]))
            summary = index.write_report(Path(temporary), self.setup(components=("mmlu_pro",)), {})
            self.assertIn("MMLU-Pro         not clearly above guessing, which scores 12.9%", (Path(temporary) / "index-report.txt").read_text())
            self.assertIn("Floor, the score without the skill: 12.9%", (Path(temporary) / "index-report.html").read_text())
            self.assertEqual(summary["components"][0]["floor"], 0.1289)
            # A panel that the definition names no floor for has the component's one, and so has a definition without floors by panel.
            with mock.patch.dict(index.COMPONENTS["mmlu_pro"], {"floor_by_panel": {"mmlu-pro-compare-200-v1": 0.1156}}):
                self.assertEqual(index.floor_of("mmlu_pro", "mmlu-pro-28-v1"), 0.1125)
            with mock.patch.dict(index.COMPONENTS, {"mmlu_pro": {key: value for key, value in index.COMPONENTS["mmlu_pro"].items() if key != "floor_by_panel"}}):
                self.assertEqual(index.component_result("mmlu_pro", "mmlu-pro-28-v1", Path(temporary) / "runs" / "mmlu_pro", {})["remarks"], [])

    def test_the_report_shows_what_a_smaller_reply_limit_would_have_kept(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            # 10 right answers of 900 tokens, 5 of 6,000, 5 of 12,000; then 4 wrong ones and 6 that ran to the limit.
            lengths = [900] * 10 + [6000] * 5 + [12000] * 5 + [700] * 4 + [16384] * 6
            self.write(folder, "ifbench", lane_report("ifbench-30-v1", "prompt_level_loose", 20, lengths, 16384, slots=4, wall=600.0))
            one = index.component_result("ifbench", "ifbench-30-v1", folder / "runs" / "ifbench", {})
            self.assertEqual(one["passed_within"], {"1024": 10, "2048": 10, "4096": 10, "8192": 15, "16384": 20})
            self.assertEqual((one["cut_off"], one["cut_off_and_passed"], one["slots"]), (6, 0, 4))
            self.assertEqual(one["tokens_per_second"], round(sum(lengths) / 600.0, 1))

    def test_tau2_conversations_from_the_lane_are_counted_with_what_makes_them_doubtful(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder, report = Path(temporary), tau2_report(twelve_conversations())
            self.assertEqual((report["state"], report["summary"]["scores"]["correct"]["passed"], report["identity"]["customer"]["label"]), ("complete", 9, "spark-x2.6-4b-q4_k_m"))
            self.write(folder, "tau2_retail", report)
            setup = {**self.setup(components=("tau2_retail",)), "customer": {"label": "spark-x2.6-4b-q4_k_m", "sha256": "3" * 64, "context_tokens": 16384, "threads": 4}}
            summary = index.write_report(folder, setup, {})
            one = summary["components"][0]
            # One conversation is one question. Nine of twelve passed, with Wilson's interval, and nothing passes here by doing nothing.
            self.assertEqual((one["score"], one["passed"], one["questions"], one["answered"], one["groups"], one["floor"], one["counted"], one["diagnostic"]),
                             (0.75, 9, 12, 12, 12, 0.0, True, False))
            self.assertEqual([round(end, 6) for end in one["interval"]], [round(end, 6) for end in index.wilson(9, 12)])  # the lane's own Wilson interval
            self.assertEqual((summary["index"]["value"], summary["index"]["categories"]), (75.0, {"tool_use": {"value": 75.0, "components": ["tau2_retail"]}}))
            # Cut off are the two conversations in which a reply of the model was, not the one that the limit of turns ended.
            self.assertEqual((one["cut_off"], one["reply_limit"], one["passed_within"]), (2, 8192, {}))
            # Tokens and time are the model's alone: 7 tokens a reply here, and the customer's are kept apart.
            self.assertEqual(one["output_tokens"], sum(item["output_tokens"] for item in report["items"]))
            self.assertEqual(one["customer"], {"label": "spark-x2.6-4b-q4_k_m", "replies_cut_off": 1, "output_tokens": report["summary"]["conversations"]["customer"]["output_tokens"]})
            self.assertNotEqual(one["customer"]["output_tokens"], one["output_tokens"])
            self.assertEqual((one["conversations"]["ended"], one["conversations"]["passed_without_a_tool_call"], one["conversations"]["replies_dropped"]),
                             ({"stop": 11, "turn_limit": 1}, 1, 5))
            self.assertEqual(one["remarks"], [
                "2 of 12 conversations had a reply cut off at 8,192 tokens, so the limit may decide this score",
                "customer played by spark-x2.6-4b-q4_k_m on the processor. Compare only with runs that had the same customer, not with published numbers",
                "1 conversations ended on the limit of turns or messages, not by the customer, and were graded as they stood",
                "1 conversations passed without any tool call, which the agent did not earn: the task wanted nothing changed",
                "1 of the customer's replies were cut off at its own limit",
                "5 replies were thrown away by the harness with their turn, which the limit of replies, a reply that the server could not read or an error "
                "inside a tool had ended; what they had changed in the shop stayed changed",
                "no reply shows any thinking, although it was switched on"])
            text = (folder / "index-report.txt").read_text()
            self.assertIn("· llama · customer spark-x2.6-4b-q4_k_m\n", text)
            self.assertIn("tau2 retail               -   75.0%    46.8 to 91.1        12     17%  tau2-retail-12-v1", text)  # 2 of 12 had a reply cut off
            self.assertIn("            Tool use                    75.0   from tau2 retail\n", text)
            self.assertNotIn("tau2 retail      1024:", text)  # nothing is said per reply of a conversation
            page = (folder / "index-report.html").read_text()
            self.assertIn("<tr><th>Seed</th><td>1</td></tr>", page)  # in the closed Setup, not in the first line
            self.assertIn("<tr><th>Customer model</th><td>spark-x2.6-4b-q4_k_m plays the customer in the tool-use conversations</td></tr>", page)
            self.assertIn("<li>Customer played by spark-x2.6-4b-q4_k_m on the processor. Compare only with runs that had the same customer, not with published numbers.</li>",
                          page.split("<h3>tau2 retail</h3>")[1].split("</ul>")[0])
            self.assertNotIn("<h3>tau2 retail</h3>", page.split("Would a smaller reply limit have changed the score?")[-1].split("</details>")[0] if "Would a smaller" in page else "")  # no reply-limit curve
            # On the standard tier's 36 conversations three pass when nothing is done, and a score near that says so.
            self.write(folder / "few", "tau2_retail", lane_report("tau2-retail-36-v1", "correct", 4, [900] * 36, 8192))
            few = index.component_result("tau2_retail", "tau2-retail-36-v1", folder / "few" / "runs" / "tau2_retail", {})
            self.assertEqual((few["floor"], few["remarks"][-1]), (3 / 36, "not clearly above doing nothing at all, which scores 8.3%"))
            # A conversation with thinking text in a reply stays counted and is said with its count and share, in the words for tool use.
            leaked = twelve_conversations()
            leaked[0] = conversations.talk("0", rounds=(("Is my order on its way?", [["find_user", {"name": "Ann"}]], "<think>Let me see.</think> Yes."),))
            self.write(folder / "leak", "tau2_retail", tau2_report(leaked))
            leak = index.component_result("tau2_retail", "tau2-retail-12-v1", folder / "leak" / "runs" / "tau2_retail", {})
            self.assertEqual((leak["thinking_in_answers"], leak["counted"], leak["score"], leak["remarks"][0]),
                             (1, True, 0.75, "1 of 12 conversations holds thinking text inside a reply (8.3%), so the server did not keep thinking apart from the reply. "
                                             "The score can be off by that many conversations"))
            self.assertEqual((leak["measured"], leak["verified"], [why["reason"] for why in leak["not_verified"]]), (True, False, ["thinking_in_answers"]))

    def test_an_index_over_all_four_categories_is_no_estimate(self):
        import re
        with tempfile.TemporaryDirectory() as temporary:
            folder, panel = Path(temporary), lane.load_panel("scicode-6-v1")
            items = []
            for problem, steps, passed in zip(panel["item_ids"], panel["steps"], [4, 3, 0, 1, 0, 2]):
                rows = [{"item_id": "%s.%d" % (problem, number + 1), "status": "graded", "output_tokens": 900, "hit_token_cap": False, "inline_think_tag": False,
                         "scores": {"passed": float(number < passed)}} for number in range(steps)]
                items.append({"item_id": problem, "status": "graded", "steps": rows, "scores": {"subproblems": passed, "main_problem": float(passed == steps)}})
            self.write(folder, "scicode", {
                "state": "complete", "identity": {"limits": {"output_tokens_per_item": 16384}}, "thinking": {"verdict": "thinking_observed"},
                "attempts": [{"outcome": "finished", "wall_seconds": 600.0}], "items": items,
                "summary": {"output_tokens": 23 * 900, "items_with_reasoning": 6, "scores": {
                    "subproblems": {"passed": 10, "steps": 23, "rate": 10 / 23, "interval_95_by_problem": None}, "main_problem": {"passed": 1, "rate": 1 / 6}}}})
            self.write(folder, "ifbench", lane_report("ifbench-30-v1", "prompt_level_loose", 15, [500] * 30, 16384))
            self.write(folder, "mmlu_pro", lane_report("mmlu-pro-28-v1", "correct", 21, [300] * 28, 8192))
            self.write(folder, "tau2_retail", tau2_report(twelve_conversations()))
            part = index.write_report(folder, self.setup(components=("ifbench", "mmlu_pro", "scicode", "tau2_retail")), {})["index"]
            # Every category is measured, yet two counted benchmarks of the tier are not in the run: still an estimate, and they are named.
            self.assertEqual((part["categories_measured"], part["estimated"], part["not_measured"]), (4, True, ["BBEH mini (not in this run)", "MRCR (not in this run)"]))
            self.write(folder, "bbeh_mini", lane_report("bbeh-mini-23-v1", "correct", 23, [900] * 23, 16384))
            similar = [1.0] * 6 + [0.5] * 12 + [0.0] * 6
            long = lane_report("mrcr-8needle-32k-24-v1", "mrcr_score", 0, [700] * 24, 8192)
            for item, value in zip(long["items"], similar):
                item["scores"] = {"mrcr_score": value}
            long["summary"]["scores"] = {"mrcr_score": {"mean": 0.5}}
            self.write(folder, "mrcr", long)
            summary = index.write_report(folder, self.setup(components=("ifbench", "mmlu_pro", "bbeh_mini", "mrcr", "scicode", "tau2_retail")), {})
            found = summary["index"]
            # All six counted benchmarks of the tier, in all four categories: the number stands for the whole index, with no asterisk.
            self.assertEqual((found["categories_measured"], found["estimated"], found["complete"], found["not_measured"], found["holds"]),
                             (4, False, True, [], "all counted components of this tier"))
            self.assertEqual(found["value"], round(((75.0 + 100.0) / 2 + (50.0 + 50.0) / 2 + 100 * 10 / 23 + 75.0) / 4, 1))
            text, page = (folder / "index-report.txt").read_text(), (folder / "index-report.html").read_text()
            self.assertIn("INDEX     %.1f   (95%% interval" % found["value"], text)
            self.assertNotIn("* Estimated", text)
            self.assertIn("Mean of 4 of the index's 4 categories", text)
            self.assertIn('<p class="ci-label">Capability index</p><p class="ci-value" title="%.1f, 95%% interval ' % found["value"], page)
            self.assertIn('">%d</p>' % round(found["value"]), page)
            self.assertNotIn("Estimated.", page)
            # tau2 retail is a row like the others, after coding as the index orders its categories. A category of one counted benchmark is one row
            # under the category's name, with the benchmark and its questions beneath; a category of several has a row for each.
            block = page.split('<div class="rows">')[1].split('<div class="ci-row ci-axis-row">')[0]
            self.assertEqual(re.findall(r'<div class="ci-name"><b>([^<]+)</b>.*?<div class="ci-figure"><b>([^<]+)</b>', block),
                             [("MMLU-Pro", "75.0%"), ("BBEH mini", "100.0%"), ("IFBench", "50.0%"), ("MRCR", "50.0%"), ("Coding", "43.5%"), ("Tool use", "75.0%")])
            self.assertIn('<b>Coding</b><span class="meta">SciCode · ', block)
            self.assertIn('<b>Tool use</b><span class="meta">tau2 retail · ', block)
            self.assertEqual(re.findall(r'<div class="ci-group"><span>([^<]+)</span>', block), ["Reasoning and knowledge", "Context and instructions"])

    REFUSED = (("I want to cancel my order.", [["find_user", {"name": "Ann"}]], {"error": conversations.OVERFLOW}), ("Hello? Are you there?", [], "Yes."))

    def test_conversations_that_outgrew_a_context_count_as_not_passed_and_the_report_says_what_that_may_have_cost(self):
        talk = conversations.talk
        # Three of twelve outgrew the model's context, in each of which the harness had seen a pass, and one came to nothing. Nothing limits the
        # three. The one is all that a panel of twelve can carry.
        samples = [talk(str(number)) for number in range(8)] + [talk(str(number), rounds=self.REFUSED) for number in (8, 9, 10)] + [talk("11", rounds=(), last="###STOP###")]
        report = tau2_report(samples)
        self.assertEqual((report["state"], report["summary"]["scores"]["correct"]["passed"]), ("complete", 8))
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "some"
            self.write(folder, "tau2_retail", report)
            summary = index.write_report(folder, self.setup(components=("tau2_retail",)), {})
            one = summary["components"][0]
            # The score and its interval are the harness's with the four as not passed. The most it could have been stands beside them.
            self.assertEqual((one["score"], one["passed"], one["counted"], one["score_if_all_right"], one["interval"]), (8 / 12, 8, True, 1.0, report["summary"]["scores"]["correct"]["wilson_95"]))
            words = ("Of 12 conversations, 3 grew longer than the model's context and 1 came to nothing that can be trusted. They count as not passed. "
                     "The score is 8 of 12; had all of them passed, it would be 12 of 12")
            self.assertEqual(one["caveats"], [{"caveat": "conversations_counted_as_not_passed", "items": 4, "of": 12, "words": words}])
            self.assertIn(words, one["remarks"])
            held = one["conversations"]["counted_as_not_passed"]
            self.assertEqual((held["outgrew_the_context"], held["came_to_nothing"]), ({"agent": 3, "customer": 0}, {"the_customer_ended_a_conversation_before_the_agent_replied": 1}))
            self.assertNotIn("without_a_grade", one)
            self.assertIn("tau2 retail      " + words, (folder / "index-report.txt").read_text())
            self.assertIn(words, __import__("html").unescape((folder / "index-report.html").read_text()))
            # Beside one that was never saved, whose grade is missing by the lane's own rule: two caveats, and one bound that holds both.
            folder = Path(temporary) / "both"
            self.write(folder, "tau2_retail", tau2_report([talk(str(number)) for number in range(7)] + [talk("7", rounds=self.REFUSED)] + [talk(str(number), score="I") for number in (8, 9, 10)]))
            one = index.write_report(folder, self.setup(components=("tau2_retail",)), {})["components"][0]
            self.assertEqual((one["score"], [(said["caveat"], said["items"]) for said in one["caveats"]]), (7 / 12, [("items_without_a_grade", 1), ("conversations_counted_as_not_passed", 1)]))
            self.assertEqual(one["caveats"][1]["words"], "1 of 12 conversations outgrew a context or came to nothing that can be trusted, and count as not passed")
            self.assertAlmostEqual(one["score_if_all_right"], 9 / 12)
            # Without such a conversation there is no caveat and no bound.
            folder = Path(temporary) / "none"
            self.write(folder, "tau2_retail", tau2_report(twelve_conversations()))
            one = index.write_report(folder, self.setup(components=("tau2_retail",)), {})["components"][0]
            self.assertEqual((one["score"], one["caveats"], "score_if_all_right" in one), (9 / 12, [], False))

    def test_a_tau2_run_without_a_score_says_why_in_plain_words_and_whether_it_can_be_continued(self):
        talk = conversations.talk
        failing = (("I want to cancel my order.", [["find_user", {"name": "Ann"}]], {"error": "Connection error."}), ("Hello? Are you there?", [], "Yes."))
        nothing = [talk(str(number), rounds=(), last="###STOP###") for number in (10, 11)]
        cases = (
            ([talk("0"), talk("1"), talk("2", rounds=failing)], tau2.SERVER[0], "the model's server failed on one reply every time it was asked: no connection, a time-out or another "
             "error of the server. The same command continues and asks that one again", 3, False),
            ([talk(str(number)) for number in range(10)] + nothing, tau2.TOO_MANY, "more conversations came to nothing that can be trusted than a score can stand beside, so nothing was scored: "
             "this is not a score of 0%. The lane cannot continue such a run: to ask this benchmark again, remove its folder under runs/", 12, True),
            ([talk("0"), talk("1"), talk("2"), talk("3")], "customer_server_exited", "the customer model's server went away. The same command continues", 4, False))
        with tempfile.TemporaryDirectory() as temporary:
            for number, (samples, outcome, words, answered, final) in enumerate(cases):
                folder, report = Path(temporary) / str(number), tau2_report(samples, outcome=outcome)
                self.assertEqual((report["state"], report["summary"]["scores"]), ("incomplete", None))
                if outcome != "customer_server_exited":  # the lane's own word for such conversations is the outcome that this report carries
                    self.assertEqual(tau2.no_outcome(report["items"], True), outcome)
                self.write(folder, "tau2_retail", report)
                self.write(folder, "ifbench", lane_report("ifbench-30-v1", "prompt_level_loose", 15, [500] * 30, 16384))
                summary = index.write_report(folder, self.setup(components=("ifbench", "tau2_retail")), {"tau2_retail": {"outcome": outcome, "regrade": None, "problem": None}})
                one = summary["components"][1]
                self.assertEqual((one["score"], one["counted"], one["state"], one["outcome"], one["answered"], one.get("outcome_in_words")), (None, False, "incomplete", outcome, answered, words))
                # What came to nothing is still counted by name. No sentence and no bound speaks of a score that there is not.
                held = one["conversations"]["counted_as_not_passed"]
                self.assertEqual((held["conversations"], held["in_words"], held["rate_if_they_had_passed"], one.get("caveats"), one.get("score_if_all_right")), (2 if final else 0, None, None, None, None))
                self.assertEqual((summary["index"]["value"], summary["index"]["components_counted"], summary["index"]["complete"]), (50.0, ["ifbench"], False))
                self.assertIn("Tool use (tau2 retail, no score: %s)" % words, summary["index"]["not_measured"])
                text = (folder / "index-report.txt").read_text()
                self.assertIn("no score: %s (%d of 12 answered)" % (words, answered), text)
                self.assertIn("Tool use                       -   not measured (no counted score: tau2 retail)", text)
                self.assertIn("No score: %s (%d of 12 answered)" % (words, answered), __import__("html").unescape((folder / "index-report.html").read_text()))
                self.assertNotIn(outcome, text)  # the lane's word stays in the saved figures and is not what a reader gets
                self.assertEqual(index.ended_for_good(folder / "runs" / "tau2_retail"), outcome if final else None)
            # An ending that needs no explaining is passed on as it is.
            self.assertEqual((index.in_words({"outcome": "wall_time_limit"}), index.in_words({"outcome": None})), ("wall_time_limit", None))

    def test_every_ending_that_the_adapters_can_name_has_a_sentence_and_only_a_final_one_is_not_asked_again(self):
        # The adapters' own lists. A name added there without a sentence here fails this test.
        self.assertEqual(set(index.ENDINGS), {*tau2.NO_OUTCOME, *tau2.FINAL, *automation.NO_OUTCOME, lane.TOO_MANY_WITHOUT_A_GRADE, lane.RECORDED_TWICE, "customer_server_exited", "memory_pressure_critical",
                                              "the_grader_could_not_test_a_program"})
        self.assertFalse([name for name, words in index.ENDINGS.items() if "_" in words])
        self.assertTrue(index.ENDINGS["memory_pressure_critical"].startswith("started, stopped at the memory guard"))
        # One name is both benchmarks', and after it both can be continued. The names of folders from before are final, as they were then.
        self.assertEqual(automation.SERVER_FAILED, tau2.SERVER[0])
        continued = {*tau2.SERVER, automation.SERVER_FAILED, "customer_server_exited", "memory_pressure_critical", "interrupted", "wall_time_limit", "server_exited", lane.TOO_MANY_WITHOUT_A_GRADE, lane.RECORDED_TWICE}
        final = {*tau2.FINAL, *tau2.NO_OUTCOME, *automation.NO_OUTCOME} - continued
        with tempfile.TemporaryDirectory() as temporary:
            for name in sorted(final | continued):
                report = lane_report("tau2-retail-12-v1", "correct", 1, [500] * 3, 8192, state="incomplete")
                report["attempts"] = [{"outcome": name, "wall_seconds": 60.0}]
                self.write(Path(temporary) / name, "tau2_retail", report)
                self.assertEqual(index.ended_for_good(Path(temporary) / name / "runs" / "tau2_retail"), name if name in final else None, name)
                self.assertEqual((index.ending_in_words(report) or "").endswith(index.CANNOT_CONTINUE), name in final, name)
            self.assertIsNone(index.ended_for_good(Path(temporary) / "no-such-run"))

    def test_automation_bench_is_not_asked_again_once_its_tasks_without_a_grade_are_too_many(self):
        ids = lane.load_panel("automation-bench-12-v1")["item_ids"]

        def ended(lost, missing=0, limit=1, outcome=lane.TOO_MANY_WITHOUT_A_GRADE):
            items = [{"item_id": name, "stratum": name.split(".")[0], "status": "ungraded" if place < lost else "missing" if place >= len(ids) - missing else "graded",
                      "no_outcome": automation.NO_OUTCOME[-1] if place < lost else None} for place, name in enumerate(ids)]
            return {"state": "incomplete", "attempts": [{"outcome": outcome}], "items": items, "summary": {"without_a_grade": {"limit": {"items": limit}}},
                    "no_score": {"reason": outcome, "words": "%d of 12 items have no grade" % (lost + missing)}}

        self.assertTrue(automation.owns(ended(2)["items"]))
        self.assertTrue(index.cannot_continue(ended(2)))
        self.assertTrue(index.cannot_continue(ended(2, missing=6)))  # the lane stopped asking, because no score could come of it
        self.assertTrue(index.cannot_continue(ended(1, limit=0)))  # a narrow interval allows fewer than one in twenty
        self.assertFalse(index.cannot_continue(ended(1, missing=1)))  # what was not saved is asked again
        self.assertFalse(index.cannot_continue(ended(2, outcome=automation.SERVER_FAILED)))
        self.assertEqual(index.ending_in_words(ended(2)), "2 of 12 items have no grade. " + index.CANNOT_CONTINUE)
        # The same name for a benchmark of single questions, such as a grader that could not work: the saved replies are graded again.
        other = {**ended(2), "items": [{"item_id": str(number), "status": "ungraded"} for number in range(12)]}
        self.assertFalse(index.cannot_continue(other))
        self.assertEqual(index.ending_in_words(other), "2 of 12 items have no grade. The same command asks what has no reply and has the saved replies graded again")

    def test_the_floor_in_a_tau2_report_is_the_panels_and_the_two_have_to_agree(self):
        for tier in index.TIERS:
            panel = lane.load_panel(index.TIERS[tier]["tau2_retail"])
            written = tau2.report_fields(panel)["passes_when_nothing_is_done"]  # what the lane puts into report.json
            self.assertEqual(written / len(panel["item_ids"]), index.floor_of("tau2_retail", panel["panel_id"]), tier)
        with tempfile.TemporaryDirectory() as temporary:
            folder, report = Path(temporary), tau2_report(twelve_conversations())
            self.assertEqual(report["passes_when_nothing_is_done"], 0)
            self.write(folder, "tau2_retail", report)
            self.assertEqual((index.component_result("tau2_retail", "tau2-retail-12-v1", folder / "runs" / "tau2_retail", {})["floor"]), 0.0)
            # A report that names another floor than the panel was not made on this panel as it is: no score from it.
            report["passes_when_nothing_is_done"] = 3
            (folder / "runs/tau2_retail/report.json").write_text(json.dumps(report))
            one = index.component_result("tau2_retail", "tau2-retail-12-v1", folder / "runs" / "tau2_retail", {})
            self.assertEqual((one["score"], one["counted"], one["problem"]), (None, False, "its saved run says that 3 of its tasks pass when nothing is done, and the panel says 0"))

    def test_tool_calls_that_could_not_be_read_and_passes_on_a_limit_are_said(self):
        talk, failed = conversations.talk, "The retail database does not match the expected state."
        unread = "Error code: 500 - Failed to parse input at pos 12: <tool_call>\n<function=cancel_order"
        samples = [talk(str(number)) for number in range(8)]
        # A reply that the server could not read: the model's failure. The harness drops the turn, goes on and grades.
        samples.append(talk("8", rounds=(("I want to cancel my order.", [["find_user", {"name": "Ann"}]], {"error": unread}), ("Hello? Are you there?", [], "Yes.")), score="I", why=failed))
        # Two calls whose arguments were no JSON: the server passed them on, and Inspect refused them with a message to the model.
        broken = talk("9")
        for event in [event for event in broken["events"] if event["event"] == "tool"]:
            event["error"] = {"type": "parsing", "message": "Error parsing the following tool call arguments"}
        samples.append(broken)
        # Two conversations that the limit of replies ended. One of them passes: its task needed no change, and the agent changed nothing.
        looping = (("Go on.", [["find_user", {"name": "Ann"}]] * 5, None),)
        samples += [talk("10", rounds=looping, last=None, limit="turn", score="C"), talk("11", rounds=looping, last=None, limit="turn", score="I", why=failed)]
        with tempfile.TemporaryDirectory() as temporary:
            folder, report = Path(temporary), tau2_report(samples)
            shown = report["summary"]["conversations"]
            self.assertEqual((report["state"], shown["replies_the_server_could_not_read"], shown["tool_calls_not_json"], shown["passed_on_a_limit"], shown["without_an_outcome"]),
                             ("complete", 1, 2, 1, {}))
            self.write(folder, "tau2_retail", report)
            one = index.component_result("tau2_retail", "tau2-retail-12-v1", folder / "runs" / "tau2_retail", {})
            self.assertEqual((one["score"], one["counted"], one["passed"]), (10 / 12, True, 10))
            self.assertEqual({key: one["conversations"][key] for key in ("replies_the_server_could_not_read", "tool_calls_not_json", "passed_on_a_limit", "replies_cut_by_the_context")},
                             {"replies_the_server_could_not_read": 1, "tool_calls_not_json": 2, "passed_on_a_limit": 1, "replies_cut_by_the_context": 0})
            said = "\n".join(one["remarks"])
            self.assertIn("2 conversations ended on the limit of turns or messages, not by the customer, and were graded as they stood. 1 of them passed all the same", said)
            self.assertIn("the model wrote 3 tool calls that could not be read: 1 replies that the server could not read at all, each of which cost the model its turn, "
                          "and 2 calls whose arguments were no JSON, which were refused with a message to the model", said)
            # The count of tries without a reply is the lane's, with the client's own repeats in it, and is said as that.
            self.assertEqual(one["failed_attempts"], shown["failed_attempts"])
            self.assertIn("%d tries of requests to the model got no reply. Where a later try was answered, the reply graded here is that later one" % shown["failed_attempts"], said)
            self.assertNotIn("most often after a tool call", said)
            # Without any of these, none of it is said.
            self.write(folder / "plain", "tau2_retail", tau2_report([talk(str(number)) for number in range(12)]))
            plain = index.component_result("tau2_retail", "tau2-retail-12-v1", folder / "plain" / "runs" / "tau2_retail", {})
            self.assertEqual([line[:40] for line in plain["remarks"]], ["customer played by spark-x2.6-4b-q4_k_m ", "no reply shows any thinking, although it"])
            # How near the context came: after a request of 30,000 tokens a reply of 8,192 would not have fitted into 32,768.
            long = [talk(str(number)) for number in range(12)]
            [event for event in long[3]["events"] if event["event"] == "model" and event.get("role") != "user"][-1]["output"]["usage"]["input_tokens"] = 30000
            self.write(folder / "long", "tau2_retail", tau2_report(long))
            near = index.component_result("tau2_retail", "tau2-retail-12-v1", folder / "long" / "runs" / "tau2_retail", {})
            self.assertEqual((near["conversations"]["longest_request_tokens"], near["context_tokens"], plain["conversations"]["longest_request_tokens"] < 1000), (30000, 32768, True))
            self.assertIn("the longest request had 30,000 tokens of the context's 32,768, so a reply of full length after it would not have fitted", near["remarks"])

    def test_reply_limit_figures_are_shown_only_for_a_component_with_a_score(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            self.write(folder, "ifbench", lane_report("ifbench-30-v1", "prompt_level_loose", 15, [500] * 30, 16384))
            self.write(folder, "mmlu_pro", lane_report("mmlu-pro-28-v1", "correct", 3, [300] * 10, 8192, state="incomplete"))
            summary = index.write_report(folder, self.setup(components=("ifbench", "mmlu_pro")), {})
            self.assertEqual(summary["components"][1]["passed_within"]["1024"], 3)  # counted over the ten replies there are
            text = (folder / "index-report.txt").read_text()
            limits = text.split("Would a smaller reply limit have changed the score?")[1]
            self.assertIn("  IFBench          1024: 15", limits)
            self.assertNotIn("MMLU-Pro", limits.split("\n\n")[0])  # three right of ten answered is not what a limit kept of a score
            self.assertNotIn("<h3>MMLU-Pro</h3>", (folder / "index-report.html").read_text().split("Would a smaller reply limit have changed the score?")[1].split("</details>")[0])
            # With no finished component the heading is not there either.
            self.write(folder / "none", "mmlu_pro", lane_report("mmlu-pro-28-v1", "correct", 3, [300] * 10, 8192, state="incomplete"))
            index.write_report(folder / "none", self.setup(components=("mmlu_pro",)), {})
            self.assertNotIn("Would a smaller reply limit", (folder / "none" / "index-report.txt").read_text())

    def test_the_other_tiers_are_projected_from_the_time_per_question_seen(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            self.write(folder, "ifbench", lane_report("ifbench-30-v1", "prompt_level_loose", 15, [500] * 30, 16384, wall=300.0))
            self.write(folder, "mmlu_pro", lane_report("mmlu-pro-28-v1", "correct", 21, [300] * 28, 8192, wall=280.0))
            self.write(folder, "bbeh_mini", lane_report("bbeh-mini-23-v1", "correct", 12, [900] * 23, 16384, wall=230.0))
            hours = index.write_report(folder, self.setup(), {})["projected_hours"]
            self.assertEqual(hours["quick"], round((300 + 280 + 230) / 3600, 2))
            self.assertEqual(hours["full"], round(10 * (300 + 1000 + 460) / 3600, 2))  # ten seconds a question: 300, 1,000 and 460 questions
            # A conversation is projected as a conversation: 12 took 40 minutes with the customer's replies, so 36 take two hours and 114 over six.
            self.write(folder, "tau2_retail", tau2_report(twelve_conversations(), wall=2400.0))
            hours = index.write_report(folder, self.setup(components=("ifbench", "mmlu_pro", "bbeh_mini", "tau2_retail")), {})["projected_hours"]
            self.assertEqual(hours["quick"], round((300 + 280 + 230 + 2400) / 3600, 2))
            self.assertEqual((hours["standard"], hours["full"]), (round((1000 + 2000 + 1150 + 7200) / 3600, 2), round((3000 + 10000 + 4600 + 22800) / 3600, 2)))

    def test_the_page_holds_every_figure_and_needs_no_script_or_network(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            self.write(folder, "ifbench", lane_report("ifbench-30-v1", "prompt_level_loose", 15, [500] * 20 + [16384] * 10, 16384))
            self.write(folder, "mmlu_pro", lane_report("mmlu-pro-28-v1", "correct", 21, [300] * 28, 8192))
            summary = index.write_report(folder, self.setup(), {"bbeh_mini": {"problem": "the model <does not> fit"}})
            page = (folder / "index-report.html").read_text()
            self.assertTrue(page.startswith("<!DOCTYPE html>"))
            for forbidden in ("<script", "http://", "https://", "src=", "@import", "url("):
                self.assertNotIn(forbidden, page)
            self.assertIn("%.1f" % summary["index"]["value"], page)
            for one in summary["components"]:
                self.assertIn(one["name"], page)
                if one["score"] is not None:
                    self.assertIn("%.1f%%" % (100 * one["score"]), page)
            self.assertIn("No score: the model &lt;does not&gt; fit", page)  # text from a run is never markup
            self.assertNotIn("<does not>", page)  # nowhere: not in the table, not among the remarks
            # A label with markup in it stays text in the title, the heading and its tooltip.
            setup = self.setup()
            setup["model"] = {"label": '<b onmouseover="x">bold</b> & "quoted"', "sha256": "2" * 64}
            index.write_report(folder, setup, {"bbeh_mini": {"problem": "the model <does not> fit"}})
            page = (folder / "index-report.html").read_text()
            for raw in ("<b onmouseover", "<b ", '"quoted"', "<does not>"):
                self.assertNotIn(raw, page.replace('<body class="ig-report">', ""))
            self.assertGreaterEqual(page.count("&lt;b onmouseover=&quot;x&quot;&gt;bold&lt;/b&gt; &amp; &quot;quoted&quot;"), 3)
            self.assertIn("10 of 30 replies cut off", page)
            self.assertIn("Within 8,192 tokens", page)
            self.assertIn("not measured", page)
            self.assertEqual(page.count("<svg"), page.count("</svg>"))

    def test_one_report_has_no_spider_chart_and_each_bar_says_what_is_not_counted_and_ticks_its_own_floor(self):
        import re
        with tempfile.TemporaryDirectory() as temporary:
            folder, tools = Path(temporary), index.TIERS["quick"]["bfcl_single"]
            # MMLU-Pro with a regrade that differs is not counted. IFBench with thinking text in its answers is, and so is BBEH mini.
            self.write(folder, "ifbench", lane_report("ifbench-30-v1", "prompt_level_loose", 15, [500] * 30, 16384, thinking_left=3))
            self.write(folder, "mmlu_pro", lane_report("mmlu-pro-28-v1", "correct", 7, [300] * 28, 8192), regrade=False)
            self.write(folder, "bbeh_mini", lane_report("bbeh-mini-46-v1", "correct", 23, [900] * 46, 16384))
            self.write(folder, "bfcl_single", lane_report(tools, "correct", 30, [700] * 40, 8192))
            similar = [0.19] * 12 + [0.5] * 12
            long = lane_report("mrcr-8needle-32k-24-v1", "mrcr_score", 0, [700] * 24, 8192)
            for item, value in zip(long["items"], similar):
                item["scores"] = {"mrcr_score": value}
            long["summary"]["scores"] = {"mrcr_score": {"mean": sum(similar) / 24}}
            self.write(folder, "mrcr", long)
            index.write_report(folder, self.setup(asked=BBEH_46, components=("ifbench", "mmlu_pro", "bbeh_mini", "mrcr", "bfcl_single")), {})
            page = (folder / "index-report.html").read_text()
            # One run has no spider chart: with a few spokes it is a kite whose area depends on their order, and it cannot show intervals.
            for gone in ('<div class="ci-radar">', "<polygon", "Across the benchmarks", "spoke is"):
                self.assertNotIn(gone, page)
            # Each benchmark is a row with its bar. What is not counted says so under its name, and the number of questions is in words.
            under = dict(re.findall(r'<div class="ci-name"><b>([^<]+)</b><span class="meta">([^<]+)</span>', page))
            self.assertEqual({name: under[name] for name in ("MMLU-Pro", "BFCL single-turn")}, {"MMLU-Pro": "28 questions · not counted", "BFCL single-turn": "40 questions · diagnostic, not counted"})
            self.assertEqual({name for name, words in under.items() if "not counted" in words}, {"MMLU-Pro", "BFCL single-turn"})
            # A floor is a dashed tick on its own bar, with a rim in the card's colour under it so that it shows on the bar too.
            self.assertEqual(sorted(re.findall(r'aria-label="([^":]+): [^"]*">(?:(?!</svg>).)*Floor, the score without the skill: ([0-9.]+%)', page)),
                             [("BBEH mini", "8.4%"), ("BFCL single-turn", "20.0%"), ("MMLU-Pro", "12.9%"), ("OpenAI MRCR" if "<b>OpenAI MRCR</b>" in page else "MRCR", "19.0%")])
            self.assertEqual(page.count('stroke="var(--surface)" stroke-width="4.5"/><line'), 4)
            # The reply-limit curve ends at the score itself: 34.5%, from sums that were not rounded on the way.
            curve = page.split("<h3>MRCR</h3>")[1].split("</svg>")[0]
            self.assertIn(">34.5%</text>", curve)
            self.assertNotIn("34.6%", page)
            text = (folder / "index-report.txt").read_text()
            self.assertIn("  MRCR             1024: 8.3  2048: 8.3", text)  # the text rounds what it shows; the saved sums stay as they are
            self.assertIn("The index's interval comes from the rows' intervals alone.", text)
            # A benchmark without a score is a gap: its neighbours are not joined across it, and nothing is filled.
            self.write(folder / "gap", "ifbench", lane_report("ifbench-30-v1", "prompt_level_loose", 15, [500] * 30, 16384))
            self.write(folder / "gap", "mmlu_pro", lane_report("mmlu-pro-28-v1", "correct", 7, [300] * 28, 8192))
            self.write(folder / "gap", "bfcl_single", lane_report(tools, "correct", 30, [700] * 40, 8192))
            index.write_report(folder / "gap", self.setup(asked=BBEH_46, components=("ifbench", "mmlu_pro", "bbeh_mini", "bfcl_single")), {"bbeh_mini": {"problem": "the model does not fit"}})
            gap = (folder / "gap" / "index-report.html").read_text()
            # A benchmark without a score keeps its row: a dotted line where the bar would be, and in words why there is none.
            self.assertIn('aria-label="BBEH mini: no score"><line x1="0" y1="15" x2="600" y2="15" stroke="var(--line2)" stroke-dasharray="2 6"/></svg>', gap)
            self.assertIn('<b>No score</b><span class="meta">No score: the model does not fit</span>', gap)

    def test_a_comparisons_chart_keeps_the_order_of_the_index_and_long_names_keep_to_their_column(self):
        import re
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            long_name = "a_name_without_any_place_to_break_it_0123456789_0123456789_q4_k_m"
            # The first run named has no MMLU-Pro. Its spoke still stands with the other reasoning benchmark, before IFBench.
            first = self.quick_run(root / "first", "<b>short</b>", {"ifbench": 15, "bbeh_mini": 23}, components=("ifbench", "bbeh_mini"))
            second = self.quick_run(root / "second", long_name, {"ifbench": 20, "mmlu_pro": 14, "bbeh_mini": 23})
            # In the second run IFBench is not counted: its regrade gave other grades.
            regraded(root / "second/runs/ifbench", identical=False)
            code, said = self.compared(first, second, "--html", root / "page.html")
            self.assertEqual(code, 0)
            page = (root / "page.html").read_text()
            # Every benchmark that either run asked is a group, with a row for each run in the order the runs were given, each in its own colour.
            self.assertEqual(re.findall(r'<div class="ci-group"><span>([^<]+)</span>', page), ["IFBench", "MMLU-Pro", "BBEH mini"])
            ifbench = page.split('<div class="ci-group"><span>IFBench</span>')[1].split('<div class="ci-group">')[0]
            self.assertEqual(re.findall(r'<i class="ci-swatch" style="background:(var\(--series[-\d]*\))"></i>', ifbench), ["var(--series)", "var(--series-2)"])
            self.assertIn('<b>66.7%</b><span class="meta">Not counted</span>', ifbench)  # the second run's IFBench: drawn, and not counted
            # These runs count fewer than three categories, so no outline can be drawn of them: the bars are the whole picture.
            self.assertNotIn('<div class="ci-radar">', page)
            # A long name wraps inside its column and carries its whole text as a tooltip. Markup in a name stays text.
            self.assertIn(".ig-report .ci-name,.ig-report .ci-figure{display:flex;flex-direction:column;min-width:0;overflow-wrap:anywhere}", page)
            self.assertIn('<div class="ci-name" title="%s"><b><i class="ci-swatch" style="background:var(--series-2)"></i>%s</b>' % (long_name, long_name), page)
            self.assertNotIn("<b>short</b>", page)
            self.assertIn("&lt;b&gt;short&lt;/b&gt;", page)

    def test_two_reports_alone_give_the_same_intervals_as_the_two_run_folders(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name, passed in (("strong", (24, 24, 30)), ("weak", (12, 12, 31))):
                self.write(root / name, "ifbench", lane_report("ifbench-30-v1", "prompt_level_loose", passed[0], [500] * 30, 16384))
                self.write(root / name, "mmlu_pro", lane_report("mmlu-pro-28-v1", "correct", passed[1], [300] * 28, 8192))
                self.write(root / name, "bbeh_mini", lane_report("bbeh-mini-46-v1", "correct", passed[2], [900] * 46, 16384))
                self.save(root / name, {**self.setup(asked=BBEH_46), "protocol": "reference_v1", "reply_limits": {"ifbench": 16384}, "model": {"label": name, "sha256": "2" * 64}})
                report = json.loads(json.dumps(index.read_run(root / name)))
                for row in report["components"]:
                    if row["score"] is None:
                        continue
                    self.assertEqual((len(row["passed_by_question"]), row["passed_by_question"].count("1"), set(row["passed_by_question"]) - {"0", "1"}), (row["questions"], row["passed"], set()))
                    saved = json.loads((root / name / "runs" / row["component"] / "report.json").read_text())
                    told = dict(zip(map(str, lane.load_panel(row["panel"])["item_ids"]), row["passed_by_question"]))  # the panel's order, whatever the harness's was
                    self.assertEqual(told, {str(item["item_id"]): "%d" % (item["scores"][index.COMPONENTS[row["component"]]["metric"]] >= 1) for item in saved["items"]})
                (root / (name + ".json")).write_text(json.dumps(report))
            three, files = ["ifbench", "mmlu_pro", "bbeh_mini"], (root / "strong.json", root / "weak.json")
            for alpha in (0.05, 0.05 / 3):
                self.assertEqual(index.difference(*files, three, alpha), index.difference(root / "strong", root / "weak", three, alpha))
            told = []
            for pair in ((root / "strong", root / "weak"), files):
                out = io.StringIO()
                with redirect_stdout(out):
                    self.assertEqual(index.main(["compare", *map(str, pair)]), 0)
                told.append(out.getvalue())
            self.assertEqual(*told)
            # What does not add up, is of another set of questions, or was never said, pairs nothing.
            for change in ({"passed_by_question": None}, {"passed": 23}, {"items_sha256": "0" * 64}, {"passed_by_question": "1" * 24}, {"passed_by_question": "1" * 24 + "x" * 6}):
                report = json.loads(files[0].read_text())
                next(row for row in report["components"] if row["component"] == "ifbench").update(change)
                (root / "changed.json").write_text(json.dumps(report))
                with self.assertRaisesRegex(index.IndexError_, "does not say which questions of IFBench passed"):
                    index.difference(root / "changed.json", files[1], ["ifbench"])

    def test_which_questions_passed_is_said_only_where_one_character_can_say_it(self):
        for component, why in (("mrcr", "scores_in_parts"), ("scicode", "problems_of_several_steps"), ("terminal_bench", "agent_tasks")):
            self.assertEqual(index.by_question(component, "any", {}), {"passed_by_question": None, "passed_by_question_because": why})
        panel = "tau2-retail-36-v1"  # a conversation is one question
        names = list(map(str, lane.load_panel(panel)["item_ids"]))
        self.assertEqual(index.by_question("tau2_retail", panel, {name: (float(at == 2), 1) for at, name in enumerate(names)})["passed_by_question"], "001" + "0" * 33)
        # Two reports are paired by the digest of their questions, which has no order: so no two panels of the same questions may have two orders.
        orders = {}
        for path in sorted((index.ROOT / "runtime/public_harness/panels").glob("*.json")):
            held = json.loads(path.read_text(encoding="utf-8"))
            if held.get("item_ids"):
                asked = list(map(str, held["item_ids"]))
                self.assertEqual(orders.setdefault((held["benchmark"], tuple(sorted(asked))), asked), asked, path.name)

    def test_two_models_are_compared_on_the_same_questions(self):
        with tempfile.TemporaryDirectory() as temporary:
            strong, weak, other = Path(temporary) / "strong", Path(temporary) / "weak", Path(temporary) / "other"
            for folder, passed in ((strong, (24, 24, 30)), (weak, (12, 12, 12))):
                self.write(folder, "ifbench", lane_report("ifbench-30-v1", "prompt_level_loose", passed[0], [500] * 30, 16384))
                self.write(folder, "mmlu_pro", lane_report("mmlu-pro-28-v1", "correct", passed[1], [300] * 28, 8192))
                self.write(folder, "bbeh_mini", lane_report("bbeh-mini-46-v1", "correct", passed[2], [900] * 46, 16384))
                self.save(folder, {**self.setup(asked=BBEH_46), "protocol": "reference_v1", "reply_limits": {"ifbench": 16384}, "model": {"label": folder.name, "sha256": "2" * 64}})
            three = ["ifbench", "mmlu_pro", "bbeh_mini"]
            found = index.difference(strong, weak, three)
            # Instructions: 80 - 40. Reasoning: the mean of (24 - 12) / 28 and (30 - 12) / 46. The index is the mean of the two.
            self.assertEqual(found["index_difference"], round(100 * ((24 - 12) / 30 + ((24 - 12) / 28 + (30 - 12) / 46) / 2) / 2, 1))
            self.assertEqual(found["verdict"], "first is higher")
            self.assertEqual(found["components"]["ifbench"]["better_for_first"], 12)
            self.assertEqual(index.difference(weak, strong, three)["verdict"], "second is higher")
            same = index.difference(strong, strong, three)
            self.assertEqual((same["verdict"], same["higher"], same["index_difference"]), ("no clear difference", None, 0.0))
            # No question differed, which does not prove that none would: the interval is not a point.
            self.assertEqual(same["interval"][0], -same["interval"][1])
            self.assertGreater(same["interval"][1], 3.0)
            self.assertAlmostEqual(same["components"]["ifbench"]["interval"][1], round(100 * 1.96 * index.wilson(0, 30)[1] / 1.959964, 1))
            # The interval of a paired difference is the lane's own for pass or fail: 12 questions better for the first, none for the second.
            part = found["components"]["ifbench"]
            low, high = paired_difference.score_interval(12, 0, 30, 0.05)
            self.assertEqual((part["difference"], part["interval"], part["interval_from"]), (40.0, [round(100 * low, 1), round(100 * high, 1)], "the score interval for paired pass or fail"))
            self.assertTrue(0 < part["interval"][0] < 40.0 < part["interval"][1])
            # The index's difference is put together from those intervals as the index is: weights 1/2 for IFBench, 1/4 for each of the other two.
            ends = {name: [end / 100 for end in found["components"][name]["interval"]] for name in three}
            middle = {name: found["components"][name]["difference"] / 100 for name in three}
            weight = {"ifbench": 0.5, "mmlu_pro": 0.25, "bbeh_mini": 0.25}
            value = sum(weight[name] * (24 - 12) / 30 if name == "ifbench" else weight[name] * ((24 - 12) / 28 if name == "mmlu_pro" else (30 - 12) / 46) for name in three)
            below = sum((weight[name] * (middle[name] - ends[name][0])) ** 2 for name in three) ** 0.5
            above = sum((weight[name] * (ends[name][1] - middle[name])) ** 2 for name in three) ** 0.5
            self.assertAlmostEqual(found["interval"][0], 100 * (value - below), delta=0.11)  # the ends of the parts were rounded to one decimal
            self.assertAlmostEqual(found["interval"][1], 100 * (value + above), delta=0.11)
            self.assertEqual((found["level"], found["questions"]), (0.95, 104))
            # One component alone: the index's difference has that component's interval.
            alone = index.difference(strong, weak, ["ifbench"])
            self.assertEqual(alone["interval"], alone["components"]["ifbench"]["interval"])
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(index.main(["compare", str(weak), str(strong)]), 0)
            text = out.getvalue()
            self.assertLess(text.index("strong"), text.index("weak"))  # the higher index first
            self.assertIn("weak  vs  strong:  index -", text)
            self.assertIn("->  strong is higher", text)
            # A label that holds the word "first" or "second" stays whole in the verdict.
            for folder, label in ((strong, "second-try"), (weak, "base")):
                record = json.loads((folder / "index-run.json").read_text())
                record["setup"]["model"]["label"] = label
                (folder / "index-run.json").write_text(json.dumps(record))
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(index.main(["compare", str(strong), str(weak), "--html", str(Path(temporary) / "names.html")]), 0)
            self.assertIn("->  second-try is higher", out.getvalue())
            self.assertNotIn("base-try", out.getvalue() + (Path(temporary) / "names.html").read_text())
            for folder, label in ((strong, "strong"), (weak, "weak")):
                record = json.loads((folder / "index-run.json").read_text())
                record["setup"]["model"]["label"] = label
                (folder / "index-run.json").write_text(json.dumps(record))
            page = Path(temporary) / "both.html"
            with redirect_stdout(io.StringIO()):
                self.assertEqual(index.main(["compare", str(weak), str(strong), "--html", str(page)]), 0)
            markup = page.read_text()
            self.assertLess(markup.index("</i>weak</b>"), markup.index("</i>strong</b>"))  # in the order given, not ranked: sorted by score they would read as a ranking
            self.assertIn('<p class="result">strong is higher: −', markup)  # what is established stands first, as the first run minus the second
            self.assertLess(markup.index('<p class="result">'), markup.index('<div class="ci-row">'))
            for words in ("Capability index: 2 models", "weak − strong", "strong is higher", "IFBench", "BBEH mini"):
                self.assertIn(words, markup)
            for forbidden in ("<script", "http://", "https://"):
                self.assertNotIn(forbidden, markup)
            # Another reply limit is another measurement.
            self.write(other, "ifbench", lane_report("ifbench-30-v1", "prompt_level_loose", 12, [500] * 30, 8192))
            self.save(other, {**self.setup(asked=BBEH_46, components=("ifbench",)), "protocol": "reference_v1", "reply_limits": {"ifbench": 8192}})
            out = io.StringIO()
            with redirect_stdout(out):  # IFBench is left out for it, and these two share nothing else
                self.assertEqual(index.main(["compare", str(strong), str(other)]), 0)
            self.assertIn(index.NOT_MATCHED + ".\n" + index.OWN_INDEX, out.getvalue())
            self.assertIn("IFBench is left out of the differences: strong and m had other reply limits (16,384; 8,192 tokens), which is another measurement.", out.getvalue())
            # A run that lacks a component is still compared on the ones both have, and the missing one is shown as such.
            fewer = Path(temporary) / "fewer"
            self.write(fewer, "ifbench", lane_report("ifbench-30-v1", "prompt_level_loose", 20, [500] * 30, 16384))
            self.write(fewer, "mmlu_pro", lane_report("mmlu-pro-28-v1", "correct", 20, [300] * 28, 8192))
            self.save(fewer, {**self.setup(asked=BBEH_46, components=("ifbench", "mmlu_pro")), "protocol": "reference_v1", "reply_limits": {"ifbench": 16384},
                              "model": {"label": "fewer", "sha256": "2" * 64}})
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(index.main(["compare", str(strong), str(fewer), "--html", str(Path(temporary) / "fewer.html")]), 0)
            # The two runs count different components, so each index is taken again over the ones both count.
            self.assertIn("The index column is each run's index over the ones that all of them count: ifbench, mmlu_pro", out.getvalue())
            both = index.index_of([one for one in json.loads((strong / "index-report.json").read_text())["components"] if one["component"] != "bbeh_mini"])
            # Each lacks coding and tool use, so each index is an estimate and carries the asterisk.
            self.assertIn("strong                         %5.1f* (%4.1f to %4.1f)" % (both["value"], both["interval"][0], both["interval"][1]), out.getvalue())
            self.assertIn("* An estimated index: not everything that the index counts was measured, and the mean of what was measured stands in for the whole.", out.getvalue())
            self.assertIn(index.capability_index_html.ESTIMATED, (Path(temporary) / "fewer.html").read_text())
            self.assertNotEqual(both["value"], json.loads((strong / "index-report.json").read_text())["index"]["value"])
            self.assertIn("not asked", out.getvalue())
            self.assertNotIn("†", out.getvalue())  # nothing in this table is marked, so no legend either
            self.assertIn("Not run", (Path(temporary) / "fewer.html").read_text())
            self.assertIn("over the components every run counts", (Path(temporary) / "fewer.html").read_text())

    def compared(self, *words):
        from contextlib import redirect_stderr
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            code = index.main(["compare", *map(str, words)])
        return code, out.getvalue()

    def test_a_comparison_reads_the_runs_again_and_not_the_reports_an_older_version_left(self):
        with tempfile.TemporaryDirectory() as temporary:
            panel, folders = index.TIERS["quick"]["bfcl_single"], []
            # Two folders reported while BFCL single-turn was still counted: equal on IFBench, 36 against 20 of 40 with tools.
            with mock.patch.dict(index.COMPONENTS["bfcl_single"], {"diagnostic": False}):
                for name, tools in (("then-a", 36), ("then-b", 20)):
                    folder = Path(temporary) / name
                    self.write(folder, "ifbench", lane_report("ifbench-30-v1", "prompt_level_loose", 15, [500] * 30, 16384))
                    self.write(folder, "bfcl_single", lane_report(panel, "correct", tools, [700] * 40, 8192))
                    then = self.save(folder, {**self.setup(components=("ifbench", "bfcl_single")), "protocol": "reference_v1", "model": {"label": name, "sha256": "2" * 64}})
                    self.assertEqual(then["index"]["components_counted"], ["ifbench", "bfcl_single"])
                    folders.append(folder)
            before = {path: path.read_bytes() for folder in folders for path in folder.rglob("*") if path.is_file()}
            code, said = self.compared(*folders)
            # Today's index counts IFBench alone, on which the two are equal. The old reports would have made the first one higher.
            self.assertEqual(code, 0)
            self.assertIn("then-a  vs  then-b:  index +0.0", said)
            self.assertIn("->  no clear difference", said)
            self.assertNotIn("is higher", said)
            self.assertIn("†", said)  # BFCL single-turn is shown and marked as not counted
            self.assertEqual({path: path.read_bytes() for folder in folders for path in folder.rglob("*") if path.is_file()}, before)  # nothing was written
            # A folder that this version cannot read is refused in a sentence, and one without a saved run is named.
            record = json.loads((folders[0] / "index-run.json").read_text())
            del record["setup"]["panels"]
            (folders[0] / "index-run.json").write_text(json.dumps(record))
            code, said = self.compared(*folders)
            self.assertEqual(code, 2)
            self.assertIn("cannot be read by this version of the command: its saved run has no 'panels'", said)
            self.assertNotIn("Traceback", said)
            (folders[0] / "index-run.json").unlink()
            code, said = self.compared(*folders)
            self.assertEqual((code, "there is no index run in" in said), (2, True))

    def quick_run(self, folder, label, passed, components=("ifbench", "mmlu_pro", "bbeh_mini")):
        """A finished quick run in which the first `passed[component]` questions of each component are right."""
        for component in components:
            panel = index.TIERS["quick"][component]
            self.write(folder, component, lane_report(panel, index.COMPONENTS[component]["metric"], passed[component], [500] * len(lane.load_panel(panel)["item_ids"]), 8192))
        self.save(folder, {**self.setup(components=components), "protocol": "reference_v1", "reply_limits": {name: 8192 for name in components},
                           "model": {"label": label, "sha256": "2" * 64}})
        return folder

    def test_with_several_models_every_pairs_interval_is_widened_for_the_number_of_pairs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            # IFBench: 15, 20 and 11 of 30 right. On 5 questions the second is better than the first and never worse.
            runs = [self.quick_run(root / name, name, {"ifbench": right, "mmlu_pro": 14, "bbeh_mini": 23}) for name, right in (("one", 15), ("two", 20), ("three", 11))]
            code, two = self.compared(runs[0], runs[1], "--json", root / "two.json")
            self.assertEqual(code, 0)
            self.assertIn("Differences on the same questions (first minus second), with 95% intervals:", two)
            self.assertNotIn("widened", two)
            code, three = self.compared(*runs, "--json", root / "three.json", "--html", root / "three.html")
            said = "3 pairs are tested, so each difference's interval is widened to 98.33%, for all 3 to hold together at 95%"
            self.assertIn(said, three)
            self.assertIn("In points. %s." % (said[0].upper() + said[1:]), __import__("html").unescape((root / "three.html").read_text()))
            alone, among = json.loads((root / "two.json").read_text()), json.loads((root / "three.json").read_text())
            self.assertEqual((alone["pairs_tested"], alone["level_of_each_interval"], among["pairs_tested"], among["all_hold_together_at"]), (1, 0.95, 3, 0.95))
            self.assertAlmostEqual(among["level_of_each_interval"], 1 - 0.05 / 3)
            first, same = alone["pairs"][0], among["pairs"][0]
            self.assertEqual((first["first"], first["second"], same["first"], same["second"], same["pairs_tested"]), ("one", "two", "one", "two", 3))
            # The same pair, the same difference, a wider interval: the lane's own at 95% and at 98.33%.
            for found, alpha in ((first, 0.05), (same, 0.05 / 3)):
                low, high = paired_difference.score_interval(0, 5, 30, alpha)
                self.assertEqual(found["components"]["ifbench"]["interval"], [round(100 * low, 1), round(100 * high, 1)])
            self.assertEqual(first["index_difference"], same["index_difference"])
            self.assertLess(same["interval"][0], first["interval"][0])
            self.assertGreater(same["interval"][1], first["interval"][1])
            # Five answers decide this pair at 95% and no longer when three pairs are tested together.
            only = [self.quick_run(root / ("only-" + name), name, {"ifbench": right}, components=("ifbench",)) for name, right in (("one", 15), ("two", 20), ("three", 11))]
            code, pair = self.compared(only[0], only[1], "--html", root / "pair.html")
            self.assertIn("->  two is higher", pair)
            # And a pair that rests on fewer than a hundred shared questions says so, in the text and on the page.
            caution = "this pair rests on 30 shared questions. With so few, a handful of answers decides it"
            self.assertIn(caution, pair)
            self.assertIn("one − two: %s." % caution, (root / "pair.html").read_text())
            self.assertIn("The intervals are at 95%.", (root / "pair.html").read_text())
            # The quick tier's three share 81 questions, which is few too. At exactly as many as the line drawn, nothing is said.
            self.assertIn("this pair rests on 81 shared questions", two)
            with mock.patch.object(index, "FEW_SHARED", 81):
                self.assertNotIn("shared questions", self.compared(runs[0], runs[1])[1])
            code, all_three = self.compared(*only)
            self.assertIn("one  vs  two:  index -16.7", all_three)
            self.assertRegex(all_three, r"one  vs  two:  index -16.7 \(-[0-9.]+ to \+[0-9.]+\)  ->  no clear difference")

    def test_runs_that_share_no_counted_component_keep_their_own_indexes_and_get_no_difference(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            instructions = self.quick_run(root / "a", "only-instructions", {"ifbench": 24}, components=("ifbench",))
            knowledge = self.quick_run(root / "b", "only-knowledge", {"mmlu_pro": 7}, components=("mmlu_pro",))
            code, said = self.compared(instructions, knowledge, "--html", root / "page.html", "--json", root / "pairs.json")
            sentence = "These runs share no counted component, so no difference is given and no run is named as higher. %s." % index.OWN_INDEX
            self.assertEqual((code, sentence.replace(". ", ".\n", 1) in said), (0, True))
            # Each run has an index of its own, 80.0 and 25.0, over another benchmark: both are printed, in the order given, and neither is ranked.
            self.assertIn("80.0*", said)
            self.assertIn("25.0*", said)
            self.assertIn("index", said.splitlines()[2])
            self.assertIn(" 80.0 (62.7 to 90.5)", said)  # the components are still shown
            self.assertNotIn("Differences", said)
            page = (root / "page.html").read_text()
            self.assertIn(sentence, __import__("html").unescape(page))
            for words in ("the differences below", "Differences on the same questions", ">all components<", 'class="result"'):
                self.assertNotIn(words, page)
            for words in ("80.0*", "25.0*", "only-instructions", "only-knowledge", "IFBench", "MMLU-Pro", "80.0%"):
                self.assertIn(words, page)
            found = json.loads((root / "pairs.json").read_text())
            self.assertEqual((found["pairs"], found["pairs_tested"], found["pairs_not_compared"], found["index_column"], [run["index"]["value"] for run in found["runs"]]),
                             ([], 0, [{"first": "only-instructions", "second": "only-knowledge"}], "each_runs_own", [80.0, 25.0]))
            # Nor are the rows put in the order of indexes that are not compared: they stay as they were named.
            code, said = self.compared(knowledge, instructions, "--html", root / "page.html")
            self.assertLess(said.index("only-knowledge"), said.index("only-instructions"))
            self.assertLess((root / "page.html").read_text().index(">only-knowledge<"), (root / "page.html").read_text().index(">only-instructions<"))
            # A mark in the table always has its meaning beside it, also when the runs count different sets.
            panel = index.TIERS["quick"]["bfcl_single"]
            runs = []
            for name, components in (("wide", ("ifbench", "mmlu_pro", "bfcl_single")), ("narrow", ("ifbench", "bfcl_single"))):
                self.write(root / name, "bfcl_single", lane_report(panel, "correct", 30, [700] * 40, 8192))
                runs.append(self.quick_run(root / name, name, {"ifbench": 15, "mmlu_pro": 14}, components=tuple(c for c in components if c != "bfcl_single")))
                record = json.loads((root / name / "index-run.json").read_text())
                record["setup"]["panels"]["bfcl_single"] = panel
                (root / name / "index-run.json").write_text(json.dumps(record))
            code, said = self.compared(*runs)
            self.assertEqual(code, 0)
            self.assertIn("These runs do not count the same components", said)
            self.assertIn("75.0 (59.8 to 85.8) †", said)
            self.assertIn("† shown, and not counted in that model's index.", said)
            code, said = self.compared(runs[0], runs[0])
            self.assertIn("† shown, and not counted in that model's index.", said)
            self.assertNotIn("†", self.compared(instructions, instructions)[1])

    def test_differences_stay_within_a_hundred_points_and_need_the_same_questions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            everything = self.quick_run(root / "all", "all", {"ifbench": 30}, components=("ifbench",))
            nothing = self.quick_run(root / "none", "none", {"ifbench": 0}, components=("ifbench",))
            found = index.difference(everything, nothing, ["ifbench"])
            self.assertEqual((found["index_difference"], found["interval"][1], found["components"]["ifbench"]["interval"][1]), (100.0, 100.0, 100.0))
            self.assertLess(found["interval"][0], 95.0)  # and still an interval, not a point
            self.assertEqual(index.difference(nothing, everything, ["ifbench"])["interval"][0], -100.0)
            # A run whose saved replies are of other questions cannot be paired.
            report = json.loads((nothing / "runs/ifbench/report.json").read_text())
            report["items"][0]["item_id"] = "another"
            (nothing / "runs/ifbench/report.json").write_text(json.dumps(report))
            code, said = self.compared(everything, nothing)
            self.assertEqual((code, "the two runs did not ask the same IFBench questions" in said), (2, True))

    def test_problems_scores_and_tasks_are_paired_by_what_they_are(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, panel = Path(temporary), lane.load_panel("scicode-6-v1")

            def coding(name, passes):
                items = []
                for problem, steps, passed in zip(panel["item_ids"], panel["steps"], passes):
                    rows = [{"item_id": "%s.%d" % (problem, number + 1), "status": "graded", "output_tokens": 900, "hit_token_cap": False, "inline_think_tag": False,
                             "scores": {"passed": float(number < passed)}} for number in range(steps)]
                    items.append({"item_id": problem, "status": "graded", "steps": rows, "scores": {"subproblems": passed, "main_problem": float(passed == steps)}})
                self.write(root / name, "scicode", {
                    "state": "complete", "identity": {"limits": {"output_tokens_per_item": 16384}}, "thinking": {"verdict": "thinking_observed"},
                    "attempts": [{"outcome": "finished", "wall_seconds": 600.0}], "items": items,
                    "summary": {"output_tokens": 23 * 900, "items_with_reasoning": 6, "scores": {
                        "subproblems": {"passed": sum(passes), "steps": 23, "rate": sum(passes) / 23, "interval_95_by_problem": None},
                        "main_problem": {"passed": 0, "rate": 0.0}}}})
                return root / name

            # SciCode: whole problems are paired. Steps passed of 6, 3, 3, 3, 4 and 4: the first run is better on three problems, worse on one.
            mine, theirs = [4, 3, 0, 1, 0, 2], [2, 3, 1, 0, 0, 0]
            found = index.difference(coding("a", mine), coding("b", theirs), ["scicode"])
            part = found["components"]["scicode"]
            self.assertEqual((part["groups"], part["questions"], part["better_for_first"], part["better_for_second"], part["interval_from"]), (6, 23, 3, 1, "Student's t over 6 groups"))
            mean = (sum(mine) - sum(theirs)) / 23
            error = (sum((a - b - mean * steps) ** 2 for a, b, steps in zip(mine, theirs, panel["steps"])) * 6 / 5) ** 0.5 / 23
            self.assertEqual(part["difference"], round(100 * mean, 1))
            self.assertAlmostEqual(part["interval"][0], 100 * (mean - 2.5706 * error), delta=0.06)
            self.assertAlmostEqual(part["interval"][1], 100 * (mean + 2.5706 * error), delta=0.06)
            self.assertEqual(found["verdict"], "no clear difference")
            # Every step passed against none: all six problems differ alike, so there is no spread to measure. The interval is
            # Wilson's for "none of six", and it ends at 100 points, which no difference can pass.
            whole = index.difference(coding("g", list(panel["steps"])), coding("h", [0] * 6), ["scicode"])
            part = whole["components"]["scicode"]
            self.assertEqual((part["difference"], part["interval"], part["interval_from"]), (100.0, [61.0, 100.0], "Wilson, no spread among the 6"))
            self.assertEqual((whole["interval"], whole["verdict"]), ([61.0, 100.0], "first is higher"))
            # MRCR: 24 scores from 0 to 1, paired by conversation, with the lane's resampling of whole conversations.
            scores = {"c": [0.2 + 0.03 * number for number in range(24)], "d": [0.9 - 0.02 * number - (0.1 if number % 3 else 0.0) for number in range(24)]}
            for name, values in scores.items():
                report = lane_report("mrcr-8needle-32k-24-v1", "mrcr_score", 0, [700] * 24, 8192)
                for item, value in zip(report["items"], values):
                    item["scores"] = {"mrcr_score": value}
                report["summary"]["scores"] = {"mrcr_score": {"mean": sum(values) / 24}}
                self.write(root / name, "mrcr", report)
            part = index.difference(root / "c", root / "d", ["mrcr"])["components"]["mrcr"]
            asked = lane.load_panel("mrcr-8needle-32k-24-v1")["item_ids"]  # the resampling goes by the conversations' own names
            low, high = paired_difference.clustered_interval({str(name): [mine - theirs] for name, mine, theirs in zip(asked, scores["c"], scores["d"])}, 0.05)
            self.assertEqual((part["interval"], part["interval_from"]), ([round(100 * low, 1), round(100 * high, 1)], "resampling whole conversations"))
            self.assertEqual(part["difference"], round(100 * (sum(scores["c"]) - sum(scores["d"])) / 24, 1))
            # Terminal-Bench: tasks pass or fail and are paired by their name.
            from infergrade import agent_tasks
            names = [task["name"] for task in agent_tasks.chosen_tasks(agent_tasks.load_tasks(), "sample_12")]
            for name, passed in (("e", 7), ("f", 2)):
                self.write(root / name, "terminal_bench", {
                    "state": "complete", "stopped_by": None, "wall_seconds": 60.0, "identity": {"request": {"limits": {"output_tokens_per_reply": 8192}}},
                    "trials": [{"task": task, "trial": 0, "status": "graded", "passed": number < passed, "output_tokens": 10} for number, task in enumerate(names)],
                    "summary": {"output_tokens": 120, "out_of_time": 0, "turns": 12}}, regrade=None)
            part = index.difference(root / "e", root / "f", ["terminal_bench"])["components"]["terminal_bench"]
            low, high = paired_difference.score_interval(5, 0, 12, 0.05)
            self.assertEqual((part["groups"], part["better_for_first"], part["interval"]), (12, 5, [round(100 * low, 1), round(100 * high, 1)]))

    def test_conversations_are_paired_one_by_one_and_only_between_runs_with_the_same_customer(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            customer = {"label": "spark-x2.6-4b-q4_k_m", "sha256": "3" * 64, "context_tokens": 16384, "threads": 4}

            def made(name, passed, **other):
                self.write(root / name, "tau2_retail", lane_report("tau2-retail-12-v1", "correct", passed, [900] * 12, 8192))
                self.save(root / name, {**self.setup(components=("tau2_retail",)), "protocol": "reference_v1", "reply_limits": {"tau2_retail": 8192},
                                        "model": {"label": name, "sha256": "2" * 64}, "customer": {**customer, **other}})
                return root / name

            first, second = made("first", 9), made("second", 3)
            code, said = self.compared(first, second)
            low, high = paired_difference.score_interval(6, 0, 12, 0.05)  # a conversation is one pass or fail, like a question
            self.assertEqual(code, 0)
            self.assertIn("      tau2 retail      +50.0 (%+.1f to %+.1f)   better for the first on 6, for the second on 0, of 12 conversations" % (100 * low, 100 * high), said)
            self.assertIn("this pair rests on 12 shared questions", said)
            # Another customer file, or the same one with another context or other threads, is another benchmark: the conversations are
            # left out of the differences with the reason, and here nothing else is left to compare.
            for other, change in (("file", {"sha256": "4" * 64}), ("context", {"context_tokens": 8192}), ("threads", {"threads": 8})):
                code, said = self.compared(first, made(other, 3, **change), "--json", root / "left.json")
                self.assertEqual((code, index.NOT_MATCHED in said, "is higher" in said), (0, True, False), other)
                self.assertIn("tau2 retail is left out of the differences: first and %s had other customer models (spark-x2.6-4b-q4_k_m and spark-x2.6-4b-q4_k_m, "
                              "which differ in %s), which is another benchmark." % (other, list(change)[0]), said)
                left = json.loads((root / "left.json").read_text())
                self.assertEqual((left["components_used"], left["components_left_out"], left["pairs"], [(note["component"], note["what"], note["done"], note["differs_in"]) for note in left["notes"]]),
                                 ([], ["tau2_retail"], [], [("tau2_retail", "customer", "left_out", list(change))]), other)

    def test_earlier_reasoning_sent_or_not_is_said_between_models_and_apart_for_one_model_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, customer = Path(temporary), {"label": "spark-x2.6-4b-q4_k_m", "sha256": "3" * 64, "context_tokens": 16384, "threads": 4}

            def made(name, passed, sent=None, digest="2" * 64):
                report = lane_report("tau2-retail-36-v1", "correct", passed, [900] * 36, 8192)
                report["identity"]["model"] = {"sha256": digest}
                if sent:
                    default = sent[0] == "harness_default"
                    report["identity"]["harness"] = {"generate": {} if default else {"reasoning_history": sent[0]}}
                    report["reasoning_history"] = {"sent": sent[0], **({"resolves_to": "all"} if default else {}), "because": sent[1]}
                self.write(root / name, "tau2_retail", report)
                self.save(root / name, {**self.setup(components=("tau2_retail",)), "panels": {"tau2_retail": "tau2-retail-36-v1"}, "protocol": "reference_v1",
                                        "reply_limits": {"tau2_retail": 8192}, "model": {"label": name, "sha256": digest}, "customer": customer})
                return root / name

            old = made("old", 12)
            new = made("new", 24, ("all", "the_template_keeps_earlier_thinking"))
            other = made("other", 20, ("none", "the_template_does_not"), "5" * 64)
            unsaid = made("unsaid", 20, ("none", "the_server_did_not_say"), "6" * 64)
            today, elsewhere = made("today", 26, ("harness_default", None)), made("elsewhere", 26, ("harness_default", None), "7" * 64)
            row = json.loads((old / "index-report.json").read_text())["components"][0]
            self.assertEqual(row["reasoning_history"], {"sent": "none", "because": None})  # from before it was recorded
            row = json.loads((today / "index-report.json").read_text())["components"][0]
            self.assertEqual(row["reasoning_history"], {"sent": "harness_default", "resolves_to": "all", "because": None})
            for pair, done in (((new, today), []), ((new, elsewhere), []), ((old, today), ["left_out"]), ((other, today), ["noted"])):
                self.compared(*pair, "--json", root / "found.json")
                found = json.loads((root / "found.json").read_text())
                self.assertEqual([note["done"] for note in found["notes"] if note["what"] == "reasoning_history"], done, pair)
            for folder, words in ((old, "not sent back for tau2 retail"), (today, "sent back for tau2 retail (the benchmark tool's own default)"), (new, "sent back for tau2 retail (the model's template keeps it)"),
                                  (other, "not sent back for tau2 retail (the model's template does not keep it)"),
                                  (unsaid, "not sent back for tau2 retail (the server did not say whether the model's template keeps it)")):
                self.assertIn("\nThe model's own earlier reasoning was %s.\n" % words, (folder / "index-report.txt").read_text())
                self.assertIn(words, __import__("html").unescape((folder / "index-report.html").read_text()))
            code, said = self.compared(new, other, "--json", root / "found.json")
            found = json.loads((root / "found.json").read_text())
            self.assertEqual((code, found["components_used"], [(note["what"], note["done"], note["values"]) for note in found["notes"]]),
                             (0, ["tau2_retail"], [("reasoning_history", "noted", ["all", "none"])]))
            self.assertIn("In tau2 retail, new and other differ in whether the model got its own earlier reasoning back (sent back; not sent back). "
                          "That can change a score, and leaves nothing out.", said)
            code, said = self.compared(new, other, unsaid)
            self.assertIn("In tau2 retail, the runs differ in whether the model got its own earlier reasoning back (sent back: new; not sent back: other, unsaid).", said)
            self.assertNotIn("earlier reasoning back", self.compared(other, unsaid)[1])
            code, said = self.compared(old, new, "--json", root / "found.json")
            found = json.loads((root / "found.json").read_text())
            self.assertEqual((code, found["components_left_out"], [(note["what"], note["done"]) for note in found["notes"]]), (0, ["tau2_retail"], [("reasoning_history", "left_out")]))
            self.assertIn("tau2 retail is left out of the differences: old and new had one model file asked in two ways "
                          "(its own earlier reasoning not sent back, and sent back), which is another measurement.", said)

    def test_what_two_runs_differ_in_is_left_out_or_noted_and_only_another_mode_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            def made(name, components, passed=10, **changes):
                folder = Path(temporary) / name
                for component in components:
                    panel = changes.get("panels", {}).get(component, index.TIERS["quick"][component])
                    self.write(folder, component, lane_report(panel, index.COMPONENTS[component]["metric"], passed, [500] * len(lane.load_panel(panel)["item_ids"]), changes.get("reply_limits", {}).get(component, 8192)))
                setup = {**self.setup(components=components), "protocol": "reference_v1", "reply_limits": {name: 8192 for name in components},
                         "model": {"label": name, "sha256": "2" * 64}}
                for key, value in changes.items():
                    setup[key] = {**setup[key], **value} if isinstance(value, dict) else value
                self.save(folder, setup)
                return folder

            def compared(*runs):
                code, said = self.compared(*runs, "--json", Path(temporary) / "found.json", "--html", Path(temporary) / "found.html")
                return code, said, json.loads((Path(temporary) / "found.json").read_text()), (Path(temporary) / "found.html").read_text()

            plain, both = made("plain", ("ifbench",)), made("both", ("ifbench", "mmlu_pro"), passed=20)
            code, said, found, _ = compared(plain, both)
            self.assertEqual((code, found["notes"], found["components_left_out"], found["tier"], found["tiers"]), (0, [], [], "quick", ["quick"]))
            # Two runs differ in a limit for a component that the first one named does not have. That component is left out between
            # those two, with what differs, and the rest is compared: whatever the order in which the runs are named.
            short = made("short", ("ifbench", "mmlu_pro"), reply_limits={"mmlu_pro": 2048})
            for order in ((plain, both, short), (both, short, plain), (short, plain, both)):
                code, said, found, page = compared(*order)
                self.assertEqual((code, found["components_used"], found["components_left_out"], len(found["pairs"])), (0, ["ifbench"], ["mmlu_pro"], 3), order)
                self.assertEqual([(note["component"], note["what"], note["done"], sorted(note["runs"]), sorted(note["values"])) for note in found["notes"]],
                                 [("mmlu_pro", "reply_limit", "left_out", ["both", "short"], [[2048], [8192]])], order)
                self.assertRegex(said, r"MMLU-Pro is left out of the differences: (both and short had other reply limits \(8,192; 2,048 tokens\)|"
                                       r"short and both had other reply limits \(2,048; 8,192 tokens\)), which is another measurement\.")
                self.assertEqual(found["notes"][0]["words"] + "." in said and found["notes"][0]["words"] in __import__("html").unescape(page), True, order)
                self.assertEqual({tuple(pair["components"]) for pair in found["pairs"]}, {("ifbench",)}, order)
                # The index column is each run's own index, and says so.
                self.assertIn("\n%s.\n" % index.OWN_INDEX, said)
                self.assertEqual([run["index"]["value"] for run in found["runs"]], [json.loads((folder / "index-report.json").read_text())["index"]["value"] for folder in order])
                self.assertEqual([said.index("\n%s " % folder.name) for folder in order], sorted(said.index("\n%s " % folder.name) for folder in order))  # as given
                self.assertNotIn("MMLU-Pro         ", said.split("Differences on the same questions")[1])
            # Two runs of one model are named by their folders.
            again = made("again", ("ifbench", "mmlu_pro"), reply_limits={"mmlu_pro": 2048}, model={"label": "both"})
            self.assertIn("MMLU-Pro is left out of the differences: both (both) and both (again) had other reply limits", compared(both, again)[1])
            # Another mode is still refused: no question was asked in the same way.
            code, said = self.compared(plain, made("mode", ("ifbench",), protocol="another_v1"))
            self.assertEqual((code, said.strip()), (2, "capability index: plain and mode differ in their mode (reference_v1 and another_v1), so their scores cannot be set side by side."))
            # Another panel of the same benchmark: compared on the questions that both asked. All 30 are among the 300.
            code, said, found, page = compared(plain, made("panel", ("ifbench",), passed=300, panels={"ifbench": "ifbench-300-v1"}))
            words = "plain and panel asked other panels of IFBench (ifbench-30-v1 and ifbench-300-v1): their difference rests on the 30 questions that both asked"
            self.assertEqual((code, [(note["what"], note["done"], note["shared_questions"], note["words"]) for note in found["notes"]], found["pairs"][0]["shared_questions"]),
                             (0, [("panel", "compared_on_shared_questions", 30, words)], {"ifbench": 30}))
            # 10 of the 30 right for the one and all of them for the other: 20 questions better for the second, of the 30 both asked.
            self.assertIn("      IFBench          -66.7", said)
            self.assertIn("better for the first on 0, for the second on 20, of 30 questions that both asked", said)
            self.assertIn("plain  vs  panel:  index -66.7", said)
            self.assertIn(") on the questions both asked  ->  panel is higher", said)
            # Before any difference, one sentence says that the table's numbers are each run's own and the differences are not between them.
            self.assertLess(said.index(index.SHARED_ONLY), said.index("Differences on the same questions"))
            self.assertIn(index.SHARED_ONLY, __import__("html").unescape(page))
            # Another tier is such a pair of panels and nothing more. Of IFBench's 30 and 100 questions only 16 are in both.
            code, said, found, page = compared(plain, made("standard", ("ifbench",), tier="standard", panels={"ifbench": "ifbench-100-v1"}))
            self.assertEqual((code, found["tier"], found["tiers"], found["pairs"][0]["shared_questions"], found["pairs"][0]["questions"]), (0, None, ["quick", "standard"], {"ifbench": 16}, 16))
            self.assertIn("Capability index, tiers quick and standard.", said)
            self.assertIn("quick and standard tier · the same mode for every run · in the order given, not ranked", page)
            self.assertIn("this pair rests on 16 shared questions", said)
            # Panels that share no question leave the component out, and here nothing else is left to compare.
            with mock.patch.object(index, "asked_by_both", lambda component, one, other: []):
                code, said, found, _ = compared(plain, Path(temporary) / "panel")
            self.assertEqual((code, found["components_left_out"], found["pairs"], index.NOT_MATCHED in said), (0, ["ifbench"], [], True))
            self.assertIn("IFBench is left out of the differences: plain and panel asked panels that share no question (ifbench-30-v1 and ifbench-300-v1).", said)
            # A report that does not hold the questions of its panel is no run of it: that is still refused.
            report = json.loads((Path(temporary) / "panel/runs/ifbench/report.json").read_text())
            for number, item in enumerate(report["items"]):
                item["item_id"] = "other-%d" % number
            (Path(temporary) / "panel/runs/ifbench/report.json").write_text(json.dumps(report))
            code, said = self.compared(plain, Path(temporary) / "panel")
            self.assertEqual((code, said.strip().splitlines()[-1]), (2, "capability index: the two runs did not ask the same IFBench questions"))
            # Terminal-Bench with fewer turns for a task is another measurement too.
            names = [task["name"] for task in __import__("infergrade.agent_tasks", fromlist=["x"]).chosen_tasks(
                __import__("infergrade.agent_tasks", fromlist=["x"]).load_tasks(), "sample_12")]
            agents = []
            for name, turns in (("hundred", None), ("three", 3)):
                folder = Path(temporary) / name
                self.write(folder, "terminal_bench", {"state": "complete", "stopped_by": None, "wall_seconds": 60.0, "identity": {"request": {"limits": {"output_tokens_per_reply": 8192}}},
                                                      "trials": [{"task": task, "trial": 0, "status": "graded", "passed": False, "output_tokens": 10} for task in names],
                                                      "summary": {"output_tokens": 120, "out_of_time": 0, "turns": 12}}, regrade=None)
                self.save(folder, {**self.setup(components=()), "protocol": "reference_v1", "panels": {"terminal_bench": index.TERMINAL_BENCH + "sample_12"},
                                   "reply_limits": {"terminal_bench": 8192}, "model": {"label": name, "sha256": "2" * 64}, **({"terminal_bench_turns": turns} if turns else {})})
                agents.append(folder)
            code, said = self.compared(*agents)
            self.assertEqual((code, "Terminal-Bench is left out of the differences: hundred and three had another most number of turns (the default and 3), which is another measurement." in said,
                              index.NOT_MATCHED in said), (0, True, True), said)
            # Two samples of its tasks are two panels: the tasks of the smaller one are compared.
            self.assertEqual(len(index.asked_by_both("terminal_bench", index.TERMINAL_BENCH + "sample_12", index.TERMINAL_BENCH + "sample_30")), 12)

    def test_the_index_takes_its_interval_from_the_intervals_of_the_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            self.write(folder, "ifbench", lane_report("ifbench-30-v1", "prompt_level_loose", 15, [500] * 30, 16384))
            self.write(folder, "mmlu_pro", lane_report("mmlu-pro-28-v1", "correct", 0, [300] * 28, 8192))
            self.write(folder, "bbeh_mini", lane_report("bbeh-mini-46-v1", "correct", 0, [900] * 46, 16384))
            summary = index.write_report(folder, self.setup(asked=BBEH_46), {})
            by_name = {one["component"]: one for one in summary["components"]}
            # Wilson's interval by a textbook figure, not by this command's own function: 0 of 28 reaches z^2 / (28 + z^2).
            self.assertAlmostEqual(by_name["mmlu_pro"]["interval"][1], 1.959964 ** 2 / (28 + 1.959964 ** 2), places=6)
            self.assertEqual([round(100 * end, 1) for end in by_name["ifbench"]["interval"]], [33.2, 66.8])
            # One interval for one number: an index of one component has that component's interval, at 0% as anywhere.
            for name, row in by_name.items():
                self.assertEqual(index.index_of([row])["interval"], [round(100 * end, 1) for end in row["interval"]], name)
            self.assertEqual(index.index_of([by_name["mmlu_pro"]])["interval"], [0.0, 12.1])
            # All three, by hand. Instructions is IFBench, reasoning the mean of the two zeros, so the weights are 1/2, 1/4, 1/4.
            # Downwards only IFBench has room; upwards each brings the distance to its interval's high end.
            (low, high), top = by_name["ifbench"]["interval"], {name: by_name[name]["interval"][1] for name in ("mmlu_pro", "bbeh_mini")}
            below = 0.5 * (0.5 - low)
            above = ((0.5 * (high - 0.5)) ** 2 + (0.25 * top["mmlu_pro"]) ** 2 + (0.25 * top["bbeh_mini"]) ** 2) ** 0.5
            self.assertEqual(summary["index"]["value"], 25.0)
            self.assertEqual(summary["index"]["interval"], [round(25.0 - 100 * below, 1), round(25.0 + 100 * above, 1)])
            self.assertGreater(summary["index"]["interval"][1] - 25.0, 25.0 - summary["index"]["interval"][0])  # the zeros can only be higher
            # One right answer more never narrows the far side: 0, 1 and 2 of 46, and the same at the other end.
            reach = []
            for passed in (0, 1, 2, 44, 45, 46):
                self.write(folder / str(passed), "bbeh_mini", lane_report("bbeh-mini-46-v1", "correct", passed, [900] * 46, 16384))
                found = index.write_report(folder / str(passed), self.setup(asked=BBEH_46, components=("bbeh_mini",)), {})
                self.assertEqual(found["index"]["interval"], [round(100 * end, 1) for end in found["components"][0]["interval"]])
                reach.append(found["index"]["interval"])
            self.assertEqual([high for _, high in reach[:3]], [7.7, 11.3, 14.5])
            self.assertEqual([low for low, _ in reach[3:]], [85.5, 88.7, 92.3])

    def test_a_score_from_few_groups_gets_students_t_and_the_lanes_own_interval_where_there_is_one(self):
        # 2.5706, 2.0930, 2.0687 and 12.706 are the table's figures for 5, 19, 23 and 1 degrees of freedom at 95%; 4.0321 for 5 at 99%.
        for degrees, alpha, table in ((5, 0.05, 2.5706), (19, 0.05, 2.0930), (23, 0.05, 2.0687), (1, 0.05, 12.7062), (5, 0.01, 4.0321), (100000, 0.05, 1.9600)):
            self.assertAlmostEqual(index.student_t(degrees, alpha), table, places=4)
        self.assertAlmostEqual(index.normal_z(0.05), 1.959964, places=6)
        with tempfile.TemporaryDirectory() as temporary:
            folder, panel = Path(temporary), lane.load_panel("scicode-6-v1")
            passes = [4, 3, 0, 1, 0, 2]  # of 6, 3, 3, 3, 4 and 4 steps

            def report(by_problem):
                items = []
                for problem, steps, passed in zip(panel["item_ids"], panel["steps"], passes):
                    rows = [{"item_id": "%s.%d" % (problem, number + 1), "status": "graded", "output_tokens": 900, "hit_token_cap": False, "inline_think_tag": False,
                             "scores": {"passed": float(number < passed)}} for number in range(steps)]
                    items.append({"item_id": problem, "status": "graded", "steps": rows, "scores": {"subproblems": passed, "main_problem": float(passed == steps)}})
                return {"state": "complete", "identity": {"limits": {"output_tokens_per_item": 16384}}, "thinking": {"verdict": "thinking_observed"},
                        "attempts": [{"outcome": "finished", "wall_seconds": 600.0}], "items": items,
                        "summary": {"output_tokens": 23 * 900, "items_with_reasoning": 6, "scores": {
                            "subproblems": {"passed": 10, "steps": 23, "rate": 10 / 23, "interval_95_by_problem": by_problem, "infergrade_check": {"in_doubt": 0, "rate_without_them": 10 / 23}},
                            "main_problem": {"passed": 1, "rate": 1 / 6}}}}

            # Six problems are too few for the lane's resampling, so the row is the ratio estimate with Student's t for 5 degrees.
            self.write(folder / "few", "scicode", report(None))
            few = index.write_report(folder / "few", self.setup(components=("scicode",)), {})
            one, mean = few["components"][0], 10 / 23
            error = (sum((passed - mean * steps) ** 2 for passed, steps in zip(passes, panel["steps"])) * 6 / 5) ** 0.5 / 23
            self.assertAlmostEqual(one["error"], error)
            for end, by_table in zip(one["interval"], (mean - 2.5706 * error, mean + 2.5706 * error)):
                self.assertAlmostEqual(end, by_table, places=4)
            self.assertGreater(one["interval"][1] - one["interval"][0], 2 * 1.96 * error)  # wider than the normal figure would make it
            self.assertEqual(few["index"]["interval"], [round(100 * end, 1) for end in one["interval"]])
            self.assertEqual(one["interval_from"], "Student's t over 6 problems")
            # Where the lane resampled whole problems, the row shows that interval and the index is put together from the same one.
            self.write(folder / "lane", "scicode", report([0.152, 0.625]))
            resampled = index.write_report(folder / "lane", self.setup(components=("scicode",)), {})
            self.assertEqual((resampled["components"][0]["interval"], resampled["index"]["interval"]), ([0.152, 0.625], [15.2, 62.5]))
            # No problem differs from the others: Wilson's interval for that share of six, not a point.
            passes[:] = [0] * 6
            nothing = report(None)
            nothing["summary"]["scores"]["subproblems"].update(passed=0, rate=0.0)
            self.write(folder / "zero", "scicode", nothing)
            zero = index.write_report(folder / "zero", self.setup(components=("scicode",)), {})
            self.assertEqual(([round(100 * end, 1) for end in zero["components"][0]["interval"]], zero["index"]["interval"]), ([0.0, 39.0], [0.0, 39.0]))
            # MRCR's scores are a mean of 24 similarities: Student's t for 23 degrees on their spread.
            similar = [1.0] * 6 + [0.5] * 12 + [0.0] * 6
            long = lane_report("mrcr-8needle-32k-24-v1", "mrcr_score", 0, [700] * 24, 8192)
            for item, value in zip(long["items"], similar):
                item["scores"] = {"mrcr_score": value}
            long["summary"]["scores"] = {"mrcr_score": {"mean": 0.5}}
            self.write(folder / "long", "mrcr", long)
            found = index.component_result("mrcr", "mrcr-8needle-32k-24-v1", folder / "long" / "runs" / "mrcr", {})
            spread = (sum((value - 0.5) ** 2 for value in similar) / 23 / 24) ** 0.5
            for end, by_table in zip(found["interval"], (0.5 - 2.0687 * spread, 0.5 + 2.0687 * spread)):
                self.assertAlmostEqual(end, by_table, places=4)

    def test_the_index_is_rounded_once_at_the_end(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            self.write(folder, "ifbench", lane_report("ifbench-30-v1", "prompt_level_loose", 0, [500] * 30, 16384))
            self.write(folder, "mmlu_pro", lane_report("mmlu-pro-28-v1", "correct", 0, [300] * 28, 8192))
            self.write(folder, "bbeh_mini", lane_report("bbeh-mini-46-v1", "correct", 1, [900] * 46, 16384))
            summary = index.write_report(folder, self.setup(asked=BBEH_46), {})
            # Reasoning is the mean of 0 and 1/46 = 1.087, shown as 1.1. The index is half of 1.087 = 0.54, not half of 1.1.
            self.assertEqual((summary["index"]["categories"]["reasoning_and_knowledge"]["value"], summary["index"]["value"]), (1.1, 0.5))

    def test_one_task_alone_is_shown_and_not_counted_and_the_file_stays_plain_json(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder, panel = Path(temporary), index.TERMINAL_BENCH + "path-tracing"
            report = {"state": "complete", "stopped_by": None, "wall_seconds": 600.0, "identity": {"request": {"limits": {"output_tokens_per_reply": 256}}},
                      "trials": [{"task": "path-tracing", "trial": 0, "status": "graded", "passed": False, "ending": "finished", "output_tokens": 700}],
                      "summary": {"scheduled": 1, "output_tokens": 700, "out_of_time": 0, "turns": 3}}
            self.write(folder, "terminal_bench", report, regrade=None)
            summary = index.write_report(folder, {**self.setup(components=()), "panels": {"terminal_bench": panel}}, {})
            one = summary["components"][0]
            self.assertEqual((one["score"], one["error"], one["counted"], summary["index"]["value"]), (0.0, None, False, None))
            self.assertIn("NOT COUNTED: one task alone is too little for an error", (folder / "index-report.txt").read_text())
            json.loads((folder / "index-report.json").read_text(), parse_constant=lambda name: self.fail("not plain JSON: %s" % name))

    def test_a_finished_component_keeps_its_score_when_a_later_call_could_not_prepare_it(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            self.write(folder, "ifbench", lane_report("ifbench-30-v1", "prompt_level_loose", 15, [500] * 30, 16384))
            summary = index.write_report(folder, self.setup(components=("ifbench",)), {"ifbench": {"problem": "could not be prepared: no network"}})
            one = summary["components"][0]
            self.assertEqual((one["score"], one["counted"], one["problem"]), (0.5, True, None))
            self.assertNotIn("refused", (folder / "index-report.txt").read_text())
            self.assertNotIn("No score", (folder / "index-report.html").read_text())

    def test_a_saved_run_of_another_panel_is_refused_under_this_panels_name(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            # Two panels of 24 questions each. The saved run asked one of them; the setup now names the other.
            self.assertEqual(len(lane.load_panel("longbench-v2-docs-24-v1")["item_ids"]), len(lane.load_panel("mrcr-8needle-32k-24-v1")["item_ids"]))
            report = lane_report("mrcr-8needle-32k-24-v1", "mrcr_score", 0, [700] * 24, 8192)
            for number, item in enumerate(report["items"]):
                item["scores"] = {"mrcr_score": 0.2 + 0.02 * number}
            report["summary"]["scores"] = {"mrcr_score": {"mean": sum(0.2 + 0.02 * number for number in range(24)) / 24}}
            self.write(folder, "mrcr", report)
            self.assertTrue(index.component_result("mrcr", "mrcr-8needle-32k-24-v1", folder / "runs" / "mrcr", {})["counted"])
            other = index.component_result("mrcr", "longbench-v2-docs-24-v1", folder / "runs" / "mrcr", {})
            self.assertEqual((other["score"], other["counted"], other["problem"]),
                             (None, False, "its saved run asked mrcr-8needle-32k-24-v1, and this run asks longbench-v2-docs-24-v1. Ask it again in a new folder"))
            setup = self.setup(components=())
            setup["panels"] = {"mrcr": "longbench-v2-docs-24-v1"}
            index.write_report(folder, setup, {})
            self.assertIn("refused: its saved run asked mrcr-8needle-32k-24-v1, and this run asks longbench-v2-docs-24-v1", (folder / "index-report.txt").read_text())
            # The same for Terminal-Bench, whose saved run names its tasks.
            agent = {"state": "complete", "stopped_by": None, "wall_seconds": 60.0, "identity": {"request": {"tasks": "path-tracing", "limits": {"output_tokens_per_reply": 8192}}},
                     "trials": [{"task": "path-tracing", "trial": 0, "status": "graded", "passed": True, "output_tokens": 10}], "summary": {"output_tokens": 10, "out_of_time": 0, "turns": 1}}
            self.write(folder, "terminal_bench", agent, regrade=None)
            self.assertIsNone(index.component_result("terminal_bench", index.TERMINAL_BENCH + "path-tracing", folder / "runs" / "terminal_bench", {}).get("problem"))
            self.assertIn("its saved run asked terminal-bench-2.1:path-tracing, and this run asks terminal-bench-2.1:sample_12",
                          index.component_result("terminal_bench", index.TERMINAL_BENCH + "sample_12", folder / "runs" / "terminal_bench", {})["problem"])

    def test_the_headline_counts_counted_components_and_names_diagnostics_apart(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder, panel = Path(temporary), index.TIERS["quick"]["bfcl_single"]
            passed = {"ifbench": 15, "mmlu_pro": 14, "bbeh_mini": 23}

            def reported(name, components, tools):
                for component in components:
                    if component == "mrcr":
                        report = lane_report("mrcr-8needle-32k-24-v1", "mrcr_score", 0, [700] * 24, 8192)
                        for number, item in enumerate(report["items"]):
                            item["scores"] = {"mrcr_score": 0.2 + 0.02 * number}
                        report["summary"]["scores"] = {"mrcr_score": {"mean": sum(0.2 + 0.02 * number for number in range(24)) / 24}}
                    else:
                        report = lane_report(index.TIERS["quick"][component], index.COMPONENTS[component]["metric"], passed[component],
                                             [500] * len(lane.load_panel(index.TIERS["quick"][component])["item_ids"]), 8192)
                    self.write(folder / name, component, report)
                if tools is not None:
                    self.write(folder / name, "bfcl_single", lane_report(panel, "correct", 30, [700] * (40 if tools else 10), 8192, state="complete" if tools else "incomplete"))
                notes = {} if tools is not False else {"bfcl_single": {"outcome": "harness_failed", "regrade": None, "problem": None}}
                summary = index.write_report(folder / name, self.setup(components=(*components, *(["bfcl_single"] if tools is not None else []))), notes)
                return summary["index"], (folder / name / "index-report.txt").read_text(), (folder / name / "index-report.html").read_text()

            # A machine without Docker, and with too little memory for the customer: four of the tier's six counted components, and the diagnostic.
            found, text, page = reported("no-docker", ("ifbench", "mmlu_pro", "bbeh_mini", "mrcr"), True)
            self.assertEqual((found["holds"], found["complete"]), ("4 of the tier's 6 counted components. Not in this run: SciCode, tau2 retail", True))
            self.assertIn(" · 4 of the tier's 6 counted components. Not in this run: SciCode, tau2 retail\n", text)
            self.assertIn("  The index        Shown beside the index and never counted: BFCL single-turn 75.0%\n", text)
            # With the number, one short line of what the index lacks. What is shown beside it is among the notes, said once.
            for words in ("* Estimated: ", "<li>Shown beside the index and never counted: BFCL single-turn 75.0%.</li>"):
                self.assertTrue(words in __import__("html").unescape(page), words)
            for words in ("of the tier's 7", "5 of the tier's", "all components of this run"):
                self.assertNotIn(words, text + page)
            # The diagnostic did not finish: the index is complete all the same, and the report says what did not finish.
            found, text, page = reported("broke", ("ifbench", "mmlu_pro", "bbeh_mini", "mrcr"), False)
            self.assertEqual((found["complete"], found["diagnostics_unfinished"]), (True, ["BFCL single-turn (harness_failed)"]))
            self.assertIn("  The index        A diagnostic did not finish: BFCL single-turn (harness_failed)\n", text)
            self.assertIn("<li>A diagnostic did not finish: BFCL single-turn (harness_failed)", page)
            # Without the diagnostic in the run at all, that is said too, apart from what the index holds.
            found, text, page = reported("counted-only", ("ifbench", "mmlu_pro", "bbeh_mini", "mrcr"), None)
            self.assertIn("  The index        A diagnostic of this tier is not in this run: BFCL single-turn\n", text)
            # Terminal-Bench is counted and belongs to no tier.
            self.write(folder / "agent", "ifbench", lane_report("ifbench-30-v1", "prompt_level_loose", 15, [500] * 30, 16384))
            names = [task["name"] for task in __import__("infergrade.agent_tasks", fromlist=["x"]).chosen_tasks(
                __import__("infergrade.agent_tasks", fromlist=["x"]).load_tasks(), "sample_12")]
            self.write(folder / "agent", "terminal_bench", {
                "state": "complete", "stopped_by": None, "wall_seconds": 60.0, "identity": {"request": {"limits": {"output_tokens_per_reply": 8192}}},
                "trials": [{"task": task, "trial": 0, "status": "graded", "passed": number < 3, "output_tokens": 10} for number, task in enumerate(names)],
                "summary": {"output_tokens": 120, "out_of_time": 0, "turns": 12}}, regrade=None)
            setup = self.setup(components=("ifbench",))
            setup["panels"]["terminal_bench"] = index.TERMINAL_BENCH + "sample_12"
            self.assertEqual(index.write_report(folder / "agent", setup, {})["index"]["holds"],
                             "1 of the tier's 6 counted components. Not in this run: MMLU-Pro, BBEH mini, MRCR, SciCode, tau2 retail. Also counted, on request: Terminal-Bench")

    def test_a_report_says_at_the_top_that_it_is_experimental_and_not_for_publishing(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            self.write(folder, "ifbench", lane_report("ifbench-30-v1", "prompt_level_loose", 15, [500] * 30, 16384))
            self.save(folder, {**self.setup(components=("ifbench",)), "protocol": "reference_v1"})
            saved = json.loads((folder / "index-report.json").read_text())
            self.assertEqual((saved["version"], saved["experimental"], "publishable" in saved), (index.VERSION, True, False))
            # Whether an estimated number may travel is not decided here: the field stays, and stays true.
            self.assertEqual((saved["index"]["estimated"], saved["index"]["value"]), (True, 50.0))
            words = "Experimental. The run uploads nothing. Only a worker that took it as a Hub job, or `deliver`, sends the report, which can become public there."
            self.assertEqual((folder / "index-report.txt").read_text().rstrip().splitlines()[-1], words)
            self.assertIn('<li>%s</li></ul></details>\n</div></body></html>' % words, (folder / "index-report.html").read_text())  # the last line of "How to read this"
            self.assertEqual(index.capability_index_html.STAYS_HERE, index.STAYS_HERE)
            code, _ = self.compared(folder, folder, "--json", folder / "pairs.json", "--html", folder / "pairs.html")
            pairs = json.loads((folder / "pairs.json").read_text())
            self.assertEqual((code, pairs["experimental"], "publishable" in pairs), (0, True, False))
            self.assertIn("<li>Experimental. This comparison stays on this machine: nothing uploads it.</li>", (folder / "pairs.html").read_text())

    def test_a_folder_reported_under_the_older_format_name_is_still_reported_and_compared(self):
        # The format's name changes when a number's meaning or the report's shape does: candidate_2 since the index's interval is put
        # together from the rows' intervals, candidate_5 since a comparison pairs the questions that two runs both asked where it used to refuse them, and a row has its reply budget. candidate_4 since a score is measured and beyond that verified or not, and thinking text in answers takes no score out. Before that, candidate_3 since an index is an estimate also when its tier does not ask a counted
        # component. candidate_6 since a tau2 score holds conversations counted as not passed and a score can stand with a few questions without a grade.
        # candidate_8 since a report shows how its run was asked, and how long a question took. A new index definition alone does not change it.
        self.assertEqual(index.VERSION, "infergrade.capability_index_run.candidate_8")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runs = [self.quick_run(root / name, name, {"ifbench": right, "mmlu_pro": 14}, components=("ifbench", "mmlu_pro")) for name, right in (("a", 20), ("b", 10))]
            for folder in runs:  # as a version before the new name left them: the saved run and the report both say candidate_1
                for name in ("index-run.json", "index-report.json"):
                    record = json.loads((folder / name).read_text())
                    record["version"] = "infergrade.capability_index_run.candidate_1"
                    record.pop("experimental", None)
                    (folder / name).write_text(json.dumps(record))
            before = (runs[1] / "index-report.json").read_bytes()
            code, said = self.compared(*runs)  # reads the runs again, whatever the reports say of themselves
            self.assertEqual((code, "a  vs  b:  index +16.7" in said, (runs[1] / "index-report.json").read_bytes() == before), (0, True, True))
            with redirect_stdout(io.StringIO()):
                self.assertEqual(index.main(["report", "--output", str(runs[0])]), 0)
            again = json.loads((runs[0] / "index-report.json").read_text())
            self.assertEqual((again["version"], again["experimental"], again["index"]["index"], again["index"]["value"]),
                             ("infergrade.capability_index_run.candidate_8", True, EARLIER, 58.3))
            # The saved run keeps the name of the version that made it: `report` writes reports, not runs.
            self.assertEqual(json.loads((runs[0] / "index-run.json").read_text())["version"], "infergrade.capability_index_run.candidate_1")

    def test_no_report_at_all_gives_no_index(self):
        with tempfile.TemporaryDirectory() as temporary:
            summary = index.write_report(Path(temporary), self.setup(), {})
            self.assertIsNone(summary["index"]["value"])
            self.assertIn("INDEX     none: no component is counted (IFBench: not run; MMLU-Pro: not run; BBEH mini: not run)", (Path(temporary) / "index-report.txt").read_text())
            self.assertIn("No component is counted. IFBench: not run; MMLU-Pro: not run; BBEH mini: not run.", (Path(temporary) / "index-report.html").read_text())

    def test_without_an_index_the_report_says_why_each_component_is_not_counted(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            # Every component was asked and none is counted: a regrade that differs, twice, a diagnostic, a run that broke off.
            self.write(folder, "ifbench", lane_report("ifbench-30-v1", "prompt_level_loose", 15, [500] * 30, 16384), regrade=False)
            self.write(folder, "mmlu_pro", lane_report("mmlu-pro-28-v1", "correct", 14, [300] * 28, 8192), regrade=False)
            self.write(folder, "bbeh_mini", lane_report("bbeh-mini-46-v1", "correct", 3, [900] * 10, 16384, state="incomplete"))
            self.write(folder, "bfcl_single", lane_report(index.TIERS["quick"]["bfcl_single"], "correct", 30, [700] * 40, 8192))
            notes = {"bbeh_mini": {"outcome": "wall_time_limit", "regrade": None, "problem": None}}
            summary = index.write_report(folder, self.setup(asked=BBEH_46, components=("ifbench", "mmlu_pro", "bbeh_mini", "bfcl_single")), notes)
            self.assertIsNone(summary["index"]["value"])
            why = "IFBench: the offline regrade gave other grades; MMLU-Pro: the offline regrade gave other grades; BBEH mini: no score: wall_time_limit; BFCL single-turn: a diagnostic"
            self.assertIn("INDEX     none: no component is counted (%s)" % why, (folder / "index-report.txt").read_text())
            self.assertIn("No component is counted. %s." % why, (folder / "index-report.html").read_text())
            for words in ("has a score yet", "diagnostics only"):
                self.assertNotIn(words, (folder / "index-report.txt").read_text() + (folder / "index-report.html").read_text())
            # The same words say what an index with a value lacks.
            self.write(folder / "some", "ifbench", lane_report("ifbench-30-v1", "prompt_level_loose", 15, [500] * 30, 16384))
            self.write(folder / "some", "mmlu_pro", lane_report("mmlu-pro-28-v1", "correct", 14, [300] * 28, 8192), regrade=False)
            some = index.write_report(folder / "some", self.setup(asked=BBEH_46, components=("ifbench", "mmlu_pro")), {})
            self.assertIn("Reasoning and knowledge (MMLU-Pro, the offline regrade gave other grades)", some["index"]["not_measured"])


class RunTests(WithTheEarlierDefinition, unittest.TestCase):
    """The `run` command from start to report, with the lane, the downloads and the machine replaced. No model runs."""

    METRIC = {"ifbench": "prompt_level_loose", "mmlu_pro": "correct", "bbeh_mini": "correct", "tau2_retail": "correct"}
    SOURCE = index.MODELS["spark-x2.6-4b"]["sampler"]["source"]

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "files").mkdir()  # the folder that a line names with --files has to be there
        self.file = self.root / "model.gguf"
        self.file.write_bytes(b"gguf")
        self.asked, self.interrupt, self.busy, self.unprepared = [], None, None, {}
        self.no_python, self.prepared_with = None, []  # why the benchmark tools cannot be installed here, and the --python each call prepared with
        self.memory, self.requests = 64.0, []  # the stand-in machine's memory in GB, and every request that reached the lane
        self.room, self.at_once = 99, []  # how many questions at once the stand-in cards hold, and what each call asked for

        def lane_run(request, folder, cache, resume=False, say=None, beside_others=False, go=None):
            panel = lane.load_panel(request["panel"])
            at_once = request.get("concurrency", 1)
            self.at_once.append(at_once)
            self.requests.append(request)
            folder.mkdir(parents=True, exist_ok=True)
            identity = {"concurrency": at_once} if at_once > 1 else {}
            if at_once > self.room:
                (folder / "run.json").write_text(json.dumps({"state": "incomplete", "identity": identity, "attempts": [{"outcome": "failed"}]}))
                raise lane.HarnessError("the server exited while loading the model; see private/server.log")
            self.asked.append((panel["benchmark"], resume))
            count = len(panel["item_ids"])
            stopped = self.interrupt == panel["benchmark"]
            report = lane_report(request["panel"], self.METRIC[panel["benchmark"]], count // 2, [500] * (count // 3 if stopped else count),
                                 request["limits"]["output_tokens_per_item"], state="incomplete" if stopped else "complete", slots=at_once)
            report["attempts"] = [{"outcome": "interrupted" if stopped else "finished", "wall_seconds": 60.0}]
            (folder / "run.json").write_text(json.dumps({"state": report["state"], "identity": identity, "attempts": [{"asked": True}]}))
            left_by_the_lane(folder, report, regrade=None)
            return report

        def lane_rescore(folder, cache, model_code_on_this_machine=False):
            return regraded(folder)  # as the lane's: it names the report that it graded

        for target, name, value in (
                (index, "accelerator", lambda: "metal"), (index, "docker_ready", lambda: False), (index, "commit", lambda: "abc"),
                (index, "prepare", lambda panels, say, cache=None, python=None: self.prepared_with.append(python) or dict(self.unprepared)),
                (index, "harness_python_problem", lambda harnesses, requested, cache: self.no_python),
                (index, "server_files", lambda files, kind, binary, say: {"server": "/s", "server_sha256": "1" * 64, "runtime": "llama"}),
                (index, "model_file", lambda model, files, say: (str(self.file), "2" * 64)),
                (index, "machine", lambda kind: {"gpus": [], "chip": "test", "system": "Darwin"}),
                (index, "wait_until_free", lambda say, shared=False: self.busy), (index, "memory_gb", lambda: self.memory),
                (index, "MEASURED_ON", ()),  # and none to see how fast it is with so many at once
                (index.escalate, "memory_of", lambda request, cache, say, go=None: None),  # no server is started to see what a model takes, so nothing is known of it
                (lane, "run", lane_run), (lane, "rescore", lane_rescore)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def call(self, *extra, sampler="temperature=0.6,top_p=0.95"):
        from contextlib import redirect_stderr
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = index.main(["run", "--model", str(self.file), "--sampler", sampler, "--sampler-source", self.SOURCE, "--tier", "quick",
                               "--components", "ifbench,mmlu_pro,bbeh_mini", "--output", str(self.root / "run"), "--files", str(self.root / "files"), *extra])
        return code, out.getvalue() + err.getvalue()

    CARDS = {"first": ("NVIDIA GeForce RTX 5090", 32109, "Core Ultra 9"), "second": ("NVIDIA RTX 5000 Ada Generation", 32228, "EPYC 7402P"), "third": ("NVIDIA GeForce RTX 5090", 32109, "EPYC 7402P")}

    def logged(self, component, *machines, place="private"):
        """A server log as llama.cpp writes it, with one start on each of these machines."""
        log = self.root / "run/runs" / component / place / "server.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("".join("0.00.205.952 I cmn  common_param: device_info:\n0.00.333.824 I cmn  common_param:   - CUDA0   : %s (%d MiB, 31910 MiB free)\n"
                               "0.00.333.836 I cmn  common_param:   - CPU     : %s (257590 MiB, 257590 MiB free)\n0.01 I srv  other line\n" % self.CARDS[name] for name in machines))

    def again(self):
        with redirect_stdout(io.StringIO()):
            index.main(["report", "--output", str(self.root / "run")])
        return json.loads((self.root / "run/index-report.json").read_text()), (self.root / "run/index-report.txt").read_text(), (self.root / "run/index-report.html").read_text()

    def test_an_agent_task_report_counts_its_attempts_and_still_names_its_machine(self):
        # Terminal-Bench's report has a count under "attempts", not a list, and its system under "machine".
        self.logged("terminal_bench", "first")
        seen = index.machines_of(self.root / "run/runs/terminal_bench", {"attempts": 2, "machine": {"system": "Linux"}})
        self.assertEqual(seen, [{"cards": [{"name": "NVIDIA GeForce RTX 5090", "memory_mib": 32109}], "processor": "Core Ultra 9", "system": "Linux"}])
        self.assertEqual(index.machines_of(self.root / "run/runs/terminal_bench", {"attempts": 1, "machine": None})[0]["system"], None)

    def test_a_folder_continued_on_another_machine_says_so_and_each_row_names_its_own(self):
        self.assertEqual(self.call()[0], 0)
        plain, text, page = self.again()
        # No log names a machine: null on every row, and the header names the setup's as before.
        self.assertEqual([one["machine"] for one in plain["components"]], [None] * 3)
        self.assertIn("\nMachine   test\n", text)
        # One machine: each row has it, and the text and the page are as they were.
        for component in ("ifbench", "mmlu_pro", "bbeh_mini"):
            self.logged(component, "first")
        one, same_text, same_page = self.again()
        self.assertEqual(one["components"][0]["machine"], {"cards": [{"name": "NVIDIA GeForce RTX 5090", "memory_mib": 32109}], "processor": "Core Ultra 9", "system": None})
        self.assertEqual((same_text, "machines" in one["setup"], one["projected_hours"]), (text, False, plain["projected_hours"]))
        self.assertNotIn("<th class=\"words\">Machine</th>", same_page)
        # Two machines, one of them known from the log of a reply limit.
        (self.root / "run/runs/mmlu_pro/private/server.log").unlink()
        self.logged("mmlu_pro", "second", place="rungs/8192/private")
        two, text, page = self.again()
        self.assertEqual([one["machine"]["processor"] for one in two["components"] if one["component"] == "mmlu_pro"], ["EPYC 7402P"])
        self.assertEqual((len(two["setup"]["machines"]), two["projected_hours"], two["measured_on"]["words"]), (2, {}, "measured on this model file, on 2 machines"))
        self.assertIn("\nMachines  2: see each row\n", text)
        self.assertIn(" · on NVIDIA RTX 5000 Ada Generation\n", text)
        self.assertIn("<th class=\"words\">Machine</th>", page)
        self.assertIn("<td class=\"words\">NVIDIA RTX 5000 Ada Generation</td>", page)
        figures = ("score", "interval", "tokens_per_second", "wall_seconds", "counted")
        self.assertEqual([[one[key] for key in figures] for one in two["components"]], [[one[key] for key in figures] for one in plain["components"]])
        self.assertEqual(two["index"], plain["index"])
        # The same card in two machines: the processor tells them apart.
        self.logged("mmlu_pro", "third", place="rungs/8192/private")
        self.assertIn(" · on NVIDIA GeForce RTX 5090 with EPYC 7402P\n", self.again()[1])
        # One benchmark that two machines asked has no speed of its own; its score stands.
        self.logged("mmlu_pro", "first", "second", place="rungs/8192/private")
        row = next(one for one in self.again()[0]["components"] if one["component"] == "mmlu_pro")
        self.assertEqual((row["tokens_per_second"], len(row["other_machines"]), row["score"] is not None), (None, 1, True))

    def test_a_continued_run_says_once_that_the_machine_is_another_and_goes_on(self):
        said = "this folder was begun on another machine (test; this one is other)"
        self.assertEqual(self.call()[0], 0)
        self.assertNotIn("begun on another machine", self.call()[1])
        with mock.patch.object(index, "machine", lambda kind: {"gpus": [], "chip": "other", "system": "Darwin"}):
            code, words = self.call()
        self.assertEqual((code, words.count(said)), (0, 1))

    def test_a_plan_takes_only_this_machines_own_speed_and_says_whose_it_is(self):
        def row(speed, chip, **more):
            return {"component": "ifbench", "name": "IFBench", "state": "complete", "tokens_per_second": speed, "machine": chip and {"cards": [{"name": chip}], "processor": chip, "system": "Darwin"}, **more}

        def lines(*rows, here={"gpus": [], "chip": "Apple A", "system": "Darwin"}, **summary):
            with mock.patch.object(index, "earlier_runs", lambda folders, label: [("run", {"setup": {"tier": "quick"}, "components": [one], **summary}) for one in rows]):
                return [line for line in index.cost_lines(4, self.root, "m", here) if line.startswith(("quick     IFBench", "The hours", "Without"))]
        plain, own = lines(), lines(row(200, "Apple A"))
        self.assertIn("With * it is this model's own speed on this machine (Apple A)", own[0])
        self.assertIn("tokens a second one at a time", plain[1])
        self.assertFalse(any("at most" in line for line in (*plain, *own)))
        self.assertEqual((plain[2].endswith("*"), own[2].endswith("*"), plain[2] == own[2]), (False, True, False))
        self.assertEqual(lines(row(100, "Apple A"), row(300, "Apple A")), own)  # its mean
        self.assertEqual(lines(row(200, "Apple A"), row(9, "Apple B")), own)  # another machine's speed is not averaged in
        for other in (row(200, "Apple B"), row(200, None), row(200, "Apple A", state="incomplete")):
            self.assertEqual(lines(other), plain)
        cards = {"gpus": [{"name": "Apple A"}, {"name": "other"}], "chip": None, "system": "Darwin"}
        self.assertEqual(lines(row(200, "Apple A"), here=cards)[2], own[2])
        together = {"one_queue": {"whole": {"tokens_per_second": 200}}}  # benchmarks of one queue have no speed of their own
        self.assertEqual(lines(row(None, "Apple A", one_queue={"replies": 1}), **together), own)

    def test_where_a_model_file_came_from_is_kept_when_its_address_says_so_and_is_no_part_of_the_setup(self):
        """Who made the quantization: the owner of the Hugging Face repository that the file was fetched from. Known only from such an address."""
        revision = "51c4cb98f8a6177c32de8b520625a9e566fa5cdd"
        url = "https://huggingface.co/Xylolabs/Spark-X2.6-4B-GGUF/resolve/%s/Spark-X2.6-4B-Q4_K_M.gguf" % revision
        source = {"repository": "Xylolabs/Spark-X2.6-4B-GGUF", "revision": revision, "provider": "Xylolabs"}
        self.assertEqual((index.model_source(url), index.model_source(index.MODELS["spark-x2.6-4b"]["url"])["provider"]), (source, "Xylolabs"))
        self.assertEqual(index.model_source("https://huggingface.co/org/repo/resolve/%s/sub/folder/file.gguf" % revision), {"repository": "org/repo", "revision": revision, "provider": "org"})
        # Nothing is guessed: a page of the repository, another host, a local path, a file's name, and no address at all have no source.
        for other in ("https://huggingface.co/org/repo/resolve/main/file.gguf", url + "?download=true", url + "#x", url.replace("//", "//me@"), "https://huggingface.co/Xylolabs/Spark-X2.6-4B-GGUF/blob/%s/README.md" % revision, "https://huggingface.co/Xylolabs/Spark-X2.6-4B-GGUF",
                      "https://example.com/Xylolabs/Spark/resolve/main/file.gguf", "http://huggingface.co/a/b/resolve/main/file.gguf", "/models/bartowski/Model-Q4_K_M.gguf",
                      "bartowski_Model-Q4_K_M.gguf", "", None, 7):
            self.assertIsNone(index.model_source(other), other)
        # A local GGUF file: the run's record and its report hold no source, and the page says nothing of a provider.
        self.assertEqual(self.call()[0], 0)
        saved = json.loads((self.root / "run/index-run.json").read_text())
        self.assertIsNone(saved["setup"]["model"]["source"])
        # What was sent is kept beside what the card says, with the settings that the card does not name.
        self.assertEqual(saved["setup"]["model"]["sampler"]["settings"], {"temperature": 0.6, "top_p": 0.95})
        self.assertEqual(saved["setup"]["model"]["sampler_sent"], {**lane.NEUTRAL, "temperature": 0.6, "top_p": 0.95, "top_k": 0, "min_p": 0.0})
        self.assertIn("<tr><th>Not named there, so sent as off</th><td>top k 0, min p 0.0</td></tr>", (self.root / "run/index-report.html").read_text())
        page, text = (self.root / "run/index-report.html").read_text(), (self.root / "run/index-report.txt").read_text()
        self.assertNotIn("quant by", (page + text).lower())
        # A model file that names where its GGUF is fetched from: the setup keeps the source, and the page says who made it, in its first line.
        described = self.root / "described.json"
        described.write_text(json.dumps({"label": "model", "sampler": {"settings": {"temperature": 0.6, "top_p": 0.95}, "source": self.SOURCE}, "url": url, "sha256": "2" * 64, "bytes": 4}))

        def run_of(model, output):
            out = io.StringIO()
            with redirect_stdout(out), __import__("contextlib").redirect_stderr(out):
                code = index.main(["run", "--model", str(model), "--tier", "quick", "--components", "ifbench,mmlu_pro,bbeh_mini", "--output", str(self.root / output),
                                   "--files", str(self.root / "files"), *(["--sampler", "temperature=0.6,top_p=0.95", "--sampler-source", self.SOURCE, "--label", "model"]
                                                                          if model == self.file else [])])
            return code, out.getvalue()

        self.assertEqual(run_of(described, "named")[0], 0)
        record = json.loads((self.root / "named/index-run.json").read_text())
        self.assertEqual(record["setup"]["model"]["source"], source)
        summary = json.loads((self.root / "named/index-report.json").read_text())
        self.assertEqual((summary["setup"]["model"]["source"], summary["version"]), (source, index.VERSION))  # an added optional field: the format keeps its name
        page, text = (self.root / "named/index-report.html").read_text(), (self.root / "named/index-report.txt").read_text()
        self.assertRegex(page.split('<p class="lede">')[1].split("</p>")[0], r" tier · quant by Xylolabs$")
        self.assertLess(page.index("quant by Xylolabs"), page.index('<details class="card">'))  # open, not in a closed section
        self.assertIn('<tr><th>Quant by</th><td>Xylolabs <span class="meta">Xylolabs/Spark-X2.6-4B-GGUF at 51c4cb98f8a6</span></td></tr>', page)
        self.assertIn("· quant by Xylolabs (Xylolabs/Spark-X2.6-4B-GGUF)\n", text)
        # The source is no part of what makes a folder the same setup: the file's sha256 is. A folder from before the field continues, and gets it.
        del record["setup"]["model"]["source"], record["setup"]["model"]["sampler_sent"]
        (self.root / "named/index-run.json").write_text(json.dumps(record))
        asked = len(self.asked)
        code, said = run_of(described, "named")
        self.assertEqual((code, len(self.asked), "another setup" in said), (0, asked, False), said)
        self.assertEqual(json.loads((self.root / "named/index-run.json").read_text())["setup"]["model"]["source"], source)
        # And the same file asked for as a local path, which names no source, continues the folder that has one.
        code, said = run_of(self.file, "named")
        self.assertEqual((code, "another setup" in said), (0, False), said)
        # Runs of batches are pooled by label, sampler and mode, as before: a source on one side changes nothing.
        from infergrade import capability_index_batches as batches_of
        one = {"model": {"label": "m", "sampler": {"settings": {"t": 1}}}, "protocol": "reference_v1", "reply_limits": {}}
        self.assertTrue(batches_of.same_run_setup(one, {**one, "model": {**one["model"], "source": source}}))
        # A comparison says whose file each run is, and one line where they differ. An old report without the field is drawn as before.
        html = index.capability_index_html
        with_source = json.loads(json.dumps(summary))
        other = json.loads(json.dumps(summary))
        other["setup"]["model"].update(label="other", source={"repository": "bartowski/Model-GGUF", "revision": "main", "provider": "bartowski"})
        unknown = json.loads(json.dumps(summary))
        unknown["setup"]["model"].pop("source")
        unknown["setup"]["model"]["label"] = "unknown"
        both = html.comparison_page("quick", [with_source, other], [], ["ifbench"])
        self.assertEqual((both.count("· quant by Xylolabs"), both.count("· quant by bartowski"), both.count("Files are from different quant providers.")), (1, 1, 1))
        self.assertLess(both.index("Files are from different quant providers."), both.index('<details class="card">'))
        same = html.comparison_page("quick", [with_source, unknown], [], ["ifbench"])
        self.assertEqual((same.count("quant by"), same.count("different quant providers")), (1, 0))  # one file of unknown origin: no claim either way, and no filler
        self.assertNotIn("quant", html.comparison_page("quick", [unknown, unknown], [], ["ifbench"]).split("</style>")[1])
        self.assertEqual((html.provider_of({"source": {"provider": "x"}}), html.provider_of({}), html.provider_of(None), html.provider_of({"source": None})), ("x", "", "", ""))

    def test_a_run_writes_its_reports_and_a_second_call_asks_nothing_again(self):
        code, said = self.call()
        self.assertEqual((code, self.asked), (0, [("ifbench", False), ("mmlu_pro", False), ("bbeh_mini", False)]))
        for name in ("index-run.json", "index-report.json", "index-report.txt", "index-report.html"):
            self.assertTrue((self.root / "run" / name).is_file(), name)
        summary = json.loads((self.root / "run/index-report.json").read_text())
        self.assertEqual(([one["regrade"] for one in summary["components"]], summary["index"]["complete"]), (["matches"] * 3, True))
        self.assertIn("INDEX", said)
        code, _ = self.call()
        self.assertEqual((code, len(self.asked)), (0, 3))

    def test_a_run_is_done_when_its_index_is_complete_and_says_when_a_diagnostic_did_not_finish(self):
        panel, real = index.TIERS["quick"]["bfcl_single"], lane.run
        self.METRIC = {**self.METRIC, "bfcl_single_turn": "correct"}

        def breaks(request, folder, cache, resume=False, say=None, beside_others=False, go=None):
            if request["panel"] != panel:
                return real(request, folder, cache, resume=resume, say=say, beside_others=beside_others)
            folder.mkdir(parents=True, exist_ok=True)
            report = lane_report(panel, "correct", 3, [500] * 10, 8192, state="incomplete")
            report["attempts"] = [{"outcome": "harness_failed", "wall_seconds": 60.0}]
            (folder / "run.json").write_text(json.dumps({"state": "incomplete", "identity": {}, "attempts": [{"asked": True}]}))
            (folder / "report.json").write_text(json.dumps(report))
            return report

        def call(components):
            out = io.StringIO()
            with redirect_stdout(out):
                code = index.main(["run", "--model", str(self.file), "--sampler", "temperature=0.6", "--sampler-source", self.SOURCE, "--tier", "quick",
                                   "--components", components, "--output", str(self.root / components.replace(",", "-")), "--files", str(self.root / "files")])
            return code, out.getvalue()

        # A run of the diagnostic alone has no index and is not a failed run.
        code, said = call("bfcl_single")
        self.assertEqual(code, 0)
        self.assertIn("INDEX     none: no component is counted (BFCL single-turn: a diagnostic)", said)
        self.assertNotIn("did not finish", said)
        with mock.patch.object(lane, "run", breaks), mock.patch.object(index, "MOST_BREAKDOWNS", 1):
            # Beside a complete index a diagnostic that broke off does not fail the run, and the last line says so.
            code, said = call("ifbench,bfcl_single")
            self.assertEqual((code, said.strip().splitlines()[-1]), (0, "complete; a diagnostic did not finish: BFCL single-turn (harness_failed)"))
            self.assertEqual(batch.how_it_ended(0, self.root / "ifbench-bfcl_single"), "complete, verified; a diagnostic did not finish: BFCL single-turn (harness_failed)")
            # Alone, it is all the run was for, and the run is not done.
            self.assertEqual(call("bfcl_single")[0], 0)  # the folder above is finished and is not asked again
            (self.root / "other").mkdir()
            out = io.StringIO()
            with redirect_stdout(out):
                code = index.main(["run", "--model", str(self.file), "--sampler", "temperature=0.6", "--sampler-source", self.SOURCE, "--tier", "quick",
                                   "--components", "bfcl_single", "--output", str(self.root / "other"), "--files", str(self.root / "files")])
            self.assertEqual(code, 2)
        self.assertEqual(batch.how_it_ended(0, self.root / "bfcl_single"), "complete")
        self.assertEqual((batch.how_it_ended(2, self.root), batch.how_it_ended(3, self.root), batch.how_it_ended(-15, self.root)),
                         ("without a full index, see its report", "stopped", "exit -15"))

    def test_without_docker_the_report_says_why_coding_is_missing_and_keeps_saying_it(self):
        def call(*extra):
            out = io.StringIO()
            with redirect_stdout(out):
                code = index.main(["run", "--model", str(self.file), "--sampler", "temperature=0.6", "--sampler-source", self.SOURCE, "--tier", "quick",
                                   "--output", str(self.root / "run"), "--files", str(self.root / "files"), *extra])
            return code, out.getvalue()

        # A tier of two for the length of this case: IFBench, and SciCode, which needs Docker. Docker is not running here.
        with mock.patch.dict(index.TIERS, {"quick": {"ifbench": "ifbench-30-v1", "scicode": "scicode-6-v1"}}):
            code, said = call()
            self.assertEqual((code, self.asked), (0, [("ifbench", False)]))
            self.assertIn("Docker is not running here, so SciCode is left out and coding is not measured", said)
            self.assertEqual(json.loads((self.root / "run/index-run.json").read_text())["setup"]["left_out"], {"scicode": "Docker is not running here"})
            summary = json.loads((self.root / "run/index-report.json").read_text())
            self.assertEqual((summary["index"]["estimated"], summary["index"]["complete"]), (True, True))
            self.assertIn("Coding (Docker is not running here)", summary["index"]["not_measured"])
            # This tier of two asks nothing for reasoning or tool use, and no MRCR: what a tier leaves out is named as that.
            self.assertIn("* Estimated from what was measured. Not measured: Reasoning and knowledge (not part of the quick tier), "
                          "MRCR (not part of the quick tier), Coding (Docker is not running here), Tool use (not part of the quick tier)", said)
            self.assertIn("Coding (Docker is not running here)", (self.root / "run/index-report.html").read_text())
            # A later call that names only IFBench leaves nothing out itself. The reason from before still stands.
            code, said = call("--components", "ifbench")
            self.assertEqual(code, 0)
            self.assertIn("Coding (Docker is not running here)", json.loads((self.root / "run/index-report.json").read_text())["index"]["not_measured"])

    def test_a_finished_component_is_regraded_once_and_not_again_on_every_call(self):
        real, graded = lane.run, []

        def lane_run(request, folder, cache, resume=False, say=None, beside_others=False, go=None):
            report = real(request, folder, cache, resume=resume, say=say, beside_others=beside_others)
            report["identity_sha256"] = "9" * 64  # the lane's reports carry it
            (folder / "report.json").write_text(json.dumps(report))
            return report

        def rescore(folder, cache, model_code_on_this_machine=False):  # as the lane's: it names the report it graded
            graded.append(folder.name)
            if folder.name in self.fails:
                raise lane.HarnessError("the harness could not be reached")
            result = {"identity_sha256": "9" * 64, "report_sha256": lane._digest(json.loads((folder / "report.json").read_text())),
                      "harness_regrade_identical": True, "authors_scorer_identical": None}
            (folder / "rescore.json").write_text(json.dumps(result))
            return result

        self.fails = {"bbeh_mini"}
        with mock.patch.object(lane, "run", lane_run), mock.patch.object(lane, "rescore", rescore):
            self.assertEqual(self.call()[0], 0)
            self.assertEqual(graded, ["ifbench", "mmlu_pro", "bbeh_mini"])
            # The same command again: what was regraded stays regraded, and only the one whose regrade failed is tried again.
            self.fails = {"ifbench", "mmlu_pro"}  # a regrade now would fail, and would hide the earlier match
            self.assertEqual(self.call()[0], 0)
            self.assertEqual(graded[3:], ["bbeh_mini"])
            summary = json.loads((self.root / "run/index-report.json").read_text())
            self.assertEqual([one["regrade"] for one in summary["components"]], ["matches"] * 3)
            # A report that changed since its regrade is graded again.
            report = json.loads((self.root / "run/runs/ifbench/report.json").read_text())
            report["attempts"].append({"outcome": "finished", "wall_seconds": 1.0})
            (self.root / "run/runs/ifbench/report.json").write_text(json.dumps(report))
            self.fails = set()
            self.assertEqual(self.call()[0], 0)
            self.assertEqual(graded[4:], ["ifbench"])

    def test_run_and_report_take_a_regrade_only_when_it_is_of_this_report(self):
        graded, real = [], lane.rescore

        def rescore(folder, cache, model_code_on_this_machine=False):
            graded.append(folder.name)
            return real(folder, cache, model_code_on_this_machine=model_code_on_this_machine)

        def reported():
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(index.main(["report", "--output", str(self.root / "run")]), 0)
            summary = json.loads((self.root / "run/index-report.json").read_text())
            return {one["component"]: (one["regrade"], one["counted"], one["verified"]) for one in summary["components"]}, summary["index"], out.getvalue()

        with mock.patch.object(lane, "rescore", rescore):
            self.assertEqual(self.call()[0], 0)
            rows, found, _ = reported()
            self.assertEqual((rows, found["verified"], found["not_verified"]), ({name: ("matches", True, True) for name in ("ifbench", "mmlu_pro", "bbeh_mini")}, True, []))
            value = found["value"]
            # The regrade of another run in MMLU-Pro's folder: it says that its grades matched, and names other settings.
            saved = self.root / "run/runs/mmlu_pro/rescore.json"
            saved.write_text(json.dumps({**json.loads(saved.read_text()), "identity_sha256": "0" * 64}))
            # `report` does not take it. The score is still shown and counted, the index is the same number, and it is not verified.
            rows, found, said = reported()
            self.assertEqual((rows["mmlu_pro"], rows["ifbench"], found["value"], found["verified"]), (("of another run", True, False), ("matches", True, True), value, False))
            self.assertEqual(found["not_verified"], [{"component": "mmlu_pro", "name": "MMLU-Pro", "reason": "regrade_of_another_run",
                                                      "words": "the regrade in its folder is of another run, or of other answers than this report's"}])
            self.assertIn("  The index        Not verified: MMLU-Pro: the regrade in its folder is of another run, or of other answers than this report's", said)
            self.assertIn("ok, regrade of another run", said)
            # A `run` that asks only IFBench writes the same about MMLU-Pro, which an earlier call asked: one rule for both commands.
            graded.clear()
            self.assertEqual(self.call("--components", "ifbench")[0], 0)
            summary = json.loads((self.root / "run/index-report.json").read_text())
            self.assertEqual(({one["component"]: one["regrade"] for one in summary["components"]}["mmlu_pro"], summary["index"]["verified"], graded), ("of another run", False, []))
            # A `run` that asks MMLU-Pro does not take the other run's regrade for its own either: it grades again, and then the score is verified.
            self.assertEqual(self.call()[0], 0)
            self.assertEqual(graded, ["mmlu_pro"])
            rows, found, said = reported()
            self.assertEqual((rows["mmlu_pro"], found["verified"], "Not verified" in said), (("matches", True, True), True, False))
            # Answers that changed since their regrade: the same, in `report` and in a `run` that does not ask the component.
            report = json.loads((self.root / "run/runs/bbeh_mini/report.json").read_text())
            for item in (report["items"][0], report["items"][-1]):  # one right answer fewer and one more: the score stays what the summary says
                item["scores"]["correct"] = 1.0 - item["scores"]["correct"]
            (self.root / "run/runs/bbeh_mini/report.json").write_text(json.dumps(report))
            self.assertEqual(reported()[0]["bbeh_mini"], ("of another run", True, False))
            self.assertEqual(self.call("--components", "ifbench")[0], 0)
            self.assertEqual(reported()[0]["bbeh_mini"], ("of another run", True, False))

    def test_a_regrade_that_ran_out_of_time_or_found_other_grades_reads_as_that(self):
        ran_out = "the harness could not regrade the saved replies: it was not done within 1020 seconds, and was stopped"  # the lane's own words since it names the time-out

        def rescore(folder, cache, model_code_on_this_machine=False):
            if folder.name == "tau2_retail":
                raise lane.HarnessError(ran_out)
            # A regrade that gives other grades returns them; it does not raise. (The lane's own command then ends with code 4.)
            found = {**regraded(folder, identical=folder.name != "mmlu_pro"), "items": len(json.loads((folder / "report.json").read_text())["items"]),
                     "metrics": {"correct": {"harness_regrade_mismatches": ["12"] if folder.name == "mmlu_pro" else []}}}
            (folder / "rescore.json").write_text(json.dumps(found))
            return found

        with mock.patch.object(lane, "rescore", rescore):
            code, said = self.call("--components", "ifbench,mmlu_pro,tau2_retail")
        summary = json.loads((self.root / "run/index-report.json").read_text())
        by_name = {one["component"]: one for one in summary["components"]}
        # Out of time: the score stays counted on the run's own grading, and the report says in the lane's words what happened.
        self.assertEqual((by_name["tau2_retail"]["regrade"], by_name["tau2_retail"]["counted"]), ("failed: " + ran_out, True))
        self.assertEqual((by_name["tau2_retail"]["measured"], by_name["tau2_retail"]["verified"], by_name["tau2_retail"]["not_verified"]),
                         (True, False, [{"reason": "regrade_failed", "words": "the offline regrade failed: " + ran_out}]))
        self.assertEqual((by_name["ifbench"]["verified"], summary["index"]["verified"]), (True, False))
        self.assertIn("  The index        Not verified: tau2 retail: the offline regrade failed: " + ran_out, said)
        self.assertIn("tau2 retail      the offline regrade failed: %s, so the score rests on the run's own grading alone" % ran_out, said)
        self.assertIn("ok, regrade failed: " + ran_out, said)
        # Other grades: shown and not counted, so the index is not complete and the run ends with 2.
        self.assertEqual((by_name["mmlu_pro"]["regrade"], by_name["mmlu_pro"]["counted"], by_name["ifbench"]["regrade"], code), ("differs", False, "matches", 2))
        self.assertIn("MMLU-Pro         NOT COUNTED: the offline regrade gave other grades than the run: the harness's own regrade on 1 of 28 questions", said)
        self.assertEqual((by_name["mmlu_pro"]["regrade_differs_on"], by_name["mmlu_pro"]["verified"], [why["reason"] for why in by_name["mmlu_pro"]["not_verified"]]),
                         ({"harness": 1, "authors_scorer": None, "of": 28, "items": ["12"]}, False, ["regrade_differs"]))
        self.assertNotIn("MMLU-Pro", [why["name"] for why in summary["index"]["not_verified"]])  # the index names only what it counts
        self.assertNotIn("Traceback", said)

    def test_sigterm_between_panels_stops_the_run_as_ctrl_c_does(self):
        import os
        import signal
        def unheard(*_args):  # so that a command without its own handler fails this test and does not end the test run
            pass

        self.addCleanup(signal.signal, signal.SIGTERM, signal.signal(signal.SIGTERM, unheard))
        before = signal.getsignal(signal.SIGTERM)

        def killed(panels, say, cache=None, python=None):  # while the command prepares, as the batch's stop or a `kill` would find it
            os.kill(os.getpid(), signal.SIGTERM)
            for _ in range(200):
                __import__("time").sleep(0.01)
            raise AssertionError("the signal did not stop the command")

        with mock.patch.object(index, "prepare", killed):
            code, said = self.call()
        self.assertEqual((code, self.asked), (3, []))
        self.assertIn("stopped. The same command continues.", said)
        self.assertIs(signal.getsignal(signal.SIGTERM), before)  # and the command leaves the signal as it found it
        self.assertEqual(self.call()[0], 0)

    def test_a_signal_while_a_benchmark_is_asked_ends_the_run_however_the_benchmark_ended(self):
        import os
        import signal
        plain, folder = lane.run, self.root / "run"
        for number in (signal.SIGTERM, signal.SIGINT):
            for ending in ("interrupted", "harness_failed", "wall_time_limit", "refused", "finished"):
                with self.subTest(number=number, ending=ending):
                    if folder.exists():
                        __import__("shutil").rmtree(folder)
                    del self.asked[:]

                    def hears(request, *given, **named):
                        with lane._Stop():
                            os.kill(os.getpid(), number)
                        if ending == "refused":
                            raise lane.HarnessError("the server exited while it was looked at")
                        self.breaks = {} if ending == "finished" else {"ifbench": ending, "mmlu_pro": ending}
                        return plain(request, *given, **named)

                    with mock.patch.object(lane, "run", side_effect=hears) as ran:
                        code, said = self.call()
                    self.breaks = {}
                    self.assertEqual((code, ran.call_count), (3, 1), said)  # neither tried again nor followed by the next benchmark
                    self.assertIn("stopped. The same command continues.", said)
                    code, said = self.call()
                    self.assertEqual((code, all(one["score"] is not None for one in json.loads((folder / "index-report.json").read_text())["components"])), (0, True), said)

    def test_without_a_python_for_the_tools_the_run_ends_at_once_and_fetches_nothing(self):
        self.no_python = "the benchmark tools (Inspect) need Python 3.11 to 3.13 to be installed, and the Python that runs this command is 3.10"
        with mock.patch.object(index, "server_files", side_effect=AssertionError("fetched the server")), \
                mock.patch.object(index, "model_file", side_effect=AssertionError("fetched the model")):
            code, said = self.call()
        self.assertEqual((code, self.asked, self.prepared_with), (2, [], []))  # before anything was prepared or fetched
        self.assertEqual(said.strip(), "capability index: " + self.no_python)
        self.assertFalse((self.root / "run").exists())  # and before a folder was made
        # The same machine with a Python named: the run goes on and builds the tools with it.
        self.no_python = None
        code, _ = self.call("--python", "/opt/python3.12")
        self.assertEqual((code, self.prepared_with), (0, ["/opt/python3.12"]))
        self.assertEqual(self.call()[0], 0)
        self.assertEqual(self.prepared_with, ["/opt/python3.12", None])

    def test_a_run_with_conversations_fetches_the_customer_names_it_and_keeps_it(self):
        fetched = []
        with mock.patch.object(index, "model_file", lambda model, files, say: fetched.append(model["label"]) or (str(self.file), "2" * 64 if len(fetched) == 1 else "3" * 64)):
            code, said = self.call("--components", "ifbench,tau2_retail")
        self.assertEqual((code, self.asked, fetched), (0, [("ifbench", False), ("tau2_retail", False)], ["model", "spark-x2.6-4b-q4_k_m"]))
        # The lane gets the customer with the conversations and with nothing else.
        customer = {"label": "spark-x2.6-4b-q4_k_m", "path": str(self.file), "sha256": "3" * 64, "context_tokens": 16384, "threads": 4}
        self.assertEqual([request.get("customer") for request in self.requests], [None, customer])
        saved = json.loads((self.root / "run/index-run.json").read_text())["setup"]
        self.assertEqual(saved["customer"], {key: value for key, value in customer.items() if key != "path"})
        self.assertIn("· llama · customer spark-x2.6-4b-q4_k_m\n", said)
        self.assertIn("Tool use                    50.0   from tau2 retail", said)
        # A later call that asks only IFBench fetches no customer and keeps the folder's record of it.
        fetched.clear()
        with mock.patch.object(index, "model_file", lambda model, files, say: fetched.append(model["label"]) or (str(self.file), "2" * 64)):
            code, said = self.call("--components", "ifbench")
        self.assertEqual((code, fetched), (0, ["model"]))
        self.assertEqual(json.loads((self.root / "run/index-run.json").read_text())["setup"]["customer"]["sha256"], "3" * 64)
        self.assertIn("customer spark-x2.6-4b-q4_k_m", (self.root / "run/index-report.txt").read_text())
        # Another customer is another benchmark: the folder is not continued with one.
        with mock.patch.dict(index.CUSTOMER, {"context_tokens": 8192}):
            code, said = self.call("--components", "ifbench,tau2_retail")
        self.assertEqual((code, "another setup (customer model)" in said, len(self.asked)), (2, True, 2))

    def test_a_machine_too_small_for_the_customer_leaves_tool_use_out_and_says_why(self):
        def call(*extra):
            out = io.StringIO()
            with redirect_stdout(out), redirect_stderr(out):
                code = index.main(["run", "--model", str(self.file), "--sampler", "temperature=0.6", "--sampler-source", self.SOURCE, "--tier", "quick",
                                   "--output", str(self.root / "run"), "--files", str(self.root / "files"), *extra])
            return code, out.getvalue()

        self.memory, why = 8.0, "this machine has 8 GB of memory, and the customer model beside this model needs about 9 GB"
        with mock.patch.dict(index.TIERS, {"quick": {"ifbench": "ifbench-30-v1", "tau2_retail": "tau2-retail-12-v1"}}):
            code, said = call("--components", "tau2_retail")  # asked for by name: refused, and nothing is fetched or asked
            self.assertEqual((code, said.strip(), self.asked, (self.root / "run").exists()),
                             (2, "capability index: tau2 retail needs a second model as the customer, and " + why, [], False))
            with mock.patch.object(index, "model_file", lambda model, files, say: self.assertEqual(model["label"], "model") or (str(self.file), "2" * 64)):
                code, said = call()  # brought by the tier: left out, the rest is asked, and no customer is fetched
            self.assertEqual((code, self.asked), (0, [("ifbench", False)]))
            self.assertIn("tau2 retail is left out and tool use is not measured: " + why, said)
            summary = json.loads((self.root / "run/index-report.json").read_text())
            self.assertEqual((summary["index"]["estimated"], summary["index"]["complete"], summary["setup"].get("customer") is not None), (True, True, False))
            self.assertIn("Tool use (no room for the customer model: %s)" % why, summary["index"]["not_measured"])
            self.assertIn("1 of the tier's 2 counted components. Not in this run: tau2 retail", said)
            # On a machine with room the same folder goes on with the conversations.
            self.memory = 64.0
            code, said = call()
            self.assertEqual((code, self.asked[1:]), (0, [("tau2_retail", False)]))
            self.assertNotIn("no room for the customer", (self.root / "run/index-report.txt").read_text())

    def test_a_run_that_the_lane_cannot_continue_is_not_started_again(self):
        real, starts = lane.run, []

        def refuses(request, folder, cache, resume=False, say=None, beside_others=False, go=None):
            if "tau2" not in request["panel"]:
                return real(request, folder, cache, resume=resume, say=say, beside_others=beside_others)
            starts.append(resume)
            folder.mkdir(parents=True, exist_ok=True)
            report = lane_report(request["panel"], "correct", 1, [500] * 3, 8192, state="incomplete")
            report["attempts"] = [{"outcome": tau2.TOO_MANY, "wall_seconds": 60.0}]
            (folder / "run.json").write_text(json.dumps({"state": "incomplete", "identity": {}, "attempts": [{"asked": True}]}))
            (folder / "report.json").write_text(json.dumps(report))
            return report

        with mock.patch.object(lane, "run", refuses):
            code, said = self.call("--components", "ifbench,tau2_retail")
            self.assertEqual((code, starts), (2, [False]))
            words = index.ENDINGS[tau2.TOO_MANY]
            self.assertIn("tau2 retail: no score (%s)" % words, said)
            # The same command again: both models would be loaded only for the run to end the same way, so it is not started.
            code, said = self.call("--components", "ifbench,tau2_retail")
            self.assertEqual((code, starts), (2, [False]))
            self.assertIn("   not asked again: " + words, said)
            self.assertIn("no score: %s (3 of 12 answered)" % words, said)
            # With its folder removed it is asked again from the start.
            __import__("shutil").rmtree(self.root / "run/runs/tau2_retail")
            self.call("--components", "ifbench,tau2_retail")
            self.assertEqual(starts, [False, False])

    def test_a_folder_takes_no_other_sampler_label_hours_or_limit(self):
        self.assertEqual(self.call()[0], 0)
        for extra, word in ((("--label", "renamed"), "label"), (("--hours", "3"), "hours"), (("--reply-limit", "ifbench=8192"), "reply limit of ifbench"),
                            (("--seed", "2"), "seed")):
            code, said = self.call(*extra)
            self.assertEqual(code, 2, extra)
            self.assertIn("another setup (%s)" % word, said)
        code, said = self.call(sampler="temperature=0.2")
        self.assertEqual(code, 2)
        self.assertIn("another setup (sampler)", said)
        # So are the number asked at once, the tier, the server and, where there are NVIDIA cards, the cards.
        for extra, word in ((("--slots", "2"), "slots"), (("--tier", "standard"), "tier")):
            code, said = self.call(*extra)
            self.assertEqual((code, "another setup (%s" % word in said), (2, True), extra)
        with mock.patch.object(index, "server_files", lambda files, kind, binary, say: {"server": "/s", "server_sha256": "3" * 64, "runtime": "llama"}):
            code, said = self.call()
        self.assertEqual((code, "another setup (server_sha256)" in said), (2, True))
        with mock.patch.object(index, "accelerator", lambda: "cuda"):
            code, said = self.call("--cards", "1", "--slots", "1")
        self.assertEqual((code, "another setup (cards)" in said), (2, True))
        # A tier that names another panel for a component, as a later version of the index may, is another setup too.
        with mock.patch.dict(index.TIERS["quick"], {"ifbench": "ifbench-100-v1"}):
            code, said = self.call()
        self.assertEqual((code, "another setup (panel of ifbench)" in said), (2, True))
        self.assertEqual(len(self.asked), 3)  # nothing was asked under another setup
        # A folder from before the time limit was saved may still be continued.
        saved = self.root / "run/index-run.json"
        record = json.loads(saved.read_text())
        del record["setup"]["hours"]
        saved.write_text(json.dumps(record))
        self.assertEqual(self.call()[0], 0)

    def test_a_stop_ends_the_run_with_3_and_the_same_command_continues_it(self):
        self.interrupt = "mmlu_pro"
        code, said = self.call()
        self.assertEqual((code, self.asked), (3, [("ifbench", False), ("mmlu_pro", False)]))
        self.assertIn("stopped. The same command continues.", said)
        self.interrupt = None
        code, _ = self.call()
        self.assertEqual((code, self.asked[2:]), (0, [("mmlu_pro", True), ("bbeh_mini", False)]))

    def test_cards_too_small_for_four_at_once_get_two_and_a_continued_run_keeps_two(self):
        self.room, self.interrupt = 2, "mmlu_pro"
        code, said = self.call("--slots", "4")
        self.assertEqual((code, self.at_once), (3, [4, 2, 4, 2]))
        self.assertIn("the server could not load the model for 4 questions at once; trying 2", said)
        self.interrupt = None
        code, _ = self.call("--slots", "4")
        # MMLU-Pro goes on with the two it began with, and BBEH mini finds out for itself.
        self.assertEqual((code, self.at_once[4:], self.asked[2:]), (0, [2, 4, 2], [("mmlu_pro", True), ("bbeh_mini", False)]))
        summary = json.loads((self.root / "run/index-report.json").read_text())
        self.assertEqual([one["slots"] for one in summary["components"]], [2, 2, 2])
        self.assertIn("Asked fewer at once than the run's 4, because the server could not load the model for more: IFBench 2, MMLU-Pro 2, BBEH mini 2.",
                      (self.root / "run/index-report.txt").read_text())

    def test_a_folder_continued_after_an_update_names_the_version_that_asked_each_component(self):
        self.interrupt = "mmlu_pro"
        self.assertEqual(self.call()[0], 3)
        self.interrupt = None
        with mock.patch.object(index, "commit", lambda: "def"):
            self.assertEqual(self.call()[0], 0)
        summary = json.loads((self.root / "run/index-report.json").read_text())
        self.assertEqual([one["commit"] for one in summary["components"]], ["abc", "def", "def"])  # IFBench was not asked again
        text = (self.root / "run/index-report.txt").read_text()
        self.assertIn("Runner    def\n          IFBench asked by another version, abc\n", text)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(index.main(["report", "--output", str(self.root / "run")]), 0)  # and the report written again says the same
        self.assertIn("IFBench asked by another version, abc", (self.root / "run/index-report.txt").read_text())
        self.assertIn('<tr><th>Runner version</th><td><span class="mono">def</span> · IFBench asked by another version, abc</td></tr>', (self.root / "run/index-report.html").read_text())  # and the page says it too

    def test_a_counted_benchmark_whose_data_could_not_be_fetched_is_named_before_anything_is_asked(self):
        self.unprepared = {"ifbench": "could not be prepared: could not download https://x/dataset.zip: HTTP Error 503"}
        code, said = self.call()
        self.assertEqual((code, [name for name, _ in self.asked]), (2, ["mmlu_pro", "bbeh_mini"]))
        before = said.split("[1 of 3]")[0]
        self.assertIn("NOT ASKED in this run: IFBench is left out and context and instructions is not measured. The same command asks what is missing once it can be prepared\n"
                      "   IFBench could not be prepared: could not download https://x/dataset.zip: HTTP Error 503\n", before)
        self.unprepared = {}
        code, said = self.call()
        self.assertEqual((code, self.asked[2:], "NOT ASKED" in said), (0, [("ifbench", False)], False))
        # What is finished in the folder is not missing, also when it cannot be prepared today.
        self.unprepared = {"ifbench": "could not be prepared: no network"}
        self.assertNotIn("NOT ASKED", self.call()[1])

    def test_the_version_that_asked_a_component_survives_a_call_that_could_not_prepare_it(self):
        self.assertEqual(self.call()[0], 0)  # all three asked by abc
        self.unprepared = {"ifbench": "could not be prepared: no network"}
        with mock.patch.object(index, "commit", lambda: "def"):
            self.assertEqual(self.call()[0], 0)  # nothing is asked again; IFBench could not even be prepared
        summary = json.loads((self.root / "run/index-report.json").read_text())
        self.assertEqual([(one["commit"], one["score"] is not None, one["problem"]) for one in summary["components"]], [("abc", True, None)] * 3)
        self.assertIn("Runner    def\n          IFBench, MMLU-Pro, BBEH mini asked by another version, abc\n", (self.root / "run/index-report.txt").read_text())

    def test_a_folder_from_before_versions_were_noted_names_the_version_of_its_last_call(self):
        self.interrupt = "mmlu_pro"
        self.assertEqual(self.call()[0], 3)
        saved = self.root / "run/index-run.json"
        record = json.loads(saved.read_text())
        for note in record["notes"].values():  # as an older version of this command left the folder
            note.pop("commit", None)
        saved.write_text(json.dumps(record))
        self.interrupt = None
        with mock.patch.object(index, "commit", lambda: "def"):
            self.assertEqual(self.call()[0], 0)
        summary = json.loads((self.root / "run/index-report.json").read_text())
        # IFBench was finished by the earlier call, whose version the folder had saved. The other two were asked now.
        self.assertEqual([one["commit"] for one in summary["components"]], ["abc", "def", "def"])
        self.assertIn("IFBench asked by another version, abc", (self.root / "run/index-report.txt").read_text())

    def test_a_model_that_does_not_load_at_all_is_tried_down_to_one_and_named(self):
        self.room = 0
        code, said = self.call("--slots", "4")
        self.assertEqual((code, self.at_once, self.asked), (2, [4, 2, 1] * 3, []))
        self.assertIn("the server exited while loading the model", said)

    def test_a_machine_that_stays_busy_ends_the_run_once(self):
        self.busy = "another local model server or benchmark is running"
        code, said = self.call()
        self.assertEqual((code, self.asked), (2, []))
        self.assertIn("the machine stayed busy", said)
        self.assertEqual(said.count("[1 of 3]") + said.count("[2 of 3]"), 1)  # it did not go on to wait for the next component

    def test_another_run_of_the_lane_ends_this_one_as_a_busy_machine_and_never_as_a_fault(self):
        # The normal listener holds the lane's lock from download to upload, with no model server in the process list. The lane then
        # raises a plain RuntimeError, which is none of its own refusals.
        real, held = lane.run, {"mmlu_pro": 99}

        def lane_run(request, folder, cache, resume=False, say=None, beside_others=False, go=None):
            name = lane.load_panel(request["panel"])["benchmark"]
            if held.get(name, 0) > 0:
                held[name] -= 1
                raise RuntimeError("Another public benchmark run is active.")
            return real(request, folder, cache, resume=resume, say=say, beside_others=beside_others)

        with mock.patch.object(lane, "run", lane_run), mock.patch.object(index, "BUSY_MINUTES", 0):
            code, said = self.call()
        # IFBench was asked, MMLU-Pro found the lock held: the run ends as on a busy machine, with 2 and its report, and goes no further.
        self.assertEqual((code, self.asked), (2, [("ifbench", False)]))
        self.assertIn("the machine stayed busy, so the run ends here. The same command continues it later.", said)
        self.assertNotIn("Traceback", said)
        rows = {one["component"]: one for one in json.loads((self.root / "run/index-report.json").read_text())["components"]}
        self.assertEqual((rows["mmlu_pro"]["gave_up"], rows["mmlu_pro"]["problem"], rows["ifbench"]["score"]), (True, "gave up after 0 minutes: Another public benchmark run is active.", 0.5))
        # It waits before it gives up, as for a busy machine: here the lock is free at the third look.
        held["mmlu_pro"], naps = 2, []
        with mock.patch.object(lane, "run", lane_run), mock.patch.object(index.time, "sleep", naps.append):
            code, said = self.call()
        self.assertEqual((code, self.asked[1:], naps, said.count("waiting, at most 30 minutes: Another public benchmark run is active.")),
                         (0, [("mmlu_pro", False), ("bbeh_mini", False)], [index.BUSY_POLL] * 2, 1))
        # Every other RuntimeError is a fault and is not taken for a busy machine.
        with mock.patch.object(lane, "run", side_effect=RuntimeError("something else")), self.assertRaises(RuntimeError):
            index.run_component(self.root / "other", {"panel": "ifbench-30-v1"}, None, lambda line: None, self.root / "cache", clear=index.not_watched)
        # A regrade that finds its lock held is a regrade that failed, not the end of the run.
        (self.root / "run/runs/ifbench/rescore.json").unlink()
        with mock.patch.object(lane, "rescore", side_effect=RuntimeError("This run is being regraded already.")):
            code, said = self.call()
        rows = {one["component"]: one for one in json.loads((self.root / "run/index-report.json").read_text())["components"]}
        self.assertEqual((code, rows["ifbench"]["regrade"], rows["ifbench"]["counted"]), (0, "failed: This run is being regraded already.", True))

    def test_preparing_beside_another_run_waits_and_then_ends_as_a_busy_machine(self):
        panels, naps = {"ifbench": "ifbench-30-v1"}, []
        for words in ("Another harness preparation is running.", "Cannot replace a harness during a benchmark."):
            with mock.patch.object(lane, "prepare", side_effect=RuntimeError(words)), mock.patch.object(index, "BUSY_MINUTES", 0), self.assertRaises(index.IndexError_) as refused:
                PREPARE(panels, lambda line: None)
            self.assertEqual(str(refused.exception), "this machine stayed busy with another benchmark or its preparation: " + words)
        answers = [RuntimeError("Another harness preparation is running.")] * 2 + [Path("/home"), RuntimeError("Another harness preparation is running."), Path("/home")]
        with mock.patch.object(lane, "prepare", side_effect=answers), mock.patch.object(index.time, "sleep", naps.append):
            self.assertEqual((PREPARE(panels, lambda line: None), naps), ({}, [index.BUSY_POLL] * 3))  # for the tools twice, and for IFBench's data once
        with mock.patch.object(lane, "prepare", side_effect=[Path("/home"), RuntimeError("Another harness preparation is running.")]), \
                mock.patch.object(index, "BUSY_MINUTES", 0), self.assertRaises(index.IndexError_) as refused:
            PREPARE(panels, lambda line: None)
        self.assertEqual(str(refused.exception), "this machine stayed busy with another benchmark or its preparation: Another harness preparation is running.")
        # The run's command line ends with that sentence and with 2, as for a busy machine, and writes no traceback.
        with mock.patch.object(index, "prepare", PREPARE), mock.patch.object(lane, "prepare", side_effect=RuntimeError("Another harness preparation is running.")), \
                mock.patch.object(index, "BUSY_MINUTES", 0):
            code, said = self.call()
        self.assertEqual((code, said.strip().splitlines()[-1], self.asked),
                         (2, "capability index: this machine stayed busy with another benchmark or its preparation: Another harness preparation is running.", []))

    def test_a_download_that_brings_nothing_more_is_a_failed_try_and_ends(self):
        import hashlib
        page, asked, naps = b"<html>a page about a model, not its file</html>", [], []

        class Answer:
            def __init__(self, body, status=200, **headers):
                self.body, self.status, self.headers = [body, b""], status, {name.replace("_", "-"): value for name, value in headers.items()}

            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def read(self, _size):
                return self.body.pop(0)

        def a_page(request, timeout=None):  # a server that ignores the range and sends the same short page each time
            asked.append(request.headers.get("Range"))
            return Answer(page)

        target = self.root / "files" / "m.gguf"
        with mock.patch.object(index.urllib.request, "urlopen", a_page), mock.patch.object(index.time, "sleep", naps.append), self.assertRaises(index.IndexError_) as refused:
            index.fetch("https://huggingface.co/ORG/M/blob/main/m.gguf", target, "a" * 64, 4000, lambda line: None)
        # The first pass brought 46 bytes. Each of the nine after it brought nothing more, waited longer, and the ninth was the last.
        self.assertEqual((len(asked), asked[1], naps), (10, "bytes=%d-" % len(page), [5, 10, 15, 20, 25, 30, 35, 40]))
        self.assertEqual(str(refused.exception), "could not fetch m.gguf: the server sent %d of its 4,000 bytes and no more. Is the link the file itself, and not a page about it?" % len(page))
        self.assertFalse(target.exists())
        # A file that comes in pieces is still fetched: every pass that brings more is no failed try.
        whole, parts, naps, target = b"0123456789" * 3, [], [], self.root / "files" / "other.gguf"
        pieces = [Answer(whole[:10]), OSError("connection reset"), Answer(whole[10:20], 206, Content_Range="bytes 10-19/30"), Answer(whole[20:], 206, Content_Range="bytes 20-29/30")]

        def in_pieces(request, timeout=None):
            parts.append(request.headers.get("Range"))
            answer = pieces.pop(0)
            if isinstance(answer, OSError):
                raise answer
            return answer

        with mock.patch.object(index.urllib.request, "urlopen", in_pieces), mock.patch.object(index.time, "sleep", naps.append):
            index.fetch("https://huggingface.co/ORG/M/resolve/main/other.gguf", target, hashlib.sha256(whole).hexdigest(), len(whole), lambda line: None)
        self.assertEqual((target.read_bytes(), parts, naps), (whole, [None, "bytes=10-", "bytes=10-", "bytes=20-"], [5]))

    def test_a_download_writes_no_byte_more_than_the_file_has_and_takes_only_the_part_it_asked_for(self):
        import hashlib
        from http.client import IncompleteRead
        whole, written, asked = b"0123456789" * 3000, [], []
        sha, size, folder = hashlib.sha256(whole).hexdigest(), len(whole), self.root / "files"
        folder.mkdir(exist_ok=True)
        target = folder / "m.gguf"
        partial = index.pinned_files.partial_of(target, sha)

        class Answer(io.BytesIO):
            def __init__(self, body, status=200, breaks=False, **headers):
                super().__init__(body)
                self.status, self.breaks, self.headers = status, breaks, {name.replace("_", "-"): value for name, value in headers.items()}

            def read(self, count=-1):
                got = super().read(count)
                if not got and self.breaks:
                    raise IncompleteRead(b"")
                return got

        remove = Path.unlink

        def removed(path, *args, **kwargs):
            if path.exists():
                written.append(path.stat().st_size)
            return remove(path, *args, **kwargs)

        def fetch(*answers, begun=None, size=size, sha=sha):
            written.clear()
            asked.clear()
            answers = list(answers)
            if begun is not None:
                index.pinned_files.partial_of(target, sha).write_bytes(begun)

            def urlopen(request, timeout=None):
                asked.append(request.headers.get("Range"))
                return answers.pop(0)
            with mock.patch.object(index.urllib.request, "urlopen", urlopen), mock.patch.object(index.time, "sleep"), mock.patch.object(Path, "unlink", removed):
                try:
                    index.fetch("https://huggingface.co/ORG/M/resolve/main/m.gguf", target, sha, size, lambda line: None)
                except index.IndexError_ as error:
                    self.assertEqual((list(folder.iterdir()), answers), ([], []))  # nothing is left, and nothing was tried again
                    return str(error)
            self.assertEqual((target.read_bytes(), list(folder.iterdir())), (whole, [target]))
            target.unlink()
            return None

        # The size that a job declares is all that is ever written, with a length in the answer and without one, also when a download is continued.
        for more in ({}, {"Content_Length": "65536"}):
            self.assertIn("m.gguf is not the pinned file: the server", fetch(Answer(b"x" * 65536, **more), size=4))
            self.assertTrue(all(count <= 4 for count in written), written)
        self.assertIn("sends more than its 30,000 bytes", fetch(Answer(whole[10:] + b"x", 206, Content_Range="bytes 10-29999/30000"), begun=whole[:10]))
        self.assertTrue(all(count <= size for count in written), written)
        self.assertIn("has 9 bytes, and the pinned one 30,000", fetch(Answer(b"x" * 9, Content_Length="9")))
        self.assertIsNone(fetch(Answer(whole)))
        self.assertIsNone(fetch(Answer(whole, Content_Length="30000")))
        # A continued download: the rest, in one part or in several, and the whole file from a server that ignores the range.
        rest = Answer(whole[10:], 206, Content_Range="bytes 10-29999/30000", Content_Length="29990")
        self.assertEqual((fetch(rest, begun=whole[:10]), asked), (None, ["bytes=10-"]))
        self.assertIsNone(fetch(Answer(whole[10:20], 206, Content_Range="bytes 10-19/*"), Answer(whole[20:], 206, Content_Range="bytes 20-29999/30000"), begun=whole[:10]))
        self.assertIsNone(fetch(Answer(whole), begun=b"other bytes that must not stay in front"))
        self.assertIsNone(fetch(Answer(whole[:500], breaks=True), Answer(whole[500:], 206, Content_Range="bytes 500-29999/30000")))
        self.assertEqual(asked, [None, "bytes=500-"])
        # Any other part than the one that was asked for is refused, and so is a part where none was asked for.
        for headers in ({"Content_Range": "bytes 0-29999/30000"}, {"Content_Range": "bytes 11-29999/30000"}, {"Content_Range": "bytes 10-30000/30001"}, {"Content_Range": "bytes 10-29999/40000"},
                        {"Content_Range": "bytes 10-5/30000"}, {"Content_Range": "bytes 10-29999/30000", "Content_Length": "7"}, {}):
            self.assertIn("could not fetch m.gguf: the server sent another part", fetch(Answer(whole[10:], 206, **headers), begun=whole[:10]))
        self.assertIn("another part", fetch(Answer(whole, 206, Content_Range="bytes 0-29999/30000")))
        # The right number of other bytes: the digest decides.
        self.assertIn("m.gguf is not the pinned file. What was fetched of it was removed", fetch(Answer(b"x" * size)))
        self.assertFalse(partial.exists())

    def test_a_copy_that_broke_off_is_said_and_never_read_as_the_file(self):
        import hashlib
        whole, folder, said = b"the file that is wanted", self.root / "files", []
        sha, size, target = hashlib.sha256(whole).hexdigest(), len(whole), folder / "m.gguf"
        folder.mkdir(exist_ok=True)
        kept = folder / ("m-%s.gguf.partial" % sha[:12])
        kept.write_bytes(whole)  # the finished download, so nothing is asked of the network
        place = index.place_file
        with mock.patch.object(index.urllib.request, "urlopen", side_effect=AssertionError("asked the network")), mock.patch.object(place.os, "link", side_effect=OSError(errno.ENOTSUP, "no")), \
                mock.patch.object(place, "rename_exclusive", return_value=False):
            with mock.patch.object(place.shutil, "copyfileobj", side_effect=OSError(errno.EIO, "Input/output error")), self.assertRaises(index.IndexError_) as refused:
                index.fetched("https://example.com/m", target, sha, size, said.append)
            words = str(refused.exception)
            self.assertEqual(words, "could not fetch m.gguf: an incomplete copy was left at %s (Input/output error). It is never used as the file. Run the command again: the download is kept as %s, "
                             "and nothing has to be removed for that. Remove the file at that path only if you have made sure yourself that it is the incomplete copy" % (target, kept.name))
            self.assertEqual((target.read_bytes(), kept.read_bytes()), (b"", whole))
            with self.assertRaisesRegex(index.IndexError_, "there is another file named m.gguf where it should go. It was left as it is; move it away"):
                index.fetch("https://example.com/m", target, sha, size, said.append)
            # A run with another name left takes that one, from the download that was kept, and says what lies there.
            found = index.fetched("https://example.com/m", target, sha, size, said.append)
        self.assertEqual((found.name, found.read_bytes(), target.read_bytes(), kept.exists()), ("m-%s.gguf" % sha[:12], whole, b"", False))
        self.assertIn("%s holds other data and is left as it is, so the file gets the name %s. Remove it only if you have made sure that it is left from a copy that broke off" % (target, found.name), said)

    def test_every_download_says_how_far_it_is_to_whoever_watches(self):
        import hashlib
        whole, folder, heard = b"0123456789" * 300_000, self.root / "files", []
        sha, size = hashlib.sha256(whole).hexdigest(), len(whole)

        def urlopen(request, timeout=None):
            have = int((request.headers.get("Range") or "bytes=0-")[6:-1])
            answer = io.BytesIO(whole[have:])
            answer.status, answer.headers = (206, {"Content-Range": "bytes %d-%d/%d" % (have, size - 1, size)}) if have else (200, {})
            return answer
        folder.mkdir(exist_ok=True)
        begun = folder / "server.tar.gz"
        index.pinned_files.partial_of(begun, sha).write_bytes(whole[:500])
        with mock.patch.object(index.urllib.request, "urlopen", urlopen), index.watched(lambda *said: heard.append(said)):
            index.fetched("https://example.com/m", folder / "m.gguf", sha, size, lambda line: None)
            model, heard[:] = list(heard), []
            index.fetched("https://example.com/s", begun, sha, size, lambda line: None, index.SERVER)
            server, heard[:] = list(heard), []
            index.fetched("https://example.com/m", folder / "m.gguf", sha, size, lambda line: None)  # it is there: no download
            self.assertEqual(heard, [])
            lines = []
            for name, stage in (("m.gguf", index.MODEL), ("server.tar.gz", index.SERVER)):  # and it says that it used what is there
                index.fetched("https://example.com/m", folder / name, sha, size, lines.append, stage)
            self.assertEqual(lines, ["using the model file already in %s" % folder, "using the server already in %s" % folder])
        self.assertEqual(heard, [])
        for said, stage, first in ((model, "fetching_model", 0), (server, "fetching_server", 500)):  # a continued one begins with what is there
            self.assertEqual((said[0], said[-2], said[-1]), ((stage, first, size), (stage, size, size), (None, 0, 0)))
            self.assertEqual([one[1] for one in said[:-1]], sorted(one[1] for one in said[:-1]))
            self.assertGreater(len(said), 4)
        self.assertIsNone(index.watching)
        with mock.patch.object(index, "RUNTIMES", {"metal": "server"}), mock.patch.object(index, "runtime_pin", return_value={"url": "https://example.com/s", "sha256": sha, "size_bytes": size}), \
                mock.patch.object(index, "unpacked_server", return_value=begun), mock.patch.object(index, "fetched", return_value=begun) as asked:
            REAL_SERVER_FILES(folder, "metal", None, lambda line: None)
        self.assertEqual(asked.call_args[0][-1], "fetching_server")

    def test_a_source_counts_as_fetched_only_where_this_runner_received_the_file(self):
        import hashlib
        whole = b"the file that is wanted"
        sha, size, commit = hashlib.sha256(whole).hexdigest(), len(whole), "c" * 40
        link = "https://huggingface.co/org/repo/resolve/%s/m.gguf" % commit
        place, asked, breaks = {"repository": "org/repo", "revision": commit, "provider": "org"}, [], []

        def urlopen(request, timeout=None):
            asked.append(request.full_url)
            self.assertFalse({"authorization", "cookie"} & {name.lower() for name in request.headers})  # no token goes along, whatever this machine holds
            have = int((request.headers.get("Range") or "bytes=0-")[6:-1])
            answer = io.BytesIO(whole[have:have + 9] if breaks and not have else whole[have:])
            answer.status, answer.headers = (206, {"Content-Range": "bytes %d-%d/%d" % (have, size - 1, size)}) if have else (200, {})
            if breaks and have:
                raise KeyboardInterrupt
            return answer

        def get(folder, url=link, name="m.gguf"):
            file = index.fetched(url, folder / name, sha, size, lambda line: None)
            return index.source_of({"url": url}, file, sha)
        fetched = {**place, "known_from": "fetched"}
        with mock.patch.dict(index.os.environ, {"HF_TOKEN": "secret", "HUGGING_FACE_HUB_TOKEN": "secret"}), mock.patch.object(index.urllib.request, "urlopen", urlopen):
            folder = self.root / "fresh"
            self.assertEqual(get(folder), fetched)
            self.assertEqual(sorted(path.name for path in folder.iterdir()), [index.RECEIPTS, "m.gguf"])  # nothing beside the model but one folder of Runner's own
            receipt = json.loads((folder / index.RECEIPTS / (sha + ".json")).read_text())
            self.assertEqual((receipt["receipt"], receipt["state"], receipt["url"], receipt["file"], receipt["size_bytes"]), (index.RECEIPT, "fetched", link, "m.gguf", size))
            self.assertEqual((get(folder), len(asked)), (fetched, 1))  # the very file of that download
            self.assertNotIn("known_from", get(folder, link.replace("org/repo", "org/copy")))  # nobody fetched it from there
            (folder / "m.gguf").rename(folder / "aside")  # a copy with the same bytes is another file, and may be from anywhere
            (folder / "m.gguf").write_bytes(whole)
            self.assertEqual((get(folder), len(asked)), (place, 1))

            there = self.root / "there"  # a file that was there already, before anything or just after the download was about to begin
            there.mkdir()
            (there / "m.gguf").write_bytes(whole)
            self.assertEqual((get(there), len(asked)), (place, 1))
            late, real = self.root / "late", index.fetch
            late.mkdir()

            def arrives(url, target, *given):
                target.write_bytes(whole)
                return real(url, target, *given)
            with mock.patch.object(index, "fetch", arrives):
                self.assertEqual((get(late), len(asked)), (place, 1))
            self.assertFalse(index.os.path.lexists(index._receipt_at(late, sha)))
            self.assertEqual(get(late), place)  # and a later look upgrades nothing

            part = self.root / "part"  # so may a part of one be, or the whole of it that only waits for its name
            for held in (whole[:5], whole):
                shutil.rmtree(part, ignore_errors=True)
                part.mkdir()
                index.pinned_files.partial_of(part / "m.gguf", sha).write_bytes(held)
                self.assertEqual(get(part), place)
            stopped = self.root / "stopped"  # a download that this Runner began goes on, and all of it is from there
            breaks.append(True)
            with self.assertRaises(KeyboardInterrupt):
                get(stopped)
            breaks.clear()
            self.assertEqual(get(stopped), fetched)

            for name, build in (("a file", lambda at: at.write_text("somebody's own notes")), ("json", lambda at: at.write_text('{"state": "fetched", "url": "%s"}' % link)), ("a folder", lambda at: at.mkdir()),
                                ("a link", lambda at: at.symlink_to(self.root / "elsewhere"))):  # what Runner does not know as its own stays, and then nothing is known of the origin
                own = self.root / ("own " + name)
                at = index._receipt_at(own, sha)
                at.parent.mkdir(parents=True)
                build(at)
                before = (index.os.readlink(at) if at.is_symlink() else at.read_text() if at.is_file() else "folder")
                self.assertEqual(get(own), place, name)
                self.assertEqual((index.os.readlink(at) if at.is_symlink() else at.read_text() if at.is_file() else "folder"), before, name)
                self.assertFalse((self.root / "elsewhere").exists())
            taken = self.root / "taken"  # also where the folder's name is
            taken.mkdir()
            (taken / index.RECEIPTS).write_text("mine")
            self.assertEqual((get(taken), (taken / index.RECEIPTS).read_text()), (place, "mine"))
        self.assertEqual(index.source_of({"url": link, "path": "m.gguf"}, folder / "m.gguf", sha), {**place, "known_from": "stated"})

    def test_a_failed_download_never_quotes_an_address(self):
        import http.client
        import urllib.error
        away = "https://cdn.example.com/m.gguf?Signature=SECRET"  # where a server sends the download on to
        for error in (http.client.InvalidURL("URL can't contain control characters. '/m.gguf?Signature=SECRET' (found at least ' ')"), http.client.InvalidURL("nonnumeric port: 'SECRET@example.com'"),
                      urllib.error.HTTPError(away, 302, "Found - Redirection to url '%s' is not allowed" % away, {}, None), urllib.error.HTTPError(away, 404, "Not Found", {}, None), OSError("no route to %s" % away)):
            with self.subTest(str(error)), mock.patch.object(index.urllib.request, "urlopen", side_effect=error), mock.patch.object(index.time, "sleep"):
                said = []
                with self.assertRaises(index.IndexError_) as refused:
                    REAL_FETCH(away, self.root / "files/m.gguf", "1" * 64, 4, said.append)
                self.assertNotIn("SECRET", "%s %s" % (refused.exception, said))
                self.assertIn("could not fetch m.gguf", str(refused.exception))

    KEY = "made-up-key"  # of made-up addresses

    def with_an_address(self, url, output="run", files="files", **more):
        """`run` with a model file in JSON that names this address, down to the download itself. Returns the exit code and all that the terminal showed."""
        import hashlib
        described = self.root / "described.json"
        described.write_text(json.dumps({"label": "model", "sampler": {"settings": {"temperature": 0.6, "top_p": 0.95}, "source": self.SOURCE}, "url": url,
                                         "sha256": hashlib.sha256(b"gguf").hexdigest(), "bytes": 4, **more}))
        plain = lane.run

        def with_a_log(request, folder, *given, **named):  # llama-server writes the path of its model, and the lane keeps that log
            report = plain(request, folder, *given, **named)
            report["identity"]["model"] = {"sha256": request["model"]["sha256"]}
            left_by_the_lane(folder, {**report, "identity_sha256": lane._digest(report["identity"])}, regrade=None)
            (folder / "private").mkdir(exist_ok=True)
            (folder / "private/server.log").write_text("0.00.076.047 I srv    load_model: loading model '%s'\n" % request["model"]["path"])
            return report

        def urlopen(request, timeout=None):
            answer = io.BytesIO(b"gguf")
            answer.status, answer.headers = 200, {}
            return answer
        out = io.StringIO()
        with redirect_stdout(out), __import__("contextlib").redirect_stderr(out), mock.patch.object(index, "model_file", REAL_MODEL_FILE), mock.patch.object(lane, "run", with_a_log), \
                mock.patch.object(index.urllib.request, "urlopen", urlopen):
            (self.root / files).mkdir(exist_ok=True)
            code = index.main(["run", "--model", str(described), "--tier", "quick", "--components", "ifbench", "--output", str(self.root / output), "--files", str(self.root / files)])
        return code, out.getvalue()

    def places_of_the_key(self, *folders):
        """Every file whose name or content holds it, by its place."""
        found = sorted(path for folder in folders for path in (self.root / folder).rglob("*"))
        return [str(path.relative_to(self.root)) for path in found if self.KEY in path.name or path.is_file() and self.KEY.encode() in path.read_bytes()]

    def holds(self, text):
        """Whether the key is in it, also as a label is made of a name: in lower case and with other separators."""
        def plain(said):
            return re.sub(r"[^a-z0-9]", "", said.lower())
        return plain(self.KEY) in plain(text if isinstance(text, str) else json.dumps(text))

    def test_a_key_in_a_model_files_address_is_shown_and_kept_and_sent_nowhere(self):
        for number, url in enumerate(("https://huggingface.co/org/repo/resolve/main/m.gguf?download=true&token=%s" % self.KEY, "https://bucket.example.com/m.gguf?X-Amz-Signature=%s#%s" % (self.KEY, self.KEY),
                                      "https://example.com/m.gguf#%s" % self.KEY)):
            with self.subTest(url):
                output, files = "run-%d" % number, "files-%d" % number
                code, said = self.with_an_address(url, output, files)
                body, _ = delivery.prepared(self.root / output, index)
                self.assertEqual((self.KEY in said, self.places_of_the_key(output, files), self.KEY in json.dumps(body)), (False, [], False), said)
                self.assertEqual((sorted(path.name for path in (self.root / files).glob("m*")), body["report"]["setup"]["model"]["file"]), (["m.gguf"], "m.gguf"))
        self.assertNotIn(self.KEY, self.with_an_address("https://example.com/m.gguf?token=%s" % self.KEY, "named", "named-files", file="m.gguf?token=%s" % self.KEY)[1])  # copied into `file` by hand
        self.assertEqual(self.places_of_the_key("named", "named-files"), [])

    def test_an_address_with_a_password_or_that_is_none_is_refused_and_not_repeated(self):
        for url in ("https://user:%s@huggingface.co/org/repo/resolve/main/m.gguf", "https://%s@example.com/m.gguf", "https://example.com:%s/m.gguf", "%s", "file:///%s", "https://example.com/m.gguf?token=%s x"):
            with self.subTest(url):
                code, said = self.with_an_address(url % self.KEY, "refused")
                self.assertEqual((code, self.KEY in said, (self.root / "refused").exists()), (2, False, False), said)

    def test_what_an_earlier_version_left_in_a_folder_is_not_reported_or_sent(self):
        self.assertEqual(self.with_an_address("https://example.com/m.gguf")[0], 0)
        place = self.root / "run/index-run.json"
        record = json.loads(place.read_text())
        record["setup"]["model"]["file"] = "m.gguf?download=true&token=%s" % self.KEY
        place.write_text(json.dumps(record))
        for name in ("index-report.json", "index-report.txt", "index-report.html"):
            (self.root / "run" / name).write_text(self.KEY)
        body, _ = delivery.prepared(self.root / "run", index)
        self.assertNotIn(self.KEY, json.dumps(body))
        self.again()
        self.assertEqual(self.places_of_the_key("run"), ["run/index-run.json"])  # the run's own record is not rewritten
        for name in ("download?file=m.gguf&key=%s", "m.gguf#%s", "?%s"):  # wherever in the name it stands
            record["setup"]["model"]["file"] = name % self.KEY
            place.write_text(json.dumps(record))
            self.assertNotIn(self.KEY, json.dumps(delivery.prepared(self.root / "run", index)[0]))
            self.again()
            self.assertEqual(self.places_of_the_key("run"), ["run/index-run.json"])

    def test_the_name_is_from_the_path_alone_also_where_a_query_has_a_slash_and_a_suffix(self):
        for number, tail in enumerate(("?sig=%s/part.gguf", "?sig=%s/.gguf", "#%s/x.gguf", "?a=b/%s.gguf")):
            with self.subTest(tail):
                _, said = self.with_an_address("https://example.com/files/m.gguf" + tail % self.KEY, "run-%d" % number, "files-%d" % number)
                body, _ = delivery.prepared(self.root / ("run-%d" % number), index)
                self.assertEqual((body["report"]["setup"]["model"]["file"], body["report"]["measured_on"]["model_file"]), ("m.gguf", "m.gguf"))
                self.assertFalse(self.holds(body) or self.holds(said) or self.places_of_the_key("run-%d" % number, "files-%d" % number))
        self.assertEqual([index._name_in("https://example.com/" + path) for path in ("a/.gguf", "", "a/b%3Fkey.gguf")], ["model.gguf", "model.gguf", "b"])

    def test_a_file_that_was_kept_under_its_whole_address_gives_no_label_with_the_key(self):
        path = self.root / ("m.gguf?sig=%s.gguf" % self.KEY)
        path.write_bytes(b"gguf")
        model = index.load_model(str(path), "temperature=0.6", self.SOURCE)
        self.assertEqual((model["label"], model["file"], model["path"]), ("m", "m.gguf", str(path)))
        # A folder of an earlier version has both names from the whole address.
        self.assertEqual(self.with_an_address("https://example.com/m.gguf")[0], 0)
        place = self.root / "run/index-run.json"
        record = json.loads(place.read_text())
        record["setup"]["model"].update(file=path.name, label="m.gguf-sig-%s" % self.KEY)
        place.write_text(json.dumps(record))
        body, _ = delivery.prepared(self.root / "run", index)
        self.assertFalse(self.holds(body), body["run"])
        self.assertEqual((body["run"]["model"]["label"], body["report"]["setup"]["model"]["label"]), ("m", "m"))
        self.assertFalse(any(map(self.holds, self.again()[1:])))

    def test_an_older_folder_is_sent_without_names_whatever_they_look_like(self):
        """An earlier version took the file's name from the end of the whole address: `?sig=KEY/part.gguf` gave `part.gguf`, and `?sig=a/KEY.gguf` gave `KEY.gguf`. No look at the name tells."""
        url = "https://example.com/m.gguf"
        self.assertEqual(self.with_an_address(url)[0], 0)
        place = self.root / "run/index-run.json"
        begun = json.loads(place.read_text())
        self.assertEqual(begun["setup"][index.NAMED], index.NAMED_BY_PATH)
        for file, label in (("m.gguf?sig=%s", "model"), ("%s", "model"), ("%s.gguf", "%s"), ("part.gguf", "m.gguf-sig-%s")):
            with self.subTest(file):
                record = json.loads(json.dumps(begun))
                del record["setup"][index.NAMED]
                record["setup"]["model"].update(file=file.replace("%s", self.KEY), label=label.replace("%s", self.KEY))
                record["notes"]["ifbench"] = {**record["notes"].get("ifbench", {}), "problem": "could not read %s" % record["setup"]["model"]["file"]}
                place.write_text(json.dumps(record))
                before = {path: path.read_bytes() for path in self.root.rglob("*") if path.is_file()}
                body, shown = delivery.prepared(self.root / "run", index)
                self.assertFalse(self.holds(body) or self.holds(shown), body["run"])
                self.assertEqual((body["run"]["model"]["label"], body["report"]["setup"]["model"]["label"], body["report"]["setup"]["model"]["file"], body["report"]["measured_on"]["model_file"]), ("withheld",) * 4)
                self.assertEqual((body["run"]["model"]["sha256"], body["report"]["measured_on"]["model_sha256"]), (begun["setup"]["model"]["sha256"],) * 2)
                self.assertEqual(body["report_sha256"], lane._digest(body["report"]))
                self.assertEqual({path: path.read_bytes() for path in self.root.rglob("*") if path.is_file()}, before)  # the folder keeps what it had
        # Going on with an older folder makes nothing known of its earlier part.
        older = json.loads(json.dumps(begun))
        del older["setup"][index.NAMED]
        place.write_text(json.dumps(older))
        self.assertEqual(self.with_an_address(url)[0], 0)
        self.assertNotIn(index.NAMED, json.loads(place.read_text())["setup"])
        self.assertEqual(delivery.prepared(self.root / "run", index)[0]["run"]["model"]["label"], "withheld")
        # The names that Runner has itself for a listed file are no part of an address.
        listed = next(iter(index.MODELS.values()))
        older["setup"]["model"].update({key: listed[key] for key in ("label", "file", "sha256")})
        self.assertTrue(index.names_known(older["setup"]))
        for key in ("label", "file", "sha256"):
            self.assertFalse(index.names_known({**older["setup"], "model": {**older["setup"]["model"], key: "another"}}))

    def test_a_folder_that_is_begun_now_keeps_its_names_and_no_report_says_how_they_were_made(self):
        self.assertEqual(self.with_an_address("https://example.com/m.gguf")[0], 0)
        self.assertEqual(self.with_an_address("https://example.com/m.gguf")[0], 0)  # and when it is continued
        body, _ = delivery.prepared(self.root / "run", index)
        self.assertEqual((body["run"]["model"]["label"], body["report"]["measured_on"]["model_file"]), ("model", "m.gguf"))
        self.assertNotIn(index.NAMED, json.dumps(body) + (self.root / "run/index-report.json").read_text())

    def test_deliver_refuses_a_name_that_still_has_a_part_of_an_address(self):
        self.assertEqual(self.with_an_address("https://example.com/m.gguf")[0], 0)
        place = self.root / "run/index-run.json"
        record = json.loads(place.read_text())
        for label in ("m?token=%s", "m#%s"):
            record["setup"]["model"]["label"] = label % self.KEY
            place.write_text(json.dumps(record))
            with self.subTest(label), self.assertRaisesRegex(index.IndexError_, r"^setup\.model\.label of this report") as refused:
                delivery.prepared(self.root / "run", index)
            self.assertFalse(self.holds(str(refused.exception)))
        for label in ("https://user:%s@example.com/m", "user:%s@example.com"):  # left out whole, as a path and an account are
            record["setup"]["model"]["label"] = label % self.KEY
            place.write_text(json.dumps(record))
            self.assertFalse(self.holds(delivery.prepared(self.root / "run", index)[0]))

    def test_an_address_that_is_no_public_locator_is_written_nowhere(self):
        import hashlib
        whole, commit = b"gguf", "c" * 40
        sha = hashlib.sha256(whole).hexdigest()

        def urlopen(request, timeout=None):
            answer = io.BytesIO(whole)
            answer.status, answer.headers = 200, {}
            return answer
        described, plain = self.root / "described.json", lane.run

        def with_a_log(request, folder, *given, **named):  # llama-server writes the path of its model, and the lane keeps that log
            report = plain(request, folder, *given, **named)
            report["identity"]["model"] = {"sha256": request["model"]["sha256"]}
            left_by_the_lane(folder, {**report, "identity_sha256": lane._digest(report["identity"])}, regrade=None)
            (folder / "private").mkdir(exist_ok=True)
            (folder / "private/server.log").write_text("srv    load_model: loading model '%s'\n" % request["model"]["path"])
            return report

        def called(url, output):
            described.write_text(json.dumps({"label": "model", "sampler": {"settings": {"temperature": 0.6, "top_p": 0.95}, "source": self.SOURCE}, "url": url, "sha256": sha, "bytes": len(whole)}))
            out = io.StringIO()
            with redirect_stdout(out), redirect_stderr(out), mock.patch.object(index, "model_file", REAL_MODEL_FILE), mock.patch.object(index, "fetch", REAL_FETCH), mock.patch.object(lane, "run", with_a_log), \
                    mock.patch.object(index.urllib.request, "urlopen", urlopen):
                (self.root / ("files-" + output)).mkdir(exist_ok=True)
                code = index.main(["run", "--model", str(described), "--tier", "quick", "--components", "ifbench", "--output", str(self.root / output), "--files", str(self.root / ("files-" + output))])
            return code, out.getvalue()
        for number, url in enumerate(("https://huggingface.co/org/repo/resolve/%s/m.gguf?download=true&token=SECRET" % commit, "https://bucket.example.com/SECRET/m.gguf?X-Amz-Signature=SECRET#SECRET",
                                      "https://huggingface.co/org/repo/resolve/main/m.gguf", "http://huggingface.co/org/repo/resolve/%s/m.gguf" % commit)):
            code, said = called(url, "run-%d" % number)
            folder = self.root / ("run-%d" % number)
            model = json.loads((folder / "index-report.json").read_text())["setup"]["model"]
            self.assertEqual((model["file"], model["source"]), ("m.gguf", index.NOT_PUBLIC), said)
            everything = [path for place in (folder, self.root / ("files-run-%d" % number)) for path in place.rglob("*")]
            self.assertFalse([path for path in everything if "SECRET" in path.name or path.is_file() and b"SECRET" in path.read_bytes()])
            self.assertFalse([path for path in everything if path.name == index.RECEIPTS])
            self.assertNotIn("SECRET", said)
            body, _ = delivery.prepared(folder, index)  # the whole of what would be sent, wherever in it a name stands
            self.assertNotIn("SECRET", json.dumps(body))
            self.assertEqual((body["report"]["measured_on"]["model_file"], body["report"]["setup"]["model"]["file"]), ("m.gguf", "m.gguf"))
            self.assertNotIn("example.com", "".join(path.read_text(errors="replace") for path in everything if path.is_file()))
        for url in ("https://user:SECRET@huggingface.co/org/repo/resolve/%s/m.gguf" % commit, "https://huggingface.co:SECRET/m.gguf", "SECRET", "file:///SECRET", "https://example.com/a SECRET.gguf"):
            code, said = called(url, "refused")
            self.assertEqual((code, "SECRET" in said, (self.root / "refused").exists()), (2, False, False), said)
        # What an earlier version left in a folder is not repeated either.
        place = self.root / "run-0/index-run.json"
        record = json.loads(place.read_text())
        record["setup"]["model"].update(file="m.gguf?file=m.gguf&token=SECRET", source={"repository": "org/repo", "revision": "main", "provider": "org"})
        place.write_text(json.dumps(record))
        with redirect_stdout(io.StringIO()):
            self.assertEqual(index.main(["report", "--output", str(self.root / "run-0")]), 0)
        for name in ("index-report.json", "index-report.txt", "index-report.html"):
            self.assertNotIn("SECRET", (self.root / "run-0" / name).read_text())
        model = json.loads((self.root / "run-0/index-report.json").read_text())["setup"]["model"]
        self.assertEqual((model["file"], model["source"]), ("m.gguf", index.NOT_PUBLIC))
        body, _ = delivery.prepared(self.root / "run-0", index)
        self.assertNotIn("SECRET", json.dumps(body))
        self.assertEqual(body["report"]["measured_on"]["model_file"], "m.gguf")

    def test_a_download_writes_over_no_other_file_and_continues_only_its_own(self):
        import hashlib
        whole, folder, asked = b"the file that is wanted", self.root / "files", []
        sha, size = hashlib.sha256(whole).hexdigest(), len(whole)
        folder.mkdir(exist_ok=True)

        def urlopen(request, timeout=None):
            asked.append(request.headers.get("Range"))
            answer = io.BytesIO(whole)
            answer.status, answer.headers = 200, {"Content-Length": str(size)}
            if asked[-1]:
                have = int(asked[-1][6:-1])
                answer.seek(have)
                answer.status, answer.headers = 206, {"Content-Range": "bytes %d-%d/%d" % (have, size - 1, size)}
            return answer

        def get(name="m.gguf"):
            with mock.patch.object(index.urllib.request, "urlopen", urlopen), mock.patch.object(index.time, "sleep"):
                path = index.fetched("https://huggingface.co/ORG/M/resolve/main/m.gguf", folder / name, sha, size, lambda line: None)
            self.assertEqual(path.read_bytes(), whole)
            return path.name
        others = {"m.gguf": b"somebody's own", "m-%s.gguf" % sha[:12]: b"x" * size, "m.gguf.partial": b"another download", "m.gguf.%s.partial" % ("0" * 12): b"a third one"}
        for name, data in others.items():
            (folder / name).write_bytes(data)
        (folder / ("m-%s-2.gguf" % sha[:12])).symlink_to(folder / "nowhere")  # a name is taken also by a link to nothing
        third = "m-%s-3.gguf" % sha[:12]
        # What was begun of this very file is continued, whichever name it gets. Nothing else that lies there is touched, read as a part or removed.
        (folder / ("m-%s.gguf.partial" % sha[:12])).write_bytes(whole[:5])
        self.assertEqual((get(), asked), (third, ["bytes=5-"]))
        self.assertEqual({name: (folder / name).read_bytes() for name in others}, others)
        self.assertEqual(sorted(path.name for path in folder.iterdir()), sorted([*others, "m-%s-2.gguf" % sha[:12], third]))
        self.assertEqual((get(), len(asked)), (third, 1))  # it is there now, and nothing is fetched
        # A file of another program that appears under the name while it is fetched is left alone too.
        (folder / third).unlink()
        real = index.pinned_files.is_this_file

        def late(path, *args):
            if path.name.endswith(".partial"):
                (folder / third).write_bytes(b"just now")
            return real(path, *args)
        for no_links in (False, True):
            with self.subTest(no_links=no_links), mock.patch.object(index.pinned_files, "is_this_file", late), self.assertRaisesRegex(index.IndexError_, "another program wrote %s" % third), \
                    mock.patch.object(index.os, "link", side_effect=OSError(errno.ENOTSUP, "no hard links here")) if no_links else nullcontext():
                get()
            self.assertEqual((folder / third).read_bytes(), b"just now")
            (folder / third).unlink()
        with mock.patch.object(index.os, "link", side_effect=OSError(errno.ENOTSUP, "no hard links here")):
            self.assertEqual(get(), third)  # and on a disk without them
        # With every name taken it says so, and fetches nothing.
        (folder / third).write_bytes(b"other")
        for number in range(4, index.pinned_files.MOST_NAMES):
            (folder / ("m-%s-%d.gguf" % (sha[:12], number))).write_bytes(b"other")
        asked.clear()
        with self.assertRaisesRegex(index.IndexError_, "m.gguf has no free name"):
            get()
        with self.assertRaisesRegex(index.IndexError_, "there is another file named m.gguf where it should go"):
            index.fetch("https://huggingface.co/ORG/M/resolve/main/m.gguf", folder / "m.gguf", sha, size, lambda line: None)
        self.assertEqual((asked, (folder / "m.gguf").read_bytes()), ([], b"somebody's own"))

    def test_the_text_and_the_page_of_a_report_are_put_in_place_whole_or_not_at_all(self):
        self.assertEqual(self.call()[0], 0)
        text = self.root / "run/index-report.txt"
        before = text.read_text()
        with mock.patch.object(index.os, "replace", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):  # stopped while it writes
            index.write_text_whole(text, "half of a new report")
        self.assertEqual((text.read_text(), sorted(path.name for path in (self.root / "run").iterdir() if path.name.endswith(".tmp"))), (before, []))
        written = []
        with mock.patch.object(index, "write_text_whole", lambda path, words: written.append(path.name)), redirect_stdout(io.StringIO()):
            index.report(__import__("argparse").Namespace(output=str(self.root / "run")))
        self.assertEqual(written, ["index-report.txt", "index-report.html"])

    def test_a_component_that_could_not_be_prepared_is_named_and_the_rest_runs(self):
        self.unprepared = {"bbeh_mini": "could not be prepared: no network"}
        code, said = self.call()
        self.assertEqual((code, self.asked), (2, [("ifbench", False), ("mmlu_pro", False)]))
        self.assertIn("PARTIAL: missing bbeh_mini", said)
        self.assertIn("refused: could not be prepared: no network", said)


def scicode_report(panel, share=0.5, limit=16384):
    """A finished SciCode run as the lane writes it: in every problem, this share of the steps passed, counted from the first."""
    pinned, items = lane.load_panel(panel), []
    for problem, steps in zip(pinned["item_ids"], pinned["steps"]):
        passed = round(share * steps)
        rows = [{"item_id": "%s.%d" % (problem, number + 1), "status": "graded", "output_tokens": 900, "hit_token_cap": False, "inline_think_tag": False,
                 "scores": {"passed": float(number < passed)}} for number in range(steps)]
        items.append({"item_id": problem, "status": "graded", "steps": rows, "scores": {"subproblems": passed, "main_problem": float(passed == steps)}})
    done, total = sum(item["scores"]["subproblems"] for item in items), sum(pinned["steps"])
    return {"state": "complete", "identity": {"panel_id": panel, "model": {"sha256": "2" * 64}, "limits": {"output_tokens_per_item": limit}}, "thinking": {"verdict": "thinking_observed"},
            "attempts": [{"outcome": "finished", "wall_seconds": 600.0}], "items": items,
            "summary": {"output_tokens": total * 900, "items_with_reasoning": len(items), "scores": {
                "subproblems": {"passed": done, "steps": total, "rate": done / total, "interval_95_by_problem": None},
                "main_problem": {"passed": sum(item["scores"]["main_problem"] for item in items), "rate": 0.0}}}}


def report_of(component, panel, share=0.5, limit=None, state="complete", outcome="finished", where="runs_in_a_sandbox", kind="macos_sandbox_exec", programs=None):
    """A run of one component of the index as the lane writes it, with this share of its questions right. No model, no harness."""
    spec = index.COMPONENTS[component]
    if spec.get("agent"):  # Terminal-Bench: this share of the sample's tasks passed their own tests, each graded once in its container
        names, benchmark = [task["name"] for task in index.agent_tasks_of(component, panel)], index.agent_benchmark(component)
        return {"state": state, "stopped_by": None, "wall_seconds": 7200.0, "benchmark": benchmark, "identity": {"request": {
            "limits": {"output_tokens_per_reply": limit or spec["reply"]}, "tasks": panel[len(index.agent_prefix(component)):], **({} if benchmark == "terminal-bench-2.1" else {"benchmark": benchmark})}},
                "trials": [{"task": name, "trial": 0, "status": "graded", "passed": number < round(share * len(names)), "ending": "finished", "output_tokens": 40000} for number, name in enumerate(names)],
                "summary": {"scheduled": len(names), "output_tokens": 40000 * len(names), "out_of_time": 0, "turns": 20 * len(names)}}
    count = len(lane.load_panel(panel)["item_ids"])
    if spec.get("clustered"):
        return scicode_report(panel, share, limit or spec["reply"])
    report = lane_report(panel, spec["metric"], round(share * count), [500] * (count if state == "complete" else count // 3), limit or spec["reply"], state=state)
    report["attempts"] = [{"outcome": outcome, "wall_seconds": 100.0}]
    if spec.get("continuous") and state == "complete":  # MRCR: a match from 0 to 1 for each reply, half of them above the share and half below
        values = [share + 0.25, share - 0.25] * (count // 2)
        for item, value in zip(report["items"], values):
            item["scores"] = {spec["metric"]: value}
        report["summary"]["scores"] = {spec["metric"]: {"mean": sum(values) / count}}
    for name in spec.get("also_reported", ()) if state == "complete" else ():  # AutomationBench: every task's share of checks, whole where it passed and half where not
        for item in report["items"]:
            item["scores"][name] = 1.0 if item["scores"][spec["metric"]] else 0.5
        report["summary"]["scores"][name] = {"mean": sum(item["scores"][name] for item in report["items"]) / count}
    if spec.get("model_code"):  # LiveCodeBench: where the programs ran is in the run's identity, and how they ended in its summary
        report["identity"].update({"model_code": where, "harness": {"sandbox": {"kind": kind}}} if where else {})
        report.update(index.lcb.integrity(report["identity"]))
        report["summary"].update(programs or {"no_code_found": 0, "programs_out_of_time": 0, "programs_without_result": 0})
    return report


class MadeUpRuns(unittest.TestCase):
    """What the classes below share: a stand-in machine with a sandbox, Docker and memory, and run folders made up for any definition."""

    SHARES = {"gpqa_diamond": 0.6, "ifbench": 0.5, "mrcr": 0.5, "livecodebench": 0.4, "tau2_retail": 0.5, "mmlu_pro": 0.75, "bbeh_mini": 0.2, "scicode": 0.5}
    CUSTOMER = {"label": "spark-x2.6-4b-q4_k_m", "sha256": "3" * 64, "context_tokens": 16384, "threads": 4}

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "files").mkdir()  # the folder that a line names with --files has to be there
        self.no_sandbox, self.docker, self.memory = None, True, 64.0
        for target, name, value in ((index, "sandbox_problem", lambda cache: self.no_sandbox), (index, "docker_ready", lambda: self.docker),
                                    (index, "memory_gb", lambda: self.memory), (index.sandbox, "kind", lambda: index.sandbox.MACOS)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def setup_of(self, tier, components=None, label="m", **more):
        panels = {name: panel for name, panel in index.TIERS[tier].items() if components is None or name in components}
        return {"tier": tier, "panels": panels, "protocol": "reference_v1", "seed": 1, "slots": 4, "cards": "0", "runtime": "llama", "commit": "abc",
                "definition": {"index": index.INDEX, "sha256": index.DEFINITION["sha256"]},
                "reply_limits": {name: index.COMPONENTS[name]["reply"] for name in panels}, "model": {"label": label, "sha256": "2" * 64},
                "machine": {"gpus": [{"name": "RTX 4090"}], "system": "Linux"},
                **({"customer": self.CUSTOMER} if any(index.COMPONENTS[name].get("needs_customer") for name in more.get("panels", panels)) else {}), **more}

    def made(self, name, tier, components=None, shares=None, notes=None, reports=None, **more):
        """A run folder of this tier as `run` leaves it, every component finished with its share right. Returns the folder and its report."""
        folder, setup = self.root / name, self.setup_of(tier, components, label=more.pop("label", name), **more)
        for component, panel in setup["panels"].items():
            report = (reports or {}).get(component) or report_of(component, panel, {**self.SHARES, **(shares or {})}.get(component, 0.5))
            if not index.COMPONENTS[component].get("agent"):
                report["identity"]["model"] = {"sha256": setup["model"]["sha256"]}
                if setup["slots"] > 1 and not index.COMPONENTS[component].get("one_at_a_time"):
                    report["identity"].setdefault("concurrency", setup["slots"])
            (folder / "runs" / component).mkdir(parents=True)
            left_by_the_lane(folder / "runs" / component, report)
        (folder / "index-run.json").write_text(json.dumps({"version": index.VERSION, "setup": setup, "notes": notes or {}}))
        return folder, index.write_report(folder, setup, notes or {})

    def said(self, *words):
        from contextlib import redirect_stderr
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            code = index.main([str(word) for word in words])
        return code, out.getvalue()


class CandidateFiveReportTests(WithCandidateFive, MadeUpRuns):
    """What candidate.5 brought: tiers that ask other sets, benchmarks that are only shown, and programs that need a sandbox."""

    def test_a_request_for_every_panel_is_one_the_lane_accepts(self):
        model = index.MODELS["spark-x2.6-4b"]
        for tier, panels in index.TIERS.items():
            for component, panel in panels.items():
                request = index.request_for(component, panel, model, FOUND, "cuda", 4, 1, index.COMPONENTS[component]["reply"], 12)
                checked, pinned = lane.validate_request(request), lane.load_panel(panel)
                self.assertEqual(checked["protocol"], "reference_v1")
                self.assertEqual("concurrency" in request, not index.COMPONENTS[component].get("one_at_a_time"), component)
                # Where the model's programs may run is said for LiveCodeBench and for nothing else: the lane refuses it elsewhere, and refuses LiveCodeBench without it.
                self.assertEqual(request.get("model_code"), "runs_in_a_sandbox" if component == "livecodebench" else None, component)
                self.assertIsNone(index.lcb.request_problem(checked, pinned), component)
                self.assertEqual("customer" in request, component == "tau2_retail")
        # LiveCodeBench: a context for the longest question and a whole reply, with room for another tokenizer.
        for panel in (index.TIERS[tier]["livecodebench"] for tier in index.TIERS):
            request = index.request_for("livecodebench", panel, model, FOUND, "metal", 1, 1, 16384, 12)
            self.assertIsNone(index.lcb.room_problem(lane.load_panel(panel), 16384, request["server"]["context_tokens"]))
            self.assertGreaterEqual(request["server"]["context_tokens"], 16384 + int(1.2 * max(lane.load_panel(panel)["prompt_tokens"])))
            self.assertIn("is graded by running code that the model wrote", index.lcb.request_problem({key: value for key, value in request.items() if key != "model_code"}, lane.load_panel(panel)))
        # tau2 retail: the agent's context is 49,152 tokens, above the 32,768 that the panels need, and the customer is as before.
        request = lane.validate_request(index.request_for("tau2_retail", "tau2-retail-12-v1", model, FOUND, "cuda", 4, 1, 8192, 12))
        self.assertEqual((request["server"]["context_tokens"], lane.load_panel("tau2-retail-12-v1")["min_context_tokens"]), (49152, 32768))
        self.assertEqual(request["customer"], {"label": "spark-x2.6-4b-q4_k_m", "path": "/c.gguf", "sha256": "3" * 64, "context_tokens": 16384, "threads": 4})
        self.assertIsNone(tau2.request_problem(request, lane.load_panel("tau2-retail-12-v1")))
        # GPQA Diamond: the reply and room for the question, for each of the questions asked at once.
        self.assertEqual(index.request_for("gpqa_diamond", "gpqa-diamond-50-v1", model, FOUND, "cuda", 4, 1, 16384, 12)["server"]["context_tokens"], 16384 + index.PROMPT_ROOM)

    def test_plan_says_what_each_tier_asks_what_it_leaves_out_and_what_is_a_guess(self):
        code, quick = self.said("plan", "--model", "minicpm5-15b-a2.5b", "--tier", "quick")
        self.assertEqual(code, 0)
        for words in ("GPQA Diamond       gpqa-diamond-50-v1                     50           16,384 300,000  (a guess)\n",
                      "LiveCodeBench v6   livecodebench-v6-30-v1                 30           16,384 240,000  (a guess)\n",
                      "IFBench            ifbench-30-v1                          30           16,384 330,000  (a guess)\n", "tau2 retail        tau2-retail-12-v1                      12            8,192 120,000\n",
                      "tokens in all by these figures, a rough guess: whole quick runs of thinking models wrote 0.3 to 2.1 times it, and a standard run of a 30B model 2.8 times.\n",
                      "The quick tier does not ask MRCR, which the index counts: its index is an estimate and says so.",
                      "LiveCodeBench v6 is graded by running the programs that the model writes, one problem at a time, in a sandbox and nowhere else: here macOS's own sandbox.",
                      "Testing them is not in the tables above: about 4 minutes, by a guess from stand-in answers on another machine.",
                      "Benchmark data that is fetched once, on first use: GPQA Diamond (2 MB), LiveCodeBench v6 (124 MB).\n"):
            self.assertIn(words, quick)
        for words in ("mrcr", "MMLU-Pro", "BBEH", "SciCode", "BFCL", "is a diagnostic"):
            self.assertNotIn(words, quick.split(MOST)[0] + quick.split(AFTER_MOST)[1])  # the table of what every tier can write names every tier's benchmarks
        code, standard = self.said("plan", "--model", "minicpm5-15b-a2.5b", "--tier", "standard")
        self.assertIn("MRCR               mrcr-8needle-32k-48-v1                 48            8,192 288,000\n", standard)
        self.assertNotIn("does not ask", standard)
        self.assertIn("fetched once, on first use: GPQA Diamond (2 MB), LiveCodeBench v6 (124 MB), MRCR (192 MB).", standard)
        code, full = self.said("plan", "--model", "minicpm5-15b-a2.5b", "--tier", "full")
        for words in ("MMLU-Pro           mmlu-pro-compare-200-v1               200            8,192 600,000\n", "BBEH mini          bbeh-mini-115-v1                      115           16,384 1,610,000\n",
                      "SciCode            scicode-20-v1                          83           16,384 539,500\n", "MMLU-Pro is a diagnostic: shown beside the index, never counted.",
                      "BBEH mini is a diagnostic: shown beside the index, never counted.", "SciCode is a diagnostic: shown beside the index, never counted."):
            self.assertIn(words, full)
        # What counts is asked first, and what is only shown after it.
        self.assertEqual([line[:16].strip() for line in full.split("\ncomponent ")[1].splitlines()[1:9]], ["GPQA Diamond", "IFBench", "LiveCodeBench v6", "MRCR", "tau2 retail", "MMLU-Pro", "SciCode", "BBEH mini"])
        # Without Docker the full tier loses SciCode, which the index does not need. Coding is still measured.
        self.docker = False
        code, text = self.said("plan", "--model", "minicpm5-15b-a2.5b", "--tier", "full")
        self.assertEqual(code, 0)
        self.assertIn("Docker is not running here, so SciCode is left out. It is only shown beside the index, which does not need it\n", text)
        self.assertNotIn("coding is not measured", text)
        self.docker = True
        # A tier's own set is all that --components can name. BFCL single-turn runs with its own option, on its panel of 40.
        code, text = self.said("plan", "--model", "minicpm5-15b-a2.5b", "--tier", "quick", "--components", "ifbench,mrcr")
        self.assertEqual((code, text.strip().splitlines()[-1]), (2, "capability index: unknown component: mrcr. There are: gpqa_diamond, ifbench, livecodebench, tau2_retail"))
        self.assertEqual(self.said("plan", "--model", "minicpm5-15b-a2.5b", "--components", "bfcl_single")[0], 2)
        self.assertEqual(self.said("plan", "--model", "minicpm5-15b-a2.5b", "--bfcl-single-turn", "--components", "ifbench")[0], 2)
        code, text = self.said("plan", "--model", "minicpm5-15b-a2.5b", "--bfcl-single-turn", "--tool-use-diagnostic")
        self.assertEqual(code, 0)
        self.assertIn("BFCL single-turn   bfcl-single-turn-40-v1                 40            8,192 32,000\n", text)
        self.assertIn("BFCL multi-turn    bfcl-multi-turn-40-v1                  40            8,192 600,000\n", text)
        self.assertIn("BFCL single-turn is a diagnostic: shown beside the index, never counted.", text)

    def test_the_quick_tier_asks_the_anchors_and_its_index_is_an_estimate_that_says_why(self):
        folder, summary = self.made("quick", "quick")
        found = summary["index"]
        self.assertEqual([one["component"] for one in summary["components"]], ["gpqa_diamond", "ifbench", "livecodebench", "tau2_retail"])
        self.assertTrue(all(one["counted"] for one in summary["components"]))
        # One counted benchmark for each category: 60, 50, 40 and 50.
        self.assertEqual({name: one["value"] for name, one in found["categories"].items()},
                         {"reasoning_and_knowledge": 60.0, "context_and_instructions": 50.0, "coding": 40.0, "tool_use": 50.0})
        self.assertEqual((found["value"], found["categories_measured"]), (50.0, 4))
        # Everything the tier asks is counted, so the run is complete. The index still lacks MRCR, like any index that lacks a counted
        # benchmark: it is an estimate, carries the asterisk and says why in plain words. There is one kind of index, not two.
        self.assertEqual((found["complete"], found["estimated"], found["not_measured"], found["holds"], found["tier_leaves_out"], found["tier_also_has"], found["components_missing"]),
                         (True, True, ["MRCR (not part of the quick tier)"], "all counted components of this tier", ["MRCR"], [], []))
        text, page = (folder / "index-report.txt").read_text(), (folder / "index-report.html").read_text()
        self.assertIn("InferGrade capability index, experimental candidate (capability-index-v1.0-candidate.5)", text)
        self.assertIn("INDEX     50.0*  (95%% interval %.1f to %.1f)   122 questions · all counted components of this tier\n" % tuple(found["interval"]), text)
        # With the number, one short line of what it lacks. The reasons are further down, in full.
        self.assertIn("          * Estimated: MRCR was not measured\n", text)
        self.assertEqual((found["questions"], [one["caveat"] for one in found["says_first"]], found["says_below"]), (122, ["estimated"], []))
        self.assertEqual(text.splitlines()[0], "InferGrade capability index, experimental candidate (capability-index-v1.0-candidate.5): measured on this model file, on this machine")
        self.assertIn("  The index        * Estimated from what was measured. Not measured: MRCR (not part of the quick tier)\n", text)
        self.assertIn("          Mean of 4 of the index's 4 categories, each the mean of its components:\n", text)
        self.assertIn("            Reasoning and knowledge     60.0   from GPQA Diamond\n", text)
        self.assertIn("            Context and instructions    50.0   from IFBench   (not in this run: MRCR)\n", text)
        self.assertIn("            Coding                      40.0   from LiveCodeBench v6   (not in this run: Terminal-Bench)\n", text)
        self.assertNotIn("PARTIAL", text)
        # "Capability index" and nothing more: the asterisk's line says that it is an estimate, and "verified" is said lower down.
        self.assertIn('<p class="ci-label">Capability index</p><p class="ci-value" title="50.0*, 95% interval ', page)
        self.assertIn('">50*</p>', page)
        self.assertNotIn("Index, estimated", page)
        # The headline is a whole number with a whole interval, because the interval is many points wide. The decimal is one hover away, and in the table's own row for the index.
        self.assertIn('<p class="ci-of">likely %d to %d · 122 questions</p>' % tuple(int(end + 0.5) for end in summary["index"]["interval"]), page)
        self.assertIn('<tr class="total"><td>Capability index</td><td>50.0*</td><td>%.1f to %.1f</td><td>122</td>' % tuple(summary["index"]["interval"]), page)
        self.assertIn("<td>60.0%</td>", page)  # every row of the table keeps its decimal
        shown = index.capability_index_html._headline({"value": 58.5, "interval": [49.5, 66.1], "estimated": True, "questions": 122}, [])
        self.assertIn('title="58.5*, 95% interval 49.5 to 66.1">59*</p><p class="ci-of">likely 50 to 66 · 122 questions</p>', shown)  # halves go up, as a reader rounds
        self.assertNotIn("58.5*<", shown)
        self.assertIn('<p class="ci-label">Capability index, partial</p>', index.capability_index_html._headline({"value": 40.0, "interval": [30.0, 50.0]}, []))
        # The first line says what was measured, where and when, and nothing else. Seed, sampler, customer model and versions are in the closed Setup.
        lede = page.split('<p class="lede">')[1].split("</p>")[0]
        self.assertRegex(lede, r"^Measured on this model file, on this machine: [^·]+ · \d{1,2} [A-Z][a-z]{2} \d{4} · quick tier$")
        for word in ("seed", "sampler", "customer", "written", "T", "Z"):
            self.assertNotIn(word, lede.split(" · ", 1)[1])
        # Closed until asked for, with no script: what to read before using a score, the reply-limit curves, every figure, and the setup.
        self.assertEqual(__import__("re").findall(r'<details class="card"><summary><h2>([^<]+)</h2>', page),
                         ["Shape by category", "Read before using a score", "Would a smaller reply limit have changed the score?", "All figures", "Setup", "How to read this"])
        self.assertNotIn("<details open", page)
        for inside in ("<h3>The index</h3>", "<h3>GPQA Diamond</h3>", "<th>Median tokens</th>", "<tr><th>Seed</th>", '<div class="ci-radar">'):
            self.assertGreater(page.index(inside), page.index('<details class="card">'))
        self.assertLess(page.index('class="ci-value"'), page.index('<details class="card">'))
        self.assertIn(index.capability_index_html.STYLE, page)
        self.assertIn('<p class="note said">* Estimated: MRCR was not measured.</p>', page)  # the asterisk's one line
        self.assertIn("<li>* Estimated from what was measured. Not measured: MRCR (not part of the quick tier).</li>", page)
        # Nothing else is open under the number: no paragraph on how the index is a mean, on what an interval covers or on what the run uploads.
        card = page.split('<section class="card">')[1].split("</section>")[0]
        self.assertEqual(card.count('<p class="note'), 1)
        for gone in ("The index is the mean", "An interval", "Scores belong", "uploads nothing", "The line across", "Never answered"):
            self.assertNotIn(gone, page.split("</style>")[1].split('<details class="card">')[0])
        # How the page is made and read is one closed list at the end, each item short.
        how = page.split("<summary><h2>How to read this</h2></summary>")[1].split("</details>")[0]
        items = __import__("re").findall(r"<li>(.*?)</li>", how)
        self.assertTrue(4 <= len(items) <= 8 and max(len(item.split()) for item in items) <= 25, items)
        self.assertIn("The index is the mean of its measured categories.", how)
        # Every note in a closed section is a list item of its own, and none runs past about 25 words.
        for item in __import__("re").findall(r"<li>(.*?)</li>", page):
            self.assertLessEqual(len(item.split()), 30, item)
        self.assertNotIn("partial", page)
        # One block: the number, and beside it the four categories in the index's order, each with its benchmark, its questions in words and its interval.
        # Each floor says in the definition's words what scores it.
        block = page.split('<div class="block">')[1].split('<div class="ci-row ci-axis-row">')[0]
        self.assertEqual(__import__("re").findall(r'<div class="ci-name"><b>([^<]+)</b><span class="meta">([^<]+)</span></div>.*?<div class="ci-figure"><b>([^<]+)</b><span class="meta">([^<]+)</span>', block),
                         [("Reasoning and knowledge", "GPQA Diamond · 50 questions", "60.0%", "46.2% to 72.4%"), ("Context and instructions", "IFBench · 30 questions", "50.0%", "33.2% to 66.8%"),
                          ("Coding", "LiveCodeBench v6 · 30 questions", "40.0%", "24.6% to 57.7%"), ("Tool use", "tau2 retail · 12 conversations", "50.0%", "25.4% to 74.6%")])
        self.assertLess(block.index('class="ci-value"'), block.index('<div class="rows">'))
        for gone in ("gpqa-diamond-50-v1 ·", '<div class="ci-radar">', "Component scores", "ci-tiles"):  # no tiles, no spider chart and no second list of the same four numbers
            self.assertNotIn(gone, page.split("</style>")[1].split('<details class="card">')[0])
        self.assertIn("<li>The dashed tick is the floor, the score without the skill. GPQA Diamond: guessing.</li>", page)
        # The file for programs says the same, under the format's new name.
        saved = json.loads((folder / "index-report.json").read_text())
        self.assertEqual((saved["version"], saved["index"]["index"], saved["index"]["estimated"], saved["index"]["not_measured"], saved["index"]["tier_leaves_out"]),
                         ("infergrade.capability_index_run.candidate_8", CANDIDATE_5, True, ["MRCR (not part of the quick tier)"], ["MRCR"]))
        self.assertEqual({one["component"]: one["floor_is"] for one in saved["components"]},
                         {"gpqa_diamond": "guessing", "ifbench": "guessing", "livecodebench": "guessing", "tau2_retail": "doing nothing at all"})
        # A quick run that also lost a benchmark to its machine names both, each with its own reason.
        _, fewer = self.made("no-memory", "quick", components=("gpqa_diamond", "ifbench", "livecodebench"), left_out={"tau2_retail": "no room for the customer model: too little memory"})
        self.assertEqual(fewer["index"]["not_measured"], ["MRCR (not part of the quick tier)", "Tool use (no room for the customer model: too little memory)"])
        self.assertEqual(fewer["index"]["holds"], "3 of the tier's 4 counted components. Not in this run: tau2 retail")
        # Scores are said to differ from published ones in the words of the benchmarks that this run asked, and of no other.
        self.assertIn("Not comparable with published numbers:\n  GPQA Diamond is asked once for each question, where a published score can be the average of several askings;\n"
                      "  IFBench's authors run at temperature 0;\n  model cards do not say which LiveCodeBench problems they asked, and seven problems are left out here;\n"
                      "  published tau2 numbers have a strong API model as the customer and grade several tries of each task.\n", text)
        self.assertNotIn("Inspect's MMLU-Pro", text)
        self.assertNotIn("or for MRCR", text)  # nor is a benchmark named in a heading that this run did not ask

    def test_the_standard_and_full_tiers_hold_every_counted_benchmark_and_have_no_asterisk(self):
        for tier in ("standard", "full"):
            folder, summary = self.made(tier, tier)
            found, text, page = summary["index"], (folder / "index-report.txt").read_text(), (folder / "index-report.html").read_text()
            self.assertEqual(found["components_counted"], ["gpqa_diamond", "ifbench", "mrcr", "livecodebench", "tau2_retail"], tier)
            # Reasoning 60, context the mean of IFBench's 50 and MRCR's 50, coding 40, tool use 50.
            self.assertEqual((found["value"], found["complete"], found["estimated"], found["not_measured"], found["tier_leaves_out"], found["holds"]),
                             (50.0, True, False, [], [], "all counted components of this tier"), tier)
            self.assertIn("INDEX     50.0   (95% interval", text)
            self.assertNotIn("Estimated", text + page)
            self.assertIn("            Context and instructions    50.0   from IFBench, MRCR\n", text)
            self.assertIn('<p class="ci-label">Capability index</p><p class="ci-value" title="50.0, 95% interval ', page)
        # Only the full tier asks what is shown and never counted. Its index is the same number from the same counted five.
        self.assertEqual(found["diagnostics"], ["mmlu_pro", "bbeh_mini", "scicode"])
        shown = {one["component"]: one for one in summary["components"] if one["diagnostic"]}
        self.assertEqual({name: (one["counted"], round(100 * one["score"], 1)) for name, one in shown.items()},
                         {"mmlu_pro": (False, 75.0), "bbeh_mini": (False, 20.0), "scicode": (False, round(100 * shown["scicode"]["score"], 1))})
        self.assertEqual(found["beside"], ["Shown beside the index and never counted: MMLU-Pro 75.0%%, BBEH mini 20.0%%, SciCode %.1f%%" % (100 * shown["scicode"]["score"])])
        self.assertIn("MMLU-Pro         a diagnostic, shown and never counted: it no longer tells the larger open models apart", text)
        self.assertIn("            Reasoning and knowledge     60.1   from GPQA Diamond\n", text)  # 119 of 198, and no share of what is shown beside it
        self.assertIn("(right answers, or for MRCR the sum of its scores):", text)
        self.assertRegex(text, r"MMLU-Pro +100% +75\.0% .* mmlu-pro-compare-200-v1 ")
        self.assertIn("diagnostic, not counted", text)
        self.assertIn('<b>MMLU-Pro</b><span class="meta">200 questions · diagnostic, not counted</span>', page)
        self.assertIn("  Inspect's MMLU-Pro uses no worked examples and another answer reader than the benchmark's authors.\n", text)

    def test_a_shown_benchmark_that_fails_or_is_absent_never_moves_the_index_or_makes_it_an_estimate(self):
        whole = self.made("whole", "full")[1]["index"]
        # MMLU-Pro broke off, BBEH mini could not be prepared, and SciCode was left out on a machine without Docker.
        notes = {"mmlu_pro": {"outcome": "wall_time_limit", "regrade": None, "problem": None}, "bbeh_mini": {"outcome": None, "regrade": None, "problem": "could not be prepared: no network"}}
        broken = report_of("mmlu_pro", index.TIERS["full"]["mmlu_pro"], 0.75, state="incomplete", outcome="wall_time_limit")
        folder, summary = self.made("broken", "full", components=[name for name in index.TIERS["full"] if name != "scicode"], notes=notes, reports={"mmlu_pro": broken},
                                    left_out={"scicode": "Docker is not running here"})
        (folder / "runs/bbeh_mini/report.json").unlink()
        summary = index.write_report(folder, json.loads((folder / "index-run.json").read_text())["setup"], notes)
        found = summary["index"]
        self.assertEqual((found["value"], found["interval"], found["components_counted"]), (whole["value"], whole["interval"], whole["components_counted"]))
        self.assertEqual((found["complete"], found["estimated"], found["not_measured"], found["components_missing"], found["holds"]),
                         (True, False, [], [], "all counted components of this tier"))
        self.assertEqual(found["diagnostics_unfinished"], ["MMLU-Pro (wall_time_limit)", "BBEH mini (could not be prepared: no network)"])
        self.assertEqual(found["beside"], ["A diagnostic did not finish: MMLU-Pro (wall_time_limit), BBEH mini (could not be prepared: no network)",
                                           "A diagnostic of this tier is not in this run: SciCode"])
        text = (folder / "index-report.txt").read_text()
        self.assertIn("INDEX     50.0   (95% interval", text)
        for words in ("PARTIAL", "Estimated", "50.0*"):
            self.assertNotIn(words, text)
        # A shown benchmark whose regrade gave other grades, or with thinking text in its answers, changes nothing either.
        other = self.made("regrade", "full")[0]
        regraded(other / "runs/bbeh_mini", identical=False)
        again = index.write_report(other, json.loads((other / "index-run.json").read_text())["setup"], {})["index"]
        self.assertEqual((again["value"], again["complete"], again["estimated"]), (whole["value"], True, False))

    def test_programs_are_tested_in_a_sandbox_and_the_report_says_which_and_how_they_ended(self):
        panel = index.TIERS["quick"]["livecodebench"]
        report = report_of("livecodebench", panel, 0.4, kind="linux_confine", programs={"no_code_found": 2, "programs_out_of_time": 3, "programs_without_result": 1})
        folder, summary = self.made("coded", "quick", components=("livecodebench",), reports={"livecodebench": report})
        one = summary["components"][0]
        self.assertEqual((one["score"], one["passed"], one["questions"], one["counted"], one["model_code"], one["sandbox"]), (0.4, 12, 30, True, "runs_in_a_sandbox", "linux_confine"))
        self.assertEqual(one["programs"], {"no_code_found": 2, "programs_out_of_time": 3, "programs_without_result": 1})
        self.assertEqual(one["interval"], index.wilson(12, 30))
        self.assertEqual(one["remarks"], [
            "The benchmark's own test runner executes a program inside the process that holds the expected outputs and records the result, so a program could in principle pass its "
            "problem without solving it. The grades have not been checked by an independent regrade: do not rest a decision on them alone",
            "programs tested in Linux's own sandbox. Compare only with runs that used the same kind of sandbox",
            "2 replies held no program and fail",
            "3 programs hit the time limit of the tests, which depends on this machine's speed",
            "1 failed programs left no result: the process crashed, was killed or could not be started"])
        self.assertEqual(summary["index"]["categories"], {"coding": {"value": 40.0, "components": ["livecodebench"]}})
        self.assertIn("  LiveCodeBench v6 1024: 12", (folder / "index-report.txt").read_text())  # a reply-limit line like any single reply's
        # A cut-off reply fails here, and many of them are said as for any benchmark.
        cut = report_of("livecodebench", panel, 0.4)
        for item in cut["items"][20:]:
            item.update(output_tokens=16384, hit_token_cap=True)
        (folder / "runs/livecodebench/report.json").write_text(json.dumps(cut))
        again = index.component_result("livecodebench", panel, folder / "runs" / "livecodebench", {})
        self.assertIn("10 of 30 replies cut off at 16,384 tokens, so the limit may decide this score; 12 of the 20 that ended passed", again["remarks"])
        # A saved run whose programs ran on the open machine, or that does not say where, is not counted: the index never asks for that.
        for where in ("runs_on_this_machine", None):
            (folder / "runs/livecodebench/report.json").write_text(json.dumps(report_of("livecodebench", panel, 0.4, where=where)))
            refused = index.component_result("livecodebench", panel, folder / "runs" / "livecodebench", {})
            self.assertEqual((refused["score"], refused["counted"], refused["problem"]),
                             (None, False, "its saved run did not test the model's programs in a sandbox, and the index counts no other"), where)
        # GPQA Diamond at its floor says what the floor is: four answers to choose from.
        (folder / "runs/gpqa_diamond").mkdir()
        (folder / "runs/gpqa_diamond/report.json").write_text(json.dumps(report_of("gpqa_diamond", "gpqa-diamond-50-v1", 0.3)))
        low = index.component_result("gpqa_diamond", "gpqa-diamond-50-v1", folder / "runs" / "gpqa_diamond", {})
        self.assertEqual((low["floor"], low["floor_is"], low["remarks"][-1]), (0.25, "guessing", "not clearly above guessing, which scores 25.0%"))

    def test_a_machine_without_a_sandbox_is_told_in_the_lanes_words_what_its_owner_can_do(self):
        mock.patch.stopall()  # the real `sandbox_problem`, with the lane's own parts replaced one by one
        sandbox, cache = index.sandbox, self.root / "cache"
        refused = "namespaces for ordinary users are switched off"
        not_built = ("LiveCodeBench's sandbox is a container here, and it is not prepared; run `infergrade public-benchmark prepare --harness evalscope --livecodebench`. "
                     "That needs Docker. This machine refused its own sandbox (%s). %s" % (refused, sandbox.OWN_WAY))

        def machine(kind, docker, verified=None):
            return (mock.patch.object(sandbox, "kind", side_effect=kind if isinstance(kind, Exception) else lambda: kind), mock.patch.object(index, "docker_ready", return_value=docker),
                    mock.patch.object(sandbox, "verified", side_effect=verified if verified else lambda cache, home: {"sandbox": {"kind": kind}}))

        def problem(*patches):
            with patches[0], patches[1], patches[2] as looked:
                return index.sandbox_problem(cache), looked.call_count

        # A Mac, and a Linux machine that allows its own sandbox, have one. So has any machine where Docker runs: the run builds the container.
        self.assertEqual(problem(*machine(sandbox.MACOS, False)), (None, 1))
        self.assertEqual(problem(*machine(sandbox.LINUX, False)), (None, 1))
        self.assertEqual(problem(*machine(sandbox.DOCKER, True, AssertionError("nothing to look for"))), (None, 0))
        # Linux refused its own and Docker is not running: the lane's own sentence, which names the container, and what this command does by itself.
        said, _ = problem(*machine(sandbox.DOCKER, False, lane.HarnessError(not_built)))
        self.assertEqual(said, not_built + ". With Docker running, this command builds that container itself")
        self.assertIn("The container is the way on such a machine, or not to measure coding there.", said)
        self.assertNotIn("sysctl", said)  # no command tells anyone to weaken a machine
        # A Mac without its sandbox program, and a choice of sandbox that the lane does not know, are said in the lane's words too.
        gone = "LiveCodeBench's sandbox needs /usr/bin/sandbox-exec, which this Mac does not have"
        self.assertEqual(problem(*machine(sandbox.MACOS, True, lane.HarnessError(gone)))[0], gone)
        self.assertEqual(problem(*machine(lane.HarnessError("INFERGRADE_LIVECODEBENCH_SANDBOX can only be docker"), True))[0], "INFERGRADE_LIVECODEBENCH_SANDBOX can only be docker")
        # The sentence the lane really writes for a machine like that, from its own code and with nothing of it replaced but the machine.
        with mock.patch.object(sandbox.platform, "system", return_value="Linux"), mock.patch.object(sandbox.confine_linux, "available", return_value=(False, refused)), \
                mock.patch.object(index, "docker_ready", return_value=False), mock.patch.dict(index.os.environ), mock.patch.object(sandbox, "definition_sha256", return_value="0" * 64):
            index.os.environ.pop(sandbox.CHOICE, None)
            self.assertEqual(index.sandbox_problem(cache), not_built + ". With Docker running, this command builds that container itself")
            # Left out with a line where the tier brings it, and coding is then not measured. Refused in a sentence where it was asked for by name.
            lines, left = [], {}
            panels = index.with_a_sandbox(index.TIERS["quick"], cache, False, lines.append, left)
            self.assertEqual(list(panels), ["gpqa_diamond", "ifbench", "tau2_retail"])
            self.assertEqual(lines, ["LiveCodeBench v6 is left out and coding is not measured: no sandbox for the programs that the model writes. %s. With Docker running, this command builds that container itself" % not_built])
            self.assertEqual(left, {"livecodebench": "no sandbox for the model's programs: %s. With Docker running, this command builds that container itself" % not_built})
            with self.assertRaisesRegex(index.IndexError_, "LiveCodeBench v6 is graded by running programs that the model wrote, and this machine has no sandbox for them: LiveCodeBench's sandbox is a container here"):
                index.with_a_sandbox(index.TIERS["quick"], cache, True, lines.append)
            # A run that asks no programs does not look for a sandbox at all.
            with mock.patch.object(index, "sandbox_problem", side_effect=AssertionError("looked for a sandbox that nothing needs")):
                self.assertEqual(index.with_a_sandbox({"ifbench": "ifbench-30-v1"}, cache, True, lines.append), {"ifbench": "ifbench-30-v1"})

    def test_the_run_fetches_a_panels_own_data_and_builds_the_container_only_where_it_has_to(self):
        mock.patch.stopall()
        sandbox, said = index.sandbox, []
        panels = {name: index.TIERS["standard"][name] for name in ("gpqa_diamond", "ifbench", "livecodebench", "mrcr")}

        def prepared(kind, docker, ready):
            said.clear()
            with mock.patch.object(index.lane, "prepare", return_value=Path("/home")) as harness, mock.patch.object(sandbox, "kind", return_value=kind), \
                    mock.patch.object(index, "docker_ready", return_value=docker), mock.patch.object(sandbox, "prepare") as built, \
                    mock.patch.object(sandbox, "verified", side_effect=None if ready else lane.HarnessError("it is not prepared")):
                problems = index.prepare(panels, said.append, Path("/cache"))
            return problems, [call.kwargs for call in harness.call_args_list], built.call_args_list

        # Both harnesses' tools, then the data of each benchmark: GPQA Diamond's archive, IFBench's files, LiveCodeBench's 124 MB and MRCR's conversations.
        problems, fetched, built = prepared(sandbox.MACOS, True, True)
        self.assertEqual((problems, built), ({}, []))
        self.assertEqual(fetched, [{"name": "evalscope", "benchmarks": ()}, {"name": "inspect", "benchmarks": ()},
                                   {"name": "inspect", "panels": ("gpqa-diamond-100-v1",), "benchmarks": ("gpqa_diamond",)},
                                   {"name": "evalscope", "panels": (), "benchmarks": ("ifbench",)},
                                   {"name": "evalscope", "panels": ("livecodebench-v6-90-v1",), "benchmarks": ("live_code_bench",)},
                                   {"name": "evalscope", "panels": ("mrcr-8needle-32k-48-v1",), "benchmarks": ("openai_mrcr",)}])
        self.assertIn("preparing the data of livecodebench-v6-90-v1", said)
        # A machine with a sandbox of its own builds nothing, whether Docker runs or not.
        for kind, docker in ((sandbox.MACOS, False), (sandbox.LINUX, True), (sandbox.LINUX, False)):
            self.assertEqual(prepared(kind, docker, False)[2], [], (kind, docker))
        # Where the lane wants a container and Docker runs, it is built once, and the run says so.
        problems, _, built = prepared(sandbox.DOCKER, True, False)
        self.assertEqual((problems, [call.args for call in built]), ({}, [(Path("/cache"), Path("/home"))]))
        self.assertIn("building the container that LiveCodeBench v6's programs are tested in, because this machine has no sandbox of its own that can be used: about 1.5 GB, nothing is uploaded", said)
        self.assertEqual(prepared(sandbox.DOCKER, True, True)[2], [])  # it is there already
        self.assertEqual(prepared(sandbox.DOCKER, False, False)[2], [])  # without Docker nothing can be built, and the run has left the benchmark out before
        # A container that cannot be built leaves LiveCodeBench without a score and the others as they are.
        with mock.patch.object(index.lane, "prepare", return_value=Path("/home")), mock.patch.object(sandbox, "kind", return_value=sandbox.DOCKER), \
                mock.patch.object(index, "docker_ready", return_value=True), mock.patch.object(sandbox, "verified", side_effect=lane.HarnessError("it is not prepared")), \
                mock.patch.object(sandbox, "prepare", side_effect=lane.HarnessError("docker build failed: no space left on device")):
            self.assertEqual(index.prepare(panels, said.append, Path("/cache")), {"livecodebench": "could not be prepared: docker build failed: no space left on device"})

    def test_two_tiers_of_one_model_are_compared_on_the_questions_both_asked_and_the_comparison_says_so(self):
        quick, standard = self.made("model-quick", "quick", label="model")[0], self.made("model-standard", "standard", label="model")[0]
        code, said = self.said("compare", quick, standard, "--json", self.root / "tiers.json", "--html", self.root / "tiers.html")
        found, page = json.loads((self.root / "tiers.json").read_text()), __import__("html").unescape((self.root / "tiers.html").read_text())
        # The panels of the tiers are parts of one another for every counted benchmark but IFBench, whose 30 and 100 questions share 16.
        both = {"gpqa_diamond": 50, "ifbench": 16, "livecodebench": 30, "tau2_retail": 12}
        self.assertEqual({name: len(index.asked_by_both(name, index.TIERS["quick"][name], index.TIERS["standard"][name])) for name in both}, both)
        for name in ("gpqa_diamond", "ifbench", "mrcr", "livecodebench", "tau2_retail"):  # and each standard panel is a part of the full one
            self.assertEqual(len(index.asked_by_both(name, index.TIERS["standard"][name], index.TIERS["full"][name])), index.size_of(name, index.TIERS["standard"][name]), name)
        # MRCR is not in the quick tier, so it is not compared. The rest is, each on what both asked.
        self.assertEqual((code, found["tier"], found["tiers"], found["components_used"], found["components_left_out"], found["pairs"][0]["shared_questions"]),
                         (0, None, ["quick", "standard"], list(both), [], both))
        self.assertEqual([(note["component"], note["what"], note["done"], note["shared_questions"], note["runs"]) for note in found["notes"]],
                         [(name, "panel", "compared_on_shared_questions", count, ["model (quick)", "model (standard)"]) for name, count in both.items()])
        self.assertEqual({name: (part["groups"], part["questions"]) for name, part in found["pairs"][0]["components"].items()}, {name: (count, count) for name, count in both.items()})
        # A made-up run has the first questions of its panel right. Of GPQA Diamond's 50 shared questions the quick run has 30 right and
        # the standard run, with 60 of its first 100 right, all 50: the difference is over those 50, and no difference of the two scores.
        self.assertEqual(found["pairs"][0]["components"]["gpqa_diamond"]["difference"], -40.0)
        self.assertIn("      GPQA Diamond     -40.0", said)
        self.assertIn("of 50 questions that both asked", said)
        self.assertIn("of 12 conversations that both asked", said)
        self.assertIn(") on the questions both asked  ->  ", said)
        for words in ("model (quick) and model (standard) asked other panels of GPQA Diamond (gpqa-diamond-50-v1 and gpqa-diamond-100-v1): their difference rests on the 50 questions that both asked",
                      "model (quick) and model (standard) asked other panels of IFBench (ifbench-30-v1 and ifbench-100-v1): their difference rests on the 16 questions that both asked",
                      "model (quick) and model (standard) asked other panels of tau2 retail (tau2-retail-12-v1 and tau2-retail-36-v1): their difference rests on the 12 conversations that both asked",
                      index.SHARED_ONLY):
            self.assertIn(words + ".", said)
            self.assertIn(words + ".", page)
        self.assertLess(said.index(index.SHARED_ONLY), said.index("Differences on the same questions"))
        self.assertIn("Capability index, tiers quick and standard.", said)
        # The standard run counts MRCR and the quick run does not: the index column is each run's index over what both count.
        self.assertIn("The index column is each run's index over the ones that all of them count: gpqa_diamond, ifbench, livecodebench, tau2_retail", said)
        # Two quick runs are compared on what the quick tier counts, and each index says that it is an estimate.
        other = self.made("other-quick", "quick", shares={"gpqa_diamond": 0.3, "livecodebench": 0.2})[0]
        code, said = self.said("compare", quick, other, "--json", self.root / "pairs.json", "--html", self.root / "pairs.html")
        self.assertEqual(code, 0)
        self.assertIn("model                           50.0* (", said)
        self.assertIn("other-quick                     37.5* (", said)
        self.assertIn("* An estimated index: not everything that the index counts was measured, and the mean of what was measured stands in for the whole.", said)
        self.assertIn("model  vs  other-quick:  index +12.5", said)
        self.assertIn("      LiveCodeBench v6 +20.0", said)
        self.assertNotIn("MRCR", said)
        pairs = json.loads((self.root / "pairs.json").read_text())
        self.assertEqual((pairs["version"], pairs["tier"], pairs["components_used"]), (index.VERSION, "quick", ["gpqa_diamond", "ifbench", "livecodebench", "tau2_retail"]))
        page = (self.root / "pairs.html").read_text()
        self.assertIn("50.0*", page)
        # What is established stands first, then the bars in the order given, and under them, small, the outlines by category.
        self.assertIn('<p class="result">model is higher: +12.5 (', page)
        self.assertLess(page.index('<p class="result">'), page.index('<div class="ci-row">'))
        self.assertLess(page.index("</i>model</b>"), page.index("</i>other-quick</b>"))
        self.assertLess(page.rindex('<div class="ci-row">'), page.index('<div class="ci-radar">'))
        radar = page.split('<div class="ci-radar">')[1].split("</svg>")[0]
        self.assertEqual(__import__("re").findall(r'<text class="ci-spoke"[^>]*>([^<]+)</text>', radar),
                         ["Reasoning and", "knowledge", "Context and", "instructions", "Coding", "Tool use"])  # a spoke for each category, never for each benchmark
        self.assertEqual((radar.count("<polygon") - 4, radar.count('fill="var(--series)"'), radar.count('fill="var(--series-2)"')), (2, 5, 5))
        self.assertNotIn("%</text>", radar)
        # What each run cost, from its own report: the tokens written and the time, summed over its benchmarks.
        spent = {one["setup"]["model"]["label"]: one for one in (json.loads((Path(folder) / "index-report.json").read_text()) for folder in (quick, other))}
        for label, one in spent.items():
            self.assertIn("<tr><td>%s</td><td>%s</td><td>%s</td></tr>" % (label, format(sum(part["output_tokens"] for part in one["components"]), ","),
                                                                        index.capability_index_html._time(sum(part["wall_seconds"] for part in one["components"]))), page)
        self.assertIn("<th>Run</th><th>Output tokens</th><th>Time of its benchmarks</th>", page)
        self.assertNotIn("Not recorded in a run's report", page)
        # A benchmark whose report holds no token count is named, and nothing stands in for it.
        partly = {"components": [{"name": "A", "state": "complete", "output_tokens": 10, "wall_seconds": 60.0}, {"name": "B", "state": "complete", "output_tokens": None, "wall_seconds": 30.0},
                                 {"name": "C", "state": "not_run"}, {"name": "D", "state": "complete", "output_tokens": 5, "escalation": {"output_tokens": 9}, "wall_seconds": None}]}
        self.assertEqual(index.capability_index_html._spent(partly), (19, 90.0, ["B"], ["D"]))
        self.assertEqual(index.capability_index_html._spent({"components": [{"name": "C", "state": "not_run"}]}), (None, None, [], []))
        self.assertIn(index.capability_index_html.ESTIMATED, page)
        # Two standard runs have whole indexes and no asterisk.
        code, said = self.said("compare", standard, self.made("other-standard", "standard", shares={"mrcr": 0.75})[0])
        self.assertEqual((code, "*" in said, "      MRCR             -25.0" in said), (0, False, True))
        # Programs tested in another kind of sandbox ran under another Python and another clock. That benchmark is left out of the
        # differences, which names each side's sandbox, and the others are compared.
        elsewhere = self.made("in-a-container", "quick", shares={"livecodebench": 0.2}, reports={"livecodebench": report_of(
            "livecodebench", index.TIERS["quick"]["livecodebench"], 0.2, kind="docker", programs={"no_code_found": 0, "programs_out_of_time": 5, "programs_without_result": 0})})[0]
        code, said = self.said("compare", quick, elsewhere, "--json", self.root / "sandboxes.json", "--html", self.root / "sandboxes.html")
        found = json.loads((self.root / "sandboxes.json").read_text())
        words = ("LiveCodeBench v6 is left out of the differences: model and in-a-container had the model's programs tested in other sandboxes (macOS's own sandbox and a container "
                 "without network), which is another Python and another clock for the tests' time limit")
        self.assertEqual((code, found["components_left_out"], found["notes"]), (0, ["livecodebench"], [
            {"component": "livecodebench", "name": "LiveCodeBench v6", "runs": ["model", "in-a-container"], "what": "sandbox", "values": ["macos_sandbox_exec", "docker"],
             "programs_out_of_time": [0, 5], "done": "left_out", "words": words}]))
        self.assertEqual(sorted(found["pairs"][0]["components"]), ["gpqa_diamond", "ifbench", "tau2_retail"])
        self.assertRegex(said, r"LiveCodeBench v6 .*\n.* 40\.0 .*\n.* 20\.0 ")  # each run's own score is still in the table
        self.assertIn(words + ".", said)
        self.assertIn(words + ".", __import__("html").unescape((self.root / "sandboxes.html").read_text()))
        # Two runs in the same kind of sandbox carry it as data and say nothing of it.
        code, said = self.said("compare", quick, other, "--json", self.root / "same.json")
        self.assertEqual((json.loads((self.root / "same.json").read_text())["pairs"][0]["components"]["livecodebench"]["sandbox"], "programs tested in" in said),
                         ({"first": "macos_sandbox_exec", "second": "macos_sandbox_exec"}, False))

    def test_a_folder_begun_under_the_earlier_definition_is_still_reported_and_compared_by_todays(self):
        # The quick tier of candidate.4 as it was run: seven benchmarks, of which today's index counts three and shows four.
        earlier = definition.load(EARLIER)["tiers"]["quick"]["panels"]
        folders = []
        for name, right in (("then-a", 0.5), ("then-b", 0.2)):
            folder = self.root / name
            setup = {**self.setup_of("quick", components=()), "panels": dict(earlier), "reply_limits": {}, "model": {"label": name, "sha256": "2" * 64}, "customer": self.CUSTOMER}
            for component, panel in earlier.items():
                (folder / "runs" / component).mkdir(parents=True)
                share = right if component == "ifbench" else 0.5
                left_by_the_lane(folder / "runs" / component, scicode_report(panel) if component == "scicode" else report_of(component, panel, share))
            (folder / "index-run.json").write_text(json.dumps({"version": "infergrade.capability_index_run.candidate_2", "setup": setup, "notes": {}}))
            folders.append(folder)
        code, said = self.said("report", "--output", folders[0])
        self.assertEqual(code, 0)
        found = json.loads((folders[0] / "index-report.json").read_text())["index"]
        self.assertEqual((found["index"], found["components_counted"], found["diagnostics"]),
                         (CANDIDATE_5, ["ifbench", "mrcr", "tau2_retail"], ["mmlu_pro", "bbeh_mini", "scicode", "bfcl_single"]))
        # Context is IFBench and MRCR, tool use is tau2 retail. Reasoning and coding have no counted benchmark in that folder, and the report says so.
        self.assertEqual((found["value"], found["categories_measured"], found["estimated"]), (50.0, 2, True))
        self.assertEqual(found["not_measured"], ["Reasoning and knowledge (not in this run)", "Coding (not in this run)"])
        self.assertEqual(found["holds"], "2 of the tier's 4 counted components. Not in this run: GPQA Diamond, LiveCodeBench v6. Also counted, though this tier no longer asks it: MRCR")
        self.assertIn("Shown beside the index and never counted: MMLU-Pro 50.0%, BBEH mini", said)
        code, said = self.said("compare", *folders)
        self.assertEqual(code, 0)
        self.assertIn("then-a  vs  then-b:  index +7.5", said)  # 30 points of IFBench, in a category of two benchmarks, in an index of two categories
        self.assertIn("† shown, and not counted in that model's index.", said)
        # The conversation's context is the one that run had, not the one today's definition names.
        report = tau2_report(twelve_conversations())
        report["identity"]["server"] = {"context_tokens": 32768}
        (folders[0] / "runs/tau2_retail/report.json").write_text(json.dumps(report))
        row = index.component_result("tau2_retail", "tau2-retail-12-v1", folders[0] / "runs" / "tau2_retail", {})
        self.assertEqual((row["context_tokens"], index.COMPONENTS["tau2_retail"]["context"]), (32768, 49152))

    def test_the_hours_of_the_other_tiers_name_what_they_do_not_hold(self):
        folder, summary = self.made("quick", "quick")
        # 100 seconds for each component here. The other tiers ask more of the same four, and benchmarks that this run did not ask at all.
        self.assertEqual(summary["projected_hours"], {"quick": round(400 / 3600, 2), "standard": round(100 * (100 / 50 + 100 / 30 + 90 / 30 + 36 / 12) / 3600, 2),
                                                      "full": round(100 * (198 / 50 + 300 / 30 + 168 / 30 + 114 / 12) / 3600, 2)})
        self.assertEqual(summary["projection_lacks"], {"standard": ["MRCR"], "full": ["MRCR", "MMLU-Pro", "BBEH mini", "SciCode"]})
        self.assertIn("Not in those figures, because this run did not ask them: standard MRCR; full MRCR, MMLU-Pro, BBEH mini, SciCode\n", (folder / "index-report.txt").read_text())
        self.assertIn("<li>Not in those hours, because this run did not ask them: standard MRCR; full MRCR, MMLU-Pro, BBEH mini, SciCode.</li>", (folder / "index-report.html").read_text())
        self.assertEqual(self.made("full", "full")[1]["projection_lacks"], {})

    def test_automation_bench_in_tau2_retails_place_is_a_change_to_the_definition_alone(self):
        # The swap that is planned, made here in a copy of the definition: tau2 retail and its customer go, and AutomationBench is
        # counted for tool use in every tier. The index run is not changed for it.
        swapped = json.loads((definition.FOLDER / (CANDIDATE_5 + ".json")).read_text())
        swapped["index"] = "capability-index-v1.0-candidate.6"
        del swapped["components"]["tau2_retail"], swapped["customer"], swapped["citation_count"]["cited_by"]["tau2_retail"], swapped["components"]["automation_bench"]["why_diagnostic"]
        swapped["components"]["automation_bench"]["role"] = "counted"
        swapped["run_order"].remove("tau2_retail")
        panels = swapped["on_request"].pop("automation_bench")["panels"]
        for tier, size in (("quick", "12"), ("standard", "30"), ("full", "102")):
            del swapped["tiers"][tier]["panels"]["tau2_retail"]
            swapped["tiers"][tier]["panels"]["automation_bench"] = panels[size]
        self.assertEqual(definition.problem_in(swapped, swapped["index"]), "")
        self.addCleanup(index.use, definition.load(CANDIDATE_5))
        index.use({**swapped, "sha256": "0" * 64})
        self.assertEqual((index.INDEX, index.CUSTOMER, index.expected()), ("capability-index-v1.0-candidate.6", {}, ["gpqa_diamond", "ifbench", "mrcr", "livecodebench", "automation_bench"]))
        self.assertNotIn("automation_bench", index.DEFINITION["on_request"])  # and its option is gone with its entry
        code, text = self.said("plan", "--model", "minicpm5-15b-a2.5b", "--tier", "quick")
        self.assertEqual(code, 0)
        self.assertIn("AutomationBench    automation-bench-12-v1                 12            8,192 84,000  (a guess)\n", text)
        for words in ("tau2", "customer", "is a diagnostic"):
            self.assertNotIn(words, text.split(MOST)[0] + text.split(AFTER_MOST)[1])
        for tier, panel in ((tier, index.TIERS[tier]["automation_bench"]) for tier in index.TIERS):
            checked = lane.validate_request(index.request_for("automation_bench", panel, index.MODELS["spark-x2.6-4b"], FOUND, "cuda", 4, 1, 8192, 12))
            self.assertEqual((checked["server"]["context_tokens"], "concurrency" in checked, "customer" in checked, automation.request_problem(checked, lane.load_panel(panel))), (65536, False, False, None))
        folder, summary = self.made("swapped", "quick", shares={"automation_bench": 0.75})
        row = summary["components"][-1]
        self.assertEqual((row["component"], row["counted"], row["diagnostic"], row["score"], row["passed"], row["also_reported"]), ("automation_bench", True, False, 0.75, 9, {"partial_credit": 0.875}))
        self.assertEqual((summary["index"]["index"], summary["index"]["categories"]["tool_use"], summary["index"]["value"], summary["setup"].get("customer") is not None),
                         ("capability-index-v1.0-candidate.6", {"value": 75.0, "components": ["automation_bench"]}, 56.2, False))
        text = (folder / "index-report.txt").read_text()
        self.assertIn("            Tool use                    75.0   from AutomationBench\n", text)
        self.assertIn("AutomationBench  the benchmark's partial_credit is 87.5%. It is shown here, and pass_rate is the number of this row", text)
        self.assertNotIn("customer", text + (folder / "index-report.html").read_text())
        # Two such runs are compared on the tasks, one by one, by the number that counts.
        other = self.made("other", "quick", shares={"automation_bench": 0.25})[0]
        code, said = self.said("compare", folder, other)
        self.assertEqual(code, 0)
        self.assertIn("      AutomationBench  +50.0", said)
        self.assertIn("of 12 tasks", said)

    def test_a_counted_score_with_more_than_a_quarter_of_its_replies_cut_off_is_said_beside_the_index(self):
        # Both kinds of a reply that the limit cut off: 12 where the model was still thinking, and 8 in the middle of the answer, of which 5 passed as they stood.
        panel = index.TIERS["quick"]["ifbench"]
        cut = lane_report(panel, "prompt_level_loose", 15, [500] * 10 + [16384] * 20, 16384)
        for number, item in enumerate(cut["items"]):
            item.update(empty_answer=number >= 18, reasoning_characters=900)
        few = lane_report(index.TIERS["quick"]["gpqa_diamond"], "correct", 30, [500] * 48 + [16384] * 2, 16384)
        for item in few["items"][48:]:
            item.update(empty_answer=True)
        plain = self.made("plain", "quick")[1]
        folder, summary = self.made("cut", "quick", reports={"ifbench": cut, "gpqa_diamond": few})
        # No number changes: the index, its interval and every score are what they are without the warning.
        self.assertEqual((summary["index"]["value"], summary["index"]["interval"], [(one["score"], one["interval"], one["counted"]) for one in summary["components"]]),
                         (plain["index"]["value"], plain["index"]["interval"], [(one["score"], one["interval"], one["counted"]) for one in plain["components"]]))
        self.assertEqual((plain["index"]["cut_off_much"], summary["index"]["cut_off_much"]), ([], ["20 of 30 IFBench replies were cut off at 16,384 tokens"]))
        text, page = (folder / "index-report.txt").read_text(), (folder / "index-report.html").read_text()
        said = "REPLY LIMIT: 20 of 30 IFBench replies were cut off at 16,384 tokens. Such a score may measure stopping in time, not the benchmark's skill. It is part of this index."
        lines = text.splitlines()
        first = next(number for number, line in enumerate(lines) if line.startswith("INDEX "))
        # With the index, above everything else: that it is an estimate, and that replies never reached an answer. Two lines and no more.
        self.assertEqual([line.strip()[:14] for line in lines[first:first + 4]], ["INDEX     50.0", "* Estimated: M", "Never answered", "Mean of 4 of t"])
        self.assertEqual(lines[first + 2].strip(), "Never answered, graded wrong: GPQA Diamond 2 of 50 replies, IFBench 12 of 30 replies")  # whoever has one, once one has many
        self.assertIn("points they earned: 5)", text)
        self.assertIn("IFBench 20 of 30 (12 still thinking, 8 answering)", text)
        self.assertEqual(([one["caveat"] for one in summary["index"]["says_first"]], summary["index"]["never_answered"], plain["index"]["never_answered"]),
                         (["estimated", "never_answered"], [{"component": "gpqa_diamond", "name": "GPQA Diamond", "replies": 50, "never_answered": 2, "much": False},
                                                             {"component": "ifbench", "name": "IFBench", "replies": 30, "never_answered": 12, "much": True}], []))
        alone = self.made("few", "quick", reports={"gpqa_diamond": few})[1]["index"]  # where no benchmark has many, the count is in the JSON alone
        self.assertEqual(([one["caveat"] for one in alone["says_first"]], [(one["name"], one["much"]) for one in alone["never_answered"]]), (["estimated"], [("GPQA Diamond", False)]))
        self.assertIn("  The index        " + said, lines)  # the standing sentence about a reply limit, in full, where the rest is
        # On the page the count stands where the score stands, on its row, before anything that is closed. It is not said again as a line under
        # the number, nor as a line of the index among the notes: IFBench's own note has the count, and what the replies that ended scored.
        self.assertIn('<span class="mark">20 of 30 hit the reply limit, 12 still thinking</span>', page)
        self.assertLess(page.index("20 of 30 hit the reply limit"), page.index('<details class="card">'))
        for gone in ("Never answered", "REPLY LIMIT"):
            self.assertNotIn(gone, page)
        self.assertIn("<h3>IFBench</h3>", page)
        self.assertEqual(page.count("20 of 30 replies cut off at 16,384 tokens, so the limit may decide this score; 10 of the 10 that ended passed"), 1)
        # The row's own remark is still among what to read before using a score, with what the replies that ended scored.
        self.assertIn("  IFBench          20 of 30 replies cut off at 16,384 tokens, so the limit may decide this score; 10 of the 10 that ended passed", text)
        self.assertNotIn("REPLY LIMIT", (self.root / "plain/index-report.txt").read_text())
        self.assertNotIn("Reply limit.", (self.root / "plain/index-report.html").read_text())
        # A quarter is the line: 12 of 50 are below it, 13 above. Between a tenth and a quarter, the remark alone says it.
        for number, there in ((12, False), (13, True)):
            report = lane_report(index.TIERS["quick"]["gpqa_diamond"], "correct", 30, [500] * (50 - number) + [16384] * number, 16384)
            found = self.made("gpqa-%d" % number, "quick", reports={"gpqa_diamond": report})[1]
            self.assertEqual(found["index"]["cut_off_much"], ["13 of 50 GPQA Diamond replies were cut off at 16,384 tokens"] if there else [], number)
            self.assertIn("%d of 50 replies cut off at 16,384 tokens" % number, " ".join(found["components"][0]["remarks"]))
        # Conversations are said as conversations, several components in one line, and what is only shown is not said there at all.
        talks = lane_report(index.TIERS["full"]["tau2_retail"], "correct", 57, [500] * 74 + [8192] * 40, 8192)
        shown = lane_report(index.TIERS["full"]["mmlu_pro"], "correct", 150, [500] * 100 + [8192] * 100, 8192)
        both = self.made("full", "full", reports={"ifbench": lane_report(index.TIERS["full"]["ifbench"], "prompt_level_loose", 150, [500] * 200 + [16384] * 100, 16384),
                                                  "tau2_retail": talks, "mmlu_pro": shown})
        self.assertEqual(both[1]["index"]["cut_off_much"], ["100 of 300 IFBench replies were cut off at 16,384 tokens", "40 of 114 tau2 retail conversations had a reply cut off at 8,192 tokens"])
        self.assertIn("REPLY LIMIT: 100 of 300 IFBench replies were cut off at 16,384 tokens; 40 of 114 tau2 retail conversations had a reply cut off at 8,192 tokens. Such a score",
                      (both[0] / "index-report.txt").read_text())


class VerifiedTests(WithCandidateFive, MadeUpRuns):
    """Measured, and beyond that verified or not: a statement about a score that never hides it and never takes it out of the index."""

    def reported(self, folder):
        code, said = self.said("report", "--output", folder)
        self.assertEqual(code, 0)
        summary = json.loads((folder / "index-report.json").read_text())
        return summary, {one["component"]: one for one in summary["components"]}, said, (folder / "index-report.html").read_text()

    def test_an_index_whose_every_counted_score_was_regraded_with_the_same_grades_is_verified_and_says_so(self):
        folder, _ = self.made("m", "standard")
        summary, rows, said, page = self.reported(folder)
        self.assertEqual((summary["version"], summary["index"]["verified"], summary["index"]["not_verified"]), ("infergrade.capability_index_run.candidate_8", True, []))
        self.assertEqual({(one["measured"], one["verified"], tuple(one["not_verified"]), one["regrade"]) for one in rows.values()}, {(True, True, (), "matches")})
        self.assertIn("  The index        " + index.capability_index_html.VERIFIED, said)  # no caveat, so not with the number: it is said where the rest is
        self.assertEqual(summary["index"]["says_first"], [])
        self.assertEqual((said.count("ok, verified"), "Not verified" in said + page), (5, False))
        self.assertIn('<p class="ci-label">Capability index</p><p class="ci-value" title="50.0, 95% interval ', page)
        self.assertNotIn("Index, verified", page)  # "verified" is a sentence among what to read, not a word on the number
        self.assertIn("<li>%s</li>" % index.capability_index_html.VERIFIED, page.split("<h3>The index</h3>")[1].split("</ul>")[0])
        self.assertEqual(batch.how_it_ended(0, folder), "complete, verified")
        # A component that was not measured is neither: no score, nothing to verify.
        partly, _ = self.made("partly", "standard", reports={"mrcr": report_of("mrcr", "mrcr-8needle-32k-48-v1", state="incomplete", outcome="wall_time_limit")})
        summary, rows, _, _ = self.reported(partly)
        self.assertEqual((rows["mrcr"]["measured"], rows["mrcr"]["verified"], rows["mrcr"]["not_verified"], summary["index"]["verified"]), (False, False, [], True))
        # Without any counted score there is no index, and nothing that could be verified.
        none, _ = self.made("none", "standard", components=("mrcr",), reports={"mrcr": report_of("mrcr", "mrcr-8needle-32k-48-v1", state="incomplete", outcome="wall_time_limit")})
        summary = self.reported(none)[0]
        self.assertEqual((summary["index"]["value"], summary["index"]["verified"], summary["index"]["not_verified"]), (None, None, []))

    def test_one_counted_score_that_is_not_verified_leaves_the_index_shown_counted_and_not_verified(self):
        verified = self.reported(self.made("verified", "standard")[0])[0]["index"]
        gone = "the harness could not be reached"

        def no_regrade(folder):
            (folder / "runs/gpqa_diamond/rescore.json").unlink()

        def another_run(folder):
            saved = folder / "runs/gpqa_diamond/rescore.json"
            saved.write_text(json.dumps({**json.loads(saved.read_text()), "identity_sha256": "0" * 64}))

        def other_answers(folder):  # the report says other replies than the ones that were regraded
            path = folder / "runs/gpqa_diamond/report.json"
            report = json.loads(path.read_text())
            report["items"][0]["reply_sha256"] = "5" * 64
            path.write_text(json.dumps(report))

        def not_json(folder):
            (folder / "runs/gpqa_diamond/rescore.json").write_text("{")

        other = "the regrade in its folder is of another run, or of other answers than this report's"
        cases = (("failed", no_regrade, {"gpqa_diamond": {"outcome": "finished", "regrade": "failed: " + gone, "problem": None}}, "regrade_failed", "the offline regrade failed: " + gone, "failed: " + gone),
                 ("missing", no_regrade, {}, "regrade_missing", "the offline regrade has not run", None),
                 # An earlier call's note that the regrade matched is no regrade: the folder has to hold it.
                 ("noted", no_regrade, {"gpqa_diamond": {"outcome": "finished", "regrade": "matches", "problem": None}}, "regrade_missing", "the offline regrade has not run", None),
                 ("another", another_run, {}, "regrade_of_another_run", other, "of another run"),
                 ("changed", other_answers, {}, "regrade_of_another_run", other, "of another run"),
                 ("broken", not_json, {}, "regrade_of_another_run", other, "of another run"))
        for name, change, notes, reason, words, regrade in cases:
            folder, _ = self.made(name, "standard", notes=notes)
            change(folder)
            summary, rows, said, page = self.reported(folder)
            one, found = rows["gpqa_diamond"], summary["index"]
            # The score is there, counted, and the index is the number it would be if the regrade had matched.
            self.assertEqual((one["score"], one["counted"], one["measured"], one["verified"], one["regrade"]), (0.6, True, True, False, regrade), name)
            self.assertEqual(one["not_verified"], [{"reason": reason, "words": words}], name)
            self.assertEqual((found["value"], found["interval"], found["complete"], found["estimated"], found["components_counted"]),
                             (verified["value"], verified["interval"], True, False, verified["components_counted"]), name)
            self.assertEqual((found["verified"], found["not_verified"]), (False, [{"component": "gpqa_diamond", "name": "GPQA Diamond", "reason": reason, "words": words}]), name)
            self.assertEqual([one["verified"] for one in rows.values()], [False, True, True, True, True], name)
            # One short line under the number, which itself carries no mark: the asterisk is for an estimate, and this is none.
            self.assertIn("INDEX     50.0   (95% interval", said, name)
            self.assertIn("  The index        Not verified: GPQA Diamond: %s\n" % words, said, name)
            self.assertIn("GPQA Diamond     %s, so the score rests on the run's own grading alone" % words, said, name)
            self.assertNotIn(index.capability_index_html.VERIFIED, said + page, name)
            self.assertIn('<p class="ci-label">Capability index</p><p class="ci-value" title="50.0, 95% interval ', page, name)
            self.assertIn("          Not verified: GPQA Diamond\n", said, name)  # with the number, the name alone
            self.assertIn('<p class="note said">Not verified: GPQA Diamond.</p>', page, name)
            self.assertIn("<li>Not verified: GPQA Diamond: %s.</li>" % __import__("html").escape(words), page.split("<h3>The index</h3>")[1].split("</ul>")[0], name)
            for mark in ("‡", "NOT VERIFIED", "unverified", "50.0*"):
                self.assertNotIn(mark, said + page, (name, mark))
            # `run` would end such a run as done: the index is complete.
            self.assertEqual(batch.how_it_ended(0, folder), "complete, not verified: GPQA Diamond (see its report)", name)  # the batch's one line for the model

    def test_a_saved_run_of_another_model_file_or_mode_is_no_score_of_this_run(self):
        folder, before = self.made("m", "quick")
        path = folder / "runs/gpqa_diamond/report.json"
        report = json.loads(path.read_text())
        for change, words in (({"model": {"sha256": "3" * 64}}, "the model file 3333333333333333, and this run's setup names 2222222222222222"),
                              ({"protocol": "no_thinking_v1"}, "the mode no_thinking_v1, and this run's setup names reference_v1")):
            other = {**report, "identity": {**report["identity"], **change}}
            other["identity_sha256"] = lane._digest(other["identity"])
            path.write_text(json.dumps(other))
            regraded(path.parent)  # a regrade that matches: report and regrade agree with each other, and not with the run
            summary, rows, _, _ = self.reported(folder)
            one = rows["gpqa_diamond"]
            self.assertEqual((one["score"], one["counted"], one["verified"], words in one["problem"]), (None, False, False, True), one.get("problem"))
            self.assertEqual((summary["index"]["components_missing"], summary["index"]["complete"]), (["gpqa_diamond"], False))
        # A saved run that names no model file is no other model's: its score is shown and counted, and not verified.
        del report["identity"]["model"]
        report["identity_sha256"] = lane._digest(report["identity"])
        path.write_text(json.dumps(report))
        regraded(path.parent)
        summary, rows, _, _ = self.reported(folder)
        self.assertEqual((rows["gpqa_diamond"]["counted"], [why["reason"] for why in rows["gpqa_diamond"]["not_verified"]], summary["index"]["value"], summary["index"]["verified"]),
                         (True, ["model_not_recorded"], before["index"]["value"], False))

    def test_a_regrade_that_gave_other_grades_takes_the_score_out_and_says_on_how_many_questions(self):
        folder, _ = self.made("m", "standard")
        saved = folder / "runs/ifbench/rescore.json"
        saved.write_text(json.dumps({**json.loads(saved.read_text()), "harness_regrade_identical": False, "authors_scorer_identical": False, "items": 100, "metrics": {
            "prompt_level_loose": {"run": 50, "harness_regrade_mismatches": ["3", "7"], "authors_scorer": 49, "authors_scorer_mismatches": ["3", "7", "9"]}}}))
        summary, rows, said, _ = self.reported(folder)
        one, words = rows["ifbench"], "the offline regrade gave other grades than the run: the harness's own regrade on 2 and the authors' scorer on 3 of 100 questions"
        self.assertEqual((one["score"], one["counted"], one["measured"], one["verified"], one["regrade"], one["regrade_differs_on"]),
                         (0.5, False, True, False, "differs", {"harness": 2, "authors_scorer": 3, "of": 100, "items": ["3", "7", "9"]}))
        self.assertEqual((one["not_verified"], one["why_not_counted"]), ([{"reason": "regrade_differs", "words": words}], "the offline regrade gave other grades"))
        self.assertIn("IFBench          NOT COUNTED: " + words, said)
        # The index lacks IFBench, so it is an estimate. What it still counts is verified: a score that is out is not held against it.
        self.assertEqual((summary["index"]["components_missing"], summary["index"]["estimated"], summary["index"]["verified"]), (["ifbench"], True, True))
        # The same from the note of a call whose regrade file is gone: the grades differed, and no number is known.
        saved.unlink()
        record = json.loads((folder / "index-run.json").read_text())
        record["notes"] = {"ifbench": {"outcome": "finished", "regrade": "differs", "problem": None}}
        (folder / "index-run.json").write_text(json.dumps(record))
        one = self.reported(folder)[1]["ifbench"]
        self.assertEqual((one["counted"], one["regrade"], one.get("regrade_differs_on"), one["not_verified"][0]["words"]),
                         (False, "differs", None, "the offline regrade gave other grades than the run"))

    def test_each_row_says_how_many_replies_reached_an_answer_and_how_many_ran_out_of_tokens(self):
        # GPQA Diamond, 50 questions: 34 replies ended with an answer, 31 of them right. 16 were still thinking when the limit cut them off.
        thinking = report_of("gpqa_diamond", "gpqa-diamond-50-v1", 31 / 50)
        for item in thinking["items"][34:]:
            item.update(output_tokens=16384, hit_token_cap=True, empty_answer=True)
        thinking["summary"]["hit_token_cap"] = 16
        # IFBench, 30 questions: 3 replies cut off in the middle of their answer, and one that ended on its own with thinking only.
        mixed = report_of("ifbench", "ifbench-30-v1", 0.5)
        for item in mixed["items"][:3]:
            item.update(output_tokens=16384, hit_token_cap=True)
        mixed["items"][3]["empty_answer"] = True
        # LiveCodeBench, 30 problems: the harness found a program in 25 replies. 4 were cut off, 2 of them before any program.
        coding = report_of("livecodebench", "livecodebench-v6-30-v1", 0.4)
        for number, item in enumerate(coding["items"]):
            item.update(code_found=number < 25, **({"output_tokens": 16384, "hit_token_cap": True} if number in (0, 1, 28, 29) else {}))
        # tau2 retail, 12 conversations: 2 had a reply cut off.
        talks = report_of("tau2_retail", "tau2-retail-12-v1", 0.5)
        for item in talks["items"][:2]:
            item["replies_cut_off"] = 1
        folder, summary = self.made("m", "quick", reports={"gpqa_diamond": thinking, "ifbench": mixed, "livecodebench": coding, "tau2_retail": talks})
        rows = {one["component"]: one["reply_budget"] for one in summary["components"]}
        self.assertEqual(rows["gpqa_diamond"], {
            "replies": 50, "reached_an_answer": 34, "reached_an_answer_share": 0.68, "reached_an_answer_means": "the reply ended on its own, within the reply limit, and holds an answer outside its thinking: text, or for a request with tools a call",
            "no_reached_an_answer_because": None, "ran_out_of_tokens": 16, "ran_out_of_tokens_share": 0.32, "no_answer": 16, "ran_out_before_an_answer": 16, "ran_out_while_thinking": 0, "ran_out_while_answering": 0})
        # The score is untouched by it: 31 of 50, as the harness graded them. Of the replies that reached an answer, 31 of 34 are right, which the report does not turn into a score.
        self.assertEqual(({one["component"]: one["score"] for one in summary["components"]}["gpqa_diamond"], summary["index"]["value"]), (0.62, 50.5))
        self.assertEqual([rows["ifbench"][key] for key in ("reached_an_answer", "ran_out_of_tokens", "ran_out_before_an_answer")], [26, 3, 0])
        self.assertEqual([rows["livecodebench"][key] for key in ("reached_an_answer", "reached_an_answer_means", "ran_out_of_tokens", "ran_out_before_an_answer")],
                         [25, "the harness found a program in the reply", 4, 2])
        # A conversation is many replies. How many had a reply cut off is known, and nothing honest can be said of an answer.
        self.assertEqual([rows["tau2_retail"][key] for key in ("reached_an_answer", "reached_an_answer_share", "reached_an_answer_means", "no_reached_an_answer_because", "ran_out_of_tokens",
                                                               "ran_out_before_an_answer")], [None, None, None, "a conversation is many replies and has no single answer", 2, None])
        text, page = (folder / "index-report.txt").read_text(), __import__("html").unescape((folder / "index-report.html").read_text())
        # Each row begins with the share of its replies that reached an answer: before the score, because it says what the score is of.
        self.assertIn("%-18s %8s %7s %15s %9s %7s  %-31s" % ("component", "answered", "score", "95% interval", "questions", "ran out", "panel"), text)
        for row in ("GPQA Diamond            68%   62.0%    48.2 to 74.1        50     32%  gpqa-diamond-50-v1",
                    "IFBench                 87%   50.0%    33.2 to 66.8        30     10%  ifbench-30-v1",
                    "LiveCodeBench v6        83%   40.0%    24.6 to 57.7        30     13%  livecodebench-v6-30-v1",
                    "tau2 retail               -   50.0%    25.4 to 74.6        12     17%  tau2-retail-12-v1"):
            self.assertIn(row, text)
        self.assertIn("No share that reached an answer for tau2 retail: a conversation is many replies and has no single answer.", text)
        self.assertIn("ran out: replies that the reply limit cut off, or for conversations those with such a reply.", text)
        # On a row, the replies that hit the reply limit are a count beside the score, wherever there are any: set strongly where they are
        # more than a tenth, quietly where they are fewer, and not at all where there are none. Every share is in the table.
        for words in ('<span class="mark">16 of 50 hit the reply limit</span>', '<span class="mark">2 of 12 hit the reply limit</span>', '<span class="mark">4 of 30 hit the reply limit</span>',
                      '<span class="meta">3 of 30 hit the reply limit</span>',
                      "GPQA Diamond · 50 questions", "<td>34 of 50 (68%)</td><td>16 of 50 (32%)</td>",
                      "<td>—</td><td>2 of 12 (17%)</td>", "No figure for tau2 retail: a conversation is many replies and has no single answer."):
            self.assertIn(words, page)
        self.assertEqual(page.count('<span class="mark">'), 3)  # IFBench: 3 of 30, a tenth and no more, is said quietly
        told = index.capability_index_html._ran_out
        row = {"score": 0.5, "questions": 50, "cut_off": 0, "reply_budget": {"replies": 50, "ran_out_of_tokens": 0}}
        self.assertEqual(told(row), ("", False))  # none ran out: nothing is said, not "0 of 50"
        self.assertEqual(told({**row, "reply_budget": {"replies": 50, "ran_out_of_tokens": 3}}), ("3 of 50 hit the reply limit", False))
        self.assertEqual(told({**row, "reply_budget": None, "cut_off": 6}), ("6 of 50 hit the reply limit", True))  # an older report: its count of cut-off replies
        self.assertEqual(told({**row, "score": None, "cut_off": 6}), ("", False))
        # With escalating limits a reply that ran out was asked again: what counts is what ran out even at the last limit.
        climbed = {**row, "reply_budget": {"replies": 50, "ran_out_of_tokens": 3}, "escalation": {"not_ended_at_the_ceiling": 2, "rungs": [{"limit": 8192}, {"limit": 16384}]}}
        self.assertEqual(told(climbed), ("2 of 50 hit the last reply limit", False))
        self.assertEqual(told({**climbed, "escalation": {"not_ended_at_the_ceiling": 0, "rungs": [{"limit": 8192}]}}), ("", False))
        for gone in ("ran out of tokens 0%", "reached an answer 68%", "gpqa-diamond-50-v1 ·"):
            self.assertNotIn(gone, page)
        # SciCode's steps: the lane does not say whether a step's reply holds a program, so there is no such figure for it either.
        full = self.made("full", "full")[1]
        self.assertEqual([{one["component"]: one["reply_budget"] for one in full["components"]}["scicode"][key] for key in ("reached_an_answer", "no_reached_an_answer_because")],
                         [None, "the lane does not record whether a step's reply holds a program"])
        # A run that did not finish says it of the replies it has.
        partly = self.made("partly", "quick", reports={"gpqa_diamond": report_of("gpqa_diamond", "gpqa-diamond-50-v1", state="incomplete", outcome="wall_time_limit")})[1]
        self.assertEqual([partly["components"][0]["reply_budget"][key] for key in ("replies", "reached_an_answer", "ran_out_of_tokens")], [16, 16, 0])

    def test_runs_that_are_not_verified_are_compared_as_any_others_and_it_is_said_once(self):
        strong, weak = self.made("strong", "standard", shares={"gpqa_diamond": 0.9})[0], self.made("weak", "standard", shares={"gpqa_diamond": 0.3})[0]
        code, said = self.said("compare", strong, weak, "--json", self.root / "both.json", "--html", self.root / "both.html")
        both, page = json.loads((self.root / "both.json").read_text()), (self.root / "both.html").read_text()
        self.assertEqual((code, both["version"], both["all_verified"], both["pairs"][0]["verified"], both["pairs"][0]["not_verified"]),
                         (0, "infergrade.capability_index_run.candidate_8", True, {"first": True, "second": True, "both": True}, {"first": [], "second": []}))
        self.assertEqual((said.count(index.capability_index_html.ALL_VERIFIED), page.count(index.capability_index_html.ALL_VERIFIED), "Not verified" in said + page), (1, 1, False))
        # The weak run's GPQA Diamond loses its regrade, and its MRCR has thinking text in two answers.
        (weak / "runs/gpqa_diamond/rescore.json").unlink()
        leaky = report_of("mrcr", "mrcr-8needle-32k-48-v1", 0.5)
        for item in leaky["items"][:2]:
            item["inline_think_tag"] = True
        left_by_the_lane(weak / "runs/mrcr", leaky)
        code, said = self.said("compare", weak, strong, "--json", self.root / "marked.json", "--html", self.root / "marked.html")
        marked, page = json.loads((self.root / "marked.json").read_text()), (self.root / "marked.html").read_text()
        why = ["GPQA Diamond: the offline regrade has not run", "MRCR: 2 of 48 replies hold thinking text inside the answer (4.2%)"]
        # Nothing is refused and no number moves: the same difference as before, with the sides the other way round.
        self.assertEqual((code, marked["components_used"], marked["pairs"][0]["index_difference"], marked["pairs"][0]["sentence"]),
                         (0, both["components_used"], -both["pairs"][0]["index_difference"], "strong is higher"))
        self.assertEqual((marked["all_verified"], marked["pairs"][0]["verified"], marked["pairs"][0]["not_verified"]),
                         (False, {"first": False, "second": True, "both": False}, {"first": why, "second": []}))
        # Said once, in words, with the reasons. No mark on any number and no dagger: every score is counted.
        note = "Not verified, and compared all the same: weak: %s" % "; ".join(why)
        self.assertEqual((said.count("Not verified"), said.count(note), page.count("Not verified"), page.count(__import__("html").escape(note))), (1, 1, 1, 1))
        for mark in ("‡", "†", "NOT VERIFIED", "unverified", index.capability_index_html.ALL_VERIFIED):
            self.assertNotIn(mark, said + page, mark)
        # Three runs: every pair says for a program which of its sides is verified.
        third = self.made("third", "standard")[0]
        code, said = self.said("compare", strong, weak, third, "--json", self.root / "three.json")
        self.assertEqual((code, [(pair["first"], pair["second"], pair["verified"]["both"]) for pair in json.loads((self.root / "three.json").read_text())["pairs"]], said.count("Not verified")),
                         (0, [("strong", "weak", False), ("strong", "third", True), ("weak", "third", False)], 1))


def without_grades(component, panel, share=0.5, silent=(), unusable=(), ungraded=()):
    """A finished run in which some questions have no grade, added up by the lane's own code: no reply was saved (`silent`), what was
    saved is no reply at all (`unusable`), or the harness gave a reply no grade (`ungraded`). All are places in the panel."""
    report, metric = report_of(component, panel, share), index.COMPONENTS[component]["metric"]
    for place, item in enumerate(report["items"]):
        item.update(input_tokens=100, seconds=1.0, reasoning_characters=9, model_reply=True)
        if place in silent or place in unusable:
            report["items"][place] = {"item_id": item["item_id"], "status": "missing" if place in silent else "ungraded", "scores": None}
        elif place in ungraded:
            item.update(status="ungraded", scores=None)
    report["summary"] = lane.summarize(report["items"], (metric,))
    if report["summary"]["scores"]:
        report["caveats"] = lane.caveats(report["summary"])
    else:
        report.update(state="incomplete", attempts=[{"outcome": lane.TOO_MANY_WITHOUT_A_GRADE, "wall_seconds": 100.0}],
                      no_score=lane.no_score(report["summary"], lane.TOO_MANY_WITHOUT_A_GRADE))
        report["summary"]["without_a_grade"].update(counted_as_not_right=False, scores_if_all_were_right=None)
    return report


class CaveatTests(WithCandidateFive, MadeUpRuns):
    """What the lane says beside a score is said beside the row, and only a number that is itself in doubt leaves the index."""

    def row(self, folder, component):
        code, said = self.said("report", "--output", folder)
        self.assertEqual(code, 0)
        summary = json.loads((folder / "index-report.json").read_text())
        return next(one for one in summary["components"] if one["component"] == component), summary["index"], said

    def test_a_few_questions_without_a_grade_leave_the_score_counted_with_its_bound_beside_it(self):
        # Of 100 questions, the first 50 right. One right one has no saved reply, one no usable one, and one wrong one no grade.
        report = without_grades("ifbench", "ifbench-100-v1", silent=(0,), unusable=(1,), ungraded=(99,))
        folder, _ = self.made("m", "standard", reports={"ifbench": report})
        one, found, said = self.row(folder, "ifbench")
        self.assertEqual((one["score"], one["counted"], one["measured"], one["verified"], one["passed"], one["questions"]), (0.48, True, True, True, 48, 100))
        self.assertEqual((one["interval"], one["score_if_all_right"]), (report["summary"]["scores"]["prompt_level_loose"]["wilson_95"], 0.51))
        self.assertEqual((one["without_a_grade"]["items"], one["without_a_grade"]["kinds"]), (3, {"no_reply_saved": 1, "no_usable_reply": 1, "reply_not_graded": 1}))
        words = report["caveats"][0]["words"]
        self.assertEqual(one["caveats"], [{"caveat": "items_without_a_grade", "items": 3, "of": 100, "words": words}])
        self.assertIn("With all of them right, prompt_level_loose would be 51.0% in place of 48.0%", words)
        self.assertIn("IFBench          " + words, said)
        # What was not answered is in no figure about replies, and the last step of the reply limits is still the score itself.
        self.assertEqual((one["answered"], one["reply_budget"]["replies"], one["passed_within"]["16384"]), (98, 98, 48.0))
        self.assertEqual((found["complete"], found["components_missing"]), (True, []))
        # A run in which every question has a grade says none of it.
        one, _, _ = self.row(self.made("whole", "standard")[0], "ifbench")
        self.assertEqual((one["caveats"], "score_if_all_right" in one, "without_a_grade" in one), ([], False, False))

    def test_a_score_from_0_to_1_counts_a_question_without_a_reply_as_nothing(self):
        report = without_grades("mrcr", "mrcr-8needle-32k-48-v1", silent=(0,), ungraded=(3,))
        one, _, _ = self.row(self.made("m", "standard", reports={"mrcr": report})[0], "mrcr")
        self.assertAlmostEqual(one["score"], (24 - 0.75 - 0.25) / 48)
        self.assertAlmostEqual(one["score_if_all_right"], one["score"] + 2 / 48)
        self.assertEqual((one["counted"], one["groups"], one.get("problem")), (True, 48, None))

    def test_too_many_without_a_grade_is_no_score_and_a_question_that_nothing_explains_is_still_refused(self):
        report = without_grades("ifbench", "ifbench-100-v1", ungraded=range(6))
        folder, _ = self.made("m", "standard", reports={"ifbench": report}, notes={"ifbench": {"outcome": lane.TOO_MANY_WITHOUT_A_GRADE, "regrade": None, "problem": None}})
        one, found, said = self.row(folder, "ifbench")
        self.assertEqual((one["score"], one["counted"], one["state"], one["no_score"], one["without_a_grade"]["counted_as_not_right"]), (None, False, "incomplete", report["no_score"], False))
        self.assertTrue(one["outcome_in_words"].startswith("6 of 100 items have no grade (6 whose reply the harness gave no grade), and a score can stand beside at most 5 here."), one["outcome_in_words"])
        self.assertIn("no score: " + one["outcome_in_words"], said)
        self.assertEqual((found["components_missing"], index.ended_for_good(folder / "runs/ifbench")), (["ifbench"], None))
        # A run that was only stopped has questions without a grade too: the ones it has not asked yet. Nothing is said of them.
        stopped = without_grades("ifbench", "ifbench-100-v1", silent=range(50, 100))
        stopped.pop("no_score")
        stopped["attempts"][-1]["outcome"] = "wall_time_limit"
        one, _, _ = self.row(self.made("stopped", "standard", reports={"ifbench": stopped})[0], "ifbench")
        self.assertEqual((one["score"], one["answered"], "without_a_grade" in one), (None, 50, False))
        # A report whose questions are not all there is no score, whatever it says.
        short = report_of("ifbench", "ifbench-100-v1")
        short["items"].pop()
        one, _, _ = self.row(self.made("short", "standard", reports={"ifbench": short})[0], "ifbench")
        self.assertEqual((one["score"], one["problem"]), (None, "the report's replies do not add up to its score"))

    def test_what_automation_bench_says_beside_its_grades_is_said_beside_the_row(self):
        report = report_of("automation_bench", "automation-bench-12-v1", 0.25)
        beside = {"caveat": "tasks_graded_where_the_context_ended", "items": 2, "of": 12, "words": "2 of 12 tasks outgrew the server's context"}
        report["caveats"] = [beside]
        folder = self.root / "row"
        left_by_the_lane(folder, report)
        one = index.component_result("automation_bench", "automation-bench-12-v1", folder, {})
        self.assertEqual((one["score"], one["caveats"], beside["words"] in one["remarks"], "score_if_all_right" in one), (0.25, [beside], True, False))  # those tasks have a grade

    def refuses(self, folder, kind, reason="saved log changed since the run: x", report=None):
        """What the lane leaves when a regrade ends without grades."""
        report = report or json.loads((folder / "report.json").read_text())
        (folder / lane.REGRADE_FAILED).write_text(json.dumps({"identity_sha256": report["identity_sha256"], "report_sha256": lane._digest(report), "kind": kind, "reason": reason}))

    def test_report_reads_of_a_regrade_without_grades_which_kind_it_was(self):
        folder, _ = self.made("m", "standard")
        inside = folder / "runs/ifbench"
        kept = (inside / "rescore.json").read_text()
        (inside / "rescore.json").unlink()
        # It could not be done: nothing is known against the number.
        self.refuses(inside, lane.REGRADE_NOT_RUN, "the harness is not prepared")
        one, found, _ = self.row(folder, "ifbench")
        self.assertEqual((one["regrade"], one["counted"], one["verified"], one["not_verified"]),
                         ("failed: the harness is not prepared", True, False, [{"reason": "regrade_failed", "words": "the offline regrade failed: the harness is not prepared"}]))
        # The report is not what its files say: the number is in doubt, so it is shown and not counted.
        self.refuses(inside, lane.REGRADE_CONTRADICTED)
        one, found, said = self.row(folder, "ifbench")
        words = "the offline regrade found that the report is not what its own saved files say: saved log changed since the run: x"
        self.assertEqual((one["regrade"], one["regrade_problem"], one["score"], one["counted"], one["verified"], one["not_verified"], one["why_not_counted"]),
                         ("contradicted", "saved log changed since the run: x", 0.5, False, False, [{"reason": "regrade_contradicted", "words": words}], "its report is not what its own saved files say"))
        self.assertIn("IFBench          NOT COUNTED: " + words, said)
        self.assertEqual(found["components_missing"], ["ifbench"])
        # Beside a regrade that matched, that note is the later one: the lane removes it when a regrade ends with grades.
        (inside / "rescore.json").write_text(kept)
        self.assertEqual(self.row(folder, "ifbench")[0]["regrade"], "contradicted")
        self.refuses(inside, lane.REGRADE_NOT_RUN)  # a later try that could not be done does not undo a match
        self.assertEqual(self.row(folder, "ifbench")[0]["regrade"], "matches")
        # A note about another report says nothing about this one.
        self.refuses(inside, lane.REGRADE_CONTRADICTED, report={"identity_sha256": "0"})
        self.assertEqual(self.row(folder, "ifbench")[0]["regrade"], "matches")
        # Programs may come out otherwise when they run again. A report that contradicts its own files is another matter for them too.
        self.refuses(folder / "runs/livecodebench", lane.REGRADE_CONTRADICTED)
        one, _, _ = self.row(folder, "livecodebench")
        self.assertEqual((one["regrade"], one["counted"]), ("contradicted", False))

    def test_what_livecodebench_grades_are_not_protected_against_stands_beside_every_score_and_costs_it_nothing(self):
        folder, _ = self.made("m", "standard")
        one, found, said = self.row(folder, "livecodebench")
        self.assertEqual((one["score"], one["counted"], one["verified"], one["not_verified"], found["verified"], "score_if_all_right" in one), (0.4, True, True, [], True, False))
        self.assertEqual(one["grade_integrity"], index.lcb.integrity({"model_code": "runs_in_a_sandbox"})["grade_integrity"])
        words = " ".join(one["grade_integrity"]["open_points"]).rstrip(".")
        self.assertEqual(one["caveats"], [{"caveat": "grades_not_protected", "items": 90, "of": 90, "words": words}])
        # The text report and the JSON say it whole. The page says it in one short sentence, among the notes on that benchmark.
        self.assertEqual((said.count(words), __import__("html").unescape((folder / "index-report.html").read_text()).count(index.capability_index_html.NOT_PROTECTED)), (1, 1))
        self.assertLessEqual(len(index.capability_index_html.NOT_PROTECTED.split()), 20)
        self.assertNotIn("grade_integrity", self.row(folder, "ifbench")[0])
        # A run from before the lane said so gets the graver sentence: its programs shared one sandbox.
        path = folder / "runs/livecodebench/report.json"
        path.write_text(json.dumps({key: value for key, value in json.loads(path.read_text()).items() if key != "grade_integrity"}))
        one, _, _ = self.row(folder, "livecodebench")
        self.assertEqual((one["score"], one["counted"], one["grade_integrity"], index.SHARED_SANDBOX in one["caveats"][0]["words"]), (0.4, True, None, True))

    def test_problems_that_their_own_sandbox_could_not_grade_count_as_not_right_and_too_many_leave_no_score(self):
        def coded(*places):
            report = without_grades("livecodebench", "livecodebench-v6-90-v1", ungraded=places)
            for place in places:
                report["items"][place]["sandbox_problem"] = "program_left_a_process_running"
            summary = lane.summarize(report["items"], ("acc",))
            return {**report, "summary": summary, **({"caveats": lane.caveats(summary)} if summary["scores"] else {"no_score": lane.no_score(summary, lane.TOO_MANY_WITHOUT_A_GRADE)})}
        one, found, said = self.row(self.made("few", "standard", reports={"livecodebench": coded(0, 1, 88, 89)})[0], "livecodebench")
        self.assertEqual((one["score"], one["score_if_all_right"], one["counted"], one["verified"], found["complete"]), (43 / 90, 47 / 90, True, True, True))
        self.assertEqual(one["without_a_grade"]["kinds"], {"program_left_a_process_running": 4})
        self.assertEqual([(caveat["caveat"], caveat["items"]) for caveat in one["caveats"]], [("items_without_a_grade", 4), ("grades_not_protected", 90)])
        self.assertIn("LiveCodeBench v6 4 of 90 items have no grade and count as not right (4 whose program left a process running, so nothing was read from its sandbox)", said)
        one, found, said = self.row(self.made("many", "standard", reports={"livecodebench": coded(0, 1, 2, 88, 89)},
                                              notes={"livecodebench": {"outcome": lane.TOO_MANY_WITHOUT_A_GRADE, "regrade": None, "problem": None}})[0], "livecodebench")
        self.assertEqual((one["score"], one["counted"], one["no_score"]["reason"], found["components_missing"], "caveats" in one), (None, False, lane.TOO_MANY_WITHOUT_A_GRADE, ["livecodebench"], False))
        self.assertIn("5 of 90 items have no grade (5 whose program left a process running, so nothing was read from its sandbox), and a score can stand beside at most 4 here", said)

    def test_a_comparison_pairs_a_question_without_a_grade_as_not_right_and_says_so(self):
        first, _ = self.made("a", "standard", reports={"ifbench": without_grades("ifbench", "ifbench-100-v1", silent=(0, 1))})
        second, _ = self.made("b", "standard")
        code, said = self.said("compare", first, second, "--json", self.root / "pairs.json", "--html", self.root / "pairs.html")
        found = json.loads((self.root / "pairs.json").read_text())
        pair = found["pairs"][0]
        self.assertEqual((code, pair["components"]["ifbench"]["difference"], pair["components"]["ifbench"]["better_for_second"], pair["components"]["ifbench"]["questions"]), (0, -2.0, 2, 100))
        self.assertEqual(([(one["component"], one["caveat"], one["items"]) for side in ("first", "second") for one in pair["caveats"][side]]),
                         ([("ifbench", "items_without_a_grade", 2), ("livecodebench", "grades_not_protected", 90), ("livecodebench", "grades_not_protected", 90)]))
        # What holds for the benchmark in every run is said once, and not once for each model.
        for text in (said, __import__("html").unescape((self.root / "pairs.html").read_text())):
            self.assertEqual(text.count("LiveCodeBench v6: The benchmark's own test runner executes a program inside") + text.count("LiveCodeBench v6: " + index.capability_index_html.NOT_PROTECTED), 1)
        self.assertIn("<li>LiveCodeBench v6: %s.</li>" % index.capability_index_html.NOT_PROTECTED.replace("'", "&#x27;"), (self.root / "pairs.html").read_text())  # on the page, in a short sentence
        self.assertIn("a, IFBench: 2 of 100 items have no grade and count as not right", said)
        self.assertIn("a, IFBench: 2 of 100 items have no grade and count as not right", (self.root / "pairs.html").read_text())
        # Without any, nothing is said.
        code, said = self.said("compare", second, self.made("c", "standard")[0])
        self.assertEqual((code, "no grade" in said), (0, False))


class CandidateFiveRunTests(WithCandidateFive, MadeUpRuns):
    """The `run` command for candidate.5 from start to report, with the lane, the downloads and the machine replaced."""

    SOURCE = index.MODELS["spark-x2.6-4b"]["sampler"]["source"]

    def setUp(self):
        super().setUp()
        self.file = self.root / "model.gguf"
        self.file.write_bytes(b"gguf")
        self.asked, self.requests, self.breaks, self.unprepared, self.regraded = [], [], {}, {}, []

        def lane_run(request, folder, cache, resume=False, say=None, beside_others=False, go=None):
            chosen = {name: panel for name, one in index.DEFINITION["on_request"].items() for panel in one.get("panels", {}).values() if panel == request["panel"]}
            component = next(name for name in index.COMPONENTS if any(panels.get(name) == request["panel"] for panels in (*index.TIERS.values(), index.ON_REQUEST, chosen)))
            self.asked.append(component)
            self.requests.append(request)
            folder.mkdir(parents=True, exist_ok=True)
            ending = self.breaks.get(component, "finished")
            report = report_of(component, request["panel"], self.SHARES.get(component, 0.5), limit=request["limits"]["output_tokens_per_item"],
                               state="complete" if ending == "finished" else "incomplete", outcome=ending, where=request.get("model_code"))
            (folder / "run.json").write_text(json.dumps({"state": report["state"], "identity": {}, "attempts": [{"asked": True}]}))
            sampled(report, request)
            left_by_the_lane(folder, report, regrade=None)
            return report

        def lane_rescore(folder, cache, model_code_on_this_machine=None):
            self.regraded.append((folder.name, model_code_on_this_machine))
            return regraded(folder)

        for target, name, value in (
                (index, "accelerator", lambda: "metal"), (index, "commit", lambda: "abc"), (index, "MOST_BREAKDOWNS", 1),
                (index, "prepare", lambda panels, say, cache=None, python=None: dict(self.unprepared)), (index, "harness_python_problem", lambda harnesses, requested, cache: None),
                (index, "server_files", lambda files, kind, binary, say: {"server": "/s", "server_sha256": "1" * 64, "runtime": index.RUNTIMES[kind]}),
                (index, "model_file", lambda model, files, say: (str(self.file), "2" * 64 if "path" in model else "3" * 64)),
                (index, "machine", lambda kind: {"gpus": [], "chip": "test", "system": "Darwin"}), (index, "wait_until_free", lambda say, shared=False: None),
                (index, "MEASURED_ON", ()),  # and none to see how fast it is with so many at once
                (index.escalate, "memory_of", lambda request, cache, say, go=None: None),  # no server is started to see what a model takes, so nothing is known of it
                (lane, "run", lane_run), (lane, "rescore", lane_rescore)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def run_tier(self, tier, *extra, output="run"):
        return self.said("run", "--model", self.file, "--sampler", "temperature=0.6,top_p=0.95", "--sampler-source", self.SOURCE, "--tier", tier,
                         "--output", self.root / output, "--files", self.root / "files", *extra)

    def test_a_quick_run_asks_the_four_anchors_and_ends_complete_with_an_estimated_index(self):
        code, said = self.run_tier("quick")
        self.assertEqual((code, self.asked), (0, ["gpqa_diamond", "ifbench", "livecodebench", "tau2_retail"]))
        # The lane is told where the model's programs may run for LiveCodeBench alone, and a regrade never runs them on the open machine.
        self.assertEqual([request.get("model_code") for request in self.requests], [None, None, "runs_in_a_sandbox", None])
        self.assertEqual(self.regraded, [(name, False) for name in self.asked])
        self.assertEqual(self.requests[3]["server"]["context_tokens"], 49152)
        summary = json.loads((self.root / "run/index-report.json").read_text())
        self.assertEqual((summary["index"]["value"], summary["index"]["complete"], summary["index"]["estimated"], summary["index"]["not_measured"]),
                         (50.0, True, True, ["MRCR (not part of the quick tier)"]))
        self.assertEqual(([one["regrade"] for one in summary["components"]], summary["setup"]["left_out"], summary["setup"]["customer"]["label"]),
                         (["matches"] * 4, {}, "spark-x2.6-4b-q4_k_m"))
        self.assertIn("INDEX     50.0*  (95% interval", said)
        self.assertIn("Not measured: MRCR (not part of the quick tier)", said)
        self.assertNotIn("did not finish", said)
        self.assertEqual(batch.how_it_ended(code, self.root / "run"), "complete, verified")
        # The same command again asks nothing, and the standard tier is another setup in another folder.
        self.assertEqual((self.run_tier("quick")[0], len(self.asked)), (0, 4))
        code, said = self.run_tier("standard")
        self.assertEqual((code, "another setup (tier, " in said), (2, True))
        code, said = self.run_tier("standard", output="standard")
        self.assertEqual((code, self.asked[4:]), (0, ["gpqa_diamond", "ifbench", "livecodebench", "mrcr", "tau2_retail"]))
        self.assertIn("INDEX     50.0   (95% interval", said)

    LEFT = "LiveCodeBench stopped here and has no score, because the program of problem a left 1 process(es) running that Runner could not end for certain, and they are yours to check and end: PID 500"

    def ended_at_what_may_still_run(self, code, said):
        """The call ended at LiveCodeBench: said with the PID, no score for it, every earlier score kept, and nothing later started."""
        self.assertEqual((code, self.asked), (3, ["gpqa_diamond", "ifbench", "livecodebench"]), said)
        self.assertIn("LiveCodeBench v6: no score (%s)" % self.LEFT, said)
        self.assertEqual(said.strip().splitlines()[-1], "stopped. Nothing else was started. Check and end PID 500 first, then the same command continues.")
        self.assertNotIn("continuing from the saved replies", said)
        folder = self.root / "run"
        summary = json.loads((folder / "index-report.json").read_text())
        rows = {one["component"]: one for one in summary["components"]}
        self.assertEqual([rows[name]["score"] is not None for name in ("gpqa_diamond", "ifbench", "livecodebench", "mrcr", "tau2_retail")], [True, True, False, False, False])
        self.assertEqual((rows["livecodebench"]["problem"], rows["livecodebench"]["counted"], summary["index"]["complete"]), (self.LEFT, False, False))
        self.assertIn("refused: %s" % self.LEFT, (folder / "index-report.txt").read_text())
        self.assertTrue((folder / "index-report.html").read_text())
        self.assertEqual(json.loads((folder / "index-run.json").read_text())["notes"]["livecodebench"]["may_still_run"], [500])
        # Reading the folder again says the same.
        self.assertIn(self.LEFT, self.said("report", "--output", folder)[1])
        self.assertIsNone(next(one for one in json.loads((folder / "index-report.json").read_text())["components"] if one["component"] == "livecodebench")["score"])

    def continues_to_the_end(self):
        """The same command, given by a person, asks on as after any stop, and the note is gone."""
        code, said = self.run_tier("standard")
        self.assertEqual(code, 0, said)
        summary = json.loads((self.root / "run/index-report.json").read_text())
        self.assertEqual(([one["score"] is not None for one in summary["components"]], summary["index"]["complete"]), ([True] * 5, True))
        self.assertNotIn("may_still_run", (self.root / "run/index-run.json").read_text())

    def test_what_may_still_run_after_a_benchmark_ends_the_whole_run_and_the_same_command_continues(self):
        """A review's case: the run went on to MRCR, whose time limit then ran beside a process that nobody had ended. Once from the pass, and once after a stop."""
        import os
        import shutil
        import signal
        plain, resumed = lane.run, []
        for cancelled in (False, True):
            def leaves(request, folder, cache, resume=False, cancelled=cancelled, **named):
                if "livecodebench" not in request["panel"]:
                    return plain(request, folder, cache, resume=resume, **named)
                self.asked.append("livecodebench")
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "run.json").write_text(json.dumps({"state": "incomplete", "identity": {}, "attempts": [{"asked": True, "outcome": "refused: %s" % self.LEFT}]}))
                if cancelled:
                    with lane._Stop():
                        os.kill(os.getpid(), signal.SIGINT)
                raise lane.CleanupUnconfirmed(self.LEFT, [500])

            def goes_on(request, folder, cache, resume=False, **named):
                resumed.append((folder.name, resume))
                return plain(request, folder, cache, resume=resume, **named)
            with self.subTest(cancelled=cancelled):
                shutil.rmtree(self.root / "run", ignore_errors=True)
                del self.asked[:], self.regraded[:], resumed[:]
                with mock.patch.object(lane, "run", leaves), mock.patch.object(index, "MOST_BREAKDOWNS", 3):
                    code, said = self.run_tier("standard")
                self.ended_at_what_may_still_run(code, said)
                self.assertEqual([name for name, _ in self.regraded], ["gpqa_diamond", "ifbench"])
                with mock.patch.object(lane, "run", goes_on):
                    self.continues_to_the_end()
                self.assertEqual(resumed, [("livecodebench", True), ("mrcr", False), ("tau2_retail", False)])

    def test_what_may_still_run_after_a_regrade_ends_the_whole_run_too_and_that_call_shows_no_score(self):
        plain = lane.rescore

        def leaves(folder, cache, model_code_on_this_machine=None):
            if folder.name != "livecodebench":
                return plain(folder, cache, model_code_on_this_machine)
            self.regraded.append((folder.name, model_code_on_this_machine))
            raise lane.CleanupUnconfirmed(self.LEFT, [500])
        with mock.patch.object(lane, "rescore", leaves):
            code, said = self.run_tier("standard")
        self.ended_at_what_may_still_run(code, said)
        self.assertEqual([name for name, _ in self.regraded], ["gpqa_diamond", "ifbench", "livecodebench"])  # not tried again
        report = self.root / "run/runs/livecodebench/report.json"
        kept = report.read_bytes()
        self.assertEqual(json.loads(kept)["state"], "complete")  # what the run found stays in its folder
        self.continues_to_the_end()
        self.assertEqual((self.asked[3:], report.read_bytes()), (["mrcr", "tau2_retail"], kept))  # graded again, and not asked again
        self.assertEqual([name for name, _ in self.regraded[3:]], ["livecodebench", "mrcr", "tau2_retail"])

    def test_after_a_stop_in_a_regrade_a_later_call_counts_the_score_again_and_it_is_verified_only_if_the_regrade_ran(self):
        """A review's case: the next call cannot regrade. The completed measurement counts again then, and "not verified" is a mark and no gate."""
        plain, signals = lane.rescore, "this Mac does not let Runner end one exact process and no other"

        def leaves(folder, cache, model_code_on_this_machine=None):
            if folder.name == "livecodebench":
                raise lane.CleanupUnconfirmed(self.LEFT, [500])
            return plain(folder, cache, model_code_on_this_machine)

        def refuses(folder, cache, model_code_on_this_machine=None):
            if folder.name == "livecodebench":
                raise lane.HarnessError(signals)
            return plain(folder, cache, model_code_on_this_machine)

        def call(output, rescore=plain):
            with mock.patch.object(lane, "rescore", rescore):
                code, said = self.run_tier("quick", output=output)
            summary = json.loads((self.root / output / "index-report.json").read_text())
            return code, said, summary["index"], next(one for one in summary["components"] if one["component"] == "livecodebench")

        for case, rescore, unprepared, reason in (
                ("the regrade runs", plain, {}, None),
                ("no exact signals", refuses, {}, {"reason": "regrade_failed", "words": "the offline regrade failed: %s" % signals}),
                ("not prepared", plain, {"livecodebench": "could not be prepared: no network"}, {"reason": "regrade_missing", "words": "the offline regrade has not run"})):
            with self.subTest(case=case):
                output = case.replace(" ", "-")
                code, said, total, row = call(output, leaves)
                self.assertEqual((code, row["score"], row["counted"], row["problem"], total["complete"]), (3, None, False, self.LEFT, False), said)
                report = self.root / output / "runs/livecodebench/report.json"
                kept, asked = report.read_bytes(), self.asked.count("livecodebench")
                self.unprepared.update(unprepared)
                code, said, total, row = call(output, rescore)
                self.unprepared.clear()
                self.assertEqual((code, total["complete"], row["score"], row["counted"]), (0, True, self.SHARES["livecodebench"], True), said)
                self.assertEqual((row["verified"], total["verified"], row["not_verified"]), (reason is None, reason is None, [reason] if reason else []))
                self.assertNotIn("may_still_run", (self.root / output / "index-run.json").read_text())
                # Once a regrade can run and matches, the same score is verified.
                code, said, total, row = call(output)
                self.assertEqual((code, row["score"], row["verified"], total["verified"]), (0, self.SHARES["livecodebench"], True, True), said)
                self.assertEqual((report.read_bytes(), self.asked.count("livecodebench")), (kept, asked))  # the first measurement throughout, never asked again

    def test_a_full_run_is_done_when_its_index_is_whatever_becomes_of_what_is_only_shown(self):
        # No Docker for SciCode, MMLU-Pro breaks off, and BBEH mini cannot be prepared: none of them is counted.
        self.docker, self.breaks, self.unprepared = False, {"mmlu_pro": "harness_failed"}, {"bbeh_mini": "could not be prepared: no network"}
        code, said = self.run_tier("full")
        self.assertEqual(self.asked, ["gpqa_diamond", "ifbench", "livecodebench", "mrcr", "tau2_retail", "mmlu_pro"])
        self.assertIn("Docker is not running here, so SciCode is left out. It is only shown beside the index, which does not need it\n", said)
        summary = json.loads((self.root / "run/index-report.json").read_text())
        self.assertEqual((summary["index"]["value"], summary["index"]["complete"], summary["index"]["estimated"], summary["index"]["not_measured"]), (50.0, True, False, []))
        self.assertEqual(summary["setup"]["left_out"], {"scicode": "Docker is not running here"})
        self.assertEqual((code, said.strip().splitlines()[-1]),
                         (0, "complete; a diagnostic did not finish: MMLU-Pro (harness_failed), BBEH mini (could not be prepared: no network)"))
        self.assertIn("INDEX     50.0   (95% interval", said)
        self.assertIn("A diagnostic of this tier is not in this run: SciCode", said)
        # A counted benchmark that breaks off is another matter: the index is partial and the run is not done.
        self.breaks = {"ifbench": "harness_failed"}
        code, said = self.run_tier("standard", output="broken")
        self.assertEqual(code, 2)
        self.assertIn("PARTIAL: missing ifbench", said)

    def test_a_run_whose_page_cannot_be_drawn_goes_on_and_ends_with_its_own_code(self):
        from contextlib import redirect_stderr
        with mock.patch.object(index.capability_index_html, "page", side_effect=TypeError("no number")), redirect_stderr(io.StringIO()):
            code, said = self.run_tier("quick")
        self.assertEqual((code, self.asked), (0, list(index.TIERS["quick"])), said)  # every benchmark was asked, not the first alone
        self.assertEqual(sorted(path.name for path in (self.root / "run").glob("index-report.*")), ["index-report.json", "index-report.txt"])

    def test_without_a_sandbox_coding_is_not_measured_and_the_report_says_what_the_owner_can_do(self):
        self.no_sandbox = ("LiveCodeBench's sandbox is a container here, and it is not prepared; run `infergrade public-benchmark prepare --harness evalscope --livecodebench`. "
                           "That needs Docker. This machine refused its own sandbox (no namespaces). " + index.sandbox.OWN_WAY + ". With Docker running, this command builds that container itself")
        # Asked for by name: refused in a sentence, and nothing is made, fetched or asked.
        code, said = self.run_tier("quick", "--components", "ifbench,livecodebench")
        self.assertEqual((code, self.asked, (self.root / "run").exists()), (2, [], False))
        self.assertEqual(said.strip(), "capability index: LiveCodeBench v6 is graded by running programs that the model wrote, and this machine has no sandbox for them: " + self.no_sandbox)
        # Brought by the tier: left out with the reason, the rest is asked, and the index is an estimate that says what is missing and why.
        code, said = self.run_tier("quick")
        self.assertEqual((code, self.asked), (0, ["gpqa_diamond", "ifbench", "tau2_retail"]))
        self.assertIn("LiveCodeBench v6 is left out and coding is not measured: no sandbox for the programs that the model writes. " + self.no_sandbox, said)
        self.assertTrue(all("model_code" not in request for request in self.requests))  # and nothing ran on the open machine instead
        summary = json.loads((self.root / "run/index-report.json").read_text())
        why = "no sandbox for the model's programs: " + self.no_sandbox
        self.assertEqual(summary["setup"]["left_out"], {"livecodebench": why})
        self.assertEqual((summary["index"]["value"], summary["index"]["categories_measured"], summary["index"]["complete"], summary["index"]["estimated"]),
                         (round((60.0 + 50.0 + 50.0) / 3, 1), 3, True, True))
        self.assertEqual(summary["index"]["not_measured"], ["MRCR (not part of the quick tier)", "Coding (%s)" % why])
        self.assertEqual(summary["index"]["holds"], "3 of the tier's 4 counted components. Not in this run: LiveCodeBench v6")
        text = (self.root / "run/index-report.txt").read_text()
        self.assertIn("            Coding                         -   not measured (LiveCodeBench v6, Terminal-Bench)\n", text)
        self.assertIn("The container is the way on such a machine, or not to measure coding there.", text)
        self.assertNotIn("sysctl", text)
        self.assertIn("With Docker running, this command builds that container itself", __import__("html").unescape((self.root / "run/index-report.html").read_text()))
        # With a sandbox, the same folder goes on with the programs, and the reason is gone from its report.
        self.no_sandbox = None
        code, said = self.run_tier("quick")
        self.assertEqual((code, self.asked[3:]), (0, ["livecodebench"]))
        summary = json.loads((self.root / "run/index-report.json").read_text())
        self.assertEqual((summary["setup"]["left_out"], summary["index"]["not_measured"], summary["index"]["value"]), ({}, ["MRCR (not part of the quick tier)"], 50.0))
        # A sandbox that turns out not to work when the lane tries it leaves the component without a score, in the lane's words, and the run is not done.
        def refuses(request, folder, cache, resume=False, say=None, beside_others=False, go=None):
            raise lane.HarnessError("the sandbox does not let the harness run programs, so nothing can be graded in it: Operation not permitted")
        with mock.patch.object(lane, "run", refuses):
            code, said = self.run_tier("quick", "--components", "livecodebench", output="tried")
        self.assertEqual(code, 2)
        self.assertIn("refused: the sandbox does not let the harness run programs, so nothing can be graded in it: Operation not permitted", said)

    def test_automation_bench_runs_on_request_and_is_shown_with_both_of_its_numbers(self):
        self.SHARES = {**self.SHARES, "automation_bench": 0.25}
        # Named without its option, or its option without its name: refused, as for Terminal-Bench.
        code, said = self.run_tier("quick", "--components", "ifbench,automation_bench")
        self.assertEqual((code, said.strip(), self.asked), (2, "capability index: automation_bench runs only with --automation-bench TASKS", []))
        code, said = self.run_tier("quick", "--automation-bench", "12", "--components", "ifbench")
        self.assertEqual((code, said.strip()), (2, "capability index: --automation-bench was given, but --components leaves out automation_bench. Name it there too, or drop the flag"))
        code, said = self.run_tier("quick", "--automation-bench", "12")
        self.assertEqual((code, self.asked), (0, ["gpqa_diamond", "ifbench", "livecodebench", "tau2_retail", "automation_bench"]))
        # One task at a time on the pinned server, with the context the guide names, room for 50 replies a task, and no second model.
        request = lane.validate_request(self.requests[-1])
        self.assertEqual((request["panel"], request["server"]["mode"], request["server"]["context_tokens"], request["limits"]["output_tokens_per_item"],
                          request["limits"]["total_output_tokens"], "concurrency" in request, "customer" in request, "model_code" in request),
                         ("automation-bench-12-v1", "managed", 65536, 8192, (12 * 50 + 8) * 8192, False, False, False))
        self.assertIsNone(automation.request_problem(request, lane.load_panel("automation-bench-12-v1")))
        summary = json.loads((self.root / "run/index-report.json").read_text())
        row = summary["components"][-1]
        # Its row is the pass rate, 3 of 12, and the share of checks that held rides beside it. Neither is in the index.
        self.assertEqual((row["component"], row["score"], row["passed"], row["questions"], row["diagnostic"], row["counted"], row["also_reported"], row["floor"], row["floor_is"], row["passed_within"]),
                         ("automation_bench", 0.25, 3, 12, True, False, {"partial_credit": 0.625}, 0.0, "doing nothing at all", {}))
        self.assertEqual((summary["index"]["value"], summary["index"]["diagnostics"], summary["index"]["categories"]["tool_use"], summary["index"]["complete"]),
                         (50.0, ["automation_bench"], {"value": 50.0, "components": ["tau2_retail"]}, True))
        self.assertEqual(summary["index"]["beside"], ["Shown beside the index and never counted: AutomationBench 25.0%"])
        self.assertEqual(row["remarks"][:2], ["a diagnostic, shown and never counted: " + index.COMPONENTS["automation_bench"]["why_diagnostic"],
                                              "the benchmark's partial_credit is 62.5%. It is shown here, and pass_rate is the number of this row"])
        self.assertRegex(said, r"AutomationBench +- +25\.0% .* automation-bench-12-v1 ")
        self.assertNotIn("AutomationBench  1024:", said)  # nothing is said per reply of a task
        self.assertIn("  published AutomationBench scores are made on held-out private tasks, and these are the public ones.\n", said)
        # A task is called a task: where many had a reply cut off, and where one ended in a way the lane cannot continue.
        report = report_of("automation_bench", "automation-bench-12-v1", 0.25)
        for item in report["items"][8:]:
            item.update(output_tokens=8192, hit_token_cap=True)
        (self.root / "run/runs/automation_bench/report.json").write_text(json.dumps(report))
        again = index.component_result("automation_bench", "automation-bench-12-v1", self.root / "run/runs/automation_bench", {})
        self.assertIn("4 of 12 tasks had a reply cut off at 8,192 tokens, so the limit may decide this score", again["remarks"])
        self.assertEqual(index.write_report(self.root / "run", summary["setup"], {})["index"]["cut_off_much"], [])  # it is not counted, so the index does not warn of it
        for ending in (automation.SERVER_FAILED, automation.NO_OUTCOME[-1]):
            broken = report_of("automation_bench", "automation-bench-12-v1", 0.25, state="incomplete", outcome=ending)
            (self.root / "run/runs/automation_bench/report.json").write_text(json.dumps(broken))
            self.assertEqual(index.ended_for_good(self.root / "run/runs/automation_bench"), None if ending == automation.SERVER_FAILED else ending)
        code, said = self.run_tier("quick", "--automation-bench", "12")
        self.assertEqual((code, len(self.asked)), (0, 5))  # the index is whole, and the task that cannot be continued is not asked again
        self.assertIn("   not asked again: the harness gave a task no single grade of passed or failed. The lane cannot continue such a run", said)
        self.assertEqual(said.strip().splitlines()[-1], "complete; a diagnostic did not finish: AutomationBench (%s)" % index.ENDINGS[automation.NO_OUTCOME[-1]])
        # Its tools are an environment of their own that needs Python 3.13, and the run prepares it as the lane's own command does.
        mock.patch.stopall()
        with mock.patch.object(lane, "_python_for", side_effect=lane.HarnessError("no Python 3.13")), mock.patch.object(index.sys, "version_info", (3, 12, 4, "final", 0)):
            need = index.harness_python_problem({"automation"}, None, self.root / "cache")
        self.assertTrue(need.startswith("the benchmark tools (AutomationBench) need Python 3.13 to be installed, and the Python that runs this command is 3.12 and there is no python3.13 on the PATH."), need)
        with mock.patch.object(lane, "prepare", return_value=Path("/home")) as harness, mock.patch.object(automation, "prepare") as built:
            self.assertEqual(index.prepare({"automation_bench": "automation-bench-12-v1"}, lambda line: None, self.root / "cache"), {})
        self.assertEqual(([call.kwargs for call in harness.call_args_list], [call.args for call in built.call_args_list]), ([{"name": "automation", "benchmarks": ()}], [(Path("/home"),)]))

    def test_tools_that_only_a_benchmark_beside_the_index_needs_do_not_end_the_run_when_they_cannot_be_installed(self):
        def harness(cache, python, name=None, panels=(), benchmarks=None):
            if name == "automation":
                raise lane.HarnessError("AutomationBench's environment could not be installed: no Python 3.13")
            return Path("/home")

        with mock.patch.object(index, "prepare", PREPARE), mock.patch.object(lane, "prepare", harness), mock.patch.object(automation, "prepare"):
            code, said = self.run_tier("quick", "--automation-bench", "12")
            # The four anchors are asked and the index is whole. AutomationBench, which is only shown, has no score and says why.
            self.assertEqual((code, self.asked), (0, ["gpqa_diamond", "ifbench", "livecodebench", "tau2_retail"]))
            summary = json.loads((self.root / "run/index-report.json").read_text())
            row = next(one for one in summary["components"] if one["component"] == "automation_bench")
            why = "could not be prepared: AutomationBench's environment could not be installed: no Python 3.13"
            self.assertEqual((row["score"], row["problem"], summary["index"]["value"], summary["index"]["complete"]), (None, why, 50.0, True))
            self.assertIn("   AutomationBench " + why, said)
            self.assertIn("refused: " + why, said)
            # Asked for alone and by name, it is all the run was for: the run ends with the reason.
            code, said = self.run_tier("quick", "--automation-bench", "12", "--components", "automation_bench", output="alone")
            self.assertEqual((code, said.strip().splitlines()[-1]), (2, "capability index: AutomationBench's environment could not be installed: no Python 3.13"))
        # Tools that a counted benchmark of the tier needs still end the run: without them there is nothing to ask.
        with mock.patch.object(index, "prepare", PREPARE), mock.patch.object(lane, "prepare", side_effect=lane.HarnessError("no network")):
            code, said = self.run_tier("quick", "--automation-bench", "12", output="none")
        self.assertEqual((code, said.strip().splitlines()[-1]), (2, "capability index: no network"))

    def test_a_benchmark_whose_files_stay_unavailable_is_named_and_the_others_are_asked(self):
        busy = "could not download https://x/BFCL_v4_multi_turn_miss_func.json: HTTP Error 503: Backend.max_conn reached (asked 5 times)"
        wanted = []

        def harness(cache, python, name=None, panels=(), benchmarks=None):
            wanted.extend(benchmarks)
            if "bfcl_single_turn" in benchmarks:
                raise lane.HarnessError(busy)
            return Path("/home")

        with mock.patch.object(index, "prepare", PREPARE), mock.patch.object(lane, "prepare", harness):
            code, said = self.run_tier("quick")
            self.assertEqual((code, len(self.asked), "NOT ASKED" in said, [name for name in wanted if "bfcl" in name]), (0, 4, False, []))
            code, said = self.run_tier("quick", "--bfcl-single-turn", output="with")
            self.assertEqual((code, self.asked[4:]), (0, ["gpqa_diamond", "ifbench", "livecodebench", "tau2_retail"]))
            before = said.split("[1 of ")[0]
            self.assertIn("NOT ASKED in this run: BFCL single-turn", before)
            self.assertIn("   BFCL single-turn could not be prepared: " + busy, before)
            # Asked for alone, there is nothing to ask: the run ends before it fetches a server and a model.
            with mock.patch.object(index, "server_files", side_effect=AssertionError("fetched for nothing")):
                code, said = self.run_tier("quick", "--bfcl-single-turn", "--components", "bfcl_single", output="alone")
            self.assertEqual((code, len(self.asked)), (2, 8))
            self.assertIn("NOT ASKED in this run: BFCL single-turn", said)
            self.assertEqual(said.strip().splitlines()[-1], "capability index: nothing that was asked for could be prepared: BFCL single-turn could not be prepared: " + busy)

    def test_what_is_finished_in_a_folder_is_never_left_out_and_what_was_only_begun_has_no_row_where_it_cannot_be_asked(self):
        code, said = self.run_tier("quick")
        self.assertEqual((code, len(self.asked)), (0, 4))
        value = json.loads((self.root / "run/index-report.json").read_text())["index"]["value"]
        # The folder is continued on a machine without a sandbox, and without room for the customer. Both benchmarks have their scores.
        self.no_sandbox, self.memory = "sandbox-exec is not there", 4.0
        code, said = self.run_tier("quick")
        record, summary = json.loads((self.root / "run/index-run.json").read_text()), json.loads((self.root / "run/index-report.json").read_text())
        self.assertEqual((code, len(self.asked), record["setup"]["left_out"], summary["index"]["value"], summary["index"]["components_counted"]),
                         (0, 4, {}, value, ["gpqa_diamond", "ifbench", "livecodebench", "tau2_retail"]))  # nothing is asked again, and all four scores stand
        self.assertIn("LiveCodeBench v6 is finished in this folder and its score stays. Not asked again here: no sandbox for the programs that the model writes", said)
        self.assertIn("tau2 retail is finished in this folder and its score stays. Not asked again here: no room for the customer model", said)
        self.assertNotIn("is left out", said)
        self.assertNotIn("Coding (", " ".join(summary["index"]["not_measured"]))
        # A folder that an earlier version left with such an entry loses it on the next call.
        record["setup"]["left_out"] = {"livecodebench": "no sandbox for the model's programs: none"}
        (self.root / "run/index-run.json").write_text(json.dumps(record))
        self.assertEqual((self.run_tier("quick")[0], json.loads((self.root / "run/index-run.json").read_text())["setup"]["left_out"]), (0, {}))
        # Named with --components, a finished benchmark that this machine cannot ask is no refusal either: there is nothing to ask.
        code, said = self.run_tier("quick", "--components", "gpqa_diamond,livecodebench")
        self.assertEqual((code, "its score stays" in said), (0, True))

        # Another folder: LiveCodeBench found the machine busy and gave up, so it has a row without a score and a note of that.
        self.no_sandbox, self.memory, due = None, 64.0, []

        def busy(say, shared=False):
            due.append(len(self.asked))
            return "another local model server or benchmark is running" if len(due) == 3 else None

        with mock.patch.object(index, "wait_until_free", busy):
            code, said = self.run_tier("quick", output="begun")
        rows = {one["component"]: one for one in json.loads((self.root / "begun/index-report.json").read_text())["components"]}
        self.assertEqual((code, rows["livecodebench"]["gave_up"], rows["livecodebench"]["score"], "tau2_retail" in rows), (2, True, None, True))
        # Before the next call the sandbox is gone. LiveCodeBench is left out with that reason: its row and its note go, the index is an
        # estimate without coding, and the run ends as done instead of saying for ever that the machine stayed busy.
        self.no_sandbox = "sandbox-exec is not there"
        code, said = self.run_tier("quick", output="begun")
        record, summary = json.loads((self.root / "begun/index-run.json").read_text()), json.loads((self.root / "begun/index-report.json").read_text())
        self.assertEqual((code, [one["component"] for one in summary["components"]], list(record["setup"]["panels"]), sorted(record["notes"]), list(record["setup"]["left_out"])),
                         (0, ["gpqa_diamond", "ifbench", "tau2_retail"], ["gpqa_diamond", "ifbench", "tau2_retail"], ["gpqa_diamond", "ifbench", "tau2_retail"], ["livecodebench"]))
        self.assertEqual((any(one.get("gave_up") for one in summary["components"]), summary["index"]["complete"], summary["index"]["estimated"]), (False, True, True))
        self.assertIn("LiveCodeBench v6 is left out and coding is not measured: no sandbox for the programs that the model writes.", said)
        self.assertNotIn("stayed busy", said)
        # With a sandbox again it is asked, and the index is whole.
        self.no_sandbox = None
        code, said = self.run_tier("quick", output="begun")
        record = json.loads((self.root / "begun/index-run.json").read_text())
        self.assertEqual((code, self.asked[-1], "livecodebench" in record["setup"]["panels"], record["setup"]["left_out"]), (0, "livecodebench", True, {}))

    def test_a_run_tells_a_report_that_contradicts_its_files_from_a_regrade_that_could_not_be_done(self):
        fails = {"ifbench": lane.REGRADE_CONTRADICTED, "gpqa_diamond": lane.REGRADE_NOT_RUN}

        def lane_rescore(folder, cache, model_code_on_this_machine=None):  # as the lane's: it leaves what it raises, and removes it when it ends with grades
            self.regraded.append(folder.name)
            report, note = json.loads((folder / "report.json").read_text()), folder / lane.REGRADE_FAILED
            if folder.name in fails:
                note.write_text(json.dumps({"identity_sha256": report["identity_sha256"], "report_sha256": lane._digest(report), "kind": fails[folder.name], "reason": "said"}))
                raise lane.RescoreError("said", fails[folder.name])
            note.unlink() if note.is_file() else None
            return regraded(folder)

        def rows():
            return {one["component"]: (one["regrade"], one["counted"]) for one in json.loads((self.root / "run/index-report.json").read_text())["components"]}

        with mock.patch.object(lane, "rescore", lane_rescore):
            self.assertEqual(self.run_tier("quick")[0], 2)  # the index lacks a score that is in doubt
            self.assertEqual((rows()["ifbench"], rows()["gpqa_diamond"], rows()["tau2_retail"]), (("contradicted", False), ("failed: said", True), ("matches", True)))
            # The same command tries both again. That a regrade could now not be done does not take the doubt away.
            self.regraded.clear()
            fails.update(ifbench=lane.REGRADE_NOT_RUN)
            self.assertEqual(self.run_tier("quick")[0], 2)
            self.assertEqual((sorted(self.regraded), rows()["ifbench"]), (["gpqa_diamond", "ifbench"], ("contradicted", False)))
            # A regrade that ends with grades does.
            fails.clear()
            self.assertEqual(self.run_tier("quick")[0], 0)
            self.assertEqual((rows()["ifbench"], rows()["gpqa_diamond"]), (("matches", True), ("matches", True)))

    def test_a_regrade_of_programs_that_differs_is_made_once_more_and_never_takes_the_score_out(self):
        answers = {"livecodebench": ["differs", "matches"]}

        def lane_rescore(folder, cache, model_code_on_this_machine=None):
            self.regraded.append(folder.name)
            how = (answers.get(folder.name) or ["matches"]).pop(0) if answers.get(folder.name) else "matches"
            asked = lane.load_panel(index.TIERS["quick"][folder.name])["item_ids"]
            found = {**regraded(folder, identical=how == "matches"), "items": len(asked),
                     "metrics": {index.COMPONENTS[folder.name]["metric"]: {"harness_regrade_mismatches": [] if how == "matches" else [str(asked[0]), str(asked[20])]}}}
            (folder / "rescore.json").write_text(json.dumps(found))
            return found

        def coding():
            summary = json.loads((self.root / "run/index-report.json").read_text())
            return next(one for one in summary["components"] if one["component"] == "livecodebench"), summary["index"]

        with mock.patch.object(lane, "rescore", lane_rescore):
            # The first regrade gives other grades on two programs. The score stays counted and the index whole: the run ends as done.
            code, said = self.run_tier("quick")
            row, found = coding()
            self.assertEqual((code, row["counted"], row["regrade"], row["verified"], found["complete"], found["components_counted"], found["verified"]),
                             (0, True, "differs", False, True, ["gpqa_diamond", "ifbench", "livecodebench", "tau2_retail"], False))
            self.assertEqual({key: row["regrade_differs_on"][key] for key in ("harness", "of", "programs", "regrades")}, {"harness": 2, "of": 30, "programs": True, "regrades": 1})
            words = ("the offline regrade gave other grades than the run: the harness's own regrade on 2 of 30 questions. The model's programs are run again for a regrade, "
                     "and the run's own grade stays counted. The next `run` grades them once more")
            self.assertEqual((row["not_verified"], words in row["remarks"]), ([{"reason": "regrade_differs", "words": words}], True))
            self.assertNotIn("NOT COUNTED", said)
            self.assertIn("ok, regrade differs", said)
            self.assertEqual((found["regrade_once_differed"], "earlier_regrade_differed_on" in row), (["livecodebench"], False))
            # The same command again grades the programs once more, and only them. This time the grades are the run's own. That is said, and does
            # not make the score verified: two gradings of the same answers disagreed.
            self.regraded.clear()
            code, said = self.run_tier("quick")
            row, found = coding()
            self.assertEqual((code, self.regraded, row["regrade"], row["verified"], row["earlier_regrade_differed_on"], found["verified"]), (0, ["livecodebench"], "matches", False, 2, False))
            words = "an earlier offline regrade gave other grades than the run on 2 questions, and a later one gave the run's own. Why is not known"
            self.assertEqual((row["counted"], row["score"], row["not_verified"], words in row["remarks"], found["regrade_once_differed"], [why["reason"] for why in found["not_verified"]]),
                             (True, 0.4, [{"reason": "regrade_once_differed", "words": words}], True, ["livecodebench"], ["regrade_once_differed"]))
            self.assertIn("the regrade gave other grades than the run. The programs are graded once more, and the first regrade stays on record", said)
            self.assertNotIn("either way", said + json.dumps(row))
            # And that is the end of it: a third call grades nothing. The mark stays, also where the file of the first regrade is lost.
            self.regraded.clear()
            self.assertEqual((self.run_tier("quick")[0], self.regraded), (0, []))
            (self.root / "run/runs/livecodebench" / index.EARLIER_REGRADE).unlink()
            for command in (lambda: self.run_tier("quick"), lambda: self.said("report", "--output", self.root / "run")):
                command()
                row, found = coding()
                self.assertEqual((self.regraded, row["regrade"], row["earlier_regrade_differed_on"], row["verified"], found["verified"]), ([], "matches", 2, False, False))

            # A run that is killed while it grades again has not lost that the first regrade differed.
            answers["livecodebench"] = ["differs"]
            self.run_tier("quick", output="cut")
            with mock.patch.object(lane, "rescore", side_effect=lambda folder, *_, **__: (lane_rescore(folder, None), (_ for _ in ()).throw(KeyboardInterrupt()))):
                self.assertEqual(self.run_tier("quick", output="cut")[0], 3)
            self.regraded.clear()
            self.run_tier("quick", output="cut")
            row = next(one for one in json.loads((self.root / "cut/index-report.json").read_text())["components"] if one["component"] == "livecodebench")
            self.assertEqual((self.regraded, row["regrade"], row["earlier_regrade_differed_on"], row["verified"]), ([], "matches", 2, False))

            # In another folder both regrades differ. The second is the last, the score stays counted, and the report says so.
            answers["livecodebench"] = ["differs", "differs"]
            self.run_tier("quick", output="twice")
            self.regraded.clear()
            for _ in range(2):
                code, said = self.run_tier("quick", output="twice")
            row = next(one for one in json.loads((self.root / "twice/index-report.json").read_text())["components"] if one["component"] == "livecodebench")
            self.assertEqual((code, self.regraded, row["counted"], row["regrade_differs_on"]["regrades"]), (0, ["livecodebench"], True, 2))
            self.assertIn("on 2 of 30 questions, in two regrades. The model's programs are run again for a regrade, and the run's own grade stays counted", row["not_verified"][0]["words"])
            self.assertNotIn("The next `run`", row["not_verified"][0]["words"])
            # The run's report says which programs its own time limit had stopped: of the two that differed, here one.
            report = json.loads((self.root / "twice/runs/livecodebench/report.json").read_text())
            report["items"][0]["program_ended"] = "out_of_time"
            (self.root / "twice/runs/livecodebench/report.json").write_text(json.dumps(report))
            for name in ("rescore.json", index.EARLIER_REGRADE):
                saved = json.loads((self.root / "twice/runs/livecodebench" / name).read_text())
                (self.root / "twice/runs/livecodebench" / name).write_text(json.dumps({**saved, "report_sha256": lane._digest(report)}))
            row = index.component_result("livecodebench", index.TIERS["quick"]["livecodebench"], self.root / "twice/runs/livecodebench", {})
            self.assertEqual((row["regrade_differs_on"]["stopped_by_the_time_limit_in_the_run"], row["regrade_differs_on"]["items"]),
                             (1, sorted(str(name) for name in (lane.load_panel(index.TIERS["quick"]["livecodebench"])["item_ids"][0], lane.load_panel(index.TIERS["quick"]["livecodebench"])["item_ids"][20]))))
            self.assertIn("The time limit of their tests had stopped 1 of those programs in the run", row["not_verified"][0]["words"])

            # A benchmark that is graded by comparing answers is another matter: there a regrade that differs is not made again, and takes the score out.
            answers["gpqa_diamond"] = ["differs", "matches"]
            self.run_tier("quick", output="answers")
            self.regraded.clear()
            code, said = self.run_tier("quick", output="answers")
            row = next(one for one in json.loads((self.root / "answers/index-report.json").read_text())["components"] if one["component"] == "gpqa_diamond")
            self.assertEqual((code, self.regraded, row["counted"], row["regrade"], "programs" in row["regrade_differs_on"]), (2, [], False, "differs", False))
            self.assertIn("GPQA Diamond     NOT COUNTED: the offline regrade gave other grades than the run: the harness's own regrade on 2 of 50 questions", said)
            # Regraded by hand, which replaces the lane's file, and now with the run's grades: counted again, as any regrade that matches, and never verified.
            regraded(self.root / "answers/runs/gpqa_diamond")
            for command in (lambda: self.said("report", "--output", self.root / "answers"), lambda: self.run_tier("quick", output="answers")):
                command()
                summary = json.loads((self.root / "answers/index-report.json").read_text())
                row = summary["components"][0]
                self.assertEqual((row["regrade"], row["counted"], row["earlier_regrade_differed_on"], row["verified"], summary["index"]["verified"], summary["index"]["regrade_once_differed"]),
                                 ("matches", True, 2, False, False, ["gpqa_diamond"]))

    def test_no_row_whose_regrade_differs_is_counted_without_saying_that_programs_were_run_again(self):
        """What a reader of the report relies on, for every benchmark and every way in which a folder can say that its regrade differed."""
        for tier in index.TIERS:
            for how in ("file", "note", "both"):
                noted = {name: {"outcome": "finished", "regrade": "differs", "problem": None} for name in index.TIERS[tier]} if how != "file" else {}
                folder, _ = self.made("%s-%s" % (tier, how), tier)
                for component in index.TIERS[tier]:
                    place = folder / "runs" / component
                    regraded(place, identical=False) if how != "note" else (place / "rescore.json").unlink()
                for row in index.write_report(folder, self.setup_of(tier, label="m"), noted)["components"]:
                    programs = (row.get("regrade_differs_on") or {}).get("programs") is True
                    self.assertEqual((row["regrade"], row["verified"], [why["reason"] for why in row["not_verified"]]), ("differs", False, ["regrade_differs"]), row["component"])
                    self.assertEqual(row["counted"], programs and not row["diagnostic"], row["component"])
                    self.assertEqual(programs, row["component"] in ("livecodebench", "scicode"))

    def test_a_folder_stays_a_run_of_the_definition_it_began_under(self):
        self.breaks["ifbench"] = "wall_time_limit"
        self.assertEqual(self.run_tier("quick")[0], 2)
        path = self.root / "run/index-run.json"
        saved = json.loads(path.read_text())
        self.assertEqual(saved["setup"]["definition"], {"index": index.INDEX, "sha256": index.DEFINITION["sha256"]})
        earlier = {"index": "capability-index-v1.0-candidate.0", "sha256": "0" * 64}
        self.breaks.clear()
        for held, found in ((earlier, (earlier["index"], "the_run")), (None, (index.INDEX, "an_earlier_report"))):
            saved["setup"].pop("definition", None)
            path.write_text(json.dumps({**saved, "setup": {**saved["setup"], **({"definition": held} if held else {})}}))
            if not held:  # a folder of a version that recorded none, with that version's report
                report = json.loads((self.root / "run/index-report.json").read_text())
                del report["asked_under"]
                (self.root / "run/index-report.json").write_text(json.dumps(report))
            self.assertEqual(self.run_tier("quick")[0], 0)
            self.assertEqual(json.loads(path.read_text())["setup"].get("definition"), held)
            now = json.loads((self.root / "run/index-report.json").read_text())["asked_under"]
            self.assertEqual((now["index"], now["known_from"]), found)

    def test_a_run_of_what_is_only_shown_says_that_it_counts_nothing_and_a_shared_machine_is_said_on_the_page_too(self):
        folder, summary = self.made("shown", "full", components=("mmlu_pro", "bbeh_mini"))
        self.assertEqual((summary["index"]["value"], summary["index"]["holds"], summary["index"]["components_missing"]), (None, "no counted component in this run", []))
        # A counted benchmark without a score is still named as missing.
        partly = self.made("partly", "quick", components=("gpqa_diamond",), reports={"gpqa_diamond": report_of("gpqa_diamond", "gpqa-diamond-50-v1", state="incomplete", outcome="wall_time_limit")})[1]
        self.assertEqual(partly["index"]["holds"], "PARTIAL: missing gpqa_diamond")
        caveat = "This run shared the machine with other work on other cards. Its scores stand, its times and speeds are no timing evidence."
        alone, shared = self.made("alone", "quick")[0], self.made("beside", "quick", shared_machine=True)[0]
        self.assertEqual([caveat in (one / name).read_text() for one in (alone, shared) for name in ("index-report.txt", "index-report.html")], [False, False, True, True])

    def test_a_machine_with_little_memory_and_no_sandbox_still_has_an_index_of_what_it_can_ask(self):
        self.no_sandbox, self.memory = "LiveCodeBench's sandbox needs /usr/bin/sandbox-exec, which this Mac does not have", 4.0
        code, said = self.run_tier("quick")
        self.assertEqual((code, self.asked), (0, ["gpqa_diamond", "ifbench"]))
        summary = json.loads((self.root / "run/index-report.json").read_text())
        self.assertEqual(sorted(summary["setup"]["left_out"]), ["livecodebench", "tau2_retail"])
        self.assertEqual((summary["index"]["value"], summary["index"]["categories_measured"], summary["index"]["estimated"], summary["setup"].get("customer") is not None), (55.0, 2, True, False))
        self.assertEqual([line.split(" (")[0] for line in summary["index"]["not_measured"]], ["MRCR", "Coding", "Tool use"])


class DefinitionTests(MadeUpRuns):
    """The current definition, capability-index-v1.0-candidate.16: what it counts and where it asks it, and what it says of itself."""

    COUNTED = ["gpqa_diamond", "mmlu_pro", "ifbench", "livecodebench", "tau2_retail"]
    SHOWN = ["mrcr", "bbeh_mini", "scicode"]  # asked in a tier, shown and never counted
    EXTENSION = ["terminal_bench", "terminal_bench_4"]  # asked on request, reported beside the index, in no tier

    def test_each_tier_asks_with_the_reply_limits_that_the_definition_lists_for_it(self):
        found = definition.load()
        self.assertEqual(found["reply_limits"]["by_tier"], {"quick": {"limits": [8192, 32768], "one_limit_where_it_fits": True, "most_at_once": 16, "sampling_on_card": "where_the_sampler_is_plain"}, "standard": {"limits": [8192, 32768, 65536], "most_at_once": 16, "sampling_on_card": "where_the_sampler_is_plain"},
                                                                   "full": {"most_at_once": 16, "sampling_on_card": "where_the_sampler_is_plain"}})
        ladders = {tier: {name: definition.ladder(found, name, tier) for name in ("gpqa_diamond", "livecodebench", "mrcr", "bbeh_mini", "tau2_retail", "scicode")} for tier in found["tiers"]}
        self.assertEqual(ladders, {
            # Quick stops at 32,768. A benchmark whose own last limit is lower stops there, and one of many replies keeps its one limit.
            "quick": {"gpqa_diamond": [8192, 32768], "livecodebench": [8192, 32768], "mrcr": [8192, 32768], "bbeh_mini": [8192, 32768], "tau2_retail": [8192], "scicode": [16384]},
            "standard": {"gpqa_diamond": [8192, 32768, 65536], "livecodebench": [8192, 32768, 65536], "mrcr": [8192, 32768], "bbeh_mini": [8192, 32768], "tau2_retail": [8192], "scicode": [16384]},
            # Full names no list, so it doubles up to each benchmark's last limit, as every tier of candidate.6 did.
            "full": {"gpqa_diamond": [8192, 16384, 32768, 65536], "livecodebench": [8192, 16384, 32768, 65536], "mrcr": [8192, 16384, 32768], "bbeh_mini": [8192, 16384, 32768],
                     "tau2_retail": [8192], "scicode": [16384]}})
        self.assertEqual([definition.one_limit(found, tier) for tier in ("quick", "standard", "full")], [True, False, False])
        earlier = definition.load(CANDIDATE_6)  # which lists nothing: every tier doubles
        self.assertEqual({definition.ladder(earlier, "gpqa_diamond", tier)[-1] for tier in earlier["tiers"]} | {len(definition.ladder(earlier, "gpqa_diamond", "quick"))}, {65536, 4})
        self.assertFalse(any(definition.one_limit(earlier, tier) for tier in earlier["tiers"]))
        # The run reads them from there: for a tier, for --reply-limit, which fixes one benchmark, and into the lane's request.
        import argparse
        quick, full = argparse.Namespace(tier="quick", reply_limit=None), argparse.Namespace(tier="full", reply_limit=["gpqa_diamond=16384"])
        self.assertEqual((index.reply_ladders(quick)["gpqa_diamond"], index.reply_ceilings(quick)["mrcr"], "tau2_retail" in index.reply_ladders(quick)), ([8192, 32768], 32768, False))
        self.assertEqual(("gpqa_diamond" in index.reply_ladders(full), index.reply_ladders(full)["mmlu_pro"], index.reply_ceilings(full)["bbeh_mini"]), (False, [8192, 16384, 32768, 65536], 32768))
        self.assertEqual((index.lists_its_limits("quick"), index.lists_its_limits("standard"), index.lists_its_limits("full")), (True, True, False))
        model = index.MODELS["minicpm5-15b-a2.5b"]
        listed = lane.validate_request(index.request_for("gpqa_diamond", "gpqa-diamond-50-v1", model, FOUND, "cuda", 4, 1, 8192, 12, ceiling=32768, ladder=[8192, 32768]))
        from infergrade import public_harness_escalate as escalate
        self.assertEqual((listed["escalation"], escalate.limits_of(listed), listed["server"]["context_tokens"]), ({"ceiling_tokens": 32768, "limits": [8192, 32768]}, [8192, 32768], 8192 + index.PROMPT_ROOM))
        # The budget of tokens is for every limit together: a reply that never ends is written at each.
        self.assertEqual(listed["limits"]["total_output_tokens"], (50 + 8) * (8192 + 32768))
        # Asked once with the last limit: one fixed limit, no escalation, and each question's context is the last limit's.
        once = lane.validate_request(index.request_for("gpqa_diamond", "gpqa-diamond-50-v1", model, FOUND, "cuda", 4, 1, 32768, 12))
        self.assertEqual(("escalation" in once, once["concurrency"], once["server"]["context_tokens"]), (False, 4, 32768 + index.PROMPT_ROOM))
        # When that is tried first: where the tier's definition says so, on NVIDIA cards, several at once, for a benchmark that is asked several at once.
        self.assertEqual([index.asks_once_first(*case) for case in (("gpqa_diamond", "quick", "cuda", 4), ("gpqa_diamond", "quick", "cuda", 1), ("gpqa_diamond", "quick", "metal", 4),
                                                                    ("gpqa_diamond", "standard", "cuda", 4), ("livecodebench", "quick", "cuda", 4), ("tau2_retail", "quick", "cuda", 4))], [True, False, False, False, True, False])
        self.assertEqual([definition.most_at_once(found, tier) for tier in found["tiers"]] + [definition.most_at_once(earlier, "quick")], [16, 16, 16, None])
        self.assertEqual([index.last_limit(*case) for case in (("gpqa_diamond", "quick"), ("tau2_retail", "quick"), ("gpqa_diamond", "standard"), ("gpqa_diamond", None))], [32768, 8192, 65536, None])
        # A definition whose list is no list of rising limits, or names a tier that it does not have, is refused.
        for by_tier in ({"full": {}}, {"full": {"limits": []}}, {"full": {"most_at_once": 1}}, {"quick": {"limits": [8192]}}, {"quick": {"limits": [32768, 8192]}}, {"quick": {"limits": [8192, 8192]}}, {"quick": {"limits": [8192, "32768"]}},
                        {"quickest": {"limits": [8192, 32768]}}, {"quick": {"limits": [8192, 32768], "one_limit_where_it_fits": "yes"}}, {"quick": {"limits": [8192, 32768], "factor": 2}}, {"quick": [8192, 32768]},
                        {"quick": {"limits": [8192, 32768], "most_at_once": 1}}, {"quick": {"limits": [8192, 32768], "most_at_once": 17}}, {"quick": {"limits": [8192, 32768], "most_at_once": True}},
                        {"quick": {"limits": [8192, 32768], "sampling_on_card": True}}, {"quick": {"limits": [8192, 32768], "sampling_on_card": "always"}}):
            changed = {**{key: value for key, value in found.items() if key != "sha256"}, "reply_limits": {**found["reply_limits"], "by_tier": by_tier}}
            self.assertIn("reply limits of the tier", definition.problem_in(changed, found["index"]), by_tier)
        # Where the setup of a run says what it asks with: listed, or from before lists the last limit and the factor.
        from infergrade import capability_index_batches as batches
        before = {"reply_limits": {"gpqa_diamond": 8192, "tau2_retail": 8192}, "reply_ceilings": {"gpqa_diamond": 65536}, "escalation": {"factor": 2, "by_the_lane": True}}
        self.assertEqual((batches.planned_limits(before, "gpqa_diamond"), batches.planned_limits(before, "tau2_retail")), ([8192, 16384, 32768, 65536], [8192]))
        self.assertEqual(batches.planned_limits({**before, "reply_ladders": {"gpqa_diamond": [8192, 65536]}}, "gpqa_diamond"), [8192, 65536])
        self.assertEqual(batches.planned_limits({**before, "escalation": {"factor": 2, "by_the_lane": False}}, "gpqa_diamond"), [8192])  # a lane that did not escalate asked with the first alone
        one = {"model": {"label": "m", "sampler": {"settings": {"temperature": 1.0}}}, "protocol": "reference_v1", **before}
        self.assertTrue(batches.same_run_setup(one, {**one, "reply_ladders": {"gpqa_diamond": [8192, 16384, 32768, 65536]}}))
        self.assertFalse(batches.same_run_setup(one, {**one, "reply_ladders": {"gpqa_diamond": [8192, 32768, 65536]}}))  # every limit decides
        self.assertFalse(batches.same_run_setup(one, {**one, "reply_limits": {"gpqa_diamond": 65536}, "reply_ceilings": {}}))
        self.assertFalse(batches.same_run_setup(one, {**one, "reply_ceilings": {}}))  # a fixed first limit is not that
        self.assertFalse(batches.same_run_setup(one, {**one, "reply_ceilings": {"gpqa_diamond": 32768}}))

    def test_the_card_samples_for_a_plain_sampler_only_and_candidate_9_asks_for_every_model(self):
        found, before = definition.load(), definition.load("capability-index-v1.0-candidate.9")
        plain = lane.sampler({"protocol": index.PROTOCOL, "sampler": index.MODELS["spark-x2.6-4b"]["sampler"]})
        self.assertEqual(definition.samples_on_card(found, "quick", plain), (True, "the_tier_asks_where_the_sampler_is_plain"))
        others = [{"top_k": 50}, {"top_k": 1}, {"repeat_penalty": 1.1}, {"repeat_penalty": 0.9}, {"frequency_penalty": 0.1}, {"presence_penalty": -0.5}, {"dry_multiplier": 0.5},
                  {"mirostat": 2}, {"xtc_probability": 0.1}]
        for other in others:
            self.assertEqual(definition.samples_on_card(found, "quick", {**plain, **other}), (False, "the_models_sampler_has_top_k_or_a_penalty"), other)
            self.assertEqual(definition.samples_on_card(before, "quick", {**plain, **other}), (True, "the_tier_asks_where_it_works"), other)
        self.assertTrue(definition.samples_on_card(found, "quick", {**plain, "temperature": 0.3, "top_p": 0.8, "min_p": 0.05})[0])
        self.assertFalse(definition.samples_on_card(found, "quick", {"temperature": 1.0})[0])  # a top-k that is not named is the server's own, which is on
        for tier in ("standard", "full"):  # since candidate.12
            self.assertEqual(definition.samples_on_card(found, tier, plain), (True, "the_tier_asks_where_the_sampler_is_plain"))
            self.assertEqual(definition.samples_on_card(found, tier, {**plain, "top_k": 50}), (False, "the_models_sampler_has_top_k_or_a_penalty"))
            for old in (before, definition.load("capability-index-v1.0-candidate.11")):
                self.assertEqual(definition.samples_on_card(old, tier, plain), (False, "the_tier_does_not_ask_for_it"))
        self.assertIn("; sampling on the card where that works\n", definition.described(before))

    def test_the_run_asks_what_the_definition_says(self):
        found = definition.load()
        self.assertEqual((definition.CURRENT, found["index"], index.INDEX, index.PROTOCOL), ("capability-index-v1.0-candidate.16",) * 3 + ("reference_v1",))
        self.assertEqual(index.index_of([])["definition_sha256"], found["sha256"])
        sizes = {tier: {name: index.size_of(name, panel) for name, panel in panels.items()} for tier, panels in index.TIERS.items()}
        self.assertEqual(sizes, {
            "quick": {"gpqa_diamond": 50, "mmlu_pro": 50, "ifbench": 30, "livecodebench": 30},
            "standard": {"gpqa_diamond": 100, "mmlu_pro": 100, "ifbench": 90, "mrcr": 48, "livecodebench": 90, "tau2_retail": 36},
            "full": {"gpqa_diamond": 198, "mmlu_pro": 200, "ifbench": 300, "mrcr": 98, "livecodebench": 168, "tau2_retail": 114, "bbeh_mini": 115, "scicode": 83}})
        self.assertEqual((index.expected(), index.NOT_IN_THIS_RUN), (self.COUNTED, {}))
        self.assertEqual([name for name, spec in index.COMPONENTS.items() if spec.get("diagnostic") and any(name in panels for panels in index.TIERS.values())], self.SHOWN)
        # Reasoning and knowledge counts two benchmarks, and every other category one: coding is LiveCodeBench alone, in every tier.
        self.assertEqual({category: [name for name in self.COUNTED if index.COMPONENTS[name]["category"] == category] for category in index.CATEGORIES},
                         {"reasoning_and_knowledge": ["gpqa_diamond", "mmlu_pro"], "context_and_instructions": ["ifbench"], "coding": ["livecodebench"], "tool_use": ["tau2_retail"]})
        # What each tier leaves out of the index: nothing but, in the quick tier, tau2 retail. So only a quick index is an estimate.
        self.assertEqual({tier: (definition.left_out_by(found, tier), definition.shown_by(found, tier)) for tier in index.TIERS},
                         {"quick": (["tau2_retail"], []), "standard": ([], []), "full": ([], [])})
        tools = index.COMPONENTS["tau2_retail"]
        self.assertEqual((tools["counted_from"], bool(tools.get("diagnostic")), [index.too_few("tau2_retail", panel) for panel in ("tau2-retail-12-v1", index.TIERS["standard"]["tau2_retail"])]), (36, False, [True, False]))
        self.assertIn("a 1.7B model passed 10 of 12 where a 35B model passed 6", tools["shown_below_that_because"])
        # OpenAI's MRCR is shown since this definition, with the reason, and the quick tier still does not ask it.
        recall = index.COMPONENTS["mrcr"]
        self.assertEqual((recall["name"], recall["diagnostic"], "mrcr" in index.TIERS["quick"]), ("OpenAI MRCR", True, False))
        for words in ("by the retirement rule", "a 4B model scored 20.7% against a floor of 0.19"):
            self.assertIn(words, recall["why_diagnostic"])
        self.assertIn("published by Google DeepMind on 19 Feb 2026", recall["note"])
        # Terminal-Bench is the extension: two benchmarks of agent tasks, asked on request, in no tier, never counted and in no list of the index's.
        self.assertEqual((index.extension_names(), [index.agent_benchmark(name) for name in self.EXTENSION], [index.agent_prefix(name) for name in self.EXTENSION]),
                         (self.EXTENSION, ["terminal-bench-2.1", "terminal-bench-4.1"], ["terminal-bench-2.1:", "terminal-bench-4.1:"]))
        for name in self.EXTENSION:
            spec = index.COMPONENTS[name]
            self.assertEqual((spec["diagnostic"], spec["agent"], spec["needs_docker"], spec["context"], spec["reply"], spec["turns"], spec["floor"], any(name in panels for panels in index.TIERS.values())),
                             (True, True, True, 65536, 8192, 100, 0.0, False), name)
            self.assertNotIn(name, index.expected())
        held = found["extension"]
        self.assertEqual((held["question"], {name: (one["benchmark"], one["samples"], one["pointless_under"]) for name, one in held["components"].items()}),
                         ("What can it do on long agent tasks in a terminal?", {"terminal_bench": ("terminal-bench-2.1", ["sample_12", "sample_30"], "about 8B"),
                                                                                "terminal_bench_4": ("terminal-bench-4.1", ["sample_6", "sample_12"], "about 25B")}))
        for name, one in held["components"].items():  # every sample is one the lane's pinned task list has
            self.assertLessEqual(set(one["samples"]), set(index.agent_tasks.samples(index.agent_pins(name))), name)
        for words in ("never averaged into the index", "not averaged with each other"):
            self.assertIn(words, held["what"])
        self.assertIn("there is no automatic gate", held["look_first"])
        for name in held["components"]:  # why it is pointless for smaller models is said, in the definition's own words
            self.assertGreater(len(held["components"][name]["why"].split()), 5, name)
        self.assertIn("outside the lane's network guard", held["components"]["terminal_bench_4"]["not_comparable"])
        self.assertEqual((index.COMPONENTS["terminal_bench_4"]["free_disk_gb"], found["on_request"]["terminal_bench"]["flag"], found["on_request"]["terminal_bench_4"]["flag"]),
                         (60, "--terminal-bench TASKS", "--extension BENCHMARK:TASKS"))
        self.assertIn("Models under about 8B pass almost none of its tasks", index.COMPONENTS["terminal_bench"]["note"])
        # AutomationBench stays on request, and its entry says what would bring it to a counted place, and that it cannot be batched.
        path = " ".join(found["components"]["automation_bench"]["path_to_counted"])
        for words in ("llama.cpp upstream", "prepared and not yet posted", "from AutomationBench 1.0.5 to 1.0.6, the version that seven recent cards cite", "prebuilt, pinned wheel",
                      "a small, a mid-sized and a large model and scored on partial credit", "takes a seed and a number of tasks for each domain", "cannot be cut into batches"):
            self.assertIn(words, path)
        self.assertEqual(sorted(found["on_request"]), ["automation_bench", "bfcl", "bfcl_single", "terminal_bench", "terminal_bench_4"])
        self.assertIn("it passed no task with a 4B model, its tools need a C++ compiler", index.COMPONENTS["automation_bench"]["why_diagnostic"])
        self.assertEqual(set(index.RUN_ORDER), set(index.COMPONENTS))
        self.assertLess(max(index.RUN_ORDER.index(name) for name in self.COUNTED), min(index.RUN_ORDER.index(name) for name in self.SHOWN))  # what counts is asked first
        # MMLU-Pro's floor is named for every panel a run can have asked, and is what each batch's own file says.
        for panel, floor in found["components"]["mmlu_pro"]["floor_by_panel"].items():
            self.assertEqual(lane._load(ROOT / "runtime/public_harness/panels" / (panel + ".json")).get("floor", floor), floor, panel)
            self.assertEqual(index.floor_of("mmlu_pro", panel), floor)
        self.assertLessEqual({panels["mmlu_pro"] for panels in index.TIERS.values()}, set(found["components"]["mmlu_pro"]["floor_by_panel"]))
        self.assertEqual([index.floor_of("tau2_retail", panel) for panel in ("tau2-retail-12-v1", *(index.TIERS[tier]["tau2_retail"] for tier in ("standard", "full")))], [0.0, 3 / 36, 7 / 114])
        # What changed is said with its evidence, the earlier entries are as they were, and the equal weights are a known limit.
        for words in ("35B 80.0%, 30B 73.5%, 4B 57.5%, 1.7B 54.0%", "16 of 112 releases cite it", "23 of 112 releases cite Terminal-Bench 2.1", "a 1.7B model passed 10 of 12 where a 35B model passed 6",
                      "IFBench alone, in every tier", "Terminal-Bench leaves the index and becomes the extension", "So coding counts LiveCodeBench v6 alone",
                      "Corrected in place on the day it was written, 24 Dec 2026, before any run named it"):
            self.assertIn(words, found["changes"]["candidate.6"])
        self.assertEqual({name: text for name, text in found["changes"].items() if name not in ("candidate.6", "candidate.7", "candidate.8", "candidate.9", "candidate.10", "candidate.11", "candidate.12", "candidate.13", "candidate.14", "candidate.15", "candidate.16")}, definition.load(CANDIDATE_5)["changes"])
        self.assertEqual({name: text for name, text in found["changes"].items() if name not in ("candidate.7", "candidate.8", "candidate.9", "candidate.10", "candidate.11", "candidate.12", "candidate.13", "candidate.14", "candidate.15", "candidate.16")}, definition.load(CANDIDATE_6)["changes"])
        self.assertTrue(any("Weights are equal by category" in limit and "30 to 60 models" in limit and "not built" in limit for limit in found["known_limits"]))
        self.assertTrue(any("A counted long-context benchmark is wanted and none qualifies today" in limit for limit in found["known_limits"]))
        self.assertEqual(found["customer"], definition.load(CANDIDATE_5)["customer"])

    def test_the_count_of_model_cards_is_the_tools_own_with_one_correction_that_is_said(self):
        found = definition.load()
        snapshot = json.loads((ROOT / "runtime/capability_index/citations/2026-10-14_2026-12-24/citations.json").read_text())["definition"]["citation_count"]
        count = json.loads(json.dumps(found["citation_count"]))
        # Terminal-Bench 4.1 came into the definition after the count was made for its components, so it has no line of it.
        self.assertEqual((count["releases"], count["releases_that_cite_a_benchmark"]["all"], sorted(count["cited_by"])), (112, 58, sorted(set(found["components"]) - {"terminal_bench_4"})))
        # One figure is not the tool's: its one match for MRCR was a mention of training data. The definition says so and names no other difference.
        self.assertEqual((snapshot["cited_by"]["mrcr"]["all"], count["cited_by"]["mrcr"], sorted(count.pop("corrected"))), (1, {"all": 0, "small": 0, "medium": 0, "large": 0}, ["mrcr"]))
        count["cited_by"]["mrcr"] = snapshot["cited_by"]["mrcr"]
        self.assertEqual(count, snapshot)
        for name, one in found["components"].items():
            self.assertEqual(one["cited_in_2026_cards"], [definition.cited_line(found["citation_count"], name)] if name != "terminal_bench_4" else [], name)
        self.assertEqual(found["components"]["mmlu_pro"]["cited_in_2026_cards"][0][:28], "24 Dec 2026: 16 of 112 relea")
        self.assertEqual(found["components"]["mrcr"]["cited_in_2026_cards"][0][:27], "24 Dec 2026: 0 of 112 relea")

    def test_the_tiers_are_numbers_of_batches_of_each_benchmark(self):
        found = definition.load()
        plan = batches.plan(index.TIERS, found["batches"])
        self.assertEqual({name: [len(items) for items in one["batches"]] for name, one in plan.items()}, {
            "gpqa_diamond": [50, 50, 50, 48], "mmlu_pro": [50] * 4, "ifbench": [30] * 10, "mrcr": [24, 24, 24, 26], "livecodebench": [30] * 5 + [18], "tau2_retail": [12] * 9 + [6]})
        for name, one in plan.items():
            declared = found["batches"]["components"][name]
            for tier, held in (("quick", [1]), ("standard", list(range(1, declared["standard"] + 1))), ("full", list(range(1, len(one["batches"]) + 1)))):
                if name in index.TIERS[tier]:  # quick is batch 1, standard the first two or three, full all of them
                    self.assertEqual(batches.covers(one, index.TIERS[tier][name]), held, (name, tier))
            for number in range(1, len(one["batches"]) + 1):  # every batch has its panel, which holds that batch's questions and nothing else
                self.assertEqual(sorted(map(str, lane.load_panel(batches.panel_of(one, number))["item_ids"])), sorted(map(str, one["batches"][number - 1])), (name, number))
        # A batch of a benchmark with categories holds each category by its share: within one question for each of MMLU-Pro's fourteen subjects.
        whole = lane.load_panel("mmlu-pro-compare-200-v1")
        subject = dict(zip(whole["item_ids"], whole["strata"]))
        for items in plan["mmlu_pro"]["batches"]:
            for name in set(whole["strata"]):
                self.assertLessEqual(abs(sum(subject[item] == name for item in items) - whole["strata"].count(name) / 4), 1, name)
        for key in ("next", "pooled", "repeat", "wrap", "within_strata", "evidence", "limit"):
            self.assertTrue(found["batches"][key], key)
        self.assertIn("changed 14 to 23% of its grades", found["batches"]["limit"])
        self.assertIn("scoring version", found["batches"]["pooled"])

    def test_reply_limits_escalate_for_benchmarks_of_one_reply_and_the_request_is_the_lanes(self):
        found = definition.load()
        rising = {name: (spec["reply"], spec["reply_ceiling"]) for name, spec in index.COMPONENTS.items() if spec.get("reply_ceiling")}
        self.assertEqual(rising, {"gpqa_diamond": (8192, 65536), "mmlu_pro": (8192, 65536), "ifbench": (8192, 65536), "mrcr": (8192, 32768), "livecodebench": (8192, 65536),
                                  "bbeh_mini": (8192, 32768), "bfcl_single": (8192, 65536)})
        for name, spec in index.COMPONENTS.items():  # conversations, SciCode's steps and agent tasks keep one fixed limit
            self.assertFalse(spec.get("reply_ceiling") and (spec.get("conversations") or spec.get("clustered") or spec.get("agent")), name)
        self.assertEqual((found["reply_limits"]["factor"], {key: value for key, value in found["reply_limits"]["seconds_a_question"].items() if key.isdigit()}),
                         (2, {"8192": 31, "16384": 53, "32768": 90}))
        self.assertIn("48.0% at 8,192 tokens, 56.0% at 16,384 and 62.0% at 32,768, with 24, 19 and 12 replies running out", found["reply_limits"]["why"])
        model = index.MODELS["minicpm5-15b-a2.5b"]
        # A lane that does not escalate, as before it could: the request is one with a fixed limit. The lane of this Runner does, so the case is put in by hand.
        self.assertTrue(index.lane_escalates())
        with mock.patch.object(index, "lane_escalates", lambda: False):
            plain = index.request_for("gpqa_diamond", "gpqa-diamond-50-v1", model, FOUND, "cuda", 4, 1, 8192, 12, ceiling=65536)
        self.assertEqual(("escalation" in plain, plain["limits"]["output_tokens_per_item"]), (False, 8192))
        # With the lane as it is, the request names the last limit and the factor, the context stays the first limit's, and the tokens are for all limits together.
        asked = index.request_for("gpqa_diamond", "gpqa-diamond-50-v1", model, FOUND, "cuda", 4, 1, 8192, 12, ceiling=65536)
        fixed = index.request_for("gpqa_diamond", "gpqa-diamond-50-v1", model, FOUND, "cuda", 4, 1, 16384, 12)  # --reply-limit: one limit and no escalation
        talks = index.request_for("tau2_retail", "tau2-retail-12-v1", model, FOUND, "cuda", 4, 1, 8192, 12)
        # The lane takes it, and reads the same limits out of it. Every benchmark whose limit the definition escalates is one the lane escalates.
        from infergrade import public_harness_escalate as escalate
        self.assertEqual(escalate.limits_of(lane.validate_request(asked)), [8192, 16384, 32768, 65536])
        self.assertEqual(escalate.expected(asked)[0], "asked_again")  # four at once on the first limit: a re-ask is another draw
        self.assertEqual(escalate.expected(index.request_for("gpqa_diamond", "gpqa-diamond-50-v1", model, FOUND, "cuda", 1, 1, 8192, 12, ceiling=65536))[0], "continued")
        for name in rising:
            panel = next(panels[name] for panels in (*index.TIERS.values(), index.ON_REQUEST) if name in panels)
            self.assertTrue(escalate.escalates(lane.load_panel(panel)), name)
        self.assertEqual((asked["escalation"], asked["limits"]["output_tokens_per_item"], asked["server"]["context_tokens"], asked["limits"]["total_output_tokens"]),
                         ({"ceiling_tokens": 65536, "factor": 2}, 8192, plain["server"]["context_tokens"], (50 + 8) * 2 * 65536))
        self.assertEqual({key: value for key, value in asked.items() if key not in ("escalation", "limits")}, {key: value for key, value in plain.items() if key != "limits"})
        self.assertEqual(("escalation" in fixed, "escalation" in talks), (False, False))

    def test_a_definition_of_this_kind_that_does_not_hang_together_is_refused(self):
        good = json.loads((definition.FOLDER / (definition.CURRENT + ".json")).read_text())
        self.assertEqual(definition.problem_in(good, definition.CURRENT), "")

        def broken(change):
            copy = json.loads(json.dumps(good))
            change(copy)
            return definition.problem_in(copy, definition.CURRENT)

        self.assertIn("it has to be counted and say why it is only shown below that", broken(lambda d: d["components"]["tau2_retail"].pop("shown_below_that_because")))
        self.assertIn("the tier quick shows ifbench without counting it", broken(lambda d: d["tiers"]["quick"].update(shown=["ifbench"])))
        self.assertIn("only to a larger one, and only if one question is one reply", broken(lambda d: d["components"]["ifbench"].update(reply_limit_escalates_to=8192)))
        self.assertIn("only to a larger one, and only if one question is one reply", broken(lambda d: d["components"]["tau2_retail"].update(reply_limit_escalates_to=65536)))
        self.assertIn("the batches of ifbench need a component, a size, an order", broken(lambda d: d["batches"]["components"]["ifbench"].update(order="by_chance")))
        self.assertIn("the quick tier asks gpqa_diamond with gpqa-diamond-50-v1, and its batches name gpqa-diamond-100-v1 as their first panel",
                      broken(lambda d: d["batches"]["components"]["gpqa_diamond"].update(first="gpqa-diamond-100-v1")))
        self.assertIn("both in a tier and on request", broken(lambda d: d["on_request"].update(ifbench={"flag": "--x"})))  # only an agent's benchmark may be both
        self.assertIn("gpqa_diamond does not say what citation_count says about it: 24 Dec 2026: 19 of 112", broken(lambda d: d["citation_count"]["cited_by"]["gpqa_diamond"].update(all=19)))
        self.assertEqual(broken(lambda d: [d.pop(key) for key in ("batches", "reply_limits", "known_limits")] and None), "")  # as the earlier definitions are

    def test_the_index_can_be_read_as_a_tree(self):
        code, text = self.said("describe")
        self.assertEqual(code, 0)
        self.assertEqual(text.count("counted and not asked in this tier"), 1)
        self.assertNotIn("Terminal-Bench 2.1 counted", text)
        for words in ("capability-index-v1.0-candidate.16 (candidate)", "; sampling on the card where that works, for a model whose sampler has no top-k and no penalty\n", "  MMLU-Pro           counted\n", "  OpenAI MRCR        diagnostic: by the retirement rule",
                      "The extension: What can it do on long agent tasks in a terminal?\n", "  Terminal-Bench 2.1 terminal-bench-2.1, on sample_12 or sample_30. Pointless under about 8B:",
                      "  Terminal-Bench 4.1 terminal-bench-4.1, on sample_6 or sample_12. Pointless under about 25B:",
                      "  counted and not asked in this tier: tau2 retail\n", "Batches: A benchmark's questions are put in one fixed order",
                      "  IFBench            batches of 30, the standard tier asks 3 of them\n", "Reply limits: A benchmark with reply_limit_escalates_to asks every question",
                      "Escalating: GPQA Diamond 8,192 to 65,536; MMLU-Pro 8,192 to 65,536;", "Known limits:\n  - Weights are equal by category"):
            self.assertIn(words, text)

    def test_a_quick_run_has_no_row_of_tau2_retail_and_says_with_the_number_what_matters_most(self):
        folder, summary = self.made("quick", "quick")
        found, rows = summary["index"], {one["component"]: one for one in summary["components"]}
        # The quick tier does not ask tau2 retail: no row, nothing missing from the run, and an index of three categories that says it holds no tool use.
        self.assertEqual(list(rows), ["gpqa_diamond", "mmlu_pro", "ifbench", "livecodebench"])
        self.assertEqual((found["components_counted"], found["components_missing"], found["categories_measured"], found["complete"], found["estimated"], found["tier_leaves_out"], found["holds"]),
                         (["gpqa_diamond", "mmlu_pro", "ifbench", "livecodebench"], [], 3, True, True, ["tau2 retail"], "all counted components of this tier"))
        self.assertEqual((found["not_measured"], found["beside"], summary["setup"].get("customer")), (["Tool use (not part of the quick tier)"], [], None))
        self.assertEqual((summary["extension"]["components"], summary["extension"]["unfinished"]), ([], []))  # not asked: its place in the report is there and empty
        text, page = (folder / "index-report.txt").read_text(), (folder / "index-report.html").read_text()
        lines = text.splitlines()
        # First what was measured, then the number with its interval and its questions, then at most two caveats.
        self.assertEqual(lines[0], "InferGrade capability index, experimental candidate (capability-index-v1.0-candidate.16): measured on this model file, on this machine")
        first = next(number for number, line in enumerate(lines) if line.startswith("INDEX "))
        self.assertRegex(lines[first], r"^INDEX     \d+\.\d\*  \(95% interval \d+\.\d to \d+\.\d\)   160 questions · all counted components of this tier$")
        self.assertEqual([line.strip() for line in lines[first + 1:first + 3]], [
            "* Estimated: Tool use was not measured", lines[first + 2].strip()])
        self.assertNotIn("EXTENSION", text)
        self.assertEqual((found["questions"], [one["caveat"] for one in found["says_first"]], lines[first + 2].strip()[:10]), (160, ["estimated"], "Mean of 3 "))
        self.assertIn("            Tool use                       -   not measured (tau2 retail)\n", text)
        self.assertNotIn("missing", text.lower())
        self.assertIn("  The index        * Estimated from what was measured. Not measured: Tool use (not part of the quick tier)\n", text)
        # A standard and a full run count all five benchmarks: their index is no estimate.
        for tier in ("standard", "full"):
            whole = self.made(tier, tier)[1]["index"]
            self.assertEqual((whole["estimated"], whole["not_measured"], whole["tier_leaves_out"], whole["categories"]["coding"]["components"]), (False, [], [], ["livecodebench"]), tier)
        self.assertIn('<p class="lede">Measured on this model file, on this machine: ', page)
        self.assertIn("· 160 questions</p>", page)
        # The made-up replies had one fixed limit, where the definition escalates: each such score says that it is another measurement.
        self.assertEqual([caveat["caveat"] for caveat in rows["gpqa_diamond"]["caveats"]], ["reply_limit_not_escalated"])
        self.assertIn("GPQA Diamond     one fixed reply limit of 8,192 tokens, where the definition escalates to 65,536: another measurement than the definition's", text)
        # A run that did ask it, as every quick run before candidate.8, keeps its row, shown and not counted, and the same index.
        older = self.made("older", "quick", panels={**index.TIERS["quick"], "tau2_retail": "tau2-retail-12-v1"})[1]
        tools = {one["component"]: one for one in older["components"]}["tau2_retail"]
        self.assertEqual((tools["score"], tools["counted"], tools["diagnostic"], tools["too_few_to_count"], older["index"]["value"]), (0.5, False, True, {"questions": 12, "counted_from": 36}, found["value"]))
        self.assertEqual(older["index"]["beside"], ["Shown and not counted in this run: tau2 retail 50.0% of 12 conversations (it counts from 36 on)"])
        # Two quick runs side by side say nothing of it; beside a standard run it was not asked, which is not "no score".
        code, said = self.said("compare", folder, self.made("second", "quick")[0])
        self.assertEqual((code, "tau2" in said), (0, False), said)
        code, said = self.said("compare", folder, self.made("larger", "standard")[0])
        self.assertEqual((code, "not asked" in said, "no score" in said), (0, True, False), said)
        # With three caveats all three stand with the number: "not verified" is never the one that is only said below.
        for name in ("gpqa_diamond", "mmlu_pro"):
            (folder / "runs" / name / "rescore.json").unlink()
        cut = report_of("ifbench", "ifbench-30-v1")
        for item in cut["items"][:20]:
            item.update(hit_token_cap=True, empty_answer=True)
        cut["summary"]["hit_token_cap"] = 20
        left_by_the_lane(folder / "runs" / "ifbench", cut)
        again = index.write_report(folder, summary["setup"], {})["index"]
        self.assertEqual(([one["caveat"] for one in again["says_first"]], again["says_below"]), (["estimated", "never_answered", "not_verified"], []))
        self.assertIn("          Not verified: GPQA Diamond, MMLU-Pro\n", (folder / "index-report.txt").read_text().split("Mean of")[0])
        self.assertIn("  The index        Not verified: GPQA Diamond: the offline regrade has not run; MMLU-Pro: the offline regrade has not run", (folder / "index-report.txt").read_text())

    def test_a_run_of_an_earlier_definition_never_reads_as_one_of_todays(self):
        earlier = "capability-index-v1.0-candidate.9"
        sha = definition.load(earlier)["sha256"]
        index.use(definition.load(earlier))
        try:
            recorded, unrecorded, silent = (self.made(name, "quick")[0] for name in ("recorded", "unrecorded", "silent"))
        finally:
            index.use(definition.load())
        for folder in (unrecorded, silent):  # as every run before this was recorded
            record = json.loads((folder / "index-run.json").read_text())
            del record["setup"]["definition"]
            (folder / "index-run.json").write_text(json.dumps(record))
            old = json.loads((folder / "index-report.json").read_text())
            del old["asked_under"]
            (folder / "index-report.json").write_text(json.dumps(old))
        (silent / "index-report.json").unlink()
        for folder, found, words in (
                (recorded, {"index": earlier, "definition_sha256": sha, "known_from": "the_run"}, "This run was asked under %s and is read here with %s. It is no run of that one" % (earlier, index.INDEX)),
                (unrecorded, {"index": earlier, "definition_sha256": sha, "known_from": "an_earlier_report"},
                 "This run was asked under %s or an earlier definition and is read here with %s. It is no run of that one" % (earlier, index.INDEX)),
                (silent, {"index": None, "definition_sha256": None, "known_from": "nothing"}, "This run does not record which definition it was asked under. It is read here with %s" % index.INDEX)):
            for _ in range(2):  # the report is written over the one that named the earlier definition, and that is not lost
                self.assertEqual(self.said("report", "--output", folder)[0], 0)
                summary = json.loads((folder / "index-report.json").read_text())
                self.assertEqual((summary["index"]["index"], summary["asked_under"]), (index.INDEX, found))
                self.assertIn("\nAsked     %s\n" % words, (folder / "index-report.txt").read_text())
                self.assertIn(words, __import__("html").unescape((folder / "index-report.html").read_text()))
        today = self.made("today", "quick", label="other")[0]
        summary = json.loads((today / "index-report.json").read_text())
        self.assertEqual((summary["asked_under"], "asked under" in (today / "index-report.txt").read_text()),
                         ({"index": index.INDEX, "definition_sha256": index.DEFINITION["sha256"], "known_from": "the_run"}, False))
        code, said = self.said("compare", recorded, today, "--json", self.root / "compare.json")
        self.assertIn("recorded: This run was asked under %s and is read here" % earlier, said)
        self.assertEqual([one["asked_under"]["index"] for one in json.loads((self.root / "compare.json").read_text())["runs"]], [earlier, index.INDEX])
        code, said = self.said("pool", recorded, recorded, "--json", self.root / "pool.json")
        self.assertEqual((code, said), (2, "capability index: nothing was pooled: a pool takes two runs of one setup or more, and one was named\n"))  # one folder named twice is one run
        self.assertEqual(json.loads((self.root / "pool.json").read_text())["asked_under"]["recorded"]["index"], earlier)

    def test_the_definition_asks_and_counts_what_the_one_before_it_did(self):
        now, before = definition.load(), definition.load("capability-index-v1.0-candidate.15")
        self.assertEqual({name for name in now if now[name] != before.get(name)}, {"index", "changes", "batches", "reply_limits", "sha256"})
        self.assertEqual(({name for name in now["reply_limits"] if now["reply_limits"][name] != before["reply_limits"][name]}, {name for name in now["batches"] if now["batches"][name] != before["batches"][name]}),
                         ({"tiers"}, {"pooled"}))
        for words in ("by every reply limit it was asked with, in order", "An example, not an estimate", "Taking them as alike again needs a measurement"):
            self.assertIn(words, now["changes"]["candidate.16"])
        now, before = before, definition.load("capability-index-v1.0-candidate.14")
        self.assertEqual({name for name in now if now[name] != before.get(name)}, {"index", "changes", "components", "sha256"})
        self.assertEqual({name for name in now["components"] if now["components"][name] != before["components"][name]}, {"tau2_retail"})
        self.assertEqual({name for name, value in now["components"]["tau2_retail"].items() if value != before["components"]["tau2_retail"][name]}, {"note"})
        for words in ("the benchmark tool's own default", "60 of 635 replies had one or two tokens with none, and 0 of 526", "from 33.3% to 47.2%", "one such model is being run with the default to confirm"):
            self.assertIn(words, now["changes"]["candidate.15"])
        now, before = before, definition.load("capability-index-v1.0-candidate.13")
        self.assertEqual({name for name in now if now[name] != before.get(name)}, {"index", "changes", "components", "batches", "sha256"})
        self.assertEqual(({name for name in now["components"] if now["components"][name] != before["components"][name]}, {name for name in now["batches"] if now["batches"][name] != before["batches"][name]}),
                         ({"tau2_retail"}, {"pooled"}))
        self.assertEqual({name for name, value in now["components"]["tau2_retail"].items() if value != before["components"]["tau2_retail"][name]}, {"note"})
        for words in ("187 of its 303 replies in mid-conversation were garbled and 34 empty", "none of the 15 replies was garbled or empty, and without it 8 of 15 were", "of replayed requests, not yet on whole conversations", "SciCode still never sends it back"):
            self.assertIn(words, now["changes"]["candidate.14"])
        now, before = before, definition.load("capability-index-v1.0-candidate.12")
        self.assertEqual({name for name in now if now[name] != before.get(name)}, {"index", "changes", "batches", "reply_limits", "sha256"})
        self.assertEqual(({name for name in now["reply_limits"] if now["reply_limits"][name] != before["reply_limits"][name]}, {name for name in now["batches"] if now["batches"][name] != before["batches"][name]}),
                         ({"tiers", "escalating"}, {"pooled"}))  # words alone: every tier asks what it did, with the same limits
        for words in ("comparison of seven quick runs", "slightly favours shorter replies", "a judgement and is not measured yet"):
            self.assertIn(words, now["changes"]["candidate.13"])
        now, before = before, definition.load("capability-index-v1.0-candidate.11")
        self.assertEqual({name for name in now if now[name] != before.get(name)}, {"index", "changes", "reply_limits", "sha256"})
        self.assertEqual({name for name in now["reply_limits"] if now["reply_limits"][name] != before["reply_limits"][name]}, {"by_tier", "at_once"})
        for tier in now["tiers"]:  # the limits of every tier are what they were, for every benchmark
            self.assertEqual([definition.ladder(now, name, tier) for name in now["components"]], [definition.ladder(before, name, tier) for name in now["components"]], tier)
            self.assertEqual(definition.one_limit(now, tier), definition.one_limit(before, tier), tier)
        self.assertIn("51 minutes for 100 questions, with 4 at once", now["changes"]["candidate.12"])
        self.assertIn("  full      every doubling up to the benchmark's last limit; at most 16 at once, as many as the free memory of the cards or of a Mac holds; sampling on the card", definition.described(now))
        now, before = before, definition.load("capability-index-v1.0-candidate.10")
        self.assertEqual({name for name in now if now[name] != before.get(name)}, {"index", "changes", "batches", "sha256"})
        self.assertEqual({name for name in now["batches"] if now["batches"][name] != before["batches"][name]}, {"pooled"})
        self.assertIn("what the sampling counts as (the processor, or the card with a sampler that is not plain)", now["batches"]["pooled"])
        self.assertIn("on the graphics card with a plain sampler, counts as the processor", now["changes"]["candidate.11"])

    def test_every_scored_row_says_what_a_reader_binds_it_with(self):
        folder, summary = self.made("full", "full", extension=None)
        for row in summary["components"]:
            asked = sorted(str(name) for name in lane.load_panel(row["panel"])["item_ids"])
            self.assertEqual((row["items_sha256"], row["sampling"]["ran_on"]), (lane._digest(asked), "processor"), row["component"])
        path = folder / "runs/ifbench/report.json"  # the same questions in another order are the same questions
        report = json.loads(path.read_text())
        report["items"].reverse()
        path.write_text(json.dumps(report))
        again = {row["component"]: row for row in index.build_report(folder, summary["setup"], {})["components"]}
        self.assertEqual(again["ifbench"]["items_sha256"], next(row["items_sha256"] for row in summary["components"] if row["component"] == "ifbench"))
        # SciCode's steps are tested in Docker and nowhere else. Its row says so in the field that LiveCodeBench's row has.
        path = folder / "runs/scicode/report.json"
        report = json.loads(path.read_text())
        self.assertIsNone(again["scicode"].get("sandbox"))
        report["identity"]["harness"] = {"container": {"definition_sha256": "a" * 64, "architecture": "arm64"}}
        path.write_text(json.dumps(report))
        again = {row["component"]: row for row in index.build_report(folder, summary["setup"], {})["components"]}
        self.assertEqual((again["scicode"]["sandbox"], again["livecodebench"]["sandbox"]), ("docker", "macos_sandbox_exec"))
        agent = self.made("agent", "quick", components=(), panels={"terminal_bench": "terminal-bench-2.1:sample_12"}, reply_limits={"terminal_bench": 8192})[1]["extension"]["components"][0]
        self.assertEqual((agent["sampling"]["ran_on"], len(agent["items_sha256"])), ("processor", 64))

    def test_a_comparison_names_the_report_of_each_side_by_the_digest_it_is_sent_with(self):
        first, second = (self.made(name, "quick")[0] for name in ("first", "second"))
        self.assertEqual(self.said("compare", first, second, "--json", self.root / "compare.json")[0], 0)
        found = json.loads((self.root / "compare.json").read_text())
        digests = [lane._digest(json.loads((folder / "index-report.json").read_text())) for folder in (first, second)]
        self.assertEqual(([one["report_sha256"] for one in found["runs"]], found["pairs"][0]["report_sha256"], [one["run"] for one in found["runs"]]),
                         (digests, dict(zip(("first", "second"), digests)), ["first", "second"]))
        (second / "index-report.json").unlink()
        self.said("compare", first, second, "--json", self.root / "compare.json")
        self.assertIsNone(json.loads((self.root / "compare.json").read_text())["pairs"][0]["report_sha256"]["second"])

    def test_a_count_of_replies_that_ran_out_stands_with_the_limit_that_it_is_about(self):
        """Two limits: 23 of 30 ran out at the first and were asked again, and 9 of those at the last. No sentence may give one number with the other limit."""
        import re
        report = report_of("livecodebench", "livecodebench-v6-30-v1", 0.5)
        for item in report["items"][:9]:
            item.update(hit_token_cap=True, empty_answer=True, output_tokens=32768)
        report["summary"]["hit_token_cap"] = 9
        report["identity"]["escalation"] = {"first_tokens": 8192, "factor": 4, "ceiling_tokens": 32768, "limits": [8192, 32768], "escalates": True}
        report["escalation"] = {"escalates": True, "limits": [8192, 32768], "re_asks": "continued", "not_ended_at_the_ceiling": 9, "output_tokens": 600000, "wall_seconds": 6000.0,
                                "rungs": [{"limit": limit, "state": "complete", "asked": asked, "ended": asked - out, "ran_out": out, "scores_up_to_here": None} for limit, asked, out in ((8192, 30, 23), (32768, 23, 9))]}
        folder, summary = self.made("two-limits", "quick", components=("livecodebench",), reports={"livecodebench": report})
        row, = summary["components"]
        self.assertEqual((row["counted"], row["reply_limit"], row["reply_ceiling"], row["cut_off"]), (True, 8192, 32768, 9))
        said = "9 of 30 LiveCodeBench v6 replies were cut off at 32,768 tokens, the last limit"
        self.assertEqual(summary["index"]["cut_off_much"], [said])
        self.assertIn("REPLY LIMIT: %s. " % said, " ".join(summary["index"]["read_before"]))
        text, page = (folder / "index-report.txt").read_text(), __import__("html").unescape((folder / "index-report.html").read_text())
        self.assertIn(said, text)
        self.assertIn("8,192: - (23 of 30 ran out)   32,768: - (9 of 23 ran out)", text)
        self.assertIn("(limit used: 32,768, cut off there: 9,", text)
        self.assertIn("9 of 30 hit the last reply limit", page)
        for one in (text, page, json.dumps(summary)):
            self.assertIsNone(re.search(r"cut off at 8,192|limit used: 8,192", one))

    def test_a_row_whose_limit_escalated_says_what_each_limit_gave(self):
        report = report_of("gpqa_diamond", "gpqa-diamond-50-v1", 0.62)
        for item in report["items"][:12]:  # twelve replies ran out at the last limit as well
            item.update(hit_token_cap=True, empty_answer=True, output_tokens=32768)
        report["summary"]["hit_token_cap"] = 12
        report["identity"]["escalation"] = {"first_tokens": 8192, "factor": 2, "ceiling_tokens": 32768, "limits": [8192, 16384, 32768], "escalates": True}
        report["escalation"] = {"escalates": True, "limits": [8192, 16384, 32768], "re_asks": "continued", "re_asks_why": "one at a time on every rung", "not_ended_at_the_ceiling": 12,
                                "output_tokens": 1230000, "output_tokens_asked_again": 505000, "wall_seconds": 12300.0,
                                "rungs": [{"limit": limit, "state": "complete", "asked": asked, "ended": asked - out, "ran_out": out, "scores_up_to_here": {"correct": {"passed": passed, "rate": passed / 50}}}
                                          for limit, asked, out, passed in ((8192, 50, 24, 24), (16384, 24, 19, 28), (32768, 19, 12, 31))]}
        folder, summary = self.made("climbed", "quick", components=("gpqa_diamond",), reports={"gpqa_diamond": report})
        row = summary["components"][0]
        self.assertEqual((row["score"], row["reply_limit"], row["reply_ceiling"], row["cut_off"], row["caveats"], row["reply_budget"]["reached_an_answer"]), (0.62, 8192, 32768, 12, [], 38))
        self.assertEqual([(rung["limit"], rung["ran_out"], rung["score_up_to_here"]) for rung in row["escalation"]["rungs"]], [(8192, 24, 0.48), (16384, 19, 0.56), (32768, 12, 0.62)])
        self.assertEqual(list(row["passed_within"]), ["1024", "2048", "4096", "8192", "16384", "32768"])
        self.assertEqual((row["wall_seconds"], row["tokens_per_second"], row["escalation"]["output_tokens_asked_again"]), (12300.0, 100.0, 505000))  # all limits' time and tokens
        text = (folder / "index-report.txt").read_text()
        self.assertIn("  GPQA Diamond       8,192: 48.0% (24 of 50 ran out)   16,384: 56.0% (19 of 24 ran out)   32,768: 62.0% (12 of 19 ran out)"
                      "   · re-asks continued, 505,000 of 1,230,000 tokens written twice\n", text)
        self.assertRegex(text, r"GPQA Diamond +76% +62\.0% .* ok, verified · re-asks continued\n")  # which of the two the score is, in the row, in a few words
        self.assertIn("12 of 50 replies cut off at 32,768 tokens, the last limit, so the limit may decide this score", text)
        self.assertIn("          Never answered, graded wrong: GPQA Diamond 12 of 50 replies\n", text)
        # Several at once on the first limit: a reply to a re-ask is another draw, and the row says that in its place, not among the caveats.
        report["escalation"].update(re_asks="asked_again", re_asks_expected="asked_again", re_asks_why="four questions were asked at once on the first rung")
        left_by_the_lane(folder / "runs" / "gpqa_diamond", report)
        again = index.write_report(folder, summary["setup"], {})["components"][0]
        self.assertEqual((again["escalation"]["re_asks"], again["escalation"]["re_asks_in_words"], again["caveats"], any("draw" in line for line in again["remarks"])),
                         ("asked_again", "re-asks are new draws", [], False))
        self.assertRegex((folder / "index-report.txt").read_text(), r"GPQA Diamond +76% +62\.0% .* ok, verified · re-asks are new draws\n")
        # Where the setup should have continued and a reply did not, the lane's own caveat says so, once.
        report["caveats"] = [{"caveat": "re_asks_did_not_continue", "items": 2, "of": 43, "words": "2 of 43 replies to a re-ask do not begin with the reply that ran out"}]
        left_by_the_lane(folder / "runs" / "gpqa_diamond", report)
        said = index.write_report(folder, summary["setup"], {})["components"][0]["remarks"]
        self.assertEqual(sum("re-ask" in line for line in said), 1, said)
        # A run that stopped between two limits, at its budget, after an attempt that finished: it has no score, and says what stopped it.
        stopped = json.loads(json.dumps(report))
        stopped.update(state="incomplete")
        stopped["summary"]["scores"] = None
        stopped["escalation"]["stopped_by"] = "wall_time_limit"
        left_by_the_lane(folder / "stopped" / "runs" / "gpqa_diamond", stopped)
        self.assertEqual((index.last_outcome(stopped), index.last_outcome(report)), ("wall_time_limit", "finished"))
        row = index.component_result("gpqa_diamond", "gpqa-diamond-50-v1", folder / "stopped" / "runs" / "gpqa_diamond", {"outcome": index.last_outcome(stopped)})
        self.assertEqual((row["score"], row["state"], index.in_words(row)), (None, "incomplete", "wall_time_limit"))
        # Two escalated runs are compared question by question on each question's last reply, and pooled, as any other runs.
        other = report_of("gpqa_diamond", "gpqa-diamond-50-v1", 0.3)
        other["identity"]["escalation"], other["escalation"] = report["identity"]["escalation"], report["escalation"]
        second = self.made("climbed-too", "quick", components=("gpqa_diamond",), reports={"gpqa_diamond": other})[0]
        code, said = self.said("compare", folder, second, "--json", self.root / "climbed.json")
        pair = json.loads((self.root / "climbed.json").read_text())["pairs"][0]
        self.assertEqual((code, pair["components"]["gpqa_diamond"]["questions"], pair["components"]["gpqa_diamond"]["difference"], pair["higher"]), (0, 50, 32.0, "first"), said)
        code, said = self.said("pool", folder, second)
        self.assertEqual(code, 0, said)
        self.assertIn("GPQA Diamond: 50 of its 50 questions were asked by more than one run.", said)
        # A run that stopped at the first limit is another measurement than one that asked again what ran out: a comparison leaves the benchmark out and says why.
        fixed = self.made("fixed", "quick", components=("gpqa_diamond",))[0]
        record = json.loads((folder / "index-run.json").read_text())
        record["setup"].update(reply_ceilings={"gpqa_diamond": 32768}, escalation={"factor": 2, "by_the_lane": True})
        (folder / "index-run.json").write_text(json.dumps(record))
        code, said = self.said("compare", folder, fixed)
        self.assertEqual(code, 0, said)
        self.assertIn("GPQA Diamond is left out of the differences: climbed and fixed had other reply limits (8,192 then 16,384 then 32,768; 8,192 tokens), which is another measurement.", said)
        # So is one that asked every question once with the last limit: both runs are shown, and none is named as higher.
        once = self.made("once", "quick", components=("gpqa_diamond",), reports={"gpqa_diamond": report_of("gpqa_diamond", index.TIERS["quick"]["gpqa_diamond"], 0.3, limit=32768)})[0]
        code, said = self.said("compare", folder, once, "--json", self.root / "once.json")
        found = json.loads((self.root / "once.json").read_text())
        self.assertEqual((code, found["pairs"], found["components_left_out"], [(note["what"], note["done"], note["values"]) for note in found["notes"]]),
                         (0, [], ["gpqa_diamond"], [("reply_limit", "left_out", [[8192, 16384, 32768], [32768]])]), said)
        self.assertEqual([(run["scores"]["gpqa_diamond"]["reply_limits_asked"], run["scores"]["gpqa_diamond"]["reply_limits_count_as"]) for run in found["runs"]], [([8192, 16384, 32768], 32768), ([32768], 32768)])
        self.assertIn("climbed and once had other reply limits (8,192 then 16,384 then 32,768; 32,768 tokens), which is another measurement.", said)
        # Three runs, one of which matches neither other: every index is shown, the pair that matches has its difference at 95%, and the cause is one line.
        code, said = self.said("compare", folder, once, second, "--json", self.root / "three.json", "--html", self.root / "three.html")
        found = json.loads((self.root / "three.json").read_text())
        self.assertEqual((code, [(pair["first"], pair["second"]) for pair in found["pairs"]], found["pairs_tested"], found["level_of_each_interval"], found["components_used"], len(found["pairs_not_compared"])),
                         (0, [("climbed", "climbed-too")], 1, 0.95, [], 2), said)
        self.assertEqual(said.count("not compared between runs"), 1)
        self.assertIn("GPQA Diamond: not compared between runs with other reply limits, which is another measurement (8,192 then 16,384 then 32,768: climbed, climbed-too; 32,768: once).", said)
        self.assertIn("No benchmark matches between climbed and once; once and climbed-too, so they have no difference below.", said)
        self.assertEqual([run["index"]["value"] for run in found["runs"]], [json.loads((one / "index-report.json").read_text())["index"]["value"] for one in (folder, once, second)])
        page = (self.root / "three.html").read_text()
        self.assertEqual((page.count('<p class="result">'), "climbed − climbed-too" in page, "climbed − once" in page), (1, True, False))

    def test_the_extension_is_asked_only_on_request_and_only_where_it_can_run(self):
        model = index.MODELS["minicpm5-15b-a2.5b"]
        # No tier asks it. On a Mac a request for it is refused in a sentence.
        for words in (("--extension", "terminal-bench-4.1:sample_6"), ("--terminal-bench", "sample_12")):
            with mock.patch.object(index.platform, "system", return_value="Darwin"), mock.patch.object(index.platform, "machine", return_value="arm64"):
                code, text = self.said("plan", "--model", "minicpm5-15b-a2.5b", "--tier", "full", *words)
            self.assertEqual((code, text.splitlines()[-1]), (2, "capability index: Terminal-Bench needs Linux on x86_64: its task containers are built for it"))
        code, text = self.said("plan", "--model", "minicpm5-15b-a2.5b", "--tier", "full")
        self.assertEqual((code, "Terminal-Bench" in text), (0, False))
        with mock.patch.object(index.platform, "system", lambda: "Linux"), mock.patch.object(index.platform, "machine", lambda: "x86_64"):
            code, text = self.said("plan", "--model", "minicpm5-15b-a2.5b", "--tier", "quick", "--extension", "terminal-bench-2.1:sample_12", "--extension", "terminal-bench-4.1:sample_6")
            self.assertEqual(code, 0, text)
            for words in ("%-18s %-31s %9d" % ("Terminal-Bench 2.1", "terminal-bench-2.1:sample_12", 12), "%-18s %-31s %9d" % ("Terminal-Bench 4.1", "terminal-bench-4.1:sample_6", 6),
                          "Terminal-Bench 4.1 is part of the extension: What can it do on long agent tasks in a terminal? Its number stands beside the index and is never part of it.",
                          "For a model under about 8B it is pointless: models under about 8B pass almost none of its tasks",
                          "For a model under about 25B it is pointless: " + index.DEFINITION["extension"]["components"]["terminal_bench_4"]["why"],
                          "Look at the index's coding score before asking for it", "Its tests run in a container outside the lane's network guard",
                          "By the tasks' own limits this sample may take up to 9 hours"):  # six tasks of an hour each and their tests, and a quarter more
                self.assertIn(words, text)
            # --terminal-bench is the same as --extension for 2.1; unknown names and tasks are refused; so is one benchmark asked twice with other tasks.
            args = index.argparse.Namespace(tier="quick", components=None, terminal_bench="sample_30", extension=None, **{
                index.flag_of(name): None for name in index.DEFINITION["on_request"] if not index.COMPONENTS[name].get("agent")})
            self.assertEqual({name: panel for name, panel in index.chosen(args).items() if name in self.EXTENSION}, {"terminal_bench": "terminal-bench-2.1:sample_30"})
            args.terminal_bench, args.extension = None, ["terminal-bench-2.1:sample_30", "terminal-bench-4.1:sample_12"]
            self.assertEqual(list(index.chosen(args))[-2:], self.EXTENSION)  # after everything of the index
            for words, sentence in ((["terminal-bench-9:all"], "--extension takes BENCHMARK:TASKS, such as terminal-bench-2.1:sample_12 or terminal-bench-4.1:sample_6"),
                                    (["terminal-bench-4.1"], "--extension takes BENCHMARK:TASKS"), (["terminal-bench-4.1:sample_30"], "tasks must be sample_6, sample_12, all or the name of one task"),
                                    (["terminal-bench-2.1:sample_12", "terminal-bench-2.1:sample_30"], "Terminal-Bench 2.1 was asked for twice, with other tasks")):
                args.extension = words
                with self.assertRaisesRegex((index.IndexError_, lane.HarnessError), sentence):
                    index.chosen(args)
            # On a machine without Docker it is refused too, by name: it was asked for.
            self.docker, args.extension = False, ["terminal-bench-4.1:sample_6"]
            with self.assertRaisesRegex(index.IndexError_, "Terminal-Bench 4.1 needs Docker, which is not running here"):
                index.chosen(args)
        # The requests are the agent-task lane's: 2.1 as it always was, 4.1 by name, with its own disk and the time its tasks' limits allow.
        old = index.agent_tasks.validate_request(index.request_for("terminal_bench", "terminal-bench-2.1:sample_12", model, FOUND, "cuda", 4, 1, 8192, 12))
        new = index.agent_tasks.validate_request(index.request_for("terminal_bench_4", "terminal-bench-4.1:sample_6", model, FOUND, "cuda", 4, 1, 8192, 12))
        self.assertEqual(("benchmark" in old, old["tasks"], old["limits"]["free_disk_gb"], new["benchmark"], new["tasks"], new["limits"]["free_disk_gb"], new["server"]["context_tokens"],
                          new["limits"]["turns_per_task"], new["limits"]["output_tokens_per_reply"], "traffic_gb" in new["limits"]),
                         (False, "sample_12", 30, "terminal-bench-4.1", "sample_6", 60, 65536, 100, 8192, False))
        tasks = index.agent_tasks.chosen_tasks(index.agent_tasks.load_tasks("terminal-bench-4.1"), "sample_6")
        needed = int(1.25 * sum(3600 + task["verifier_seconds"] for task in tasks))  # an hour a task and its tests, and a quarter more
        short = index.request_for("terminal_bench_4", "terminal-bench-4.1:sample_6", model, FOUND, "cuda", 4, 1, 8192, 1)["limits"]["wall_seconds"]  # --hours 1 does not cut its tasks short
        self.assertEqual((new["limits"]["wall_seconds"], short), (12 * 3600, needed))
        self.assertGreaterEqual(needed, 6 * 3600 + sum(task["verifier_seconds"] for task in tasks))
        thirty = index.request_for("terminal_bench", "terminal-bench-2.1:sample_30", model, FOUND, "cuda", 4, 1, 8192, 12)["limits"]["wall_seconds"]
        self.assertGreater(thirty, 24 * 3600)  # the thirty tasks of 2.1 get what their own limits allow, not twelve hours

    def with_extension(self, name, tier="standard", passed=None, **more):
        """A run of a tier with the extension asked beside it: this many of each benchmark's sample passed, or no finished run of it for None."""
        panels = {**index.TIERS[tier], "terminal_bench": "terminal-bench-2.1:sample_12", "terminal_bench_4": "terminal-bench-4.1:sample_6"}
        reports = {}
        for component, count in (passed or {}).items():
            reports[component] = report_of(component, panels[component], 0.0)
            if count is None:
                reports[component].update(state="incomplete", stopped_by="wall_time_limit")
            for row in reports[component]["trials"][:count or 0]:
                row["passed"] = True
        return self.made(name, tier, panels=panels, reply_limits={component: index.COMPONENTS[component]["reply"] for component in panels}, reports=reports, **more)

    def test_the_extension_has_its_own_place_in_the_report_and_never_touches_the_index(self):
        plain = self.made("plain", "standard")[1]
        folder, summary = self.with_extension("asked", passed={"terminal_bench": 3, "terminal_bench_4": 1})
        # The index, its interval, its categories and its rows are what they are without the extension.
        for key in ("value", "interval", "categories", "components_counted", "components_missing", "diagnostics", "complete", "estimated", "not_measured", "questions", "beside", "holds"):
            self.assertEqual(summary["index"][key], plain["index"][key], key)
        self.assertEqual([one["component"] for one in summary["components"]], [one["component"] for one in plain["components"]])
        found = summary["extension"]
        self.assertEqual((found["question"], [(one["component"], one["benchmark"], one["tasks"], one["passed"], one["score"], one["counted"], one["extension"]) for one in found["components"]], found["unfinished"]),
                         ("What can it do on long agent tasks in a terminal?", [("terminal_bench", "terminal-bench-2.1", 12, 3, 0.25, False, True), ("terminal_bench_4", "terminal-bench-4.1", 6, 1, 1 / 6, False, True)], []))
        self.assertEqual([one["interval"] for one in found["components"]], [index.wilson(3, 12), index.wilson(1, 6)])
        second = found["components"][1]
        self.assertEqual((second["tests_outside_the_guard"], second["agent_seconds_per_task"], found["components"][0]["tests_outside_the_guard"]), (True, 3600, False))
        said = " ".join(second["remarks"])
        for words in ("part of the extension: its own number, never part of the index", "its tasks' tests ran in a container of their own, which Harbor starts outside the lane's network guard",
                      "not comparable with published scores: published Terminal-Bench 4.1 scores come from all 66 tasks or the CPU set of 63", "one try, one hour a task"):
            self.assertIn(words, said)
        text, page = (folder / "index-report.txt").read_text(), (folder / "index-report.html").read_text()
        lines = text.splitlines()
        start = lines.index("EXTENSION What can it do on long agent tasks in a terminal? Its own numbers, never part of the index and not averaged with each other.")
        self.assertEqual(lines[start + 1:start + 3], ["          Terminal-Bench 2.1 3 of 12 tasks passed  (25.0%, 95% interval 8.9 to 53.2)   terminal-bench-2.1:sample_12 · 2.0 h",
                                                     "          Terminal-Bench 4.1 1 of 6 tasks passed  (16.7%, 95% interval 3.0 to 56.4)   terminal-bench-4.1:sample_6 · 2.0 h"])
        self.assertLess(next(number for number, line in enumerate(lines) if line.startswith("INDEX ")), start)  # under the index
        self.assertLess(start, next(number for number, line in enumerate(lines) if line.startswith("component ")))
        self.assertFalse(any(line.startswith("Terminal-Bench") for line in lines))  # no row among the index's
        self.assertNotIn("Terminal-Bench", "".join(line for line in lines if "   from " in line or "Shown beside" in line))  # in no category and not among the diagnostics
        self.assertIn("<h2>The extension</h2>", page)
        self.assertIn("3 of 12 tasks", page)
        self.assertLess(page.index("<h2>The extension</h2>"), page.index('<details class="card">'))  # open, under the index and before what is closed
        # One benchmark of the extension stopped without a result, the other never begun: the index is the same number, complete and no estimate, and the extension says what is missing.
        folder, broken = self.with_extension("broken", passed={"terminal_bench": None})
        __import__("shutil").rmtree(folder / "runs" / "terminal_bench_4")
        broken = index.write_report(folder, broken["setup"], {})
        for key in ("value", "interval", "complete", "estimated", "not_measured", "verified"):
            self.assertEqual(broken["index"][key], plain["index"][key], key)
        self.assertEqual((broken["extension"]["unfinished"], [one["score"] for one in broken["extension"]["components"]]),
                         (["Terminal-Bench 2.1 (wall_time_limit)", "Terminal-Bench 4.1 (not run)"], [None, None]))
        text = (folder / "index-report.txt").read_text()
        self.assertIn("          Terminal-Bench 2.1 no result: wall_time_limit (12 of 12 tasks done)   terminal-bench-2.1:sample_12", text)
        self.assertIn("          Terminal-Bench 4.1 no result: not run (0 of 6 tasks done)   terminal-bench-4.1:sample_6", text)
        self.assertIn("INDEX     %.1f " % plain["index"]["value"], text)
        # The extension alone: no index, and its own numbers.
        alone = self.made("alone", "quick", panels={"terminal_bench_4": "terminal-bench-4.1:sample_6"}, reply_limits={"terminal_bench_4": 8192})
        self.assertEqual((alone[1]["index"]["value"], alone[1]["components"], alone[1]["extension"]["components"][0]["passed"]), (None, [], 3))
        self.assertIn("INDEX     none: this run asked none of the index's benchmarks", (alone[0] / "index-report.txt").read_text())

    def test_two_runs_extensions_are_compared_task_by_task_and_never_in_the_index_difference(self):
        ours, theirs = self.with_extension("ours", passed={"terminal_bench": 9, "terminal_bench_4": 1})[0], self.with_extension("theirs", passed={"terminal_bench": 1, "terminal_bench_4": 1})[0]
        plain = [self.made(name, "standard")[0] for name in ("ours-plain", "theirs-plain")]
        code, said = self.said("compare", ours, theirs, "--json", self.root / "both.json", "--html", self.root / "both.html")
        self.assertEqual(self.said("compare", *plain, "--json", self.root / "plain.json")[0], 0)
        both, without = json.loads((self.root / "both.json").read_text()), json.loads((self.root / "plain.json").read_text())
        self.assertEqual(code, 0, said)
        # The index's comparison is what it is without the extension: the same components, the same difference.
        self.assertEqual((both["components_used"], both["components_left_out"], both["pairs"][0]["index_difference"], both["pairs"][0]["interval"], sorted(both["pairs"][0]["components"])),
                         (without["components_used"], without["components_left_out"], without["pairs"][0]["index_difference"], without["pairs"][0]["interval"], sorted(without["pairs"][0]["components"])))
        self.assertNotIn("terminal_bench", both["components_used"])
        self.assertEqual((without["extension"], [(one["run"], one["component"], one["passed"], one["tasks"]) for one in both["extension"]["results"]]),
                         ({"results": [], "pairs": []}, [("ours", "terminal_bench", 9, 12), ("ours", "terminal_bench_4", 1, 6), ("theirs", "terminal_bench", 1, 12), ("theirs", "terminal_bench_4", 1, 6)]))
        first, second = both["extension"]["pairs"]
        self.assertEqual((first["component"], first["compared"], first["tasks"], first["difference"], first["only_first_passed"], first["only_second_passed"], first["verdict"]),
                         ("terminal_bench", True, 12, 66.7, 8, 0, "ours passed more"))
        self.assertGreater(first["interval"][0], 0)
        self.assertEqual((second["component"], second["tasks"], second["difference"], second["verdict"]), ("terminal_bench_4", 6, 0.0, "no clear difference"))
        for words in ("The extension, apart from the index and never part of its difference:", "  ours, Terminal-Bench 2.1: 9 of 12 tasks passed, 95% interval",
                      "  ours vs theirs, Terminal-Bench 2.1 on the 12 tasks both asked: +66.7 points (", "8 passed only by the first, 0 only by the second  ->  ours passed more",
                      "  ours vs theirs, Terminal-Bench 4.1 on the 6 tasks both asked: +0.0 points ("):
            self.assertIn(words, said)
        self.assertIn("<h2>The extension</h2>", (self.root / "both.html").read_text())
        # Another sample of the same benchmark is compared on the tasks that both hold; a run without a result, or with other turns for the agent, is not compared and says why.
        larger = self.made("larger", "standard", panels={**index.TIERS["standard"], "terminal_bench": "terminal-bench-2.1:sample_30"},
                           reply_limits={name: index.COMPONENTS[name]["reply"] for name in (*index.TIERS["standard"], "terminal_bench")})[0]
        code, said = self.said("compare", ours, larger)
        self.assertIn("Terminal-Bench 2.1 on the 12 tasks both asked:", said)
        fewer = self.with_extension("fewer-turns", passed={"terminal_bench": 2, "terminal_bench_4": None}, terminal_bench_turns=20)[0]
        code, said = self.said("compare", ours, fewer)
        self.assertIn("  ours vs fewer-turns, Terminal-Bench 2.1: not compared, the agent had another reply limit or another most number of turns", said)
        self.assertIn("  ours vs fewer-turns, Terminal-Bench 4.1: not compared, one of them has no result", said)


class ExtensionRunTests(CandidateFiveRunTests):
    """`run` with the extension asked beside a tier, for the current definition: the agent-task lane replaced by a stand-in, on a made-up Linux machine with Docker."""

    DEFINITION = definition.LAST_CANDIDATE

    def setUp(self):
        super().setUp()
        self.agent_requests, self.agent_ends, self.fetched = [], {}, []

        def agent_run(request, folder, cache, resume=False, say=None, go=None):
            benchmark = request.get("benchmark", "terminal-bench-2.1")
            component = {"terminal-bench-2.1": "terminal_bench", "terminal-bench-4.1": "terminal_bench_4"}[benchmark]
            self.agent_requests.append(request)
            folder.mkdir(parents=True, exist_ok=True)
            stopped = self.agent_ends.get(component)
            report = report_of(component, "%s:%s" % (benchmark, request["tasks"]), 0.5, state="incomplete" if stopped else "complete")
            report["stopped_by"] = stopped
            (folder / "run.json").write_text(json.dumps({"complete": not stopped}))
            left_by_the_lane(folder, report, regrade=None)
            return report

        for target, name, value in ((index.agent_tasks, "run", agent_run), (index.platform, "system", lambda: "Linux"), (index.platform, "machine", lambda: "x86_64"),
                                    (index.packet, "on_gpus", lambda cards, call: call())):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def test_a_run_asks_the_extension_after_the_index_and_reports_it_apart(self):
        code, said = self.run_tier("standard", "--extension", "terminal-bench-2.1:sample_12", "--extension", "terminal-bench-4.1:sample_6")
        self.assertEqual((code, self.asked[-1], [(request.get("benchmark"), request["tasks"]) for request in self.agent_requests]),
                         (0, "tau2_retail" if "mrcr" not in self.asked else "mrcr", [(None, "sample_12"), ("terminal-bench-4.1", "sample_6")]), said)
        summary = json.loads((self.root / "run/index-report.json").read_text())
        self.assertEqual((summary["index"]["complete"], summary["index"]["estimated"], summary["index"]["categories"]["coding"]["components"],
                          [(one["component"], one["passed"], one["tasks"]) for one in summary["extension"]["components"]], summary["extension"]["unfinished"]),
                         (True, False, ["livecodebench"], [("terminal_bench", 6, 12), ("terminal_bench_4", 3, 6)], []))
        self.assertIn("EXTENSION What can it do on long agent tasks in a terminal?", said)
        self.assertIn("   Terminal-Bench 4.1: score 50.0%", said)
        # Without the option nothing of it is asked, and the report's place for it is empty.
        del self.agent_requests[:]
        code, said = self.run_tier("standard", output="plain")
        self.assertEqual((code, self.agent_requests, json.loads((self.root / "plain/index-report.json").read_text())["extension"]["components"], "EXTENSION" in said), (0, [], [], False))

    def test_an_extension_that_ends_without_a_result_leaves_the_index_and_the_runs_ending_as_they_are(self):
        self.agent_ends = {"terminal_bench_4": "wall_time_limit"}
        code, said = self.run_tier("standard", "--extension", "terminal-bench-4.1:sample_6")
        summary = json.loads((self.root / "run/index-report.json").read_text())
        plain = (self.run_tier("standard", output="plain")[0], json.loads((self.root / "plain/index-report.json").read_text()))
        self.assertEqual((code, plain[0]), (0, 0), said)  # the index is complete: the run is done
        for key in ("value", "interval", "complete", "estimated", "not_measured", "verified", "components_counted", "components_missing"):
            self.assertEqual(summary["index"][key], plain[1]["index"][key], key)
        self.assertEqual(summary["extension"]["unfinished"], ["Terminal-Bench 4.1 (wall_time_limit)"])
        self.assertIn("complete; of the extension, without a result: Terminal-Bench 4.1 (wall_time_limit)", said)
        self.assertIn("   Terminal-Bench 4.1: no score (wall_time_limit)", said)

    def test_the_extension_alone_is_a_run_of_its_own_and_is_refused_without_docker(self):
        code, said = self.run_tier("quick", "--extension", "terminal-bench-2.1:sample_12", "--components", "terminal_bench")
        summary = json.loads((self.root / "run/index-report.json").read_text())
        self.assertEqual((code, self.asked, summary["index"]["value"], summary["components"], summary["extension"]["components"][0]["passed"]), (0, [], None, [], 6), said)
        self.docker = False
        code, said = self.run_tier("quick", "--extension", "terminal-bench-2.1:sample_12", output="no-docker")
        self.assertEqual((code, said.splitlines()[-1], (self.root / "no-docker").exists()), (2, "capability index: Terminal-Bench 2.1 needs Docker, which is not running here", False))
        code, said = self.run_tier("quick", "--extension", "terminal-bench-2.1:sample_12", "--components", "gpqa_diamond", output="left-out")
        self.assertEqual((code, "--extension was given, but --components leaves out" in said or "--terminal-bench was given, but --components leaves out terminal_bench" in said), (2, True), said)

    def test_preparing_terminal_bench_4_1_fetches_its_task_files_against_the_pinned_digests(self):
        calls = []
        with mock.patch.object(lane, "prepare", lambda cache, python, name=None, panels=(), benchmarks=None: Path("/home-of-%s" % name)), \
                mock.patch.object(index.agent_tasks, "fetch_tasks", lambda home, source, tasks=(): calls.append((str(home), source.get("release"), len(tasks)))), \
                mock.patch.object(index.agent_tasks, "docker", lambda *words, **more: ""), mock.patch.object(index.agent_tasks, "guard_image", lambda: "guard"):
            problems = PREPARE({"terminal_bench": "terminal-bench-2.1:sample_12", "terminal_bench_4": "terminal-bench-4.1:sample_6"}, lambda line: None, cache=self.root)
        self.assertEqual((problems, calls), ({}, [("/home-of-harbor", None, 0), ("/home-of-harbor", "v4.1.0", 52)]))


for name in dir(CandidateFiveRunTests):  # only this class's own tests
    if name.startswith("test_") and name not in vars(ExtensionRunTests):
        setattr(ExtensionRunTests, name, None)


class TodaysStopTests(CandidateFiveRunTests):
    """What ends a whole run, for the current definition."""

    DEFINITION = definition.LAST_CANDIDATE
    test_after_a_stop_in_a_regrade = CandidateFiveRunTests.test_after_a_stop_in_a_regrade_a_later_call_counts_the_score_again_and_it_is_verified_only_if_the_regrade_ran

    def test_nothing_is_started_after_programs_that_may_still_run(self):
        plain = lane.run
        for step in ("run", "regrade"):
            with self.subTest(step=step):
                del self.asked[:]

                def stops(request, folder, cache, **named):
                    if "livecodebench" in request["panel"]:
                        self.asked.append("livecodebench")
                        raise lane.CleanupUnconfirmed(self.LEFT, [500])
                    return plain(request, folder, cache, **named)
                target = {"run": stops} if step == "run" else {"rescore": mock.Mock(side_effect=lane.CleanupUnconfirmed(self.LEFT, [500]))}
                with mock.patch.multiple(lane, **target):
                    code, said = self.run_tier("standard", "--components", "livecodebench,mrcr", output=step)
                self.assertEqual((code, self.asked), (3, ["livecodebench"]), said)
                self.assertIn("Check and end PID 500 first", said)
                code, said = self.run_tier("standard", "--components", "livecodebench,mrcr", output=step)
                self.assertEqual((self.asked.count("livecodebench"), self.asked[-1]), (2 if step == "run" else 1, "mrcr"), said)
                self.assertTrue(all(one["score"] is not None for one in json.loads((self.root / step / "index-report.json").read_text())["components"]))


for name in dir(CandidateFiveRunTests):  # only what this class names itself
    if name.startswith("test_") and name not in vars(TodaysStopTests):
        setattr(TodaysStopTests, name, None)


class TodaysIndexTests(MadeUpRuns):
    """Whatever the current definition is: every tier can be planned, asked and added up. Nothing here names a benchmark."""

    def setUp(self):
        super().setUp()
        self.assertEqual(index.INDEX, definition.CURRENT)  # no class before this one left another definition in place

    def test_every_tier_can_be_planned_and_every_request_is_one_the_lane_accepts(self):
        model = index.MODELS["minicpm5-15b-a2.5b"]
        for tier, panels in index.TIERS.items():
            with mock.patch.object(index.platform, "system", lambda: "Linux"), mock.patch.object(index.platform, "machine", lambda: "x86_64"), \
                    mock.patch.object(index, "accelerator", lambda: "cuda"):
                code, text = self.said("plan", "--model", "minicpm5-15b-a2.5b", "--tier", tier)
            self.assertEqual(code, 0, tier)
            for component, panel in panels.items():
                self.assertIn("%-18s %-31s" % (index.COMPONENTS[component]["name"], panel), text)
                request = index.request_for(component, panel, model, FOUND, "cuda", 4, 1, index.COMPONENTS[component]["reply"], 12, ceiling=index.COMPONENTS[component].get("reply_ceiling"))
                self.assertFalse(index.COMPONENTS[component].get("extension"), component)  # no tier asks what the extension holds
                checked = lane.validate_request(request)
                self.assertIsNone(index.lcb.request_problem(checked, lane.load_panel(panel)), component)
                self.assertNotEqual(checked.get("model_code"), "runs_on_this_machine")  # whatever a definition asks, never that
        chosen = [(component, panel) for component, one in index.DEFINITION["on_request"].items() for panel in one.get("panels", {}).values()]
        for component, panel in [*index.ON_REQUEST.items(), *chosen]:  # and what runs only on request, with one panel or a choice
            checked = lane.validate_request(index.request_for(component, panel, model, FOUND, "cuda", 4, 1, index.COMPONENTS[component]["reply"], 12))
            self.assertIsNone(automation.request_problem(checked, lane.load_panel(panel)), component)
            self.assertEqual("concurrency" in checked, not index.COMPONENTS[component].get("one_at_a_time"), component)

    def test_a_finished_run_of_every_tier_has_an_index_that_is_an_estimate_exactly_when_the_tier_leaves_something_out(self):
        for tier in index.TIERS:
            folder, summary = self.made(tier, tier)
            found = summary["index"]
            # What a tier leaves out of the index: a counted benchmark that it does not ask, and one of which it asks too few questions to count it.
            not_asked, shown = definition.left_out_by(index.DEFINITION, tier), definition.shown_by(index.DEFINITION, tier)
            self.assertEqual(shown, [name for name, panel in index.TIERS[tier].items() if index.too_few(name, panel)], tier)  # the file's list and the sizes of its panels agree
            left = [index.COMPONENTS[name]["name"] for name in index.COMPONENTS if name in not_asked or name in shown]
            counted = [name for name in index.TIERS[tier] if index.counts(name, index.TIERS[tier][name])]
            self.assertEqual((found["components_counted"], found["components_missing"], found["complete"]), ([name for name in index.COMPONENTS if name in counted], [], True), tier)
            self.assertEqual((found["estimated"], found["tier_leaves_out"]), (bool(left), left), tier)
            self.assertEqual(len(found["not_measured"]), len(left), tier)
            for name in not_asked:  # the category that has no other counted benchmark is named
                self.assertIn("%s (not part of the %s tier)" % (index.CATEGORIES[index.COMPONENTS[name]["category"]], tier), found["not_measured"], tier)
            for name in shown:  # its category has no counted score, and the reason names the benchmark that was asked and shown
                self.assertIn("%s (%s, asked and shown: it counts from %d %ss on)" % (index.CATEGORIES[index.COMPONENTS[name]["category"]], index.COMPONENTS[name]["name"],
                                                                                      index.COMPONENTS[name]["counted_from"], index.unit_of(name)), found["not_measured"], tier)
            self.assertEqual(found["categories_measured"], len({index.COMPONENTS[name]["category"] for name in counted}), tier)
            self.assertEqual(found["diagnostics"], [name for name in index.COMPONENTS if name in index.TIERS[tier] and name not in counted], tier)
            self.assertEqual(found["questions"], sum(index.size_of(name, index.TIERS[tier][name]) for name in counted), tier)
            self.assertLessEqual(len(found["says_first"]), 2, tier)
            text = (folder / "index-report.txt").read_text()
            self.assertEqual("* Estimated" in text, bool(left), tier)
            self.assertIn("(%s): measured on this model file, on this machine\n" % definition.CURRENT, text)
            # Two runs of one tier are compared on what that tier counts.
            other = self.made(tier + "-other", tier, shares={name: 0.25 for name in counted})[0]
            code, said = self.said("compare", folder, other, "--json", self.root / "pairs.json")
            self.assertEqual((code, json.loads((self.root / "pairs.json").read_text())["components_used"]), (0, [name for name in index.COMPONENTS if name in counted]), said)

    def test_the_rehearsals_terminal_bench_check_passes_in_both_states_it_names_and_in_no_other(self):
        import re
        import shutil
        import subprocess
        step = (ROOT / ".github/workflows/capability-index-rehearsal.yml").read_text().split("- name: One task, three turns\n")[1].split("- name:")[0]
        checks = re.findall(r"jq -e '([^']*)'", step)  # the workflow's own words
        self.assertEqual(len(checks), 1, step)
        if not shutil.which("jq"):
            self.skipTest("jq is not installed here")
        panel = index.TERMINAL_BENCH + "log-summary-date-ranges"
        setup = {**self.made("any", "quick", components=("ifbench",))[1]["setup"], "panels": {"terminal_bench": panel}, "reply_limits": {"terminal_bench": 1024}}
        trial = {"task": "log-summary-date-ranges", "trial": 0, "status": "graded", "passed": False, "output_tokens": 700}

        def holds(stopped_by, trials, note):
            folder = self.root / "rehearsed"
            report = {"state": "incomplete", "stopped_by": stopped_by, "wall_seconds": 600.0, "trials": trials,
                      "identity": {"request": {"tasks": "log-summary-date-ranges", "limits": {"output_tokens_per_reply": 1024}}},
                      "summary": {"scheduled": 1, "output_tokens": 9000, "out_of_time": 0, "turns": 3}}
            left_by_the_lane(folder / "runs/terminal_bench", report, regrade=None)
            one = index.write_report(folder, setup, {"terminal_bench": {"regrade": None, "problem": None, **note}})["extension"]["components"][0]
            return one, subprocess.run(["jq", "-e", checks[0], str(folder / "index-report.json")], capture_output=True).returncode == 0
        # The task ran its three turns and was graded.
        one, held = holds(None, [trial], {"outcome": "finished"})
        self.assertEqual((one["problem"], one["answered"], held), (None, 1, True))
        # The model used up the run's tokens before the task was recorded: the stop is the outcome, there is no problem, and nothing was answered.
        one, held = holds("output_token_limit", [], {"outcome": "output_token_limit"})
        self.assertEqual((one["problem"], one["outcome"], one["answered"], one["questions"], held), (None, "output_token_limit", 0, 1, True))
        # Any other report without an answer is refused, and so is one with a problem.
        for stopped_by, trials, note in ((None, [], {"outcome": "finished"}), ("wall_time_limit", [], {"outcome": "wall_time_limit"}), (None, [trial], {"outcome": "finished", "problem": "it broke off"})):
            one, held = holds(stopped_by, trials, note)
            self.assertFalse(held, one)

    def test_the_rehearsals_look_at_a_planned_batch_finds_in_the_plan_what_it_looks_for(self):
        import re
        step = (ROOT / ".github/workflows/capability-index-rehearsal.yml").read_text().split("- name: Plan\n")[1].split("- name:")[0]
        command = re.search(r"capability_index\.py (plan [^|\n]*--batch 2) \| tee", step).group(1)
        panels, never = re.search(r"for panel in ([^;]+); do", step).group(1).split(), re.findall(r'if grep -q "([^"$]+)"', step)
        always = re.findall(r'^ *grep -q "([^"$]+)"', step, re.MULTILINE)
        self.assertEqual((len(panels), len(never), len(always)), (4, 1, 1), step)
        with mock.patch.object(index, "accelerator", lambda: "cpu"), index.working_by(definition.V02), mock.patch.object(definition, "CURRENT", definition.V02):  # the workflow asks the current index
            code, said = self.said(*command.split())
        self.assertEqual((code, [words for words in (*panels, *always) if words not in said], [words for words in never if words in said]), (0, [], []), said)

    def test_the_rehearsal_names_what_it_asks_and_asks_no_conversations_or_programs_on_a_processor(self):
        import re
        workflow = (ROOT / ".github/workflows/capability-index-rehearsal.yml").read_text()
        runs = re.findall(r"capability_index\.py run ((?:[^\n]*\\\n)*[^\n]*)", workflow)
        self.assertEqual(len(runs), 5)
        self.addCleanup(index.use, index.DEFINITION)
        index.use(definition.load(definition.V02))  # the workflow asks the current index
        for words in runs:  # a run without --components would ask the whole tier: tau2 retail, MRCR and LiveCodeBench with it
            named, tier = re.search(r"--components (\S+)", words), (re.search(r"--tier-name (\S+)", words) or [None, "standard"])[1]
            self.assertIsNotNone(named, words)
            asked = set(named.group(1).split(","))
            self.assertFalse({"tau2_retail", "mrcr", "livecodebench"} & asked, words)
            # Every name is one this tier has, or one whose own option is on the same command line.
            on_request = {name for name, one in index.DEFINITION["on_request"].items() if one["flag"].split()[0] in words}
            self.assertLessEqual(asked, set(index.TIERS[definition.tier_by_name(index.DEFINITION, tier)]) | on_request, words)
            self.assertLessEqual({name for name in asked if name in index.COMPONENTS and "--reply-limit %s=" % name not in words}, set(), words)
        self.assertIn("plan --model lfm3-1.7b --tier-name complete", workflow)

    def broke_off(self, component, panel):
        """What the lane leaves of a benchmark whose harness ended before any reply came."""
        report = report_of(component, panel, state="incomplete", outcome="harness_failed")
        if index.COMPONENTS[component].get("agent"):
            report.update(trials=[], summary={"scheduled": report["summary"]["scheduled"], "output_tokens": 0, "out_of_time": 0, "turns": 0})
        else:
            report.update(state="incomplete", items=[], attempts=[{"outcome": "harness_failed", "wall_seconds": 60.0}])
            report["summary"].update(output_tokens=0, generation_seconds=0, items_with_reasoning=0, scores=None)
        return report

    def test_a_server_that_ran_out_of_graphics_memory_is_said_by_its_own_log(self):
        metal = "0.01.5 E ggml_metal_synchronize: error: command buffer 0 failed with status 5\n0.01.5 E error: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)\n"
        component, others = "ifbench", "0.01.5 I srv  update_slots: all slots are idle\n"
        setup, panel = self.setup_of("standard", [component]), index.TIERS["standard"][component]
        for number, (outcome, place, before, log, said) in enumerate((
                ("harness_failed", "", "", metal, True), ("server_exited", "", "", "0.16.1 E CUDA error: out of memory\n", True), ("harness_failed", "rungs/8192/", "", metal, True),
                ("harness_failed", "", "", "ggml_backend_cuda_buffer_type_alloc_buffer: failed to allocate CUDA0 buffer of size 5\n", True),
                ("harness_failed", "", "", "ggml_backend_cpu_buffer_type_alloc_buffer: failed to allocate buffer of size 5\n", False),  # ordinary memory
                ("harness_failed", "", metal, others, False),  # an earlier attempt's, and this one ended for another reason
                ("harness_failed", "", "", others, False), ("harness_failed", "", "", None, False), ("wall_time_limit", "", "", metal, False))):
            with self.subTest(number):
                folder = self.root / ("memory-%d" % number)
                report, home = self.broke_off(component, panel), folder / "runs" / component
                report["attempts"][0]["outcome"] = outcome
                left_by_the_lane(home, report)
                (home / place / "private").mkdir(parents=True, exist_ok=True)
                (home / place / "run.json").write_text(json.dumps({"attempts": [{"outcome": outcome, "server_log_start": len(before)}]}))
                if log is not None:
                    (home / place / "private/server.log").write_text(before + log)
                summary = index.write_report(folder, setup, {component: {"outcome": outcome, "regrade": None, "problem": None}})
                one, = summary["components"]
                self.assertEqual((one["outcome"], one.get("outcome_in_words") == index.NO_GRAPHICS_MEMORY), (outcome, said))
                self.assertEqual("no score: the model's server ran out of graphics memory" in (folder / "index-report.txt").read_text(), said)
                self.assertEqual("the model's server ran out of graphics memory" in one["why_not_counted"], said)

    def test_a_benchmark_that_broke_off_before_any_reply_leaves_a_page_that_says_so(self):
        for tier, panels in index.TIERS.items():
            for component, panel in panels.items():
                with self.subTest(tier=tier, component=component):
                    setup, name = self.setup_of(tier), index.COMPONENTS[component]["name"]
                    folder = self.root / ("%s-%s" % (tier, component))
                    left_by_the_lane(folder / "runs" / component, self.broke_off(component, panel))
                    summary = index.write_report(folder, setup, {component: {"outcome": "harness_failed", "regrade": None, "problem": None}})
                    one = next(row for row in summary["components"] if row["component"] == component)
                    self.assertEqual((one["state"], one["score"], one["answered"]), ("incomplete", None, 0))
                    page, text = __import__("html").unescape((folder / "index-report.html").read_text()), (folder / "index-report.txt").read_text()
                    self.assertIn("No score: harness_failed (0 of %d answered)" % one["questions"], page)
                    self.assertIn("no score: harness_failed (0 of %d answered)" % one["questions"], text)
                    self.assertEqual(page.count("<td class=\"words\">Not run</td>"), len(panels) - 1)
                    if one.get("reply_budget"):
                        self.assertEqual((one["reply_budget"]["replies"], one["reply_budget"]["ran_out_of_tokens_share"]), (0, None))
                        why = "%s: %s" % (name, one["reply_budget"]["no_reached_an_answer_because"])
                        self.assertIn("No figure for %s" % why, page)
                        self.assertIn("No share that reached an answer for %s." % why, text)
                        self.assertNotIn("0 of 0", page)
                    index.capability_index_html.comparison_page(tier, [summary, summary], [], [])

    def test_a_page_that_cannot_be_drawn_costs_neither_the_other_reports_nor_the_run(self):
        from contextlib import redirect_stderr
        folder, summary = self.made("run", "quick")
        self.assertTrue((folder / "index-report.html").is_file())
        (folder / "index-report.txt").unlink()
        said = io.StringIO()
        with mock.patch.object(index.capability_index_html, "page", side_effect=TypeError("no number")), redirect_stderr(said):
            again = index.write_report(folder, self.setup_of("quick", label="run"), {})
        self.assertEqual(again["index"]["value"], summary["index"]["value"])
        self.assertTrue((folder / "index-report.txt").is_file())
        self.assertEqual(json.loads((folder / "index-report.json").read_text())["index"]["value"], summary["index"]["value"])
        self.assertFalse((folder / "index-report.html").exists())  # an earlier page would show earlier figures
        self.assertIn("index-report.html could not be written (TypeError: no number). The text and JSON reports hold every figure", said.getvalue())
        with mock.patch.object(index.capability_index_html, "page", side_effect=TypeError("no number")):
            self.assertEqual(self.said("report", "--output", folder)[0], 0)


if __name__ == "__main__":
    unittest.main()
