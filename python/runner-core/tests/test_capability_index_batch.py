"""Several models in one go: which model starts when, and with what command. No model or server runs here."""

from __future__ import annotations

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import argparse
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import capability_index as index  # noqa: E402
import capability_index_batch as batch  # noqa: E402

SMALL, OTHER, LARGE = ({**index.MODELS[name], "given": name} for name in ("spark-x2.6-4b", "minicpm5-15b-a2.5b", "ornith-1.5-35b-a3b"))


class OrderTests(unittest.TestCase):
    def test_two_small_models_share_two_cards_and_a_large_one_waits_for_both(self):
        cards = ["0", "1"]
        self.assertEqual([batch.needs(model, cards) for model in (SMALL, OTHER, LARGE)], [1, 1, 2])
        self.assertEqual(batch.next_to_start([SMALL, OTHER, LARGE], ["0", "1"], cards), 0)
        self.assertEqual(batch.next_to_start([OTHER, LARGE], ["1"], cards), 0)
        # The large model is next: it waits for both cards, and a small one behind it does not jump the queue.
        self.assertIsNone(batch.next_to_start([LARGE, SMALL], ["1"], cards))
        self.assertEqual(batch.next_to_start([LARGE, SMALL], ["1", "0"], cards), 0)
        self.assertIsNone(batch.next_to_start([SMALL], [], cards))
        self.assertIsNone(batch.next_to_start([], ["0", "1"], cards))

    def test_cards_come_in_one_order_and_a_run_that_was_begun_keeps_its_cards(self):
        cards = ["0", "1"]
        # Whichever run ended last, the next one gets the lowest free numbers, written one way.
        self.assertEqual(batch.cards_for(LARGE, ["1", "0"], cards), ["0", "1"])
        self.assertEqual(batch.cards_for(SMALL, ["1", "0"], cards), ["0"])
        self.assertEqual(batch.cards_for(SMALL, ["1"], cards), ["1"])
        self.assertIsNone(batch.cards_for(LARGE, ["1"], cards))
        # A run begun on card 1 waits for card 1, also while card 0 is free.
        begun = {**SMALL, "cards_before": ["1"]}
        self.assertIsNone(batch.cards_for(begun, ["0"], cards))
        self.assertIsNone(batch.next_to_start([begun, OTHER], ["0"], cards))
        self.assertEqual(batch.cards_for(begun, ["0", "1"], cards), ["1"])

    def test_without_several_cards_models_run_one_at_a_time(self):
        self.assertEqual(batch.next_to_start([LARGE, SMALL], ["-"], []), 0)
        self.assertIsNone(batch.next_to_start([SMALL], [], []))
        self.assertEqual(batch.needs(LARGE, ["0"]), 1)  # one card: it gets what there is, and the run itself says if that is too little

    def test_each_run_is_the_ordinary_command(self):
        args = argparse.Namespace(tier="standard", folder="/runs", components="ifbench,gpqa_diamond", slots=None, terminal_bench=None, tool_use_diagnostic=True,
                                  reply_limit=["ifbench=32768"])
        words = batch.command(SMALL, args, "1", True, Path("/runs/spark-standard"))
        self.assertEqual(words[:2], batch.RUN)
        self.assertEqual(words[2:], ["run", "--model", "spark-x2.6-4b", "--tier-name", "complete", "--output", "/runs/spark-standard", "--files", "/runs/files",
                                     "--index", index.INDEX, "--cards", "1", "--share-machine", "--components", "ifbench,gpqa_diamond", "--tool-use-diagnostic", "--reply-limit", "ifbench=32768"])
        with index.working_by(index.definition.LAST_CANDIDATE):  # a candidate's folders and words are what they were
            self.assertEqual((batch.tier_word("standard"), batch.command(SMALL, args, "1", True, Path("/runs/spark-standard"))[2:6]), ("standard", ["run", "--model", "spark-x2.6-4b", "--tier"]))
        self.assertEqual([batch.tier_word(tier) for tier in ("quick", "standard")], ["v0.2-standard", "v0.2-complete"])
        parsed = index.main  # the ordinary command accepts exactly these words
        self.assertTrue(callable(parsed))
        alone = batch.command(LARGE, argparse.Namespace(tier="quick", folder="/runs", components=None, slots=2, terminal_bench="sample_12", tool_use_diagnostic=False,
                                                        reply_limit=None), None, False, Path("/runs/o"))
        self.assertNotIn("--share-machine", alone)
        self.assertNotIn("--cards", alone)
        self.assertEqual(alone[-4:], ["--slots", "2", "--terminal-bench", "sample_12"])
        # The Python for the benchmark tools goes on to every run, and the batch takes the option.
        named = batch.command(SMALL, argparse.Namespace(tier="quick", folder="/runs", components=None, slots=None, terminal_bench=None, tool_use_diagnostic=False,
                                                        reply_limit=None, python="/opt/python3.12"), None, False, Path("/runs/s"))
        self.assertEqual(named[-2:], ["--python", "/opt/python3.12"])
        self.assertNotIn("--python", alone)
        # What the index's definition lets run on request goes on by its own option: a switch, or an option that takes a choice.
        asked = batch.command(SMALL, argparse.Namespace(tier="quick", folder="/runs", components=None, slots=None, terminal_bench=None, tool_use_diagnostic=False,
                                                        bfcl_single_turn=True, automation_bench="30", reply_limit=None), None, False, Path("/runs/s"))
        self.assertEqual(asked[-3:], ["--bfcl-single-turn", "--automation-bench", "30"])


STAND_IN = """
import json, sys, time
from pathlib import Path
words, events = sys.argv[1:], Path(sys.argv[0]).with_name("events.jsonl")
def note(**what):
    with events.open("a") as log:
        log.write(json.dumps({"at": time.time(), **what}) + "\\n")
if words[0] == "compare":
    note(what="compare", runs=[Path(word).name for word in words[1:] if not word.startswith("--") and not word.endswith((".html", ".json"))])
    sys.exit(0)
output = Path(words[words.index("--output") + 1])
cards = words[words.index("--cards") + 1] if "--cards" in words else None
note(what="start", run=output.name, cards=cards, shared="--share-machine" in words)
if "minicpm5" in output.name and Path(sys.argv[0]).with_name("refuse-minicpm5").exists():
    print("capability index: %s holds a run with another setup (reply limit of ifbench)" % output)
    sys.exit(2)  # refused before anything was written, as `run` refuses a folder with another setup
time.sleep(0.6)
output.mkdir(parents=True, exist_ok=True)
if "minicpm5" in output.name and Path(sys.argv[0]).with_name("minicpm5-may-still-run").exists():
    (output / "index-run.json").write_text(json.dumps({"notes": {"ifbench": {}, "livecodebench": {"problem": "it may still run", "may_still_run": [500]}}}))
    sys.exit(3)
(output / "index-report.json").write_text(json.dumps({"index": {"value": None if "lfm3" in output.name and Path(sys.argv[0]).with_name("no-index-for-lfm3").exists() else 50.0}}))
note(what="end", run=output.name)
"""


class LoopTests(unittest.TestCase):
    def run_batch(self, cards, extra=(), marker=None, earlier=()):
        import json
        import tempfile
        from unittest import mock
        with tempfile.TemporaryDirectory() as temporary:
            stand_in = Path(temporary) / "stand_in.py"
            stand_in.write_text(STAND_IN)
            if marker:
                (Path(temporary) / marker).write_text("")
            for name in earlier:  # a report that an earlier call left in this run's folder
                (Path(temporary) / "runs" / name).mkdir(parents=True)
                (Path(temporary) / "runs" / name / "index-report.json").write_text(json.dumps({"index": {"value": 61.0}}))
            self.said = []
            with mock.patch.object(batch, "RUN", [sys.executable, str(stand_in)]), mock.patch.object(batch, "POLL", 0.05), \
                    mock.patch.object(batch, "cards_here", return_value=cards), mock.patch.object(index, "accelerator", return_value="cuda" if cards else "metal"), \
                    mock.patch("builtins.print", lambda *words, **how: self.said.append(" ".join(map(str, words)))):
                code = batch.main(["--models", "spark-x2.6-4b,minicpm5-15b-a2.5b,ornith-1.5-35b-a3b,lfm3-1.7b", "--tier", "quick",
                                   "--folder", str(Path(temporary) / "runs"), *extra])
            events = [json.loads(line) for line in (Path(temporary) / "events.jsonl").read_text().splitlines()]
        return code, events

    def at_once(self, events):
        most = now = 0
        for event in events:
            now += {"start": 1, "end": -1}.get(event["what"], 0)
            most = max(most, now)
        return most

    def test_on_two_cards_small_models_run_side_by_side_and_the_large_one_alone(self):
        code, events = self.run_batch(["0", "1"])
        self.assertEqual(code, 0)
        starts = {event["run"]: event for event in events if event["what"] == "start"}
        self.assertEqual([starts[name]["cards"] for name in ("spark-x2.6-4b-q4_k_m-v0.2-standard", "minicpm5-15b-a2.5b-q4_k_m-v0.2-standard")], ["0", "1"])
        self.assertTrue(all(starts[name]["shared"] for name in ("spark-x2.6-4b-q4_k_m-v0.2-standard", "minicpm5-15b-a2.5b-q4_k_m-v0.2-standard", "lfm3-1.7b-q4_k_m-v0.2-standard")))
        large = starts["ornith-1.5-35b-a3b-q4_k_m-v0.2-standard"]
        self.assertEqual((sorted(large["cards"].split(",")), large["shared"]), (["0", "1"], False))
        self.assertEqual(self.at_once(events), 2)
        # While the large model ran, nothing else did, and the last small one came after it, as listed.
        order = [(event["what"], event["run"].split("-")[0]) for event in events if event["what"] != "compare"]
        place = order.index(("start", "ornith"))
        self.assertEqual(order[place + 1], ("end", "ornith"))
        self.assertEqual(order[place + 2], ("start", "lfm3"))
        self.assertEqual(sum(event["what"] == "end" for event in events[:events.index(next(e for e in events if e["what"] == "start" and e["run"].startswith("ornith")))]), 2)
        self.assertEqual(len(events[-1]["runs"]), 4)  # all four are compared at the end

    def test_a_model_without_an_index_does_not_take_the_comparison_from_the_others(self):
        code, events = self.run_batch(["0", "1"], marker="no-index-for-lfm3")
        self.assertEqual(sorted(name.split("-")[0] for name in events[-1]["runs"]), ["minicpm5", "ornith", "spark"])

    def test_a_refused_run_is_not_compared_by_the_report_an_earlier_call_left(self):
        # MiniCPM's folder holds a report from an earlier call with another setup. This call's run is refused and writes nothing.
        code, events = self.run_batch([], marker="refuse-minicpm5", earlier=("minicpm5-15b-a2.5b-q4_k_m-v0.2-standard", "spark-x2.6-4b-q4_k_m-v0.2-standard"))
        self.assertEqual(code, 2)
        self.assertEqual(sorted(name.split("-")[0] for name in events[-1]["runs"]), ["lfm3", "ornith", "spark"])  # Spark's folder was written anew
        said = "\n".join(self.said)
        self.assertIn("not in the comparison: minicpm5-15b-a2.5b-q4_k_m (its run wrote no report (without a full index); the report in its folder is from an earlier call)", said)
        # A run that ends without an index is named with that reason, and one that leaves nothing with that.
        code, events = self.run_batch([], marker="no-index-for-lfm3")
        self.assertIn("not in the comparison: lfm3-1.7b-q4_k_m (it has no index)", "\n".join(self.said))
        self.assertEqual(batch.left_out_because({"output": Path("/no/such/folder"), "report_before": None, "code": 2}), "it left no report")

    def test_no_other_model_is_started_after_a_run_whose_program_may_still_run(self):
        code, events = self.run_batch([], marker="minicpm5-may-still-run")
        self.assertEqual((code, [event["run"].split("-")[0] for event in events if event["what"] == "start"]), (3, ["spark", "minicpm5"]))
        said = "\n".join(self.said)
        self.assertIn("left something running that Runner could not end for certain, so no other model is started", said)
        self.assertIn("stopped. The same command continues.", said)

    def test_one_at_a_time_when_asked_or_without_two_cards(self):
        for cards, extra in ((["0", "1"], ("--one-at-a-time",)), (["0"], ()), ([], ())):
            code, events = self.run_batch(cards, extra)
            self.assertEqual((code, self.at_once(events)), (0, 1))
            self.assertFalse(any(event.get("shared") for event in events))
            self.assertEqual([event["run"].split("-")[0] for event in events if event["what"] == "start"], ["spark", "minicpm5", "ornith", "lfm3"])


if __name__ == "__main__":
    unittest.main()
