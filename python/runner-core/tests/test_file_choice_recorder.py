"""Experimental offline recorder for document-chat timing sessions (infergrade.file_choice_recorder).

Everything here is SYNTHETIC: a scripted fake driver, an injected clock and machine state, and private fake file
bytes. No model, runtime, server, subprocess or network.
"""

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import ast
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import tempfile
import unittest
from unittest import mock

from infergrade import file_choice as fc
from infergrade import file_choice_recorder as rec

SOURCE = Path(rec.__file__)
NO_SESSION = {"pressure_late"}  # stops after both files have results, so nothing is written
LAST_BLOCK = [(4, role, stage, step) for role in "AB" for stage, step in (
    ("before_model_load", None), ("before_measurement", "first_question"), ("before_measurement", "follow_up"))]


def file_words(text, allowed=("output file", "JSON file")):
    """'file' wording a person sees, other than for the JSON output file itself."""
    text = " ".join(text.split())
    for phrase in allowed:
        text = text.replace(phrase, "")
    return re.findall(r"\bfiles?\b", text, re.IGNORECASE)


def read(session):
    """What the A1 reader concludes from a recorded session."""
    return fc.derive(fc.validate(fc.load(json.dumps(session).encode())))


def recorder_for(script, sample=None):
    clock = rec.FakeClock()
    driver = rec.ScriptedDriver(clock, script)
    normal = {"memory_pressure_level": 1, "memory_free_percent": 60, "swap_used_mib": 0.0, "power_source": "ac"}
    return rec.Recorder(driver, clock, sample or (lambda stage, where: dict(normal))), driver, clock


def fake_files(conditions=None):
    return {role: {"key": key, "label": "Synthetic fake " + key, "sha256": hashlib.sha256(key.encode()).hexdigest(),
                   "size_bytes": 1000, "conditions": dict(rec.CONDITIONS, **(conditions or {}))}
            for role, key in (("A", "q4"), ("B", "q8"))}


def split_script(replace=None):
    return rec._script({"times": rec.SPLIT, "replace": replace or {}})


def timed(events, step="first_question"):
    clock = rec.FakeClock()
    driver = rec.ScriptedDriver(clock, lambda key, block, s: events)
    return rec.time_request(clock, lambda: driver.request("q4", 1, step), step), clock


class ReaderExamples(unittest.TestCase):
    """P2 demo 2: the recorder's sessions give the five roadmap reader examples, each labelled synthetic."""

    def test_split(self):
        result = read(rec.run_scenario("split")["session"])
        self.assertEqual(result["verdict"], "split")
        self.assertIn("Model A (Synthetic fake Q4) starts 1.0 s sooner. Model B (Synthetic fake Q8) responds 0.3 s sooner on "
                      "follow-ups.", result["statement"])

    def test_sooner_for_both(self):
        result = read(rec.run_scenario("sooner_both")["session"])
        self.assertEqual(result["verdict"], "sooner_for_both")
        self.assertTrue(result["statement"].startswith("Model A (Synthetic fake Q4) responded sooner for both"))

    def test_deferred_keeps_the_measured_file(self):
        report = rec.run_scenario("deferred_b")
        session, result = report["session"], read(report["session"])
        self.assertEqual([(f["role"], f["status"], f.get("reason")) for f in session["files"]],
                         [("A", "measured", None), ("B", "deferred", "memory_pressure")])
        self.assertEqual(result["verdict"], "no_comparison")
        self.assertEqual(result["next_action"], "Retry Model B (Synthetic fake Q8) after memory pressure subsides.")
        self.assertEqual(result["files"]["A"]["steps"]["first_question"]["stats"]["median"], 1.2)
        self.assertEqual(result["files"]["A"]["steps"]["follow_up"]["stats"]["median"], 0.4)
        self.assertEqual([b["order"] for b in session["blocks"]], [["A"]])

    def test_runtime_mismatch(self):
        result = read(rec.run_scenario("runtime_mismatch")["session"])
        self.assertEqual(result["verdict"], "not_comparable")
        self.assertEqual(result["next_action"], "Match the runtime before comparing models.")
        self.assertIn("stats", result["files"]["B"]["steps"]["follow_up"])

    def test_inconsistent_follow_up(self):
        result = read(rec.run_scenario("inconsistent_follow_up")["session"])
        self.assertEqual(result["verdict"], "withheld")
        self.assertIn("follow-up inconsistent", result["statement"])
        self.assertEqual(result["comparison"]["first_question"]["status"], "consistent")

    def test_every_scenario_is_labelled_synthetic_and_reads(self):
        for name in rec.SCENARIOS:
            for swap in (False, True):
                session = rec.run_scenario(name, swap)["session"]
                if name in NO_SESSION:
                    self.assertIsNone(session)
                    continue
                self.assertIs(session["synthetic"], True, name)
                self.assertTrue(all(f["label"].startswith("Synthetic ") for f in session["files"]), name)
                result = read(session)
                self.assertEqual(result["quality"], "unknown")
                self.assertTrue(result["next_action"])

    def test_synthetic_cannot_be_turned_off(self):
        self.assertNotIn("synthetic", rec.Recorder.__init__.__code__.co_varnames)
        recorder, _, _ = recorder_for(split_script())
        files = fake_files()
        files["A"]["label"] = "Real looking label"
        session = recorder.run(files)["session"]
        self.assertIs(session["synthetic"], True)
        self.assertEqual(session["files"][0]["label"], "Synthetic Real looking label")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            rec.main(["split", "x.json", "--real"])


class Swaps(unittest.TestCase):
    """P2 demo 4: swapping which file plays A moves every advantage with the file's digest."""

    def faster(self, name, swap):
        session = rec.run_scenario(name, swap)["session"]
        result = read(session)
        return result, {step: c.get("faster_sha256") for step, c in result["comparison"].items()}, session

    def test_split_advantages_follow_the_digest(self):
        plain, plain_faster, plain_session = self.faster("split", False)
        swapped, swapped_faster, swapped_session = self.faster("split", True)
        self.assertEqual(plain_faster, swapped_faster)
        self.assertNotEqual(plain_faster["first_question"], plain_faster["follow_up"])
        self.assertEqual(plain["verdict"], swapped["verdict"])
        self.assertEqual([f["sha256"] for f in plain_session["files"]],
                         [f["sha256"] for f in reversed(swapped_session["files"])])
        self.assertIn("Model A (Synthetic fake Q8) responds 0.3 s sooner", swapped["statement"])

    def test_reversed_block_withholds_in_both_assignments(self):
        for swap in (False, True):
            result, faster, _ = self.faster("inconsistent_follow_up", swap)
            self.assertEqual(result["verdict"], "withheld")
            self.assertIsNone(faster["follow_up"])
        self.assertEqual(self.faster("inconsistent_follow_up", False)[1]["first_question"],
                         self.faster("inconsistent_follow_up", True)[1]["first_question"])

    def test_pressure_follows_the_schedule_not_the_file(self):
        session = rec.run_scenario("deferred_b", swap=True)["session"]
        self.assertEqual([(f["label"], f["status"]) for f in session["files"]],
                         [("Synthetic fake Q8", "measured"), ("Synthetic fake Q4", "deferred")])


class Schedule(unittest.TestCase):
    def test_four_balanced_blocks_one_fresh_load_per_turn(self):
        report = rec.run_scenario("split")
        loads = [(key, block) for kind, key, *rest in report["driver_calls"] if kind == "load" for block in rest]
        self.assertEqual(loads, [("q4", 1), ("q8", 1), ("q8", 2), ("q4", 2), ("q8", 3), ("q4", 3), ("q4", 4),
                                 ("q8", 4)])
        self.assertEqual([b["order"] for b in report["session"]["blocks"]],
                         [["A", "B"], ["B", "A"], ["B", "A"], ["A", "B"]])
        firsts = [b["order"][0] for b in report["session"]["blocks"]]
        self.assertEqual((firsts.count("A"), firsts.count("B")), (2, 2))
        calls = report["driver_calls"]
        for i, call in enumerate(calls):
            if call[0] == "load":
                self.assertEqual([c[0] for c in calls[i:i + 4]], ["load", "request", "request", "unload"])
                self.assertEqual([c[3] for c in calls[i + 1:i + 3]], ["first_question", "follow_up"])

    def test_readiness_before_hashing_each_load_and_each_request(self):
        report = rec.run_scenario("split")
        stages = [c["stage"] for c in report["checkpoints"]]
        self.assertEqual(stages[0], "before_hashing")
        self.assertEqual(stages[1:4], ["before_model_load", "before_measurement", "before_measurement"])
        self.assertEqual(len(stages), 1 + 4 * 2 * 3)
        self.assertEqual({c["pressure"] for c in report["checkpoints"]}, {"normal"})

    def test_recording_is_deterministic(self):
        self.assertEqual(rec.run_scenario("adverse_streams")["session"], rec.run_scenario("adverse_streams")["session"])


class Timing(unittest.TestCase):
    def test_first_visible_content_ignores_role_reasoning_whitespace_and_format_characters(self):
        wait, _ = timed([("wait", 0.1), ("role",), ("reasoning", "Visible thinking text"), ("wait", 0.2),
                         ("content", " \n\t"), ("content", "​⁠"), ("content", None), ("content", ""),
                         ("wait", 0.9), ("content", " x"), ("wait", 3.0), ("done", {"prompt_n": 1200, "cache_n": 0})])
        self.assertEqual(wait, {"step": "first_question", "first_visible_s": 1.2})

    def test_clock_starts_at_dispatch(self):
        clock = rec.FakeClock()
        clock.advance(50.0)
        driver = rec.ScriptedDriver(clock, lambda *a: rec.answer(0.75, "follow_up"))
        wait = rec.time_request(clock, lambda: driver.request("q4", 1, "follow_up"), "follow_up")
        self.assertEqual(wait["first_visible_s"], 0.75)

    def test_missing_completion_is_withheld(self):
        self.assertEqual(timed(rec.answer(1.2, "first_question")[:-1])[0]["withheld"], "failed")
        self.assertEqual(timed([("wait", 1.0), ("content", "Partial"), ("error",)])[0]["withheld"], "failed")
        self.assertEqual(timed([])[0]["withheld"], "failed")

    def test_completion_without_visible_text(self):
        self.assertEqual(timed([("wait", 1.0), ("reasoning", "only thinking"), ("content", "  "),
                                ("done", {"prompt_n": 1200, "cache_n": 0})])[0]["withheld"], "no_visible_text")

    def test_deadline_withholds_and_stops_reading(self):
        events = rec.answer(130.0, "first_question")
        wait, clock = timed(events)
        self.assertEqual(wait["withheld"], "timeout")
        self.assertLess(clock(), 130.0 + 0.5)  # stopped at the late content, did not read on to the completion
        self.assertEqual(timed([("wait", 125.0)])[0]["withheld"], "timeout")
        late_completion = [("wait", 1.0), ("content", "Hi"), ("wait", 200.0), ("done", {"prompt_n": 1200,
                                                                                        "cache_n": 0})]
        self.assertEqual(timed(late_completion)[0]["withheld"], "failed")

    def test_invalid_reuse_counts_are_withheld(self):
        bad = {"first_question": [{"prompt_n": 1100, "cache_n": 100}, {"prompt_n": 1199, "cache_n": 0},
                                  {"prompt_n": 1200}, {"prompt_n": True, "cache_n": 0}, {"prompt_n": 1200.0,
                                                                                          "cache_n": 0},
                                  None, [], {"prompt_n": 1201, "cache_n": -1}],
               "follow_up": [{"prompt_n": 1240, "cache_n": 0}, {"prompt_n": 40, "cache_n": 1200},
                             {"prompt_n": 44, "cache_n": 1195}, {"prompt_n": 0, "cache_n": 1240}]}
        for step, cases in bad.items():
            for counts in cases:
                wait, _ = timed(rec.answer(0.5, step, counts) if counts is not None else
                                rec.answer(0.5, step)[:-1] + [("done",)], step)
                self.assertEqual(wait.get("withheld"), "count_mismatch", (step, counts))
        for step, counts in (("first_question", {"prompt_n": 1200, "cache_n": 0}),
                             ("follow_up", {"prompt_n": 44, "cache_n": 1196}),
                             ("follow_up", {"prompt_n": 1239, "cache_n": 1})):
            self.assertEqual(timed(rec.answer(0.5, step, counts), step)[0], {"step": step, "first_visible_s": 0.5})

    def test_adverse_streams_scenario(self):
        session = rec.run_scenario("adverse_streams")["session"]
        withheld = sorted((b["block"], w["file"], w["step"], w["withheld"]) for b in session["blocks"]
                          for w in b["waits"] if "withheld" in w)
        self.assertEqual(withheld, [(1, "B", "first_question", "failed"), (2, "A", "follow_up", "count_mismatch"),
                                    (3, "B", "follow_up", "no_visible_text"), (4, "A", "first_question", "timeout")])
        result = read(session)
        self.assertEqual(result["verdict"], "withheld")
        self.assertEqual({step: c["status"] for step, c in result["comparison"].items()},
                         {"first_question": "incomplete", "follow_up": "incomplete"})
        for text in ("Model A (Synthetic fake Q4) had 1 of 4 first-question waits withheld (timeout)",
                     "Model B (Synthetic fake Q8) had 1 of 4 first-question waits withheld (failed)",
                     "Model A (Synthetic fake Q4) had 1 of 4 follow-up waits withheld (count mismatch)",
                     "Model B (Synthetic fake Q8) had 1 of 4 follow-up waits withheld (no visible text)"):
            self.assertIn(text, result["statement"])


class Readiness(unittest.TestCase):
    def pressure_at(self, trigger, level=2):
        raised = []

        def sample(stage, where):
            if (where.get("block"), where.get("file"), stage, where.get("step")) == trigger:
                raised.append(True)
            return {"memory_pressure_level": level if raised else 1}
        return sample

    def test_never_launches_after_deferral(self):
        report = rec.run_scenario("deferred_b")
        self.assertEqual(report["driver_calls"][-1], ("unload", "q4"))
        self.assertNotIn("q8", {call[1] for call in report["driver_calls"]})
        self.assertEqual(report["stop"]["reason"], "memory_pressure")
        self.assertEqual(report["checkpoints"][-1]["pressure"], "elevated")
        self.assertIn("Stopped: fake memory pressure warning before loading Model B (Synthetic fake Q8) in block 1. Nothing "
                      "more was launched.", rec.summary(report))
        self.assertIn("before the first question of Model B (Synthetic fake Q8) in block 3",
                      rec.summary(rec.run_scenario("pressure_late")))

    def test_no_launch_even_when_pressure_subsides_after_a_deferral(self):
        spike = []

        def sample(stage, where):
            spike.append((where.get("block"), where.get("file"), stage))
            return {"memory_pressure_level": 2 if spike[-1] == (1, "B", "before_model_load") else 1}
        recorder, driver, _ = recorder_for(split_script(), sample)
        report = recorder.run(fake_files())
        self.assertEqual(spike[-1], (1, "B", "before_model_load"))  # no further checks, so no further launches
        self.assertNotIn("q8", {call[1] for call in driver.calls})
        self.assertEqual(driver.calls[-1], ("unload", "q4"))
        self.assertEqual([f["status"] for f in report["session"]["files"]], ["measured", "deferred"])

    def test_late_pressure_writes_no_session_once_both_files_have_results(self):
        report = rec.run_scenario("pressure_late")
        self.assertIsNone(report["session"])
        self.assertTrue(report["withheld_session"])
        self.assertEqual(report["completed_blocks"], 2)
        self.assertEqual(report["driver_calls"][-2:], [("load", "q8", 3), ("unload", "q8")])
        text = rec.summary(report)
        self.assertIn("No session written, no verdict: both models already had results after 2 of 4 blocks", text)
        self.assertIn("Next: rerun the whole session after memory pressure subsides.", text)
        self.assertNotIn("Read it with", text)

    def test_pressure_in_any_later_block_writes_no_session(self):
        triggers = LAST_BLOCK + [(2, "B", "before_model_load", None), (2, "A", "before_measurement", "follow_up"),
                                 (3, "A", "before_measurement", "first_question")]
        for trigger in triggers:
            block, role, stage, _ = trigger
            recorder, driver, _ = recorder_for(split_script(), self.pressure_at(trigger, level=4))
            report = recorder.run(fake_files())
            self.assertIsNone(report["session"], trigger)
            self.assertTrue(report["withheld_session"], trigger)
            self.assertEqual((report["stop"]["block"], report["stop"]["file"], report["stop"]["level"]),
                             (block, role, "critical"))
            self.assertEqual(report["completed_blocks"], block - 1, trigger)
            launched = 2 * (block - 1) + rec.ORDERS[block - 1].index(role) + (stage == "before_measurement")
            self.assertEqual(sum(call[0] == "load" for call in driver.calls), launched, trigger)
            self.assertEqual(driver.calls[-1][0], "unload", trigger)
            self.assertEqual(recorder.checkpoints[-1]["pressure"], "elevated")

    def test_one_file_stands_when_b_stops_before_completing_its_first_turn(self):
        for stage, step in (("before_model_load", None), ("before_measurement", "first_question"),
                            ("before_measurement", "follow_up")):
            recorder, driver, _ = recorder_for(split_script(), self.pressure_at((1, "B", stage, step)))
            session = recorder.run(fake_files())["session"]
            self.assertEqual([(f["status"], f.get("reason")) for f in session["files"]],
                             [("measured", None), ("deferred", "memory_pressure")], step)
            self.assertEqual([b["order"] for b in session["blocks"]], [["A"]])
            result = read(session)
            self.assertEqual(result["verdict"], "no_comparison")
            self.assertEqual(result["files"]["A"]["steps"]["first_question"]["stats"]["median"], 1.2)
        recorder, _, _ = recorder_for(split_script({("q8", 1, "load"): [("wait", 1.0), ("error",)]}))
        session = recorder.run(fake_files())["session"]
        self.assertEqual([(f["status"], f.get("reason")) for f in session["files"]],
                         [("measured", None), ("failed", "load_failed")])
        self.assertEqual(read(session)["verdict"], "no_comparison")

    def test_pressure_before_any_complete_turn_defers_both(self):
        recorder, driver, _ = recorder_for(split_script(), self.pressure_at((1, "A", "before_measurement",
                                                                             "follow_up")))
        session = recorder.run(fake_files())["session"]
        self.assertEqual([f["status"] for f in session["files"]], ["deferred", "deferred"])
        self.assertEqual(session["blocks"], [])
        self.assertEqual(read(session)["statement"], "Neither model has a result. No comparison yet.")
        self.assertNotIn("q8", {call[1] for call in driver.calls})

    def test_unknown_or_unreadable_samples_do_not_defer_and_are_recorded(self):
        def broken(stage, where):
            raise OSError("no sample")
        for sample in (broken, lambda s, w: {"memory_pressure_level": 3}, lambda s, w: {}):
            recorder, _, _ = recorder_for(split_script(), sample)
            report = recorder.run(fake_files())
            self.assertEqual(len(report["session"]["blocks"]), 4)
            self.assertNotIn("normal", {c["pressure"] for c in report["checkpoints"]})

    def test_deferral_before_hashing_writes_nothing(self):
        scenario = dict(rec.SCENARIOS["split"], pressure_from=(None, None, "before_hashing"))
        with mock.patch.dict(rec.SCENARIOS, {"early": scenario}), tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "s.json")
            with redirect_stdout(io.StringIO()) as stdout:
                code = rec.main(["early", out])
            self.assertEqual(code, 75)
            self.assertFalse(os.path.exists(out))
            self.assertIn("nothing was hashed or written", stdout.getvalue())
        self.assertEqual(rec.run_scenario("split")["checkpoints"][0]["stage"], "before_hashing")

    def test_failed_load_stops_the_run(self):
        recorder, driver, _ = recorder_for(split_script({("q4", 1, "load"): [("wait", 1.0), ("error",)]}))
        session = recorder.run(fake_files())["session"]
        self.assertEqual([(f["status"], f["reason"]) for f in session["files"]],
                         [("failed", "load_failed"), ("deferred", "interrupted")])
        self.assertEqual(driver.calls, [("load", "q4", 1), ("unload", "q4")])
        self.assertEqual(read(session)["next_action"], "Rerun Model A (Synthetic fake q4); it did not complete (load failed).")

    def test_failed_load_after_both_files_have_results_writes_no_session(self):
        for key, block in (("q4", 4), ("q8", 4), ("q8", 2), ("q4", 3)):
            recorder, driver, _ = recorder_for(split_script({(key, block, "load"): [("wait", 1.0), ("error",)]}))
            report = recorder.run(fake_files())
            self.assertIsNone(report["session"], (key, block))
            self.assertEqual((report["stop"]["reason"], report["stop"]["block"]), ("load_failed", block))
            self.assertEqual(driver.calls[-2:], [("load", key, block), ("unload", key)])
            self.assertIn("Next: rerun the whole session after finding why", rec.summary(dict(
                report, scenario="custom", swap=False)))


class Wording(unittest.TestCase):
    """The summary, help and scenario list say Model A and Model B; 'file' stays for the output file only."""

    def test_summaries_name_models(self):
        for name in rec.SCENARIOS:
            for swap in (False, True):
                text = rec.summary(rec.run_scenario(name, swap))
                self.assertEqual(file_words(text), [], (name, swap, text))
                self.assertRegex(text, r"Model [AB] \(Synthetic fake Q[48]\)")
                self.assertEqual(", with Model A and Model B swapped." in text, swap)
                self.assertTrue(text.startswith("SYNTHETIC session from a scripted fake: no model, no real measurement"))
        self.assertIn("Models: Model A (Synthetic fake Q4) measured; Model B (Synthetic fake Q8) deferred (memory "
                      "pressure).", rec.summary(rec.run_scenario("deferred_b")))
        recorder, _, _ = recorder_for(split_script({("q8", 4, "load"): [("error",)]}))
        text = rec.summary(dict(recorder.run(fake_files()), scenario="custom", swap=False))
        self.assertIn("Stopped: Model B (Synthetic fake q8) failed to load in block 4.", text)
        self.assertIn("No session written, no verdict: both models already had results after 3 of 4 blocks", text)
        self.assertIn("Next: rerun the whole session after finding why Model B (Synthetic fake q8) failed to load.", text)
        self.assertEqual(file_words(text), [])

    def test_help_and_list_name_models(self):
        for args in (["--help"], ["--list"]):
            out = io.StringIO()
            with redirect_stdout(out):
                try:
                    rec.main(args)
                except SystemExit:
                    pass
            self.assertEqual(file_words(out.getvalue()), [], args)
        out = io.StringIO()
        with redirect_stdout(out), self.assertRaises(SystemExit):
            rec.main(["--help"])
        help_text = " ".join(out.getvalue().split())
        self.assertIn("exchange which synthetic stand-in plays Model A and Model B", help_text)
        self.assertIn("Record a SYNTHETIC session to compare models", help_text)


class FakeFiles(unittest.TestCase):
    def test_digests_are_derived_from_private_fake_bytes(self):
        session = rec.run_scenario("split")["session"]
        for f, key in zip(session["files"], ("q4", "q8")):
            data = rec.fake_bytes(key, rec.FAKE_FILES[key]["size_bytes"])
            self.assertEqual(f["sha256"], hashlib.sha256(data).hexdigest())
            self.assertEqual(f["size_bytes"], len(data))
            self.assertTrue(data.startswith(b"INFERGRADE SYNTHETIC FAKE FILE. NOT A MODEL."))
            self.assertNotEqual(data[:4], b"GGUF")
        self.assertNotEqual(session["files"][0]["sha256"], session["files"][1]["sha256"])

    def test_fake_files_are_private_and_removed(self):
        made = []
        real = tempfile.TemporaryDirectory

        def spy(*args, **kwargs):
            handle = real(*args, **kwargs)
            made.append(handle.name)
            return handle
        with mock.patch.object(rec.tempfile, "TemporaryDirectory", spy), \
                mock.patch.object(rec, "sha256_file", wraps=rec.sha256_file) as hashed:
            session = rec.run_scenario("split")["session"]
        self.assertEqual(len(made), 1)
        self.assertFalse(os.path.exists(made[0]))
        self.assertEqual(hashed.call_count, 2)
        self.assertNotIn(made[0], json.dumps(session))
        self.assertNotIn(os.path.basename(made[0]), json.dumps(session))


class Cli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def run_main(self, args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = rec.main(args)
        return code, out.getvalue(), err.getvalue()

    def test_demo_session_reads_through_the_reader_cli(self):
        for name in set(rec.SCENARIOS) - NO_SESSION:
            path = os.path.join(self.tmp.name, name + ".json")
            code, out, _ = self.run_main([name, path])
            self.assertEqual(code, 0, name)
            self.assertTrue(out.startswith("SYNTHETIC session from a scripted fake"))
            self.assertNotIn(self.tmp.name, out)
            self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)
            reader_out = io.StringIO()
            with redirect_stdout(reader_out):
                self.assertEqual(fc.main([path]), 0)
            self.assertIn("SYNTHETIC FIXTURE", reader_out.getvalue())
            self.assertIn("Answer quality unknown", reader_out.getvalue())

    def test_stop_after_both_files_have_results_creates_no_file_and_exits_nonzero(self):
        cases = [("pressure_late", None, 75)]
        for role in "AB":
            for stage in ("before_model_load", "before_measurement"):
                cases.append(("late4", dict(rec.SCENARIOS["split"], pressure_from=(4, role, stage)), 75))
        cases.append(("load4", dict(rec.SCENARIOS["split"], replace={("q8", 4, "load"): [("error",)]}), 1))
        for name, scenario, expected in cases:
            for swap in ([], ["--swap"]):
                path = os.path.join(self.tmp.name, "none.json")
                with mock.patch.dict(rec.SCENARIOS, {name: scenario} if scenario else {}):
                    code, out, _ = self.run_main([name, path] + swap)
                self.assertEqual(code, expected, (name, scenario and scenario.get("pressure_from"), swap))
                self.assertFalse(os.path.lexists(path))
                self.assertIn("No session written, no verdict", out)
                self.assertIn("Stopped: ", out)
                self.assertNotIn("Read it with", out)
                self.assertNotIn(self.tmp.name, out)

    def test_never_overwrites(self):
        path = os.path.join(self.tmp.name, "taken.json")
        Path(path).write_text("keep")
        code, out, err = self.run_main(["split", path])
        self.assertEqual((code, out, Path(path).read_text()), (2, "", "keep"))
        self.assertIn("already exists", err)
        self.assertNotIn(path, err)
        os.symlink(os.path.join(self.tmp.name, "missing-target"), os.path.join(self.tmp.name, "link.json"))
        self.assertEqual(self.run_main(["split", os.path.join(self.tmp.name, "link.json")])[0], 2)
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, "missing-target")))

    def test_only_built_in_scenarios(self):
        code, out, _ = self.run_main(["--list"])
        self.assertEqual(code, 0)
        self.assertEqual([line.split()[0] for line in out.splitlines()], list(rec.SCENARIOS))
        for args in (["unknown", "x.json"], ["split"], [], [os.path.join(self.tmp.name, "script.py"), "x.json"]):
            self.assertEqual(self.run_main(args)[0], 2, args)
        for flag in ("--driver", "--server", "--model", "--script"):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                rec.main(["split", "x.json", flag, "value"])

    def test_no_subprocess_socket_or_network_imports(self):
        tree = ast.parse(SOURCE.read_text())
        modules = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import)
                   for alias in node.names}
        modules |= {node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
        self.assertFalse(modules & {"subprocess", "socket", "urllib", "http", "ssl", "asyncio", "multiprocessing"})
        refuse = mock.Mock(side_effect=AssertionError("no processes or sockets"))
        with mock.patch.object(subprocess, "Popen", refuse), mock.patch.object(socket, "socket", refuse), \
                mock.patch.object(os, "system", refuse):
            code, _, _ = self.run_main(["split", os.path.join(self.tmp.name, "s.json")])
        self.assertEqual(code, 0)
        refuse.assert_not_called()


if __name__ == "__main__":
    unittest.main()
