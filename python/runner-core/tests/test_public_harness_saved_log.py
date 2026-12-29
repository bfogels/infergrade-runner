"""A regrade reads llama-server's own log again, and takes the answers from the pinned dataset.

Synthetic run. No server, no harness and no model: only what a finished run leaves in its folder.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from infergrade import public_harness as lane
import test_public_harness_compare as fixtures

GREEDY = "logits -> temp-ext -> greedy"


def log_of(lengths, chain=GREEDY, **changed):
    """What llama-server writes for replies of these lengths under the settings of the protocol without thinking."""
    used = {"temp" if name == "temperature" else name: value for name, value in lane.sampler({"protocol": "paired_v1", "sampler": None}).items()}
    settings = ", ".join("%s = %.3f" % item for item in {**used, **changed}.items())
    return "".join("slot launch_slot_: id 0 | task -1 | sampler chain: %s\nslot launch_slot_: id 0 | task -1 | sampler params: %s |\n"
                   "slot print_timing: id 0 | task 0 |        eval time =     121.52 ms / %5d tokens\n" % (chain, settings, length) for length in lengths)


class SavedLogTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.finished()

    def finished(self, *logs, places=True):
        """A finished run whose attempts left these pieces of the one server log. `places`: where each begins, which older versions left out."""
        writer = fixtures.CompareTests()
        writer.work = self.work
        self.out = writer.made("run", panel="mmlu-pro-28-v1", identity={"harness": {"name": "inspect"}}, model_label="a", native_logs={}, seal=False,
                               requested_server={"arguments": []})
        self.lengths = [item["output_tokens"] for item in lane._load(self.out / "report.json")["items"]]
        logs = logs or (log_of(self.lengths),)
        (self.out / "private").mkdir(exist_ok=True)
        self.log = self.out / "private/server.log"
        self.log.write_text("")
        attempts = []
        for number, text in enumerate(logs, 1):
            start = self.log.stat().st_size
            with self.log.open("a") as handle:
                handle.write(text)
            attempts.append({"number": number, **({"server_log_start": start} if places else {}), "asked": True, "started_unix": number, "wall_seconds": 1.0, "outcome": "finished" if number == len(logs) else "interrupted",
                             "server_logged": lane._without_lengths(lane._server_evidence(self.log, start))})
        self.save(attempts)

    def save(self, attempts):
        """Put the same attempts in both files, as Runner does: only run.json keeps the places."""
        report = lane._load(self.out / "report.json")
        attempts[-1]["server"] = report["reported_server"]
        report["attempts"] = [{key: value for key, value in attempt.items() if key != "server_log_start"} for attempt in attempts]
        lane.write_json_atomic(str(self.out / "report.json"), report)
        lane.write_json_atomic(str(self.out / "run.json"), {"state": "complete", "attempts": attempts, **{key: report[key] for key in ("identity", "identity_sha256")}})

    def regrade(self):
        report = lane._load(self.out / "report.json")
        with mock.patch.object(lane, "verify_prepared", return_value=report["identity"]["harness"]), mock.patch.object(lane, "ingest", return_value=report["items"]), \
                mock.patch.object(lane, "_regrade_inspect", return_value=[item["scores"] for item in report["items"]]):
            return lane.rescore(self.out, self.work / "cache")["harness_regrade_identical"]

    def refused(self, why):
        with self.assertRaisesRegex(lane.HarnessError, "not what this run left behind: " + why):
            self.regrade()
        self.assertFalse((self.out / "rescore.json").exists())

    def test_an_honest_run_is_regraded_also_after_an_interruption(self):
        self.assertTrue(self.regrade())
        first, rest = self.lengths[:9], self.lengths[9:]
        for places in (True, False):
            with self.subTest(places=places):
                # The first attempt lost one reply between the server and the disk, and one attempt never got as far as a question.
                self.finished(log_of(first + [77]), "", log_of(rest), places=places)
                self.assertTrue(self.regrade())

    def test_a_log_that_is_not_the_one_of_this_run_is_refused(self):
        for name, text in {"empty": "", "another run": log_of(length + 1 for length in self.lengths), "one reply less": log_of(self.lengths[1:]),
                           "one reply more": log_of(self.lengths + [5]), "same total, other lengths": log_of([self.lengths[0] - 1, self.lengths[1] + 1, *self.lengths[2:]]), "same lengths, warmer": log_of(self.lengths, temp=0.8),
                           "same lengths, not greedy": log_of(self.lengths, chain="logits -> temp-ext -> dist")}.items():
            with self.subTest(name):
                self.log.write_text(text)
                self.refused("server_log_does_not_account_for_every_reply" if name.startswith("same total") else "its attempts do not say what server.log says")
        self.log.unlink()
        self.refused("it is not clear whether Runner started the server")

    def test_two_attempts_cannot_trade_what_the_server_logged(self):
        """The sum stays the same, so only the places in run.json show it. Without them it is not found, and this says so."""
        first, rest = self.lengths[:5], self.lengths[5:]
        for places in (True, False):
            with self.subTest(places=places):
                self.finished(log_of(first), log_of(rest), places=places)
                self.assertTrue(self.regrade())
                (self.out / "rescore.json").unlink()
                attempts = lane._load(self.out / "run.json")["attempts"]
                attempts[0]["server_logged"], attempts[1]["server_logged"] = attempts[1]["server_logged"], attempts[0]["server_logged"]
                self.save(attempts)
                if places:
                    self.refused("its attempts do not say what server.log says")
                else:
                    self.assertTrue(self.regrade())

    def test_an_attempt_without_a_place_counts_with_the_one_before_it(self):
        """Older versions kept the place only once questions were asked, so a refused start in between has none."""
        first, rest = self.lengths[:5], self.lengths[5:]
        self.finished(log_of(first), "", log_of(rest))
        attempts = lane._load(self.out / "run.json")["attempts"]
        del attempts[1]["server_log_start"]
        self.save(attempts)
        self.assertTrue(self.regrade())

    def test_places_that_cannot_be_true_are_refused(self):
        first, rest = self.lengths[:5], self.lengths[5:]
        self.finished(log_of(first), log_of(rest))
        honest = lane._load(self.out / "run.json")["attempts"]
        size = self.log.stat().st_size
        for places in ((0, size + 1), (-1, 5), (6, 5), (0, None), (0, "5"), (False, 5), (0, 5.0)):
            with self.subTest(places):
                self.save([{**attempt, "server_log_start": place} for attempt, place in zip(copy.deepcopy(honest), places)])
                self.refused("run.json does not say where each attempt begins in server.log")
        self.save([{**attempt, "server_log_start": place} for attempt, place in zip(copy.deepcopy(honest), (0, 0))])
        self.refused("its attempts do not say what server.log says")
        self.save([{**attempt, "server_log_start": size} for attempt in copy.deepcopy(honest)])  # replies that no attempt owns
        self.refused("its attempts do not say what server.log says")

    def test_a_report_that_says_something_else_than_its_log_is_refused(self):
        honest = lane._load(self.out / "run.json")["attempts"]
        for change in ({"generations": len(self.lengths) + 1}, {"output_tokens": 1}, {"sampler_chains": ["other"]},
                       {"samplers": [{**honest[0]["server_logged"]["samplers"][0], "temperature": 0.8}]}, {"samplers": []}):
            with self.subTest(change):
                edited = copy.deepcopy(honest)
                edited[0]["server_logged"].update(change)
                self.save(edited)
                self.refused("its attempts do not say what server.log says")
        edited = copy.deepcopy(honest)
        edited[0]["server_logged"] = None
        self.save(edited)
        self.refused("its attempts do not say what server.log says")

    def test_a_report_and_a_log_that_agree_must_still_support_the_replies(self):
        """The rule of the run itself, for a folder in which both were taken from another run."""
        self.finished(log_of([length + 1 for length in self.lengths]))
        self.refused("server_log_does_not_account_for_every_reply")
        self.finished(log_of(self.lengths, temp=0.8))
        self.refused("server_used_another_sampler")
        self.finished(log_of(self.lengths, chain="logits -> temp-ext -> dist"))
        self.refused("server_did_not_sample_greedily")


class PinnedAnswerTests(unittest.TestCase):
    def test_the_harness_grades_against_the_pinned_answers_and_not_the_copy_in_the_run(self):
        """A key changed together with its grade once passed as an identical regrade, on panels without a second scorer."""
        pinned = [{"prompt": "[]", "answer": "right"}, {"prompt": "[]", "answer": "also right"}]
        given = []

        def harness(command, *_rest):
            options = json.loads(command[command.index("--dataset-args") + 1])
            given.extend(lane._jsonl(Path(options["openai_mrcr"]["local_path"]) / "default_train.jsonl"))

        for own in ('{"answer":"what the model said","prompt":"[]"}\n', None):
            with self.subTest(own=own), tempfile.TemporaryDirectory() as temporary:
                private, scratch = Path(temporary) / "private", Path(temporary) / "scratch"
                for folder in (private / "harness", private / "dataset", scratch):
                    folder.mkdir(parents=True)
                if own:
                    (private / "dataset/default_train.jsonl").write_text(own)
                identity = {"protocol": "paired_v1", "sampler": None, "limits": {"output_tokens_per_item": 256, "request_timeout_seconds": 30}, "model": {"label": "a"},
                            "server": {"mode": "managed"}, "generation": {"seed": 1}}
                given.clear()
                with mock.patch.object(lane, "read_rows", return_value=pinned), mock.patch.object(lane, "_offline", side_effect=harness), \
                        mock.patch.object(lane, "harness_env", return_value={}), mock.patch.object(lane, "_closed_base", return_value="http://127.0.0.1:9/v1"), \
                        mock.patch.object(lane, "ingest", return_value=[{"scores": {"mrcr_score": 0.5}}]):
                    scores = lane._regrade_evalscope(Path(temporary), private, scratch, lane.load_panel("mrcr-2needle-12-v1"), "a", identity)
                self.assertEqual((given, scores), (pinned, [{"mrcr_score": 0.5}]))
                self.assertEqual((private / "dataset/default_train.jsonl").read_text() if own else None, own, "the run itself stays as it was")


if __name__ == "__main__":
    unittest.main()
