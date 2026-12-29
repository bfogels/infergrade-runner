"""Which definitions of the capability index a worker offers, and that a job runs the very one that it names.

Old and new are paired on both sides against a stand-in Hub. The index run is the real one, with the lane, the downloads and the machine
replaced as in test_capability_index_job.py. No model, no Hub and no network.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import test_capability_index_job as worker  # its stand-in machine, worker and Hub
from with_linux_servers import setUpModule, tearDownModule  # noqa: E402,F401
from test_capability_index_job import FakeHub, JOB, OFFER, index, index_job
from infergrade import capability_index_definition as definition, cli, experimental_jobs as jobs

CURRENT, OLDER = definition.V02, definition.LAST_CANDIDATE  # both are offered by every worker: their files never change
DRAFT, OTHER_DRAFT = definition.DRAFT_STABLE_IDS, definition.DRAFT
SHA = {name: definition.load(name)["sha256"] for name in (CURRENT, OLDER, DRAFT, OTHER_DRAFT)}
ANOTHER = "this Runner's %s is another version than the job names"
WITH = index_job.Machine(drafts=(DRAFT,))  # a worker that was started with --offer-draft
NEW = OFFER["with_definitions"]


def old_hub_keeps(field):
    """What a Hub from before `definitions` keeps of a claim: the fields it reads, and nothing else."""
    return {"indexes": {name: {"protocol": one["protocol"], "tiers": list(one["tiers"])} for name, one in field["indexes"].items()}, "setups": field["setups"], "options": field["options"]}


def old_hub_fits(field, job):
    """Its rule for a job of a setup. It writes no `index_sha256`, and hands out no job that has one."""
    one = field["indexes"].get(job["index"])
    return bool("index_sha256" not in job and one and job["tier"] in one["tiers"] and job["protocol"] == one["protocol"] and job["setup"] in field["setups"]
                and job.get("batch", 0) <= field["options"]["batch"])


def new_hub_fits(field, job):
    """The rule of docs/experimental_worker.md for a Hub that reads `definitions`. For a claim without it the old rule stands."""
    if "definitions" not in field:
        return old_hub_fits(field, job)
    one = field["definitions"].get(job["index"])
    return bool(one and job.get("index_sha256", None if one["draft"] else one["sha256"]) == one["sha256"] and job["tier"] in [tier["id"] for tier in one["tiers"]]
                and job["protocol"] == one["protocol"] and job["setup"] in field["setups"] and ("batch" not in job or job["tier"] == one["first_tier"] and job["batch"] <= one["batches"]))


def job(name=CURRENT, sha256=None, **more):
    return {**JOB, "index": name, **({"index_sha256": sha256} if sha256 else {}), **more}


class Offered(worker.RealRunHere):
    def claim(self, machine=index_job.Machine()):
        hub = FakeHub(dict(JOB, setup="nobody"))
        self.once(hub, machine=machine)
        return hub.offer["capability_index"]

    def test_every_definition_is_offered_by_its_version_with_its_tiers_and_a_draft_only_when_it_was_named(self):
        plain, drafts = self.claim(), self.claim(WITH)
        self.assertEqual(list(plain["definitions"]), [CURRENT, OLDER])
        self.assertEqual(plain["definitions"][CURRENT], {"sha256": SHA[CURRENT], "protocol": "reference_v1", "state": "released", "default": True, "draft": False,
                                                         "tiers": [{"id": "quick", "name": "Standard"}, {"id": "standard", "name": "Complete"}], "first_tier": "quick", "batches": 10})
        self.assertEqual(plain["definitions"][OLDER], {"sha256": SHA[OLDER], "protocol": "reference_v1", "state": "candidate", "default": False, "draft": False,
                                                       "tiers": [{"id": "quick"}, {"id": "standard"}, {"id": "full"}], "first_tier": "quick", "batches": 10})
        self.assertEqual(drafts["definitions"], {**plain["definitions"], DRAFT: {
            "sha256": SHA[DRAFT], "protocol": "reference_v1", "state": "draft", "default": False, "draft": True,
            "tiers": [{"id": "quick", "name": "Standard"}, {"id": "standard", "name": "Complete"}], "first_tier": "quick", "batches": 10}})
        both = self.claim(index_job.Machine(drafts=(DRAFT, OTHER_DRAFT)))["definitions"]
        self.assertEqual((list(both), both[OTHER_DRAFT]["first_tier"], both[OTHER_DRAFT]["tiers"]), ([CURRENT, OLDER, DRAFT, OTHER_DRAFT], "standard", [{"id": "standard"}, {"id": "complete"}]))
        # What is said is what the definition says, and nothing of it is written by hand.
        for name, one in both.items():
            found = definition.load(name)
            self.assertEqual(([tier["id"] for tier in one["tiers"]], [tier.get("name") for tier in one["tiers"]], one["first_tier"], one["state"]),
                             (list(found["tiers"]), [tier.get("name") for tier in found["tiers"].values()], definition.first_tier(found), found["state"]))
        # The field that every Hub reads is the same to the last byte, with and without a draft.
        self.assertEqual(json.dumps(plain["indexes"]), json.dumps(drafts["indexes"]))
        self.assertEqual(plain["indexes"], {CURRENT: {"protocol": "reference_v1", "tiers": ["quick", "standard"]}, OLDER: {"protocol": "reference_v1", "tiers": ["quick", "standard", "full"]}})

    def test_the_command_offers_a_draft_only_by_its_full_name_on_the_line(self):
        started = []

        def start(*words):
            err = io.StringIO()
            with mock.patch.object(jobs, "work_once", side_effect=lambda *given: started.append(given[-1]) or {"claimed": False}), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                return cli.main(["experimental-worker", "--once", "--state", str(self.work / "state"), "--api-url", "https://hub.invalid", *words]), err.getvalue()

        file = self.work / "setups.json"
        file.write_text(json.dumps({"setups": self.setups}))
        code, said = start("--capability-index", "--offer-draft", DRAFT, "--offer-draft", DRAFT)
        self.assertEqual((code, started[-1].drafts), (0, (DRAFT,)))
        self.assertIn("also offers %s, a draft, because it was started with --offer-draft" % DRAFT, said)
        self.assertEqual((start("--setups", str(file), "--offer-draft", DRAFT)[0], started[-1].drafts), (0, (DRAFT,)))
        with mock.patch.dict(os.environ, {"INFERGRADE_OFFER_DRAFT": DRAFT, "INFERGRADE_CAPABILITY_INDEX_DRAFT": DRAFT}):  # no variable does what the option does
            code, said = start("--capability-index")
        self.assertEqual((code, started[-1].drafts, "draft" in said), (0, (), False))
        count = len(started)
        for words, sentence in ((("--capability-index", "--offer-draft", "v0.1"), "v0.1 is no draft of this Runner. It has: %s, %s" % (OTHER_DRAFT, DRAFT)),
                                (("--capability-index", "--offer-draft", CURRENT), "is no draft of this Runner")):
            code, said = start(*words)
            self.assertEqual((code, sentence in said, len(started)), (2, True, count), said)
        with mock.patch.object(definition, "load", side_effect=definition.DefinitionError("it is not there")):
            code, said = start("--capability-index", "--offer-draft", DRAFT)
        self.assertEqual((code, "this copy of Runner does not carry %s" % DRAFT in said, len(started)), (2, True, count), said)
        del self.setups["small-q4"][index_job.SETUP_KEY]
        file.write_text(json.dumps({"setups": self.setups}))
        code, said = start("--setups", str(file), "--offer-draft", DRAFT)
        self.assertEqual((code, "--offer-draft needs a worker that runs the capability index" in said, len(started)), (2, True, count), said)


class Pairings(worker.RealRunHere):
    """What each kind of Hub makes of each kind of worker's claim, and what the worker then does with the job."""

    def hand_out(self, given, machine):
        """A Hub that hands out this job. Returns what became of it and the report that was sent, if one was."""
        hub, sent = FakeHub(copy.deepcopy(given)), []
        act = hub.act
        hub.act = lambda action, claim, payload: (sent.append(payload) if action == "result" else None, act(action, claim, payload))[1]
        with tempfile.TemporaryDirectory() as folder:
            before, self.work = self.work, Path(folder)
            self.asked.clear()
            outcome = self.once(hub, machine=machine)
            self.work = before
        return outcome, hub, sent[0]["report"] if sent else None

    def test_an_old_hub_works_with_a_new_worker_as_before_and_never_hears_of_a_draft(self):
        claim = Offered.claim(self, WITH)
        kept = old_hub_keeps(claim)
        self.assertNotIn("draft", json.dumps(kept))
        self.assertTrue(old_hub_fits(kept, job()))
        self.assertFalse(old_hub_fits(kept, job(DRAFT)))
        outcome, hub, report = self.hand_out(job(), WITH)  # no version in the job: the current index, by its name
        self.assertEqual((outcome["status"], hub.status, report["index"]["index"], [name for name, _, _ in self.asked][0]), ("completed", "completed", CURRENT, "gpqa_diamond"))

    def test_a_new_hub_gives_an_old_worker_only_what_it_takes(self):
        old = OFFER["claim"]["capability_index"]  # a claim from before `definitions`
        name = next(iter(old["indexes"]))
        setup = {"setup": "any-sampler"}
        self.assertTrue(new_hub_fits(old, job(name, **setup)))
        self.assertFalse(new_hub_fits(old, job(name, "0123456789abcdef" * 4, **setup)))
        self.assertFalse(new_hub_fits(old, job(DRAFT, SHA[DRAFT], **setup)))

    def test_a_new_hub_and_a_new_worker_run_the_very_definition_that_the_job_names(self):
        claim = Offered.claim(self, WITH)
        few = mock.patch.object(index.escalate, "memory_of", lambda request, cache, say, go=None: {"cache_mib_per_token": 0.2, "other_mib": 100.0, "working_set_mib": 27648.0, "processor_mib": 0.0})
        few.start()  # room for two of the largest place, so an older index asks with its first limit first
        self.addCleanup(few.stop)
        for name, tier, first, limits, words in ((CURRENT, "quick", "gpqa-diamond-50-v1", None, ["--tier-name", "standard"]),
                                                 (CURRENT, "standard", "gpqa-diamond-100-v1", None, ["--tier-name", "complete"]),
                                                 (OLDER, "quick", "gpqa-diamond-50-v1", [8192, 32768], ["--tier", "quick"]),
                                                 (OLDER, "standard", "gpqa-diamond-100-v1", [8192, 32768, 65536], ["--tier", "standard"]),
                                                 (DRAFT, "quick", "gpqa-diamond-50-v1", [8192, 32768], ["--tier-name", "standard"]),
                                                 (DRAFT, "standard", "gpqa-diamond-100-v1", [8192, 32768, 65536], ["--tier-name", "complete"])):
            given, seen, main = job(name, SHA[name], tier=tier), [], index.main
            self.assertTrue(new_hub_fits(claim, given))
            with self.subTest(name=name, tier=tier), mock.patch.object(index, "main", side_effect=lambda line: seen.append(line) or main(line)):  # noqa: B023
                outcome, hub, report = self.hand_out(given, WITH)
                self.assertEqual((outcome["status"], hub.status), ("completed", "completed"), self.said[-5:])
                self.assertEqual((self.asked[0][2]["panel"], (self.asked[0][2].get("escalation") or {}).get("limits"), seen[0][3:5]), (first, limits, words))
                # What goes back names the definition twice, by name and SHA-256: the one it was asked under, and the one it is read with.
                self.assertEqual(report["setup"]["definition"], {"index": name, "sha256": SHA[name]})
                self.assertEqual((report["index"]["index"], report["index"]["definition_sha256"], report["asked_under"]["index"], report["setup"]["tier"]), (name, SHA[name], name, tier))
            self.assertEqual(index.INDEX, CURRENT)  # and the worker is as it was, for its next job
        outcome, hub, report = self.hand_out(job(DRAFT, SHA[DRAFT], batch=2), WITH)
        self.assertEqual((outcome["status"], self.asked[0][2]["panel"], report["setup"]["batch"]), ("completed", "gpqa-diamond-batch-2-v1", 2))

    def test_a_job_that_names_no_slots_runs_with_the_measured_number_and_the_hub_reads_why(self):
        measured, escalate, lane, heard, bursts = index.at_once_measured, index.escalate, index.lane, [], []
        plain = lane.run
        seen = {"cache_mib_per_token": 0.03, "other_mib": 3000.0, "working_set_mib": 27648.0, "processor_mib": 0.0, "settled_mib": 15200.0, "settled_lowest": 14000.0, "settled_middle": 15200.0,
                "settled_highest": 15300.0, "settled_seconds": 45.0, "others_mib": 9000.0, "decided_by": "after_the_load", "looks_before": [9000], "looks_after": [15200]}

        class Heard(index_job.Progress):
            def __call__(self, line):
                super().__call__(line)
                heard.append((line.strip(), dict(self.now or {})))

        def burst(_base, _request, count, *_):
            bursts.append(count)
            return 100.0 * min(count, 8) - count
        patches = [mock.patch.object(target, name, value) for target, name, value in (
            (index, "MEASURED_ON", ("metal",)), (escalate, "memory_of", lambda request, cache, say, go=None: say("looking at the free memory for 45 seconds") or seen), (escalate, "free_mac_mib", lambda _seen: 15200.0),
            (measured, "burst", burst), (measured, "busy", lambda: None), (measured.lane, "_free_port", lambda: 18080),  # no socket is opened
             (measured.lane, "leashed", lambda *_: contextlib.nullcontext()), (measured.lane, "_wait_ready", lambda *_: None),
            (index_job, "Progress", Heard), (lane, "run", lambda *given, settle=None, by_this_macs_memory=False, **named: plain(*given, **named)))]
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            outcome, hub, report = self.hand_out(job(DRAFT, SHA[DRAFT]), WITH)
            self.assertEqual((outcome["status"], hub.status, self.asked[0][2]["concurrency"], report["setup"]["tier"], report["setup"]["slots_given"]), ("completed", "completed", 8, "quick", False), self.said[-5:])
            why = report["components"][0]["at_once_chosen"]
            self.assertEqual((why["used"], why["because"], why["chosen_by"], why["measurement"]["words"]),
                             (8, "fastest_measured", "measured_on_this_machine", "9 at once was 0.1% slower than 8 with every place busy, so 8"))
            self.assertEqual({now.get("stage") for line, now in heard if line.startswith(("looking at", "measuring how"))}, {"preparing"})
            self.assertFalse(report.get("one_queue") or report["setup"].get("one_queue"))
            # A job that names a number is asked with it: nothing is looked at or measured, and the report says that.
            bursts.clear()
            outcome, hub, report = self.hand_out(job(DRAFT, SHA[DRAFT], slots=4), WITH)
            self.assertEqual((outcome["status"], self.asked[0][2]["concurrency"], report["setup"]["slots_given"], bursts), ("completed", 4, True, []))

    def test_a_job_that_this_worker_cannot_run_as_it_is_named_is_refused_before_anything_is_fetched(self):
        wrong, linked = "0" * 64, worker.StandInRun.linked(self)
        on = index_job.Machine(model_fetch=True, drafts=(DRAFT,))
        with_model = {**{key: value for key, value in job(DRAFT, wrong).items() if key != "setup"}, "model": linked}
        for given, machine, status, reason in (
                (job(CURRENT, wrong), WITH, "failed", "this Runner's %s is another version than the job names" % CURRENT),
                (job(OLDER, wrong), WITH, "failed", "this Runner's %s is another version than the job names" % OLDER),
                (job(DRAFT, wrong), WITH, "failed", "this Runner's %s is another version than the job names" % DRAFT),
                (with_model, on, "failed", "this Runner's %s is another version than the job names" % DRAFT),
                (job(DRAFT), WITH, "failed", "a job for a draft of the index must name its version, and this one does not"),
                (job(DRAFT, SHA[DRAFT]), index_job.Machine(), "released", "not started: this worker was not started with --offer-draft %s" % DRAFT),
                (job(OTHER_DRAFT, SHA[OTHER_DRAFT], tier="standard"), WITH, "released", "not started: this worker was not started with --offer-draft %s" % OTHER_DRAFT),
                (job(DRAFT, SHA[DRAFT], tier="full"), WITH, "failed", "this Runner does not know that index or tier"),
                (job(DRAFT, SHA[DRAFT], tier="standard", batch=2), WITH, "failed", "a batch goes with the Standard tier only"),
                (job("capability-index-v0.3", wrong), WITH, "failed", "this Runner does not know that index or tier"),
                (job("capability-index-v1.0-candidate.15", definition.load("capability-index-v1.0-candidate.15")["sha256"]), WITH, "failed",
                 "this Runner's index run asks %s under reference_v1, and no other index" % CURRENT)):
            with self.subTest(reason), mock.patch.object(index_job, "fetched_setup", side_effect=AssertionError("nothing may be fetched")), \
                    mock.patch.object(index, "main", side_effect=AssertionError("nothing may be started")), \
                    mock.patch.object(FakeHub, "act", autospec=True, side_effect=lambda hub, action, claim, payload, act=FakeHub.act: act(
                        hub, action, claim, {**payload, "capability_index": {"options": {"ready": True}}} if action == "claim" else payload)):  # a Hub that hands it out all the same
                outcome, hub, report = self.hand_out(given, machine)
            self.assertEqual((outcome["status"], outcome["reason"], hub.status, report), (status, reason, "failed" if status == "failed" else "queued", None))
            self.assertNotIn(str(self.work), outcome["reason"])
            self.assertEqual((self.fetched, self.asked, index.INDEX), ([], [], CURRENT))

    def test_a_job_that_was_begun_goes_on_under_its_own_version_or_waits(self):
        hub = FakeHub(job(DRAFT, SHA[DRAFT]))
        self.ends = lambda component: "interrupted" if component == "mmlu_pro" else "finished"
        self.assertEqual((self.once(hub, machine=WITH)["status"], hub.status, len(self.asked)), ("interrupted", "queued", 2))
        # Started again without the option: the job goes back, nothing is lost, and no attempt is used.
        outcome = self.once(hub)
        self.assertEqual((outcome["status"], hub.status, hub.started, len(self.asked), (self.folder / "failed.json").exists()), ("released", "queued", False, 2, False))
        # Another version of the draft under the same name does not go on with it.
        with mock.patch.object(definition, "load", side_effect=lambda name=CURRENT, load=definition.load: {**load(name), "sha256": "0" * 64}):
            outcome, _, _ = self.hand_out(job(DRAFT, SHA[DRAFT]), WITH)
            self.assertEqual(outcome["reason"], ANOTHER % DRAFT)
        self.asked.append(("gpqa_diamond", False, {}))  # `hand_out` begins the list again
        self.ends = lambda component: "finished"
        self.assertEqual((self.once(hub, machine=WITH)["status"], hub.status), ("completed", "completed"))
        self.assertEqual([component for component, _, _ in self.asked].count("gpqa_diamond"), 1)

    def test_a_definition_that_changes_or_goes_while_the_worker_runs_is_told_as_it_is(self):
        load = definition.load
        with mock.patch.object(definition, "load", side_effect=lambda name=CURRENT: {**load(name), "sha256": "a" * 64}):
            told = Offered.claim(self, WITH)["definitions"]
        self.assertEqual((told[DRAFT]["sha256"], told[CURRENT]["sha256"]), ("a" * 64, SHA[CURRENT]))  # the current one is the one that this process has in memory and would ask
        with mock.patch.object(definition, "load", side_effect=definition.DefinitionError("gone")):
            self.assertEqual(list(Offered.claim(self, WITH)["definitions"]), [CURRENT])
            with self.assertRaisesRegex(index_job.lane.HarnessError, "this copy of Runner does not carry %s" % DRAFT):
                index_job.definition_for(job(DRAFT, SHA[DRAFT]), index, WITH)


class ReadOnce(Pairings):
    """The definition that is checked against the job is the one that the run works by. A draft's file can change at any moment between."""
    locals().update({name: None for name in dir(Pairings) if name.startswith("test_")})

    def setUp(self):
        super().setUp()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.definitions = Path(folder.name)
        for name in (CURRENT, OLDER, DRAFT):
            (self.definitions / (name + ".json")).write_bytes((definition.FOLDER / (name + ".json")).read_bytes())
        patch = mock.patch.object(definition, "FOLDER", self.definitions)
        patch.start()
        self.addCleanup(patch.stop)

    def change(self):
        """Another draft under the same name: its Standard tier asks the second batch of GPQA Diamond."""
        path = self.definitions / (DRAFT + ".json")
        text = path.read_text(encoding="utf-8")
        path.write_text(text.replace("gpqa-diamond-50-v1", "gpqa-diamond-batch-2-v1"), encoding="utf-8")
        self.assertNotEqual(definition.load(DRAFT)["sha256"], SHA[DRAFT])

    def restored(self):
        """The next ordinary job runs under the released index exactly as before any draft was looked at."""
        self.assertEqual((definition.CURRENT, index.INDEX, index.DEFINITION["sha256"], list(index.TIERS), index_job.most_batches(index)), (CURRENT, CURRENT, SHA[CURRENT], ["quick", "standard"], 10))
        outcome, _, report = self.hand_out(job(CURRENT, SHA[CURRENT]), WITH)
        self.assertEqual((outcome["status"], report["setup"]["definition"], report["index"]["index"], report["setup"]["tier"], self.asked[0][2]["panel"]),
                         ("completed", {"index": CURRENT, "sha256": SHA[CURRENT]}, CURRENT, "quick", "gpqa-diamond-50-v1"))

    def test_a_file_that_changes_after_the_check_changes_nothing_of_the_job(self):
        # The file is another one from the moment that the check is done: before the model is looked for, and long before a question.
        check, load, reads = index_job.definition_for, definition.load, []

        def then_changed(*given):
            found = check(*given)
            self.change()
            reads.clear()
            return found
        with mock.patch.object(index_job, "definition_for", side_effect=then_changed), mock.patch.object(definition, "load", side_effect=lambda name=CURRENT: reads.append(name) or load(name)):
            outcome, _, report = self.hand_out(job(DRAFT, SHA[DRAFT]), WITH)
        self.assertEqual((outcome["status"], reads), ("completed", []))  # nothing read a definition again, to the end of the job
        self.assertEqual((report["setup"]["definition"], report["index"]["definition_sha256"], self.asked[0][2]["panel"]), ({"index": DRAFT, "sha256": SHA[DRAFT]}, SHA[DRAFT], "gpqa-diamond-50-v1"))
        # The next job finds the changed file: the old version is refused, and the new one is offered by its own digest and runs.
        outcome, hub, report = self.hand_out(job(DRAFT, SHA[DRAFT]), WITH)
        now = load(DRAFT)["sha256"]
        self.assertEqual((outcome["status"], outcome["reason"], report, hub.offer["capability_index"]["definitions"][DRAFT]["sha256"]), ("failed", ANOTHER % DRAFT, None, now))
        outcome, _, report = self.hand_out(job(DRAFT, now), WITH)
        self.assertEqual((outcome["status"], report["setup"]["definition"]["sha256"], self.asked[0][2]["panel"]), ("completed", now, "gpqa-diamond-batch-2-v1"))
        self.restored()

    def test_whatever_is_active_when_the_work_begins_is_held_to_the_job_before_anything_is_fetched(self):
        # Should something read the file a second time after all, the job is refused in the same words.
        working_by = index.working_by

        def read_again(found):
            self.change()
            return working_by(definition.load(DRAFT))
        with mock.patch.object(index, "working_by", side_effect=read_again), mock.patch.object(index_job, "fetched_setup", side_effect=AssertionError("nothing may be fetched")), \
                mock.patch.object(index, "main", side_effect=AssertionError("nothing may be started")):
            outcome, hub, report = self.hand_out(job(DRAFT, SHA[DRAFT]), WITH)
        self.assertEqual((outcome["status"], outcome["reason"], hub.status, report, self.fetched, self.asked), ("failed", ANOTHER % DRAFT, "failed", None, [], []))
        self.restored()

    def test_the_released_index_is_back_after_every_ending(self):
        self.hand_out(job(DRAFT, "0" * 64), WITH)
        self.restored()
        for ending in (index_job.lane.HarnessError("the model file could not be fetched"), RuntimeError("a fault"), KeyboardInterrupt()):
            with mock.patch.object(index, "server_files", side_effect=ending):
                self.assertNotEqual(self.hand_out(job(DRAFT, SHA[DRAFT]), WITH)[0]["status"], "completed")
            self.restored()
        # Also where the definition itself cannot be taken up: half of a change is no change.
        with mock.patch.object(definition, "tables", side_effect=[KeyError("tiers"), definition.tables(index.DEFINITION)]):
            self.assertEqual(self.hand_out(job(DRAFT, SHA[DRAFT]), WITH)[0]["status"], "failed")
        self.restored()

    def test_a_folder_that_was_begun_under_another_version_is_not_filled_up_under_this_one(self):
        hub = FakeHub(job(DRAFT, SHA[DRAFT]))
        self.ends = lambda component: "interrupted" if component == "mmlu_pro" else "finished"
        self.assertEqual((self.once(hub, machine=WITH)["status"], len(self.asked)), ("interrupted", 2))
        record = self.folder / "index" / "index-run.json"
        held = json.loads(record.read_text())
        self.assertEqual(held["setup"]["definition"]["sha256"], SHA[DRAFT])
        record.write_text(json.dumps({**held, "setup": {**held["setup"], "definition": {"index": DRAFT, "sha256": "a" * 64}}}))
        self.ends, count = lambda component: "finished", len(self.fetched)
        outcome = self.once(hub, machine=WITH)
        self.assertEqual((outcome["status"], outcome["reason"], len(self.asked), len(self.fetched)), ("failed", ANOTHER % DRAFT, 2, count))
        self.restored()

    def test_the_command_line_runs_by_what_it_was_read_by_and_a_run_by_hand_is_held_to_its_folder(self):
        load, reads = definition.load, []
        out = io.StringIO()

        def line(*words):
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                return index.main([*words, "--index", DRAFT, "--model", str(self.work / "model.json"), "--tier-name", "standard"])
        (self.work / "model.json").write_text(json.dumps({**{key: self.setups["small-q4"]["model"][key] for key in ("label", "path", "sha256")}, "sampler": JOB["sampler"]}))
        with mock.patch.object(definition, "load", side_effect=lambda name=CURRENT: reads.append(name) or load(name)):
            self.assertEqual(line("plan"), 0, out.getvalue())
        self.assertEqual(reads, [DRAFT])  # read once, for its options and for its questions
        place = ("run", "--output", str(self.work / "by-hand"), "--files", str(self.work / "files"))
        self.assertEqual(line(*place), 0, out.getvalue())
        count = len(self.asked)
        self.change()
        self.assertEqual((line(*place), len(self.asked)), (2, count))
        self.assertIn("holds a run with another setup (version of %s" % DRAFT, out.getvalue())
        self.assertEqual(index.INDEX, CURRENT)

    def test_migrate_shows_and_uses_one_reading_of_the_newer_index(self):
        self.once(FakeHub(job(CURRENT, SHA[CURRENT])))
        load, reads = definition.load, []
        with mock.patch.object(definition, "load", side_effect=lambda name=CURRENT: reads.append(name) or load(name)), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(index.main(["migrate", str(self.folder / "index"), "--to", DRAFT]), 0)
        self.assertEqual(reads.count(DRAFT), 1)


class Examples(worker.StandInRun):
    locals().update({name: None for name in dir(worker.StandInRun) if name.startswith("test_")})  # its stand-in run, and none of its tests a second time

    def test_the_shared_rows_with_definitions_hold_on_both_sides(self):
        """experimental_offer_v1.examples.json, `with_definitions`: a worker whose definitions are those of the claim runs what fits and refuses the rest."""
        field = {**OFFER["claim"]["capability_index"], "definitions": NEW["definitions"]}
        named = next(name for name, one in field["definitions"].items() if one["default"])
        load = definition.load
        found = {name: {**load(name), "sha256": one["sha256"]} for name, one in field["definitions"].items()}
        found[OTHER_DRAFT] = load(OTHER_DRAFT)

        def use(name):
            self.run.INDEX, self.run.DEFINITION, self.run.TIERS = name, found[name], {tier: one["panels"] for tier, one in found[name]["tiers"].items()}

        @contextlib.contextmanager
        def working_by(wanted):
            use(wanted["index"])
            try:
                yield
            finally:
                use(named)

        use(named)
        self.run.working_by = working_by
        self.run.main = lambda words: self.main(["--tier" if word == "--tier-name" else word for word in words])  # the stand-in prints the tier
        base = {key: value for key, value in self.setups["small-q4"].items() if key != index_job.SETUP_KEY}
        self.setups = {name: {**base, **({index_job.SETUP_KEY: field["setups"][name]} if name in field["setups"] else {})} for name in OFFER["claim"]["setups"]}
        machine = index_job.Machine(drafts=tuple(name for name, one in field["definitions"].items() if one["draft"]))
        with mock.patch.object(definition, "CURRENT", named), mock.patch.object(definition, "load", side_effect=lambda name=named: found[name]):
            self.assertEqual(index_job.definitions(self.run, machine), field["definitions"])
            for rows, expected in ((NEW["fits"], True), (NEW["does_not_fit"], False), ([row for row in OFFER["fits"] if "setup" in row["job"]], True)):
                for row in rows:
                    with self.subTest(row["why"]), tempfile.TemporaryDirectory() as folder:
                        self.work, self.calls, hub = Path(folder), [], FakeHub(row["job"])
                        self.assertEqual(new_hub_fits(field, row["job"]), expected)
                        self.assertFalse("index_sha256" in row["job"] and old_hub_fits(field, row["job"]))
                        outcome = self.once(hub, machine=machine)
                        self.assertEqual((outcome["status"] == "completed", len(self.calls)), (expected, int(expected)), outcome)


if __name__ == "__main__":
    unittest.main()
