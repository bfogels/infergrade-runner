"""The capability index as a job of the experimental worker.

No model, GPU, server or real Hub. In the first classes the index run is a stand-in that only records how it was called. In
the last one it is the real run, `infergrade.capability_index`, with the lane, the downloads and the machine replaced.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

from infergrade import capability_index_job as index_job
from infergrade import cleanup_hold, cli, llama_cpp_builds, experimental_jobs as jobs, experimental_setup
from infergrade import public_harness as lane
from test_experimental_jobs import EXAMPLES, FakeHub

sys.path[:0] = [str(Path(__file__).resolve().parents[3] / "scripts")]
import capability_index as index  # noqa: E402 - the real run, for the last classes
from infergrade import capability_index_deliver as delivery, transport  # noqa: E402
from infergrade.process_locks import file_lock  # noqa: E402
from candidate_16_is_current import setUpModule, tearDownModule  # noqa: E402, F401 - these tests are of that index
from test_capability_index import left_by_the_lane, regraded, report_of  # noqa: E402 - a report and its regrade as the lane writes them, for any component of the index

REAL_RUN, REAL_FETCH, REAL_REQUEST = index_job.index_run, index.fetch, transport._json_request
OFFER = json.loads((Path(__file__).parent / "experimental_offer_v1.examples.json").read_text())  # what a claim says of the index, and the jobs that fit it
JOB = next(job for job in EXAMPLES["valid"] if job["type"] == index_job.JOB_TYPE)
OPTIONED = [job for job in EXAMPLES["valid"] if job["type"] == index_job.JOB_TYPE and {"batch", "slots", "model"} & set(job)]
LINK = next(job["model"] for job in OPTIONED if set(job.get("model", {})) == {"label", "url", "sha256", "size_bytes"})
CURRENT = index.definition.LAST_CANDIDATE  # the index this Runner runs in these tests
CARD = SimpleNamespace


def made_up_report(rows, **headline):
    """A report in the shape the index run writes, as far as this side reads it. The numbers mean nothing."""
    return {"version": "infergrade.capability_index_run.candidate_3", "experimental": True, "publishable": False, "written": "2026-01-01T00:00:00Z",
            "setup": {"tier": "quick"}, "index": {"index": JOB["index"], "value": 50.0, "interval": [40.0, 60.0], "estimated": False, "not_measured": [], **headline},
            "components": rows}


class Worker(unittest.TestCase):
    """A machine with one setup that allows the index, a stand-in Hub, and nothing that could start a model."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name).resolve()
        (self.work / "files").mkdir()  # the folder that a person named, which has to be there
        self.model, self.server = self.work / "models" / "Some-Model.Q4.gguf", self.work / "llama-server"
        self.model.parent.mkdir()
        self.model.write_bytes(b"GGUF" + b"weights" * 100)
        self.server.write_bytes(b"#!/bin/sh\n")
        self.server.chmod(0o755)
        digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()  # noqa: E731
        self.setups = {"small-q4": {"model": {"label": "some-model-q4", "path": str(self.model), "sha256": digest(self.model)},
                                    "server": {"mode": "managed", "binary": str(self.server), "binary_sha256": digest(self.server), "context_tokens": 8192, "gpu_layers": 99},
                                    index_job.SETUP_KEY: {}}}
        self.said, self.busy, self.cards = [], None, RuntimeError("no NVIDIA card here")
        for patch in (mock.patch.object(jobs.time, "sleep"), mock.patch.object(jobs, "HEARTBEAT_SECONDS", 0.02), mock.patch.object(jobs, "_saved_cuda_mask", return_value=None),
                      mock.patch.object(lane, "readiness_problem", side_effect=lambda *_args: self.busy),
                      mock.patch.object(index_job.cuda_device_policy, "inventory", side_effect=lambda: self.inventory()),
                      mock.patch.dict(os.environ, {"INFERGRADE_HARNESS_CACHE_DIR": str(self.work / "cache")})):
            patch.start()
            self.addCleanup(patch.stop)
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)

    def inventory(self):
        if isinstance(self.cards, Exception):
            raise self.cards
        return self.cards

    def once(self, hub, usable=None, machine=index_job.Machine()):
        queue = jobs.Queue("http://127.0.0.1:1")
        queue.call = hub.call
        return jobs.work_once(queue, self.setups, self.work / "state", self.work / "cache", self.said.append, usable, machine)

    def linked(self, content=b"GGUF, a file that a job names", name="Example-Model-Q4_K_M.gguf", **more):
        """A model by its link: made-up content with its true size and SHA-256."""
        return {**LINK, "url": LINK["url"].rsplit("/", 1)[0] + "/" + name, "sha256": hashlib.sha256(content).hexdigest(), "size_bytes": len(content), **more}

    def by_model(self, model, index_name=None, **more):
        """JOB with a model in the place of its setup."""
        return {**{key: value for key, value in JOB.items() if key != "setup"}, "model": model, **({"index": index_name} if index_name else {}), **more}

    @property
    def folder(self):
        return self.work / "state" / "job-00000001"


class StandInRun(Worker):
    """The worker around an index run that is not run: `main` records its arguments and ends as the test says."""

    def setUp(self):
        super().setUp()
        self.calls, self.ends, self.rows = [], "finished", [{"component": "ifbench", "answered": 30, "score": 0.5}]
        self.run = SimpleNamespace(INDEX=JOB["index"], PROTOCOL="reference_v1", TIERS=index.TIERS, main=self.main,
                                   VERSION="infergrade.capability_index_run.stand_in", DEFINITION=index.DEFINITION, MODELS=copy.deepcopy(index.MODELS), memory_gb=lambda: 36.0, watched=index.watched, accelerator=lambda: "cpu", card_list=index.card_list,
                                   machine=lambda kind: {"accelerator": kind, "system": "Linux", "chip": None, "gpus": []},
                                   UNSETTLED=index.UNSETTLED, NOTHING_ELSE=index.NOTHING_ELSE)
        patch = mock.patch.object(index_job, "index_run", side_effect=lambda: self.run)
        patch.start()
        self.addCleanup(patch.stop)

    def main(self, words):
        self.calls.append(list(words))
        words = [word for word in words if word != "--unattended"]
        option = dict(zip(words[1::2], words[2::2]))
        self.model_named = json.loads(Path(option["--model"]).read_text())
        output = Path(option["--output"])
        output.mkdir(parents=True, exist_ok=True)
        print("capability index: %s, tier %s -> %s" % (self.model_named["label"], option["--tier"], output))  # the run's own first line, which is no refusal
        ends, self.ends = self.ends, "finished"
        if ends == "stopped":
            print("stopped. The same command continues.", file=sys.stderr)
            return 3
        if ends in ("left", "left, then Ctrl-C", "left, then a fault"):
            (output / "index-run.json").write_text(json.dumps({"notes": {"ifbench": {"problem": None}, "livecodebench": {"problem": self.LEFT, "may_still_run": [54321]}}}))
            if ends != "left":
                raise KeyboardInterrupt if ends.endswith("Ctrl-C") else ValueError("a fault after the note")
            print("%s Check and end PID 54321 first, then the same command continues." % index.NOTHING_ELSE)
            return 3
        if ends.startswith("refused: "):
            print("capability index: %s" % ends[len("refused: "):], file=sys.stderr)
            return 2
        (output / "index-report.json").write_text(json.dumps(made_up_report(self.rows, **({} if ends == "finished" else {"complete": False}))))
        (output / "index-report.txt").write_text("stays here")
        return 0 if ends == "finished" else 2

    def sent(self, hub):
        """Every body that went to the stand-in Hub as a result."""
        bodies, act = [], hub.act

        def keep(action, claim, payload):
            if action == "result":
                bodies.append(payload)
            return act(action, claim, payload)
        hub.act = keep
        return bodies

    def test_the_job_and_the_setup_become_the_runs_own_command(self):
        hub = FakeHub(JOB)
        self.assertEqual((self.once(hub)["status"], hub.status), ("completed", "completed"))
        self.assertEqual(self.calls, [["run", "--model", str(self.folder / "index-model.json"), "--tier", "quick", "--hours", "12.0", "--unattended",
                                       "--output", str(self.folder / "index"), "--files", str(self.work / "state" / index_job.FILES)]])
        # The model is the setup's file under the setup's label, to be checked against the setup's digest, with the sampler that the job quotes.
        self.assertEqual(self.model_named, {**self.setups["small-q4"]["model"], "sampler": JOB["sampler"]})
        # Only the tier's own benchmarks, with the index's own limits, on the server that the index pins.
        for word in ("--components", "--reply-limit", "--tool-use-diagnostic", "--terminal-bench", "--terminal-bench-turns", "--server-binary", "--share-machine", "--seed", "--slots"):
            self.assertNotIn(word, self.calls[0])
        self.assertIn("capability index: some-model-q4, tier quick -> %s" % (self.folder / "index"), self.said)  # what the run prints is this worker's output

    def test_a_job_for_the_current_index_is_a_job_like_any_other(self):
        job = dict(JOB, index=CURRENT)
        jobs.validate_job(job)
        self.run.INDEX = CURRENT
        for tier in index_job.known_tiers(CURRENT):
            with self.subTest(tier), tempfile.TemporaryDirectory() as folder:
                self.work, hub = Path(folder).resolve(), FakeHub(dict(job, tier=tier))
                self.assertEqual((self.once(hub)["status"], hub.status, self.calls[-1][3:5]), ("completed", "completed", ["--tier", tier]))

    def test_the_time_limit_becomes_hours_that_the_run_cuts_to_the_same_seconds(self):
        self.assertEqual(index_job.hours_of(43200), 12.0)
        for seconds in (1, 10, 115, 119, 3599, 3600, 3601, 86399, 604799, 604800, *range(100, 604800, 997)):
            hours = float(repr(index_job.hours_of(seconds)))  # as the command line carries it
            self.assertEqual(int(hours * 3600), seconds)  # the run's own `int(hours * 3600)`
            self.assertLess(abs(3600 * hours - seconds), 1)  # what the Hub's reader allows
        words, _ = index_job.arguments(dict(JOB, tier="full", limits={"component_wall_seconds": 115}), self.setups["small-q4"], self.folder, "0,1")
        self.assertEqual((words[3:7], words[-2:]), (["--tier", "full", "--hours", repr(115.5 / 3600)], ["--cards", "0,1"]))

    def test_the_cards_are_the_workers_choice_in_the_runs_words(self):
        two = [CARD(uuid="GPU-aaaaaaaa-0000-0000-0000-000000000001", index=1), CARD(uuid="GPU-aaaaaaaa-0000-0000-0000-000000000000", index=0)]
        self.assertIsNone(index_job.cards())  # no NVIDIA card: the run decides, and on a Mac it has nothing to decide
        self.cards = two
        self.assertEqual(index_job.cards(), "0,1")  # nothing chosen: all of them, as for the worker's other jobs
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": two[0].uuid}):  # the worker's saved selection
            self.assertEqual(index_job.cards(), "1")
            hub = FakeHub(JOB)
            self.assertEqual(self.once(hub)["status"], "completed")
            self.assertEqual(self.calls[0][-2:], ["--cards", "1"])
            self.assertNotIn("GPU-", json.dumps(self.calls))  # a report names what the run was given, and a UUID stays here
        for given, cards in (("1", "1"), ("1,0", "1,0"), ("GPU-AAAAAAAA-0000-0000-0000-000000000000", "0")):
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": given}):
                self.assertEqual(index_job.cards(), cards)
        for given in ("", "GPU-bbbbbbbb-0000-0000-0000-000000000000", "0,GPU-aaaaaaaa-0000-0000-0000-000000000000"):
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": given}), self.assertRaisesRegex(lane.HarnessError, "by its number or its full UUID"):
                index_job.cards()
        self.cards = RuntimeError("no NVIDIA card here")
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
            self.assertIsNone(index_job.cards())

    def test_a_job_that_cannot_run_here_is_refused_in_plain_words_before_the_run_is_called(self):
        other = {"settings": {"temperature": 0.7}, "source": JOB["sampler"]["source"]}
        for change, job, reason in (
                (lambda: None, dict(JOB, setup="other"), "this Runner has no setup with that name"),
                (lambda: self.setups["small-q4"].pop(index_job.SETUP_KEY), JOB, "this setup does not allow the capability index"),
                (lambda: self.setups["small-q4"].update({index_job.SETUP_KEY: {"sampler": other}}), JOB, "the job's sampler is not the one this setup names"),
                (lambda: setattr(self.run, "INDEX", CURRENT), JOB, "this Runner's index run asks %s under reference_v1, and no other index" % CURRENT),
                (lambda: setattr(self.run, "TIERS", {"quick": {}}), dict(JOB, tier="full"), "this Runner's %s has no tier with that name" % JOB["index"])):
            with self.subTest(reason), tempfile.TemporaryDirectory() as folder:
                before, tiers = copy.deepcopy(self.setups), self.run.TIERS
                self.work, hub = Path(folder), FakeHub(job)
                change()
                outcome = self.once(hub)
                self.assertEqual((outcome["status"], outcome["reason"], hub.status, self.calls), ("failed", reason, "failed", []))
                self.setups, self.run.INDEX, self.run.TIERS = before, JOB["index"], tiers

    def test_a_setup_that_names_its_sampler_takes_a_job_that_quotes_the_same(self):
        quoted = {"settings": {"temperature": 0.6, "top_p": 0.95, "top_k": 20.0}, "source": JOB["sampler"]["source"]}  # 20 and 20.0 are one setting
        self.setups["small-q4"][index_job.SETUP_KEY] = {"sampler": quoted}
        hub = FakeHub(JOB)
        self.assertEqual(self.once(hub)["status"], "completed")
        self.assertEqual(self.model_named["sampler"], JOB["sampler"])  # the report repeats the job's own, which the Hub compares

    def test_a_copy_of_runner_without_the_run_refuses_and_does_not_offer(self):
        for patch in (mock.patch.object(index_job, "index_run", REAL_RUN), mock.patch.object(index_job, "runner_root", return_value=self.work)):
            patch.start()
            self.addCleanup(patch.stop)
        self.assertEqual((index_job.not_carried(), index_job.known_tiers(CURRENT)), (index_job.NOT_CARRIED, ()))
        with self.assertRaisesRegex(jobs.JobError, "does not know that index or tier"):  # an installed Runner has no definition either
            jobs.validate_job(JOB)
        self.assertNotIn(index_job.JOB_TYPE, jobs.offer_now(self.setups)[0])
        with self.assertRaisesRegex(lane.HarnessError, index_job.NOT_CARRIED):
            index_job.run(JOB, self.folder, self.setups, self.said.append)

    def test_the_index_is_offered_only_where_a_setup_allows_it(self):
        both = ["endpoint-performance", "public-benchmark"]
        hub = FakeHub(dict(JOB, setup="nobody"))
        self.once(hub)
        self.assertEqual(hub.offer["types"], [*both, index_job.JOB_TYPE])
        self.assertEqual(hub.offer["types"], list(jobs.TYPES))
        del self.setups["small-q4"][index_job.SETUP_KEY]
        self.once(hub)
        self.assertEqual(hub.offer["types"], both)
        self.assertEqual(index_job.offer_problem(self.setups), index_job.NOT_ALLOWED)

    def test_a_claim_says_which_index_and_tiers_run_here_and_which_setups_allow_the_index(self):
        quoted = {"settings": {"temperature": 0.6, "top_p": 0.95, "top_k": 20}, "source": JOB["sampler"]["source"]}
        self.setups["named"] = {**copy.deepcopy(self.setups["small-q4"]), index_job.SETUP_KEY: {"sampler": quoted}}
        self.setups["plain"] = {key: value for key, value in self.setups["small-q4"].items() if key != index_job.SETUP_KEY}
        hub = FakeHub(dict(JOB, setup="nobody"))
        self.once(hub)
        self.assertEqual(set(hub.offer), {"claim_id", "types", "setups", "ready", "capability_index"})
        self.assertEqual((hub.offer["setups"], hub.offer["ready"]), (["named", "plain", "small-q4"],) * 2)  # every setup by name, as before
        self.assertEqual(hub.offer["capability_index"], {"report_format": self.run.VERSION,  # the format of the report this Runner's run would write
                                                         "indexes": {CURRENT: {"protocol": "reference_v1", "tiers": list(index.TIERS)}},  # the definition's own order
                                                         "setups": {"named": {"sampler": quoted}, "small-q4": {}},
                                                         "options": hub.offer["capability_index"]["options"],  # see the test of the options
                                                         "definitions": hub.offer["capability_index"]["definitions"]})  # see test_capability_index_definitions_offer
        self.assertEqual(index_job.runnable(), {index.INDEX: {"protocol": index.PROTOCOL, "tiers": list(index.TIERS)}})  # the index the run asks, and no other
        self.assertNotIn(str(self.work), json.dumps(hub.offer))  # names, numbers and a link to a model card: no file and no folder
        with mock.patch.object(index_job, "index_run", REAL_RUN):  # the real run names the format its reports carry
            self.assertEqual(index_job.offer(hub.offer["types"], self.setups)["capability_index"]["report_format"], index.VERSION)
        # A run that cannot be loaded writes no report. The claim then names no index, so no job fits, and no format.
        with mock.patch.object(index_job, "index_run", side_effect=lane.HarnessError("the capability index run could not be loaded: a file is being edited")):
            self.assertEqual(index_job.offer(hub.offer["types"], self.setups)["capability_index"], {"indexes": {}, "setups": hub.offer["capability_index"]["setups"]})
        # Only what a worker started with --only-ready could use now.
        self.model.rename(self.model.with_suffix(".away"))
        gone = FakeHub(dict(JOB, setup="nobody"))
        self.once(gone, experimental_setup.Usable(self.setups, self.work / "cache"))
        self.assertEqual((gone.offer["setups"], index_job.JOB_TYPE in gone.offer["types"], "capability_index" in gone.offer), ([], False, False))
        self.model.with_suffix(".away").rename(self.model)
        # A machine without a setup for the index does not name the type, and its claim is word for word what it was before the field.
        for name in ("named", "small-q4"):
            del self.setups[name][index_job.SETUP_KEY]
        self.once(hub)
        self.assertEqual((set(hub.offer), hub.offer["types"]), ({"claim_id", "types", "setups", "ready"}, ["endpoint-performance", "public-benchmark"]))
        self.assertEqual(index_job.offer(hub.offer["types"], self.setups), {})

    def test_the_offer_stays_small_and_says_nothing_of_setups_that_are_not_offered(self):
        longest = {"settings": {name: high for name, (_low, high) in lane.SAMPLER_RANGES.items()}, "source": JOB["sampler"]["source"] + "x" * (300 - len(JOB["sampler"]["source"]))}
        self.assertIsNone(index_job.sampler_problem(longest))
        many = {"setup-%02d-%s" % (number, "x" * 55): {**self.setups["small-q4"], index_job.SETUP_KEY: {"sampler": longest}} for number in range(jobs.MOST_SETUPS)}
        types, offered, missing = jobs.offer_now(many)
        field = index_job.offer(types, offered)["capability_index"]
        self.assertEqual((len(field["setups"]), missing), (jobs.MOST_SETUPS, None))
        # 64 setups with the longest sampler that there can be, and the listed models, of which each takes about 370 characters. The Hub takes 64 of those.
        self.assertLess(len(json.dumps(field)) - len(json.dumps(field["options"].get("builtin_models", {}))), 40_000)
        self.assertLess(max(len(json.dumps(one)) for one in field["options"]["builtin_models"].values()), 700)
        self.assertLessEqual(len(field["options"]["builtin_models"]), 64)
        # The whole claim, as it is sent. The Hub names no size of its own, only 64 setups and 64 models, so this is Runner's: with as many models as the Hub takes, each as long as the longest here, it stays under 96 kB.
        whole = {"claim_id": "0" * 32, "types": types, "setups": sorted(offered), "ready": sorted(offered), "capability_index": field}
        models = [len(json.dumps({name: one})) for name, one in field["options"]["builtin_models"].items()]
        self.assertLess(len(json.dumps(whole)) + (64 - len(models)) * max(models), 96_000)
        # One setup more and the worker offers no setup at all. The type is still named, as before, and no setup is said to allow it.
        many["one-more"] = self.setups["small-q4"]
        types, offered, missing = jobs.offer_now(many)
        self.assertEqual((index_job.JOB_TYPE in types, index_job.offer(types, offered)["capability_index"]["setups"], missing), (True, {}, jobs.TOO_MANY))

    def test_the_examples_of_an_offer_are_what_this_runner_claims_and_what_it_then_runs(self):
        """experimental_offer_v1.examples.json is for the Hub as well. Here: a machine with these setups makes this claim, every
        job that fits it runs, and every job that does not fit fails before the run is called."""
        claim, field = OFFER["claim"], OFFER["claim"]["capability_index"]
        (named, one), = field["indexes"].items()
        base = {key: value for key, value in self.setups["small-q4"].items() if key != index_job.SETUP_KEY}
        setups = {name: {**base, **({index_job.SETUP_KEY: field["setups"][name]} if name in field["setups"] else {})} for name in claim["setups"]}

        def fits(job):  # the rule of docs/hub-jobs.md, as a Hub applies it to the claim
            index_named, model = field["indexes"].get(job["index"]), job.get("model", {})
            allowed = field["setups"].get(job["setup"]) if "setup" in job else (options["builtin_models"].get(model["builtin"]) if "builtin" in model else {}) if options["model_fetch"] else None
            return bool(index_named and job["tier"] in index_named["tiers"] and job["protocol"] == index_named["protocol"]
                        and allowed is not None and allowed.get("sampler", job["sampler"]) == job["sampler"]
                        and ("builtin" not in model or "sha256" not in model or (options.get("builtin_identity") is True and allowed["sha256"] == model["sha256"]))
                        and ("split_manifest" not in model or options.get("split_models") is True) and not re.search(r"-\d{5}-of-\d{5}\.gguf$", model.get("url", ""))
                        and job.get("batch", 0) <= options["batch"] and job.get("slots", 0) <= options["slots"])

        options = field["options"]
        self.setups, self.run.INDEX, self.run.VERSION, self.run.memory_gb = setups, named, field["report_format"], lambda: options["memory_bytes"] / 2**30
        self.run.MODELS = {name: {"label": model["label"], "sha256": model["sha256"], "bytes": model["size_bytes"], "sampler": model["sampler"], "file": name + ".gguf",
                                  "url": LINK["url"]} for name, model in options["builtin_models"].items()}
        self.assertEqual(list(self.run.TIERS), one["tiers"])
        self.run.accelerator, self.run.machine = lambda: "metal", lambda kind: {**options["machine"], "os": None, "python": "3.12.1"}
        holds = mock.patch.object(index_job.metal_memory, "recommended_working_set", return_value=options["model_memory_bytes"])
        holds.start()
        self.addCleanup(holds.stop)
        machine = index_job.Machine(model_fetch=options["model_fetch"])
        free = mock.patch.object(index_job, "_free_bytes", return_value=options["free_disk_bytes"])
        free.start()
        self.addCleanup(free.stop)
        self.assertRegex(field["report_format"], r"^infergrade\.capability_index_run\.[a-z0-9_]+$")  # as the run names its formats
        with mock.patch.multiple(index_job.definition, CURRENT=named, LAST_CANDIDATE=named):  # the example's index is the current one for as long as the test runs
            hub = FakeHub(dict(JOB, setup="nobody"))
            self.once(hub, machine=machine)
            self.assertEqual(list(hub.offer["capability_index"].pop("definitions")), [named])  # said since then, and the rest is the claim as it was
            self.assertEqual({key: value for key, value in hub.offer.items() if key != "claim_id"}, {key: value for key, value in claim.items() if key != "claim_id"})
        self.assertTrue(OFFER["fits"] and OFFER["does_not_fit"])
        for rows, expected in ((OFFER["fits"], True), (OFFER["does_not_fit"], False)):
            for row in rows:
                with self.subTest(row["why"]), tempfile.TemporaryDirectory() as folder:
                    self.work, self.calls, job = Path(folder), [], row["job"]
                    self.assertEqual(fits(job), expected)
                    hub = FakeHub(job)
                    act = hub.act  # a Hub that hands the job out whatever the claim says, as one from before the field does
                    hub.act = lambda action, claim_id, payload: act(action, claim_id, dict(payload, ready=[job.get("setup")]) if action == "claim" else payload)
                    outcome = self.once(hub, machine=machine)
                    self.assertEqual((outcome["status"], hub.status, len(self.calls)), ("completed", "completed", 1) if expected else ("failed", "failed", 0))

    def test_a_batch_and_a_number_at_once_become_the_runs_own_options(self):
        plain = index_job.arguments(JOB, self.setups["small-q4"], self.folder, "0")[0]
        job = dict(JOB, batch=3, slots=4)
        words = index_job.arguments(job, self.setups["small-q4"], self.folder, "0")[0]
        self.assertEqual(words, plain[:-2] + ["--batch", "3", "--slots", "4"] + plain[-2:])
        self.assertEqual(index_job.arguments(dict(JOB, slots=16), self.setups["small-q4"], self.folder, None)[0], plain[:-2] + ["--slots", "16"])
        hub = FakeHub(job)
        self.assertEqual((self.once(hub)["status"], self.calls[0][-4:]), ("completed", ["--batch", "3", "--slots", "4"]))
        # Every batch that some benchmark of the quick tier has, and none beyond.
        most = index_job.most_batches(index)
        self.assertEqual(most, 10)
        for batch, wanted in ((most, ("completed", None)), (most + 1, ("failed", "this Runner's %s has batches 1 to 10 and no other" % JOB["index"]))):
            with self.subTest(batch), tempfile.TemporaryDirectory() as folder:
                self.work, self.calls = Path(folder), []
                outcome = self.once(FakeHub(dict(JOB, batch=batch)))
                self.assertEqual((outcome["status"], outcome.get("reason"), len(self.calls)), (*wanted, int(batch == most)))

    def test_a_claim_says_what_a_job_may_ask_beside_a_tier_and_a_setup(self):
        hub = FakeHub(dict(JOB, setup="nobody"))
        with mock.patch.object(index_job, "_free_bytes", side_effect=lambda place: {self.work / "state" / index_job.FILES: 5, self.work / "big": 7}[place]):
            self.once(hub)
            said = hub.offer["capability_index"]["options"]
            self.assertEqual(said, {"batch": 10, "slots": 16, "model_fetch": False, "ready": False, "builtin_identity": True, "split_models": True, "free_disk_bytes": 5, "memory_bytes": 36 * 2**30, "model_memory_bytes": 36 * 2**30, "machine": {"accelerator": "cpu", "system": "Linux", "gpus": []}, "builtin_models": {
                name: {"label": model["label"], "sha256": model["sha256"], "size_bytes": model["bytes"], "sampler": model["sampler"]} for name, model in index.MODELS.items()}})
            self.once(hub, machine=index_job.Machine(self.work / "big", True))
            self.assertEqual(hub.offer["capability_index"]["options"], {**said, "model_fetch": True, "ready": True, "free_disk_bytes": 7})
            # A busy machine starts no model of either kind now, and the claim still says what it has.
            self.busy = "another local model server is running"
            self.assertEqual(self.once(hub, machine=index_job.Machine(self.work / "big", True)), {"claimed": False, "status": "busy", "reason": self.busy})
            self.assertEqual((hub.offer["ready"], hub.offer["setups"], hub.offer["capability_index"]["options"]["ready"]), ([], ["small-q4"], False))
        self.assertNotIn(str(self.work), json.dumps(hub.offer))
        self.run.memory_gb = lambda: None  # not known, so not said
        self.run.machine = mock.Mock(side_effect=OSError)
        with mock.patch.object(index_job.shutil, "disk_usage", side_effect=OSError):
            self.once(hub)
        self.assertEqual(set(hub.offer["capability_index"]["options"]), {"batch", "slots", "model_fetch", "ready", "builtin_identity", "split_models", "builtin_models"})
        self.assertGreater(index_job._free_bytes(self.work / "not" / "made" / "yet"), 0)  # the disk it will be on

    def test_a_report_without_the_machines_memory_is_read_and_continued_as_before(self):
        now = {"accelerator": "metal", "system": "Darwin", "chip": "Apple M5 Max", "gpus": [], "cpu_count": 18, "memory_bytes": 36 * 2**30}
        self.assertFalse(index.another_machine({name: value for name, value in now.items() if name != "memory_bytes"}, now))
        with mock.patch.object(index, "memory_gb", return_value=None), mock.patch.object(index.packet, "inventory", return_value={**now, "machine": "arm64", "os": None, "python": "3"}), \
                mock.patch.object(index.packet, "command_output", return_value=""):
            self.assertNotIn("memory_bytes", index.machine("metal"))

    def test_a_claim_names_the_cards_that_a_job_would_use_as_its_report_will(self):
        found = [CARD(uuid="GPU-%08d-0000-0000-0000-000000000000" % number, index=number, memory_mib=24564) for number in (0, 1)]
        self.run.machine = lambda kind: {"accelerator": kind, "gpus": [{"index": "0"}, {"index": "1"}]}
        for kind, visible, policy, wanted in (("cuda", None, None, "0,1"), ("cuda", None, [found[1].uuid], "1"), ("cuda", None, [found[1].uuid, found[0].uuid], "0,1"), ("cuda", "1", [found[0].uuid], "1"),
                                              ("cuda", "1,0", None, "0,1"), ("cuda", found[0].uuid, None, "0"), ("cuda", "", None, None), ("cuda", None, ["GPU-gone"], None), ("metal", None, None, None), ("cpu", None, None, None)):
            with self.subTest(kind=kind, visible=visible, policy=policy), mock.patch.dict(os.environ), mock.patch.object(index_job.cuda_device_policy, "inventory", return_value=found), \
                    mock.patch.object(index_job.cuda_device_policy, "load_policy", return_value={"devices": [{"uuid": name} for name in policy]} if policy else None):
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                if visible is not None:
                    os.environ["CUDA_VISIBLE_DEVICES"] = visible
                self.run.accelerator = lambda: kind  # noqa: B023
                said = index_job.options(self.run, index_job.Machine(), False)["machine"]
                self.assertEqual(said.get("cards"), wanted)
                if wanted:  # what the worker hands to the run as --cards becomes the same words in setup.cards
                    if policy and visible is None:
                        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(policy)
                    words = index_job.arguments(JOB, self.setups["small-q4"], self.folder, index_job.cards())[0]
                    self.assertEqual(index.card_list(words[words.index("--cards") + 1]), wanted)

    def test_a_claim_describes_the_machine_as_a_report_does(self):
        cards = [{"index": "0", "name": "NVIDIA GeForce RTX 4090", "memory.total": "24564", "driver_version": "570.1", "serial": "never asked", "memory.free": "24000"}] * 2
        for patch in (mock.patch.object(index, "memory_gb", return_value=36.0), mock.patch.object(index_job.cuda_device_policy, "inventory", return_value=[CARD(uuid="a", index=0, memory_mib=24564)])):
            patch.start()
            self.addCleanup(patch.stop)
        for kind, chip, seen in (("cuda", "", {"system": "Linux", "machine": "x86_64", "os": "Ubuntu 24.04", "gpus": cards}), ("metal", "Apple M5 Max\n", {"system": "Darwin", "machine": "arm64", "os": None, "gpus": []})):
            self.run.machine, self.run.accelerator = lambda kind: index.machine(kind), lambda: kind  # noqa: B023 - the code that fills a report's setup.machine
            with mock.patch.object(index.packet, "inventory", return_value={**seen, "cpu_count": 18, "python": "3.12.1", "glibc": "2.39", "docker": True, "topology": []}) as looked, \
                    mock.patch.object(index.packet, "command_output", return_value=chip):
                in_a_report = index.machine(kind)
                said = index_job.options(self.run, index_job.Machine(), False)["machine"]
                self.assertEqual(said.pop("cards", None), "0" if kind == "cuda" else None)  # a report has it beside the machine, in setup.cards
                self.assertEqual({**in_a_report, **said}, in_a_report)
                self.assertEqual(said["memory_bytes"], 36 * 2**30)
                self.assertEqual(set(in_a_report) - set(said), {"python", "chip"} if kind == "cuda" else {"python", "os"})
                self.assertEqual(said["gpus"], [{"index": "0", "name": "NVIDIA GeForce RTX 4090", "memory.total": "24564", "driver_version": "570.1"}] * 2 if kind == "cuda" else [])
                index_job.options(self.run, index_job.Machine(), False)
                self.assertEqual(looked.call_count, 2)  # the report's here, and one for all claims
        self.run.machine = lambda kind: {}
        self.assertNotIn("machine", index_job.options(self.run, index_job.Machine(), False))

    def test_a_claim_says_how_much_memory_a_model_is_loaded_into(self):
        card = lambda number, mib: CARD(uuid="GPU-%08d-0000-0000-0000-000000000000" % number, index=number, memory_mib=mib)  # noqa: E731
        found, main, metal = [card(0, 24564), card(1, 24564), card(2, 12288)], 36 * 2**30, 28991029248
        two = {"devices": [{"uuid": found[0].uuid}, {"uuid": found[2].uuid}]}
        for kind, working_set, visible, policy, inventory, wanted in (
                ("metal", metal, None, None, None, metal), ("metal", None, None, None, None, main), ("cpu", metal, None, None, None, main),
                ("cuda", metal, None, None, found, (24564 * 2 + 12288) * 2**20), ("cuda", None, None, two, found, (24564 + 12288) * 2**20), ("cuda", None, "1", two, found, 24564 * 2**20),
                ("cuda", None, "%s,%s" % (found[2].uuid, found[1].uuid), None, found, (24564 + 12288) * 2**20), ("cuda", None, "", None, found, None), ("cuda", None, "7", None, found, None),
                ("cuda", None, None, {"devices": [{"uuid": "GPU-gone"}]}, found, None), ("cuda", None, None, None, RuntimeError("no nvidia-smi"), None), (None, metal, None, None, None, None)):
            with self.subTest(kind=kind, visible=visible, wanted=wanted), mock.patch.dict(os.environ), \
                    mock.patch.object(index_job.metal_memory, "recommended_working_set", return_value=working_set), mock.patch.object(index_job.cuda_device_policy, "load_policy", return_value=policy), \
                    mock.patch.object(index_job.cuda_device_policy, "inventory", side_effect=inventory if isinstance(inventory, Exception) else None, return_value=inventory):
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                if visible is not None:
                    os.environ["CUDA_VISIBLE_DEVICES"] = visible
                self.run.accelerator = mock.Mock(return_value=kind) if kind else mock.Mock(side_effect=index.IndexError_("another kind of machine"))
                self.assertEqual(index_job.model_memory_bytes(self.run), wanted)
                said = index_job.options(self.run, index_job.Machine(), False)
                self.assertEqual((said.get("model_memory_bytes"), "model_memory_bytes" in said, said["memory_bytes"]), (wanted, wanted is not None, main))
        with mock.patch.object(index_job.metal_memory.platform, "system", return_value="Linux"):
            self.assertIsNone(index_job.metal_memory.recommended_working_set.__wrapped__())
        with mock.patch.object(index_job.metal_memory.platform, "system", return_value="Darwin"), mock.patch.object(index_job.metal_memory.ctypes, "CDLL", side_effect=OSError("no Metal")):
            self.assertIsNone(index_job.metal_memory.recommended_working_set.__wrapped__())

    def test_a_worker_without_setups_offers_the_index_alone_and_runs_a_job_that_names_its_model(self):
        self.setups, machine = {}, index_job.Machine(self.work / "files", True)
        self.assertEqual(jobs.offer_now({}, None, machine), ([index_job.JOB_TYPE], {}, None))
        self.assertEqual(experimental_setup.Usable({}, self.work / "cache", machine).now()[1:], ({}, None))
        for usable in (None, experimental_setup.Usable({}, self.work / "cache", machine)):
            with tempfile.TemporaryDirectory() as folder:
                self.work, hub, self.calls = Path(folder), FakeHub(self.by_model(self.linked())), []
                self.assertEqual((self.once(hub, usable, machine)["status"], hub.status, len(self.calls)), ("completed", "completed", 1))
                self.assertEqual((hub.offer["types"], hub.offer["setups"], hub.offer["ready"], hub.offer["capability_index"]["setups"]), ([index_job.JOB_TYPE], [], [], {}))
                self.assertEqual(self.once(hub, usable, machine), {"claimed": False})
        with mock.patch.object(index_job, "not_carried", return_value=index_job.NOT_CARRIED):
            self.assertEqual(jobs.offer_now({}, None, machine), ([], {}, index_job.NOT_CARRIED))

    def test_a_worker_with_setups_and_none_that_can_run_still_takes_a_job_that_names_its_model(self):
        self.model.unlink()
        machine = index_job.Machine(None, True)
        with mock.patch.object(experimental_setup, "_benchmark_problem", return_value="the harness is not prepared"):
            usable, hub = experimental_setup.Usable(self.setups, self.work / "cache", machine), FakeHub(self.by_model(self.linked()))
            self.assertEqual(usable.now(), ([index_job.JOB_TYPE], {}, None))
            self.assertEqual((self.once(hub, usable, machine)["status"], hub.offer["types"], hub.offer["setups"]), ("completed", [index_job.JOB_TYPE], []))

    def test_a_job_that_names_its_model_uses_the_cards_that_the_worker_chose(self):
        machine, seen = index_job.Machine(None, True), []
        self.cards = [CARD(uuid="GPU-aaaaaaaa-0000-0000-0000-000000000000", index=0), CARD(uuid="GPU-aaaaaaaa-0000-0000-0000-000000000001", index=1)]
        main = self.run.main
        self.run.main = lambda words: seen.append(os.environ.get("CUDA_VISIBLE_DEVICES")) or main(words)
        with mock.patch.object(jobs, "_saved_cuda_mask", return_value=self.cards[1].uuid):
            self.assertEqual(self.once(FakeHub(self.by_model(self.linked())), machine=machine)["status"], "completed")
        self.assertEqual((seen, self.calls[0][-2:], os.environ.get("CUDA_VISIBLE_DEVICES")), ([self.cards[1].uuid], ["--cards", "1"], None))

    def test_a_job_that_names_its_model_becomes_the_runs_own_model_file(self):
        place, model, listed = self.work / "files", self.linked(), index.MODELS["spark-x2.6-4b"]
        with mock.patch.object(index_job, "_free_bytes", return_value=10**12):
            self.assertEqual(self.once(FakeHub(self.by_model(model)), machine=index_job.Machine(place, True))["status"], "completed")
            self.assertEqual(self.calls[0][self.calls[0].index("--files") + 1], str(place))
            self.assertEqual(self.model_named, {"label": model["label"], "url": model["url"], "sha256": model["sha256"], "bytes": model["size_bytes"], "sampler": JOB["sampler"],
                                                "file": "Example-Model-Q4_K_M-%s.gguf" % model["sha256"][:12]})
            self.assertEqual(index.load_model(str(self.folder / "index-model.json")), {**self.model_named, "cards": "0"})  # the run takes it as it is
            # A built-in model is the run's own entry, with nothing changed.
            job = self.by_model({"builtin": "spark-x2.6-4b"}, sampler=listed["sampler"])
            shutil.rmtree(self.work / "state")
            self.assertEqual(self.once(FakeHub(job), machine=index_job.Machine(place, True))["status"], "completed")
            self.assertEqual(self.model_named, listed)
            # A file that is there already is used, whatever its name is. One with its name, and other content, is not written over.
            place.mkdir(exist_ok=True)
            small = {**listed, "bytes": 5, "sha256": hashlib.sha256(b"right").hexdigest()}
            self.run.MODELS["spark-x2.6-4b"] = small
            (place / listed["file"]).write_bytes(b"wrong")
            named = index_job.fetched_setup(job, self.run, place)["model"]
            self.assertEqual(named["file"], "%s-%s.gguf" % (listed["file"][:-5], small["sha256"][:12]))
            (place / "mine.gguf").write_bytes(b"right")
            self.assertEqual(index_job.fetched_setup(job, self.run, place)["model"]["file"], "mine.gguf")
            (place / listed["file"]).write_bytes(b"right")
            self.assertEqual(index_job.fetched_setup(job, self.run, place)["model"]["file"], listed["file"])
        # What the run could not hold is refused before it begins, and what it has of the file already counts.
        job = self.by_model(model)
        with mock.patch.object(index_job, "_free_bytes", return_value=model["size_bytes"] - 1):
            with self.assertRaisesRegex(lane.HarnessError, "not enough free disk"):
                index_job.fetched_setup(job, self.run, place)
            (place / ("Example-Model-Q4_K_M-%s.gguf.partial" % model["sha256"][:12])).write_bytes(b"G")
            self.assertEqual(index_job.fetched_setup(job, self.run, place)["model"]["sha256"], model["sha256"])

    def test_a_built_in_model_is_the_file_that_the_job_names_or_the_job_is_refused_before_anything_starts(self):
        machine, listed = index_job.Machine(self.work / "files", True), index.MODELS["spark-x2.6-4b"]
        for sha, wanted in ((listed["sha256"], ("completed", None, 1)), (None, ("completed", None, 1)),  # by the name alone, as a Hub from before this asks it
                            ("0" * 64, ("failed", "this Runner's built-in model spark-x2.6-4b is another file than the job names", 0))):
            with self.subTest(sha=sha), tempfile.TemporaryDirectory() as folder, mock.patch.object(index_job, "_free_bytes", return_value=10**12):
                self.work, self.calls = Path(folder), []
                hub = FakeHub(self.by_model({"builtin": "spark-x2.6-4b", **({"sha256": sha} if sha else {})}, sampler=listed["sampler"]))
                outcome = self.once(hub, machine=machine)
                self.assertEqual((outcome["status"], outcome.get("reason"), len(self.calls)), wanted)
                self.assertFalse((self.work / "files").exists())
                if sha != "0" * 64:
                    self.assertEqual(self.model_named, listed)

    def test_a_second_file_of_a_listed_model_is_offered_and_taken_by_its_own_digest_alone(self):
        machine = index_job.Machine(self.work / "files", True)
        for name, sibling, sha in (("nanbeige4.3-3b-q8_0", "nanbeige4.3-3b", "ce7e36fe9782fbe45d960d3dcca0fce46026b7cffdc7c209ddb8b10b75aad097"),
                                   ("cascade-3-30b-a3b-q8_0", "cascade-3-30b-a3b", "82900b52e767786fe6511b198df0c92202a45fbec642801479dcbc16b4f69537"),
                                   ("nemochonk-nano-95b-a7b-ud-iq2_xxs", "nemochonk-nano-95b-a7b-ud-q2_k_xl", "72a642e0b534291b6af359d08813d31d674d33cd0c5312ee035c0dc081b55839")):
            listed, refused = index.MODELS[name], "this Runner's built-in model %s is another file than the job names"
            near = sha[:-1] + ("0" if sha[-1] != "0" else "1")
            for builtin, named, wanted in ((name, sha, ("completed", None, 1)), (name, near, ("failed", refused % name, 0)), (name, index.MODELS[sibling]["sha256"], ("failed", refused % name, 0)),
                                           (sibling, sha, ("failed", refused % sibling, 0))):
                with self.subTest(builtin, sha=named), tempfile.TemporaryDirectory() as folder, mock.patch.object(index_job, "_free_bytes", return_value=10**12):
                    self.work, self.calls = Path(folder), []
                    hub = FakeHub(self.by_model({"builtin": builtin, "sha256": named}, sampler=listed["sampler"]))
                    outcome = self.once(hub, machine=machine)
                    self.assertEqual((outcome["status"], outcome.get("reason"), len(self.calls)), wanted)
                    offered = hub.offer["capability_index"]["options"]["builtin_models"]
                    self.assertEqual(offered[name], {"label": listed["label"], "sha256": sha, "size_bytes": listed["bytes"], "sampler": listed["sampler"]})
                    self.assertEqual({key for key in offered[name] if offered[name][key] != offered[sibling][key]}, {"label", "sha256", "size_bytes"})
                    if wanted[2]:
                        self.assertEqual(self.model_named, listed)

    def test_a_job_that_names_its_model_is_refused_in_plain_words_where_it_cannot_run(self):
        on, off, other = index_job.Machine(None, True), index_job.Machine(), {"settings": {"temperature": 0.9}, "source": JOB["sampler"]["source"]}
        for machine, model, sampler, reason in (
                (off, self.linked(), JOB["sampler"], "this worker was not started with --capability-index, so it fetches no model that a job names"),
                (on, {"builtin": "nobody-4b"}, JOB["sampler"], "this Runner has no built-in model with that name"),
                (on, {"builtin": "spark-x2.6-4b"}, other, "the job's sampler is not the one this Runner's built-in model names"),
                (on, self.linked(size_bytes=10**12), JOB["sampler"], "there is not enough free disk for the model file")):
            with self.subTest(reason), tempfile.TemporaryDirectory() as folder, mock.patch.object(index_job, "_free_bytes", return_value=10**9):
                self.work, hub = Path(folder), FakeHub(self.by_model(model, sampler=sampler))
                act = hub.act
                hub.act = lambda action, claim_id, payload: act(action, claim_id, {**payload, "capability_index": {"options": {"ready": True}}} if action == "claim" else payload)  # noqa: B023
                outcome = self.once(hub, machine=machine)
                self.assertEqual((outcome["status"], outcome["reason"], hub.status, self.calls), ("failed", reason, "failed", []))

    def test_the_command_starts_without_a_setup_file_only_with_capability_index(self):
        started = []

        def start(*words):
            out, err = io.StringIO(), io.StringIO()
            with mock.patch.object(jobs, "work_once", side_effect=lambda *given: started.append(given) or {"claimed": False}), \
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                return cli.main(["experimental-worker", "--once", "--state", str(self.work / "state"), "--api-url", "https://hub.invalid", *words]), err.getvalue()
        code, err = start()
        self.assertEqual((code, started), (2, []))
        self.assertIn("give --setups, or --capability-index to run the capability index jobs that name their own model", err)
        self.assertEqual(start("--capability-index")[0], 0)
        self.assertEqual((started[-1][1], started[-1][-1]), ({}, index_job.Machine(None, True)))
        code, err = start("--capability-index", "--files", str(self.work / "big"))
        self.assertEqual((code, "there is no folder at %s" % (self.work / "big") in err, (self.work / "big").exists()), (2, True, False))
        (self.work / "big").mkdir()
        self.assertEqual(start("--capability-index", "--only-ready", "--files", str(self.work / "big"))[0], 0)
        self.assertEqual(started[-1][-1], index_job.Machine(self.work / "big", True))
        file = self.work / "setups.json"
        file.write_text(json.dumps({"setups": self.setups}))
        self.assertEqual(start("--setups", str(file))[0], 0)  # as before
        self.assertEqual((started[-1][1], started[-1][-1]), (self.setups, index_job.Machine()))
        with mock.patch.object(index_job, "not_carried", return_value=index_job.NOT_CARRIED):
            before = len(started)
            code, err = start("--capability-index")
            self.assertEqual((code, len(started)), (2, before))
            self.assertIn(index_job.NOT_CARRIED, err)

    def test_a_worker_that_offers_only_what_can_run_offers_the_index_without_a_prepared_benchmark(self):
        with mock.patch.object(experimental_setup, "_benchmark_problem", return_value="the harness is not prepared"):
            usable = experimental_setup.Usable(self.setups, self.work / "cache")
            self.assertEqual(usable.now(), ([index_job.JOB_TYPE], self.setups, None))  # its run prepares what it asks
            hub = FakeHub(JOB)
            self.assertEqual((self.once(hub, usable)["status"], hub.offer["types"], len(self.calls)), ("completed", [index_job.JOB_TYPE], 1))
            del self.setups["small-q4"][index_job.SETUP_KEY]
            self.assertEqual(experimental_setup.Usable(self.setups, self.work / "cache").now(), ([], self.setups, "the harness is not prepared"))

    def test_an_interrupted_job_goes_back_and_the_same_job_continues_in_the_same_folder(self):
        hub, self.ends = FakeHub(JOB), "stopped"
        outcome = self.once(hub)
        self.assertEqual((outcome["status"], outcome["stop"], hub.status, hub.calls[-1]), ("interrupted", True, "queued", "release"))
        self.assertFalse((self.folder / "result.json").exists())
        self.assertEqual((self.once(hub)["status"], hub.status), ("completed", "completed"))
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.calls[0], self.calls[1])  # the same folder, which is how the run continues by itself
        self.assertEqual(self.calls[0][self.calls[0].index("--output") + 1], str(self.work / "state" / "job-00000001" / "index"))
        self.assertEqual((self.once(hub), len(self.calls)), ({"claimed": False}, 2))

    LEFT = "LiveCodeBench stopped here, because the program of problem a in /private/somewhere left 1 process(es) running: PID 54321"

    def everything_sent(self, hub):
        """Every body of every call to the stand-in Hub, by its action."""
        bodies, call = [], hub.call

        def keep(path, payload):
            bodies.append((path.rsplit("/", 1)[1], copy.deepcopy(payload)))
            return call(path, payload)
        hub.call = keep
        return bodies

    def holds(self):
        return [path for path in (self.work / "state" / cleanup_hold.NAME, self.work / "cache" / cleanup_hold.NAME) if path.is_file()]

    def clear(self):
        """The person's command, as the stop names it."""
        command = next(line for line in reversed(self.said) if "--clear-hold" in line).split("infergrade ", 1)[1]
        with contextlib.redirect_stderr(io.StringIO()) as said:
            self.assertEqual(cli.main(shlex.split(command)), 0)
        return said.getvalue()

    def test_a_cleanup_stop_fails_the_job_for_good_holds_the_machine_and_tells_the_hub_a_fixed_sentence(self):
        for ends in ("left", "left, then Ctrl-C", "left, then a fault"):  # the run's record decides, however the call ended
            with self.subTest(ends), tempfile.TemporaryDirectory() as folder:
                self.work, self.ends, self.said, hub = Path(folder).resolve(), ends, [], FakeHub(JOB)
                sent = self.everything_sent(hub)
                outcome = self.once(hub)
                self.assertEqual((outcome["status"], outcome["reason"], outcome["stop"], hub.status), ("failed", cleanup_hold.REASON, True, "failed"))
                self.assertNotIn("release", hub.calls)
                self.assertEqual({key: value for key, value in sent[-1][1].items() if key != "claim_id"}, {"reason": cleanup_hold.REASON, "started": True})
                self.assertNotRegex(cleanup_hold.REASON, r"[0-9/\\]")
                self.assertLessEqual(len(cleanup_hold.REASON), 300)  # as the Hub takes it
                for private in ("54321", "problem a", "/private", str(self.work)):
                    self.assertNotIn(private, json.dumps(sent))
                self.assertEqual(len(self.holds()), 2)
                self.assertEqual({tuple(one["may_still_run"]) for one in cleanup_hold.look(self.work / "state", self.work / "cache").records}, {(54321,)})
                self.assertIn("Check and end PID 54321 first. Then end the hold with: infergrade experimental-worker --clear-hold %s --state %s" % (
                    cleanup_hold.look(self.work / "state", self.work / "cache").name, self.work / "state"), self.said[-1])

    def test_a_held_machine_starts_nothing_for_any_worker_until_a_person_ends_the_hold(self):
        hub, self.ends = FakeHub(JOB), "left"
        self.once(hub)
        other = self.work / "other-state"  # a second worker of this machine shares only the cache
        for state, cache in ((self.work / "state", self.work / "cache"), (other, self.work / "cache"), (self.work / "state", self.work / "other-cache")):
            fresh = FakeHub(JOB)  # another job waits
            queue = jobs.Queue("http://127.0.0.1:1")
            queue.call = fresh.call
            with self.subTest(state=state.name, cache=cache.name), self.assertRaisesRegex(jobs.OnHold, "PID 54321 first.*--clear-hold [0-9a-f]{16} --state"):
                jobs.work_once(queue, self.setups, state, cache, self.said.append)
            self.assertEqual((fresh.calls, fresh.status, len(self.calls)), ([], "queued", 1))
        self.assertIn("by job-00000001", self.clear())
        self.assertEqual(self.holds(), [])
        self.assertEqual((self.once(hub), len(self.calls)), ({"claimed": False}, 1))  # the failed job does not come back
        # Put back in the queue by its owner's Hub, the same job continues in its folder, and the old note is no new stop.
        hub.status, self.ends = "queued", "stopped"
        self.assertEqual((self.once(hub)["status"], hub.status, self.holds()), ("interrupted", "queued", []))
        self.assertEqual((self.once(hub)["status"], hub.status, len(self.calls)), ("completed", "completed", 3))
        self.assertEqual(self.calls[0], self.calls[2])

    def test_the_same_program_left_running_again_holds_again(self):
        hub, self.ends = FakeHub(JOB), "left"
        self.once(hub)
        self.clear()
        hub.status, self.ends = "queued", "left"  # word for word the same note
        self.assertEqual((self.once(hub)["status"], len(self.holds())), ("failed", 2))

    def test_an_ended_hold_lets_the_worker_take_another_job(self):
        self.ends = "left"
        self.once(FakeHub(JOB))
        self.clear()
        shutil.rmtree(self.folder)  # the stand-in Hub gives every job the same id
        hub = FakeHub(JOB)
        self.assertEqual((self.once(hub)["status"], hub.status), ("completed", "completed"))

    def test_the_hold_is_there_after_a_restart_in_another_process(self):
        self.ends = "left"
        self.once(FakeHub(JOB))
        setups = self.work / "setups.json"
        setups.write_text(json.dumps({"setups": self.setups}))
        source = Path(jobs.__file__).resolve().parents[1]
        env = {**os.environ, "PYTHONPATH": str(source), "INFERGRADE_CONFIG_DIR": str(self.work / "config")}
        words = [sys.executable, "-m", "infergrade.cli", "experimental-worker", "--state", str(self.work / "state")]
        start = lambda *more: subprocess.run([*words, *more], env=env, capture_output=True, text=True, timeout=120)  # noqa: E731
        run = ("--setups", str(setups), "--api-url", "http://127.0.0.1:1", "--once")
        held = start(*run)
        self.assertEqual((held.returncode, held.stdout), (2, ""), held.stderr)
        self.assertIn("error: this machine is on hold", held.stderr)
        self.assertRegex(held.stderr, "--clear-hold [0-9a-f]{16} --state %s" % (self.work / "state"))
        unnamed = start("--clear-hold")  # refused, with the command that would do it
        self.assertEqual((unnamed.returncode, len(self.holds())), (3, 2))
        self.assertEqual(start("--clear-hold", re.search("--clear-hold ([0-9a-f]{16}) ", unnamed.stderr)[1]).returncode, 0)
        self.assertEqual(self.holds(), [])
        self.assertNotIn("on hold", start(*run).stderr)  # it gets as far as the Hub, which is not there
        self.assertIn("there is no hold", start("--clear-hold").stderr)
        self.assertIn("give --setups, or --capability-index", start("--api-url", "http://127.0.0.1:1").stderr)

    def test_a_worker_without_a_setup_file_is_held_too_and_the_hold_ends_with_neither_option(self):
        self.ends = "left"
        self.once(FakeHub(JOB))
        hub, state = FakeHub(self.by_model(self.linked())), str(self.work / "state")

        def start(*words):
            with mock.patch.object(jobs.Queue, "call", lambda _queue, path, payload: hub.call(path, payload)), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                return cli.main(["experimental-worker", "--state", state, *words]), err.getvalue()
        run = ("--capability-index", "--once", "--api-url", "http://127.0.0.1:1")
        code, err = start(*run)
        self.assertEqual((code, hub.calls, len(self.calls)), (2, [], 1))
        self.assertIn("error: this machine is on hold", err)
        self.assertEqual((start("--clear-hold", re.search("--clear-hold ([0-9a-f]{16}) ", err)[1])[0], self.holds()), (0, []))
        shutil.rmtree(self.folder)  # the stand-in Hub gives every job the same id
        self.assertEqual((start(*run)[0], hub.status, len(self.calls)), (0, "completed", 2))

    def test_a_job_that_names_its_model_and_ends_in_a_cleanup_stop_holds_the_machine_too(self):
        self.setups, machine = {}, index_job.Machine(self.work / "files", True)
        hub, self.ends = FakeHub(self.by_model(self.linked())), "left"
        outcome = self.once(hub, machine=machine)
        self.assertEqual((outcome["status"], outcome["reason"], outcome["stop"], hub.status, len(self.holds())), ("failed", cleanup_hold.REASON, True, "failed", 2))
        later = FakeHub(self.by_model(self.linked()))
        with self.assertRaisesRegex(jobs.OnHold, "PID 54321 first"):
            self.once(later, machine=machine)
        self.assertEqual((later.calls, len(self.calls)), ([], 1))
        # A worker killed before it could write the hold finds the note first, also where the model could not be fetched any more.
        for path in self.holds():
            path.unlink()
        (self.folder / "failed.json").unlink()
        hub.status = "queued"
        with mock.patch.object(index_job, "_free_bytes", return_value=1):
            self.assertEqual((self.once(hub, machine=machine)["reason"], len(self.holds()), len(self.calls)), (cleanup_hold.REASON, 2, 1))

    def test_the_worker_ends_after_a_cleanup_stop_and_claims_nothing_more(self):
        setups = self.work / "setups.json"
        setups.write_text(json.dumps({"setups": self.setups}))
        hub, self.ends = FakeHub(JOB), "left"
        args = SimpleNamespace(setups=str(setups), state=str(self.work / "state"), once=False, poll_seconds=0.0)
        with mock.patch.object(jobs.Queue, "call", lambda _queue, path, payload: hub.call(path, payload)), contextlib.redirect_stdout(io.StringIO()) as out, \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(jobs.command(args, "http://127.0.0.1:1"), 4)
            self.assertEqual(jobs.command(args, "http://127.0.0.1:1"), 2)
        self.assertEqual((hub.calls.count("claim"), json.loads(out.getvalue())["reason"]), (1, cleanup_hold.REASON))

    def test_a_failure_that_the_hub_did_not_hear_is_sent_from_a_held_worker_which_still_claims_nothing(self):
        hub, self.ends = FakeHub(JOB), "left"
        act = hub.act

        def deaf(action, claim, payload):
            if action == "fail":
                raise jobs.Unreachable("the Hub is down")
            return act(action, claim, payload)
        hub.act = deaf
        self.assertEqual((self.once(hub)["status"], hub.status), ("unconfirmed", "claimed"))
        with self.assertRaises(jobs.OnHold):
            self.once(hub)
        self.assertTrue((self.work / "state" / "claim.json").is_file())
        hub.act = act
        with self.assertRaises(jobs.OnHold):
            self.once(hub)
        self.assertEqual((hub.status, hub.calls.count("claim"), (self.work / "state" / "claim.json").exists(), len(self.calls)), ("failed", 1, False, 1))

    def test_a_job_that_the_hub_took_back_still_holds_the_machine(self):
        hub, main = FakeHub(JOB), self.main

        def cancelled(words):
            hub.status = "cancelled"
            for _ in range(500):
                if hub.calls.count("heartbeat"):
                    break
                threading.Event().wait(0.01)
            return main(words)
        self.ends, self.run.main = "left", cancelled
        with lane._Stop():  # the worker tells its run to stop with a SIGTERM
            outcome = self.once(hub)
        self.assertEqual((outcome["status"], outcome["stop"], hub.status, len(self.holds())), ("lost", True, "cancelled", 2))
        self.assertNotIn("fail", hub.calls)

    def test_a_worker_killed_between_the_runs_note_and_the_hold_is_held_when_the_job_is_claimed_again(self):
        hub, self.ends = FakeHub(JOB), "left"
        with mock.patch.object(cleanup_hold, "keep", side_effect=SystemExit), self.assertRaises(SystemExit):
            self.once(hub)
        self.assertEqual((self.holds(), hub.status), ([], "claimed"))
        self.assertEqual((self.once(hub)["status"], hub.status, len(self.holds()), len(self.calls)), ("failed", "failed", 2, 1))

    def test_a_hold_that_another_worker_writes_stops_a_run_and_its_job_goes_back(self):
        hub = FakeHub(JOB)

        def main(words):
            with lane._Stop() as stop:
                cleanup_hold.write(self.work / "other-state", self.work / "cache", "job-00000002", "b" * 32, "left", [54321])
                for _ in range(500):
                    if stop.reason:
                        return 3
                    threading.Event().wait(0.01)
            self.fail("the run was not stopped")
        self.run.main = main
        self.assertEqual((self.once(hub)["status"], hub.status), ("interrupted", "queued"))
        self.assertIn("PID 54321", self.said[-1])
        self.clear()  # with this worker's folder: the hold in the other worker's folder ends with it
        self.assertFalse(cleanup_hold.present(self.work / "other-state", self.work / "cache"))

    def test_the_line_for_an_index_job_names_its_tier_batch_and_model(self):
        for job, words in ((dict(JOB), "capability-index, %s, tier %s, setup small-q4" % (JOB["index"], JOB["tier"])), (dict(JOB, index=CURRENT), "capability-index, tier %s, setup small-q4" % JOB["tier"]),
                           (self.by_model(self.linked(), tier="quick", batch=2), "capability-index, " + JOB["index"] + ", tier quick, batch 2, model %s" % LINK["label"]),
                           (self.by_model({"builtin": "spark-x2.6-4b"}), "capability-index, %s, tier %s, model spark-x2.6-4b" % (JOB["index"], JOB["tier"]))):
            self.assertEqual(jobs.asked_for(job), ": " + words)

    def test_heartbeats_say_how_far_the_run_is_by_the_lines_it_prints(self):
        hub, main, seen, panel = FakeHub(JOB), self.run.main, [], index.TIERS["quick"]["gpqa_diamond"]
        self.run.COMPONENTS = index.COMPONENTS
        sent, questions = self.everything_sent(hub), len(lane.load_panel(panel)["item_ids"])

        def beat():
            """What the next heartbeat that begins from now on says."""
            count = len([1 for action, _ in sent if action == "heartbeat"])
            for _ in range(1000):
                beats = [payload for action, payload in sent if action == "heartbeat"]
                if len(beats) > count + 1:
                    seen.append(beats[-1].get("progress"))
                    return
                threading.Event().wait(0.01)

        def talks(words):
            for line in ("preparing evalscope", "[2 of 4] GPQA Diamond, %s" % panel, "   31 of 50 items answered", "   reply limit 32768: 21 of 50 items, 4 at once",
                         "   3 of 21 items answered", "[3 of 4] A benchmark that nobody knows, some-panel-v1", "   7 of 9 items answered"):
                print(line)
                beat()
            return main(words)
        self.run.main = talks
        self.assertEqual(self.once(hub)["status"], "completed")
        at = {"component": "gpqa_diamond", "done": 1, "components": 4}
        self.assertEqual(seen, [{"stage": "preparing"}, {**at, "answered": 0, "of": questions}, {**at, "answered": 31, "of": 50}, {**at, "answered": 0, "of": 21},
                                {**at, "answered": 3, "of": 21}, None, None])  # the lane left no record here that says which asking it is
        self.assertIn("   31 of 50 items answered", self.said)

    def test_progress_says_which_asking_it_is_from_the_lanes_own_record(self):
        self.run.COMPONENTS, runs = index.COMPONENTS, self.work / "runs"
        progress, panel = index_job.Progress(self.said.append, runs), index.TIERS["quick"]["gpqa_diamond"]
        at = {"component": "gpqa_diamond", "done": 0, "components": 4}
        self.assertEqual(progress.now, {"stage": "preparing"})
        progress("[1 of 4] GPQA Diamond, %s" % panel)
        (runs / "gpqa_diamond").mkdir(parents=True)
        (runs / "gpqa_diamond/run.json").write_text(json.dumps({"identity": {lane.ESCALATION: {"escalates": True, "limits": [8192, 16384, 32768]}}}))
        for line, now in (("   reply limit 8192: 50 of 50 items", {"answered": 0, "of": 50}), ("   47 of 50 items answered", {"answered": 47, "of": 50}),
                          ("   reply limit 16384: 25 of 50 items, 4 at once", {"answered": 0, "of": 25, "asking": 2, "reply_limit": 16384, "cut_off_at": 8192}),
                          ("   1 of 25 items answered", {"answered": 1, "of": 25, "asking": 2, "reply_limit": 16384, "cut_off_at": 8192}),
                          ("   reply limit 32768: 9 of 50 items, 2 at once", {"answered": 0, "of": 9, "asking": 3, "reply_limit": 32768, "cut_off_at": 16384}),
                          ("   reply limit 5: 9 of 50 items", {"answered": 0, "of": 9})):  # a limit that the record does not have
            progress(line)
            self.assertEqual(progress.now, {**at, **now})
        # A job that is continued begins with the asking it had reached. The next benchmark is at its first.
        progress("[1 of 4] GPQA Diamond, %s" % panel)
        progress("   reply limit 32768: 9 of 50 items, 2 at once")
        self.assertEqual(progress.now["asking"], 3)
        progress("[2 of 4] IFBench, %s" % index.TIERS["quick"]["ifbench"])
        self.assertFalse({"asking", "reply_limit", "cut_off_at"} & set(progress.now))

    def test_the_lane_says_a_limit_in_the_words_that_progress_listens_for(self):
        """The line is the lane's own (`public_harness_escalate.run_locked`), and so is the record. Another wording must fail here."""
        import inspect
        from infergrade import public_harness_escalate as escalate
        self.assertIn('say("reply limit %d: %d of %d items%s" % (limit, len(asks), len(whole["item_ids"]), ", %d at once" % at_once', inspect.getsource(escalate.run_locked))
        for words in ("reply limit %d: %d of %d items" % (8192, 5, 50), "reply limit %d: %d of %d items, %d at once" % (8192, 5, 50, 4)):
            self.assertTrue(index_job.Progress._LIMIT.fullmatch("   " + words))

    def test_while_a_run_measures_how_many_at_once_the_hub_hears_that_it_prepares(self):
        patch = mock.patch.object(index_job, "index_run", lambda: index)
        patch.start()
        self.addCleanup(patch.stop)
        progress, panel = index_job.Progress(self.said.append), index.TIERS["quick"]["gpqa_diamond"]
        heard = []
        for line in ("[1 of 4] GPQA Diamond, %s" % panel, "   looking at the free memory for 45 seconds", "   loading the model once to see how much memory a question needs",
                     "   looking at the free memory again, now that the model was loaded once",
                     "   9 at once (memory estimate, by this Mac's free memory)", "   measuring how many at once this server writes fastest: 1, 2, 3, 4, 7, 8, 9. A setup measurement, not a result about the model",
                     "   9 at once was 18.6% slower than 8 with every place busy, so 8. Tokens a second: 8 at once 361 (81 s)", "   loading the model", "   3 of 50 items answered"):
            progress(line)
            heard.append(progress.now.get("stage") or (progress.now["component"], progress.now["answered"]))
        self.assertEqual(heard, [("gpqa_diamond", 0), *["preparing"] * 6, ("gpqa_diamond", 0), ("gpqa_diamond", 3)])
        self.assertEqual(len(self.said), 9)  # and the worker's own output has every line
        progress("   looking at the free memory for 45 seconds: this run goes on with 8 at once")
        self.assertEqual(progress.now, {"stage": "preparing"})
        for line in ("   measuring how many at once this server writes fastest: 7. A", "[2 of 4] MMLU-Pro, %s" % index.TIERS["quick"]["mmlu_pro"]):  # one that ended there takes nothing along
            progress(line)
        self.assertEqual((progress.now["component"], progress.now["done"], progress.aside), ("mmlu_pro", 1, None))

    def test_an_older_hub_that_refuses_the_progress_field_does_not_lose_the_job(self):
        hub, main, enough = FakeHub(JOB), self.run.main, threading.Event()
        self.run.COMPONENTS = index.COMPONENTS
        act, beats = hub.act, []

        def older(action, claim, payload):
            if action == "heartbeat":
                beats.append(set(payload))
                if len(beats) > 1 and "progress" not in beats[-1] and any("progress" in beat for beat in beats[:-2]):
                    enough.set()
                if set(payload) != {"claim_id"}:
                    return 400, {"detail": "unknown field: progress"}
            return act(action, claim, payload)
        hub.act = older

        def asks(words):
            print("[1 of 4] GPQA Diamond, %s" % index.TIERS["quick"]["gpqa_diamond"])
            self.assertTrue(enough.wait(10))
            return main(words)
        self.run.main = asks
        self.assertEqual((self.once(hub)["status"], hub.status), ("completed", "completed"))
        self.assertEqual(sum("progress" in beat for beat in beats), 1)
        self.assertEqual(sum("does not take how far a run is" in line for line in self.said), 1)

    def test_a_hold_that_cannot_be_read_holds(self):
        (self.work / "state").mkdir()
        (self.work / "state" / cleanup_hold.NAME).write_text("{")
        hub = FakeHub(JOB)
        with self.assertRaisesRegex(jobs.OnHold, "Check first that nothing of it still runs"):
            self.once(hub)
        self.assertEqual(hub.calls, [])

    def test_an_ordinary_stop_leaves_no_hold(self):
        for ends in ("stopped", "a signal"):
            with self.subTest(ends), tempfile.TemporaryDirectory() as folder:
                self.work, hub, plain = Path(folder).resolve(), FakeHub(JOB), self.main

                def signalled(words):
                    with lane._Stop() as stop:
                        os.kill(os.getpid(), signal.SIGTERM)
                        for _ in range(500):
                            if stop.reason:
                                break
                            threading.Event().wait(0.01)
                    return plain(words)  # noqa: B023 - called here and now
                self.ends, self.run.main = "stopped", plain if ends == "stopped" else signalled
                outcome = self.once(hub)
                self.assertEqual((outcome["status"], outcome["stop"], hub.status, hub.calls[-1], self.holds()), ("interrupted", True, "queued", "release", []))
                self.run.main = plain
                self.assertEqual((self.once(hub)["status"], hub.status), ("completed", "completed"))

    def test_a_finished_run_is_never_run_again_when_the_hub_did_not_hear_of_it(self):
        hub = FakeHub(JOB)
        act = hub.act

        def deaf(action, claim, payload):
            if action == "result":
                raise jobs.Unreachable("the Hub is down")
            return act(action, claim, payload)
        hub.act = deaf
        self.assertEqual((self.once(hub)["status"], hub.status), ("unconfirmed", "claimed"))
        saved = json.loads((self.folder / "result.json").read_text())
        hub.act = act
        self.assertEqual((self.once(hub)["status"], hub.status, len(self.calls)), ("completed", "completed", 1))
        self.assertEqual(hub.digest, lane._digest(saved))

    def test_only_the_report_is_sent_with_its_digest_and_the_hub_confirms_it(self):
        hub = FakeHub(JOB)
        bodies = self.sent(hub)
        self.assertEqual(self.once(hub), {"claimed": True, "job_id": "job-00000001", "status": "completed", "stop": False})
        written = json.loads((self.folder / "index" / "index-report.json").read_text())
        marked = {**written, "publishable": False}
        self.assertEqual(bodies, [{"claim_id": bodies[0]["claim_id"], "report_sha256": lane._digest(marked), "report": marked}])
        self.assertEqual((hub.status, hub.digest), ("completed", lane._digest(marked)))
        self.assertEqual((written["experimental"], written["publishable"]), (True, False))  # without these two the Hub takes no report
        self.assertEqual(json.loads((self.folder / "result.json").read_text()), written)

    def test_a_run_without_a_whole_index_still_delivers_its_report(self):
        hub, self.ends = FakeHub(JOB), "partial"
        self.rows = [{"component": "ifbench", "answered": 30, "score": 0.5}, {"component": "mmlu_pro", "answered": 10, "score": None, "state": "incomplete"},
                     {"component": "bbeh_mini", "state": "not_run", "problem": "could not be prepared: no network"}]
        bodies = self.sent(hub)
        self.assertEqual((self.once(hub)["status"], hub.status), ("completed", "completed"))
        self.assertEqual((bodies[0]["report"]["index"]["complete"], [row.get("answered") for row in bodies[0]["report"]["components"]]), (False, [30, 10, None]))

    def test_a_run_that_could_not_start_fails_with_fixed_words_and_its_own_sentence_stays_here(self):
        python = ("the benchmark tools (EvalScope) need Python 3.11 to 3.13 to be installed, and the Python that runs this command is 3.10. "
                  "Install one and run this again, or give the path of one that is there: --python /path/to/python3.13")
        for sentence, reason in ((python, "the benchmark tools need a newer Python than this machine has"),
                                 ("could not fetch x.gguf: an incomplete copy was left at /srv/models/x.gguf (Input/output error). It is never used as the file",
                                  "a fetched file could not be copied to its place on this machine's disk"),
                                 ("there is no model file at /srv/models/secret.gguf", "the model file of the setup is not there"),
                                 ("the model file is not the one its sha256 names", "the model file is not the one the setup names"),
                                 ("could not fetch server.tar.gz: /srv/private timed out", "the capability index run could not start")):
            with self.subTest(reason), tempfile.TemporaryDirectory() as folder:
                self.work, hub, self.ends, self.said = Path(folder), FakeHub(JOB), "refused: " + sentence, []
                outcome = self.once(hub)
                self.assertEqual((outcome["status"], outcome["reason"], hub.status), ("failed", reason, "failed"))
                self.assertIn("%s: %s" % (reason, sentence), self.said)
                self.assertEqual(json.loads((self.folder / "failed.json").read_text()), {"reason": reason})
                self.assertEqual((self.once(hub), len(self.calls)), ({"claimed": False}, 1))
                self.calls = []

    def test_a_run_that_asked_no_question_fails_and_sends_no_report(self):
        for rows, reason in (([{"component": "ifbench", "state": "not_run", "problem": "the server exited while loading the model; see private/server.log"}] * 2,
                              "the server exited while loading the model"),
                             ([{"component": "ifbench", "state": "not_run", "problem": "could not be prepared: [Errno 28] No space left on device: '/srv/x'"}],
                              "the capability index run could not ask a single question"),
                             ([{"component": "ifbench", "state": "incomplete", "answered": 0}], "the capability index run could not ask a single question")):
            with self.subTest(reason), tempfile.TemporaryDirectory() as folder:
                self.work, hub, self.ends, self.rows = Path(folder), FakeHub(JOB), "partial", rows
                outcome = self.once(hub)
                self.assertEqual((outcome["status"], outcome["reason"], hub.status, "result" in hub.calls), ("failed", reason, "failed", False))

    def test_a_run_that_gave_up_on_a_busy_machine_goes_back_without_using_an_attempt(self):
        hub, self.ends = FakeHub(JOB), "partial"
        self.rows = [{"component": "ifbench", "answered": 30, "score": 0.5}, {"component": "mmlu_pro", "state": "not_run", "problem": "gave up after 30 minutes: busy", "gave_up": True}]
        outcome = self.once(hub)
        self.assertEqual((outcome["status"], hub.status, hub.started, outcome["stop"]), ("released", "queued", False, False))
        self.assertTrue(outcome["reason"].startswith("not started: "))
        self.rows = [{"component": "ifbench", "answered": 30, "score": 0.5}, {"component": "mmlu_pro", "answered": 28, "score": 0.5}]
        self.assertEqual((self.once(hub)["status"], self.calls[0], len(self.calls)), ("completed", self.calls[1], 2))

    def test_a_fault_in_the_run_or_a_report_that_cannot_be_read_fails_the_job_and_the_worker_goes_on(self):
        def breaks(_words):
            raise AttributeError("'NoneType' object has no attribute 'get'")
        for main, reason in ((breaks, "the capability index run broke off with an unexpected AttributeError"), (lambda _words: 0, "the capability index run left no report that can be read"),
                             (lambda _words: sys.exit(2), "the capability index run did not take its arguments")):
            with self.subTest(reason), tempfile.TemporaryDirectory() as folder:
                self.work, hub, self.run.main = Path(folder), FakeHub(JOB), main
                outcome = self.once(hub)
                self.assertEqual((outcome["status"], outcome["reason"], hub.status), ("failed", reason, "failed"))

    def test_no_folder_of_this_machine_leaves_it_inside_a_sentence(self):
        home, state = str(Path.home()), str(self.work / "state")
        why = "could not be prepared: Command '['%s/harness/bin/python', '-m', 'pip']' failed in %s/job-00000001/index and %s" % (home, state, self.model.parent)
        hub, self.ends = FakeHub(JOB), "partial"
        self.rows = [{"component": "ifbench", "answered": 30, "score": 0.5, "panel": "ifbench-30-v1"}, {"component": "mmlu_pro", "state": "not_run", "problem": why, "why_not_counted": why}]
        bodies = self.sent(hub)
        self.assertEqual(self.once(hub)["status"], "completed")
        report, text = bodies[0]["report"], json.dumps(bodies[0]["report"])
        for private in (home, state, str(self.model.parent), str(self.work)):
            self.assertNotIn(private, text)
        # The reason goes whole, but for how Runner itself began it. What stands beside it says the same, and the other rows stay.
        said = "could not be prepared: " + index_job.LEFT_OUT
        self.assertEqual((report["components"][1]["problem"], report["components"][1]["why_not_counted"]), (said, said))
        self.assertEqual(report["components"][0], self.rows[0])
        # What a program compares stays whatever this machine's user is called, and so does what is no path.
        kept = {"source": "https://huggingface.co/root/model/blob/%s/README.md" % ("0" * 40), "label": "my-root-model", "n": 1.5, "problem": "12/30 done and/or 4 tok/s, n/a", "rows": [None, True]}
        self.assertEqual(index_job.without_local_folders(kept, [Path("/root"), Path("/")], ["root"]), kept)

    def test_a_reason_with_a_local_detail_in_it_is_never_sent_in_part(self):
        folders, gone = (Path("/Users/brian"), Path("/Volumes/Model Drive/hub")), index_job.LEFT_OUT
        for text in (
                "no room in /Volumes/Model Drive/private/project/model.gguf",  # where such a path ends, nobody can tell from the words behind it
                "at /Users/John Smith/acme merger/x y", "'/Users/John Smith/acme' z", "/Users/John\\ Smith/acme", "/Users/John%20Smith/acme", "%2FUsers%2Fjohn%2Facme", "%252FUsers%252Fjohn",
                "cannot open ~/acme/x", "~brian/acme", "~somebody has no home", "C:\\Users\\John Smith\\acme merger\\x.gguf", "D:acme.gguf", r"\\\\server\\share name\\acme", "D:/acme/x",
                "file:///Volumes/Model%20Drive/acme", "file://server/acme one", "file:///C:/acme", "bind source path does not exist: /host_mnt/acme", "cc -I/opt/acme -L/x",
                # The lane keeps the end of another program's output, and that cut can fall inside a path.
                "the harness could not regrade the saved replies: sers/john/acme merger/x", "Drive/acme/project",
                "could not lock config file for user brian", "brian's keychain", "brian-acme.gguf is damaged", "brian@acme", "somebody@acme", "BRIAN", "on Brians-Mac", "asked acme.local",
                "no answer from http://127.0.0.1:8080/acme", "https://acme.local/x", "https://user:pw@hub.example/acme", "https://hub.example/acme?token=secret", "https://hub.example/brian/acme"):
            for key in ("problem", "left_out", "regrade_problem", "a field that nobody knows", "reason", "outcome", "tier"):
                if not index_job._names_a_place(text) and (key == "tier" or key in index_job._CODES and " " not in text):
                    continue  # a name alone in a field that a program compares is the field's own word
                value = {key: text, "rows": [text], "why_not_counted": "no score: %s, so it goes" % text}
                sent = index_job.without_local_folders(value, folders, ["brian", "Brians-Mac.home.example", None, ""])
                self.assertEqual(sent, {key: gone, "rows": [gone], "why_not_counted": "no score: %s, so it goes" % gone}, (key, text))
        # How Runner began the reason stays, and so does what it is about where that is known.
        for text, words in (("could not be prepared: [Errno 28] No space left on device: '/Volumes/Model Drive/x'", "could not be prepared: there was no room left on the disk"),
                            ("failed: the harness ended at /srv/acme one/x", "failed: " + gone), ("gave up after 30 minutes: /srv/acme", "gave up after 30 minutes: " + gone),
                            ("/Volumes/Model Drive/x: the model file is not the one its sha256 names", "the model file is not the one the setup names"),
                            ("no sandbox for the model's programs: /usr/local/bin/x y", "no sandbox for the model's programs: " + gone),
                            ("it is not known whether questions were asked in /a b/runs/ifbench: x holds files", "it is not known whether questions were asked in its folder, so nothing there was changed")):
            self.assertEqual(index_job.without_local_folders({"problem": text}, folders, ["brian"]), {"problem": words})
            self.assertFalse(index_job._names_a_place(words))
        # An account of another machine is known from a path in any reason, and then goes from every reason.
        self.assertEqual(index_job.without_local_folders({"left_out": {"a": "see /home/jane doe/x", "b": "jane is not in the group", "c": "no network"}}, folders), {"left_out": {"a": gone, "b": gone, "c": "no network"}})

    def test_what_is_not_local_stays_as_it_is(self):
        page = "https://huggingface.co/brian/model/blob/%s/README.md" % ("0" * 40)
        kept = {"setup": {"tier": "quick", "model": {"label": "brian-q4", "file": "brian.gguf", "sha256": "2" * 64, "source": {"repository": "brian/model", "provider": "brian"}, "sampler": {"source": page}},
                          "machine": {"processor": "AMD Ryzen 7 w/ Radeon 780M Graphics", "gpus": [{"name": "NVIDIA GeForce RTX 5090"}]}, "panels": {"brian": "terminal-bench-2.1:sample_12"}},
                "problem": "12 of 30 questions, 87.5%, 12/30, about ~5 GB; brianna is somebody else", "left_out": {"x": "see %s." % page, "y": "see (https://example.com/home/page), as it says"},
                "why_not_counted": "To ask it again, remove its folder under runs/", "outcome": "finished"}
        self.assertEqual(index_job.without_local_folders(kept, [Path("/Users/brian")], ["brian"]), kept)

    def test_a_model_file_that_is_a_link_has_the_folder_it_leads_to_taken_out_too(self):
        # As in Hugging Face's cache: the setup names snapshots/<revision>/model.gguf, and the run names the file under blobs/.
        hub = self.work / "hub" / "models--acme--secret"
        (hub / "blobs").mkdir(parents=True)
        (hub / "snapshots" / "abc").mkdir(parents=True)
        (hub / "blobs" / "9f2c").write_bytes(b"GGUF")
        (hub / "snapshots" / "abc" / "model.gguf").symlink_to(hub / "blobs" / "9f2c")
        folders = index_job.local_folders(self.work / "state" / "job-00000001", {"model": {"path": str(hub / "snapshots" / "abc" / "model.gguf")}})
        self.assertIn((hub / "blobs").resolve(), folders)
        self.assertEqual(index_job.without_local_folders("cannot map %s and %s" % ((hub / "blobs" / "9f2c").resolve(), hub / "snapshots" / "abc" / "model.gguf"), folders),
                         index_job.LEFT_OUT)

    # No index report leaves a worker that has not said that index results are public, wherever the report comes from. Each `command` is one process.

    def started(self, hub):
        """`experimental-worker --once` with the setups of now. Returns its exit code and the lines that it said."""
        args = SimpleNamespace(state=str(self.work / "state"), setups="setups.json", once=True, capability_index=False, poll_seconds=0.0, api_url=None)
        out = io.StringIO()
        with mock.patch.object(jobs, "load_setups", return_value=self.setups), mock.patch.object(jobs.Queue, "call", side_effect=hub.call), \
                mock.patch.object(lane, "default_cache", return_value=self.work / "cache"), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(out):
            code = jobs.command(args, "http://127.0.0.1:1")
        return code, out.getvalue().splitlines()

    def lossy(self, action):
        """A Hub that `action` does not reach until `hub.lost` is cleared."""
        hub = FakeHub(JOB)
        act, hub.lost = hub.act, True

        def answer(asked, claim, payload):
            if asked == action and hub.lost:
                raise jobs.Unreachable("no answer")
            return act(asked, claim, payload)
        hub.act = answer
        return hub

    def test_a_saved_report_is_sent_again_only_after_the_notice_where_the_index_is_no_longer_offered(self):
        hub = self.lossy("result")
        self.assertEqual((self.started(hub)[0], hub.status, len(self.calls)), (3, "claimed", 1))
        hub.lost = False
        del self.setups["small-q4"][index_job.SETUP_KEY]
        before = hub.calls.count("result")
        code, said = self.started(hub)
        self.assertEqual((code, hub.status, len(self.calls), hub.calls.count("result") - before), (0, "completed", 1, 1), said)  # computed once, and one more try was enough
        self.assertEqual(said.count(index_job.WORKER_NOTICE), 1, said)
        self.assertLess(said.index(index_job.WORKER_NOTICE), next(at for at, line in enumerate(said) if line.startswith("delivered the report of job")))

    def test_it_is_said_once_however_often_a_report_is_tried(self):
        hub = self.lossy("result")
        for number in range(3):
            if number == 1:
                del self.setups["small-q4"][index_job.SETUP_KEY]
            before = hub.calls.count("result")
            code, said = self.started(hub)
            self.assertEqual((code, said.count(index_job.WORKER_NOTICE), hub.calls.count("result") - before, len(self.calls)), (3, 1, 5, 1), said)

    def test_a_run_that_is_continued_there_says_it_before_its_report_is_sent(self):
        hub = FakeHub(JOB)
        hub.act("claim", "a" * 32, {"ready": ["small-q4"]})
        (self.work / "state").mkdir()
        (self.work / "state" / "claim.json").write_text(json.dumps({"claim_id": "a" * 32, "devices": None}))
        seen, act = [], hub.act
        with mock.patch.object(jobs, "offer_now", lambda setups, usable, machine: (["public-benchmark"], setups, None)):
            hub.act = lambda action, claim, payload: seen.append(action) or act(action, claim, payload)
            code, said = self.started(hub)
        self.assertEqual((code, hub.status, seen.count("result"), said.count(index_job.WORKER_NOTICE)), (0, "completed", 1, 1), said)

    def test_a_worker_with_nothing_to_send_and_no_index_to_offer_says_nothing_of_it(self):
        del self.setups["small-q4"][index_job.SETUP_KEY]
        hub = FakeHub(JOB)
        hub.status = "completed"  # there is no job for it
        code, said = self.started(hub)
        self.assertEqual((code, index_job.WORKER_NOTICE in said, "result" in hub.calls), (0, False, False), said)
        self.assertTrue(said)


class VocabularyTests(unittest.TestCase):
    """The Hub's rules for this job, which both sides must hold. The shared examples are checked in test_experimental_jobs."""

    def test_the_shared_examples_hold_this_job(self):
        ours = [example for example in EXAMPLES["invalid"] if isinstance(example["job"], dict) and example["job"].get("type") == index_job.JOB_TYPE]
        self.assertGreaterEqual(len(ours), 40)
        for job in OPTIONED:
            self.assertEqual(jobs.validate_job(copy.deepcopy(job)), job)
        self.assertEqual({name for job in OPTIONED for name in ("setup", "model", "batch", "slots") if name in job}, {"setup", "model", "batch", "slots"})
        self.assertEqual(jobs.validate_job(copy.deepcopy(JOB)), JOB)
        self.assertEqual(jobs.TYPES, ("endpoint-performance", "public-benchmark", "capability-index"))  # the Hub's, in the Hub's order

    def test_reference_v1_can_be_queued_for_the_index_alone_and_only_with_a_quoted_sampler(self):
        panel = EXAMPLES["valid"][0]
        for refused in (dict(panel, protocol="reference_v1"), dict(panel, protocol="reference_v1", sampler=JOB["sampler"]), dict(panel, protocol="default_v1"),
                        dict(JOB, protocol="paired_v1"), dict(JOB, protocol="default_v1"), {key: value for key, value in JOB.items() if key != "sampler"},
                        dict(JOB, sampler={"settings": JOB["sampler"]["settings"]}), dict(JOB, sampler=dict(JOB["sampler"], source="")),
                        dict(JOB, sampler=dict(JOB["sampler"], source=JOB["sampler"]["source"].replace("https://huggingface.co", "https://example.com"))),
                        dict(JOB, sampler=dict(JOB["sampler"], source=JOB["sampler"]["source"] + "?x=" + "y" * 300)),
                        dict(JOB, sampler=dict(JOB["sampler"], extra=1)), dict(JOB, sampler="temperature=0.6")):
            with self.subTest(refused=refused), self.assertRaises(jobs.JobError):
                jobs.validate_job(refused)

    def test_the_sampler_rule_is_the_hubs_word_for_word(self):
        """The same cases as the Hub's own test of `sampler_problem`. Whatever passes here also passes the lane's `_check_sampler`."""
        source = JOB["sampler"]["source"]
        for settings in ({"temperature": 0}, {"temperature": 2.0, "top_k": 1000, "min_p": 1.0, "repeat_penalty": 0.5, "presence_penalty": -2.0, "frequency_penalty": 2.0, "top_p": 0.123}):
            self.assertIsNone(index_job.sampler_problem({"settings": settings, "source": source}))
            lane._check_sampler({"settings": settings, "source": source})
        for settings in ({}, {"top_p": 0.9}, {"temperature": 2.001}, {"temperature": -0.1}, {"temperature": 0.6, "top_k": 1001}, {"temperature": 0.6, "seed": 1},
                         {"temperature": "0.6"}, {"temperature": True}, {"temperature": 0.12345}, {"temperature": float("nan")}, {"temperature": 0.6, "repeat_penalty": 0.4}):
            self.assertIsNotNone(index_job.sampler_problem({"settings": settings, "source": source}), settings)
        for bad in ("http://huggingface.co/a/b/blob/%s/README.md" % ("0" * 40), "https://huggingface.co/a/b/blob/main/README.md", "https://huggingface.co/a/b/resolve/%s/README.md" % ("0" * 40),
                    "https://huggingface.co/a/b/blob/%s/" % ("0" * 40), "https://huggingface.co/a/b/blob/%s/README.md\n" % ("0" * 40), "https://huggingface.co/\u00e9/b/blob/%s/README.md" % ("0" * 40)):
            self.assertIsNotNone(index_job.sampler_problem({"settings": {"temperature": 0.6}, "source": bad}), bad)
        self.assertEqual(index_job.sampler_problem(["temperature"]), "sampler must have exactly settings and source")

    def test_each_new_field_is_refused_in_a_sentence_that_says_which(self):
        by_setup, by_link = dict(JOB, index=CURRENT), {**{key: value for key, value in JOB.items() if key != "setup"}, "index": CURRENT, "model": LINK}
        url = "model.url must be a Hugging Face link to one GGUF file at a fixed revision: https://huggingface.co/ORG/MODEL/resolve/<40-digit commit>/FILE.gguf"
        revision = LINK["url"].split("/")[6]
        for job, why in (
                (dict(by_setup, batch=0), "job.batch is out of range"), (dict(by_setup, batch="next"), "job.batch has the wrong kind of value"),
                (dict(by_setup, batch=2, tier="full"), "a batch goes with the quick tier only"), (dict(by_setup, slots=17), "job.slots is out of range"),
                (dict(by_setup, slots=True), "job.slots has the wrong kind of value"), (dict(by_link, setup="small-q4"), "the job must name either a setup or a model"),
                ({key: value for key, value in by_link.items() if key != "model"}, "the job must name either a setup or a model"),
                (dict(by_link, model="spark-x2.6-4b"), "job.model has the wrong kind of value"),
                (dict(by_link, model={"builtin": "../x"}), "model.builtin must be the plain name of a built-in model"),
                (dict(by_link, model={"label": "m", "path": "/x.gguf"}), "model must have builtin, with or without sha256, or label, url, sha256 and size_bytes, with or without a sampler"),
                *((dict(by_link, model={"builtin": "spark-x2.6-4b", "sha256": wrong}), "model.sha256 must be the 64 hexadecimal digits of the file's SHA-256") for wrong in (None, 5, "", "0" * 63, "A" * 64, "0" * 64 + "\n")),
                (dict(by_link, model={**LINK, "label": "a b"}), "model.label is not a plain name"),
                *((dict(by_link, model={**LINK, "url": wrong}), url) for wrong in (
                    5, "/models/x.gguf", "file:///models/x.gguf", LINK["url"].replace("huggingface.co", "huggingface.co.example.com"), LINK["url"].replace("huggingface.co", "user@huggingface.co"),
                    LINK["url"].replace(revision, "main"), LINK["url"].replace(revision, revision.upper()), LINK["url"] + "\n", LINK["url"] + "#x", LINK["url"].replace(revision, revision + "/.."),
                    LINK["url"].replace(revision, revision + "/%2e%2e"), LINK["url"].replace(revision, revision + "/" + "x" * 400))),
                (dict(by_link, model={**LINK, "url": LINK["url"].replace(".gguf", "-00002-of-00003.gguf")}),
                 "model.url names one part of a model that is split into several files. Such a model is named by all of them, in model.split_manifest"),
                (dict(by_link, model={**LINK, "sha256": LINK["sha256"].upper()}), "model.sha256 must be the 64 hexadecimal digits of the file's SHA-256"),
                (dict(by_link, model={**LINK, "size_bytes": 0}), "model.size_bytes must be the file's size in bytes"),
                (dict(by_link, model={**LINK, "sampler": {"settings": {}, "source": JOB["sampler"]["source"]}}), "model.sampler.settings needs temperature"),
                (dict(by_link, model={**LINK, "sampler": dict(JOB["sampler"], settings={"temperature": 0.7})}), "model.sampler is not the job's own sampler")):
            with self.subTest(why=why, job=job), self.assertRaises(jobs.JobError) as refused:
                jobs.validate_job(job)
            self.assertTrue(str(refused.exception).startswith(why), str(refused.exception))
        # What passes is a link that the run itself takes as one, in a folder of the repository too. 20 and 20.0 are one setting.
        for good in (LINK["url"], LINK["url"].replace(revision, revision + "/quants/Q4"), index.MODELS["spark-x2.6-4b"]["url"], index.MODELS["ornith-1.5-35b-a3b"]["url"]):
            jobs.validate_job(dict(by_link, model={**LINK, "url": good}))
            self.assertEqual(len(index.model_source(good)["revision"]), 40)
        jobs.validate_job(dict(by_link, model={**LINK, "sampler": dict(JOB["sampler"], settings={"top_k": 20.0, "top_p": 0.95, "temperature": 0.6})}))
        for one in index.MODELS.values():  # every built-in model has a link and a sampler that a job could name
            self.assertIsNone(index_job.model_problem({"label": one["label"], "url": one["url"], "sha256": one["sha256"], "size_bytes": one["bytes"], "sampler": one["sampler"]}, one["sampler"]))

    def test_the_index_and_its_tier_must_be_ones_this_runner_has_a_definition_of(self):
        self.assertEqual(CURRENT, "capability-index-v1.0-candidate.16")
        for name in ("capability-index-v1.0-candidate.3", "capability-index-v1.0-candidate.4", "capability-index-v1.0-candidate.5", "capability-index-v1.0-candidate.6", CURRENT):  # every definition this Runner still has
            self.assertEqual(index_job.known_tiers(name), ("quick", "standard", "full"))
            for tier in index_job.known_tiers(name):
                jobs.validate_job(dict(JOB, index=name, tier=tier))
        for change in ({"index": "capability-index-v1.0-candidate.2"}, {"tier": "enormous"}, {"limits": {}}, {"limits": {"component_wall_seconds": 0}},
                       {"limits": {"component_wall_seconds": 3600, "wall_seconds": 3600}}, {"panel": "ifbench-30-v1"}, {"seed": 1}, {"index": "../x"}):
            with self.subTest(change=change), self.assertRaises(jobs.JobError):
                jobs.validate_job({**JOB, **change})
        jobs.validate_job(dict(JOB, limits={"component_wall_seconds": 604800}))


class SetupFileTests(Worker):
    """What a setups file must hold for this job: `capability_index` in a setup whose model Runner starts itself."""

    def load(self, entry, **changed):
        file = self.work / "setups.json"
        file.write_text(json.dumps({"setups": {"small-q4": {**self.setups["small-q4"], **({} if entry is None else {index_job.SETUP_KEY: entry}), **changed}}}))
        return jobs.load_setups(file)["small-q4"]

    def test_a_setup_allows_the_index_with_one_entry_and_may_name_its_sampler(self):
        del self.setups["small-q4"][index_job.SETUP_KEY]
        self.assertNotIn(index_job.SETUP_KEY, self.load(None))
        self.assertEqual(self.load({})[index_job.SETUP_KEY], {})
        self.assertEqual(self.load({"sampler": JOB["sampler"]})[index_job.SETUP_KEY], {"sampler": JOB["sampler"]})
        attached = {"model": {"label": "m"}, "server": {"mode": "attach", "url": "http://127.0.0.1:1/v1", "model_name": "m"}}
        for entry, changed, why in (({"cards": "0"}, {}, "a sampler and nothing else"), ("yes", {}, "a sampler and nothing else"), ({}, attached, "a server that somebody else runs"),
                                    ({"sampler": {"settings": {"top_p": 0.9}, "source": JOB["sampler"]["source"]}}, {}, "needs temperature"),
                                    ({"sampler": dict(JOB["sampler"], source="https://example.com/card")}, {}, "a Hugging Face file link"), ({}, {"notes": "mine"}, "unexpected shape")):
            with self.subTest(why), self.assertRaisesRegex(RuntimeError, why):
                self.load(entry, **changed)
        # The lane never sees the entry: its requests take a model and a server and refuse everything else.
        request = jobs.build_request(EXAMPLES["valid"][0], {"small-q4": self.load({"sampler": JOB["sampler"]})})
        self.assertEqual(lane.validate_request(request)["model"], self.setups["small-q4"]["model"])

    def test_the_setup_command_writes_the_entry(self):
        file = self.work / "setups.json"

        def write(*more):
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                code = cli.main(["experimental-setup", "small-q4", "--setups", str(file), "--model-file", str(self.model), "--llama-server-path", str(self.server),
                                 "--context-tokens", "8192", "--replace", *more])
            return code, err.getvalue()
        self.assertEqual(write()[0], 0)
        self.assertNotIn(index_job.SETUP_KEY, jobs.load_setups(file)["small-q4"])
        self.assertEqual(write("--capability-index")[0], 0)
        self.assertEqual(jobs.load_setups(file)["small-q4"][index_job.SETUP_KEY], {})
        source = JOB["sampler"]["source"]
        self.assertEqual(write("--capability-index", "--sampler", "temperature=0.6, top_p=0.95,top_k=20", "--sampler-source", source)[0], 0)
        found = jobs.load_setups(file)["small-q4"]
        self.assertEqual(found[index_job.SETUP_KEY], {"sampler": JOB["sampler"]})
        self.assertEqual(found["model"]["sha256"], self.setups["small-q4"]["model"]["sha256"])
        before = file.read_bytes()
        for more, why in ((("--sampler", "temperature=0.6", "--sampler-source", source), "go together"), (("--capability-index", "--sampler", "temperature=0.6"), "go together"),
                          (("--capability-index", "--sampler", "temperature=hot", "--sampler-source", source), "--sampler takes settings"),
                          (("--capability-index", "--sampler", "top_p=0.9", "--sampler-source", source), "needs temperature"),
                          (("--capability-index", "--sampler", "temperature=0.6", "--sampler-source", "https://example.com"), "Hugging Face file link")):
            code, err = write(*more)
            self.assertEqual(code, 2, more)
            self.assertIn(why, err)
        self.assertEqual(file.read_bytes(), before)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(cli.main(["experimental-setup", "--check", "--capability-index", "--setups", str(file)]), 2)
        self.assertIn("--check goes with --setups only", err.getvalue())

    def test_the_check_names_the_index_only_for_a_file_that_asks_for_it(self):
        file = self.work / "setups.json"
        with mock.patch.object(experimental_setup, "_benchmark_problem", return_value=None):
            file.write_text(json.dumps({"setups": self.setups}))
            self.assertEqual(experimental_setup.check(file, self.work / "cache")["jobs"], {"endpoint-performance": None, "public-benchmark": None, "capability-index": None})
            with mock.patch.object(index_job, "runner_root", return_value=self.work):
                self.assertEqual(experimental_setup.check(file, self.work / "cache")["jobs"]["capability-index"], index_job.NOT_CARRIED)
            del self.setups["small-q4"][index_job.SETUP_KEY]
            file.write_text(json.dumps({"setups": self.setups}))
            self.assertEqual(experimental_setup.check(file, self.work / "cache")["jobs"], {"endpoint-performance": None, "public-benchmark": None})



def lane_stand_in(asked, during=lambda panel: None, ends=lambda panel: "finished"):
    """`lane.run` for the real index run: every panel of a tier answered by a made-up model, half of it right."""
    def run(request, folder, cache, resume=False, say=None, beside_others=False, go=None, by_this_macs_memory=False, settle=None):
        made = index.batches.plan(index.TIERS, index.DEFINITION["batches"])
        component = next(name for name in index.COMPONENTS if any(panels.get(name) == request["panel"] for panels in index.TIERS.values())
                         or (name in made and request["panel"] in [index.batches.panel_of(made[name], number) for number in range(1, len(made[name]["batches"]) + 1)]))
        begun = {"concurrency": request.get("concurrency", 1), "server": {"context_tokens": request["server"]["context_tokens"]}, "limits": request["limits"]}
        go.spend(begun["concurrency"], begun["server"]["context_tokens"])  # as the lane does where it starts the server
        asked.append((component, resume, request))
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "run.json").write_text(json.dumps({"state": "incomplete", "identity": begun, "attempts": [{"asked": True}]}))
        during(component)
        ending = ends(component)
        # Where a benchmark's programs ran is what the request said, as the lane records it: the index counts no run that names no sandbox.
        report = report_of(component, request["panel"], 0.5, limit=request["limits"]["output_tokens_per_item"], state="complete" if ending == "finished" else "incomplete",
                           outcome=ending, where=request.get("model_code"))
        (folder / "run.json").write_text(json.dumps({"state": report["state"], "identity": begun, "attempts": [{"asked": True}]}))
        report["identity"].update(model={key: value for key, value in request["model"].items() if key not in ("label", "path")}, concurrency=begun["concurrency"], server={**(report["identity"].get("server") or {}), **begun["server"]})
        left_by_the_lane(folder, report, regrade=None)  # with the digest of its settings, which every report of the lane carries
        return report
    return run


def with_the_lanes_record(asks):
    """`lane_stand_in`, with what the real lane keeps of each benchmark: the identity of the very request, the same in its run.json and in its report.json."""
    def run(request, folder, cache, **more):
        report = asks(request, folder, cache, **more)
        record = json.loads((folder / "run.json").read_text())
        identity = lane._identity(request, lane.load_panel(request["panel"]), report["identity"].get("harness") or {}, 1, 2 if "customer" in request else None)
        record.update(identity=identity, identity_sha256=lane._digest(identity))
        record["attempts"][0]["server"] = {"context_tokens_per_slot": request["server"]["context_tokens"]}  # as llama-server says it of itself
        (folder / "run.json").write_text(json.dumps(record))
        report.update(identity=identity, identity_sha256=record["identity_sha256"])
        left_by_the_lane(folder, report, regrade=None)
        return report
    return run


class RealRunHere(Worker):
    """The real index run on a stand-in machine: the lane, the downloads and the machine are replaced."""

    def setUp(self):
        super().setUp()
        self.asked, self.during, self.ends, self.fetched = [], lambda component: None, lambda component: "finished", []
        self.no_sandbox = None  # why this stand-in machine cannot test a model's programs, in the lane's words, or None if it can

        def rescore(folder, cache, model_code_on_this_machine=False):
            return regraded(folder)  # as the lane's: the regrade names the report that it graded

        def server_files(files, kind, binary, say):
            self.fetched.append(binary)
            return {"server": "/s", "server_sha256": "1" * 64, "runtime": "the pinned server"}

        for target, name, value in (
                (index, "accelerator", lambda: "metal"), (index, "docker_ready", lambda: False), (index, "commit", lambda: "abc"), (index, "memory_gb", lambda: 4.0),
                (index, "sandbox_problem", lambda cache: self.no_sandbox),
                (index, "prepare", lambda panels, say, cache=None, python=None: {}), (index, "harness_python_problem", lambda harnesses, requested, cache: None),
                (index, "server_files", server_files), (index, "fetch", mock.Mock(side_effect=AssertionError("a test fetches nothing"))),
                (index, "machine", lambda kind: {"gpus": [], "chip": "test", "system": "Darwin"}), (index, "wait_until_free", lambda say, shared=False: None),
                # A machine with room for whatever is asked: a run that nobody watches starts nothing where it cannot be known whether there is room.
                (index.escalate, "memory_of", lambda request, cache, say, go=None: {"cache_mib_per_token": 0.0, "other_mib": 100.0, "working_set_mib": 27648.0, "processor_mib": 0.0}),
                (index.escalate, "mac_memory", lambda enough=None: {"mib": 24000.0, "stands": False}), (index.escalate, "MAC_SETTLES_SECONDS", 0), (index, "MEASURED_ON", ()),
                (lane, "run", lane_stand_in(self.asked, lambda component: self.during(component), lambda component: self.ends(component))), (lane, "rescore", rescore)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.job = dict(JOB, index=index.INDEX)


class RealRun(RealRunHere):
    """The worker around the real index run. This pins what the job relies on in a file that others change:
    its options, its model file, its report, how it refuses and how it stops."""

    def sent(self, hub):
        bodies, act = [], hub.act

        def keep(action, claim, payload):
            if action == "result":
                bodies.append(payload["report"])
            return act(action, claim, payload)
        hub.act = keep
        return bodies

    TAKES = {"cache_mib_per_token": 0.05, "other_mib": 5000.0, "working_set_mib": 27648.0, "processor_mib": 100.0}  # 2,048 MiB for one question of 40,960 tokens

    def usable(self, mib):
        """A Mac with this much memory that can be used, by every look at it."""
        return mock.patch.object(index.escalate, "mac_memory", lambda enough=None: {"mib": mib, "stands": False})

    def test_a_job_that_the_memory_estimate_has_no_room_for_is_given_back_before_anything_is_prepared_or_fetched(self):
        self.job = dict(self.job, slots=4)  # also where the job names a number
        nothing = mock.Mock(side_effect=AssertionError("nothing may be prepared, fetched or started"))
        sha256 = lane._sha256_file(self.model)
        kept = self.work / "cache" / index.at_once_measured.KEPT
        with mock.patch.object(lane, "default_cache", lambda: self.work / "cache"), mock.patch.object(index, "bytes_of", lambda model: 30 * 2 ** 30):
            for known, room, refused in ((None, 20000.0, True), (self.TAKES, 7000.0, True), (self.TAKES, 9000.0, True), (self.TAKES, 16000.0, False)):  # 9,000 MiB hold one question, and not the four that the job names
                with self.subTest((known, room)):
                    shutil.rmtree(self.work / "state", ignore_errors=True)
                    if known:  # what this very model took when it was loaded here before
                        kept.mkdir(parents=True, exist_ok=True)
                        (kept / (index.TAKES % sha256[:32])).write_text(json.dumps(known))
                    hub, self.asked[:] = FakeHub(self.job), []
                    bodies = self.sent(hub)
                    patches = [mock.patch.object(index, name, nothing) for name in ("prepare", "server_files", "model_file")] if refused else []
                    with contextlib.ExitStack() as stack:
                        for patch in [self.usable(room), *patches]:
                            stack.enter_context(patch)
                        outcome = self.once(hub)
                    if refused:
                        self.assertEqual((outcome["status"], outcome["reason"], hub.status, bodies, self.asked), ("failed", "memory estimate exceeded available budget, run not attempted", "failed", [], []), self.said)
                        self.assertFalse((self.folder / "index").exists())
                    else:
                        self.assertEqual((outcome["status"], len(bodies)), ("completed", 1), self.said)

    def test_a_machine_without_a_server_is_told_so_before_its_memory_is_looked_at(self):
        """Neither has room for the model nor a server for it: the server is the reason, and nothing was looked at, prepared, fetched or loaded to find it."""
        table = copy.deepcopy(llama_cpp_builds.table())
        table["builds"][table["current"]]["archives"] = {}
        nothing = mock.Mock(side_effect=AssertionError("nothing may be looked at, prepared, fetched or started"))
        looks = [(index.escalate, "mac_memory"), (index.escalate, "memory_of"), (index.escalate, "free_gpu_mib"), (index, "wait_until_free"), (index, "over_budget_before"),
                 (index, "prepare"), (index, "server_files"), (index, "model_file")]
        with contextlib.ExitStack() as stack:
            for target, name in looks:
                stack.enter_context(mock.patch.object(target, name, nothing))
            for kind in ("metal", "cuda"):
                stack.enter_context(mock.patch.object(index, "accelerator", lambda kind=kind: kind))
                with self.subTest(kind):
                    shutil.rmtree(self.work / "state", ignore_errors=True)
                    with mock.patch.object(llama_cpp_builds, "table", lambda: copy.deepcopy(table)):
                        with mock.patch.object(index_job, "offer_problem", lambda *_: None):  # a job that was claimed all the same
                            outcome = self.once(FakeHub(self.job))
                        self.assertIsNotNone(index_job.offer_problem({}, index_job.Machine(model_fetch=True)))
                    self.assertEqual((outcome["status"], outcome["reason"], self.asked), ("failed", "the pinned llama.cpp build has no server for this kind of machine yet", []), self.said)
                    self.assertFalse((self.folder / "index").exists())
        nothing.assert_not_called()

    def test_and_before_the_first_question_where_only_the_loaded_model_shows_it(self):
        for room, refused in ((7000.0, True), (9000.0, True), (16000.0, False)):
            with self.subTest(room), self.usable(room), mock.patch.object(lane, "default_cache", lambda: self.work / "cache"), mock.patch.object(index.escalate, "MAC_SETTLES_SECONDS", 0), \
                    mock.patch.object(index.escalate, "memory_of", lambda request, cache, say, go=None: dict(self.TAKES)):
                shutil.rmtree(self.work / "state", ignore_errors=True)
                hub, self.asked[:] = FakeHub(dict(self.job, slots=4)), []
                outcome = self.once(hub)
                self.assertEqual((outcome["status"], outcome.get("reason"), bool(self.asked)), ("failed", index.OVER_BUDGET, False) if refused else ("completed", None, True), self.said)

    def test_a_person_can_start_it_all_the_same_and_is_warned_and_the_report_says_it(self):
        with self.usable(5900.0), mock.patch.object(lane, "default_cache", lambda: self.work / "cache"), mock.patch.object(index.escalate, "MAC_SETTLES_SECONDS", 0), \
                mock.patch.object(index.escalate, "memory_of", lambda request, cache, say, go=None: dict(self.TAKES)):
            out, model = io.StringIO(), self.work / "model.json"
            model.write_text(json.dumps({"label": "some-model-q4", "path": str(self.model), "sampler": JOB["sampler"]}))
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                code = index.main(["run", "--model", str(model), "--output", str(self.work / "by-hand"), "--files", str(self.work / "files")])
        said, folder = out.getvalue(), self.work / "by-hand"
        self.assertEqual(code, 0, said)
        words = "one question at a time needs about 5.7 GB with the model, and 5.0 GB can be used"
        self.assertEqual(said.count("WARNING: the memory estimate was exceeded: %s. The run starts all the same, one at a time. Its memory guard, which stops it when memory pressure is critical, is the protection" % words), 1, said)
        self.assertNotIn("1 at once fits now", said)
        report = json.loads((folder / "index-report.json").read_text())
        self.assertEqual([(row["at_once_chosen"]["used"], row["at_once_chosen"]["memory"]["estimate_exceeded"]) for row in report["components"] if "at_once_chosen" in row][:1], [(1, True)])
        self.assertIn("The memory estimate was exceeded when the run began: %s. A person started it all the same." % words, (folder / "index-report.txt").read_text())
        self.assertIn("The memory estimate was exceeded when the run began", (folder / "index-report.html").read_text())

    def test_another_run_of_the_lane_gives_the_job_back_and_uses_no_attempt(self):
        # The normal listener holds the lane's lock from download to upload, with no model server in the process list. The lane then
        # raises a plain RuntimeError, which is none of its own refusals.
        inner, held = lane.run, {"on": True}

        def run(request, folder, cache, **more):
            if held["on"] and self.asked:  # the lock is taken in the gap after the first benchmark
                raise RuntimeError("Another public benchmark run is active.")
            return inner(request, folder, cache, **more)

        with mock.patch.object(lane, "run", run), mock.patch.object(index, "BUSY_MINUTES", 0):
            hub = FakeHub(self.job)
            bodies = self.sent(hub)
            outcome = self.once(hub)
            self.assertEqual((outcome["status"], outcome["reason"], hub.status, hub.started, (self.folder / "failed.json").exists(), len(self.asked)),
                             ("released", "not started: this machine stayed busy with another benchmark or model server", "queued", False, False, 1))
            # The lock is free at the next claim: the same folder continues, and the job is done.
            held["on"] = False
            self.assertEqual((self.once(hub)["status"], hub.status, len(bodies)), ("completed", "completed", 1))
        # The same when the run cannot even prepare beside the other run, and when such an error comes out of the run itself.
        for fault in (index.IndexError_("%s: Another harness preparation is running." % index.STAYED_BUSY), RuntimeError("Cannot replace a harness during a benchmark.")):
            with mock.patch.object(index, "prepare", side_effect=fault):
                shutil.rmtree(self.work / "state")
                (self.work / "state").mkdir()
                hub = FakeHub(self.job)
                outcome = self.once(hub)
                self.assertEqual((outcome["status"], outcome["reason"], hub.status, hub.started, (self.folder / "failed.json").exists()),
                                 ("released", "not started: this machine stayed busy with another benchmark or model server", "queued", False, False), fault)
        # A fault of another kind is still a failed job.
        with mock.patch.object(index, "prepare", side_effect=RuntimeError("something else")):
            shutil.rmtree(self.work / "state")
            (self.work / "state").mkdir()
            hub = FakeHub(self.job)
            self.assertEqual((self.once(hub)["status"], hub.status), ("failed", "failed"))

    def test_a_benchmark_that_gave_up_and_can_no_longer_be_asked_does_not_keep_the_job_going_round(self):
        programs = next(name for name in index.TIERS["quick"] if index.COMPONENTS[name].get("model_code"))
        order = [name for name in index.RUN_ORDER if name in index.TIERS["quick"] and not index.COMPONENTS[name].get("needs_customer")]
        busy = {"on": True}

        def wait(say, shared=False):  # the machine is busy when the benchmark of programs is due
            return "another local model server or benchmark is running" if busy["on"] and len(self.asked) == order.index(programs) else None

        with mock.patch.object(index, "wait_until_free", wait):
            hub = FakeHub(self.job)
            bodies = self.sent(hub)
            first = self.once(hub)
            self.assertEqual((first["status"], first["reason"], hub.status), ("released", "not started: this machine stayed busy with another benchmark or model server", "queued"))
            # Before the next claim the sandbox is gone, so that benchmark is left out. Its note that the machine was busy goes with its row.
            busy["on"], self.no_sandbox = False, "LiveCodeBench's sandbox is a container here, and it is not prepared. That needs Docker"
            self.assertEqual((self.once(hub)["status"], hub.status, len(bodies)), ("completed", "completed", 1))
        report = bodies[0]
        self.assertEqual((programs in report["setup"]["left_out"], programs in report["setup"]["panels"], any(row.get("gave_up") for row in report["components"])), (True, False, False))

    def test_this_checkout_carries_the_run_that_the_job_names(self):
        self.assertIsNone(index_job.not_carried())
        self.assertIs(index_job.index_run(), index)
        self.assertEqual((index.INDEX, index.PROTOCOL, sorted(index.TIERS)), (CURRENT, index_job.PROTOCOL, sorted(index_job.known_tiers(CURRENT))))

    def test_a_job_runs_its_tier_and_nothing_else_and_its_report_is_the_runs_own(self):
        hub = FakeHub(self.job)
        bodies = self.sent(hub)
        with mock.patch.dict(os.environ, {"USER": "runner", "LOGNAME": "quick"}):  # a user whose name is a word of the report changes nothing in it
            self.assertEqual((self.once(hub)["status"], hub.status), ("completed", "completed"))
        report = bodies[0]
        kept = json.loads((self.folder / "index" / "index-report.json").read_text())
        self.assertNotIn("publishable", {**kept, **json.loads((self.folder / "result.json").read_text())})  # what stays here says nothing of whether a run is public
        self.assertEqual(report, {**kept, "publishable": False})
        self.assertEqual((report["version"], report["experimental"], report["publishable"]), (index.VERSION, True, False))  # on the way out, or the Hub refuses it
        setup, tier = report["setup"], index.TIERS["quick"]
        # It is the run that the job asked for, as the Hub's reader compares it: index, tier, protocol, sampler and time limit.
        self.assertEqual((report["index"]["index"], setup["tier"], setup["protocol"], setup["model"]["sampler"], 3600 * setup["hours"]),
                         (self.job["index"], "quick", "reference_v1", self.job["sampler"], self.job["limits"]["component_wall_seconds"]))
        self.assertEqual((setup["model"]["label"], setup["model"]["sha256"]), ("some-model-q4", self.setups["small-q4"]["model"]["sha256"]))
        # This stand-in machine has too little memory for a second model, so what needs a customer is left out, with its reason.
        self.assertEqual(sorted(setup["left_out"]), sorted(name for name in tier if index.COMPONENTS[name].get("needs_customer")))
        # A benchmark that is graded by running the model's programs is asked with a sandbox, and no other benchmark says where programs run.
        self.assertEqual({component: request.get("model_code") for component, _, request in self.asked},
                         {component: "runs_in_a_sandbox" if index.COMPONENTS[component].get("model_code") else None for component, _, _ in self.asked})
        self.assertEqual(setup["panels"], {name: panel for name, panel in tier.items() if name not in setup["left_out"]})
        self.assertEqual(setup["reply_limits"], {name: index.COMPONENTS[name]["reply"] for name in setup["panels"]})
        self.assertFalse(set(setup["panels"]) & {*index.DEFINITION["on_request"]})  # no Terminal-Bench, no BFCL multi-turn
        self.assertEqual([component for component, _, _ in self.asked], [name for name in index.RUN_ORDER if name in setup["panels"]])
        self.assertEqual({request["limits"]["wall_seconds"] for _, _, request in self.asked}, {43200})
        self.assertEqual((self.fetched, setup["runtime"], setup["seed"]), ([None], "the pinned server", 1))  # the server that the index pins, not the setup's
        # An index that lacks what this machine could not ask is an estimate and says so. The queue admits that word for this job alone.
        self.assertEqual((report["index"]["estimated"], bool(report["index"]["not_measured"]), report["index"]["value"] is None), (bool(setup["left_out"]) or bool(report["index"]["tier_leaves_out"]), True, False))
        # Every score was regraded with the same grades, and the report that is sent says so: for each row and for the index.
        self.assertEqual(({(row["measured"], row["verified"], row["regrade"]) for row in report["components"]}, report["index"]["verified"], report["index"]["not_verified"]),
                         ({(True, True, "matches")}, True, []))
        for name in ("index-report.txt", "index-report.html", "index-run.json"):
            self.assertTrue((self.folder / "index" / name).is_file(), name)
        self.assertTrue((self.work / "state" / index_job.FILES).is_dir())

    def test_a_batch_and_a_number_at_once_are_in_the_runs_own_report(self):
        hub = FakeHub(dict(self.job, batch=2, slots=3))
        bodies = self.sent(hub)
        self.assertEqual((self.once(hub)["status"], hub.status), ("completed", "completed"))
        self.assertEqual({name: bodies[0]["setup"][name] for name in ("one_queue", "slots_given", "asked_once", "round", "at_once", "customer")},
                         {"one_queue": False, "slots_given": True, "asked_once": False, "round": 1, "at_once": None, "customer": None})
        setup, second = bodies[0]["setup"], index.batches.asked(index.TIERS, 2, None, index.DEFINITION["batches"])[0]
        self.assertEqual((setup["tier"], setup["batch"], setup["slots"], setup["panels"]), ("quick", 2, 3, second))
        self.assertEqual((bodies[0]["batch"]["number"], {row["panel"] for row in bodies[0]["components"]}), (2, set(second.values())))
        self.assertEqual({request["concurrency"] for _, _, request in self.asked}, {3})

    def test_a_model_that_a_job_names_is_fetched_once_checked_by_its_sha256_and_used_again(self):
        content, place, asked_for = b"GGUF, a file that a job names", self.work / "models here", []
        place.mkdir()
        model, machine, serves = self.linked(content), index_job.Machine(place, True), [content]

        def urlopen(request, timeout=None):
            asked_for.append(request.full_url)
            answer = io.BytesIO(serves[0])
            answer.status = 200
            return answer

        def run(job):
            shutil.rmtree(self.work / "state", ignore_errors=True)
            hub, self.said = FakeHub(job), []
            bodies = self.sent(hub)
            return self.once(hub, machine=machine), hub, bodies

        heard = []

        class Heard(index_job.Progress):
            """Keeps every value that a heartbeat could have sent."""
            def __setattr__(self, name, value):
                super().__setattr__(name, value)
                if name == "now" and value:
                    heard.append(value)
        with mock.patch.object(index_job, "Progress", Heard), \
                mock.patch.object(index, "fetch", REAL_FETCH), mock.patch.object(index.urllib.request, "urlopen", urlopen), mock.patch.object(index.time, "sleep"):
            outcome, hub, bodies = run(self.by_model(model, index.INDEX))
            self.assertEqual((outcome["status"], hub.status, asked_for), ("completed", "completed", [model["url"]]))
            kept = place / ("Example-Model-Q4_K_M-%s.gguf" % model["sha256"][:12])
            self.assertEqual((kept.read_bytes(), sorted(path.name for path in place.glob("*.gguf*"))), (content, [kept.name]))
            named = bodies[0]["setup"]["model"]
            self.assertEqual((named["label"], named["sha256"], named["sampler"], named["source"]),
                             (model["label"], model["sha256"], JOB["sampler"], {"repository": "example-org/example-model-GGUF", "revision": model["url"].split("/")[6], "provider": "example-org", "known_from": "fetched"}))
            self.assertEqual(named["size_bytes"], model["size_bytes"])
            self.assertEqual({request["model"]["path"] for _, _, request in self.asked}, {str(kept)})
            self.assertNotIn(str(place), json.dumps(bodies[0]))
            # How far the download was, as heartbeats would have said it, and then the first benchmark without a stage.
            size = len(content)
            fetching = [one for one in heard if one.get("stage") == "fetching_model"]
            self.assertEqual((fetching[0], fetching[-1]), ({"stage": "fetching_model", "bytes": 0, "of_bytes": size}, {"stage": "fetching_model", "bytes": size, "of_bytes": size}))
            last = max(place for place, one in enumerate(heard) if one == fetching[-1])
            self.assertEqual((heard[0], heard[last + 1]), ({"stage": "preparing"}, {"stage": "preparing"}))
            self.assertTrue(all("component" in one and "stage" not in one for one in heard[last + 2:] if one != {"stage": "preparing"}))
            self.assertIn("component", heard[-1])
            self.assertIsNone(index.watching)
            # The same file again, under the name that somebody else gave it: nothing is fetched.
            kept.rename(place / "somebody's.gguf")
            outcome, hub, bodies = run(self.by_model(model, index.INDEX))
            self.assertEqual((outcome["status"], len(asked_for)), ("completed", 1))
            self.assertIn("using the model file already in %s" % place.resolve(), self.said)  # here, and nothing of it goes to the Hub
            self.assertNotIn("already in", json.dumps(bodies))
            self.assertNotIn("known_from", bodies[0]["setup"]["model"]["source"])  # under that name no fetch is on record
            # Another file than the one the SHA-256 names is removed, nothing is asked, and the Hub gets fixed words.
            self.asked.clear()
            other = self.linked(b"GGUF, the file it should be..")
            outcome, hub, bodies = run(self.by_model(other, index.INDEX))
            self.assertEqual((outcome["status"], outcome["reason"], hub.status, bodies, self.asked),
                             ("failed", "the fetched model file is not the one its sha256 names", "failed", [], []))
            self.assertEqual(sorted(path.name for path in place.glob("*.gguf*")), ["somebody's.gguf"])
            # Both names that a linked file could get hold other data: they stay as they are, and the model gets a third name.
            third, taken = self.linked(b"GGUF, a third model"), {}
            for end in ("", "-2"):
                taken[place / ("Example-Model-Q4_K_M-%s%s.gguf" % (third["sha256"][:12], end))] = b"somebody's own data" + end.encode()
            for path, data in taken.items():
                path.write_bytes(data)
            serves[0] = b"GGUF, a third model"
            self.assertEqual(run(self.by_model(third, index.INDEX))[0]["status"], "completed")
            self.assertEqual({path: path.read_bytes() for path in taken}, taken)
            self.assertEqual({request["model"]["path"] for _, _, request in self.asked}, {str(place / ("Example-Model-Q4_K_M-%s-3.gguf" % third["sha256"][:12]))})
            # A job that declares fewer bytes than the file has: no more than those are written, and the job fails.
            small = {**self.linked(b"GGUF, a model with a wrong size"), "size_bytes": 4}
            serves[0], before = b"x" * 65536, sorted(place.iterdir())
            self.assertEqual(run(self.by_model(small, index.INDEX))[0]["reason"], "the fetched model file is not the one its sha256 names")
            self.assertEqual(sorted(place.iterdir()), before)
        with mock.patch.object(index, "fetch", REAL_FETCH), mock.patch.object(index.urllib.request, "urlopen", side_effect=OSError("no network")), mock.patch.object(index.time, "sleep"):
            self.assertEqual(run(self.by_model(other, index.INDEX))[0]["reason"], "the model file could not be fetched")

    def test_a_benchmark_that_ran_out_of_time_leaves_a_report_that_is_delivered(self):
        late = next(name for name in index.RUN_ORDER if name in index.TIERS["quick"] and not index.COMPONENTS[name].get("diagnostic"))  # the first counted benchmark that is asked
        hub, self.ends = FakeHub(self.job), lambda component: "wall_time" if component == late else "finished"
        bodies = self.sent(hub)
        self.assertEqual((self.once(hub)["status"], hub.status), ("completed", "completed"))
        row = next(one for one in bodies[0]["components"] if one["component"] == late)
        self.assertEqual((row["state"], row["score"], bodies[0]["index"]["complete"], bodies[0]["index"]["components_missing"]), ("incomplete", None, False, [late]))

    def test_a_machine_without_a_sandbox_delivers_a_report_that_says_why_a_benchmark_of_programs_is_not_in_it(self):
        programs = [name for name in index.TIERS["quick"] if index.COMPONENTS[name].get("model_code")]
        if not programs:
            self.skipTest("the quick tier of %s tests no programs" % CURRENT)
        self.no_sandbox = "LiveCodeBench's sandbox is a container here, and it is not prepared; run `infergrade public-benchmark prepare --harness evalscope --livecodebench`. That needs Docker"
        hub = FakeHub(self.job)
        bodies = self.sent(hub)
        self.assertEqual((self.once(hub)["status"], hub.status), ("completed", "completed"))
        report = bodies[0]
        self.assertFalse(set(programs) & {component for component, _, _ in self.asked})  # the model's programs ran nowhere
        self.assertTrue(all("model_code" not in request for _, _, request in self.asked))
        self.assertEqual({name: report["setup"]["left_out"][name] for name in programs}, dict.fromkeys(programs, "no sandbox for the model's programs: " + self.no_sandbox))
        self.assertTrue(report["index"]["estimated"])
        self.assertTrue(any("(no sandbox for the model's programs: %s)" % self.no_sandbox in line for line in report["index"]["not_measured"]), report["index"]["not_measured"])

    def test_a_stop_reaches_the_run_between_two_questions_and_the_same_job_continues(self):
        hub, waited = FakeHub(self.job), threading.Event()

        def stop_at_the_second(component):
            if component == index.RUN_ORDER[1] and not waited.is_set():
                waited.set()
                os.kill(os.getpid(), signal.SIGINT)  # Ctrl-C, where the lane is not listening: the worker hears it and tells the run
                for _ in range(1000):
                    threading.Event().wait(0.01)
                self.fail("the run was not stopped")
        self.during = stop_at_the_second
        outcome = self.once(hub)
        self.assertEqual((outcome["status"], outcome["stop"], hub.status), ("interrupted", True, "queued"))
        self.assertIn("stopped. The same command continues.", self.said)
        first = index.RUN_ORDER[0]
        self.assertEqual([(component, resume) for component, resume, _ in self.asked], [(first, False), (index.RUN_ORDER[1], False)])
        self.assertEqual((self.once(hub)["status"], hub.status), ("completed", "completed"))
        again = [(component, resume) for component, resume, _ in self.asked[2:]]
        self.assertNotIn(first, [component for component, _ in again])  # what was finished is not asked again
        self.assertEqual(again[0], (index.RUN_ORDER[1], True))  # and what was begun continues

    def test_what_may_still_run_is_told_from_a_stop_by_the_runs_own_record_and_the_folder_continues(self):
        """The real run ends with 3 for both. Here the lane leaves something behind at the second benchmark."""
        second, plain, hub = index.RUN_ORDER[1], lane.run, FakeHub(self.job)

        def leaves(request, folder, cache, **more):
            if folder.name == second:
                plain(request, folder, cache, **more)
                raise lane.CleanupUnconfirmed("the program of problem a left 1 process(es) running: PID 54321", [54321])
            return plain(request, folder, cache, **more)
        self.ends = lambda component: "interrupted" if component == second else "finished"
        with mock.patch.object(lane, "run", leaves):
            outcome = self.once(hub)
        self.assertEqual((outcome["status"], outcome["reason"], hub.status, len(self.asked)), ("failed", cleanup_hold.REASON, "failed", 2))
        self.assertTrue(any(line.startswith(index.NOTHING_ELSE) for line in self.said))
        heard = index_job.Progress(lambda line: None)  # the real run's own lines are the ones that the progress is read from
        for line in self.said:
            heard(line)
        total = next(int(re.match(r"\[1 of (\d+)\]", line).group(1)) for line in self.said if line.startswith("[1 of "))
        self.assertEqual((heard.now["component"], heard.now["done"], heard.now["components"]), (second, 1, total))
        with self.assertRaises(jobs.OnHold):
            self.once(hub)
        cleanup_hold.clear(self.work / "state", self.work / "cache", cleanup_hold.look(self.work / "state", self.work / "cache").name)
        self.ends, hub.status = lambda component: "finished", "queued"
        self.assertEqual((self.once(hub)["status"], hub.status), ("completed", "completed"))
        self.assertEqual([component for component, _, _ in self.asked].count(index.RUN_ORDER[0]), 1)  # what was finished is not asked again
        self.assertEqual(self.asked[2][:2], (second, True))

    def test_the_runs_own_refusals_are_known_by_their_words(self):
        """The Hub gets fixed words for a few of the run's sentences. They are found by a part of the sentence, which must still be in it."""
        self.model.unlink()
        hub = FakeHub(self.job)
        outcome = self.once(hub)
        self.assertEqual((outcome["status"], outcome["reason"]), ("failed", "the model file of the setup is not there"))
        self.assertIn("the model file of the setup is not there: there is no model file at %s" % self.model, self.said)  # its sentence, with the path, stays here
        with tempfile.TemporaryDirectory() as folder:
            self.model.write_bytes(b"GGUF, and not the file that the setup named")
            self.work, hub = Path(folder), FakeHub(self.job)
            self.assertEqual(self.once(hub)["reason"], "the model file is not the one the setup names")
        self.assertEqual(index_job._fixed(index.NO_ROOM, ""), "the server exited while loading the model")
        self.assertEqual(self.asked, [])


def refused_by_the_hub(run):
    """Why the Hub does not take this description of a run, or None. Its own rules, at Hub commit c10d93dc under services/api/src/infergrade_api: `_closed` and `validate_run`
    (experimental_jobs.py, lines 127 and 174), and `run_problem`, `job_problem` and `sampler_problem` (capability_index.py, lines 552, 535 and 475). A key that it does not know refuses the whole delivery."""
    def closed(value, where, required, optional=()):
        kinds = {**required, **dict(optional)}
        if not isinstance(value, dict) or set(value) - set(kinds) or set(required) - set(value):
            return "%s does not have exactly the allowed fields" % where
        return next(("%s.%s has the wrong kind of value" % (where, name) for name, one in value.items() if type(one) is not kinds[name]), None)
    model, sampler = run.get("model"), run.get("sampler")
    problem = closed(run, "run", {"index": str, "tier": str, "protocol": str, "sampler": dict, "limits": dict, "slots": int, "model": dict}, {"batch": int, "round": int, "reply_limits": dict}) \
        or closed(run["limits"], "run.limits", {"component_wall_seconds": int})
    if problem:
        return problem
    if set(model) != {"label", "sha256"} or not (isinstance(model["label"], str) and 0 < len(model["label"]) <= 120 and model["label"].isprintable()) or not re.fullmatch(r"[0-9a-f]{64}", str(model["sha256"])):
        return "run.model must have label and sha256"
    if "round" in run and ("batch" not in run or run["round"] < 2):
        return "run.round goes with a batch only, from the second asking on"
    if run["protocol"] != "reference_v1":
        return "the capability index runs under the reference_v1 protocol only"
    if set(sampler) != {"settings", "source"} or len(sampler["source"]) > 300 or not re.fullmatch(r"https://huggingface\.co/[\w.-]+/[\w.-]+/blob/[0-9a-f]{40}/[\w./-]+", sampler["source"], re.ASCII):
        return "sampler.source must be a Hugging Face file link at a fixed revision"
    return None


class DeliverTests(RealRunHere):
    """A run made by hand, and its report sent afterwards by `infergrade capability-index deliver`. The Hub is a stand-in."""

    URL, TOKEN = "https://hub.example", "token-that-stays-secret"

    def setUp(self):
        super().setUp()
        config = self.work / "config"
        config.mkdir()
        (config / "runner_profile.json").write_text(json.dumps({"api_url": self.URL, "access_token": self.TOKEN}))
        # Whoever runs the tests: another account's name must not decide which words go from a report.
        patch = mock.patch.dict(os.environ, {"INFERGRADE_CONFIG_DIR": str(config), "USER": "somebody-here", "LOGNAME": "somebody-here", "HOME": str(self.work / "home-of-somebody")})
        patch.start()
        self.addCleanup(patch.stop)
        for name in ("INFERGRADE_RUN_TOKEN", "INFERGRADE_HUB_TOKEN", "INFERGRADE_API_TOKEN"):
            os.environ.pop(name, None)
        self.output, self.bodies, self.kept, self.answer = self.work / "runs-by-hand" / "one", [], {}, None
        for target, name, value in ((transport, "_json_request", self.hub), (delivery.socket, "gethostname", lambda: "box-of-somebody")):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.model_json = self.work / "model.json"
        self.model_json.write_text(json.dumps({"label": "some-model-q4", "path": str(self.model), "sampler": JOB["sampler"]}))

    def hub(self, api_url, path, method="GET", payload=None, timeout=None, follow_redirects=True):
        """The Hub's side of the promise: the same report again gets the same result."""
        self.assertEqual((api_url, path, method, follow_redirects), (self.URL, "/v1/experimental-deliveries", "POST", False))
        self.bodies.append(json.loads(json.dumps(payload)))
        if isinstance(self.answer, Exception):
            raise self.answer
        if self.answer:
            return self.answer
        self.assertEqual((set(payload), payload["report_sha256"]), ({"run", "report", "report_sha256"}, lane._digest(payload["report"])))
        self.assertIsNone(refused_by_the_hub(payload["run"]), payload["run"])
        again = payload["report_sha256"] in self.kept
        job_id = self.kept.setdefault(payload["report_sha256"], "xjob-%08d" % (len(self.kept) + 1))
        return 200, {"job_id": job_id, "status": "completed", "origin": "delivered_by_hand", "report_sha256": payload["report_sha256"], "already_delivered": again, "page": "/capability-index.html?job=" + job_id}

    def by_hand(self, *more):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return index.main(["run", "--model", str(self.model_json), "--output", str(self.output), "--files", str(self.work / "files"), *more])

    def deliver(self, *more, yes=("--yes",)):
        """The command as it is typed, by a script: (exit code, what it prints, what it complains)."""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["capability-index", "deliver", "--output", str(self.output), *yes, *more])
        self.assertNotIn(self.TOKEN, out.getvalue() + err.getvalue())
        return code, out.getvalue(), err.getvalue()

    def refused(self, words, asked=False):
        code, out, err = self.deliver()
        self.assertEqual((code, len(err.splitlines())), (2, 1), err)
        self.assertTrue(err.startswith("capability index: "), err)
        self.assertIn(words, err)
        self.assertEqual(bool(self.bodies), asked)
        self.bodies.clear()

    def files(self):
        return {str(path.relative_to(self.output)): path.read_bytes() for path in sorted(self.output.rglob("*")) if path.is_file()}

    def test_an_older_run_of_a_model_that_is_called_like_its_repository_can_be_delivered(self):
        """Its label is in the link to the sampler's model card. That link is public by itself, and the Hub reads it."""
        self.assertEqual(self.by_hand(), 0)
        place = self.output / "index-run.json"
        begun = json.loads(place.read_text())
        card = "https://huggingface.co/example-org/example-model/blob/0123456789abcdef0123456789abcdef01234567/README.md"
        for name in ("example-model", "other-model"):
            for known in (True, False):
                with self.subTest(name, known=known):
                    record = json.loads(json.dumps(begun))
                    record["setup"]["model"].update(file=name + ".gguf", label=name, sampler={**record["setup"]["model"]["sampler"], "source": card},
                                                              source={"repository": "example-org/example-model", "revision": "0123456789abcdef" * 2 + "01234567", "provider": "example-org"})
                    if not known:
                        del record["setup"][index.NAMED]
                    place.write_text(json.dumps(record))
                    self.bodies.clear()
                    code, out, err = self.deliver()
                    self.assertEqual((code, err), (0, ""))
                    run, setup = self.bodies[0]["run"], self.bodies[0]["report"]["setup"]
                    self.assertEqual(setup["model"]["source"]["repository"], "example-org/example-model")
                    self.assertEqual((run["model"]["label"], setup["model"]["label"], setup["model"]["file"]), (name, name, name + ".gguf") if known else ("withheld",) * 3)
                    self.assertEqual((run["sampler"], setup["model"]["sampler"]["source"], set(run["model"]), setup["model"]["size_bytes"]), (setup["model"]["sampler"], card, {"label", "sha256"}, self.model.stat().st_size))

    def test_an_older_run_is_not_sent_where_a_field_that_the_hub_reads_has_the_models_name_in_it(self):
        self.assertEqual(self.by_hand(), 0)
        place = self.output / "index-run.json"
        record = json.loads(place.read_text())
        del record["setup"][index.NAMED]
        record["setup"]["model"].update(file="made-up-key.gguf", label="made-up-key")
        for link in ("https://huggingface.co/example-org/made-up-key/blob/main/README.md", "https://example.com/made-up-key?x=1"):  # no public locator: no version of `run` takes such a link
            record["setup"]["model"]["sampler"] = {**record["setup"]["model"]["sampler"], "source": link}
            place.write_text(json.dumps(record))
            code, out, err = self.deliver()
            self.assertEqual((code, self.bodies, "made-up-key" in out + err), (2, [], False), out + err)
            self.assertIn("report.setup.model.sampler.source of this report has the model's file name or label in it", err)

    def test_a_folder_of_an_earlier_version_shows_and_sends_no_name_of_its_model(self):
        self.assertEqual(self.by_hand(), 0)
        self.assertNotIn(delivery.NAMES_WITHHELD, self.deliver()[1])
        place = self.output / "index-run.json"
        record = json.loads(place.read_text())
        del record["setup"][index.NAMED]
        record["setup"]["model"].update(file="made-up-key.gguf", label="made-up-key")
        place.write_text(json.dumps(record))
        self.bodies.clear()
        code, out, err = self.deliver()
        self.assertEqual((code, err, out.count(delivery.NAMES_WITHHELD)), (0, "", 1))
        self.assertIn("delivering withheld, tier", out)
        self.assertNotIn("made-up-key", out + json.dumps(self.bodies))

    def test_a_finished_run_is_delivered_with_what_a_job_would_have_said_and_twice_is_once(self):
        self.assertEqual(self.by_hand("--hours", "2.5"), 0)
        before = self.files()
        code, out, err = self.deliver()
        self.assertEqual((code, err), (0, ""))
        self.assertIn("delivering some-model-q4, tier quick: GPQA Diamond", out)
        self.assertIn("the Hub keeps the report: result xjob-00000001\nto see it, sign in to the Hub and open /capability-index.html?job=xjob-00000001\n", out)
        self.assertEqual(self.files(), before)  # it only reads the folder
        body = self.bodies[0]
        self.assertEqual(body["report"], {**json.loads(before["index-report.json"]), "publishable": False})  # the mark that the Hub asks for
        setup = body["report"]["setup"]
        self.assertEqual(body["run"], {"index": CURRENT, "tier": "quick", "protocol": "reference_v1", "sampler": JOB["sampler"], "slots": setup["slots"],
                                       "limits": {"component_wall_seconds": 9000}, "model": {"label": "some-model-q4", "sha256": setup["model"]["sha256"]}})
        self.assertEqual(setup["model"]["size_bytes"], self.model.stat().st_size)  # the size is in the report, and the description has no room for it
        code, out, err = self.deliver("--api-url", self.URL)
        self.assertEqual((code, err, self.bodies[1]), (0, "", body))
        self.assertIn("the Hub has this report already: result xjob-00000001\n", out)

    def test_it_says_that_results_are_public_and_sends_nothing_without_a_yes(self):
        self.by_hand()
        for terminal, typed, sent in ((False, None, 0), (True, "", 0), (True, "no", 0), (True, "yes please", 0), (True, EOFError(), 0), (True, "yes", 1), (True, " Y ", 1)):
            with self.subTest((terminal, typed)), mock.patch.object(delivery.sys, "stdin", mock.Mock(isatty=lambda: terminal)), \
                    mock.patch("builtins.input", side_effect=[typed] if terminal else AssertionError("nobody is there to be asked")):
                self.bodies.clear()
                code, out, err = self.deliver(yes=())
                self.assertEqual((code, len(self.bodies)), (0 if sent else 2, sent), err)
                self.assertEqual(out.count(index_job.DELIVER_NOTICE), 1)
                self.assertEqual("nothing was sent, because nobody said yes" in err, not sent)
        self.assertIn(index_job.DELIVER_NOTICE, self.deliver()[1])  # also where the yes was given in advance
        for words in ("public", "whatever it scored", "Your name, this machine's name and the model's answers are never shown", "a run that is not delivered sends nothing"):
            self.assertIn(words, index_job.DELIVER_NOTICE)
        for notice in (index_job.DELIVER_NOTICE, index_job.WORKER_NOTICE):  # `passed_by_question` is in every report that is sent
            self.assertIn("The report also tells InferGrade which questions were answered right, by their place in the benchmark and without their text: that is used to compare runs and is not shown.", notice)
            self.assertIn("For public runs, InferGrade may ask Hugging Face about the repository and revision in your report and check the file's digest and size to show its name.", notice)

    def test_the_report_is_built_from_the_records_and_never_taken_from_the_file(self):
        self.by_hand()
        report = json.loads((self.output / "index-report.json").read_text())
        (self.output / "index-report.json").write_text(json.dumps({**report, "written": "2020-01-01T00:00:00Z", "index": {**report["index"], "value": 99.9}}))
        self.assertEqual(self.deliver()[0], 0)
        sent = self.bodies[0]["report"]
        self.assertEqual(sent["index"], report["index"])
        self.assertNotEqual(sent["written"], "2020-01-01T00:00:00Z")  # nor its time, when the file is not this report
        (self.output / "index-report.json").unlink()
        self.assertEqual((self.deliver()[0], self.bodies[1]["report"]["index"]), (0, report["index"]))

    def test_what_a_job_cannot_ask_is_said_in_the_description(self):
        self.assertEqual(self.by_hand("--components", "ifbench,livecodebench", "--reply-limit", "ifbench=2048", "--reply-limit", "livecodebench=8192", "--slots", "3"), 0)
        self.assertEqual(self.deliver()[0], 0)
        run = self.bodies[0]["run"]
        self.assertEqual((run["slots"], run["reply_limits"]), (3, {"ifbench": 2048, "livecodebench": 8192}))  # 8192 too: one fixed limit, where the index goes on
        self.assertEqual(set(self.bodies[0]["report"]["setup"]["panels"]), {"ifbench", "livecodebench"})
        self.output = self.work / "runs-by-hand" / "batch"
        self.assertEqual(self.by_hand("--batch", "2"), 0)
        saved = json.loads((self.output / "index-run.json").read_text())
        self.assertEqual(self.deliver()[0], 0)
        self.assertEqual((self.bodies[1]["run"]["batch"], "round" in self.bodies[1]["run"], "reply_limits" in self.bodies[1]["run"]), (2, False, False))
        saved["setup"]["round"] = 2
        (self.output / "index-run.json").write_text(json.dumps(saved))
        self.assertEqual((self.deliver()[0], self.bodies[2]["run"]["round"]), (0, 2))

    def test_a_partial_run_is_delivered_and_one_without_an_answer_is_not(self):
        self.ends = lambda component: "wall_time" if component == "ifbench" else "finished"
        self.assertEqual(self.by_hand(), 2)
        self.assertEqual(self.deliver()[0], 0)
        self.assertIs(self.bodies.pop()["report"]["index"]["complete"], False)
        shutil.rmtree(self.output / "runs")
        self.refused("no benchmark in %s has an answer yet" % self.output)
        self.output = self.work / "nothing"
        self.refused("there is no index run in %s" % self.output)

    def test_a_run_whose_programs_may_still_run_is_not_delivered(self):
        self.by_hand()
        saved = json.loads((self.output / "index-run.json").read_text())
        saved["notes"]["livecodebench"][index.UNSETTLED] = [4242]
        (self.output / "index-run.json").write_text(json.dumps(saved))
        self.refused("programs of LiveCodeBench v6 may still run")

    def test_a_hold_on_this_machine_does_not_keep_a_finished_run_from_being_delivered(self):
        self.by_hand()
        self.assertTrue(cleanup_hold.write(self.work / "state", self.work / "cache", "job-00000002", "b" * 32, "left", [54321]))
        self.assertTrue(cleanup_hold.present(self.work / "state", lane.default_cache()))
        self.assertEqual((self.deliver()[0], len(self.bodies)), (0, 1))  # it starts nothing
        self.assertTrue(cleanup_hold.present(self.work / "state", lane.default_cache()))  # and ends no hold

    def test_a_folder_that_a_run_is_working_in_is_not_delivered(self):
        seen = []

        def during(component):
            if len(self.asked) > 1:  # one benchmark is finished by then
                seen.append(self.deliver())
        self.during = during
        self.by_hand()
        self.assertTrue(seen and all((code, out) == (2, "") and "an index run is using %s" % self.output in err for code, out, err in seen), seen)
        self.assertEqual(self.bodies, [])
        self.assertEqual(self.deliver()[0], 0)
        self.bodies.clear()
        # A run of an earlier version holds no lock of its own, but its benchmark's while that is asked.
        (self.output / index.RUNNING).unlink()
        lock = self.output / "runs" / "ifbench" / ".lock"
        with file_lock(lock):
            self.refused("an index run is using")
        self.assertEqual(self.deliver()[0], 0)
        self.assertFalse((self.output / index.RUNNING).exists())

    def test_nothing_of_this_machine_or_another_is_in_what_is_sent(self):
        self.by_hand()
        saved = json.loads((self.output / "index-run.json").read_text())
        gone, page = index_job.LEFT_OUT, "https://huggingface.co/example-org/example-model/blob/%s/README.md" % ("0" * 40)
        del saved["setup"]["panels"]["ifbench"]
        for why, sent in (("no room in %s, nor in /Volumes/Disk/models/x.gguf, for somebody-here@box-of-somebody" % (self.output / "runs"), gone),
                          ("no room in /Volumes/Model Drive/private/project/model.gguf", gone), ("see /home/somebody-else/files/a.log and somebody-else", gone),
                          ("somebody-here may not do that", gone), ("could not be prepared: box-of-somebody is asleep", "could not be prepared: " + gone),
                          ("no network. %s says more" % page, None), ("no network", None)):
            with self.subTest(why=why):
                saved["setup"]["left_out"] = {"tau2_retail": why}
                (self.output / "index-run.json").write_text(json.dumps(saved))
                self.bodies.clear()
                self.assertEqual(self.deliver()[0], 0)
                body, report = self.bodies[0], json.loads(json.dumps(index.read_run(self.output)))
                # The reason stands in three places of a report. All else is what the records say, byte for byte.
                expected = json.loads(json.dumps(report).replace(json.dumps(why)[1:-1], json.dumps(sent or why)[1:-1]))
                self.assertEqual({**body["report"], "written": None}, {**expected, "written": None, "publishable": False})
                self.assertGreaterEqual(json.dumps(body["report"]).count(json.dumps(sent or why)[1:-1]), 3)
                text = json.dumps(body)
                for private in (str(self.work), "/Volumes", "Drive", "private/project", "models/x", "somebody", "box-of", "a.log", self.TOKEN):
                    self.assertNotIn(private, text)
                self.assertEqual(body["report"]["setup"]["model"]["file"], self.model.name)  # as in a job's report: the file's name without its folder

    def test_a_user_with_an_ordinary_word_for_a_name_changes_nothing_that_a_program_reads(self):
        self.by_hand()
        saved = json.loads((self.output / "index-run.json").read_text())
        saved["setup"]["left_out"] = {"tau2_retail": "no room in /Volumes/Model Drive/private/project/model.gguf"}
        del saved["setup"]["panels"]["ifbench"]
        (self.output / "index-run.json").write_text(json.dumps(saved))
        self.assertEqual(self.deliver()[0], 0)
        first = {**self.bodies[0], "report_sha256": None, "report": {**self.bodies[0]["report"], "written": None}}
        self.assertEqual((first["run"]["tier"], first["run"]["index"], first["report"]["index"]["index"]), ("quick", CURRENT, CURRENT))
        for name in ("quick", "index", "standard", "full", "capability", "runner", "model", "some-model-q4", "finished", "processor", "the"):
            with self.subTest(name), mock.patch.dict(os.environ, {"USER": name, "LOGNAME": name}):
                self.bodies.clear()
                self.assertEqual(self.deliver()[0], 0)
                self.assertEqual({**self.bodies[0], "report_sha256": None, "report": {**self.bodies[0]["report"], "written": None}}, first)

    def test_every_text_of_a_report_is_of_a_kind_that_is_known(self):
        """A field that nobody named is sent as a reason is: whole or not at all. A new one belongs into one of the lists."""
        known, seen = index_job._FIELDS | index_job._CODES | index_job._REASONS | index_job._OWN_SENTENCES, set()

        def look(value, key="", above=""):
            key = above if above in index_job._BY_COMPONENT else key
            if isinstance(value, str) and not key.endswith("sha256"):
                seen.add(key)
            for name, one in value.items() if isinstance(value, dict) else ((key, one) for one in value) if isinstance(value, list) else ():
                look(one, name, key if isinstance(value, dict) else "")
        for tier in index.TIERS:
            self.output = self.work / "runs-by-hand" / tier
            self.by_hand("--tier", tier)
            report = json.loads((self.output / "index-report.json").read_text())
            look(report)
            words = {word for word in re.findall(r"[^\W_]{2,}", json.dumps(report))} - set(re.findall(r"\w+", json.dumps(report["setup"]["left_out"])))
            self.assertEqual(index_job.without_local_folders(report, [], sorted(words)), report)
        self.assertEqual(seen - known, set())

    def test_a_machine_that_is_not_paired_sends_nothing(self):
        self.by_hand()
        profile = Path(os.environ["INFERGRADE_CONFIG_DIR"]) / "runner_profile.json"
        for content in (json.dumps({"api_url": self.URL}), "{", None):
            profile.unlink() if content is None else profile.write_text(content)
            self.refused("this machine is not paired with a Hub")
        code, _, err = self.deliver("--api-url", self.URL)
        self.assertEqual((code, self.bodies, "not paired" in err), (2, [], True))

    def test_the_paired_token_is_sent_to_its_own_hub_alone_and_another_is_refused_before_the_report_is_made(self):
        self.by_hand()
        with mock.patch.object(delivery, "prepared") as prepared:
            for other in ("https://different.example", "http://127.0.0.1:8000", "https://hub.example:8443", "https://hub.example.different.example"):
                code, _, err = self.deliver("--api-url", other)
                self.assertEqual((code, err.count("\n")), (2, 1))
                self.assertIn("This machine is paired with https://hub.example, and that pairing's token is sent nowhere else", err)
            code, _, err = self.deliver("--api-url", "http://hub.example")
            self.assertEqual((code, "Use https://" in err), (2, True))
            prepared.assert_not_called()
        self.assertEqual(self.bodies, [])

        sent = []

        def opened(_opener, request, *_args, **_kwargs):
            sent.append((request.host, request.get_header("Authorization"), "some-model-q4" in request.data.decode()))
            raise OSError("nothing is sent")
        with mock.patch.object(transport, "_json_request", REAL_REQUEST), mock.patch("urllib.request.OpenerDirector.open", opened):
            self.assertEqual(self.deliver("--api-url", "https://HUB.example.:443/")[0], 2)
            with mock.patch.dict(os.environ, {"INFERGRADE_HUB_TOKEN": "given-for-the-other"}):
                self.assertEqual(self.deliver("--api-url", "https://different.example")[0], 2)
        self.assertEqual(sent, [("HUB.example.:443", "Bearer " + self.TOKEN, True), ("different.example", "Bearer given-for-the-other", True)])

    def test_the_hubs_answers_become_one_sentence_each(self):
        self.by_hand()
        for answer, words in (
                ((404, {"detail": "Not Found"}), "this Hub does not take delivered reports yet"), ((405, {}), "this Hub does not take delivered reports yet"),
                ((422, {"detail": "the Hub refused the report: it does not add up"}), "the Hub did not take the report: the Hub refused the report: it does not add up"),
                ((403, {"detail": "experimental access\nrequired"}), "the Hub did not take the report: experimental access required"),
                ((400, "text"), "the Hub did not take the report: HTTP 400"), ((302, {}), "HTTP 302"), ((401, {"detail": "this needs a paired Runner"}), "Pair it again"),
                ((429, {"detail": "too many delivered reports; delete some first"}), "too many delivered reports; delete some first. Nothing is lost"),
                ((503, {}), "HTTP 503. Nothing is lost: the same command sends it again"), (OSError("down %s" % self.TOKEN), "the Hub cannot be reached"),
                (transport.RunnerTokenInvalidError(transport.RUNNER_TOKEN_INVALID_MESSAGE), "Run 'infergrade pair' to re-pair"),
                ((200, {}), "the Hub did not confirm the report"), ((200, {"status": "completed", "job_id": "xjob-00000001", "report_sha256": "0" * 64}), "the Hub did not confirm the report")):
            with self.subTest(words=words):
                self.answer = answer
                self.refused(words, asked=True)
        self.answer = (200, {"status": "completed", "job_id": "xjob-00000009", "report_sha256": "0" * 64, "already_delivered": True, "page": "https://elsewhere.example/"})
        code, out, _ = self.deliver()  # kept before, from a report that was written at another time
        self.assertEqual((code, "has this report already: result xjob-00000009" in out, "elsewhere" in out), (0, True, False))


class RealRunWords(unittest.TestCase):
    def test_the_sentence_about_python_is_known(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(lane, "_python_for", side_effect=lane.HarnessError("no Python")), \
                mock.patch.object(lane, "harness_home", return_value=Path(folder)):
            sentence = index.harness_python_problem({"evalscope"}, None, Path(folder))
        self.assertEqual(index_job._fixed(sentence, ""), "the benchmark tools need a newer Python than this machine has")


if __name__ == "__main__":
    unittest.main()
