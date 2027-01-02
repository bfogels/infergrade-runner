"""A user who is called like one of Runner's own words takes nothing out of an index report, and what is private still goes from it.

`capability_index_job.without_local_folders` is the one filter on both ways out of a machine: the worker's post of a job's report, and `capability-index deliver`
of a run made by hand. It treats every field that it does not know as a reason that another program gave, and a reason goes whole when it holds the name of this
machine or of its user. Fields that it does not know hold Runner's own words too, such as the level `high` or the panel `mmlu-pro-compare-200-v1`, so a user who
was called `high` or `pro` took those out, and with them what a Hub compares.

These tests go both ways with the real index run under capability-index-v0.2, the released definition. The lane, the downloads, the machine and the Hub are
replaced; no model, server or harness runs here. Every name of a person or a machine in this file is made up.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import copy
import hashlib
import inspect
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
import unittest
from unittest import mock

sys.path[:0] = [str(Path(__file__).resolve().parents[3] / "scripts"), str(Path(__file__).resolve().parent)]
import capability_index as index  # noqa: E402 - the real run
import capability_index_definition as definition  # noqa: E402
from with_linux_servers import setUpModule, tearDownModule  # noqa: E402, F401 - the current index, which is v0.2
from infergrade import capability_index_at_once as at_once  # noqa: E402
from infergrade import capability_index_evidence as evidence  # noqa: E402
from infergrade import capability_index_job as index_job  # noqa: E402
from infergrade import cli, experimental_jobs as jobs, transport  # noqa: E402
from infergrade import public_harness as lane  # noqa: E402
from infergrade import public_harness_escalate as escalate  # noqa: E402
from infergrade import public_harness_tau2 as tau2  # noqa: E402
import test_capability_index as made  # noqa: E402 - a benchmark's folder as the lane leaves it
import test_capability_index_v01 as v01  # noqa: E402 - made-up runs with the settings that the lane records
import test_capability_index_v01_stable_ids as stable  # noqa: E402 - stand-ins for a run, a queue and a memory
from test_experimental_jobs import EXAMPLES, FakeHub  # noqa: E402

V02 = definition.V02
JOB = next(job for job in EXAMPLES["valid"] if job["type"] == index_job.JOB_TYPE)
GONE = index_job.LEFT_OUT
FAILED = index_job.MEASUREMENT_FAILED  # in the place of why a measurement was not made, where that is no sentence of the measurement's own
ORDINARY = ("somebody-here", "box-of-somebody")  # what the user and the machine of these tests are called, unless a test says otherwise
CARD = "https://huggingface.co/some/model/blob/%s/README.md" % ("a" * 40)
LEVELS = ("--thinking-levels", "low,medium,high", "--thinking-source", CARD)
# Runs by hand that between them hold every kind of field the fault was found in: one queue, Complete with its conversations, a batch, each way of naming a
# level, and a part of the tier with another reply limit.
BY_HAND = {"queue": ("--one-queue",), "complete": ("--tier-name", "complete", "--one-queue"), "batch": ("--batch", "2"), "levels": LEVELS, "low": (*LEVELS, "--thinking", "low"),
           "off": (*LEVELS, "--thinking", "off"), "some": ("--components", "ifbench,livecodebench", "--reply-limit", "ifbench=8192")}
# What a Hub can ask of a worker. `listed`: the setup's file is one that Runner lists with its levels, so the server is started with the highest.
JOBS = {"quick": {}, "batch": {"batch": 2}, "slots": {"slots": 4}, "standard": {"tier": "standard"}, "listed": {"listed": True}}
YEAR = time.strftime("%Y", time.gmtime())  # in the time of every measurement that these runs make
BUSY = lane.readiness_problem  # the lane's own, before a test stands in for it
# The account's name, its home folder, a drive and the machine's name, each in a sentence as another program would say it.
USER, MACHINE = "quillon", "box-of-quillon"
PRIVATE = ("quillon may not do that", "cannot open /Users/quillon/models/some.gguf", "no room in /Volumes/Model Drive/private/project/model.gguf", "box-of-quillon is asleep",
           "see /home/quillon/files/a.log", "QUILLON", "~quillon/models", "quillon@box-of-quillon")
NEVER = ("quillon", "QUILLON", "/Users", "/Volumes", "/home/", "Model Drive", "private/project", "box-of", "a.log", "some.gguf")


def strings(value, at=(), key=""):
    """Every text of a report with the place and the kind of field that the filter sees it under."""
    if isinstance(value, str):
        yield at, key, value
    elif isinstance(value, dict):
        for name, one in value.items():
            yield from strings(one, (*at, str(name)), key if key in index_job._BY_COMPONENT else str(name))
    elif isinstance(value, list):
        for one in value:
            yield from strings(one, at, key)


def changed(value, change, at=(), key=""):
    """A copy of the report with `change(place, kind, text)` in the place of every text."""
    if isinstance(value, str):
        return change(at, key, value)
    if isinstance(value, dict):
        return {name: changed(one, change, (*at, str(name)), key if key in index_job._BY_COMPONENT else str(name)) for name, one in value.items()}
    return [changed(one, change, at, key) for one in value] if isinstance(value, list) else value


def by_the_lists(key, text, at=()):
    """Whether the lists of fields send this text without a look at what the user is called: what a program compares, and Runner's own sentences.
    Why a measurement was not made is no such sentence, though the index's summary has the same name: that one is a reason, by its place."""
    own = key in index_job._OWN_SENTENCES and tuple(at[-3:]) != index_job._MEASUREMENT_REASON
    return own or key in index_job._FIELDS or key.endswith("sha256") or key in index_job._CODES and bool(re.fullmatch(r"[\w.:+-]*", text))


def free(report):
    """The places of a report that hold free text for the filter, with what stands there: everything that the lists do not send as it is."""
    return [(at, key, text) for at, key, text in strings(report) if not by_the_lists(key, text, at)]


def names_in(report):
    """What a user could be called so that it meets a text of this report: every word of every text and of every name of a field, every run of digits, the
    beginning and the end of each word, and two neighbours with what stands between them (`after_the`, `pro-compare`, `2026-12`). Not the words of a reason
    that another program gave: such a reason goes when the user is called like a word in it, and that is the filter's purpose."""
    def keys(value):
        for name, one in value.items() if isinstance(value, dict) else ():
            yield str(name)
            yield from keys(one)
        for one in value if isinstance(value, list) else ():
            yield from keys(one)

    found, own = set(), index_job._own_words()
    for at, key, text in (*strings(report), *(((), "", name) for name in keys(report))):
        if key and not by_the_lists(key, text, at) and not index_job._proven(at, text, own) and not index_job._OWN_REASONS.fullmatch(text):
            continue
        runs = re.findall(r"[^\W_]+", text)
        found |= {*runs, *re.findall(r"\d+", text), *(run[:size] for run in runs for size in (2, 3, 4)), *(run[-size:] for run in runs for size in (2, 3))}
        found |= {pair.group(0) for pair in re.finditer(r"(?=([^\W_]+[\W_][^\W_]+))", text) for pair in [re.match(r"[^\W_]+[\W_][^\W_]+", pair.group(1))] if pair}
    return sorted(name for name in found if len(name) > 1)


class BothWaysOut(v01.Runs):
    """The real index run under v0.2 with a stand-in lane, queue, memory and Hub. `by_hand` and `deliver` are one way out, `worked` is the other."""

    URL, TOKEN = "https://hub.example", "token-that-stays-secret"

    def setUp(self):
        super().setUp()
        self.assertEqual((definition.CURRENT, index.INDEX), (V02, V02))
        config, self.home = self.root / "config", self.root / "home-of-somebody"
        config.mkdir()
        (config / "runner_profile.json").write_text(json.dumps({"api_url": self.URL, "access_token": self.TOKEN}))
        self.bodies, self.posted, self.before, self.named, self.seed, self.states = [], [], [], lambda report: (), None, 0
        plain = self.plain = index_job.without_local_folders

        def filtered(report, folders, users=()):
            """The filter as both ways call it, with what the test adds: a report that holds private text, and more names for the user."""
            folders = list(folders)
            report = self.seed(report) if self.seed else report
            self.before.append({"report": report, "folders": folders, "users": tuple(users), "ordinary": plain(report, folders, ORDINARY)})
            return plain(report, folders, (*users, *self.named(report)))

        for patch in (
                # Whoever runs the tests: their account's name must not decide which words go from a report.
                mock.patch.dict(os.environ, {"INFERGRADE_CONFIG_DIR": str(config), "USER": ORDINARY[0], "LOGNAME": ORDINARY[0], "HOME": str(self.home), "INFERGRADE_HARNESS_CACHE_DIR": str(self.root / "cache")}),
                mock.patch("socket.gethostname", lambda: self.machine), mock.patch.object(transport, "_json_request", self.hub), mock.patch.object(index_job, "without_local_folders", filtered),
                mock.patch.object(jobs.time, "sleep"), mock.patch.object(jobs, "HEARTBEAT_SECONDS", 0.02), mock.patch.object(jobs, "_saved_cuda_mask", return_value=None),
                mock.patch.object(lane, "readiness_problem", side_effect=lambda *_args: None), mock.patch.object(index_job.cuda_device_policy, "inventory", side_effect=RuntimeError("no NVIDIA card here"))):
            patch.start()
            self.addCleanup(patch.stop)
        for name in ("INFERGRADE_RUN_TOKEN", "INFERGRADE_HUB_TOKEN", "INFERGRADE_API_TOKEN", "CUDA_VISIBLE_DEVICES"):
            os.environ.pop(name, None)
        self.machine = ORDINARY[1]
        self.run, _, self.busy = stable.NoStoredIdWhereAPersonReads.with_a_queue(self)  # `busy["found"]`: why the machine cannot be measured now
        together = index.queue.run  # the stand-in for one queue

        def queue_with_names(asked, folder, cache, **named):
            """A benchmark that was asked in one queue names the panels of the others, as the lane's own `section` writes it."""
            ended = together(asked, folder, cache, **named)
            for name, request, place in asked:
                ended[name][index.queue.FIELD]["asked_with"] = [other["panel"] for _, other, _ in asked if other is not request]
                made.left_by_the_lane(place, ended[name], regrade=None)
            return ended
        patch = mock.patch.object(index.queue, "run", queue_with_names)
        patch.start()
        self.addCleanup(patch.stop)
        self.setups = {"small-q4": {"model": {"label": "some-model-q4", "path": str(self.root / "model.gguf"), "sha256": "2" * 64},
                                    "server": {"mode": "managed", "binary": str(self.root / "llama-server"), "binary_sha256": "1" * 64, "context_tokens": 8192, "gpu_layers": 99}, index_job.SETUP_KEY: {}}}

    # One way out: a run by hand, and `capability-index deliver`.

    def hub(self, api_url, path, method="GET", payload=None, timeout=None, follow_redirects=True):
        """The Hub's side of a delivery. The hash that a report carries has to be over the report that is sent with it."""
        self.assertEqual((api_url, path, method, follow_redirects), (self.URL, "/v1/experimental-deliveries", "POST", False))
        self.assertEqual((set(payload), payload["report_sha256"]), ({"run", "report", "report_sha256"}, lane._digest(payload["report"])))
        self.bodies.append(json.loads(json.dumps(payload)))
        return 200, {"job_id": "xjob-%08d" % len(self.bodies), "status": "completed", "origin": "delivered_by_hand", "report_sha256": payload["report_sha256"], "already_delivered": False}

    def by_hand(self, name):
        if not (self.root / name / "index-report.json").is_file():
            code, said = self.run(name, *BY_HAND[name])
            self.assertEqual(code, 0, said)
        return self.root / name

    def deliver(self, folder):
        """What `capability-index deliver` sends for this folder, with what the filter was given for it."""
        out, self.before[:] = io.StringIO(), []
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = cli.main(["capability-index", "deliver", "--output", str(folder), "--yes"])
        self.assertEqual(code, 0, out.getvalue())
        self.assertNotIn(self.TOKEN, out.getvalue())
        return self.bodies[-1], self.before[-1]

    # The other way out: a job of the experimental worker, which posts the report itself.

    def worked(self, listed=False, **asked):
        """What a worker posts for a job of v0.2, with what the filter was given for it."""
        if listed:
            with mock.patch.dict(index.MODELS, {"listed-here": {**copy.deepcopy(index.MODELS["spark-x2.6-4b"]), "sha256": self.setups["small-q4"]["model"]["sha256"]}}):
                return self.worked(**asked)
        job, self.before[:], self.states = dict(JOB, index=V02, **asked), [], self.states + 1
        hub = FakeHub(job)
        act = hub.act

        def keep(action, claim, payload):
            if action == "result":
                self.assertEqual(payload["report_sha256"], lane._digest(payload["report"]))
                self.posted.append(json.loads(json.dumps(payload)))
            return act(action, claim, payload)
        hub.act = keep
        queue, said = jobs.Queue("http://127.0.0.1:1"), []
        queue.call = hub.call
        outcome = jobs.work_once(queue, self.setups, self.root / ("state-%d" % self.states), self.root / "cache", said.append)
        self.assertEqual((outcome["status"], hub.status), ("completed", "completed"), said[-5:])
        return self.posted[-1], self.before[-1]

    def ways(self, by_hand=BY_HAND, jobs_=JOBS):
        """Each kind of report on its way out: (what it is, a call that sends it and returns what was sent and what the filter was given)."""
        for name in by_hand:
            yield "delivered: " + name, lambda name=name: self.deliver(self.by_hand(name))
        for name in jobs_:
            yield "posted by the worker: " + name, lambda name=name: self.worked(**JOBS[name])

    def culprits(self, given, names):
        """For a failure's message: which of these names change the report, one at a time, and where."""
        found = {}
        for name in names:
            sent = self.plain(given["report"], given["folders"], (*ORDINARY, name))
            places = [at for (at, _, one), (_, _, other) in zip(strings(given["ordinary"]), strings(sent)) if one != other]
            if sent != given["ordinary"]:
                found[name] = [".".join(at) for at in places][:6]
            if len(found) > 12:
                break
        return found


class NoWordOfRunnersGoes(BothWaysOut):
    def test_every_word_of_a_v02_report_as_the_users_name_changes_nothing_on_either_way_out(self):
        """All of them at once, on the real way out: the report that is sent is the one that a user with an ordinary name sends, and its hash is over it."""
        self.named = names_in
        tried = 0
        for what, send in self.ways():
            with self.subTest(what):
                body, given = send()
                names = names_in(given["report"])
                tried += len(names)
                self.assertGreater(len(names), 400)
                self.assertEqual(given["ordinary"], given["report"])  # nothing local is in such a report, so an ordinary user sends it as the run wrote it
                if body["report"] != index_job.for_the_hub(given["ordinary"]):
                    self.fail("%s: a user called like one of these words changes the report: %s" % (what, self.culprits(given, names)))
                self.assertEqual(body["report_sha256"], lane._digest(body["report"]))
        self.assertGreater(tried, 8000)

    def test_a_delivery_describes_the_run_alike_whatever_the_user_is_called(self):
        """`deliver` reads the tier, the sampler and the model's name for the Hub out of the report that it filtered."""
        for name in BY_HAND:
            first, _ = self.deliver(self.by_hand(name))
            self.named = names_in
            again, _ = self.deliver(self.by_hand(name))
            self.named = lambda report: ()
            self.assertEqual(again, first, name)

    def test_each_fault_that_was_found_is_gone_by_its_name(self):
        """The places and the names by which an agent found them in real reports, each with the user or the machine really called so."""
        found = {  # where, the name that took it out, the run by hand and the job that hold it
            "setup.reasoning.asked": (("highest", "off"), ("levels", "off"), ("quick", "listed")),
            "setup.reasoning.server": (("high", "reasoning", "effort", "low"), ("levels", "low"), ("listed",)),
            "setup.overrides.value": (("off", "low", "pro", "ifbench", "livecodebench"), ("off", "low", "some"), ()),
            "batch.whole": (("pro", "mmlu", "compare", "200", "v1"), ("batch",), ("batch",)),
            "one_queue.asked_with": (("ifbench", "pro", "v6"), ("queue", "complete"), ()),
            "at_once_chosen": (("load", "after", YEAR, "seed", "rank", "top", "sampler", "prompt"), ("queue",), ("quick",)),  # a job that names its number measures none
        }
        for where, (names, by_hand, jobs_) in found.items():
            for what, send in self.ways(by_hand, jobs_):
                for number, name in enumerate(names):
                    # In turn the account, its home folder, and the machine, whose name is told with its network's and in any letters.
                    called = ({"USER": name, "LOGNAME": name}, {"HOME": str(self.root / "homes" / name)}, {})[number % 3]
                    self.machine = ORDINARY[1] if called else name.upper() + ".local"
                    with self.subTest(where, way=what, name=name, called=called or self.machine), mock.patch.dict(os.environ, called):
                        body, given = send()
                        self.assertIn(name, {one.lower().split(".")[0] for one in given["users"] if one})  # the way out itself found that name
                        self.assertIn(name, json.dumps(given["report"]).lower())
                        self.assertEqual(body["report"], index_job.for_the_hub(given["ordinary"]), self.culprits(given, [name]))
                        self.assertEqual(given["ordinary"], given["report"])
                    self.machine = ORDINARY[1]

    def test_the_faults_as_they_were_reproduced(self):
        send = index_job.without_local_folders
        for report, name in (({"setup": {"reasoning": {"asked": "highest"}}}, "highest"), ({"setup": {"reasoning": {"asked": "off"}}}, "off"),
                             ({"setup": {"reasoning": {"server": ["--reasoning-effort", "high"]}}}, "high"), ({"setup": {"reasoning": {"server": ["--reasoning-effort", "high"]}}}, "reasoning"),
                             ({"setup": {"reasoning": {"server": ["--reasoning-effort", "high"]}}}, "effort"),
                             ({"components": [{"batch": {"whole": "mmlu-pro-compare-200-v1"}}]}, "pro"), ({"batch": {"components": {"mmlu_pro": {"whole": "mmlu-pro-compare-200-v1"}}}}, "pro"),
                             ({"setup": {"overrides": [{"name": "components", "value": {"asked": ["gpqa_diamond", "ifbench"], "not_asked": ["mmlu_pro", "livecodebench"]}}]}}, "pro"),
                             ({"setup": {"overrides": [{"name": "components", "value": {"asked": ["gpqa_diamond", "ifbench"], "not_asked": ["mmlu_pro"]}}]}}, "ifbench"),
                             ({"setup": {"overrides": [{"name": "extras", "value": {"mrcr": "mrcr-8needle-32k-24-v1"}}, {"name": "extension", "value": {"terminal_bench": "terminal-bench-2.1:sample_12"}}]}}, "sample"),
                             ({"components": [{"one_queue": {"asked_with": ["gpqa-diamond-50-v1", "ifbench-30-v1", "mmlu-pro-compare-batch-1-v1"]}}]}, "ifbench"),
                             ({"components": [{"at_once_chosen": {"memory": {"decided_by": "after_the_load"}}}]}, "load"), ({"components": [{"at_once_chosen": {"measured_at": "2026-12-30T17:49:59Z"}}]}, "2026"),
                             ({"components": [{"at_once_chosen": {"measurement": {"texts": "another_prompt_and_seed_for_each_place_and_round"}}}]}, "seed"),
                             ({"components": [{"at_once_chosen": {"measurement": {"measured": "2026-12-30T17:49:59Z", "readings_are": at_once.RANKS_ONLY, "sampler": {"samplers": list(lane.SAMPLER_ORDER)}}}}]}, "2026"),
                             ({"components": [{"at_once_chosen": {"measurement": {"measured": "2026-12-30T17:49:59Z", "readings_are": at_once.RANKS_ONLY, "sampler": {"samplers": list(lane.SAMPLER_ORDER)}}}}]}, "rank"),
                             ({"components": [{"at_once_chosen": {"measurement": {"measured": "2026-12-30T17:49:59Z", "readings_are": at_once.RANKS_ONLY, "sampler": {"samplers": list(lane.SAMPLER_ORDER)}}}}]}, "top"),
                             ({"components": [{"escalation": {"rungs": [{"at_once_chosen": {"memory": {"decided_by": "before_the_load"}}}], "re_asks_expected": "asked_again", "re_asks_why": escalate.WHY["several_at_once"]}}]}, "asked"),
                             ({"components": [{"server": {"reasoning": {"template": {"names": ["low", "high"], "rendered_like": ["high"], "unknown_name": "a_prompt_of_its_own"}}}}]}, "prompt"),
                             ({"setup": {"reasoning_confirmed": {"template": {"names": ["low", "high"], "rendered_like": ["high"], "unknown_name": "the_default"}}, "model": {"source": {"locator": "not_public"}}}}, "public"),
                             ({"setup": {"machine": {"gpus": [{"name": "A card", "memory.total": "24564"}]}}, "written": "2026-12-30T17:49:59Z"}, "24564"),
                             ({"extension": {"components": [{"batch": {"whole": "gpqa-diamond-198-v1"}, "server": {"reasoning": {"template": {"names": ["xhigh"]}}}}]}}, "diamond")):
            with self.subTest(report=report, name=name):
                self.assertIn(name, json.dumps(report).lower())
                self.assertEqual(send(report, [], (name,)), report)
                self.assertEqual(send(report, [Path("/Users/%s" % name)], ("Box-Of-%s.local" % name,)), report)  # known from a folder alone

    def test_a_problem_is_another_programs_sentence_unless_it_is_one_of_runners_that_is_listed(self):
        """The `model` that was found in a `problem` stood in a sentence of a stand-in of somebody's check, which is no sentence of Runner's. A reason is kept
        whole only where it is, whole, a sentence that Runner lists as its own. Any other one may be another program's, and goes with the user's name in it."""
        for own in (index.NO_ROOM, "its saved run did not test the model's programs in a sandbox, and the index counts no other", "the report's replies do not add up to its score",
                    "no room for the customer model: this machine has 16 GB of memory, and the customer model beside this model needs about 21 GB"):
            for name in re.findall(r"[^\W_]{2,}", own):
                self.assertEqual(index_job.without_local_folders({"components": [{"problem": own}]}, [], (name,)), {"components": [{"problem": own}]}, name)
        for theirs in ("a program that the model wrote could not be ended", "model is not in the sudoers file", "the model"):
            self.assertEqual(index_job.without_local_folders({"components": [{"problem": theirs}]}, [], ("model",)), {"components": [{"problem": GONE}]})


class WhatIsPrivateStillGoes(BothWaysOut):
    def seeded(self, text, own_word_first=False):
        """Puts this text into every place of a report that holds free text, and into the reasons that a run writes where something went wrong."""
        own = index_job._own_words()

        def put(at, key, was):
            if by_the_lists(key, was, at):
                return was
            return "%s %s" % (was, text) if own_word_first and index_job._proven(at, was, own) else text

        def seed(report):
            report = changed(copy.deepcopy(report), put)
            for row in (*report["components"], *report["extension"]["components"]):
                row.update(problem=text, regrade="failed: " + text, regrade_problem=text)
                if row.get("at_once_chosen"):
                    row["at_once_chosen"].update(measured_at=text)
                    row["at_once_chosen"]["measurement"] = {**(row["at_once_chosen"].get("measurement") or {}), "not_measured": text}
            report["setup"]["left_out"] = {"scicode": text}
            report["extension"]["left_out"] = {"terminal_bench": text}
            report["setup"]["overrides"] = [*(report["setup"].get("overrides") or []), {"name": "python", "value": text}, {"name": "python", "value": text + "\n3.12"}]
            return report
        return seed

    def test_private_text_in_every_free_text_of_a_report_is_sent_on_neither_way_out(self):
        """The account's name, its home folder, a drive and the machine's name, as another program says them, in every place that is no fixed field: alone, and behind
        the word of Runner's that stood there. The user and the machine are really called so, and the home folder is really that one."""
        self.machine = MACHINE
        with mock.patch.dict(os.environ, {"USER": USER, "LOGNAME": USER}):
            for what, send in self.ways(("complete", "low", "some"), ("batch",)):
                for text in PRIVATE:
                    for behind in (False, True):
                        with self.subTest(what, text=text, behind_runners_word=behind):
                            self.seed = self.seeded(text, behind)
                            body, given = send()
                            places = free(given["report"])
                            self.assertGreater(len(places), 25)
                            sent = json.dumps(body)
                            for private in NEVER:
                                self.assertNotIn(private, sent)
                            # Every one of those places holds the fixed sentence, or the fixed beginning that Runner itself put before a reason.
                            after = {(at, text): one for (at, _, text), (_, _, one) in zip(strings(given["report"]), strings(body["report"]))}
                            reasons = [at for at, _, _ in places if at[-3:] == index_job._MEASUREMENT_REASON]  # why a measurement was not made is among them
                            for at, _, was in places:
                                self.assertIn(after[at, was], (FAILED,) if at in reasons else (GONE, "failed: " + GONE), (at, was))
                            self.assertEqual((sent.count(FAILED), len(reasons) > 0), (len(reasons), True))
                            self.assertGreaterEqual(sent.count(GONE), len(places) - len(reasons))
                            pythons = [one["value"] for one in body["report"]["setup"]["overrides"] if one["name"] == "python"]
                            self.assertEqual(pythons, [evidence.PYTHON_NOT_KNOWN] * 2)  # what a Python's probe printed is sent as a version or not at all
        self.seed = None

    def test_a_reason_of_a_real_run_goes_with_every_sentence_that_quotes_it(self):
        """Not put there by a test: a benchmark that the lane could not ask, for a reason that names this machine, and a benchmark that was left out for one.
        The run quotes such a reason in its own sentences, and none of them is sent with it."""
        self.machine = MACHINE
        plain = lane.run
        for text in PRIVATE[:4]:
            def fails(request, folder, cache, text=text, **named):
                if request["panel"].startswith("ifbench"):
                    raise lane.HarnessError(text)
                return plain(request, folder, cache, **named)
            with self.subTest(text), mock.patch.dict(os.environ, {"USER": USER, "LOGNAME": USER}), mock.patch.object(lane, "run", fails):
                shutil.rmtree(self.root / "partly", ignore_errors=True)
                code, said = self.run("partly")
                self.assertEqual(code, 2, said)
                saved = json.loads((self.root / "partly" / "index-run.json").read_text())
                del saved["setup"]["panels"]["mmlu_pro"]
                saved["setup"]["left_out"] = {"mmlu_pro": text}
                (self.root / "partly" / "index-run.json").write_text(json.dumps(saved))
                for body, given in (self.deliver(self.root / "partly"), self.worked()):
                    quoted = [one for _, _, one in strings(given["report"]) if text in one]
                    self.assertGreaterEqual(len(quoted), 4, quoted)  # the reason, and Runner's own sentences around it
                    sent = json.dumps(body)
                    for private in NEVER:
                        self.assertNotIn(private, sent)
                    self.assertGreaterEqual(sent.count(GONE), len(quoted))
                    self.assertEqual([row["component"] for row in body["report"]["components"] if row["problem"]], ["ifbench"])
                    self.assertEqual([row["score"] is None for row in body["report"]["components"]].count(False), len(body["report"]["components"]) - 1)  # the others stand as they are

    def test_a_word_of_another_field_or_a_text_that_holds_one_is_free_text(self):
        """Hostile: the user is called like one of Runner's words, and that word stands where it is not Runner's: in a field whose words are others, and inside a
        longer text of the field that it is a word of. There it goes as before. In its own field, alone, it stays."""
        body, given = self.deliver(self.by_hand("queue"))
        low, _ = self.deliver(self.by_hand("low"))
        report = {**given["report"], "setup": {**given["report"]["setup"], "reasoning": low["report"]["setup"]["reasoning"], "overrides": low["report"]["setup"]["overrides"]}}
        own, places, tried = index_job._own_words(), free(report), 0
        for field, words in sorted(own.items()):
            for word in sorted(words) if not callable(words) else ():
                name = max(re.findall(r"[^\W_]{2,}", word), key=len)
                wrong = [(at, key, was) for at, key, was in places if not index_job._proven(at, word, own)]
                self.assertGreater(len(wrong), 15, word)

                def put(at, key, was, word=word, wrong=wrong):
                    if by_the_lists(key, was, at):
                        return was
                    return word if (at, key, was) in wrong else "%s, and more" % word if own.get(at) is not None or index_job._proven(at, was, own) else was
                seeded = changed(copy.deepcopy(report), put)
                sent = index_job.without_local_folders(seeded, given["folders"], (*ORDINARY, name))
                for (at, key, was), (_, _, now) in zip(strings(seeded), strings(sent)):
                    if not by_the_lists(key, was, at) and (was == word or was == "%s, and more" % word):
                        self.assertEqual(now, GONE, (field, word, name, at))
                        tried += 1
                # And where it is Runner's own word, in its own field, the same user leaves it.
                kept = index_job.without_local_folders({"here": word} if not field else self.at(field, word), [], (name,))
                self.assertEqual(kept, self.at(field, word), (field, word, name))
        self.assertGreater(tried, 5000)

    @staticmethod
    def at(field, word):
        """A report with nothing but this word at this place."""
        found = word
        for name in reversed(field):
            found = {"gpqa_diamond" if name == index_job._ANY else name: found}
        return found


class TheWordsAreTheCodesOwn(BothWaysOut):
    """The filter takes Runner's words from where Runner has them. These hold it to what the run writes, and to nothing wider."""

    def test_every_text_of_a_v02_report_is_of_a_kind_that_is_known(self):
        """A field that nobody named is a reason. One that holds a word of Runner's belongs into `_own_words`, with where that word comes from."""
        own, unknown = index_job._own_words(), {}
        for what, send in self.ways():
            _, given = send()
            for at, key, text in strings(given["report"]):
                if not by_the_lists(key, text, at) and key not in index_job._REASONS and not index_job._proven(at, text, own):
                    unknown.setdefault(".".join(at), set()).add(text)
        self.assertEqual(unknown, {})

    def test_the_words_that_stand_in_the_code_without_a_name_are_the_ones_it_writes(self):
        thinks = index.asked_to_think({"label": "m", "sampler": {"settings": {"temperature": 0.6}, "source": CARD}, "reasoning": {"switch": True, "levels": ["low", "high"], "source": CARD}}, None)["thinking"]
        self.assertEqual((thinks["asked"], thinks["server"]), (index.HIGHEST, [index_job.REASONING_EFFORT, "high"]))
        prompts = {"refused": lambda **asked: None if asked["chat_template_kwargs"].get(lane.EFFORT) == lane.NO_LEVEL else "a prompt", "the_default": lambda **asked: "the default's prompt",
                   "a_prompt_of_its_own": lambda **asked: "a prompt for %s" % asked["chat_template_kwargs"].get(lane.EFFORT)}
        seen = [lane._level_names(rendered, "the default's prompt") for rendered in prompts.values()]
        self.assertEqual(tuple(one["unknown_name"] for one in seen), index_job.UNKNOWN_NAMES)
        self.assertEqual(tuple(prompts), index_job.UNKNOWN_NAMES)
        self.assertTrue(all(set(one["names"]) | set(one["rendered_like"]) <= set(lane.USUAL_LEVELS) for one in seen))

    def test_the_words_come_from_the_definitions_the_panels_and_the_runs_own_constants(self):
        own = index_job._own_words()
        components, panels = index_job._carried(definition.FOLDER, lane._resources())
        for name in definition.offered():
            found = definition.load(name)
            self.assertLessEqual(set(found["components"]), components)
            self.assertLessEqual({panel for tier in found["tiers"].values() for panel in tier["panels"].values()}, panels)
            self.assertLessEqual({one[key] for one in ((found.get("batches") or {}).get("components") or {}).values() for key in ("first", "whole")}, panels)
        self.assertEqual({path.stem for path in (lane._resources() / "panels").glob("*.json")}, {panel for panel in panels if ":" not in panel})
        self.assertLessEqual({"terminal-bench-2.1:sample_12", "terminal-bench-2.1:all", "terminal-bench-4.1:sample_6"}, panels)
        levels = {level for model in index.MODELS.values() for level in (model.get("reasoning") or {}).get("levels") or ()} | set(lane.USUAL_LEVELS)
        self.assertEqual(own["setup", "reasoning", "asked"], levels | {index.HIGHEST, index.OFF})
        self.assertEqual(own["setup", "reasoning", "server"], levels | {index_job.REASONING_EFFORT})
        self.assertEqual(own["components", "at_once_chosen", "memory", "decided_by"], {escalate.BEFORE_THE_LOAD, escalate.AFTER_THE_LOAD})
        self.assertEqual(own["components", "at_once_chosen", "measurement", "sampler", "samplers"], set(at_once.SAMPLER["samplers"]))
        self.assertEqual(own["components", "escalation", "re_asks_why"], set(escalate.WHY.values()))
        self.assertEqual(own["setup", "model", "source", "locator"], set(index.NOT_PUBLIC.values()))
        # No word of Runner's looks like a path or a machine: one that did would be sent as it is where a path may stand.
        for field, words in own.items():
            for word in words if not callable(words) else ():
                self.assertFalse(index_job._names_a_place(word), (field, word))
                self.assertTrue(word and word == word.strip(), (field, word))

    def test_the_lanes_sentence_about_conversations_is_its_own_only_as_the_lane_writes_it(self):
        field = ("components", "conversations", "counted_as_not_passed", "in_words")
        for counts in ((12, 8, {"agent": 3, "customer": 0}, 1), (36, 30, {"agent": 0, "customer": 2}, 0), (36, 0, {"agent": 1, "customer": 2}, 3), (114, 100, {"agent": 0, "customer": 0}, 7), (36, 36, {"agent": 0, "customer": 0}, 0)):
            said = tau2._in_words(*counts)
            report = WhatIsPrivateStillGoes.at(field, said)
            for name in re.findall(r"[^\W_]{2,}", said):
                self.assertEqual(index_job.without_local_folders(report, [], (name,)), report, (said, name))
            for other in (said + " quillon said so", said.replace("conversations", "quillon"), said.replace("12", "012"), said.lower()):
                if other != said:
                    self.assertEqual(index_job.without_local_folders(WhatIsPrivateStillGoes.at(field, other), [], ("quillon", "the")), WhatIsPrivateStillGoes.at(field, GONE), other)

    def test_the_frozen_definition_is_the_file_it_was(self):
        frozen = definition.FOLDER / (V02 + ".json")
        self.assertEqual(hashlib.sha256(frozen.read_bytes()).hexdigest(), "0202b2b9dcad3517eebe702f6b8a3bbc1003e7fbc35a003216b3f90ddf96fed5")

    def test_a_runner_without_the_index_run_sends_such_a_word_as_a_reason_as_before(self):
        with mock.patch.object(index_job, "index_run", side_effect=lane.HarnessError(index_job.NOT_CARRIED)):
            self.assertEqual(self.plain({"setup": {"reasoning": {"asked": "highest", "server": ["--reasoning-effort", "high"]}}}, [], ("highest",)),
                             {"setup": {"reasoning": {"asked": GONE, "server": ["--reasoning-effort", "high"]}}})


class OnlyWhereRunnerWritesIt(BothWaysOut):
    """A time or a number is Runner's own in the place where Runner writes one, and nowhere else: in a reason it is another program's text like any other. And two
    places that hold another program's words under a name that says otherwise are held to what Runner itself writes there: why a measurement was not made, and
    which Python was given by hand. Both ways out, as everywhere in this file."""

    def not_asking(self, reason):
        """A lane that cannot ask IFBench, for this reason of another program."""
        plain = lane.run

        def fails(request, folder, cache, **named):
            if request["panel"].startswith("ifbench"):
                raise lane.HarnessError(reason)
            return plain(request, folder, cache, **named)
        return mock.patch.object(lane, "run", fails)

    def test_a_number_or_a_time_in_a_reason_goes_with_the_users_name_in_it(self):
        """What merely looks like a number, a digest or a time proves nothing: the user's name is in it, so the reason goes, and with it every sentence that quotes it."""
        digest, own = "fedcba9876543210" * 2 + "fedcba98", index_job._own_words()
        for number, (user, reason) in enumerate((("12345", "12345.67"), ("12345", "-12345"), ("67", "12345.67"), ("2026", "2026-99-99T99:99:99Z"), ("2026", "2026-02-03T04:05:06Z"),
                                                 ("12345", "12345 cannot run"), (digest, digest), ("highest", "highest"))):
            with self.subTest(user=user, reason=reason), mock.patch.dict(os.environ, {"USER": user, "LOGNAME": user}), self.not_asking(reason):
                code, said = self.run("failed-%d" % number)
                self.assertEqual(code, 2, said)
                for body, given in (self.deliver(self.root / ("failed-%d" % number)), self.worked()):
                    quoting = {key for _, key, one in strings(given["report"]) if reason in one}
                    self.assertLessEqual({"problem", "why_not_counted", "not_measured", "read_before"}, quoting)
                    self.assertEqual([row["problem"] for row in body["report"]["components"] if row["problem"]], [GONE])
                    # Nowhere but where it is Runner's own word for the place: the user called `highest` leaves `setup.reasoning.asked` as it is.
                    self.assertEqual([(at, one) for at, _, one in strings(body["report"]) if reason in one and not index_job._proven(at, one, own)], [])
                    self.assertGreaterEqual(json.dumps(body["report"]).count(GONE), 4)

    def test_the_same_text_stays_where_runner_writes_it_and_goes_where_another_program_says_it(self):
        """Controls. One text in a place where Runner writes such a value, and in every kind of place where another program speaks, with the user called like it or
        like a part of it. It stays in the first and goes from the others, and from the sentence that quotes it."""
        def value_at(report, place):
            for name in place:
                report = report[name]
            return report

        cases = (  # the user, where Runner writes it, the run by hand and the job that have it. None for the text: what the run wrote there
            (YEAR, None, ("components", 0, "at_once_chosen", "measured_at"), "queue", "quick"),
            (YEAR, None, ("components", 0, "at_once_chosen", "measurement", "measured"), "queue", "quick"),
            ("high", "high", ("setup", "reasoning", "server", 1), "levels", "listed"),
            ("pro", None, ("batch", "components", "mmlu_pro", "whole"), "batch", "batch"),
            ("ifbench", None, ("components", 0, "one_queue", "asked_with", 1), "queue", None),
            ("24564", "24564", ("setup", "machine", "gpus", 0, "memory.total"), "queue", "quick"))
        for user, text, place, by_hand, job in cases:
            def seed(report, text=text, place=place):
                report = copy.deepcopy(report)
                if place[:3] == ("setup", "machine", "gpus"):  # the stand-in machine has no card. As `capability_index.machine` writes one
                    report["setup"]["machine"]["gpus"] = [{"index": "0", "name": "A card", "memory.total": text, "driver_version": "1.2"}]
                same = value_at(report, place)
                row = report["components"][-1]
                row.update({"problem": same, "regrade_problem": same, "regrade": "failed: " + same, "a field that nobody knows": same, "why_not_counted": "no score: %s" % same})
                row["at_once_chosen"] = {**(row.get("at_once_chosen") or {}), "measurement": {"not_measured": same}}
                report["setup"]["left_out"] = {"scicode": same}
                report["index"]["not_measured"] = [*report["index"]["not_measured"], "SciCode (%s)" % same]
                return report
            self.seed = seed
            for what, send in self.ways((by_hand,), (job,) if job else ()):
                with self.subTest(what, user=user, place=place), mock.patch.dict(os.environ, {"USER": user, "LOGNAME": user}):
                    body, given = send()
                    same, row = value_at(given["report"], place), body["report"]["components"][-1]
                    self.assertIn(user, same.lower())
                    self.assertEqual(value_at(body["report"], place), same)  # where Runner writes it
                    self.assertEqual([row["problem"], row["regrade_problem"], row["a field that nobody knows"], body["report"]["setup"]["left_out"]["scicode"]], [GONE] * 4)
                    self.assertEqual(row["at_once_chosen"]["measurement"]["not_measured"], FAILED)
                    self.assertEqual((row["regrade"], row["why_not_counted"], body["report"]["index"]["not_measured"][-1]), ("failed: " + GONE, "no score: " + GONE, "SciCode (%s)" % GONE))
        self.seed = None
        # And without a run: the cases as they were reported, with the filter alone.
        clock = "2026-12-30T19:00:00Z"
        report = {"components": [{"at_once_chosen": {"measured_at": clock, "measurement": {"measured": clock}}, "problem": clock, "regrade_problem": "12345.67"}], "not_measured": ["check %s and 12345.67" % clock]}
        self.assertEqual(index_job.without_local_folders(report, [], ["2026", "12345"]), {
            "components": [{"at_once_chosen": {"measured_at": clock, "measurement": {"measured": clock}}, "problem": GONE, "regrade_problem": GONE}], "not_measured": ["check %s and %s" % (GONE, GONE)]})
        for user, said in (("2026", "2026-01-03T00:00:01Z"), ("3456", "12.3456"), ("3456", "3456"), ("3456", "abc-3456"), ("12345", "-12345"), ("12345", "12345.67"), ("2026", "2026-99-99T99:99:99Z"), ("99", "2026-99-99T99:99:99Z")):
            report = {"components": [{"problem": said, "words": "issue: " + said, "regrade_problem": said, "a field that nobody knows": said, "batch": {"whole": said}}], "setup": {"reasoning": {"asked": said}}}
            self.assertEqual(index_job.without_local_folders(report, [], [user]), {
                "components": [{"problem": GONE, "words": "issue: " + GONE, "regrade_problem": GONE, "a field that nobody knows": GONE, "batch": {"whole": GONE}}], "setup": {"reasoning": {"asked": GONE}}}, (user, said))
        # The form of a place is the one that Runner writes there, and a time is one that there is.
        own = index_job._own_words()
        times = (("components", "at_once_chosen", "measured_at"), ("components", "at_once_chosen", "measurement", "measured"), ("extension", "components", "escalation", "rungs", "at_once_chosen", "measured_at"))
        for no_time in ("2026-99-99T99:99:99Z", "2026-02-30T00:00:00Z", "2026-12-30T17:49:59.5Z", "2026-12-30 17:49:59Z", "2026-12-30T17:49:59", "２０２６-12-30T17:49:59Z", " 2026-12-30T17:49:59Z", "2026-12-30T17:49:59Z\n", "2026",
                        "2026-12-30T17:49:59+00:00", "12345.67", "0" * 40):
            self.assertEqual([index_job._proven(place, no_time, own) for place in times], [False] * 3, no_time)
        self.assertEqual([index_job._proven(place, "2026-12-30T17:49:59Z", own) for place in times], [True] * 3)
        card = ("setup", "machine", "gpus", "memory.total")
        for no_number in ("24564.5", "-24564", "24564 MiB", "２４５６４", "1" * 10, "", "2026-12-30T17:49:59Z"):
            self.assertFalse(index_job._proven(card, no_number, own), no_number)
        self.assertTrue(index_job._proven(card, "24564", own))
        # And these are all the places where a form counts: no other place takes a text for what it looks like.
        self.assertEqual(sorted({place[-2:] if place[-1] != "memory.total" else place for place, rule in own.items() if rule in (index_job._is_a_time, index_job._WHOLE_MIB.fullmatch)}),
                         [("at_once_chosen", "measured_at"), ("measurement", "measured"), card])
        for place in (("components", "problem"), ("components", "regrade_problem"), ("components", "a field that nobody knows"), ("setup", "left_out", "scicode"), ("index", "read_before"), ("written",)):
            self.assertEqual([index_job._proven(place, said, own) for said in ("2026-12-30T17:49:59Z", "24564", "12345.67", "0" * 64)], [False] * 4, place)

    def test_why_a_measurement_was_not_made_is_a_reason(self):
        """`at_once_chosen.measurement.not_measured` in a row holds what the lane or its lock said when the measurement broke off. The index's summary has the same
        name and is Runner's own list. The two are told apart by where they stand, and the one in a row goes with a local detail in it."""
        said = "%s could not measure on %s" % (USER, MACHINE)
        self.machine = MACHINE
        for number, error in enumerate((lane.HarnessError(said), RuntimeError(said))):
            with self.subTest(type(error).__name__), mock.patch.dict(os.environ, {"USER": USER, "LOGNAME": USER}), mock.patch.object(index.at_once_measured, "burst", side_effect=error) as burst:
                code, text = self.run("burst-%d" % number)
                self.assertEqual(code, 0, text)
                for body, given in (self.deliver(self.root / ("burst-%d" % number)), self.worked()):
                    self.assertGreater(burst.call_count, 0)
                    before = [(at, one) for at, key, one in strings(given["report"]) if at[-3:] == index_job._MEASUREMENT_REASON]
                    after = [(at, one) for at, key, one in strings(body["report"]) if at[-3:] == index_job._MEASUREMENT_REASON]
                    self.assertEqual(({one for _, one in before}, {one for _, one in after}, len(after) > 0), ({said}, {FAILED}, True))
                    words = {one for at, key, one in strings(body["report"]) if at[-3:] == ("at_once_chosen", "measurement", "words")}  # what became of it, in fixed words
                    self.assertEqual(words, {"The speed measurement %s; using 1. How long one reply takes here is not known" % (
                        "failed twice with no complete round" if isinstance(error, lane.HarnessError) else "gave no number and no complete round")})
                    for private in NEVER:
                        self.assertNotIn(private, json.dumps(body))
        # A sentence that the measurement writes itself stays, also where the user is called like a word in it: here the lane's own for a machine that is busy.
        self.machine = "server"
        self.busy["found"] = BUSY({}, True)
        with mock.patch.dict(os.environ, {"USER": "benchmark", "LOGNAME": "benchmark"}):
            self.assertEqual(self.run("busy")[0], 0)
            for body, given in (self.deliver(self.root / "busy"), self.worked()):
                kept = {one for at, _, one in strings(body["report"]) if at[-3:] == index_job._MEASUREMENT_REASON}
                self.assertEqual((kept, body["report"]), ({self.busy["found"]}, index_job.for_the_hub(given["ordinary"])))
        # That speed is not measured on a backend is no failure, and stays told apart from one in what is sent, whatever the user is called.
        self.busy["found"] = None
        with mock.patch.object(index, "MEASURED_ON", ()), mock.patch.dict(os.environ, {"USER": "speed", "LOGNAME": "speed"}):
            self.assertEqual(self.run("no-probe")[0], 0)
            for body, given in (self.deliver(self.root / "no-probe"), self.worked()):
                kept = {one for at, _, one in strings(body["report"]) if at[-3:] == index_job._MEASUREMENT_REASON}
                self.assertEqual(kept, {at_once.NOT_ON_THIS_BACKEND})
                self.assertNotEqual(at_once.NOT_ON_THIS_BACKEND, FAILED)
                self.assertNotIn("The speed measurement failed", json.dumps(body))
        self.busy["found"], self.machine = None, ORDINARY[1]
        # Each of those sentences as the measurement's own code writes it: whole under every word of it, and a reason with anything added.
        with mock.patch.object(at_once, "key_of", side_effect=OSError("no such folder")):
            broke = at_once.measured({"server": {"context_tokens": 4096}}, 4, {}, self.root / "another-cache", lambda line: None)["not_measured"]
        nothing = at_once.measured({}, 1, {}, self.root / "another-cache", lambda line: None)["not_measured"]
        self.assertEqual((nothing, broke), (index_job.NOTHING_TO_CHOOSE, index_job.COULD_NOT_BE_MADE % "OSError"))
        for words in (index_job.NOT_SETTLED, index_job.COULD_NOT_BE_MADE):
            self.assertIn('"%s"' % words, inspect.getsource(at_once.measured))
        unsettled = index_job.NOT_SETTLED % (301, at_once.in_words({2: [100.0, 101.2], 4: [180.4], 16: [1250.0]}), at_once.RANKS_ONLY)
        own = (at_once.NOT_ON_THIS_BACKEND, nothing, broke, unsettled, BUSY({}, True), BUSY({"system": "Darwin", "pressure_level": 2}, False), BUSY({"system": "Darwin", "pressure_level": None}, False), *index.LOCKED, index_job.COULD_NOT_BE_MADE % "URLError", index_job.COULD_NOT_BE_MADE % "JSONDecodeError")

        def in_a_row(text):
            return {"components": [{"at_once_chosen": {"measurement": {"not_measured": text}}, "escalation": {"rungs": [{"at_once_chosen": {"measurement": {"not_measured": text}}}]}}],
                    "extension": {"components": [{"at_once_chosen": {"measurement": {"not_measured": text}}}]}}
        for text in own:
            for name in re.findall(r"[^\W_]{2,}", text):
                self.assertEqual(index_job.without_local_folders(in_a_row(text), [], (name,)), in_a_row(text), (text, name))
            for more in (text + " for quillon", "quillon: " + text, text.replace("(", "(quillon ") if "(" in text else text + ".", index_job.COULD_NOT_BE_MADE % "quillon",
                         BUSY({"system": "Darwin", "pressure_level": "quillon"}, False), index_job.NOT_SETTLED % (301, "quillon at once 12", at_once.RANKS_ONLY)):
                self.assertEqual(index_job.without_local_folders(in_a_row(more), [], ()), in_a_row(FAILED), more)
        # Anything else is not sent, whoever sends it: the folder can come from a machine whose names nobody here knows.
        for theirs in ("the server did not answer", "interrupted", "no reading on a machine of somebody else", "see /Users/quillon/x.log", "quillon", "12345.67", "", "high", GONE):
            self.assertEqual(index_job.without_local_folders(in_a_row(theirs), [], ()), in_a_row(FAILED), theirs)
        # That sentence is one of Runner's own: it stays where it stands, also when the report is sent again, and where the user is called like a word in it.
        for name in re.findall(r"[^\W_]{2,}", FAILED):
            self.assertEqual(index_job.without_local_folders({**in_a_row(FAILED), "problem": FAILED}, [], (name,)), {**in_a_row(FAILED), "problem": FAILED}, name)
        # The index's summary of the same name is as it was: Runner's own sentences, which quote reasons and are not read for a name themselves.
        summary = {"index": {"not_measured": ["Coding (quillon said no)", "Tool use (%s)" % said]}, "components": [{"problem": said, "at_once_chosen": {"measurement": {"not_measured": "quillon said no"}}}]}
        self.assertEqual(index_job.without_local_folders(summary, [], ("quillon",)), {
            "index": {"not_measured": ["Coding (%s)" % GONE, "Tool use (%s)" % GONE]}, "components": [{"problem": GONE, "at_once_chosen": {"measurement": {"not_measured": FAILED}}}]})
        self.assertEqual(index_job.without_local_folders({"index": {"not_measured": ["Coding (somebody said no)"]}}, [], ("quillon",)), {"index": {"not_measured": ["Coding (somebody said no)"]}})

    def probing(self, printed):
        """The probe of a Python that was given by hand, with this as what it printed. Everything else that the run starts is as it is."""
        plain = subprocess.run

        def run(command, *more, **named):
            if isinstance(command, list) and "sys.version_info[:2]" in str(command[-1]):
                return SimpleNamespace(returncode=0, stdout=printed, stderr="")
            return plain(command, *more, **named)
        return mock.patch.object(index.subprocess, "run", run)

    def pythons(self, report):
        return [one["value"] for one in report["setup"]["overrides"] if one["name"] == "python"]

    def test_a_python_given_by_hand_is_sent_as_its_version_or_not_at_all(self):
        """A wrapper around a Python can print a line of its own before the version, with the user's name in it. The run keeps a whole `3.12` or says that the
        version is not known, and so does what is sent of a folder that an earlier version left with the whole line in it."""
        banner = "Interpreter of %s on %s\n3.12\n" % (USER, MACHINE)
        self.machine = MACHINE
        with mock.patch.dict(os.environ, {"USER": USER, "LOGNAME": USER}):
            for name, printed, kept in (("banner", banner, evidence.PYTHON_NOT_KNOWN), ("plain", "3.12\n", "3.12"), ("silent", "", evidence.PYTHON_NOT_KNOWN)):
                with self.subTest(name), self.probing(printed):
                    code, said = self.run(name, *LEVELS, "--python", sys.executable)
                    self.assertEqual(code, 0, said)
                    saved = (self.root / name / "index-run.json").read_text()
                    self.assertEqual((self.pythons(json.loads(saved)), USER in saved, MACHINE in saved), ([kept], False, False))
                    body, _ = self.deliver(self.root / name)
                    self.assertEqual((self.pythons(body["report"]), USER in json.dumps(body), MACHINE in json.dumps(body)), ([kept], False, False))
            # A folder from before: the whole line is in its record. It is sent as not known, the override stays, and the folder is not touched.
            folder = self.root / "plain"
            record = json.loads((folder / "index-run.json").read_text())
            for one in record["setup"]["overrides"]:
                one.update(value=banner.strip() if one["name"] == "python" else one["value"])
            (folder / "index-run.json").write_text(json.dumps(record))
            (folder / "index-report.json").unlink()
            before = {str(path.relative_to(folder)): path.read_bytes() for path in sorted(folder.rglob("*")) if path.is_file()}
            body, given = self.deliver(folder)
            self.assertEqual(self.pythons(given["report"]), [banner.strip()])  # as the folder has it
            self.assertEqual((self.pythons(body["report"]), [one["name"] for one in body["report"]["setup"]["overrides"]]), ([evidence.PYTHON_NOT_KNOWN], [one["name"] for one in record["setup"]["overrides"]]))
            for private in NEVER:
                self.assertNotIn(private, json.dumps(body))
            self.assertEqual({str(path.relative_to(folder)): path.read_bytes() for path in sorted(folder.rglob("*")) if path.is_file()}, before)
            # A job that a worker takes up again in such a folder posts the same.
            self.seed = lambda report: {**report, "setup": {**report["setup"], "overrides": [*report["setup"]["overrides"], {"name": "python", "value": banner.strip()}]}}
            body, given = self.worked()
            self.assertEqual((self.pythons(given["report"]), self.pythons(body["report"]), USER in json.dumps(body)), ([banner.strip()], [evidence.PYTHON_NOT_KNOWN], False))
            self.seed = None
        # What counts as a version: digits, a dot, digits, in ASCII, and nothing else.
        for printed, kept in (("3.12", "3.12"), ("3.9", "3.9"), ("10.0", "10.0"), ("3.12.1", None), ("3", None), ("３.１２", None), (" 3.12", None), ("3.12\n", None), ("v3.12", None), ("Python 3.12", None), ("", None), (None, None),
                              (evidence.PYTHON_NOT_KNOWN, None)):
            self.assertEqual(evidence.python_said(printed), kept or evidence.PYTHON_NOT_KNOWN, printed)
        # Sent as it is: a version, and the word for one that is not known. A sentence that quotes what is not sent loses it where it holds a local detail.
        report = {"setup": {"overrides": [{"name": "python", "value": "3.12"}, {"name": "python", "value": evidence.PYTHON_NOT_KNOWN}, {"name": "python", "value": "quillon's\n3.12"}, {"name": "python", "value": "3"},
                                          {"name": "thinking", "value": "low"}, {"name": "hours", "value": 2.5}]}, "index": {"read_before": ["By hand: the benchmark tools' Python (quillon's\n3.12)", "3 of 30 answered"]}}
        self.assertEqual(index_job.without_local_folders(report, [], ("quillon",)), {
            "setup": {"overrides": [{"name": "python", "value": "3.12"}, {"name": "python", "value": evidence.PYTHON_NOT_KNOWN}, {"name": "python", "value": evidence.PYTHON_NOT_KNOWN}, {"name": "python", "value": evidence.PYTHON_NOT_KNOWN},
                                    {"name": "thinking", "value": "low"}, {"name": "hours", "value": 2.5}]}, "index": {"read_before": ["By hand: the benchmark tools' Python (%s)" % GONE, "3 of 30 answered"]}})

    def test_a_folder_made_under_one_account_is_sent_from_another_without_the_firsts_names(self):
        """Whoever sends a folder knows the names of this machine and its user, and not those of the machine that made it. So neither place is read for a name:
        why a measurement was not made is one of the measurement's own sentences or the fixed one, and a Python's version is a version or not known."""
        said, banner = "%s could not measure on %s" % (USER, MACHINE), "Interpreter of %s on %s\n3.12" % (USER, MACHINE)
        self.machine = MACHINE
        with mock.patch.dict(os.environ, {"USER": USER, "LOGNAME": USER}), mock.patch.object(index.at_once_measured, "burst", side_effect=lane.HarnessError(said)), self.probing("3.12\n"):
            code, text = self.run("elsewhere", "--python", sys.executable)
            self.assertEqual(code, 0, text)
        self.machine = ORDINARY[1]  # and now the machine and the user of every other test, who are called otherwise
        folder = self.root / "elsewhere"
        record = json.loads((folder / "index-run.json").read_text())
        for one in record["setup"]["overrides"]:  # as an earlier version kept what the probe printed
            one.update(value=banner if one["name"] == "python" else one["value"])
        (folder / "index-run.json").write_text(json.dumps(record))
        (folder / "index-report.json").unlink()
        before = {str(path.relative_to(folder)): path.read_bytes() for path in sorted(folder.rglob("*")) if path.is_file()}
        body, given = self.deliver(folder)
        self.assertFalse({USER, MACHINE} & {name for name in given["users"] if name})  # the sender is somebody else
        there = [one for _, _, one in strings(given["report"]) if USER in one]
        self.assertEqual((set(there), len(there) > 1), ({said, banner}, True))
        self.assertEqual(({one for at, _, one in strings(body["report"]) if at[-3:] == index_job._MEASUREMENT_REASON}, self.pythons(body["report"])), ({FAILED}, [evidence.PYTHON_NOT_KNOWN]))
        for private in NEVER:
            self.assertNotIn(private, json.dumps(body))
        self.assertEqual(body["report_sha256"], lane._digest(body["report"]))
        self.assertEqual({str(path.relative_to(folder)): path.read_bytes() for path in sorted(folder.rglob("*")) if path.is_file()}, before)
        # The same from a worker that takes up a job in a folder that another account began.
        def seed(report):
            report = copy.deepcopy(report)
            for row in report["components"]:
                row["at_once_chosen"] = {**(row.get("at_once_chosen") or {}), "measurement": {"not_measured": said}}
            report["setup"]["overrides"] = [*report["setup"]["overrides"], {"name": "python", "value": banner}]
            return report
        self.seed = seed
        body, given = self.worked()
        self.seed = None
        self.assertEqual(({one for at, _, one in strings(body["report"]) if at[-3:] == index_job._MEASUREMENT_REASON}, self.pythons(body["report"])), ({FAILED}, [evidence.PYTHON_NOT_KNOWN]))
        for private in NEVER:
            self.assertNotIn(private, json.dumps(body))

    def test_an_older_folder_is_checked_when_it_is_sent_and_stays_as_it_is(self):
        """`deliver` builds the report again from the folder's records and sends it through the filter of now, whichever version of Runner wrote the folder. Here
        one as an earlier version left it, with all three in its records: a reason that looks like a number, why a measurement was not made, and a Python's line."""
        user = "12345"
        folder = self.by_hand("levels")
        record = json.loads((folder / "index-run.json").read_text())
        setup = record["setup"]
        for key in [key for key, usual in index.USUAL.items() if key in setup and setup[key] == usual]:  # an earlier version did not write what was the usual
            del setup[key]
        del setup["model"]["source"]
        del setup["panels"]["mmlu_pro"]
        setup["left_out"] = {"mmlu_pro": "12345.67"}
        setup["overrides"] = [*setup["overrides"], {"name": "python", "value": "interpreter of 12345\n3.12"}]
        for note in record["notes"].values():
            note["at_once_chosen"] = {key: value for key, value in note["at_once_chosen"].items() if key not in ("measured_at", "measured_by")}
            note["at_once_chosen"]["measurement"] = {"not_measured": "12345 could not measure"}
        (folder / "index-run.json").write_text(json.dumps(record))
        (folder / "index-report.json").unlink()  # and no report of now beside it
        before = {str(path.relative_to(folder)): path.read_bytes() for path in sorted(folder.rglob("*")) if path.is_file()}
        with mock.patch.dict(os.environ, {"USER": user, "LOGNAME": user}):
            body, given = self.deliver(folder)
        held = [one for _, _, one in strings(given["report"]) if user in one]
        self.assertGreaterEqual(len(held), 6, held)  # the three, and Runner's sentences that quote the reason
        self.assertLessEqual({"12345.67", "12345 could not measure", "interpreter of 12345\n3.12"}, set(held))
        self.assertEqual([one for _, _, one in strings(body["report"]) if user in one], [])
        report = body["report"]
        self.assertEqual((report["setup"]["left_out"], self.pythons(report), {one for at, _, one in strings(report) if at[-3:] == index_job._MEASUREMENT_REASON}),
                         ({"mmlu_pro": GONE}, [evidence.PYTHON_NOT_KNOWN], {FAILED}))
        self.assertEqual(body["report_sha256"], lane._digest(report))
        self.assertEqual({str(path.relative_to(folder)): path.read_bytes() for path in sorted(folder.rglob("*")) if path.is_file()}, before)


if __name__ == "__main__":
    unittest.main()
