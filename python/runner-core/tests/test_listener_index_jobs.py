"""`infergrade start`: one process takes ordinary jobs and capability index jobs, one at a time.

The real listener loop, the real worker code and the real index run, with a stand-in Hub, lane and machine. Nothing is fetched and no model runs.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import io
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

from infergrade import admission, capability_index_job as index_job, cleanup_hold, cli, experimental_jobs as jobs, llama_cpp_builds, public_harness as lane, transport
from infergrade.worker import hold, index_queue, listener
from test_capability_index_job import RealRunHere, index
from test_experimental_jobs import FakeHub
from candidate_16_is_current import setUpModule, tearDownModule  # noqa: F401 - as the module that the stand-ins are from

API, TOKEN = "http://127.0.0.1:1", "made-up-token"


class Killed(BaseException):
    """As a kill would end the process: nothing after it runs."""


class OneIdentity(unittest.TestCase):
    """`start` settles one Hub, machine and token before it starts any program, and keeps the tokens from all of them."""

    PAIRED = {"api_url": "https://hub.invalid", "access_token": "the-pairings-token", "runner_id": "runner_paired"}
    TOKENS = ("INFERGRADE_RUN_TOKEN", "INFERGRADE_HUB_TOKEN", "INFERGRADE_API_TOKEN")

    def start(self, *words, saved=PAIRED, command="start", **environment):
        """(what the setup saw of the tokens, the loop's arguments), or the words of a refusal."""
        seen, loop = [], mock.Mock(return_value={})
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"INFERGRADE_CONFIG_DIR": folder}), contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(cli, "run_worker_loop", loop), mock.patch.object(cli, "prepare_native_listener_runtime", lambda **_: seen.append([name for name in self.TOKENS if name in os.environ])):
            for name in self.TOKENS:
                os.environ.pop(name, None)
            os.environ.update(environment)
            if saved:
                (Path(folder) / "runner_profile.json").write_text(json.dumps(saved))
            try:
                cli.main([command, "--execution-mode", "local_native", *words])
            except SystemExit as refused:
                self.assertEqual((seen, loop.call_count), ([], 0))  # refused before anything was prepared
                return str(refused)
        return seen, loop.call_args.kwargs

    def same(self, found, url, token, worker_id):
        seen, given = found
        self.assertEqual(seen, [[]])  # what the setup starts finds no token
        self.assertEqual((given["api_url"], given["api_token"], given["worker_id"], given["run_token"]), (url, token, worker_id, None))
        self.assertEqual((given["index_jobs"].queue.api_url, given["index_jobs"].queue.api_token), (url, token))

    def test_both_queues_get_the_one_pairing(self):
        self.same(self.start(), "https://hub.invalid", "the-pairings-token", "runner_paired")
        self.same(self.start("--api-token", "given"), "https://hub.invalid", "given", "runner_paired")
        self.same(self.start("--worker-id", "w", INFERGRADE_HUB_TOKEN="the-apps", INFERGRADE_API_TOKEN="older"), "https://hub.invalid", "the-apps", "w")
        self.same(self.start("--api-token", "given", INFERGRADE_HUB_TOKEN="the-apps"), "https://hub.invalid", "given", "runner_paired")

    def test_a_token_for_one_run_is_refused_before_anything_starts(self):
        for words, environment in (((), {}), (("--api-token", "given"), {}), ((), {"INFERGRADE_HUB_TOKEN": "the-apps"})):
            with self.subTest(words=words, environment=environment):
                said = self.start(*words, INFERGRADE_RUN_TOKEN="a-run", **environment)
                self.assertIn("INFERGRADE_RUN_TOKEN is set", said)
                self.assertNotIn("a-run ", said)
        self.same(self.start(INFERGRADE_RUN_TOKEN="the-pairings-token"), "https://hub.invalid", "the-pairings-token", "runner_paired")

    def test_another_hub_gets_neither_the_saved_token_nor_the_saved_id(self):
        self.assertIn("sent nowhere else", self.start("--api-url", "https://other.invalid"))
        self.same(self.start("--api-url", "https://other.invalid", "--api-token", "for-the-other"), "https://other.invalid", "for-the-other", None)
        self.same(self.start("--api-url", "https://other.invalid", "--api-token", "for-the-other", "--worker-id", "w"), "https://other.invalid", "for-the-other", "w")

    def test_every_way_to_start_settles_it_the_same(self):
        for words in (("--no-capability-index",), ("--no-capability-index", "--state", "/no/such/folder"), ("--simulate",)):  # the second is what the app says while a drive is away
            with self.subTest(words):
                seen, given = self.start(*words, "--worker-id", "w", INFERGRADE_HUB_TOKEN="the-apps")
                self.assertEqual((seen, given["api_token"], given["worker_id"], given["run_token"], "index_jobs" in given), ([] if "--simulate" in words else [[]], "the-apps", "w", None, False))
                self.assertIn("INFERGRADE_RUN_TOKEN is set", self.start(*words, "--worker-id", "w", INFERGRADE_HUB_TOKEN="the-apps", INFERGRADE_RUN_TOKEN="a-run"))
                self.assertIn("sent nowhere else", self.start(*words, "--api-url", "https://other.invalid"))
        self.assertIn("INFERGRADE_RUN_TOKEN is set", self.start("--autopilot", INFERGRADE_RUN_TOKEN="a-run"))

    def test_pairing_that_goes_on_to_listen_settles_it_before_the_machine_is_looked_at(self):
        seen, main = [], cli.main
        with mock.patch.dict(os.environ, {"INFERGRADE_HUB_TOKEN": "of-another", "INFERGRADE_PAIR_CODE": "IGRP-TEST"}), contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(cli, "capture_environment", lambda _mode: seen.append([name for name in self.TOKENS if name in os.environ]) or {}), \
                mock.patch.object(cli, "redeem_runner_pairing", side_effect=cli.InsecureApiUrlError("as far as this test goes")) as redeem:
            for name in ("INFERGRADE_RUN_TOKEN", "INFERGRADE_API_TOKEN"):
                os.environ.pop(name, None)
            with self.assertRaises(SystemExit):
                main(["pair", "--start", "--api-url", "https://hub.invalid"])
            self.assertEqual((seen, redeem.call_count), ([[]], 1))
            os.environ["INFERGRADE_RUN_TOKEN"] = "a-run"
            with self.assertRaisesRegex(SystemExit, "INFERGRADE_RUN_TOKEN is set"):
                main(["pair", "--start", "--api-url", "https://hub.invalid"])
            self.assertEqual((len(seen), redeem.call_count), (1, 1))  # before the code is used

    def test_the_lower_level_loop_settles_it_too_and_a_rented_machine_keeps_the_token_of_its_run(self):
        self.assertIn("INFERGRADE_RUN_TOKEN is set", self.start(command="worker", INFERGRADE_RUN_TOKEN="a-run"))
        _seen, given = self.start(command="worker", INFERGRADE_HUB_TOKEN="the-apps")
        self.assertEqual((given["api_token"], given["worker_id"], given["hold"].on()), ("the-apps", "runner_paired", False))
        loop = mock.Mock(return_value={})
        with mock.patch.object(cli, "run_worker_loop", loop), mock.patch.dict(os.environ, {"INFERGRADE_RUN_TOKEN": "a-run"}), contextlib.redirect_stdout(io.StringIO()):
            cli.main(["worker", "--execution-mode", "cloud_container", "--api-url", "https://hub.invalid"])
            self.assertEqual((os.environ["INFERGRADE_RUN_TOKEN"], "hold" in loop.call_args.kwargs), ("a-run", False))


class ListenerTests(RealRunHere):
    def setUp(self):
        super().setUp()
        self.files = self.work / "files"
        model = self.linked()
        (self.files / model["url"].rsplit("/", 1)[1]).write_bytes(b"GGUF, a file that a job names")  # already here, so nothing is fetched
        self.hub = FakeHub(self.by_model(model, index.INDEX))
        self.ordinary, self.order, self.told, self.sleeps, self.most_sleeps = [], [], [], 0, 3
        os.environ["INFERGRADE_CONFIG_DIR"] = str(self.work / "config")
        self.addCleanup(os.environ.pop, "INFERGRADE_CONFIG_DIR", None)
        for target, name, value in (
                (listener, "collect_runner_diagnostics", lambda modes: {}), (listener, "load_runner_profile", lambda: {}), (transport, "register_runner", mock.Mock()),
                (transport, "heartbeat_runner", self.heartbeat), (transport, "claim_run_job", self.claim), (listener, "execute_run_job", self.execute),
                (listener, "time", SimpleNamespace(sleep=self.sleep)), (listener.one_benchmark, "obstacle", lambda: None),
                (index_queue, "IDLE_SECONDS", 0.0), (index_queue, "WAIT_SECONDS", 0.0)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def heartbeat(self, api_url, status=None, metadata=None, **_more):
        self.told.append((status, (metadata or {}).get("message")))

    def claim(self, api_url, **_more):
        self.order.append("ordinary asked")
        return {"run": self.ordinary.pop(0)} if self.ordinary else {"run": None}

    def execute(self, run_job=None, **_more):
        self.order.append("ordinary ran")
        self.assertEqual(self.hub.status == "claimed", False)  # never beside an index job
        return {"claimed": True, "completed": True}

    def sleep(self, _seconds):
        self.sleeps += 1
        if self.sleeps >= self.most_sleeps:
            raise KeyboardInterrupt

    def index_jobs(self):
        made = index_queue.IndexJobs(API, TOKEN, self.work / "state", self.files, self.said.append)

        def call(path, payload):
            self.order.append("index " + path.rsplit("/", 1)[1])
            return self.hub.call(path, payload)
        made.queue.call = call
        return made

    def listen(self, index_jobs=None, **more):
        """The loop until it has slept `most_sleeps` times, or its summary. "stopped" where Ctrl-C or the end of the test ended it."""
        self.sleeps = 0
        try:
            return listener.run_worker_loop(API, "local_native", worker_id="w", api_token=TOKEN, emit_progress=self.said.append, **({"index_jobs": index_jobs} if index_jobs else {}), **more)
        except KeyboardInterrupt:
            return "stopped"

    def steps(self):
        return [step for step in self.order if step != "index heartbeat"]

    def test_one_process_takes_one_job_of_each_kind_in_turn(self):
        self.ordinary = [{"run_id": "run_1"}, {"run_id": "run_2"}]
        self.during = lambda component: self.order.append("index asks")
        found = self.listen(self.index_jobs(), max_jobs=3)
        self.assertEqual(found, {"worker_id": "w", "processed_jobs": 3, "completed_jobs": 3, "failed_jobs": 0}, self.said)
        steps = [step for at, step in enumerate(self.steps()) if step != "index asks" or self.steps()[at - 1] != "index asks"]
        self.assertEqual(steps, ["ordinary asked", "ordinary ran", "index claim", "index asks", "index result", "ordinary asked", "ordinary ran"])
        self.assertEqual((self.hub.status, len(self.asked) > 0), ("completed", True))
        self.assertEqual(self.said.count(index_job.WORKER_NOTICE), 1)
        self.assertLess(self.said.index(index_job.WORKER_NOTICE), next(at for at, line in enumerate(self.said) if line.startswith("job job-")))
        self.assertTrue(self.hub.offer["capability_index"]["options"]["model_fetch"])
        self.assertEqual((self.hub.offer["types"], self.hub.offer["setups"]), ([index_job.JOB_TYPE], []))

    def test_an_index_job_is_taken_while_the_ordinary_queue_is_empty_and_the_hub_hears_that_the_machine_is_busy(self):
        heard = threading.Event()

        def heartbeat(api_url, status=None, metadata=None, **_more):
            self.told.append((status, (metadata or {}).get("message")))
            if status == "busy":
                heard.set()
        self.during = lambda component: heard.wait(10)
        with mock.patch.object(transport, "heartbeat_runner", heartbeat):
            self.assertEqual(self.listen(self.index_jobs(), max_jobs=1)["completed_jobs"], 1)
            self.assertIn(("busy", index_queue.WORKING), self.told)
            before = len(self.told)
            time.sleep(0)
        self.assertEqual(len(self.told), before)
        self.assertFalse([one for one in threading.enumerate() if "tell" in str(getattr(one, "_target", ""))])

    def test_no_capability_index_leaves_ordinary_jobs_alone(self):
        self.ordinary = [{"run_id": "run_1"}]
        self.assertEqual(self.listen(), "stopped")
        plain = (list(self.order), list(self.told), list(self.said))
        self.assertEqual(plain[0], ["ordinary asked", "ordinary ran", "ordinary asked", "ordinary asked", "ordinary asked"])
        self.assertEqual((self.hub.calls, (self.work / "state").exists()), ([], False))
        self.assertFalse([line for line in self.said if "index" in line.lower()])
        # The command hands the loop what it did before there were index jobs, and does not even load the other side.
        loop, prepared = mock.Mock(return_value={}), mock.patch.object(cli, "prepare_native_listener_runtime")
        environment = {"INFERGRADE_HUB_TOKEN": TOKEN}
        with mock.patch.object(cli, "run_worker_loop", loop), prepared, mock.patch.dict(os.environ, environment), mock.patch.dict(sys.modules, {"infergrade.worker.index_queue": None}), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["start", "--api-url", API, "--execution-mode", "local_native", "--worker-id", "w", "--no-capability-index"]), 0)
            self.assertNotIn("INFERGRADE_HUB_TOKEN", os.environ)
        self.assertEqual(loop.call_args.kwargs["api_token"], TOKEN)
        self.assertFalse(loop.call_args.kwargs["hold"].on())
        self.assertEqual(set(loop.call_args.kwargs), {"hold", "api_url", "execution_mode", "worker_id", "hostname", "api_token", "run_token", "simulate", "poll_interval_seconds", "max_jobs", "emit_progress"})

    def test_the_command_gives_the_loop_the_folders_and_keeps_tokens_from_the_programs_it_starts(self):
        loop = mock.Mock(return_value={})
        with mock.patch.object(cli, "run_worker_loop", loop), mock.patch.object(cli, "prepare_native_listener_runtime"), contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.dict(os.environ, {"INFERGRADE_HUB_TOKEN": TOKEN, "INFERGRADE_API_TOKEN": "another"}):
            line = ["start", "--api-url", API, "--execution-mode", "local_native", "--worker-id", "w"]
            cli.main([*line, "--files", str(self.files), "--state", str(self.work / "mine")])
            self.assertFalse({"INFERGRADE_HUB_TOKEN", "INFERGRADE_API_TOKEN", "INFERGRADE_RUN_TOKEN"} & set(os.environ))
        made = loop.call_args.kwargs["index_jobs"]
        self.assertEqual((made.state, made.machine, made.queue.api_url, made.queue.api_token, loop.call_args.kwargs["api_token"]),
                         (self.work / "mine", index_job.Machine(self.files, True), API, TOKEN, TOKEN))
        self.assertIsNone(loop.call_args.kwargs["run_token"])

    def test_plain_start_takes_both_kinds_into_folders_of_runners_own(self):
        loop, folders = mock.Mock(return_value={}), (Path.home() / ".cache/infergrade/capability-index", Path.home() / ".infergrade/experimental-jobs")
        line = ["start", "--api-url", API, "--execution-mode", "local_native", "--worker-id", "w"]
        with mock.patch.object(cli, "run_worker_loop", loop), mock.patch.object(cli, "prepare_native_listener_runtime"), contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.dict(os.environ, {"INFERGRADE_HUB_TOKEN": TOKEN}):
            cli.main(line)
            made = loop.call_args.kwargs["index_jobs"]
            self.assertEqual((made.machine.files, made.state, made.machine.own_files), (folders[0].resolve(), folders[1], True))
            cli.main([*line, "--capability-index"])  # what already passes it goes on
            self.assertEqual(loop.call_args.kwargs["index_jobs"].machine, made.machine)
            self.assertFalse(folders[0].exists())  # nothing is made before a job can be taken
            cli.main([*line, "--simulate"])
            self.assertNotIn("index_jobs", loop.call_args.kwargs)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli.main([*line, "--capability-index", "--no-capability-index"])
        for option, name in (("--once", "run_worker_once"), ("--autopilot", "run_agent_work_loop")):  # as before: neither looks at the index queue
            with self.subTest(option), mock.patch.object(cli, name, return_value={}) as once, mock.patch.object(cli, "prepare_native_listener_runtime"), contextlib.redirect_stdout(io.StringIO()), \
                    mock.patch.dict(sys.modules, {"infergrade.worker.index_queue": None}):
                cli.main([*line, option])
                self.assertNotIn("index_jobs", once.call_args.kwargs)

    def test_the_notice_comes_once_at_the_start_and_before_an_ordinary_job(self):
        self.ordinary, made = [{"run_id": "run_1"}], self.index_jobs()
        with mock.patch.object(listener, "execute_run_job", lambda **_: self.said.append("ordinary ran") or {"claimed": True, "completed": True}):
            self.listen(made)
        for line in (index_job.WORKER_NOTICE, index_queue.NOTICE, "models and servers that it fetches are kept in %s" % self.files):
            self.assertEqual(self.said.count(line), 1)
            self.assertLess(self.said.index(line), self.said.index("ordinary ran"))

    def test_a_folder_that_went_away_holds_index_jobs_and_nothing_is_made_in_its_place(self):
        made, away = self.index_jobs(), self.work / "taken out"
        self.assertFalse(made._folder_is_away())
        self.files.rename(away)
        self.ordinary = [{"run_id": "run_1"}]
        self.assertEqual(self.listen(made), "stopped")
        self.assertEqual((self.order.count("ordinary ran"), self.hub.calls, self.files.exists()), (1, [], False))
        words = "no capability index jobs are taken: the folder for models is not there, or its drive is not connected: %s" % self.files
        self.assertEqual(self.said.count(words), 1)
        # An empty folder of its name that is left on another disk is not it.
        self.files.mkdir()
        with mock.patch.object(made, "disk", -1):
            self.assertEqual(self.listen(made), "stopped")
        self.assertEqual((self.hub.calls, list(self.files.iterdir()), self.said.count(words)), ([], [], 1))
        self.files.rmdir()
        away.rename(self.files)
        self.assertEqual(self.listen(made, max_jobs=1)["completed_jobs"], 1)
        self.assertIn(index_queue.TAKEN_AGAIN, self.said)

    def test_a_folder_that_cannot_be_made_costs_the_index_jobs_and_not_the_listener(self):
        self.files, self.ordinary = self.work / "a file" / "models", [{"run_id": "run_1"}]
        (self.work / "a file").write_text("no folder")
        made = self.index_jobs()
        made.machine = made.machine._replace(own_files=True)
        self.assertEqual(self.listen(made), "stopped")
        self.assertEqual((self.order.count("ordinary ran"), self.hub.calls), (1, []))
        self.assertTrue([line for line in self.said if line.startswith(index_queue.NONE_TAKEN + "the folder for models is not there")])

    def test_a_killed_index_job_goes_on_from_the_same_folder_before_anything_new(self):
        def kill(component):
            raise Killed
        self.during = kill
        with self.assertRaises(Killed):
            self.listen(self.index_jobs())
        self.assertEqual((self.hub.status, (self.work / "state/claim.json").is_file()), ("claimed", True))
        self.during, self.ordinary, begun = lambda component: None, [{"run_id": "run_1"}], self.hub.claim_id
        del self.order[:]
        found = self.listen(self.index_jobs(), max_jobs=2)
        self.assertEqual((found["completed_jobs"], self.hub.status, self.hub.claim_id), (2, "completed", begun), self.said)
        self.assertEqual(self.steps(), ["index claim", "index result", "ordinary asked", "ordinary ran"])

    def test_a_finished_result_is_kept_and_sent_when_the_hub_can_be_reached_again(self):
        act, away = self.hub.act, [True]

        def lost(action, claim, payload):
            if action == "result" and away[0]:
                raise jobs.Unreachable("the Hub cannot be reached")
            return act(action, claim, payload)
        self.hub.act, self.most_sleeps = lost, 1
        self.assertEqual(self.listen(self.index_jobs()), "stopped")
        self.assertEqual((self.hub.status, len(self.asked) > 0), ("claimed", True))
        away[0], asked = False, len(self.asked)
        self.assertEqual(self.listen(self.index_jobs(), max_jobs=1)["completed_jobs"], 1)
        self.assertEqual((self.hub.status, len(self.asked)), ("completed", asked))  # sent, and nothing asked twice

    def test_a_queue_that_refuses_this_machine_is_said_once_and_ordinary_jobs_go_on(self):
        for status, words in ((401, "does not give them to this account or machine (HTTP 401)"), (403, "does not give them to this account or machine (HTTP 403)"), (404, "this Hub does not have them (HTTP 404)")):
            with self.subTest(status):
                self.ordinary, self.most_sleeps = [{"run_id": "run_%d" % at} for at in range(3)], 4
                del self.order[:], self.said[:]
                made = self.index_jobs()
                made.queue.call = lambda path, payload: self.order.append("index asked") or (status, {})
                self.assertEqual(self.listen(made), "stopped")
                self.assertEqual((self.order.count("ordinary ran"), self.order.count("index asked")), (3, 1))
                self.assertEqual(len([line for line in self.said if words in line]), 1, self.said)
                self.assertFalse((self.work / "state/claim.json").exists())
                made.next_look = 0.0  # half an hour later it is asked again, and says nothing new
                self.listen(made)
                self.assertEqual((self.order.count("index asked"), len([line for line in self.said if words in line])), (2, 1))

    def test_a_token_that_the_index_queue_calls_invalid_does_not_end_the_listener(self):
        made = self.index_jobs()
        made.queue.call = mock.Mock(side_effect=transport.RunnerTokenInvalidError("gone"))
        self.ordinary = [{"run_id": "run_1"}]
        self.assertEqual(self.listen(made), "stopped")
        self.assertEqual((made.queue.call.call_count, self.order.count("ordinary ran")), (1, 1))

    def test_a_refusal_during_a_job_ends_the_job_and_not_the_listener(self):
        act = self.hub.act

        def refuse(action, claim, payload):
            return (403, {}) if action == "heartbeat" else act(action, claim, payload)
        self.hub.act, self.during = refuse, lambda component: time.monotonic() and threading.Event().wait(0.3)
        self.assertEqual(self.listen(self.index_jobs()), "stopped")
        self.assertGreater(self.order.count("ordinary asked"), 1)
        self.assertIn("no capability index jobs are taken: the Hub does not give them to this account or machine (HTTP 403). Ordinary jobs go on", self.said)

    def test_a_fault_on_the_index_side_is_said_and_ends_nothing(self):
        with mock.patch.object(jobs, "work_once", side_effect=RuntimeError("another experimental worker uses this folder")):
            self.ordinary = [{"run_id": "run_1"}]
            self.assertEqual(self.listen(self.index_jobs()), "stopped")
        self.assertEqual((self.order.count("ordinary ran"), self.said.count("capability index jobs: another experimental worker uses this folder")), (1, 1))

    def test_a_pause_holds_jobs_of_both_kinds(self):
        admission.set_admission_paused(True)
        self.ordinary = [{"run_id": "run_1"}]
        self.assertEqual(self.listen(self.index_jobs()), "stopped")
        self.assertEqual((self.order, self.asked, self.hub.status), ([], [], "queued"))
        admission.set_admission_paused(False)
        self.assertEqual(self.listen(self.index_jobs(), max_jobs=2)["completed_jobs"], 2)

    def test_a_pause_that_comes_just_before_the_claim_holds_it(self):
        ready = jobs.ready_now
        with mock.patch.object(jobs, "ready_now", side_effect=lambda setups: admission.set_admission_paused(True) and ready(setups)):
            self.assertEqual(self.listen(self.index_jobs()), "stopped")
        self.assertEqual((self.hub.calls, (self.work / "state/claim.json").exists()), ([], False))

    def test_while_paused_a_killed_job_is_not_continued_and_a_finished_one_is_still_told(self):
        def kill(component):
            raise Killed
        self.during = kill
        with self.assertRaises(Killed):
            self.listen(self.index_jobs())
        self.during, asked = lambda component: None, len(self.asked)
        admission.set_admission_paused(True)
        self.assertEqual(self.listen(self.index_jobs()), "stopped")
        self.assertEqual((self.hub.status, len(self.asked), self.hub.offer["ready"], self.hub.offer["capability_index"]["options"]["ready"]), ("claimed", asked, [], False))
        (self.folder / "result.json").write_text(json.dumps({"version": "made up"}))
        self.assertEqual(self.listen(self.index_jobs(), max_jobs=1)["completed_jobs"], 1)
        self.assertEqual((self.hub.status, len(self.asked)), ("completed", asked))

    def test_a_program_that_may_still_run_holds_jobs_of_both_kinds_until_a_person_has_looked(self):
        def left(component):
            raise lane.CleanupUnconfirmed("the program of problem a left 1 process(es) running: PID 54321", [54321])
        self.during, self.ordinary = left, [{"run_id": "run_%d" % at} for at in range(3)]
        made = self.index_jobs()
        self.assertEqual(self.listen(made), "stopped")
        self.assertEqual((self.hub.status, self.order.count("ordinary ran")), ("failed", 1))  # the one before it
        self.assertEqual(self.told[-1], ("listening", "No new job from the Hub is started: %s." % cleanup_hold.REASON))
        self.assertNotIn("54321", json.dumps(self.told))
        self.assertTrue([line for line in self.said if "--clear-hold" in line])
        self.assertEqual(self.listen(self.index_jobs()), "stopped")  # also after a restart
        self.assertEqual(self.order.count("ordinary ran"), 1)
        made = self.index_jobs()
        self.listen(made)
        self.person_has_looked()
        self.assertNotIn(hold.ENDED, self.said)
        self.assertEqual(self.listen(made, max_jobs=2)["completed_jobs"], 2)  # the ordinary ones: the index job had failed
        self.assertEqual(self.said.count(hold.ENDED), 1)

    def person_has_looked(self):
        folders = self.work / "state", lane.default_cache()
        cleanup_hold.clear(*folders, cleanup_hold.look(*folders).name)

    def leaves_a_program(self):
        def left(component):
            raise lane.CleanupUnconfirmed("the program of problem a left 1 process(es) running: PID 54321", [54321])
        self.during, self.ordinary = left, [{"run_id": "run_%d" % at} for at in range(4)]

    def test_a_hold_that_no_disk_takes_still_holds_both_queues_until_it_is_written_and_a_person_has_looked(self):
        self.leaves_a_program()
        with mock.patch.object(cleanup_hold, "write_json_atomic", side_effect=OSError(28, "full")), mock.patch.object(jobs, "write_json_atomic", side_effect=lambda path, *given, **named: (
                (_ for _ in ()).throw(OSError(28, "full")) if str(path).endswith("failed.json") else lane.write_json_atomic(path, *given, **named))):
            made = self.index_jobs()
            self.assertEqual(self.listen(made), "stopped")
            self.assertEqual((self.hub.status, self.order.count("ordinary ran"), self.sleeps), ("failed", 1, 3))  # the one before it
            self.assertFalse(cleanup_hold.present(self.work / "state", lane.default_cache()))
            asked = self.order.count("index claim")
            self.assertEqual(self.listen(made), "stopped")
            self.assertEqual((self.order.count("ordinary ran"), self.order.count("index claim")), (1, asked))
            self.assertEqual(jobs.clear_hold(self.work / "state", lane.default_cache()), 0)  # there is nothing that a person could end yet
            self.assertEqual(self.listen(made), "stopped")
            self.assertEqual(self.order.count("ordinary ran"), 1)
        self.assertTrue([line for line in self.said if "could not be written down" in line and "PID 54321" in line])
        self.assertEqual(self.listen(made), "stopped")  # there is room again: now it is written, and still holds
        self.assertEqual((self.order.count("ordinary ran"), cleanup_hold.present(self.work / "state", lane.default_cache()), made.queue.left), (1, True, None))
        self.person_has_looked()
        self.assertEqual(self.listen(made, max_jobs=2)["completed_jobs"], 2)

    def test_one_of_the_two_files_is_enough_and_losing_either_one_is_not(self):
        for gone in (self.work / "state", lane.default_cache()):
            with self.subTest(gone=gone.name):
                self.hub.status, self.order[:] = "queued", []
                self.leaves_a_program()
                keep = cleanup_hold._files
                with mock.patch.object(cleanup_hold, "write_json_atomic", side_effect=lambda path, *given, **named: (
                        (_ for _ in ()).throw(OSError(28, "full")) if str(path).startswith(str(gone.resolve())) else lane.write_json_atomic(path, *given, **named))):
                    made = self.index_jobs()
                    self.assertEqual(self.listen(made), "stopped")
                self.assertEqual(sum(path.exists() for path in keep(self.work / "state", lane.default_cache())), 1)
                self.assertEqual(self.listen(self.index_jobs()), "stopped")  # also after a restart
                self.assertEqual(self.order.count("ordinary ran"), 1)
                self.person_has_looked()
                self.hub.claim_id = None
                for path in (self.work / "state").glob("job-*"):
                    path.rename(self.work / ("done-%s" % gone.name))

    def test_what_fails_while_the_job_is_settled_ends_no_hold(self):
        for fault in (OSError(28, "full"), jobs.Unreachable("the answer was lost")):
            with self.subTest(fault=type(fault).__name__):
                self.leaves_a_program()
                made, call = self.index_jobs(), None
                call = made.queue.call

                def lost(path, payload, call=call, fault=fault):
                    answer = call(path, payload)
                    if path.endswith("/fail"):  # the Hub has it, and its answer does not arrive
                        raise fault
                    return answer
                made.queue.call = lost
                self.assertEqual(self.listen(made), "stopped")
                self.assertEqual((self.hub.status, self.order.count("ordinary ran"), (self.work / "state/claim.json").exists()), ("failed", 1, True), self.said)
                made.queue.call = call
                self.assertEqual(self.listen(made), "stopped")
                self.assertEqual((self.order.count("ordinary ran"), (self.work / "state/claim.json").exists()), (1, False))  # told again, and held
                self.person_has_looked()
                self.hub.status, self.hub.claim_id = "queued", None
                del self.order[:]
                for path in (self.work / "state").glob("job-*"):
                    path.rename(self.work / ("done-%s" % type(fault).__name__))

    def test_an_ending_that_fails_in_the_run_around_it_is_still_known(self):
        self.leaves_a_program()
        kept = jobs._kept_alive

        @contextlib.contextmanager
        def breaks(*given, **named):
            try:
                with kept(*given, **named):
                    yield
            finally:
                raise BrokenPipeError("nobody reads this any more")
        with mock.patch.object(jobs, "_kept_alive", breaks):
            self.assertEqual(self.listen(self.index_jobs()), "stopped")
        self.assertEqual((self.order.count("ordinary ran"), cleanup_hold.present(self.work / "state", lane.default_cache())), (1, True))

    def test_a_restart_that_finds_only_the_jobs_own_note_holds_again(self):
        self.leaves_a_program()
        with mock.patch.object(jobs.Queue, "settle", return_value=False):
            self.listen(self.index_jobs())
        for path in cleanup_hold._files(self.work / "state", lane.default_cache()):
            path.unlink()  # as if neither had been written
        self.hub.status = "claimed"
        self.assertEqual(self.listen(self.index_jobs()), "stopped")
        self.assertEqual((self.order.count("ordinary ran"), cleanup_hold.present(self.work / "state", lane.default_cache())), (1, True))

    def test_a_hold_is_seen_and_said_without_index_jobs_and_without_the_folder_for_models(self):
        self.addCleanup(self.person_has_looked)
        for state, cache in ((self.work / "state", self.work / "elsewhere"), (self.work / "elsewhere", lane.default_cache())):  # only in one of the two places
            cleanup_hold.write(state, cache, "job-00000009", "9" * 32, "left", [54321])
            for path in cleanup_hold._files(self.work / "elsewhere", self.work / "elsewhere"):
                path.unlink()
            for index_too in (True, False):
                with self.subTest(state=state.name, index_too=index_too):
                    self.ordinary = [{"run_id": "run_1"}]
                    del self.said[:], self.order[:]
                    more = {}
                    if index_too:
                        self.files.rename(self.work / "taken out")
                    else:
                        more["hold"] = hold.Hold(self.work / "state", self.said.append)
                    self.assertEqual(self.listen(self.index_jobs() if index_too else None, **more), "stopped")
                    self.assertEqual((self.order, len([line for line in self.said if "Check and end PID 54321 first" in line])), ([], 1), self.said)
                    if index_too:
                        self.assertFalse(self.files.exists())
                        (self.work / "taken out").rename(self.files)
            self.person_has_looked()
        self.assertEqual(self.listen(None, max_jobs=1, hold=hold.Hold(self.work / "state", self.said.append))["completed_jobs"], 1)  # none, and ordinary jobs go on

    def test_a_folder_that_a_person_chose_is_never_made(self):
        self.files.rename(self.work / "moved")
        self.ordinary = [{"run_id": "run_1"}]
        self.assertEqual(self.listen(self.index_jobs()), "stopped")
        self.assertEqual((self.files.exists(), self.order.count("ordinary ran"), self.hub.calls), (False, 1, []))
        own = self.index_jobs()
        own.machine = own.machine._replace(own_files=True)
        self.assertFalse(own._folder_is_away())

    def test_a_folder_that_goes_during_an_index_job_gives_it_back_and_ordinary_jobs_go_on(self):
        self.ordinary = [{"run_id": "run_%d" % at} for at in range(3)]

        def prepare(panels, say, cache=None, python=None):
            self.files.rename(self.work / "taken out")
            return {}
        with mock.patch.object(index, "prepare", prepare):
            self.assertEqual(self.listen(self.index_jobs()), "stopped")
        self.assertEqual((self.hub.status, self.order.count("ordinary ran"), self.files.exists(), self.asked), ("queued", 3, False, []), self.said)
        self.assertTrue([line for line in self.said if line.startswith("gave job ") and index.FOLDER_GONE in line])
        self.assertTrue([line for line in self.said if line.startswith(index_queue.NONE_TAKEN + "the folder for models is not there")])

    def test_runners_own_folder_is_made_by_the_first_job_and_not_before(self):
        self.files, (model, content) = self.work / "deep" / "own", (self.linked(), b"GGUF, a file that a job names")

        def own():
            made = self.index_jobs()
            made.machine = made.machine._replace(own_files=True)
            return made
        for answer in ((403, {}), (200, {"job": None})):  # an account without index jobs, and one with nothing queued
            made = own()
            made.queue.call = lambda path, payload, answer=answer: answer
            self.assertEqual(self.listen(made), "stopped")
            self.assertFalse(self.files.parent.exists())

        def fetched(named, files, say):
            self.assertTrue((files / ".fetch.lock").is_file())
            (files / "m.gguf").write_bytes(content)
            return str(files / "m.gguf"), model["sha256"]
        with mock.patch.object(index, "model_file", fetched):
            self.assertEqual(self.listen(own(), max_jobs=1)["completed_jobs"], 1, self.said)
        self.assertTrue((self.files / "m.gguf").is_file())

    def test_that_the_hub_gives_them_is_said_at_its_first_answer_and_not_before(self):
        order = []
        for answer, words in (((200, {"job": None}), [index_queue.TAKEN]), ((403, {}), [index_queue.NONE_TAKEN + "the Hub does not give them to this account or machine (HTTP 403). Ordinary jobs go on"])):
            made = self.index_jobs()
            made.queue.call = lambda path, payload, answer=answer: order.append("asked") or answer
            made.say = lambda line: order.append(line)
            del order[:]
            self.assertEqual(self.listen(made), "stopped")
            self.assertEqual([one for one in order[order.index("asked"):] if one != "asked"], words)
            self.assertNotIn(index_queue.TAKEN, order[:order.index("asked")])
        made.queue.call, made.next_look = lambda path, payload: (200, {"job": None}), 0.0  # it does now
        self.listen(made)
        self.assertEqual((order[-1], order.count(index_queue.TAKEN)), (index_queue.TAKEN_AGAIN, 0))

    def test_a_lost_folder_is_said_with_the_job_and_not_only_at_the_next_look(self):
        def prepare(panels, say, cache=None, python=None):
            self.files.rename(self.work / "taken out")
            return {}
        made = self.index_jobs()
        with mock.patch.object(index, "prepare", prepare), mock.patch.object(index_queue, "WAIT_SECONDS", 1000.0):
            self.assertEqual(self.listen(made), "stopped")
        gave = next(at for at, line in enumerate(self.said) if line.startswith("gave job "))
        self.assertEqual(self.said[gave + 1], index_queue.FOLDER_AWAY % self.files)
        (self.work / "taken out").rename(self.files)
        made.next_look = 0.0
        self.assertEqual(self.listen(made, max_jobs=1)["completed_jobs"], 1)
        self.assertIn(index_queue.TAKEN_AGAIN, self.said[gave:])

    def test_a_stop_ends_with_one_line_and_a_fault_is_still_shown(self):
        line = ["--api-url", API, "--execution-mode", "local_native", "--worker-id", "w", "--api-token", TOKEN]
        with mock.patch.object(cli, "prepare_native_listener_runtime"):
            for command in ("start", "worker"):
                with mock.patch.object(cli, "run_worker_loop", side_effect=KeyboardInterrupt), contextlib.redirect_stderr(io.StringIO()) as said:
                    self.assertEqual(cli.main([command, *line]), 130)
                self.assertEqual(said.getvalue(), "Runner stopped, as it was asked to.\n")
                with mock.patch.object(cli, "run_worker_loop", side_effect=ZeroDivisionError), self.assertRaises(ZeroDivisionError):
                    cli.main([command, *line])
        with mock.patch.object(cli.public_harness, "command", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            cli.main(["public-benchmark", "prepare"])

    def test_ctrl_c_gives_the_index_job_back_and_ends_the_listener(self):
        self.addCleanup(signal.signal, signal.SIGINT, signal.signal(signal.SIGINT, signal.default_int_handler))
        self.during = lambda component: (os.kill(os.getpid(), signal.SIGINT), threading.Event().wait(0.3))
        self.ends, self.most_sleeps = lambda component: "interrupted", 50
        self.assertEqual(self.listen(self.index_jobs()), "stopped")
        self.assertEqual((self.hub.status, self.sleeps, self.order.count("ordinary asked")), ("queued", 0, 1), self.said)
        self.assertFalse((self.work / "state/claim.json").exists())

    def test_a_machine_without_a_build_or_a_python_for_the_tools_offers_no_index_and_says_why_once(self):
        python = ("the benchmark tools (EvalScope) need Python 3.11 to 3.13 to be installed, and the Python that runs this command is 3.10 and there is no python3.13 on the PATH. "
                  "Any Python 3.11 to 3.13 will do. Install one and run this again, or give the path of one that is there: --python /path/to/python3.13")
        for target, name, value, words in ((llama_cpp_builds, "lacks", lambda *_: "the pinned llama.cpp build has no server for this kind of machine yet", "has no server for this kind of machine yet"),
                                           (index, "harness_python_problem", lambda *_: python, "there is no python3.13 on the PATH")):
            with self.subTest(name), mock.patch.object(target, name, value):
                self.ordinary = [{"run_id": "run_1"}]
                del self.order[:], self.said[:]
                self.assertEqual(self.listen(self.index_jobs()), "stopped")
                self.assertEqual((self.order.count("ordinary ran"), self.hub.calls), (1, []))
                self.assertEqual(len([line for line in self.said if line.startswith("no capability index jobs are taken: ") and line.endswith(words)]), 1, self.said)
                self.assertNotIn(index_job.WORKER_NOTICE, self.said)

    def test_the_separate_worker_still_ends_where_it_is_refused(self):
        with mock.patch.object(jobs.Queue, "call", lambda self, path, payload: (403, {})), contextlib.redirect_stderr(io.StringIO()) as said:
            args = SimpleNamespace(state=str(self.work / "apart"), files=str(self.files), capability_index=True, offer_draft=None, clear_hold=False, setups=None, only_ready=False, once=False, poll_seconds=1.0)
            self.assertEqual(jobs.command(args, API), 2)
        self.assertIn("error: the Hub refused the claim (HTTP 403)", said.getvalue())


if __name__ == "__main__":
    unittest.main()
