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
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

from infergrade import admission, capability_index_job as index_job, cleanup_hold, cli, experimental_jobs as jobs, llama_cpp_builds, public_harness as lane, transport
from infergrade.worker import index_queue, listener
from test_capability_index_job import RealRunHere, index
from test_experimental_jobs import FakeHub
from candidate_16_is_current import setUpModule, tearDownModule  # noqa: F401 - as the module that the stand-ins are from

API, TOKEN = "http://127.0.0.1:1", "made-up-token"


class Killed(BaseException):
    """As a kill would end the process: nothing after it runs."""


class ListenerTests(RealRunHere):
    def setUp(self):
        super().setUp()
        self.files = self.work / "files"
        self.files.mkdir()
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
            self.assertEqual(os.environ["INFERGRADE_HUB_TOKEN"], TOKEN)
        self.assertEqual(set(loop.call_args.kwargs), {"api_url", "execution_mode", "worker_id", "hostname", "api_token", "run_token", "simulate", "poll_interval_seconds", "max_jobs", "emit_progress"})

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
                mock.patch.dict(os.environ, {"INFERGRADE_HUB_TOKEN": TOKEN, "INFERGRADE_RUN_TOKEN": "a-run"}):
            cli.main(line)
            made = loop.call_args.kwargs["index_jobs"]
            self.assertEqual((made.machine.files, made.state), (folders[0].resolve(), folders[1]))
            # The listener keeps the run token that it took out of the environment, for jobs of both kinds.
            self.assertEqual((loop.call_args.kwargs["run_token"], made.queue.api_token, "INFERGRADE_RUN_TOKEN" in os.environ), ("a-run", "a-run", False))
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
        self.assertEqual(self.listen(self.index_jobs()), "stopped")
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
        self.assertEqual(self.told[-1], ("listening", "No new benchmark is started: %s." % cleanup_hold.REASON))
        self.assertNotIn("54321", json.dumps(self.told))
        self.assertTrue([line for line in self.said if "--clear-hold" in line])
        self.assertEqual(self.listen(self.index_jobs()), "stopped")  # also after a restart
        self.assertEqual(self.order.count("ordinary ran"), 1)
        made = self.index_jobs()
        self.listen(made)
        cleanup_hold.clear(self.work / "state", lane.default_cache())
        self.assertNotIn(index_queue.TAKEN_AGAIN, self.said)
        self.assertEqual(self.listen(made, max_jobs=2)["completed_jobs"], 2)  # the ordinary ones: the index job had failed
        self.assertIn(index_queue.TAKEN_AGAIN, self.said)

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
