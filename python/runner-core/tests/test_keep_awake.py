"""The computer stays awake while a job runs and no longer, and a service manager restarts only what may be restarted.

A stand-in takes the place of the system's tool in every test, so none of them keeps this computer awake.
"""
import argparse
import configparser
import contextlib
import io
import json
import os
from pathlib import Path
import plistlib
import re
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from infergrade import capability_index, cleanup_hold, cli, experimental_jobs as jobs, keep_awake, public_harness as lane, public_harness_sandbox as sandbox, worker_crashes

REPO = Path(__file__).resolve().parents[3]
# Waits for the process whose id it gets, as `caffeinate -w` does.
STAND_IN = "import os, sys, time\nwhile True:\n    try:\n        os.kill(int(sys.argv[1]), 0)\n    except OSError:\n        break\n    time.sleep(0.05)\n"


def stand_in(pid):
    return [sys.executable, "-I", "-c", STAND_IN, str(pid)]


def alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


class ToolTests(unittest.TestCase):
    def on(self, platform, **more):
        found = more.pop("found", {})
        return mock.patch.multiple(keep_awake, sys=mock.Mock(platform=platform), shutil=mock.Mock(which=found.get), os=mock.Mock(access=lambda *_: more.get("there", True), X_OK=1))

    def test_macos_prevents_idle_sleep_alone_and_the_tool_waits_for_the_process(self):
        with self.on("darwin"):
            self.assertEqual(keep_awake.tool(321), ["/usr/bin/caffeinate", "-i", "-w", "321"])
        with self.on("darwin", there=False):
            self.assertIsNone(keep_awake.tool(321))

    def test_linux_uses_systemd_where_it_is_there_and_the_command_it_guards_waits_for_the_process(self):
        both = {"systemd-inhibit": "/usr/bin/systemd-inhibit", "tail": "/usr/bin/tail"}
        with self.on("linux", found=both):
            command = keep_awake.tool(321)
        self.assertEqual((command[0], command[1], command[-4:]), ("/usr/bin/systemd-inhibit", "--what=idle", ["/usr/bin/tail", "--pid=321", "-f", "/dev/null"]))
        for missing in both:
            with self.on("linux", found={name: path for name, path in both.items() if name != missing}):
                self.assertIsNone(keep_awake.tool(321))

    def test_another_system_has_no_tool(self):
        with self.on("freebsd14"):
            self.assertIsNone(keep_awake.tool(321))
            self.assertIn("cannot keep this computer awake", keep_awake.in_words("job"))

    def test_the_words_say_what_still_puts_it_to_sleep(self):
        with self.on("darwin"):
            for mode, when in (("job", "while a job runs, and not between jobs"), ("queue", "while a job runs, and for 30 minutes after a job or the start while it waits for the next one"),
                               ("always", "for as long as the worker runs")):
                self.assertRegex(keep_awake.in_words(mode), "keeps this Mac awake %s, also on battery. A closed lid.* still put it to sleep" % when)
            self.assertIn("does not keep this computer awake", keep_awake.in_words(None))
        with self.on("win32"):
            self.assertIn("A closed lid", keep_awake.in_words("queue"))

    def test_windows_asks_for_the_system_and_not_the_screen_and_takes_it_back(self):
        asked = []
        with self.on("win32"), mock.patch.object(keep_awake, "_windows", return_value=lambda flags: asked.append(flags) or 1):
            with keep_awake.Awake() as awake:
                self.assertTrue(awake.held)
            self.assertFalse(awake.held)
        self.assertEqual(asked, [0x80000001, 0x80000000])

    def test_windows_that_refuses_is_said_once_and_nothing_fails(self):
        said = []
        with self.on("win32"), mock.patch.object(keep_awake, "_windows", return_value=lambda flags: 0):
            awake = keep_awake.Awake(say=said.append)
            for _ in range(2):
                with awake:
                    self.assertFalse(awake.held)
        self.assertEqual(len(said), 1)


@unittest.skipIf(os.name == "nt", "needs signals and sessions")
class HolderTests(unittest.TestCase):
    def test_it_holds_for_this_process_and_lets_go_however_the_work_ends(self):
        for error in (None, RuntimeError, KeyboardInterrupt, SystemExit):
            with self.subTest(error=error), mock.patch.object(keep_awake, "tool", side_effect=stand_in) as tool, contextlib.suppress(RuntimeError, KeyboardInterrupt, SystemExit):
                with keep_awake.Awake() as awake:
                    holder = awake._holder
                    self.assertEqual((awake.held, tool.call_args.args), (True, (os.getpid(),)))
                    self.assertNotEqual(os.getpgid(holder.pid), os.getpgid(0))  # a Ctrl-C in the terminal does not reach it
                    if error:
                        raise error
            self.assertFalse(awake.held)
            self.assertIsNotNone(holder.returncode)

    def test_the_tool_gets_no_environment(self):
        with mock.patch.object(keep_awake, "tool", side_effect=stand_in), mock.patch.object(keep_awake.subprocess, "Popen", side_effect=OSError) as start, keep_awake.Awake():
            self.assertEqual(start.call_args.kwargs["env"], {})

    def test_a_killed_process_leaves_nothing_behind(self):
        child = ("import sys, time\nfrom infergrade import keep_awake\nkeep_awake.tool = lambda pid: [sys.executable, '-I', '-c', %r, str(pid)]\n"
                 "awake = keep_awake.Awake()\nawake.take()\nprint(awake._holder.pid, flush=True)\ntime.sleep(60)\n" % STAND_IN)
        process = subprocess.Popen([sys.executable, "-c", child], stdout=subprocess.PIPE, text=True,
                                   env={**os.environ, "PYTHONPATH": str(Path(keep_awake.__file__).parents[1])})
        try:
            holder = int(process.stdout.readline())
            self.assertTrue(alive(holder))
        finally:
            process.send_signal(signal.SIGKILL)
            process.wait()
            process.stdout.close()
        until = time.monotonic() + 20
        while alive(holder) and time.monotonic() < until:
            time.sleep(0.05)
        self.assertFalse(alive(holder))

    def test_what_cannot_be_started_or_ends_at_once_is_said_once_and_fails_nothing(self):
        for command in (["/no/such/tool"], [sys.executable, "-I", "-c", "raise SystemExit(1)"], None):
            said = []
            # The second one may take longer than the wait to end: then it was held for that moment, and nothing is said.
            with self.subTest(command=command), mock.patch.object(keep_awake, "tool", return_value=command), \
                    mock.patch.object(keep_awake.subprocess.Popen, "wait", lambda process, timeout=None, wait=subprocess.Popen.wait: wait(process, 20)):
                awake = keep_awake.Awake(say=said.append)
                for _ in range(2):
                    with awake:
                        self.assertFalse(awake.held)
            self.assertEqual(len(said), 1)

    def test_switched_off_it_starts_nothing(self):
        with mock.patch.object(keep_awake, "tool", side_effect=AssertionError), keep_awake.Awake(None) as awake:
            self.assertFalse(awake.held)


class ModeTests(unittest.TestCase):
    """The three modes, with a clock that is not real and no tool at all."""

    def awake(self, mode):
        clock, held = [0.0], []

        class Timed(keep_awake.Awake):
            def take(self):
                held[:] = [True]

            def release(self):
                held[:] = []
                self._until = None
        for name, new in (("monotonic", lambda: clock[0]), ("sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))):
            patch = mock.patch.object(keep_awake.time, name, new)
            patch.start()
            self.addCleanup(patch.stop)
        return Timed(mode), clock, held

    def held_while_waiting(self, awake, clock, held, step, until):
        """The time at which it let go, looked at after every pause."""
        while clock[0] < until:
            awake.wait(step)
            if not held:
                return clock[0]
        return None

    def test_job_holds_while_a_job_runs_and_not_before_or_after(self):
        awake, _clock, held = self.awake("job")
        awake.begin()
        self.assertFalse(held)
        with awake:
            self.assertTrue(held)
        self.assertFalse(held)

    def test_queue_holds_from_the_start_and_across_the_gap_and_lets_go_after_its_bound(self):
        awake, clock, held = self.awake("queue")
        awake.begin()
        self.assertEqual(self.held_while_waiting(awake, clock, held, 15.0, 7200), keep_awake.QUEUE_SECONDS)
        with awake:
            self.assertTrue(held)
            clock[0] += 9 * 3600  # a job may take a night
        self.assertTrue(held)  # the gap
        ended = clock[0]
        awake.wait(60.0)
        with awake:  # the next job begins the count again
            clock[0] += 3600
        ended = clock[0]
        self.assertEqual(self.held_while_waiting(awake, clock, held, 60.0, ended + 7200), ended + keep_awake.QUEUE_SECONDS)
        for _ in range(100):  # with nothing to do it is never taken again
            awake.wait(60.0)
            self.assertFalse(held)

    def test_queue_lets_go_in_the_middle_of_a_long_pause(self):
        awake, clock, held = self.awake("queue")
        released = []
        awake.begin()
        with mock.patch.object(awake, "release", side_effect=lambda: released.append(clock[0])):
            awake.wait(7200.0)
        self.assertEqual((released, clock[0]), ([keep_awake.QUEUE_SECONDS], 7200.0))

    def test_always_holds_until_the_worker_ends(self):
        awake, clock, held = self.awake("always")
        awake.begin()
        with awake:
            pass
        self.assertIsNone(self.held_while_waiting(awake, clock, held, 60.0, 24 * 3600))
        awake.release()
        self.assertFalse(held)

    @unittest.skipIf(os.name == "nt", "needs signals and sessions")
    def test_between_jobs_too_the_tool_is_tied_to_this_process_and_is_one(self):
        with mock.patch.object(keep_awake, "tool", side_effect=stand_in) as tool:
            awake = keep_awake.Awake("always")
            awake.begin()
            self.addCleanup(awake.release)
            holder = awake._holder
            with awake:
                self.assertIs(awake._holder, holder)
            self.assertTrue(awake.held)
            awake.release()
            self.assertIsNotNone(holder.returncode)
        tool.assert_called_once_with(os.getpid())


class Noted:
    """In place of keep_awake.Awake: notes when it is taken and let go."""

    def __init__(self, on=True, say=None):
        Noted.log.append("on" if on else "off")

    def __enter__(self):
        Noted.log.append("take")
        return self

    def __exit__(self, *_error):
        Noted.log.append("release")

    def begin(self):
        Noted.log.append("begin")

    def wait(self, seconds):
        Noted.log.append("wait")

    def release(self):
        Noted.log.append("let go")


class CommandTests(unittest.TestCase):
    def setUp(self):
        Noted.log = []
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)

    def index(self, *words, outcome=0, by_hand=True):
        def run(_args):
            Noted.log.append("run")
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome
        with mock.patch.object(keep_awake, "Awake", Noted), mock.patch.object(capability_index, "run", run), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            code = capability_index.main(["run", "--model", "m.gguf", *words], by_hand=by_hand)
        return code, err.getvalue()

    def test_an_index_run_by_hand_holds_and_lets_go_on_each_ending(self):
        for outcome, code in ((0, 0), (1, 1), (capability_index.IndexError_("no"), 2), (KeyboardInterrupt(), 3)):
            with self.subTest(outcome=outcome):
                Noted.log = []
                ended, said = self.index(outcome=outcome)
                self.assertEqual((ended, Noted.log), (code, ["on", "take", "run", "release"]))
                self.assertIn("this run ", said.splitlines()[0])
        Noted.log = []
        self.assertIn("does not keep this computer awake", self.index("--no-keep-awake")[1])
        self.assertEqual(Noted.log[0], "off")

    def test_an_index_run_in_a_workers_job_leaves_it_to_the_worker(self):
        self.assertEqual(self.index(by_hand=False), (0, ""))
        self.assertEqual(Noted.log[0], "off")

    def test_the_installed_command_is_a_run_by_hand(self):
        with mock.patch.object(capability_index, "command", return_value=0) as command:
            cli.main(["capability-index", "run", "--model", "m.gguf"])
        self.assertIs(command.call_args.kwargs["by_hand"], True)

    def job(self, ending):
        """One look at the queue, which has a job that ends as `ending` says."""
        queue = mock.Mock()
        queue.claim.return_value = {"job_id": "xjob-1234", "job": {}} if ending != "none" else None

        def finish(*_args):
            Noted.log.append("job")
            if isinstance(ending, BaseException):
                raise ending
            return ending, None
        state = self.work / "state"
        with mock.patch.object(jobs, "_finish", finish), mock.patch.object(jobs, "offer_now", return_value=([], {}, None)), mock.patch.object(jobs, "ready_now", return_value=([], None)), \
                mock.patch.object(jobs.index_job, "offer", return_value={}), mock.patch.object(jobs.index_job, "files_folder", return_value=None), \
                mock.patch.object(jobs, "asked_for", return_value=""), contextlib.suppress(OSError, KeyboardInterrupt):
            jobs.work_once(queue, {}, state, self.work / "cache", lambda line: None, awake=Noted())
        return queue

    def test_a_worker_holds_around_a_job_alone_and_lets_go_on_each_ending(self):
        for ending in ("completed", "failed", "released", "lost", "interrupted", "unconfirmed", OSError("full"), KeyboardInterrupt()):
            with self.subTest(ending=ending):
                Noted.log = []
                self.job(ending)
                self.assertEqual(Noted.log, ["on", "take", "job", "release"])
        for pending in self.work.glob("state/claim.json"):
            pending.unlink()
        Noted.log = []
        self.job("none")
        self.assertEqual(Noted.log, ["on"])

    def test_a_held_machine_takes_no_job_and_is_not_kept_awake(self):
        with mock.patch.object(cleanup_hold, "present", return_value=True), mock.patch.object(cleanup_hold, "entries", return_value=[]), \
                mock.patch.object(cleanup_hold, "in_words", return_value="on hold"), self.assertRaises(jobs.OnHold):
            self.job("completed")
        self.assertEqual(Noted.log, ["on"])

    def worker(self, *words, **more):
        parser = argparse.ArgumentParser()
        jobs.add_arguments(parser)
        args = parser.parse_args(["--state", str(self.work / "state"), "--capability-index", "--once", *words])
        with mock.patch.object(jobs, "work_once", **more), mock.patch.dict(os.environ), mock.patch.object(jobs, "Queue"), mock.patch.object(keep_awake, "Awake", Noted), \
                mock.patch.object(jobs.lane, "default_cache", return_value=self.work / "cache"), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
            return jobs.command(args, "http://127.0.0.1:1"), err.getvalue()

    def test_the_worker_says_at_its_start_whether_it_keeps_the_computer_awake(self):
        idle = {"return_value": {"claimed": False}}
        self.assertIn(keep_awake.in_words("queue"), self.worker(**idle)[1].splitlines())
        for mode in keep_awake.MODES:
            self.assertIn(keep_awake.in_words(mode), self.worker("--keep-awake", mode, **idle)[1].splitlines())
        self.assertIn(keep_awake.in_words(None), self.worker("--no-keep-awake", **idle)[1].splitlines())
        self.assertEqual(Noted.log[-3:], ["off", "begin", "let go"])

    def test_the_worker_lets_go_however_it_ends(self):
        for outcome in (jobs.JobError("no"), OSError("full"), KeyboardInterrupt()):
            Noted.log = []
            self.worker(side_effect=outcome)
            self.assertEqual(Noted.log, ["on", "begin", "let go"])

    def test_for_a_service_only_what_may_be_tried_again_ends_with_something_else_than_0(self):
        def ended(outcome):
            return {"side_effect": outcome} if isinstance(outcome, BaseException) else {"return_value": {"claimed": True, "status": outcome, "stop": True}}
        for outcome, usual, service in ((jobs.OnHold("on hold"), 2, 0), (jobs.JobError("the Hub refuses"), 2, 0), ("failed", 4, 0), ("interrupted", 130, 0),
                                        (KeyboardInterrupt(), 130, 0), (OSError("no space left"), 2, 1), ("completed", 0, 0)):
            with self.subTest(outcome=outcome):
                self.assertEqual((self.worker(**ended(outcome))[0], self.worker("--for-service", **ended(outcome))[0]), (usual, service))
        with self.assertRaises(ValueError):  # a fault that nobody foresaw is not hidden: Python ends with 1
            self.worker("--for-service", side_effect=ValueError())

    def test_for_a_service_a_machine_that_is_not_paired_is_not_started_again(self):
        words = ["experimental-worker", "--capability-index", "--state", str(self.work / "state")]
        with mock.patch.object(cli, "_require_runner_api_url", side_effect=SystemExit("No pairing profile found.")), contextlib.redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit):
                cli.main(words)
            self.assertEqual(cli.main([*words, "--for-service"]), 0)
        self.assertIn("No pairing profile found", err.getvalue())

    def test_for_a_service_a_drive_that_is_not_there_is_waited_for_before_a_job_is_taken(self):
        files, looked = self.work / "drive" / "files", []

        def wait(_awake, _seconds):
            looked.append(files.exists())
            if len(looked) == 3:
                files.mkdir(parents=True)

        def once(*_given):
            looked.append("job")
            return {"claimed": False}
        with mock.patch.object(Noted, "wait", wait):
            code, said = self.worker("--for-service", "--files", str(files), side_effect=once)
        self.assertEqual((code, looked), (0, [False, False, False, "job"]))
        self.assertEqual(said.count("the folder for models is not there"), 1)


class CrashTests(unittest.TestCase):
    """`--for-service`: how often a crash is followed by another start, what becomes of the job, and the hold before both."""
    worker = CommandTests.worker

    def setUp(self):
        Noted.log = []
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.state, self.cache = self.work / "state", self.work / "cache"
        self.folder = self.state / "xjob-1234"
        self.folder.mkdir(parents=True)

    def crash(self):
        """The worker is gone in the middle of its loop. What it had written stays."""
        class Killed(BaseException):
            pass
        with self.assertRaises(Killed):
            self.worker("--for-service", side_effect=Killed())

    def start(self):
        once = mock.Mock(return_value={"claimed": False})
        code, said = self.worker("--for-service", side_effect=once)
        return code, said, once.call_count

    def test_after_five_crashes_it_stays_down_until_a_person_clears_them(self):
        for _ in range(worker_crashes.MOST):
            self.crash()
        for _ in range(2):  # being refused is no crash
            code, said, looked = self.start()
            self.assertEqual((code, looked), (0, 0))
        self.assertRegex(said, "crashed 5 times within two hours, so it stays down and takes no job.*--clear-crashes --state")
        self.assertEqual(self.worker("--clear-crashes", side_effect=AssertionError), (0, "crashes forgotten: 5; the worker can be started again\n"))
        self.assertEqual(self.start()[::2], (0, 1))

    def test_or_until_the_two_hours_have_passed(self):
        for _ in range(worker_crashes.MOST):
            self.crash()
        self.assertEqual(self.start()[2], 0)
        with mock.patch.object(worker_crashes.time, "time", lambda now=time.time() + worker_crashes.WINDOW_SECONDS + 60: now):
            self.assertEqual(self.start()[2], 1)

    def test_a_stop_and_a_refusal_are_no_crashes_and_a_full_disk_is_one(self):
        for outcome in (KeyboardInterrupt(), jobs.JobError("the Hub refuses"), jobs.OnHold("held")):
            for _ in range(6):
                self.worker("--for-service", side_effect=outcome)
        self.assertEqual(worker_crashes.Tally(self.state).look(), [])
        self.assertEqual(self.worker("--for-service", side_effect=OSError("no space left"))[0], 1)
        self.assertEqual(len(worker_crashes.Tally(self.state).look()), 1)
        self.assertEqual(self.worker(side_effect=OSError("no space left"))[0], 2)  # by hand nothing is counted
        self.assertEqual(len(worker_crashes.Tally(self.state).look()), 1)

    @unittest.skipIf(os.name == "nt", "needs SIGTERM")
    def test_a_service_manager_that_stops_a_waiting_worker_is_no_crash(self):
        before = signal.getsignal(signal.SIGTERM)

        def stopped(*_given):
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(5)
        self.assertEqual(self.worker("--for-service", side_effect=stopped)[0], 0)
        self.assertEqual(worker_crashes.Tally(self.state).look(), [])
        self.assertEqual(signal.getsignal(signal.SIGTERM), before)

    def test_a_note_that_cannot_be_written_takes_no_job(self):
        with mock.patch.object(worker_crashes, "write_json_atomic", side_effect=OSError("no space left")):
            self.assertEqual(self.start()[::2], (1, 0))

    def test_a_second_worker_of_one_folder_leaves_the_first_ones_notes_alone(self):
        tally = worker_crashes.Tally(self.state)
        with jobs._only_service(self.state):
            tally.begin()
            code, said, looked = self.start()
            self.assertEqual((code, looked, tally.left()), (0, 0, True))
            self.assertIn("uses this folder", said)
            self.assertEqual(self.worker("--clear-crashes", return_value=None)[0], 2)
            tally.end()

    def take(self, finish):
        """The same job, as the Hub gives it to the same claim after a restart."""
        queue = mock.Mock()
        queue.claim.return_value = {"job_id": "xjob-1234", "job": {}}
        queue.settle.return_value = queue.complete.return_value = True
        with mock.patch.object(jobs, "run_job", finish), mock.patch.object(jobs, "offer_now", return_value=([], {}, None)), mock.patch.object(jobs, "ready_now", return_value=([], None)), \
                mock.patch.object(jobs.index_job, "offer", return_value={}), mock.patch.object(jobs, "asked_for", return_value=""), \
                mock.patch.object(jobs, "validate_job", return_value={"type": "public-benchmark", "setup": "one"}):
            return queue, jobs.work_once(queue, {}, self.state, self.cache, lambda line: None, service=True)

    def killed(self):
        class Killed(BaseException):
            pass

        def run(*_given):
            raise Killed
        with self.assertRaises(Killed):
            self.take(run)

    def test_a_job_that_takes_the_worker_down_twice_is_failed_and_the_queue_goes_on(self):
        self.killed()
        self.killed()
        queue, outcome = self.take(mock.Mock(side_effect=AssertionError))
        self.assertEqual((outcome["status"], outcome["reason"], outcome["stop"]), ("failed", worker_crashes.JOB_REASON, False))
        self.assertEqual(queue.settle.call_args.args[2:], ("fail", worker_crashes.JOB_REASON))
        self.assertFalse((self.state / "claim.json").exists())  # so the next look takes the next job

    def test_after_one_crash_the_job_is_continued_and_a_finished_result_is_sent_after_any_number(self):
        self.killed()
        self.assertEqual(self.take(lambda *_given: {})[1]["status"], "completed")
        (self.folder / "result.json").write_text("{}")
        self.killed()
        self.killed()
        self.assertEqual(self.take(lambda *_given: {})[1]["status"], "completed")

    def test_a_job_that_got_further_between_two_crashes_goes_on_and_five_are_the_most(self):
        """Two power cuts in one night. The replies are in the lane's own files, and here they are only counted."""
        panel, private = lane.load_panel("ifbench-30-v1"), self.folder / "index/runs/ifbench/private"
        saved = private / "harness/predictions/m"
        saved.mkdir(parents=True)
        (private.parent / "run.json").write_text(json.dumps({"identity": {"panel_id": panel["panel_id"], "model": {"label": "m"}}}))
        for replies in range(1, worker_crashes.MOST + 1):
            (saved / "ifbench_default.jsonl").write_text('{"index": 0}\n' * replies)
            self.assertEqual(worker_crashes.saved(self.folder), replies)
            self.killed()
        queue, outcome = self.take(mock.Mock(side_effect=AssertionError))
        self.assertEqual((outcome["status"], outcome["reason"]), ("failed", "this job ended its worker abruptly 5 times, so it is not started again"))

    def test_a_stop_in_a_job_does_not_count_against_it(self):
        for _ in range(3):
            self.take(mock.Mock(side_effect=InterruptedError))
        self.assertEqual(worker_crashes.Tally(self.folder).look(), [])

    def crashed_while_testing(self):
        """The job crashed in the middle of a pass that tests programs of a model: its folder still has the pass's note."""
        private = self.folder / "run-1" / "private"
        private.mkdir(parents=True)
        (private / sandbox.PLACE).write_text(json.dumps({"scratch": ["/private/tmp/ig-lcb-none"]}))
        (self.state / "claim.json").write_text(json.dumps({"claim_id": "0" * 32}))
        worker_crashes.Tally(self.folder).begin()

    def test_a_program_that_a_crash_left_running_holds_the_machine_before_anything_else(self):
        for times in (1, 2, 9):  # also where the job, and the worker itself, would be given up
            with self.subTest(times=times):
                self.setUp()
                self.crashed_while_testing()
                for folder in (self.folder, self.state):
                    (folder / worker_crashes.NAME).write_text(json.dumps({"running": True, "at": [time.time()] * (times - 1)}))
                with mock.patch.object(sandbox, "left_by_a_killed_pass", return_value=[54321]):
                    worked = mock.Mock(side_effect=jobs.OnHold("this machine is on hold"))
                    code, said = self.worker("--for-service", side_effect=worked)
                self.assertEqual((code, worked.call_count), (0, 1))  # the real one asks for the hold first, and says it
                self.assertIn("on hold", said)
                self.assertNotIn("stays down", said)
                self.assertTrue(cleanup_hold.present(self.state, self.cache))
                self.assertIn("PID 54321", cleanup_hold.in_words(self.state, self.cache))
                self.assertEqual(json.loads((self.folder / "failed.json").read_text())["reason"], cleanup_hold.REASON)
                queue = mock.Mock()
                with self.assertRaises(jobs.OnHold):
                    jobs.work_once(queue, {}, self.state, self.cache, lambda line: None, service=True)
                queue.claim.assert_not_called()
                self.assertEqual(queue.settle.call_args.args, ("xjob-1234", "0" * 32, "fail", cleanup_hold.REASON))
                self.worker("--clear-crashes", side_effect=AssertionError)
                self.assertTrue(cleanup_hold.present(self.state, self.cache))  # only a person's --clear-hold ends it

    def test_where_nobody_can_say_what_still_runs_it_holds_too(self):
        self.crashed_while_testing()
        with mock.patch.object(sandbox, "left_by_a_killed_pass", side_effect=lane.HarnessError("cannot tell")):
            worker_crashes.hold_if_needed(self.state, self.cache)
        self.assertTrue(cleanup_hold.present(self.state, self.cache))

    def test_a_note_of_the_index_run_that_never_became_a_hold_becomes_one(self):
        (self.folder / "index").mkdir()
        (self.folder / "index" / "index-run.json").write_text(json.dumps({"notes": {"livecodebench": {capability_index.UNSETTLED: [777], "problem": "left"}}}))
        worker_crashes.Tally(self.folder).begin()
        worker_crashes.hold_if_needed(self.state, self.cache)
        self.assertIn("PID 777", cleanup_hold.in_words(self.state, self.cache))
        cleanup_hold.clear(self.state, self.cache)
        worker_crashes.Tally(self.folder).begin()
        worker_crashes.hold_if_needed(self.state, self.cache)  # a person has looked at this very record
        self.assertFalse(cleanup_hold.present(self.state, self.cache))

    def test_nothing_left_is_no_hold_and_an_orderly_end_is_not_looked_at(self):
        self.crashed_while_testing()
        with mock.patch.object(sandbox, "left_by_a_killed_pass", return_value=[]) as look:
            worker_crashes.hold_if_needed(self.state, self.cache)
            worker_crashes.hold_if_needed(self.state, self.cache)
        self.assertEqual((look.call_count, cleanup_hold.present(self.state, self.cache)), (1, False))

    def test_the_mark_stays_until_the_hold_is_written(self):
        self.crashed_while_testing()
        with mock.patch.object(sandbox, "left_by_a_killed_pass", return_value=[1234]), mock.patch.object(cleanup_hold, "write", return_value=False):
            self.assertEqual(self.start()[::2], (1, 0))
        self.assertTrue(worker_crashes.Tally(self.folder).left())

    def test_the_look_for_a_killed_pass_asks_for_its_own_folders_alone(self):
        private = self.folder / "private"
        private.mkdir()
        (private / sandbox.PLACE).write_text(json.dumps({"scratch": ["/private/tmp/ig-lcb-x", "/private/tmp/other", "/somewhere/ig-lcb-x"]}))
        with mock.patch.object(sandbox.platform, "system", return_value="Darwin"), mock.patch.object(sandbox.Path, "glob", lambda place, _pattern: [place / "p1" / "work"]), \
                mock.patch.object(sandbox, "_outlived", return_value=[42]) as look:
            self.assertEqual(sandbox.left_by_a_killed_pass(private), [42])
        self.assertEqual([str(call.args[0]) for call in look.call_args_list], ["/private/tmp/ig-lcb-x/p1/work"])
        with mock.patch.object(sandbox.platform, "system", return_value="Linux"):
            self.assertEqual(sandbox.left_by_a_killed_pass(private), [])


class ServiceFileTests(unittest.TestCase):
    def options(self, words):
        self.assertEqual(words[:2], ["RUNNER", "experimental-worker"])
        args = cli.build_parser().parse_args(words[1:])
        self.assertEqual((args.for_service, args.capability_index, args.keep_awake, args.clear_hold, args.files), (True, True, "always", False, "FILES"))

    def test_the_launch_agent_restarts_after_a_failure_alone_and_is_not_held_back(self):
        agent = plistlib.loads((REPO / "scripts/unattended/com.infergrade.experimental-worker.plist").read_bytes())
        self.options(agent["ProgramArguments"])
        self.assertEqual((agent["KeepAlive"], agent["ProcessType"]), ({"SuccessfulExit": False}, "Interactive"))
        self.assertGreaterEqual(min(agent["ThrottleInterval"], agent["ExitTimeOut"]), 60)

    def test_the_systemd_unit_restarts_after_a_failure_alone_and_leaves_the_counting_to_the_worker(self):
        unit = configparser.ConfigParser()
        unit.optionxform = str
        unit.read_string((REPO / "scripts/unattended/infergrade-worker.service").read_text(encoding="utf-8"))
        self.options(unit["Service"]["ExecStart"].split())
        self.assertEqual((unit["Service"]["Restart"], unit["Unit"]["StartLimitIntervalSec"], unit["Service"]["KillMode"]), ("on-failure", "0", "mixed"))

    def test_the_files_hold_nothing_of_a_person_and_the_instructions_fill_every_gap(self):
        note = (REPO / "docs/unattended_worker.md").read_text(encoding="utf-8")
        for path in (REPO / "scripts/unattended").iterdir():
            text = path.read_text(encoding="utf-8")
            self.assertIn(path.name, note)
            self.assertNotRegex(text, "/Users/|/home/|TOKEN|--clear-")
            for gap in set(re.findall(r"RUNNER|FILES|(?<![A-Z])HOME(?=/)", text)):
                self.assertIn("s|%s|" % gap, note)


if __name__ == "__main__":
    unittest.main()
