"""The computer stays awake while a job runs and no longer, and a service manager restarts only what may be restarted.

A stand-in takes the place of the system's tool in every test, so none of them keeps this computer awake.
"""
import argparse
import configparser
import contextlib
import io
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

from infergrade import capability_index, cleanup_hold, cli, experimental_jobs as jobs, keep_awake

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
            self.assertIn("cannot keep this computer awake", keep_awake.in_words(True))

    def test_the_words_say_what_still_puts_it_to_sleep(self):
        with self.on("darwin"):
            self.assertRegex(keep_awake.in_words(True), "keeps this Mac awake while a job runs, also on battery. A closed lid.* still put it to sleep")
            self.assertIn("does not keep this computer awake", keep_awake.in_words(False))
        with self.on("win32"):
            self.assertIn("A closed lid", keep_awake.in_words(True))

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
        with mock.patch.object(keep_awake, "tool", side_effect=AssertionError), keep_awake.Awake(False) as awake:
            self.assertFalse(awake.held)


class Noted:
    """In place of keep_awake.Awake: notes when it is taken and let go."""

    def __init__(self, on=True, say=None):
        Noted.log.append("on" if on else "off")

    def __enter__(self):
        Noted.log.append("take")
        return self

    def __exit__(self, *_error):
        Noted.log.append("release")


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
        with mock.patch.object(jobs, "work_once", **more), mock.patch.dict(os.environ), mock.patch.object(jobs, "Queue"), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
            return jobs.command(args, "http://127.0.0.1:1"), err.getvalue()

    def test_the_worker_says_at_its_start_whether_it_keeps_the_computer_awake(self):
        idle = {"return_value": {"claimed": False}}
        self.assertIn(keep_awake.in_words(True), self.worker(**idle)[1].splitlines())
        self.assertIn(keep_awake.in_words(False), self.worker("--no-keep-awake", **idle)[1].splitlines())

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
        files, idle = self.work / "drive" / "files", {"return_value": {"claimed": False}}
        code, said = self.worker("--for-service", "--files", str(files), **idle)
        self.assertEqual((code, files.exists()), (1, False))
        self.assertIn("the folder for models is not there", said)
        files.mkdir(parents=True)
        self.assertEqual(self.worker("--for-service", "--files", str(files), **idle)[0], 0)


class ServiceFileTests(unittest.TestCase):
    def options(self, words):
        self.assertEqual(words[:2], ["RUNNER", "experimental-worker"])
        args = cli.build_parser().parse_args(words[1:])
        self.assertEqual((args.for_service, args.capability_index, args.keep_awake, args.clear_hold, args.files), (True, True, True, False, "FILES"))

    def test_the_launch_agent_restarts_after_a_failure_alone_and_is_not_held_back(self):
        agent = plistlib.loads((REPO / "scripts/unattended/com.infergrade.experimental-worker.plist").read_bytes())
        self.options(agent["ProgramArguments"])
        self.assertEqual((agent["KeepAlive"], agent["ProcessType"]), ({"SuccessfulExit": False}, "Interactive"))
        self.assertGreaterEqual(min(agent["ThrottleInterval"], agent["ExitTimeOut"]), 60)

    def test_the_systemd_unit_restarts_after_a_failure_alone_and_a_few_times(self):
        unit = configparser.ConfigParser()
        unit.optionxform = str
        unit.read_string((REPO / "scripts/unattended/infergrade-worker.service").read_text(encoding="utf-8"))
        self.options(unit["Service"]["ExecStart"].split())
        self.assertEqual((unit["Service"]["Restart"], unit["Unit"]["StartLimitBurst"], unit["Service"]["KillMode"]), ("on-failure", "5", "mixed"))

    def test_the_files_hold_nothing_of_a_person_and_the_instructions_fill_every_gap(self):
        note = (REPO / "docs/unattended_worker.md").read_text(encoding="utf-8")
        for path in (REPO / "scripts/unattended").iterdir():
            text = path.read_text(encoding="utf-8")
            self.assertIn(path.name, note)
            self.assertNotRegex(text, "/Users/|/home/|TOKEN|--clear-hold")
            for gap in set(re.findall(r"RUNNER|FILES|(?<![A-Z])HOME(?=/)", text)):
                self.assertIn("s|%s|" % gap, note)


if __name__ == "__main__":
    unittest.main()
