"""A listener that the desktop app started stops when it is asked, also where the signal came too early, and when the app is gone."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from infergrade import experimental_jobs as jobs, stop_latch

ROOT = Path(__file__).resolve().parents[3]
# The command line in a process of its own, with the setup of a machine and the job replaced. `ready` is written when the setup begins,
# and the setup ends when the test has made `go`. A job says that it began, needs a second to clean up, and says what it heard meanwhile.
CHILD = r"""
import json, os, signal, sys, time
from pathlib import Path
folder = Path(sys.argv.pop(1)); setup = sys.argv.pop(1)
note = lambda word: open(folder / "notes", "a").write(word + "\n")
from infergrade import cli, stop_latch
from infergrade.worker import listener
late = float(os.environ.pop("TEST_READER_LATE", "0"))
if late:  # the thread was started, and has its turn only later
    listen = stop_latch.Latch._listen
    stop_latch.Latch._listen = lambda self, pipe: (time.sleep(late), listen(self, pipe))
def prepare(**_):
    if setup == "deaf":  # as a signal that comes before Python can hear it
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    note("ready")
    until = time.monotonic() + 30
    while setup != "none" and not (folder / "go").exists() and time.monotonic() < until:
        time.sleep(0.02)
    if setup == "deaf":
        signal.signal(signal.SIGINT, signal.default_int_handler)
def job(**_):
    note("job")
    try:
        time.sleep(30)
        note("done")
    except KeyboardInterrupt:
        try:
            end = time.monotonic() + 1
            while time.monotonic() < end:
                time.sleep(0.02)
            note("given back")
        except KeyboardInterrupt:
            note("cut short")
        raise
    return {"claimed": True, "completed": True}
cli.prepare_native_listener_runtime = prepare
listener.execute_run_job = job
listener.collect_runner_diagnostics = lambda _modes: {}
listener.one_benchmark.obstacle = lambda: None
sys.exit(cli.main())
"""


class Hub(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        asked = self.path.split("/")[-1]
        self.server.asked.append(asked)
        job = asked == "claim" and self.server.jobs and self.server.jobs.pop()
        data = json.dumps({"runner": {"runner_id": "r"}, "run": {"run_id": job} if job else None, "job": None}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class ListenerCase(unittest.TestCase):
    def setUp(self):
        self.hub = ThreadingHTTPServer(("127.0.0.1", 0), Hub)
        self.hub.asked, self.hub.jobs = [], []
        threading.Thread(target=self.hub.serve_forever, daemon=True).start()
        self.addCleanup(self.hub.server_close)
        self.addCleanup(self.hub.shutdown)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def start(self, setup="none", leash=True, late=0.0, stdin=subprocess.PIPE, words=("start", "--no-capability-index", "--execution-mode", "local_native", "--worker-id", "r", "--poll-interval-seconds", "0.1")):
        env = dict(os.environ, HOME=str(self.folder), USERPROFILE=str(self.folder), INFERGRADE_CONFIG_DIR=str(self.folder / "config"), INFERGRADE_HARNESS_CACHE_DIR=str(self.folder / "cache"),
                   PYTHONPATH=str(ROOT / "python/runner-core/src"), INFERGRADE_HUB_TOKEN="fixture-token")
        for name in ("INFERGRADE_API_TOKEN", "INFERGRADE_RUN_TOKEN", stop_latch.ENV):
            env.pop(name, None)
        if leash:
            env[stop_latch.ENV] = "1"
        if late:
            env["TEST_READER_LATE"] = str(late)
        api = ["--api-url", "http://127.0.0.1:%d" % self.hub.server_port]
        child = subprocess.Popen([sys.executable, "-c", CHILD, str(self.folder), setup, words[0], *api, *words[1:]], env=env, stdin=stdin,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        self.addCleanup(child.stderr.close)
        self.addCleanup(lambda: child.stdin and child.stdin.close())
        self.addCleanup(lambda: child.poll() is None and (child.kill(), child.wait()))
        return child

    def ask(self, child, sent=True):
        """As the app does it: the word first, and then the signal."""
        child.stdin.write("stop\n")
        child.stdin.flush()
        if sent and os.name != "nt":
            child.send_signal(signal.SIGINT)

    def notes(self):
        path = self.folder / "notes"
        return path.read_text().split("\n")[:-1] if path.exists() else []

    def until(self, what, seconds=30):
        end = time.monotonic() + seconds
        while not what():
            self.assertLess(time.monotonic(), end, "it did not come to that")
            time.sleep(0.02)

    def ends(self, child, seconds=30):
        code = child.wait(seconds)
        return code, child.stderr.read()


class LatchTests(ListenerCase):
    def test_a_stop_that_came_before_python_could_hear_it_is_read_and_nothing_is_taken(self):
        self.hub.jobs = ["job"]
        child = self.start("deaf")
        self.until(lambda: self.notes() == ["ready"])
        self.ask(child)  # the signal is accepted by the system and lost
        time.sleep(0.3)
        self.assertIsNone(child.poll())
        (self.folder / "go").touch()
        code, said = self.ends(child)
        self.assertEqual((code, self.hub.asked, self.notes()), (130, [], ["ready"]), said)
        self.assertIn(stop_latch.HEARD, said.split("\n"))
        self.assertIn("Runner stopped, as it was asked to.", said)
        self.assertNotIn("Traceback", said)

    def test_the_word_waits_for_a_process_that_has_not_even_started_python(self):
        self.hub.jobs = ["job"]
        child = self.start()
        self.ask(child, sent=False)
        code, said = self.ends(child)
        self.assertEqual((code, self.hub.asked), (130, []), said)

    def test_a_start_that_outlasts_the_app_takes_nothing_and_ends(self):
        for word in (True, False):  # the app asked and left when its wait was over, or it was killed
            with self.subTest(word=word):
                self.hub.jobs, self.hub.asked[:] = ["job"], []
                for name in ("notes", "go"):
                    (self.folder / name).unlink(missing_ok=True)
                child = self.start("deaf")
                self.until(lambda: self.notes() == ["ready"])
                if word:
                    self.ask(child)
                child.stdin.close()
                child.stderr.close()  # nobody reads its words any more either
                time.sleep(0.3)
                (self.folder / "go").touch()
                child.wait(30)
                self.assertEqual(self.hub.asked, [])

    def test_a_cleanup_that_takes_its_time_is_not_interrupted_again(self):
        self.hub.jobs = ["next", "job"]
        child = self.start()
        self.until(lambda: "job" in self.notes())
        self.ask(child)
        time.sleep(0.3)
        child.stdin.close()  # the app's wait is over, and it leaves
        code, said = self.ends(child)
        self.assertEqual(self.notes(), ["ready", "job", "given back"], said)
        self.assertEqual((code, self.hub.asked.count("claim"), self.hub.jobs), (130, 1, ["next"]))

    def test_a_job_is_given_back_when_the_app_is_gone_without_a_word(self):
        self.hub.jobs = ["next", "job"]
        child = self.start()
        self.until(lambda: "job" in self.notes())
        child.stdin.close()
        code, said = self.ends(child)
        self.assertEqual(self.notes(), ["ready", "job", "given back"], said)
        self.assertEqual((code, self.hub.jobs), (130, ["next"]))

    def test_a_listener_that_is_ready_ends_as_before_with_one_request(self):
        child = self.start()
        self.until(lambda: self.hub.asked.count("claim") >= 2)
        self.ask(child)
        code, said = self.ends(child, 10)
        self.assertEqual(code, 130, said)
        self.assertEqual(said.count("Runner stopped, as it was asked to."), 1)
        self.assertNotIn("Traceback", said)
        before = len(self.hub.asked)
        time.sleep(0.3)
        self.assertEqual(len(self.hub.asked), before)

    def test_a_long_pause_ends_with_the_word_alone(self):
        child = self.start(words=("start", "--no-capability-index", "--execution-mode", "local_native", "--worker-id", "r", "--poll-interval-seconds", "600"))
        self.until(lambda: "claim" in self.hub.asked)
        self.ask(child, sent=False)
        self.assertEqual(self.ends(child, 10)[0], 130)

    def test_without_the_app_stdin_means_nothing(self):
        child = self.start(leash=False)
        self.ask(child, sent=False)
        child.stdin.close()
        self.until(lambda: self.hub.asked.count("claim") >= 3)
        self.assertIsNone(child.poll())
        if os.name != "nt":
            child.send_signal(signal.SIGINT)
            code, said = self.ends(child)
            self.assertEqual(code, 130, said)
            self.assertNotIn(stop_latch.HEARD, said)


class LateReaderTests(ListenerCase):
    """The thread that waits beside the listener can have its turn at any time. What is in the pipe counts from the start."""

    def end(self, child, word):
        self.ask(child, sent=False) if word else child.stdin.close()

    def test_what_is_in_the_pipe_at_the_start_ends_it_before_it_asks_the_hub_for_anything(self):
        for late in (0, 0.015, 0.025, 0.05, 60):
            for word in (True, False):
                with self.subTest(late=late, word=word):
                    self.hub.jobs = ["next", "job"]
                    child = self.start(late=late)
                    self.end(child, word)
                    code, said = self.ends(child, 20)
                    self.assertEqual((code, self.hub.asked, self.notes()), (130, [], []), said)
                    self.assertEqual(said.count(stop_latch.HEARD), 1)
                    self.assertNotIn("Traceback", said)

    def test_what_comes_while_it_starts_ends_it_before_it_registers(self):
        for word in (True, False):
            with self.subTest(word=word):
                for name in ("notes", "go"):
                    (self.folder / name).unlink(missing_ok=True)
                child = self.start("slow", late=60)
                self.until(lambda: self.notes() == ["ready"])
                self.end(child, word)
                (self.folder / "go").touch()
                code, said = self.ends(child, 20)
                self.assertEqual((code, self.hub.asked), (130, []), said)

    def test_what_comes_between_two_claims_ends_it_before_the_next(self):
        for word in (True, False):
            with self.subTest(word=word):
                self.hub.asked[:] = []
                child = self.start(late=60)
                self.until(lambda: self.hub.asked.count("claim") >= 2)
                self.end(child, word)
                before = self.hub.asked.count("claim")
                code, said = self.ends(child, 20)
                self.assertEqual(code, 130, said)
                self.assertLessEqual(self.hub.asked.count("claim") - before, 1)  # one can have been on its way

    def test_a_job_is_given_back_when_the_thread_has_its_turn(self):
        self.hub.jobs = ["next", "job"]
        child = self.start(late=1.5)
        self.until(lambda: "job" in self.notes())
        child.stdin.close()
        code, said = self.ends(child)
        self.assertEqual((code, self.notes(), self.hub.jobs), (130, ["ready", "job", "given back"], ["next"]), said)

    def test_a_stdin_that_can_bring_no_word_counts_as_an_app_that_is_gone(self):
        code, said = self.ends(self.start(stdin=subprocess.DEVNULL), 20)
        self.assertEqual((code, self.hub.asked), (130, []), said)


class PipeTests(unittest.TestCase):
    def test_a_look_waits_for_nothing_and_takes_nothing(self):
        read, write = os.pipe()
        self.addCleanup(os.close, read)
        began = time.monotonic()
        self.assertEqual(stop_latch._waiting(read), 0)
        self.assertLess(time.monotonic() - began, 1)
        os.write(write, b"stop\n")
        self.assertEqual([stop_latch._waiting(read) for _ in range(3)], [5, 5, 5])
        os.close(write)
        self.assertEqual(stop_latch._waiting(read), 5)  # the word stays a word after the app has left
        os.read(read, 5)
        self.assertIsNone(stop_latch._waiting(read))

    def test_what_is_closed_brings_no_word(self):
        read, write = os.pipe()
        os.close(read)
        os.close(write)
        self.assertIsNone(stop_latch._waiting(read))

    def test_the_look_on_windows_is_a_peek(self):
        """With a stand-in for the system's own function: no Python test of Runner runs on Windows."""
        answers, handles = [(1, 0), (1, 5), (0, 0)], []

        def peek(handle, buffer, size, read, count, left):
            handles.append((handle, buffer, size, read, left))
            good, count._obj.value = answers.pop(0)
            return good

        library, console = mock.Mock(PeekNamedPipe=mock.Mock(side_effect=peek)), mock.Mock(get_osfhandle=lambda pipe: pipe + 1000)
        with mock.patch.object(stop_latch.os, "name", "nt"), mock.patch.object(ctypes, "WinDLL", lambda *_, **__: library, create=True), mock.patch.dict(sys.modules, msvcrt=console):
            self.assertEqual([stop_latch._waiting(7) for _ in range(3)], [0, 5, None])
            console.get_osfhandle = mock.Mock(side_effect=OSError)
            self.assertIsNone(stop_latch._waiting(7))
        self.assertEqual(handles, [(1007, None, 0, None, None)] * 3)

    def test_the_waiting_thread_of_windows_never_reads(self):
        looks = [0, 0, 5, 5]
        latch = stop_latch.Latch()
        with mock.patch.object(stop_latch.os, "name", "nt"), mock.patch.object(stop_latch, "_waiting", lambda _pipe: looks.pop(0)), \
                mock.patch.object(stop_latch.os, "read") as read, mock.patch.object(stop_latch.signal, "raise_signal") as raised, \
                mock.patch.object(stop_latch, "PEEK_SECONDS", 0.001), mock.patch.object(sys, "__stderr__", None):
            latch._listen(3)
        self.assertEqual(looks, [])
        read.assert_not_called()
        raised.assert_not_called()


class ExperimentalWorkerTests(unittest.TestCase):
    """The separate worker and the listener's index jobs look in the same two places, before anything is claimed."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.state, self.latch, self.queue = Path(temp.name) / "state", stop_latch.Latch(), mock.Mock()
        before = signal.getsignal(signal.SIGINT)
        self.addCleanup(signal.signal, signal.SIGINT, before)
        for patch in (mock.patch.object(jobs, "LATCH", self.latch), mock.patch.object(jobs, "offer_now", lambda *_: ([], {}, None))):
            patch.start()
            self.addCleanup(patch.stop)

    def work(self):
        return jobs.work_once(self.queue, {}, self.state, self.state / "cache", lambda line: None)

    def test_it_reads_the_word_before_it_looks_for_a_job(self):
        self.latch._stop.set()
        with self.assertRaises(KeyboardInterrupt):
            self.work()
        self.queue.claim.assert_not_called()
        self.assertFalse(self.state.exists())

    def test_a_word_that_comes_while_it_looks_leaves_no_claim_that_the_hub_never_heard_of(self):
        with mock.patch.object(jobs, "ready_now", lambda _setups: (self.latch._stop.set(), ([], None))[1]), self.assertRaises(KeyboardInterrupt):
            self.work()
        self.queue.claim.assert_not_called()
        self.assertFalse((self.state / "claim.json").exists())

    def test_an_earlier_claim_is_kept_for_the_next_start(self):
        self.state.mkdir()
        claim = self.state / "claim.json"
        claim.write_text(json.dumps({"claim_id": "a" * 32, "devices": None}))
        with mock.patch.object(jobs, "offer_now", lambda *_: (self.latch._stop.set(), ([], {}, None))[1]), self.assertRaises(KeyboardInterrupt):
            self.work()
        self.queue.claim.assert_not_called()
        self.assertTrue(claim.exists())

    def test_nobody_asked_and_it_claims_as_before(self):
        self.queue.claim.return_value = None
        self.assertEqual(self.work(), {"claimed": False})
        self.queue.claim.assert_called_once()


class QuietTests(unittest.TestCase):
    def test_nobody_asked_for_it(self):
        latch, handler = stop_latch.Latch(), signal.getsignal(signal.SIGINT)
        with mock.patch.object(stop_latch.os, "dup") as dup, mock.patch.object(stop_latch.time, "sleep") as sleep:
            latch.take_from_environment()
            latch.begin()
            latch.check()
            latch.pause(7)
        dup.assert_not_called()
        sleep.assert_called_once_with(7)
        self.assertIs(signal.getsignal(signal.SIGINT), handler)

    def test_it_interrupts_itself_only_where_nobody_else_did(self):
        for word, interrupted, own in ((b"stop\n", False, 0), (b"", False, 1), (b"", True, 0), (b"stop\n", True, 0)):
            with self.subTest(word=word, interrupted=interrupted):
                latch, (read, write) = stop_latch.Latch(), os.pipe()
                latch.interrupted = interrupted
                self.addCleanup(os.close, read)
                os.write(write, word)
                os.close(write)
                with mock.patch.object(stop_latch.os, "kill") as kill, mock.patch.object(stop_latch.signal, "raise_signal") as raised, mock.patch.object(sys, "__stderr__", None):
                    latch._listen(read)
                self.assertEqual(kill.call_count + raised.call_count, own)
                self.assertTrue(latch._stop.is_set())

    def test_a_program_that_runner_starts_does_not_inherit_it(self):
        latch = stop_latch.Latch()
        with mock.patch.dict(os.environ, {stop_latch.ENV: "1"}):
            latch.take_from_environment()
            self.assertNotIn(stop_latch.ENV, os.environ)
            latch.take_from_environment()  # a command can call the command line again
        self.assertTrue(latch.wanted)

    def test_the_app_and_the_listener_mean_the_same_words(self):
        app = (ROOT / "apps/desktop-runner/src-tauri/src/background.rs").read_text(encoding="utf-8")
        self.assertTrue('const STOP_ON_STDIN: &str = "%s";' % stop_latch.ENV in app)
        self.assertTrue('const STOP_HEARD: &str = "%s";' % stop_latch.HEARD in app)


if __name__ == "__main__":
    unittest.main()
