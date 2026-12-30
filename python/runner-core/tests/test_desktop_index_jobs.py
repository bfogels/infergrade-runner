"""The desktop app's side of capability index jobs, from Runner's side: the command that the app starts, against a stand-in Hub on this machine.

The app reads the listener's lines and shows words of its own (`apps/desktop-runner/src-tauri/src/index_jobs.rs`). These tests hold the two together.
Nothing is fetched and no model runs.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import http.server
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from infergrade import capability_index_definition as definition
from infergrade import cleanup_hold
from infergrade import experimental_jobs as jobs
from infergrade.worker import hold, index_queue

PACKAGE = Path(jobs.__file__).parent
ROOT = PACKAGE.parents[3]
APP = (ROOT / "apps/desktop-runner/src-tauri/src/index_jobs.rs").read_text(encoding="utf-8")
TOKEN = "a-token-of-this-test"


def table(name):
    start = APP.index("const %s" % name)
    return APP[start:APP.index("];", start)]


class WordsTests(unittest.TestCase):
    def test_the_app_looks_for_words_that_runner_says(self):
        said = "".join((PACKAGE / name).read_text(encoding="utf-8") for name in ("experimental_jobs.py", "capability_index.py", "public_harness.py", "llama_cpp_builds.py", "worker/index_queue.py"))
        said = said.replace("(HTTP %d)", "(HTTP 401) (HTTP 403) (HTTP 404)")
        starts = [start for name in ("SENTENCES", "ENDINGS") for start in re.findall(r'\(\s*"([^"]+)",\s*"[^"]+",?\s*\)', table(name))]
        parts = re.findall(r'\(\s*"([^"]+)",\s*Why::', table("REASONS"))
        self.assertEqual((len(starts), len(parts)), (10, 7))
        self.assertEqual([part for part in starts + parts if part not in said and part.replace("Python ", "%s") not in said], [])
        for name, words in (("HOLD", "this machine is on hold: "), ("NONE_TAKEN", index_queue.NONE_TAKEN), ("TAKEN_AGAIN", index_queue.TAKEN_AGAIN), ("HOLD_ENDED", hold.ENDED), ("TAKEN", index_queue.TAKEN)):
            self.assertIn('const %s: &str = "%s";' % (name, words), APP)

    def test_the_lines_of_a_download_and_of_a_lost_folder_are_the_ones_that_the_app_reads(self):
        said = (PACKAGE / "capability_index.py").read_text(encoding="utf-8")
        for line in ('say("fetching %s, %.1f GB" % (', 'say("  %s: %.1f of %.1f GB" % (', 'FOLDER_GONE = "the folder for models is gone,'):
            self.assertIn(line, said)
        self.assertIn('const FOLDER_GONE: &str = "the folder for models is gone";', APP)
        self.assertIn(re.search(r'\("([^"]+)", Why::FolderAway\)', table("REASONS"))[1], index_queue.FOLDER_AWAY)

    def test_every_benchmark_of_the_index_has_its_name_in_the_app(self):
        found = json.loads((ROOT / "runtime/capability_index" / (definition.CURRENT + ".json")).read_text(encoding="utf-8"))
        self.assertLessEqual({one["name"] for one in found["components"].values()}, set(re.findall(r'"([^"]+)"', table("BENCHMARKS").split("= &[")[1])))


class Hub(http.server.BaseHTTPRequestHandler):
    status, asked = 200, []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.asked.append((self.path, self.headers.get("Authorization"), body))
        status, answer = 200, {}
        if self.path.startswith("/v1/runners/"):
            answer = {"runner": {"runner_id": body.get("runner_id") or self.path.split("/")[3]}}
        elif self.path == "/v1/runs/claim":
            answer = {"run": None}
        elif self.path == "/v1/experimental-jobs/claim":
            status, answer = self.status, {"job": None} if self.status == 200 else {"detail": "no"}
        answer = json.dumps(answer).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(answer)))
        self.end_headers()
        self.wfile.write(answer)

    def log_message(self, *_args):
        pass


@unittest.skipIf(os.name == "nt", "the app does not offer this on Windows")
class CommandTests(unittest.TestCase):
    """The words that the app's own test pins, behind the ones that it starts every listener with."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name).resolve()
        (self.work / "models").mkdir()
        self.state = self.work / "config" / "index-jobs" / "runner_one"
        Hub.status, Hub.asked = 200, []
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hub)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.address = "http://127.0.0.1:%d" % server.server_address[1]

    more = {}  # what else is in the environment of what is started

    def start(self, *words, token=TOKEN):
        environment = {key: value for key, value in os.environ.items() if not key.startswith("INFERGRADE_")}
        environment.update(PYTHONPATH=str(PACKAGE.parent), PYTHONDONTWRITEBYTECODE="1", INFERGRADE_CONFIG_DIR=str(self.work / "config"),
                           INFERGRADE_HARNESS_CACHE_DIR=str(self.work / "cache"), **({"INFERGRADE_HUB_TOKEN": token} if token else {}), **self.more)
        process = subprocess.Popen([sys.executable, "-m", "infergrade.cli", *words], env=environment, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.addCleanup(process.communicate)
        self.addCleanup(process.kill)
        return process

    def listener(self, seen, *instead):
        """The app's listener until a line has `seen` in it: (the process, its lines so far). `local_container`, so that no runtime is set up."""
        process = self.start("start", "--api-url", self.address, "--worker-id", "runner_one", "--execution-mode", "local_container", "--poll-interval-seconds", "0.2",
                             "--state", str(self.state), *(instead or ("--files", str(self.work / "models"))))
        lines = []
        threading.Thread(target=lambda: lines.extend(iter(process.stderr.readline, "")), daemon=True).start()
        until = time.monotonic() + 60
        while time.monotonic() < until and not any(seen in line for line in lines):
            time.sleep(0.05)
        self.assertTrue(any(seen in line for line in lines), lines)
        return process, lines

    def asked(self, path):
        return [sent for sent in Hub.asked if sent[0] == path]

    def test_a_hub_that_does_not_give_them_is_said_in_words_that_the_app_knows_and_listening_goes_on(self):
        for status in (403, 404):
            with self.subTest(status):
                Hub.status = status
                Hub.asked.clear()
                process, lines = self.listener("(HTTP %d)" % status)
                self.assertTrue([line for line in lines if line.startswith(index_queue.NONE_TAKEN)])
                before, until = len(self.asked("/v1/runs/claim")), time.monotonic() + 30
                while len(self.asked("/v1/runs/claim")) < before + 3 and time.monotonic() < until:
                    time.sleep(0.05)
                self.assertGreaterEqual(len(self.asked("/v1/runs/claim")), before + 3)
                self.assertEqual([(sent[0], sent[1]) for sent in self.asked("/v1/experimental-jobs/claim")], [("/v1/experimental-jobs/claim", "Bearer " + TOKEN)])
                self.assertNotIn(TOKEN, "".join(lines))
                process.send_signal(signal.SIGINT)  # as the app stops it
                self.assertEqual(process.wait(timeout=30), 130)
                until = time.monotonic() + 10
                while lines[-1] != "Runner stopped, as it was asked to.\n" and time.monotonic() < until:
                    time.sleep(0.05)
                self.assertEqual(lines[-1], "Runner stopped, as it was asked to.\n")
                self.assertFalse([line for line in lines if "Traceback" in line or "KeyboardInterrupt" in line])

    def test_what_the_app_starts_a_listener_with_where_it_takes_none(self):
        self.assertIn('const WITHOUT: &str = "--no-capability-index";', APP)
        process = self.start("start", "--api-url", self.address, "--worker-id", "runner_one", "--execution-mode", "local_container", "--poll-interval-seconds", "0.2", "--no-capability-index")
        until = time.monotonic() + 60
        while len(self.asked("/v1/runs/claim")) < 3 and time.monotonic() < until:
            time.sleep(0.05)
        self.assertGreaterEqual(len(self.asked("/v1/runs/claim")), 3)
        self.assertEqual(self.asked("/v1/experimental-jobs/claim"), [])
        process.send_signal(signal.SIGINT)

    def test_a_hold_is_said_with_its_processes_and_the_apps_command_ends_it_while_the_listener_goes_on(self):
        self.assertTrue(cleanup_hold.write(self.state, self.work / "cache", "xjob-0123456789abcdef", "0" * 32, "something was left", [54321, 54322]))
        process, lines = self.listener("on hold")
        self.assertRegex(next(line for line in lines if "on hold" in line), r"^this machine is on hold: .* Check and end PID 54321, 54322 first\. ")
        self.assertEqual(self.asked("/v1/runs/claim") + self.asked("/v1/experimental-jobs/claim"), [])  # no job of either kind
        name = re.search("--clear-hold ([0-9a-f]{16}) --state ", next(line for line in lines if "on hold" in line))[1]  # as the app reads it
        ended = self.start("experimental-worker", "--clear-hold", name, "--state", str(self.state), token=None)
        self.assertEqual((ended.communicate(timeout=60) and ended.returncode, cleanup_hold.present(self.state, self.work / "cache")), (0, False))
        until = time.monotonic() + 30
        while not self.asked("/v1/runs/claim") and time.monotonic() < until:
            time.sleep(0.05)
        self.assertTrue(self.asked("/v1/runs/claim"))
        self.assertIn(hold.ENDED + "\n", lines)
        self.assertIsNone(process.poll())
        process.send_signal(signal.SIGINT)
        process.wait(timeout=30)

    def test_a_restart_with_a_hold_and_without_the_drive_runs_no_ordinary_job_and_says_so(self):
        self.assertTrue(cleanup_hold.write(self.state, self.work / "cache", "xjob-0123456789abcdef", "0" * 32, "something was left", [54321]))
        process, lines = self.listener("on hold", "--no-capability-index")
        time.sleep(1)
        self.assertEqual(self.asked("/v1/runs/claim") + self.asked("/v1/experimental-jobs/claim"), [])
        # Something is added after the person was shown the first: the app's command ends neither, and names both.
        shown = cleanup_hold.look(self.state, self.work / "cache").name
        self.assertTrue(cleanup_hold.write(self.state, self.work / "cache", "xjob-0123456789abcdef", "1" * 32, "something was left", [54321]))
        ended = self.start("experimental-worker", "--clear-hold", shown, "--state", str(self.state), token=None)
        _out, err = ended.communicate(timeout=60)
        self.assertEqual(ended.returncode, 3)
        self.assertRegex(err, r"(?m)^this machine is on hold: .*--clear-hold %s --state " % cleanup_hold.look(self.state, self.work / "cache").name)
        self.assertTrue(cleanup_hold.present(self.state, self.work / "cache"))
        process.send_signal(signal.SIGINT)

    def test_what_the_app_starts_gives_its_helpers_no_token_whichever_jobs_it_takes(self):
        """The app's own words, its token in the environment, and stand-ins for the two llama.cpp programs that the setup looks at first."""
        saw, program = self.work / "saw", self.work / "llama"
        program.write_text("#!/bin/sh\nenv | grep -c 'INFERGRADE_[A-Z]*_TOKEN' >> %s\necho 'version: 1'\n" % saw)
        program.chmod(0o755)
        for words in ((), ("--files", str(self.work / "models")), ("--no-capability-index",)):
            for run_token in ({}, {"INFERGRADE_RUN_TOKEN": "a-token-of-one-run"}):
                with self.subTest(words=words, run_token=bool(run_token)), mock.patch.object(self, "more", {**run_token, "INFERGRADE_LLAMA_CPP_CLI": str(program), "INFERGRADE_LLAMA_CPP_SERVER": str(program)}):
                    Hub.asked.clear()
                    saw.unlink(missing_ok=True)
                    process = self.start("start", "--api-url", self.address, "--worker-id", "runner_one", "--execution-mode", "local_native", "--poll-interval-seconds", "0.2", "--state", str(self.state), *words)
                    if run_token:  # refused before a helper was started and before the Hub was asked
                        _out, err = process.communicate(timeout=60)
                        self.assertEqual((process.returncode, saw.exists(), Hub.asked), (1, False, []))
                        self.assertIn("INFERGRADE_RUN_TOKEN is set", err)
                        self.assertNotIn("a-token", err)
                        continue
                    until = time.monotonic() + 60
                    while not self.asked("/v1/runs/claim") and time.monotonic() < until:
                        time.sleep(0.05)
                    process.send_signal(signal.SIGINT)
                    process.wait(timeout=30)
                    self.assertEqual(set(saw.read_text().split()), {"0"})
                    self.assertEqual({sent for _path, sent, _body in Hub.asked}, {"Bearer " + TOKEN})


if __name__ == "__main__":
    unittest.main()
