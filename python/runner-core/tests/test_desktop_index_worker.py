"""The desktop app's index worker, from the worker's side: the command that the app starts, against a stand-in Hub on this machine.

The app reads the worker's lines and shows words of its own (`apps/desktop-runner/src-tauri/src/index_worker.rs`). These tests hold the two together.
Nothing is fetched and no model runs.
"""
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

from infergrade import capability_index_definition as definition
from infergrade import cleanup_hold
from infergrade import experimental_jobs as jobs
from infergrade import transport

PACKAGE = Path(jobs.__file__).parent
ROOT = PACKAGE.parents[3]
APP = (ROOT / "apps/desktop-runner/src-tauri/src/index_worker.rs").read_text(encoding="utf-8")
TOKEN = "a-token-of-this-test"


def table(name):
    start = APP.index("const %s" % name)
    return APP[start:APP.index("];", start)]


class WordsTests(unittest.TestCase):
    def test_the_app_looks_for_words_that_the_worker_says(self):
        said = "".join((PACKAGE / name).read_text(encoding="utf-8") for name in ("experimental_jobs.py", "capability_index.py", "public_harness.py"))
        starts = [start for name in ("SENTENCES", "ENDINGS") for start in re.findall(r'\(\s*"([^"]+)",\s*"[^"]+",?\s*\)', table(name))]
        self.assertGreater(len(starts), 9)
        self.assertEqual([start for start in starts if start not in said], [])
        self.assertIn('"this machine is on hold: ', APP)
        self.assertTrue(transport.RUNNER_TOKEN_INVALID_MESSAGE.startswith(re.search(r'starts_with\("(Runner token[^"]+)"\)', APP)[1]))

    def test_every_benchmark_of_the_index_has_its_name_in_the_app(self):
        found = json.loads((ROOT / "runtime/capability_index" / (definition.CURRENT + ".json")).read_text(encoding="utf-8"))
        self.assertEqual(set(re.findall(r'"([^"]+)"', table("BENCHMARKS").split("= &[")[1])), {one["name"] for one in found["components"].values()})


class Hub(http.server.BaseHTTPRequestHandler):
    status, asked = 200, []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.asked.append((self.path, self.headers.get("Authorization"), body))
        answer = json.dumps({"job": None} if self.status == 200 else {"detail": "no"}).encode()
        self.send_response(self.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(answer)))
        self.end_headers()
        self.wfile.write(answer)

    def log_message(self, *_args):
        pass


@unittest.skipIf(os.name == "nt", "the app does not offer this on Windows")
class CommandTests(unittest.TestCase):
    """The very command line that the app's own test pins."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name).resolve()
        (self.work / "models").mkdir()
        self.state = self.work / "index-worker" / "runner_one"
        Hub.status, Hub.asked = 200, []
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hub)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.address = "http://127.0.0.1:%d" % server.server_address[1]

    def start(self, *words, token=TOKEN):
        environment = {key: value for key, value in os.environ.items() if not key.startswith("INFERGRADE_")}
        environment.update(PYTHONPATH=str(PACKAGE.parent), PYTHONDONTWRITEBYTECODE="1", INFERGRADE_CONFIG_DIR=str(self.work / "config"),
                           INFERGRADE_HARNESS_CACHE_DIR=str(self.work / "cache"), **({"INFERGRADE_HUB_TOKEN": token} if token else {}))
        process = subprocess.Popen([sys.executable, "-m", "infergrade.cli", *words], env=environment, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        return process

    def worker(self):
        return self.start("experimental-worker", "--capability-index", "--files", str(self.work / "models"), "--state", str(self.state), "--api-url", self.address)

    def test_a_hub_that_has_it_switched_off_ends_the_worker_with_the_words_that_the_app_knows(self):
        for status in (403, 404):  # not for this account, and not in this Hub
            with self.subTest(status):
                Hub.status = status
                Hub.asked.clear()
                process = self.worker()
                _out, err = process.communicate(timeout=60)
                self.assertEqual((process.returncode, err.splitlines()[-1]), (2, "error: the Hub refused the claim (HTTP %d)" % status))
                self.assertEqual([(path, sent) for path, sent, _body in Hub.asked], [("/v1/experimental-jobs/claim", "Bearer " + TOKEN)])
                self.assertNotIn(TOKEN, _out + err)

    def test_it_waits_and_a_ctrl_c_ends_it_in_order(self):
        process = self.worker()
        lines = []
        reader = threading.Thread(target=lambda: lines.extend(iter(process.stderr.readline, "")), daemon=True)
        reader.start()
        until = time.monotonic() + 60
        while time.monotonic() < until and not any(line.startswith("waiting") for line in lines):
            time.sleep(0.05)
        # On a machine that is busy with another server it says so. The app shows either.
        self.assertTrue(any(line.startswith("waiting") for line in lines), lines)
        self.assertEqual(Hub.asked[0][2]["types"], ["capability-index"])
        process.send_signal(signal.SIGINT)
        self.assertEqual(process.wait(timeout=30), 130)
        reader.join(10)

    def test_a_hold_is_said_with_its_processes_and_only_the_command_of_the_app_ends_it(self):
        self.assertTrue(cleanup_hold.write(self.state, self.work / "cache", "xjob-0123456789abcdef", "0" * 32, "something was left", [54321, 54322]))
        for _ in range(2):  # a restart changes nothing
            process = self.worker()
            _out, err = process.communicate(timeout=60)
            self.assertEqual(process.returncode, 2)
            self.assertRegex(err.splitlines()[-1], r"^error: this machine is on hold: .* Check and end PID 54321, 54322 first\. ")
        self.assertEqual(Hub.asked, [])
        process = self.start("experimental-worker", "--clear-hold", "--state", str(self.state), token=None)
        self.assertEqual((process.communicate(timeout=60) and process.returncode, cleanup_hold.present(self.state, self.work / "cache")), (0, False))
        self.assertEqual(Hub.asked, [])


if __name__ == "__main__":
    unittest.main()
