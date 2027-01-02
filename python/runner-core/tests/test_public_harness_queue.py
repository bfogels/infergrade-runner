"""One queue: several benchmarks of a run at one server, with a stand-in server and a stand-in harness. No real model, harness or network is used."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import hashlib
import http.client
import io
import json
from pathlib import Path
import signal
import tempfile
import threading
import time
import unittest
from unittest import mock

from infergrade import public_harness as lane
from infergrade import public_harness_compare as compare
from infergrade import public_harness_queue as queue
from infergrade import public_harness_sandbox as sandbox
from own_harness_cache import use_own_harness_cache
from test_public_harness import FAKE_HARNESS, make_request
import own_python


def setUpModule():
    use_own_harness_cache()


# The lane's stand-in harness, asking as many at once as its command says, as the real ones do, and giving up after the silence that it is told.
ONE_BY_ONE, THEN = "for i, row in enumerate(rows):\n    if i in done: continue\n", 'if Path(sys.argv[0]).with_name("fail").exists(): sys.exit(1)\n'
HARNESS = FAKE_HARNESS.replace(ONE_BY_ONE, "def ask(i, row):\n    if i in done: return\n").replace(
    '{"Content-Type": "application/json"})))', '{"Content-Type": "application/json"}), timeout=settings["timeout"]))').replace(
    THEN, "from concurrent.futures import ThreadPoolExecutor\nwith ThreadPoolExecutor(int(arg('--eval-batch-size'))) as pool: list(pool.map(ask, range(len(rows)), rows))\n" + THEN)
FIRST, SECOND, THIRD = "ifbench-30-v1", "ifbench-batch-2-v1", "ifbench-batch-3-v1"


def logged(task, tokens, milliseconds, slot=0, temperature="0.600"):
    """What llama-server b13368 writes about one question, at --verbosity 4."""
    return ("0.05.1 I slot launch_slot_: id  %d | task -1 | sampler chain: logits -> temp-ext -> dist \n"
            "0.05.1 I slot launch_slot_: id  %d | task -1 | sampler params: \n\trepeat_last_n = 64, repeat_penalty = 1.000\n\ttop_k = 0, temp = %s\n"
            "0.05.1 I slot launch_slot_: id  %d | task %d | processing task, is_child = 0\n"
            "0.08.5 I slot print_timing: id  %d | task %d | n_gen =    145, tg =  47.79 t/s, tg_3s =  48.13 t/s\n"
            "1.22.2 I slot print_timing: id  %d | task %d | prompt eval time =     492.91 ms /   166 tokens (    2.97 ms per token,   336.78 tokens per second)\n"
            "1.22.2 I slot print_timing: id  %d | task %d |        eval time = %10.2f ms / %5d tokens (   19.86 ms per token,    50.34 tokens per second)\n" % (
                slot, slot, temperature, *(slot, task) * 4, milliseconds, tokens)).encode()


class LogTests(unittest.TestCase):
    START = b"load_tensors: offloaded 10/10 layers to GPU\n0.05.0 I srv  llama_server: model loaded\n"

    def test_a_benchmarks_part_holds_the_start_and_its_own_questions_alone(self):
        other = b"1.0 I srv  update_slots: all slots are idle\n"
        log = self.START + logged(0, 100, 5000.12) + logged(7, 100, 5000.47, 1, "0.900") + other + logged(9, 41, 77.0)
        part = queue.own_part(log, [{"n": 100, "ms": 5000.123}, {"n": 41, "ms": 77.0}])
        self.assertEqual(part, self.START + logged(0, 100, 5000.12) + other + logged(9, 41, 77.0))
        # Found by length and time together: the other question of 100 tokens has its own sampler's lines.
        self.assertEqual(queue.own_part(log, [{"n": 100, "ms": 5000.468}]), self.START + logged(7, 100, 5000.47, 1, "0.900") + other)
        self.assertEqual(queue.own_part(log, [{"n": 100, "ms": 6000.0}, {"n": None, "ms": None}]), self.START + other)

    def test_replies_a_hundredth_of_a_millisecond_apart_each_keep_a_line(self):
        # An answer gives a reply's time in microseconds and the log in hundredths of a millisecond. Here the answers say 40.015, 40.025 and 40.035 ms and the
        # log 40.02, 40.03 and 40.04, as the stand-in server writes them. Each line but the last is as far from the next reply as from its own, and nearer to
        # the next one by the last bit of a subtraction.
        times = (40.0153, 40.0253, 40.0353)
        lines = [logged(task, 60, took, task) for task, took in enumerate(times)]
        replies = [{"n": 60, "ms": round(took, 3)} for took in times]
        other = logged(9, 60, 77.0)  # of another benchmark
        for some in (replies, replies[::-1], replies[:2]):
            mine = b"".join(line for line, reply in zip(lines, replies) if reply in some)
            self.assertEqual(queue.own_part(self.START + b"".join(lines) + other, some), self.START + mine, some)
        # A reply whose line the log does not have yet stays without one, and takes nobody else's.
        self.assertEqual(queue.own_part(self.START + lines[0] + lines[1] + other, replies), self.START + lines[0] + lines[1])
        # As llama-server writes them, from the one number that its answer has: 5000.005 and 5000.015 ms, where the second reply's answer was read first.
        one, two = logged(7, 300, 5000.005), logged(8, 300, 5000.015, 1)
        self.assertEqual(queue.own_part(self.START + one + two, [{"n": 300, "ms": 5000.015}, {"n": 300, "ms": 5000.005}]), self.START + one + two)

    def test_the_lines_of_two_places_that_start_together_are_told_apart(self):
        one, two = logged(3, 10, 1.5, 0).splitlines(True), logged(4, 11, 1.5, 1).splitlines(True)
        self.assertEqual(queue.own_part(self.START + b"".join(one[:4] + two[:4] + one[4:5] + two[4:] + one[5:]), [{"n": 11, "ms": 1.5}]), self.START + b"".join(two))

    def test_each_start_of_the_server_is_a_part_of_its_own(self):
        with tempfile.TemporaryDirectory() as directory:
            folder, private = Path(directory) / "queue", Path(directory) / "private"
            folder.mkdir()
            private.mkdir()
            first, second = self.START + logged(0, 5, 2.0) + logged(1, 6, 3.0), self.START + logged(0, 5, 2.0)
            (folder / queue.LOG).write_bytes(first + second)
            (folder / queue.STARTS).write_text(json.dumps({"starts": [0, len(first)], "asked": []}))
            rows = [{"server": 0}, {"at_server": 0, "n": 6, "ms": 3.0}, {"server": len(first)}, {"at_server": len(first), "n": 5, "ms": 2.0}]
            (private / queue.RECORD).write_text("".join(json.dumps(row) + "\n" for row in rows))
            self.assertEqual(queue.own_log(folder, private), self.START + logged(1, 6, 3.0) + second)
            (folder / queue.STARTS).unlink()
            with self.assertRaisesRegex(lane.HarnessError, "record of its server is missing"):
                queue.own_log(folder, private)


class SpeedTests(unittest.TestCase):
    def test_the_draining_begins_after_the_last_moment_with_every_place_busy(self):
        def reply(began, ended, tokens, server=0):
            return {"at_server": server, "began": began, "ended": ended, "n": tokens, "ms": (ended - began) * 1000, "waited": 0.0}
        rows = [reply(100, 110, 100), reply(100, 104, 40), reply(104, 108, 40), {"server": 0}, {"at_server": 0, "n": None, "ms": None, "began": 1, "ended": 2, "waited": 1.0}]
        found = queue.speed(rows, 2)
        self.assertEqual(found, {"whole": {"seconds": 10.0, "output_tokens": 180, "tokens_per_second": 18.0}, "full": {"seconds": 8.0, "output_tokens": 160, "tokens_per_second": 20.0},
                                 "draining": {"seconds": 2.0, "output_tokens": 20, "tokens_per_second": 10.0}})
        # A second start of the server hours later adds its own time and not the hours between.
        self.assertEqual(queue.speed([*rows, reply(9000, 9010, 50, 77)], 2)["whole"], {"seconds": 20.0, "output_tokens": 230, "tokens_per_second": 11.5})
        self.assertEqual(queue.speed([], 2)["whole"], {"seconds": 0.0, "output_tokens": 0, "tokens_per_second": None})
        one = queue.figures(rows)
        self.assertEqual((one["replies"], one["output_tokens"], one["writing_seconds"], one["tokens_per_second_of_one_question"], one["longest_wait_seconds"]), (3, 180, 18.0, 10.0, 1.0))


class Upstream(threading.Thread):
    """A server that answers when it is told to, and keeps the bytes that it was sent."""

    def __init__(self):
        super().__init__(daemon=True)
        self.bodies, self.go, self.left, self.running, self.most = [], threading.Event(), [], 0, 0
        outer, lock = self, threading.Lock()

        class Handler(lane.http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                with lock:
                    outer.bodies.append((self.path, body, self.headers.get("Authorization")))
                    outer.running += 1
                    outer.most = max(outer.most, outer.running)
                while not outer.go.wait(0.05):
                    if queue._hung_up(self.connection):
                        outer.left.append(body)
                        break
                with lock:
                    outer.running -= 1
                data = b'{"choices": [{"message": {"content": "\\u00e9"}}],  "timings": {"predicted_n": 7, "predicted_ms": 12.345}}'
                with contextlib.suppress(OSError):
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

            def log_message(self, *_args):
                pass
        self.server = lane.http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True

    def run(self):
        self.server.serve_forever(0.05)


class DoorTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.upstream = Upstream()
        self.upstream.start()
        self.addCleanup(self.upstream.server.server_close)
        self.addCleanup(self.upstream.server.shutdown)
        self.addCleanup(self.upstream.go.set)
        self.queue = queue.Queue(Path(temporary.name), 1)
        self.queue.address = "http://127.0.0.1:%d" % self.upstream.server.server_address[1]
        for order in range(2):
            (Path(temporary.name) / str(order) / "private").mkdir(parents=True)
            self.queue.benchmarks.append(queue.Benchmark(self.queue, order, str(order), {}, Path(temporary.name) / str(order)))
        self.ports = []
        for one in self.queue.benchmarks:
            self.ports.append(lane._free_port())
            held = one.listens(self.ports[-1])
            held.__enter__()
            self.addCleanup(held.__exit__, None, None, None)
        for name, value in (("TELL_SECONDS", 0.2), ("LOOK_SECONDS", 0.05)):
            patch = mock.patch.object(queue, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def ask(self, order, body=b'{"messages": [],  "x": "\xc3\xa9"}', timeout=30.0, path="/v1/chat/completions"):
        connection = http.client.HTTPConnection("127.0.0.1", self.ports[order], timeout=timeout)
        connection.request("POST", path, body=body, headers={"Authorization": "Bearer none"})
        return connection

    def until(self, true, seconds=10):
        end = time.monotonic() + seconds
        while not true():
            self.assertLess(time.monotonic(), end)
            time.sleep(0.01)

    def test_a_question_and_its_answer_pass_byte_for_byte_and_only_numbers_are_kept(self):
        self.upstream.go.set()
        body = b'{"messages": [{"role":"user","content":"\xc3\xa9 \\u00e9"}],   "seed": 1}'
        with contextlib.closing(self.ask(0, body)) as connection:
            answer = connection.getresponse()
            self.assertEqual((answer.status, answer.read()), (200, b'{"choices": [{"message": {"content": "\\u00e9"}}],  "timings": {"predicted_n": 7, "predicted_ms": 12.345}}'))
        self.assertEqual(self.upstream.bodies, [("/v1/chat/completions", body, "Bearer none")])
        row = queue._records(self.queue.benchmarks[0].private)[0]
        self.assertEqual((row["n"], row["ms"], sorted(row)), (7, 12.345, ["at_server", "began", "ended", "ms", "n", "prompt_ms", "prompt_n", "waited"]))
        with contextlib.closing(self.ask(0, b'{"messages": [], "stream": true}')) as connection:
            self.assertEqual(connection.getresponse().status, 400)

    def test_only_a_known_kind_of_answer_is_named_in_the_header(self):
        for kind, sent in ((queue.KINDS[1], queue.KINDS[1]), ("text/plain\r\nX-Made-Up: 1", "application/octet-stream")):
            door = queue._Handler.__new__(queue._Handler)
            door.request_version, door.requestline, door.wfile = "HTTP/1.1", "", io.BytesIO()
            door.reply(200, b"{}", kind)
            head = door.wfile.getvalue().split(b"\r\n\r\n")[0].decode()
            self.assertIn("\r\nContent-Type: %s\r\n" % sent, head)
            self.assertNotIn("X-Made-Up", head)

    def test_waiting_longer_than_the_harness_waits_for_a_silence_ends_no_request(self):
        first = self.ask(0)
        self.until(lambda: self.upstream.bodies)
        second = self.ask(1, timeout=1.0)  # this client gives up after one second without a byte
        answers = []
        reading = threading.Thread(target=lambda: answers.append(second.getresponse().status))
        reading.start()
        time.sleep(2.5)
        self.assertEqual((len(self.upstream.bodies), answers), (1, []))  # the server has one place, and the second question is still outside
        self.upstream.go.set()
        reading.join()
        self.assertEqual((first.getresponse().status, answers, self.upstream.most), (200, [200], 1))
        self.assertGreater(queue._records(self.queue.benchmarks[1].private)[0]["waited"], 2.0)
        first.close()
        second.close()

    def test_the_benchmark_that_began_first_goes_first(self):
        held = [self.ask(0, b'{"n": 0}')]
        self.until(lambda: self.upstream.bodies)
        for order, number in ((1, 1), (1, 2), (0, 3)):
            held.append(self.ask(order, b'{"n": %d}' % number))
            self.until(lambda: len(self.queue.door.waiting) == len(held) - 1)  # noqa: B023
        self.upstream.go.set()
        for connection in held:
            self.assertEqual(connection.getresponse().status, 200)
            connection.close()
        self.assertEqual([json.loads(body)["n"] for _, body, _ in self.upstream.bodies], [0, 3, 1, 2])

    def test_a_harness_that_hangs_up_gives_its_place_back_and_the_server_is_told(self):
        first = self.ask(0)
        self.until(lambda: self.upstream.bodies)
        waiting = self.ask(1)
        self.until(lambda: self.queue.door.waiting)
        waiting.close()
        self.until(lambda: not self.queue.door.waiting)
        first.close()
        self.until(lambda: self.upstream.left and self.queue.door.free == 1)
        self.assertEqual(len(self.upstream.bodies), 1)

    def test_what_ends_after_the_harness_is_gone_is_not_added_to_the_record(self):
        one = self.queue.benchmarks[0]
        with one.listens(lane._free_port()):
            pass
        one.note({"at_server": 0, "n": 1, "ms": 1.0})
        self.assertEqual(queue._records(one.private), [])

    def test_the_relay_for_programs_waits_for_its_turn_too_and_says_so_to_the_harness(self):
        first = self.ask(0)
        self.until(lambda: self.upstream.bodies)
        one = self.queue.benchmarks[1]
        kept = one.private / sandbox.REPLIES
        with mock.patch.object(sandbox.lcb, "sent_digest", lambda messages: "d" * 64), sandbox.relay(one.server, kept, 30, turn=one.turn) as base:
            asked = lane.urllib.parse.urlsplit(base)
            connection = http.client.HTTPConnection(asked.hostname, asked.port, timeout=1.0)
            connection.request("POST", asked.path + "/chat/completions", body=b'{"messages": []}')
            answers = []
            reading = threading.Thread(target=lambda: answers.append(json.loads(connection.getresponse().read())))
            reading.start()
            time.sleep(2.0)
            self.upstream.go.set()
            reading.join()
            connection.close()
        self.assertEqual(answers[0]["choices"][0]["message"]["content"], sandbox.PLACEHOLDER)
        self.assertEqual([row["n"] for row in queue._records(one.private)], [7])
        first.close()


class QueueTests(unittest.TestCase):
    def setUp(self):
        for text in (ONE_BY_ONE, THEN, '{"Content-Type": "application/json"})))'):
            self.assertEqual(FAKE_HARNESS.count(text), 1)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name).resolve()
        self.home, self.said = self.work / "home", []
        self.python = self.home / "venv/bin/python"
        self.python.parent.mkdir(parents=True)
        self.python.write_text(HARNESS % own_python.LINE)
        self.python.chmod(0o755)
        rows = [{"key": str(n), "prompt": "question %d." % n} for n in range(24)]
        data = self.home / "scorers/ifbench/data.jsonl"
        data.parent.mkdir(parents=True)
        data.write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.panels = {name: {"panel_id": name, "benchmark": "ifbench", "harness": "evalscope", "dataset": {"file": "data.jsonl", "rows": 24}, "item_ids": [str(n) for n in part],
                              "rows_sha256": hashlib.sha256("".join(lane._canonical_row(rows[n]) for n in part).encode()).hexdigest()}
                       for name, part in ((FIRST, range(8)), (SECOND, range(8, 16)), (THIRD, range(16, 24)))}
        for name, value in (("harness_home", mock.Mock(return_value=self.home)), ("load_panel", lambda name: self.panels[name]), ("readiness_problem", mock.Mock(return_value=None)),
                            ("competing_benchmark", mock.Mock(return_value=False)), ("verify_prepared", lambda *_: {"package": "evalscope", "version": "x"})):
            patch = mock.patch.object(lane, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def request(self, places=3, **behavior):
        return {**make_request(self.work, tasks=True, **{"delay": 0.05, **behavior}), "concurrency": places}

    def ask(self, request, panels=(FIRST, SECOND, THIRD), **options):
        return queue.run([(name, {**request, "panel": name}, self.work / "runs" / name) for name in panels], self.work / "queue", self.work / "cache",
                         say=self.said.append, poll_seconds=0.05, **options)

    def sent(self):
        return [json.loads(line) for line in (self.work / "model.gguf.requests").read_text().splitlines()]

    def rescore(self, panel):
        def saved(_home, private, *_rest):
            return [item["scores"] or {} for item in lane._load(private.parent / "report.json")["items"]]

        def authors(_home, private, *_rest):
            return {name: [item["scores"][name] for item in lane._load(private.parent / "report.json")["items"]] for name in lane.METRICS["ifbench"]}
        with mock.patch.object(lane, "_regrade_evalscope", saved), mock.patch.object(lane, "_authors_grades", authors):
            return lane.rescore(self.work / "runs" / panel, self.work / "cache")

    def test_the_benchmarks_share_one_server_and_each_keeps_a_whole_run_of_its_own(self):
        ended = self.ask(self.request())
        self.assertEqual({name: report["state"] for name, report in ended.items()}, dict.fromkeys((FIRST, SECOND, THIRD), "complete"), ended)
        log = (self.work / "queue" / queue.LOG).read_bytes()
        self.assertEqual((log.count(b"offloaded 10/10"), log.count(b" eval time ")), (1, 48))  # one start, and a prompt's and a reply's line for each question
        for name, report in ended.items():
            attempt = report["attempts"][0]
            self.assertEqual((attempt["outcome"], attempt["server_logged"]["generations"], len(report["items"])), ("finished", 8, 8))
            self.assertEqual((report["identity"]["one_queue"], report["identity"]["concurrency"] if "concurrency" in report["identity"] else 3, "observed" in report), (True, 3, False))
            self.assertEqual((report["one_queue"]["replies"], report["one_queue"]["asked_with"]), (8, [other for other in ended if other != name]))
            self.assertEqual(self.rescore(name)["harness_regrade_identical"], True)
        with self.assertRaisesRegex(lane.HarnessError, "asked in one queue with other benchmarks"):
            compare.load(self.work / "runs" / FIRST)
        # What was asked is what an ordinary run asks, and nothing was asked twice.
        asked = self.sent()
        self.assertEqual(sorted(body["messages"][0]["content"] for body in asked), sorted("question %d." % n for n in range(24)))
        (self.work / "model.gguf.requests").unlink()
        lane.run({**self.request(), "panel": FIRST}, self.work / "alone", self.work / "cache", poll_seconds=0.05)
        self.assertEqual(sorted(map(json.dumps, self.sent())), sorted(json.dumps(body) for body in asked if body["messages"][0]["content"] in {"question %d." % n for n in range(8)}))
        alone, together = lane._load(self.work / "alone/report.json")["identity"], ended[FIRST]["identity"]
        self.assertEqual(sorted(name for name in {*alone, *together} if alone.get(name) != together.get(name)), ["one_queue", "port", "runner"])
        speed = lane._load(self.work / "queue" / queue.SPEED)
        self.assertEqual((speed["places"], speed["whole"]["output_tokens"]), (3, 24 * 60))

    def test_the_next_harness_starts_while_the_last_long_question_is_still_written(self):
        ended = self.ask(self.request(delays=[["question 7.", 2.0]]), panels=(FIRST, SECOND))
        self.assertEqual([report["state"] for report in ended.values()], ["complete"] * 2)
        first, second = (queue._records(self.work / "runs" / name / "private")[1:] for name in (FIRST, SECOND))
        self.assertLess(max(row["ended"] for row in second), max(row["ended"] for row in first), "the second benchmark is done before the first one's long reply")

    def test_replies_a_hundredth_of_a_millisecond_apart_leave_their_benchmark_complete(self):
        # Two replies of one benchmark took 40.0153 and 40.0253 ms: the answers say 40.015 and 40.025, the log 40.02 and 40.03. The second one ends later, so
        # the log has the lines in that order, and the first line is as near to the second reply. Every other reply takes 50 ms and more.
        ended = self.ask(self.request(took=[["question 9.", 40.0153], ["question 10.", 40.0253]], delays=[["question 10.", 0.3]]), panels=(FIRST, SECOND))
        self.assertEqual([(report["state"], report["attempts"][0]["outcome"], report["attempts"][0]["server_logged"]["generations"]) for report in ended.values()],
                         [("complete", "finished", 8)] * 2)
        own = (self.work / "runs" / SECOND / "private" / queue.LOG).read_bytes()
        self.assertEqual([own.count(b"eval time = %10.2f ms /    60 tokens" % took) for took in (40.02, 40.03)], [1, 1])

    def test_a_run_whose_questions_wait_longer_than_the_harnesses_limit_loses_none_and_asks_none_twice(self):
        request, held = self.request(), threading.Event()
        request["limits"]["request_timeout_seconds"] = 5  # the shortest that a request may name. This harness gives up a silence after it, as the real ones do
        enter = queue.Door.enter

        def closed_for_a_while(door, order, connection):
            with door.changed:
                first, door.held = not getattr(door, "held", False), True
                door.free -= 3 if first else 0  # every place is taken before the first question can have one
            if first:
                def give_back():
                    for _ in range(3):
                        door.leave()
                    held.set()
                timer = threading.Timer(7, give_back)
                timer.daemon = True
                timer.start()
            return enter(door, order, connection)
        with mock.patch.object(queue.Door, "enter", closed_for_a_while):
            ended = self.ask(request, panels=(FIRST, SECOND))
        self.assertTrue(held.is_set())
        self.assertEqual([(report["state"], len(report["attempts"])) for report in ended.values()], [("complete", 1)] * 2)
        self.assertGreater(ended[FIRST]["one_queue"]["longest_wait_seconds"], 6)
        self.assertEqual(sorted(body["messages"][0]["content"] for body in self.sent()), sorted("question %d." % n for n in range(16)))

    def test_a_stop_reaches_every_benchmark_and_the_same_call_continues(self):
        def after_some():
            while not (self.work / "model.gguf.requests").is_file() or len(self.sent()) < 9:
                time.sleep(0.01)
            lane.os.kill(lane.os.getpid(), signal.SIGTERM)
        stop = threading.Thread(target=after_some, daemon=True)
        stop.start()
        ended = self.ask(self.request(delay=0.3))
        stop.join()
        done = {name for name, report in ended.items() if isinstance(report, dict) and report["state"] == "complete"}
        self.assertLess(len(done), 3)
        self.assertIn("interrupted", [report["attempts"][-1]["outcome"] for report in ended.values() if isinstance(report, dict)])
        rest = [name for name in (FIRST, SECOND, THIRD) if name not in done]
        again = self.ask(self.request(delay=0.3), panels=rest)
        self.assertEqual([isinstance(report, dict) and report["state"] for report in again.values()], ["complete"] * len(rest), again)
        for name in (FIRST, SECOND, THIRD):
            report = lane._load(self.work / "runs" / name / "report.json")
            self.assertEqual(len({item["item_id"] for item in report["items"]}), 8)
            self.assertTrue(self.rescore(name)["harness_regrade_identical"])
        self.assertEqual(len(lane._load(self.work / "queue" / queue.STARTS)["starts"]), 2)

    def test_in_a_queue_too_every_saved_answer_has_its_prompt_counted_when_it_stops_and_when_it_is_continued(self):
        quoted = {"source": "https://huggingface.co/org/model/blob/%s/README.md" % ("a" * 40), "settings": {"temperature": 0.6}}
        # The last question of the first benchmark is not answered before the run is stopped, however long anything takes: so that benchmark is stopped with
        # some of its answers and not all. The stop comes once it has saved one and the second benchmark, whose first question is the ninth, is asked too.
        gate = self.work / "stopped"
        request = {**self.request(delay=0.3, thinks=True, counts=[5, 6], holds=[["question 7.", str(gate)]]), "protocol": "reference_v1", "sampler": quoted}

        def saved():
            return sum(len(lane._jsonl(path)) for path in (self.work / "runs" / FIRST / "private/harness").rglob("*_default.jsonl") if "predictions" in path.parts)

        def after_some():
            while not (self.work / "model.gguf.requests").is_file() or len(self.sent()) < 9 or not saved():
                time.sleep(0.01)
            lane.os.kill(lane.os.getpid(), signal.SIGTERM)
        stop = threading.Thread(target=after_some, daemon=True)
        stop.start()
        stopped = {name: report for name, report in self.ask(request).items() if isinstance(report, dict)}
        stop.join()
        gate.touch()
        self.assertEqual(sum("output_tokens" in item for item in stopped[FIRST]["items"]) in range(1, 8), True, stopped[FIRST]["attempts"])
        again = self.ask(request, panels=[name for name in (FIRST, SECOND, THIRD) if (stopped.get(name) or {}).get("state") != "complete"])
        partial = 0
        for report in [*stopped.values(), *again.values()]:
            answered = sum("output_tokens" in item for item in report["items"])
            partial += 0 < answered < 8
            self.assertEqual(report["attempts"][-1].get("prompts_as_rendered"), dict.fromkeys(("questions", "as_rendered", "told_apart"), answered) if answered else None)
        self.assertGreater(partial, 0)
        self.assertEqual({report["state"] for report in again.values()}, {"complete"})

    def test_a_killed_runner_leaves_folders_that_the_same_call_continues(self):
        self.ask(self.request(), panels=(FIRST, SECOND))
        folder = self.work / "runs" / FIRST
        # As SIGKILL leaves it: the last record on disk says "running", three replies are not saved, and the benchmark's own log was never written to its end.
        record = lane._load(folder / "run.json")
        record.update(state="incomplete")
        record["attempts"][0]["outcome"] = "running"
        (folder / "run.json").write_text(json.dumps(record))
        for path in (folder / "private/harness").rglob("*_default.jsonl"):
            if "predictions" in path.parts:
                path.write_text("".join(path.read_text().splitlines(True)[:5]))
        (folder / "private/server.log").write_bytes(b"")
        with (folder / "private" / queue.RECORD).open("a") as half:
            half.write('{"at_server": 0, "n"')
        ended = self.ask(self.request(), panels=(FIRST,))
        report = ended[FIRST]
        self.assertEqual((report["state"], [attempt["outcome"] for attempt in report["attempts"]], [attempt["server_logged"]["generations"] for attempt in report["attempts"]]),
                         ("complete", ["killed", "finished"], [8, 3]), report)
        self.assertTrue(self.rescore(FIRST)["harness_regrade_identical"])

    def test_programs_that_may_still_run_stop_every_other_benchmark(self):
        plain = lane._run_locked

        def run_locked(request, *given, lent=None, **named):
            if lent.name == SECOND:
                lent.begins(8)
                raise lane.CleanupUnconfirmed("a program may still run", [500])
            return plain(request, *given, lent=lent, **named)
        with mock.patch.object(lane, "_run_locked", run_locked):
            ended = self.ask(self.request(delay=0.3))
        self.assertIsInstance(ended[SECOND], lane.CleanupUnconfirmed)
        self.assertEqual((ended[SECOND].pids, ended[THIRD]), ([500], None))
        self.assertEqual(ended[FIRST]["attempts"][-1]["outcome"], "interrupted")

    def test_programs_are_tested_only_once_no_other_benchmark_has_a_question_left(self):
        held = queue.Queue(self.work / "queue", 2)
        held.benchmarks = [queue.Benchmark(held, order, str(order), {}, self.work / str(order)) for order in range(3)]
        mine = held.benchmarks[2]
        mine.asked = held.benchmarks[0].asked = True
        self.assertIsNone(mine.others.poll())  # the second one is still asked, and so would be one that has not begun
        held.benchmarks[1].asked = True
        self.assertEqual(mine.others.poll(), 0)

    def test_a_server_that_ends_leaves_every_benchmark_to_be_continued(self):
        ended = self.ask(self.request(dies_on_answer=True), panels=(FIRST, SECOND))
        self.assertEqual(ended[FIRST]["attempts"][-1]["outcome"], "server_exited")
        self.assertEqual(self.ask(self.request(), panels=(SECOND,))[SECOND]["state"], "complete")

    def test_the_machine_is_looked_at_before_the_server_is_loaded_and_not_again(self):
        looks = iter([None])  # the server's own memory can raise the pressure once it is loaded
        with mock.patch.object(lane, "readiness_problem", lambda *_: next(looks, "memory pressure is elevated")):
            self.assertEqual([report["state"] for report in self.ask(self.request(), panels=(FIRST, SECOND)).values()], ["complete"] * 2)
            with self.assertRaisesRegex(lane.HarnessError, "^not started: memory pressure"):
                self.ask(self.request(), panels=(THIRD,))

    def test_what_cannot_share_a_server_is_refused_before_anything_starts(self):
        good = {**self.request(), "panel": FIRST}
        for other, words in (({"concurrency": 2}, "all the same number"), ({"server": {**good["server"], "context_tokens": 8192}}, "the context of a question among them"),
                             ({"escalation": {"ceiling_tokens": 1024}}, "asks each question once")):
            with self.assertRaisesRegex(lane.HarnessError, words):
                queue.run([("a", good, self.work / "a"), ("b", {**good, "panel": SECOND, **other}, self.work / "b")], self.work / "queue", self.work / "cache")
        self.assertFalse((self.work / "queue").exists())

    def test_an_ordinary_run_and_one_in_a_queue_are_not_continued_as_the_other(self):
        self.ask(self.request(), panels=(FIRST, SECOND))
        record = lane._load(self.work / "runs" / FIRST / "run.json")
        (self.work / "runs" / FIRST / "run.json").write_text(json.dumps({**record, "state": "incomplete"}))
        with self.assertRaisesRegex(lane.HarnessError, "the earlier run used a different"):
            lane.run({**self.request(), "panel": FIRST}, self.work / "runs" / FIRST, self.work / "cache", resume=True, poll_seconds=0.05)


if __name__ == "__main__":
    unittest.main()
