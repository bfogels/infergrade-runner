"""One queue: several benchmarks of a run asked at one model server, so that its places stay full until the last question.

Asked one after another, every benchmark ends with a stretch in which its last long replies are written alone. Here the
benchmarks share one server, and the next one's harness starts while the last questions of the one before are still being
answered. The stretch at the end is then paid once for the whole run.

Each benchmark is still an ordinary run of the lane in a folder of its own: the same unmodified harness, the same request
bytes, the same grading and the same checks. What is different is who starts the server, and a door in front of it:

- **The door.** Each harness asks an address of its own. A question goes on to the server unchanged once one of the
  server's places is free, first those of the benchmark that began first. So the server never holds more than it has places
  for, and each benchmark's harness can keep its own number at once.
- **Waiting is no silence.** A harness gives up a request after a silence (`request_timeout_seconds`). While a question waits
  at the door, the harness gets HTTP's interim answer `100 Continue` every few seconds, which its client reads and leaves
  out, and once more when the question goes on. So the harness's own limit begins when the server has the question, as in
  an ordinary run. A harness that hangs up is no longer waited for, and the server is told to stop.
- **The log.** The server writes one log for all, `queue/server.log`. Each benchmark's own `private/server.log` holds the
  server's start and the lines about its own replies, found by the length and time that the server gave with each reply.
  So every check of a benchmark against its server's log is about that benchmark alone.
- **Speed.** A benchmark's time from start to end overlaps with others', so it is no speed. The door keeps the server's own
  figures for each reply (`private/queue.jsonl`, numbers only), and `queue/speed.json` has the whole run's.

Programs that a model wrote are tested only when no other benchmark has a question left, as in an ordinary run: their tests
have time limits, and a busy server beside them could change a grade.

See docs/capability-index.md.
"""
from __future__ import annotations

import contextlib
import http.client
import http.server
import itertools
import json
import math
import os
from pathlib import Path
import re
import select
import socket
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple
import urllib.parse

from infergrade import public_harness as lane
from infergrade import public_harness_card_sampling as card_sampling
from infergrade import public_harness_kv_cache as kv_cache
from infergrade import public_harness_livecodebench as lcb
from infergrade.atomic_json import write_json_atomic
from infergrade.process_locks import file_lock

FIELD = "one_queue"  # in the identity, the report and an index's row of a benchmark that was asked this way
RECORD, LOG, STARTS, SPEED = "queue.jsonl", "server.log", "starts.json", "speed.json"
INTERIM = b"HTTP/1.1 100 Continue\r\n\r\n"
TELL_SECONDS = 2.0  # between two interim answers. Shorter than the shortest silence that a request may name (lane.LIMITS)
LOOK_SECONDS = 0.5
WITHIN = 0.0101  # milliseconds between the time that an answer gives for its reply and the time in the log's line about it, which has hundredths
_TASK = re.compile(rb"\| task (-?\d+) \|")
_LAUNCH = re.compile(rb"launch_slot_: id +(\d+) \| task (-?\d+) \|")
_WRITTEN = re.compile(rb"print_timing: [^\n]*\| task (\d+) \| +eval time = +([\d.]+) ms / +(\d+) tokens")


def queued(identity: Mapping[str, Any]) -> bool:
    return bool(identity.get(FIELD))


# The server's log, benchmark by benchmark ----------------------------------------------------------

def own_part(log: bytes, replies: Sequence[Mapping[str, Any]]) -> bytes:
    """What a server's log says of its start, of itself, and of these replies. `log` is of one start of the server.

    A reply names its length and the time it took to write (`timings` in llama-server's answer). The log has both for each
    task, the time rounded to hundredths of a millisecond. Lines about other tasks are left out.

    Each line of a finished reply is taken for the nearest of these replies of its length that has no line yet, in the log's order. No reply
    is left without a line while the lines can be shared out so that each has one (`_give`).
    """
    asked = _TASK.search(log)  # a build that never says that its model is loaded: its start ends where the first question begins
    start = log[:min(len(kv_cache.load_part(log)), log.rfind(b"\n", 0, asked.start()) + 1 if asked else len(log))]
    rest, wanted = log[len(start):], {}  # type: ignore[var-annotated]
    for reply in replies:
        if type(reply.get("n")) is int and isinstance(reply.get("ms"), (int, float)):
            wanted.setdefault(reply["n"], []).append(reply["ms"])
    lines = [(int(task), float(milliseconds), int(tokens)) for task, milliseconds, tokens in _WRITTEN.findall(rest)]
    has: Dict[int, float] = {}  # the place of a line among them, and the time of the reply that it is taken for
    for place, (_task, written, tokens) in enumerate(lines):
        near = [ms for ms in wanted.get(tokens, []) if abs(ms - written) < WITHIN]
        if near:
            has[place] = min(near, key=lambda ms: abs(ms - written))
            wanted[tokens].remove(has[place])
    for tokens, left in wanted.items():
        for ms in left:
            _give(lines, has, tokens, ms)
    own = {lines[place][0] for place in has}
    kept, launching, slot = [start], {}, None  # type: ignore[var-annotated]
    for line in rest.splitlines(keepends=True):
        if slot is not None and line.startswith(b"\t"):  # the sampler's settings go on over several lines
            launching[slot].append(line)
            continue
        slot, launched, about = None, _LAUNCH.search(line), _TASK.search(line)
        if launched and int(launched.group(2)) < 0:  # before the server says which task a place takes, it names the sampler
            slot = launched.group(1)
            launching.setdefault(slot, []).append(line)
        elif launched:
            before = launching.pop(launched.group(1), [])
            kept += [*before, line] if int(launched.group(2)) in own else []
        elif not about or int(about.group(1)) in own:
            kept.append(line)
    return b"".join(kept)


def _give(lines: Sequence[Tuple[int, float, int]], has: Dict[int, float], tokens: int, ms: float) -> None:
    """A line for a reply that was left without one, if the lines can be shared out so that it has one. Nothing changes if they cannot.

    `lines` are the log's (task, time, length), and `has` says which of them is taken for a reply, by that reply's time. Two replies of one
    length can both be within reach of one line: an answer gives a reply's time in microseconds and the log in hundredths of a millisecond,
    so 40.015 ms and 40.025 ms are as far from a line that says 40.02. When that line takes the second reply, whose own line says 40.03,
    that one is out of reach of the first reply, and a reply that the server logged would count as one that it did not log.
    So the reply that is left takes a line within its reach, the reply that had that line takes another, and so on to a line that is free.
    """
    came: Dict[int, Optional[int]] = {}  # a line that a reply could take, and the line that this reply has now (None for the reply that was left)
    looking: List[Tuple[Optional[int], float]] = [(None, ms)]  # the replies that look for a line: the line that each has, and its time
    for theirs, took in looking:  # grows while it is read
        for place, (_task, written, length) in enumerate(lines):
            if length == tokens and place not in came and abs(took - written) < WITHIN:
                came[place] = theirs
                if place in has:
                    looking.append((place, has[place]))
                else:  # free: every reply on the way here moves on by one line
                    before = came[place]
                    while before is not None:
                        has[place] = has[before]
                        place, before = before, came[before]
                    has[place] = ms
                    return


def _records(private: Path) -> List[Dict[str, Any]]:
    return lane._jsonl(private / RECORD) if (private / RECORD).is_file() else []


def own_log(folder: Path, private: Path) -> bytes:
    """A benchmark's whole server.log: its part of each start of the server that it was asked at, in order. The same each time,
    but for the last start, which can still grow."""
    try:
        starts = lane._load(folder / STARTS)["starts"]
        log = (folder / LOG).read_bytes()
    except (OSError, ValueError, KeyError):
        raise lane.HarnessError("the queue's own record of its server is missing or cannot be read") from None
    rows, parts = _records(private), []
    for place in [row["server"] for row in rows if "server" in row]:
        end = min((start for start in starts if start > place), default=len(log))
        parts.append(own_part(log[place:end], [row for row in rows if row.get("at_server") == place]))
    return b"".join(parts)


# Speed ---------------------------------------------------------------------------------------------

def figures(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """One benchmark's own figures, from what the server said of each of its replies. The writing speed is of one question in
    its place, while others of this or another benchmark were written beside it."""
    replies = [row for row in rows if "at_server" in row and type(row.get("n")) is int and isinstance(row.get("ms"), (int, float))]
    tokens, seconds, waits = sum(row["n"] for row in replies), math.fsum(row["ms"] for row in replies) / 1000, [row["waited"] for row in rows if "waited" in row]
    return {"replies": len(replies), "output_tokens": tokens, "writing_seconds": round(seconds, 3),
            "tokens_per_second_of_one_question": round(tokens / seconds, 2) if seconds else None,
            "waited_seconds": round(math.fsum(waits), 3), "longest_wait_seconds": max(waits, default=0.0)}


def speed(rows: Sequence[Mapping[str, Any]], places: int) -> Dict[str, Any]:
    """The whole queue's speed: over all of it, while every place was busy, and from the last such moment to the end (draining).

    For each start of the server by itself, added up. A reply's tokens are spread evenly over the time that the server took to write it."""
    held = {name: [0.0, 0.0] for name in ("whole", "full", "draining")}  # seconds, tokens
    replies = [row for row in rows if "at_server" in row and type(row.get("n")) is int and isinstance(row.get("ms"), (int, float))]
    for server in sorted({row["at_server"] for row in replies}):
        here = [(row["ended"] - row["ms"] / 1000, row["ended"], row["n"], row["began"]) for row in replies if row["at_server"] == server]
        # A place is busy from the moment that a question goes on to the server.
        moments = sorted({moment for wrote, ended, _tokens, began in here for moment in (wrote, ended, began)})
        spans = [(one, other, sum(began <= one and ended >= other for _wrote, ended, _tokens, began in here),
                  sum(tokens * (other - one) / (ended - wrote) for wrote, ended, tokens, _began in here if wrote <= one and ended >= other and ended > wrote))
                 for one, other in zip(moments, moments[1:])]
        last = max((other for _one, other, busy, _tokens in spans if busy >= places), default=None)
        for one, other, busy, tokens in spans:
            for name, counts in (("whole", True), ("full", busy >= places), ("draining", last is not None and one >= last)):
                if counts:
                    held[name][0] += other - one
                    held[name][1] += tokens
    return {name: {"seconds": round(seconds, 1), "output_tokens": round(tokens), "tokens_per_second": round(tokens / seconds, 1) if seconds else None}
            for name, (seconds, tokens) in held.items()}


# The door ------------------------------------------------------------------------------------------

class _Left(ConnectionError):
    """The harness hung up, or the queue was closed: nobody waits for this answer."""


def _hung_up(connection: socket.socket) -> bool:
    try:
        ready, _, _ = select.select([connection], [], [], 0)
        return bool(ready) and not connection.recv(1, socket.MSG_PEEK)
    except (OSError, ValueError):
        return True


class Door:
    """The server's places. A question gets one when one is free, first those of the benchmark that began first, then as they came."""

    def __init__(self, places: int) -> None:
        self.changed, self.free, self.waiting, self.closed, self.count = threading.Condition(), places, [], False, itertools.count()  # type: ignore[var-annotated]

    def close(self) -> None:
        with self.changed:
            self.closed = True
            self.changed.notify_all()

    def enter(self, order: int, connection: socket.socket) -> float:
        """Wait for a place and return how many seconds that took. _Left where nobody waits any more."""
        ticket, came, told = (order, next(self.count)), time.monotonic(), time.monotonic()
        with self.changed:
            self.waiting.append(ticket)
        interim = False
        try:
            while True:
                with self.changed:
                    if self.closed:
                        raise _Left()
                    if self.free and min(self.waiting) == ticket:
                        self.waiting.remove(ticket)
                        self.free -= 1
                        self.changed.notify_all()  # another place may be free for the next one
                        break
                    self.changed.wait(LOOK_SECONDS)
                if _hung_up(connection):
                    raise _Left()
                if time.monotonic() - told >= TELL_SECONDS:
                    self._tell(connection)
                    told, interim = time.monotonic(), True
        except BaseException:
            with self.changed:
                if ticket in self.waiting:
                    self.waiting.remove(ticket)
                self.changed.notify_all()
            raise
        try:
            if interim or time.monotonic() - came >= LOOK_SECONDS:  # the harness's own limit on a silence begins now, as it would without a door
                self._tell(connection)
        except _Left:
            self.leave()
            raise
        return round(time.monotonic() - came, 3)

    @staticmethod
    def _tell(connection: socket.socket) -> None:
        try:
            connection.sendall(INTERIM)
        except OSError:
            raise _Left() from None

    def leave(self) -> None:
        with self.changed:
            self.free += 1
            self.changed.notify_all()


class Turn:
    """One question's stay in a place of the server. `answered` keeps what the server said of its reply, before the harness gets it."""

    def __init__(self, one: "Benchmark", waited: float) -> None:
        self.one, self.waited, self.began = one, waited, time.time()

    def answered(self, data: bytes) -> None:
        try:
            answer = json.loads(data)
            timings = answer.get("timings") or {}
        except (ValueError, AttributeError):
            timings = {}
        self.one.note({"at_server": self.one.queue.start, "began": round(self.began, 3), "ended": round(time.time(), 3), "waited": self.waited,
                       "n": timings.get("predicted_n"), "ms": timings.get("predicted_ms"), "prompt_n": timings.get("prompt_n"), "prompt_ms": timings.get("prompt_ms")})


KINDS = ("application/json", "application/json; charset=utf-8", "text/plain", "text/plain; charset=utf-8", "text/html", "text/html; charset=utf-8")  # what llama-server answers with


class _Handler(http.server.BaseHTTPRequestHandler):
    """Passes a harness's request on and the server's answer back, both unchanged."""

    protocol_version = "HTTP/1.0"  # one request on each connection, as the relay for programs does it
    one: "Benchmark"

    def log_message(self, *_args: Any) -> None:
        pass

    def reply(self, code: int, body: bytes, kind: str = "application/json") -> None:
        with contextlib.suppress(OSError):  # the harness may have given up on this request
            self.send_response(code)
            self.send_header("Content-Type", next((known for known in KINDS if known == kind), "application/octet-stream"))  # never the text of another program in a header
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def refuse(self, code: int, why: str) -> None:
        self.reply(code, json.dumps({"error": {"message": why}}).encode())

    def ask(self, body: Optional[bytes]) -> Tuple[int, str, bytes]:
        """The server's whole answer. If the harness hangs up meanwhile, so does this, and the server stops writing."""
        address = urllib.parse.urlsplit(self.one.queue.address)
        server = http.client.HTTPConnection(address.hostname or "127.0.0.1", address.port, timeout=30)
        try:
            server.connect()
            server.sock.settimeout(None)
            server.request(self.command, self.path, body=body, headers={name: self.headers[name] for name in ("Content-Type", "Authorization") if self.headers.get(name)})
            while not select.select([server.sock], [], [], LOOK_SECONDS)[0]:
                if _hung_up(self.connection):
                    raise _Left()
            answer = server.getresponse()
            return answer.status, answer.getheader("Content-Type") or "application/json", answer.read()
        finally:
            server.close()

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        chat = self.path.split("?")[0].endswith("/chat/completions")
        try:
            if chat:
                try:
                    streamed = json.loads(body).get("stream")
                except (ValueError, AttributeError):
                    return self.refuse(400, "not a chat request")
                if streamed:  # its figures come in pieces, and no benchmark of a queue asks this way
                    return self.refuse(400, "the queue passes on whole chat requests only, not streamed ones")
                with self.one.turn(self.connection) as turn:
                    code, kind, data = self.ask(body)
                    if code == 200:
                        turn.answered(data)
            else:
                code, kind, data = self.ask(body)
        except _Left:
            return
        except (OSError, http.client.HTTPException) as error:
            return self.refuse(502, "the model server did not answer: %s" % type(error).__name__)
        self.reply(code, data, kind)

    def do_GET(self) -> None:
        try:
            self.reply(*self._in_order(self.ask(None)))
        except _Left:
            return
        except (OSError, http.client.HTTPException) as error:
            self.refuse(502, "the model server did not answer: %s" % type(error).__name__)

    @staticmethod
    def _in_order(answer: Tuple[int, str, bytes]) -> Tuple[int, bytes, str]:
        return answer[0], answer[2], answer[1]


class _Listener(http.server.ThreadingHTTPServer):
    request_queue_size = 128  # the default of 5 resets connections when a run's questions arrive together
    daemon_threads = True


# One benchmark of a queue ----------------------------------------------------------------------------

class _Others:
    """Stands for "the other benchmarks still have questions" where the lane waits for a process."""

    def __init__(self, one: "Benchmark") -> None:
        self.one = one

    def poll(self) -> Optional[int]:
        return 0 if all(other.asked or other is self.one for other in self.one.queue.benchmarks) else None

    def wait(self, seconds: float) -> None:
        time.sleep(seconds)


class Benchmark:
    """What the lane gets in place of a server of its own (`lent` in public_harness._run_locked)."""

    def __init__(self, queue: "Queue", order: int, name: str, request: Dict[str, Any], output: Path) -> None:
        self.queue, self.order, self.name, self.request, self.output = queue, order, name, request, output
        self.private, self.writing = output / "private", threading.Lock()
        self.left, self.begun, self.asked, self.done, self.closed = 0, False, False, False, False
        self.thread: Optional[threading.Thread] = None
        self.report: Optional[Dict[str, Any]] = None
        self.error: Optional[BaseException] = None
        self.others = _Others(self)

    @property
    def process(self) -> Any:
        return self.queue.process

    @property
    def server(self) -> str:
        """The server's own address, for the relay that LiveCodeBench has in place of the door. It takes its turns too."""
        return self.queue.address + "/v1"

    def note(self, row: Mapping[str, Any]) -> None:
        with self.writing:
            if self.closed:  # the harness is gone. A reply that ends now reached nobody, and what this attempt logged is settled
                return
            with (self.private / RECORD).open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            if "at_server" in row:
                self.left -= 1

    def continued(self) -> None:
        """Before an earlier attempt's log is looked at: what a killed Runner had not written of it yet."""
        if (self.private / RECORD).is_file():
            lane._trim_partial_line(self.private / RECORD)
            (self.private / LOG).write_bytes(own_log(self.queue.folder, self.private))

    def joins(self) -> None:
        """This attempt is asked at the server that runs now."""
        (self.private / RECORD).touch(mode=0o600)
        self.note({"server": self.queue.start})
        (self.private / LOG).touch(mode=0o600)
        self.write_log()

    def write_log(self) -> None:
        (self.private / LOG).write_bytes(own_log(self.queue.folder, self.private))

    def begins(self, questions: int) -> None:
        """The harness starts now, with this many questions left to ask."""
        self.left, self.begun = questions, True

    @contextlib.contextmanager
    def turn(self, connection: socket.socket) -> Iterator[Turn]:
        waited = self.queue.door.enter(self.order, connection)
        try:
            yield Turn(self, waited)
        finally:
            self.queue.door.leave()

    @contextlib.contextmanager
    def listens(self, port: int) -> Iterator[None]:
        """The address that this benchmark's harness takes for the model server."""
        handler = type("Handler", (_Handler,), {"one": self})
        try:
            listener = _Listener(("127.0.0.1", port), handler)
        except OSError:
            raise lane.HarnessError("port %d, which this run must reuse, is taken; try again later" % port) from None
        thread = threading.Thread(target=listener.serve_forever, daemon=True)
        thread.start()
        try:
            yield
        finally:
            listener.shutdown()
            listener.server_close()
            thread.join()
            with self.writing:
                self.closed = True

    def section(self) -> Dict[str, Any]:
        return {"asked_with": [other.request["panel"] for other in self.queue.benchmarks if other is not self], **figures(_records(self.private))}


# The queue -------------------------------------------------------------------------------------------

class Queue:
    def __init__(self, folder: Path, places: int) -> None:
        self.folder, self.places, self.door = folder, places, Door(places)
        self.benchmarks: List[Benchmark] = []
        self.process: Any = None
        self.port, self.start, self.address = 0, 0, ""

    @contextlib.contextmanager
    def serves(self, request: Mapping[str, Any], stop: Any, say: Callable[[str], None], go: Optional[lane.Go] = None) -> Iterator[None]:
        """The one model server, with the settings that every benchmark of the queue names."""
        self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        (self.folder / "home").mkdir(exist_ok=True, mode=0o700)
        log = self.folder / LOG
        log.touch(mode=0o600)
        lane._trim_partial_line(log)
        before = lane._load(self.folder / STARTS) if (self.folder / STARTS).is_file() else {"starts": [], "asked": []}
        self.start, self.port = log.stat().st_size, lane._free_port()
        write_json_atomic(str(self.folder / STARTS), {"starts": sorted({*before["starts"], self.start}),
                                                         "asked": sorted({*before["asked"], *(os.path.relpath(str(one.private), str(self.folder)) for one in self.benchmarks)})})
        self.address = "http://127.0.0.1:%d" % self.port
        with lane.serving(request, self.port, self.places, lane._base_env({"HOME": str(self.folder / "home")}), log, self.folder, go=go) as process:
            self.process = process
            say("loading the model")
            lane._wait_ready(self.address + "/health", process, stop, time.monotonic() + 600, lambda: None)
            try:
                yield
            finally:
                self.door.close()

    def next_one(self) -> Optional[Benchmark]:
        """The benchmark whose harness starts now, if one should: when no more questions are left of those before it than fill
        the server's places twice, one round in the places and one while the next harness starts. So few harnesses run at once."""
        waiting = [one for one in self.benchmarks if not one.done and not one.thread]
        running = [one for one in self.benchmarks if one.thread]
        if not waiting or any(not one.begun and not one.done for one in running):
            return None
        return waiting[0] if sum(max(0, one.left) for one in running if not one.asked) <= 2 * self.places else None


def request_problem(requests: Sequence[Mapping[str, Any]], places: int) -> Optional[str]:
    """Why these requests cannot share one server, or None."""
    if any(request["server"]["mode"] != "managed" or request.get("concurrency", 1) != places for request in requests) or places < 2:
        return "one queue is for benchmarks that are asked several at once, all the same number, on a server that Runner starts"
    if len({lane._digest([request["server"], request["model"]]) for request in requests}) != 1:
        return "the benchmarks of one queue have to name the same model file and the same server settings, the context of a question among them"
    if any(lane.ESCALATION in request for request in requests):
        return "one queue asks each question once, with one reply limit"
    if any(card_sampling.asked(request) for request in requests):
        return "one queue does not ask its server to sample on the graphics card"
    from infergrade import public_harness_escalate as escalate  # here, because it builds on the lane as this does
    if any(not escalate.escalates(lane.load_panel(request["panel"])) for request in requests):
        return "one queue is for benchmarks with one reply for each question"
    return None


def run(asked: Sequence[Tuple[str, Mapping[str, Any], Path]], folder: Path, cache: Path, *, say: Callable[[str], None] = lambda line: None,
        poll_seconds: float = 1.0, beside_others: bool = False, go: Optional[lane.Go] = None) -> Dict[str, Any]:
    """Run or continue these benchmarks (name, request, folder) at one server. For each name its report, or the error that ended it.

    A stop reaches every benchmark, and each leaves a folder that the same call continues. If a program that LiveCodeBench tested may
    still run (lane.CleanupUnconfirmed), every other benchmark is stopped as well: nothing goes on beside it.
    """
    if threading.current_thread() is not threading.main_thread():
        raise lane.HarnessError("one queue has to run in the main thread, which hears the signals that stop it")
    requests = [lane.validate_request(request, cache_types=True) for _name, request, _output in asked]
    places = requests[0].get("concurrency", 1)
    problem = request_problem(requests, places)
    if problem:
        raise lane.HarnessError(problem)
    queue, busy = Queue(folder.resolve(), places), "Another public benchmark run is active."
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    with contextlib.ExitStack() as held:
        held.enter_context(file_lock(cache / "benchmark.lock", blocking=False, busy_message=busy))
        for order, ((name, _request, output), request) in enumerate(zip(asked, requests)):
            output = output.resolve()
            output.mkdir(parents=True, exist_ok=True)
            held.enter_context(file_lock(output / ".lock", blocking=False, busy_message=busy))
            queue.benchmarks.append(Benchmark(queue, order, name, request, output))
        lane.check_files(requests[0])
        problem = lane.readiness_problem(lane.machine_sample(), not beside_others and lane.competing_benchmark())
        if problem:
            raise lane.HarnessError("not started: %s" % problem)

        def asks(one: Benchmark) -> None:
            try:
                saved = (lane._load(one.output / "run.json").get("identity") or {}) if (one.output / "run.json").is_file() else {}
                if lcb.saved_problem(saved):
                    raise lane.HarnessError(lcb.saved_problem(saved))
                one.report = lane._run_locked(one.request, one.output, cache, (one.output / "run.json").is_file(), lambda line: say("%s: %s" % (one.name, line)),
                                              poll_seconds, True, lent=one)
            except BaseException as error:  # noqa: B902 - handed to the main thread, which decides
                one.error = error
            finally:
                one.asked = one.done = True

        with lane._Stop() as stop, queue.serves(requests[0], stop, say, go):
            try:
                while not all(one.done for one in queue.benchmarks):
                    if any(isinstance(one.error, lane.CleanupUnconfirmed) for one in queue.benchmarks):
                        stop.reason = stop.reason or "interrupted"
                    ready = None if stop.reason or queue.process.poll() is not None else queue.next_one()
                    if ready:
                        ready.thread = threading.Thread(target=asks, args=(ready,), daemon=True)
                        ready.thread.start()
                    elif stop.reason or queue.process.poll() is not None:  # what has not begun is left for the next call
                        for one in queue.benchmarks:
                            one.done = one.done or not one.thread
                    time.sleep(min(poll_seconds, LOOK_SECONDS))
            finally:  # also after an error here: no benchmark may outlive the server's lease and the locks
                if not all(one.done for one in queue.benchmarks):
                    stop.reason = stop.reason or "interrupted"
                for one in queue.benchmarks:
                    if one.thread:
                        one.thread.join()
        # Of every call in this folder, so that a run that was stopped and continued has the figures of all of it.
        asked_here = lane._load(queue.folder / STARTS)["asked"]
        write_json_atomic(str(queue.folder / SPEED), {"places": places, **speed([row for place in asked_here for row in _records(queue.folder / place)], places)})
    return {one.name: one.error or one.report for one in queue.benchmarks}
