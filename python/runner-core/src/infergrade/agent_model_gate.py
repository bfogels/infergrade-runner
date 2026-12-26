"""The only way from a task's container to the model server, and a record of what went through it.

An agent such as Pi runs inside the task's container, and that container may reach no address of this machine. The
gate listens on a Unix socket that only a small relay container gets. It passes on one kind of request, a chat
completion for one model name with this try's own key, to one server on this machine. Everything else is refused:
the server's other pages can show or change its state.

A request or a reply is passed on unchanged or not at all. No text is kept, only counts, times, named settings and
digests. So the record can say what an agent really asked for, and how many replies it got.
"""
from __future__ import annotations

import contextlib
import hashlib
import hmac
import http.client
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import re
import select
import shutil
import socket
import socketserver
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional
import urllib.parse

from . import public_harness as lane

PATH = "/v1/chat/completions"
CLOSED = "the time for this task is over"
READY = "/ready"  # asked by the relay's health check, before the agent starts: the whole way to the gate is open
MAX_REQUEST = 8 << 20  # far more than a context of a million tokens. Reading 60 MB of brackets took 1.6 GB and stopped Runner for two seconds
MOST_NOTED = 20000  # requests of one try, and refusals. An agent on a local model sends some hundreds; only a flood gets here
_LINE = 1 << 20  # the longest line of a streamed reply that is looked at for its token counts
# Only numbers, switches and these words are written down. Anything else becomes OTHER: a task or a model could have
# put any text there.
OTHER = "not_recorded"
_NUMBERS = ("temperature", "top_p", "top_k", "min_p", "seed", "max_tokens", "max_completion_tokens", "n", "stream", "store", "presence_penalty", "frequency_penalty",
            "repeat_penalty", "repetition_penalty", "parallel_tool_calls")
_WORDS = {"reasoning_effort": ("none", "minimal", "low", "medium", "high", "xhigh", "max"), "tool_choice": ("auto", "none", "required")}
_REASONING = ("reasoning_content", "reasoning", "reasoning_text", "reasoning_details")  # where a client puts an earlier reply's thinking
_FINISHED = ("stop", "length", "tool_calls", "function_call", "content_filter")
_KNOWN_FIELDS = ("audio", "cache_prompt", "chat_template_kwargs", "dry_multiplier", "enable_thinking", "extra_body", "function_call", "functions", "grammar", "guided_json", "id_slot",
                 "json_schema", "logit_bias", "logprobs", "metadata", "mirostat", "modalities", "n_predict", "prediction", "priority", "prompt_cache_key", "reasoning",
                 "reasoning_format", "response_format", "safety_identifier", "samplers", "service_tier", "stop", "thinking", "top_logprobs", "typical_p", "user", "verbosity")
SAMPLER = ("temperature", "top_p", "top_k", "min_p", "seed", "presence_penalty", "frequency_penalty", "repeat_penalty", "repetition_penalty")
_VERSION = r"v?[0-9]{1,4}\.[0-9]{1,4}\.[0-9]{1,4}"
# Pi names itself and then its platform in brackets, which is left out. Only the part in the first group is kept.
_CLIENT = {"node": ("x-stainless-runtime-version", "(%s)" % _VERSION), "openai_js": ("x-stainless-package-version", "(%s)" % _VERSION),
           "program": ("user-agent", r"((?:pi/|OpenAI/JS )%s)(?: \([^()]{0,200}\))?" % _VERSION)}
SHOWN = 20  # different values that a summary lists before it only says that there were more
# How a request can end. Only the first is an answer that the agent got in full.
WAITING = 64  # connections without a whole request. Any program in the task's container can open one
AT_ONCE = 16  # requests on their way. An agent sends one at a time
SETTLE_SECONDS = 5  # for requests that were cut when the route closed, to be written down
ENDS = ("answered", "server_error", "server_lost", "left_by_the_agent", "cut_at_the_deadline", "refused", "refused_after_the_deadline")


# Windows has no Unix sockets in Python: there this module still loads, so that every other command runs, and the gate itself refuses.
UNIX_SOCKETS = hasattr(socketserver, "UnixStreamServer")
NO_UNIX_SOCKETS = "agent tasks need Unix sockets, which this system does not have: run them on Linux or macOS"


class _Server(socketserver.ThreadingMixIn, getattr(socketserver, "UnixStreamServer", socketserver.TCPServer)):  # type: ignore[misc]
    daemon_threads = True
    request_queue_size = 128  # with less, a burst of idle connections would turn the agent away
    gate: "ModelGate"

    def __init__(self, *args: Any) -> None:
        self.waiting: Dict[socket.socket, None] = {}  # oldest first
        super().__init__(*args)

    def process_request(self, request: Any, client_address: Any) -> None:
        """Idle connections must not use up Runner's open files. The oldest one that never sent a whole request goes
        first. A program that floods the gate, or holds all its places with the try's key, can still keep the agent out:
        then the try ends without a grade."""
        with self.gate.lock:
            if len(self.waiting) >= WAITING:
                oldest = next(iter(self.waiting))
                del self.waiting[oldest]
                self.gate.crowded_out += 1
                _cut(oldest)
            self.waiting[request] = None
        super().process_request(request, client_address)

    def no_longer_waiting(self, request: Any) -> None:
        with self.gate.lock:
            self.waiting.pop(request, None)

    def shutdown_request(self, request: Any) -> None:
        self.no_longer_waiting(request)
        super().shutdown_request(request)

    def handle_error(self, request: Any, client_address: Any) -> None:
        if not isinstance(sys.exc_info()[1], ConnectionError):  # an agent that was killed hangs up anywhere
            self.gate.broken = True  # a fault of the gate itself. Never printed: a traceback could hold text of the task


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 60  # for the request alone. A relay's idle connection may not hold a thread for good
    server: _Server

    def log_message(self, *args: Any) -> None:
        pass

    def _say(self, status: int, message: str) -> None:
        body = json.dumps({"error": {"message": message, "type": "infergrade_gate", "code": status}}).encode()
        self.close_connection = True
        with contextlib.suppress(OSError):
            self.send_response(status)
            for name, value in (("Content-Type", "application/json"), ("Content-Length", str(len(body))), ("Connection", "close")):
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

    def _refuse(self, status: int, why: str) -> None:
        self.server.gate.note({"end": "refused", "why": why})
        self._say(status, why)

    def send_error(self, code: int, message: Optional[str] = None, explain: Optional[str] = None) -> None:
        """What the base class refuses by itself, such as another method or a header that is too long. It would repeat
        the request's own words and leave no note."""
        self._refuse(int(code), "not a request that is passed on")

    def do_GET(self) -> None:
        if self.path == READY:
            return self._say(200 if self.server.gate.open else 503, "ready" if self.server.gate.open else "closed")
        self._refuse(404, "only a chat completion is passed on")

    do_HEAD = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = do_GET

    def do_POST(self) -> None:
        gate = self.server.gate
        if self.path != PATH:
            return self._refuse(404, "only a chat completion is passed on")
        if not hmac.compare_digest((self.headers.get("Authorization") or "").encode("utf-8", "replace"), b"Bearer " + gate.key.encode()):
            return self._refuse(401, "not this try's key")
        length = self.headers.get("Content-Length") or ""
        if self.headers.get("Transfer-Encoding") or self.headers.get("Content-Encoding") or not re.fullmatch(r"[0-9]{1,10}", length):
            return self._refuse(411, "a request must have a plain body of a known length")
        if int(length) > MAX_REQUEST:
            return self._refuse(413, "the request is too long")
        try:
            body = self.rfile.read(int(length))
        except OSError:
            body = b""
        if len(body) != int(length):
            return self._refuse(400, "the request ended early")
        with gate.parsing:  # one at a time: nothing else of Runner goes on meanwhile. The parsed form can be 30 times as large
            try:
                asked = json.loads(body)
                found = facts(asked) if isinstance(asked, dict) and isinstance(asked.get("messages"), list) else None
            except (ValueError, RecursionError):  # nested too deep for the one or the other
                asked = found = None
            model, asked = asked.get("model") if found else None, None
        if found is None:
            return self._refuse(400, "not a chat completion")
        if model != gate.model:
            return self._refuse(404, "only this run's model is passed on")
        self.server.no_longer_waiting(self.connection)
        no_entry = gate.enter()
        if no_entry == CLOSED:
            gate.note({"end": "refused_after_the_deadline"})
            return self._say(503, CLOSED)
        if no_entry:
            return self._refuse(429, no_entry)
        sent = {name: (self.headers.get(header), pattern) for name, (header, pattern) in _CLIENT.items()}
        entry = {**found, "client": {name: (re.fullmatch(pattern, value) or {1: OTHER})[1] for name, (value, pattern) in sent.items() if value},
                 "reached_the_server": False, "request_bytes": len(body), "at_seconds": gate.since_start()}
        gate.allow_for(entry)
        started = time.monotonic()
        try:
            self._pass_on(gate, body, entry)
        finally:
            entry["seconds"] = round(time.monotonic() - started, 3)
            gate.leave(entry)

    def _pass_on(self, gate: "ModelGate", body: bytes, entry: Dict[str, Any]) -> None:
        self.close_connection, started, reading, handed_over = True, time.monotonic(), None, False
        server = http.client.HTTPConnection(gate.host, gate.port, timeout=30)
        both: Any = ()
        gone, finished = threading.Event(), threading.Event()
        entry["end"] = "server_lost"
        try:
            server.connect()
            server.sock.settimeout(None)  # a long prompt can take an hour. The deadline and the run's own limits end it
            both = (server.sock, self.connection)
            if not gate.watch(both, True):
                entry["end"] = "cut_at_the_deadline"
                return self._say(503, CLOSED)
            threading.Thread(target=self._watch_agent, args=(server.sock, gone, finished), daemon=True).start()
            entry["reached_the_server"] = True
            server.request("POST", PATH, body=body, headers={"Content-Type": "application/json", "Accept": self.headers.get("Accept") or "*/*", "Connection": "close"})
            reply = server.getresponse()
            entry.update(status=reply.status, headers_seconds=round(time.monotonic() - started, 3))
            reading = Reading(reply.getheader("Content-Type") or "")
            self.connection.settimeout(None)
            self.send_response(reply.status)
            self.send_header("Content-Type", reply.getheader("Content-Type") or "application/json")
            self.send_header("Transfer-Encoding", "chunked")  # so that a reply that breaks off cannot look finished
            self.send_header("Connection", "close")
            self.end_headers()
            while True:
                part = reply.read1(65536)
                if not part:
                    break
                if not gate.still_open():  # asked for each part, because the tests can begin at any time
                    raise OSError("closed")
                reading.see(part)  # only what is handed over: words that were kept back are no reply to the agent
                if reading.said:
                    entry.setdefault("first_byte_seconds", round(time.monotonic() - started, 3))
                self._hand_over(b"%x\r\n%s\r\n" % (len(part), part))
                handed_over = reading.last and not reading.failed
            if reply.length:  # it promised more than it sent
                raise http.client.IncompleteRead(b"")
            self._hand_over(b"0\r\n\r\n")
            entry["end"] = "answered" if reply.status == 200 and reading.whole() else "server_error" if reply.status != 200 else "server_lost"
        except (OSError, http.client.HTTPException, ValueError, AttributeError):  # AttributeError: the socket was closed under a read
            if handed_over and entry.get("status") == 200:
                entry["end"] = "answered"  # the agent had the reply's end mark and hung up before the last empty part
            elif not gate.open:
                entry["end"] = "cut_at_the_deadline"
            elif gone.is_set() or not self._agent_there():
                entry["end"] = "left_by_the_agent"
            if "status" not in entry:
                self._say(503 if entry["end"] == "cut_at_the_deadline" else 502, "the model server did not answer")
        finally:
            if reading is not None:  # also for a reply that broke off: what is known of it was spent
                entry.update(reading.found())
                if reading.failed:
                    entry["error_inside"] = True
                if reading.began():
                    entry.setdefault("first_byte_seconds", round(time.monotonic() - started, 3))
            finished.set()
            gate.watch(both, False)
            server.close()

    def _hand_over(self, data: bytes) -> None:
        try:
            self.wfile.write(data)
        finally:  # also if the write was cut: a part of it may have gone through
            self.server.gate.last_reply_at = time.time()

    def _agent_there(self) -> bool:
        with contextlib.suppress(OSError, ValueError):
            waiting = select.poll()  # select() itself fails once Runner has more than 1,024 files open
            waiting.register(self.connection, select.POLLIN)
            if not waiting.poll(0):
                return True
            return bool(self.connection.recv(1, socket.MSG_PEEK))
        return False

    def _watch_agent(self, server: socket.socket, gone: threading.Event, finished: threading.Event) -> None:
        """An agent that gives up a request must not leave the server writing its reply."""
        while not finished.wait(0.2):
            if not self._agent_there():
                if not finished.is_set():
                    gone.set()
                    _cut(server)
                return


def _cut(connection: Optional[socket.socket]) -> None:
    with contextlib.suppress(OSError, AttributeError):
        connection.shutdown(socket.SHUT_RDWR)


def _sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8", "surrogatepass")).hexdigest()


def facts(asked: Mapping[str, Any]) -> Dict[str, Any]:
    """What a request asked for, without any of its text."""
    messages = [message for message in asked["messages"] if isinstance(message, dict)]
    system = [message for message in messages if message.get("role") in ("system", "developer")]
    settings: Dict[str, Any] = {name: asked[name] if asked[name] is None or type(asked[name]) in (bool, int, float) and abs(asked[name]) < 2**63 else OTHER for name in _NUMBERS if name in asked}
    settings.update({name: asked[name] if asked[name] is None or asked[name] in words else OTHER for name, words in _WORDS.items() if name in asked})
    others = [name for name in asked if name not in settings and name not in ("model", "messages", "tools", "stream_options")]
    earlier = [message for message in messages if message.get("role") == "assistant"]
    return {"earlier_replies": len(earlier), "earlier_replies_with_reasoning": sum(any(message.get(name) for name in _REASONING) for message in earlier),
            "settings": settings, "other_fields": sorted(name for name in others if name in _KNOWN_FIELDS), "unknown_fields": sum(name not in _KNOWN_FIELDS for name in others), "messages": len(asked["messages"]),
            "system_sha256": _sha256([message.get("content") for message in system]) if system else None,
            "system_role": system[0]["role"] if system else None, "tools": len(asked["tools"]) if isinstance(asked.get("tools"), list) else 0,
            "tools_sha256": _sha256(asked["tools"]) if asked.get("tools") else None}


class Reading:
    """Finds the token counts in a reply that passes by. It never holds the reply back and never changes it.

    `said` says that something of the reply itself came by. llama-server sends an empty comment line every 30 seconds
    while it still reads the prompt. A server that fails after that can only say so inside the stream: an error is no
    word of the model either. A reply with an error in it is never whole, whatever else came before or after it.
    """

    def __init__(self, content_type: str) -> None:
        self.said = self.failed = False
        self.streamed, self.rest, self.last, self.reason, self.usage, self.skipping = "event-stream" in content_type, b"", False, None, None, False

    def see(self, part: bytes) -> None:
        self.rest += part
        if not self.streamed:
            self.said, self.rest = True, self.rest[:MAX_REQUEST]
            return
        *lines, self.rest = self.rest.split(b"\n")
        for line in lines:
            if not self.skipping:
                self._line(line)
            self.skipping = False
        if len(self.rest) > _LINE:
            self.rest, self.skipping, self.said = b"", True, True

    def began(self) -> bool:
        """Asked once the reply is over: its last line can have been cut, and may then have been anything."""
        rest, self.rest = (self.rest, b"") if self.streamed else (b"", self.rest)
        self._line(rest)
        return self.said

    def _line(self, line: bytes) -> None:
        if not line.startswith(b"data:"):
            self.said = self.said or bool(line.strip()) and not line.startswith((b":", b"event:", b"id:", b"retry:"))
            return
        data, part = line[5:].strip(), None
        if data == b"[DONE]":
            self.last, self.said = True, self.said or not self.failed
            return
        with contextlib.suppress(ValueError, RecursionError):
            part = json.loads(data)
        self._part(part)
        self.said = self.said or not (isinstance(part, dict) and part.get("error") and not part.get("choices"))

    def _part(self, part: Any) -> None:
        if not isinstance(part, dict):
            return
        self.failed = self.failed or bool(part.get("error"))
        if isinstance(part.get("usage"), dict):
            self.usage = part["usage"]
        for choice in part.get("choices") if isinstance(part.get("choices"), list) else ():
            if isinstance(choice, dict) and isinstance(choice.get("finish_reason"), str):
                self.reason = choice["finish_reason"] if choice["finish_reason"] in _FINISHED else OTHER

    def whole(self) -> bool:
        """Whether the reply says itself that it is finished. A stream needs its end mark or a reason to stop."""
        if not self.streamed and self.reason is None:
            with contextlib.suppress(ValueError, RecursionError):
                self._part(json.loads(self.rest))
        return not self.failed and (self.reason is not None or (self.streamed and self.last))

    def found(self) -> Dict[str, Any]:
        self.whole()

        def count(*names: str) -> Optional[int]:
            value: Any = self.usage
            for name in names:
                value = value.get(name) if isinstance(value, dict) else None
            return value if type(value) is int and value >= 0 else None
        return {"finish_reason": self.reason, "input_tokens": count("prompt_tokens"), "output_tokens": count("completion_tokens"),
                "cached_tokens": count("prompt_tokens_details", "cached_tokens")}


class ModelGate:
    """Open for one try of one task. `seconds` is that task's agent deadline, counted from the agent's first request.

    Harbor stops waiting for an agent at its deadline and leaves it running. The gate then has to be closed, or the
    agent could go on asking while its work is tested. `over` says whether Harbor has gone on. It is asked before every
    request and every part of a reply. A signal can come late, so `last_reply_at` is kept too: only that time, compared
    with the start of the tests, shows that nothing was handed over during them. It cannot show when a program read
    what it had been given: one that reads late finds an earlier part of a reply in its buffer.
    """

    def __init__(self, base: str, model: str, key: str, seconds: Optional[float] = None, log: Optional[Path] = None, over: Callable[[], bool] = lambda: False) -> None:
        parts = urllib.parse.urlsplit(base)
        if parts.scheme != "http" or parts.hostname not in ("127.0.0.1", "localhost") or not parts.port or parts.path.rstrip("/") != "/v1" or parts.query or parts.username:
            raise lane.HarnessError("the gate only leads to a server on this machine")
        if not re.fullmatch(r"[A-Za-z0-9_-]{24,200}", key):
            raise lane.HarnessError("a try's key must be long, or Harbor would blank a common word in its files")
        self.host, self.port, self.model, self.key, self.seconds, self.log = "127.0.0.1", parts.port, model, key, seconds, log
        self.open, self.broken, self.started, self.closed_because = True, False, None, None  # type: ignore[var-annotated]
        self.entries: List[Dict[str, Any]] = []
        self.over, self.last_reply_at = over, None  # type: ignore[var-annotated]
        self.lock, self._passing, self._timer = threading.RLock(), set(), None  # type: ignore[var-annotated]
        self.crowded_out = self.underway = 0
        self.longest = 0  # type: Optional[int]
        self.parsing, self._refusals, self._not_listed = threading.Lock(), 0, {}  # type: ignore[var-annotated]
        self._left = threading.Condition(self.lock)

    def __enter__(self) -> "ModelGate":
        if not UNIX_SOCKETS:
            raise lane.HarnessError(NO_UNIX_SOCKETS)
        self.folder = Path(tempfile.mkdtemp(prefix="ig-gate-"))  # short: a socket's path may have about 100 characters. Only this user may enter it
        try:
            self._server = _Server(str(self.folder / "model.sock"), _Handler)
            self._server.gate = self
            os.chmod(self.folder / "model.sock", 0o600)
        except BaseException:
            shutil.rmtree(self.folder, ignore_errors=True)
            raise
        threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True).start()
        return self

    def __exit__(self, *_error: Any) -> None:
        self.close_route("the_try_ended")
        with self._left:  # what was cut just now is still to be written down
            if not self._left.wait_for(lambda: not self.underway, SETTLE_SECONDS):
                self.broken = True
        self._server.shutdown()
        self._server.server_close()
        shutil.rmtree(self.folder, ignore_errors=True)

    def still_open(self) -> bool:
        if self.open and self.over():
            self.close_route("the_agent_ended")
        return self.open

    def enter(self) -> Optional[str]:
        """Let one request in, or say why not. The first one starts the task's time. `leave` ends each."""
        self.still_open()
        with self.lock:
            if not self.open:
                return CLOSED
            if self.underway >= AT_ONCE:
                return "too many requests at once"
            if self.started is None:
                self.started = time.monotonic()
                if self.seconds is not None:
                    self._timer = threading.Timer(self.seconds, self.close_route, ("deadline",))
                    self._timer.daemon = True
                    self._timer.start()
            self.underway += 1
            return None

    def allow_for(self, entry: Mapping[str, Any]) -> None:
        """Keep the longest reply that was ever asked for, also by a request that is still on its way at the end."""
        with self.lock:
            one = largest_limit([entry])
            self.longest = None if one is None or self.longest is None else max(one, self.longest)

    def leave(self, entry: Dict[str, Any]) -> None:
        with self._left:
            self.note(entry)
            self.underway -= 1
            self._left.notify_all()

    def since_start(self) -> float:
        return round(time.monotonic() - (self.started or time.monotonic()), 3)

    def close_route(self, why: str) -> None:
        """No request passes from now on, and one on its way is cut, which also stops the server's reply."""
        with self.lock:
            if self.open:
                self.open, self.closed_because = False, why
            passing = list(self._passing)
        if self._timer is not None:
            self._timer.cancel()
        for connections in passing:
            for connection in connections:
                _cut(connection)

    def watch(self, connections: Any, on: bool) -> bool:
        """The two ends of a request on its way, to be cut when the route closes."""
        with self.lock:
            if not on:
                self._passing.discard(connections)
            elif self.open:
                self._passing.add(connections)
            return self.open

    def note(self, entry: Dict[str, Any]) -> None:
        """Every request that was let in is written down. Nobody may fill Runner's memory or its disk with them: after
        `MOST_NOTED` the route closes, and of as many refusals the rest is only counted."""
        with self.lock:
            if "settings" not in entry:
                self._refusals += 1
                if self._refusals > MOST_NOTED:
                    self._not_listed[entry["end"]] = self._not_listed.get(entry["end"], 0) + 1
                    return
            self.entries.append(entry)
            if len(self.entries) - min(self._refusals, MOST_NOTED) >= MOST_NOTED and self.open:
                self.close_route("too_many_requests")
            if self.log is not None:
                try:
                    with open(self.log, "a", encoding="utf-8") as handle:
                        handle.write(json.dumps(entry, sort_keys=True) + "\n")
                except OSError:
                    self.broken = True

    def summary(self) -> Dict[str, Any]:
        with self.lock:
            found = summarize(self.entries, self.broken, self.closed_because)
            found.update({end: found[end] + more for end, more in self._not_listed.items()})
            return {**found, "largest_reply_limit_sent": self.longest, "replies_not_finished": found["replies_not_finished"] + self.underway, "connections_closed_for_room": self.crowded_out, "last_reply_at": self.last_reply_at}


def path_problem() -> Optional[str]:
    """Why no gate could open its socket in this user's folder for temporary files, or None. Asked before a run starts."""
    longest = 103 if sys.platform == "darwin" else 107  # what the system takes as a socket's path
    if len(os.fsencode(tempfile.gettempdir())) + len("/ig-gate-12345678/model.sock") > longest:
        return "the folder for temporary files has too long a name for a socket. Set TMPDIR to a shorter one, such as /tmp"
    return None


def read(log: Path) -> List[Dict[str, Any]]:
    """The requests that a gate wrote down, also after its Runner was killed. Then the last line can be cut, and one on
    its way at that moment is missing."""
    try:
        *lines, _cut_off = log.read_bytes().split(b"\n")
    except FileNotFoundError:
        return []
    try:
        entries = [json.loads(line) for line in lines]
    except ValueError:  # a full disk can leave a part of a line in the middle
        entries = [None]
    if not all(isinstance(entry, dict) and entry.get("end") in ENDS for entry in entries):
        raise lane.HarnessError("a gate's record of another shape than Runner writes")
    return entries


def largest_limit(entries: Any) -> Optional[int]:
    """The longest reply that any of these requests allowed, 0 if they left it to the server, or None without any bound."""
    largest = 0
    for entry in entries:
        named = [entry["settings"][name] for name in ("max_tokens", "max_completion_tokens") if entry["settings"].get(name) is not None]
        if "n_predict" in entry["other_fields"] or entry["settings"].get("n") not in (None, 1) or any(type(limit) is not int or limit < 0 for limit in named):
            return None
        largest = max([largest, *named])
    return largest


def summarize(entries: List[Mapping[str, Any]], broken: bool = False, closed_because: Optional[str] = None) -> Dict[str, Any]:
    """One try's requests in numbers. A list has one entry for each different value, so more than one means that it changed.

    Tokens are a total only if every request that reached the server came with its counts. A reply that was cut, by the
    deadline, by the agent or by the server, was written and paid for as well, and nobody has its count.
    """
    asked = [entry for entry in entries if "settings" in entry]
    reached = [entry for entry in asked if entry.get("reached_the_server", True)]
    more = []

    def different(name: str, values: Any) -> List[Any]:
        kept: List[Any] = []
        for value in values:
            if len(kept) <= SHOWN and value not in kept:  # one more than is shown says that there were more
                kept.append(value)
        if len(kept) > SHOWN:
            more.append(name)
        return kept[:SHOWN]
    found: Dict[str, Any] = {"requests": len(asked), "reached_the_server": len(reached), **{end: sum(entry["end"] == end for entry in entries) for end in ENDS}}
    for name in ("input_tokens", "output_tokens", "cached_tokens"):
        counts = [entry.get(name) for entry in reached]  # beside an error a count is only what the server had said until then
        whole = None not in counts and not any(entry.get("error_inside") for entry in reached)
        found[name], found[name + "_at_least"] = sum(counts) if whole else None, sum(count or 0 for count in counts)
    found.update({
        # Any of these can have cost up to one whole reply, which no server log shows. An error has another status.
        "replies_not_finished": sum(entry["end"] != "answered" and entry.get("status") in (None, 200) for entry in reached),
        "replies_begun": sum(entry.get("status") == 200 and "first_byte_seconds" in entry for entry in reached),
        "requests_without_output_count": sum(entry.get("output_tokens") is None for entry in reached),
        "seconds": round(sum(entry["seconds"] for entry in asked), 3), "seconds_without_an_answer": round(sum(entry["seconds"] for entry in asked if entry["end"] != "answered"), 3),
        "sampler_sent": different("sampler_sent", ({name: entry["settings"][name] for name in SAMPLER if name in entry["settings"]} for entry in asked)),
        "largest_reply_limit_sent": largest_limit(asked), "reply_limit_sent": different("reply_limit_sent", (entry["settings"].get("max_completion_tokens", entry["settings"].get("max_tokens")) for entry in asked)),
        "reasoning_effort_sent": different("reasoning_effort_sent", (entry["settings"].get("reasoning_effort") for entry in asked)),
        "other_fields_sent": sorted({name for entry in asked for name in entry["other_fields"]}), "requests_with_unknown_fields": sum(bool(entry.get("unknown_fields")) for entry in asked),
        "system_sha256": different("system_sha256", (entry["system_sha256"] for entry in asked)), "tools_sha256": different("tools_sha256", (entry["tools_sha256"] for entry in asked)),
        "client": different("client", (entry["client"] for entry in asked)), "longest_wait_seconds": max((entry.get("first_byte_seconds", entry["seconds"]) for entry in asked), default=None),
        # The longest history, and how many of its replies came back with their thinking.
        "earlier_replies": max((entry.get("earlier_replies", 0) for entry in asked), default=0), "earlier_replies_with_reasoning": max((entry.get("earlier_replies_with_reasoning", 0) for entry in asked), default=0),
        "gate_fault": broken, "closed_because": closed_because})
    return {**found, "more_values_than_shown": more}
