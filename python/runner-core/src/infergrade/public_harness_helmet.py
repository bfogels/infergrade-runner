"""Experimental: HELMET's fixed-passage question answering, run by HELMET's own unmodified `eval.py`.

HELMET writes every prompt, sends every request and grades every reply. But its exit code says nothing
about completeness: a failed request drops the item from the average, and a lost dataset still exits 0.
So the same command runs against three loopback endpoints, and Runner only counts:

  plan    every request gets the reply ".". This shows exactly what HELMET will ask, and which items any reply passes.
  record  every request goes to the model server byte for byte, and both sides are saved.
  replay  only saved replies are given out. Used to regrade, and to continue a run that was stopped.

There is a score only if every planned item was answered and graded. The passages are fixed in the data
files, so this measures answering from given passages. It does not measure retrieval.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import contextlib
import hashlib
import http.client
import http.server
import json
import os
from pathlib import Path
import select
import socket
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Deque, Dict, Iterator, List, Mapping, Optional, Tuple
import urllib.parse

from . import __version__, public_harness as lane
from .atomic_json import write_json_atomic
from .process_locks import file_lock

HARNESS = "helmet"
REQUEST_VERSION = "infergrade.helmet_rag_request.experimental_v1"
REPORT_VERSION = "infergrade.helmet_rag_report.experimental_v1"
RESCORE_VERSION = "infergrade.helmet_rag_rescore.experimental_v1"
DATASETS = ("kilt_nq", "kilt_triviaqa", "kilt_hotpotqa", "kilt_popqa_3")
INPUT_TOKENS = (8192, 16384, 32768, 65536, 131072)  # the lengths in HELMET's own configurations
ORIGINS = ("synthetic", "unpinned_local_copy")  # no HELMET data file is pinned yet: the archive states no licence
CONFIG = "configs/rag_short.yaml"
FIXED = {"questions": 100, "shots": 2, "generation_max_length": 20, "seed": 42}  # as in that file, and HELMET's default seed
_NOT_TOKENIZER = (".safetensors", ".bin", ".gguf", ".pt", ".pth", ".h5", ".msgpack", ".onnx")  # weights, which no tokenizer reads
HEADLINE = "substring_exact_match"
PER_ITEM = (HEADLINE, "exact_match", "f1")
LIMITS = {"wall_seconds": (30, 7 * 24 * 3600), "total_output_tokens": (1, 50_000_000)}
ANY_REPLY = "."  # normalizes to nothing, so only a gold answer that also normalizes to nothing can match it
REQUESTS_PER_ITEM = 18  # HELMET's 6 tries times the 3 of its client. More means its endless retry of "429".
MISROUTED = ("gpt", "claude", "gemini", "togetherapi", "tgi")  # HELMET picks its client by these parts of the name
_RETRY_HEADERS = ("content-type", "retry-after", "retry-after-ms", "x-should-retry")  # what the client acts on
RESUMABLE = ("running", "killed", "interrupted", "wall_time_limit", "output_token_limit", "memory_pressure_critical")


def validate_request(payload: Any) -> Dict[str, Any]:
    request = lane._exact(payload, "request", {"request_version": str, "dataset": str, "data": dict, "tokenizer": dict, "input_tokens": int,
                                               "questions": int, "thinking": bool, "server": dict, "limits": dict})
    if request["request_version"] != REQUEST_VERSION:
        raise lane.HarnessError("request_version must be %s" % REQUEST_VERSION)
    lane._exact(request["data"], "data", dict.fromkeys(("test_file", "test_sha256", "demo_file", "demo_sha256", "origin"), str))
    lane._exact(request["tokenizer"], "tokenizer", {"path": str, "sha256": str})
    lane._exact(request["server"], "server", {"url": str, "label": str, "stand_in": bool})
    lane._exact(request["limits"], "limits", dict.fromkeys(LIMITS, int))
    for name, value, allowed in (("dataset", request["dataset"], DATASETS), ("input_tokens", request["input_tokens"], INPUT_TOKENS),
                                 ("data.origin", request["data"]["origin"], ORIGINS)):
        if value not in allowed:
            raise lane.HarnessError("%s must be one of %s" % (name, ", ".join(map(str, allowed))))
    if not 1 <= request["questions"] <= FIXED["questions"]:
        raise lane.HarnessError("questions must be between 1 and %d" % FIXED["questions"])
    for name, (low, high) in LIMITS.items():
        if not low <= request["limits"][name] <= high:
            raise lane.HarnessError("limits.%s must be between %d and %d" % (name, low, high))
    if not lane._LABEL.fullmatch(request["server"]["label"]):
        raise lane.HarnessError("server.label may hold letters, digits, dot, dash and underscore")
    try:
        url = urllib.parse.urlsplit(request["server"]["url"])
        good = url.scheme == "http" and url.hostname in lane._LOOPBACK and url.port and url.path.rstrip("/") == "/v1" and not (url.query or url.fragment or url.username or url.password)
    except ValueError:
        good = False
    if not good:
        raise lane.HarnessError("server.url must look like http://127.0.0.1:<port>/v1")
    for name in ("test_file", "demo_file"):
        if "," in request["data"][name] or not os.path.isabs(request["data"][name]):  # HELMET splits this argument at commas
            raise lane.HarnessError("data.%s must be an absolute path without a comma" % name)
        if not request["data"][name].endswith(".jsonl"):  # HELMET reads other endings in another way
            raise lane.HarnessError("data.%s must end in .jsonl" % name)
    folder = request["tokenizer"]["path"]
    if not os.path.isabs(folder) or any(part in folder.lower() for part in MISROUTED):
        raise lane.HarnessError("tokenizer.path must be absolute and must not contain %s: HELMET picks its client by those words" % ", ".join(MISROUTED))
    return request


def check_files(request: Mapping[str, Any]) -> None:
    data, tokenizer = request["data"], request["tokenizer"]
    for what, path, digest in (("test file", data["test_file"], data["test_sha256"]), ("demo file", data["demo_file"], data["demo_sha256"]),
                               ("tokenizer", os.path.join(tokenizer["path"], "tokenizer.json"), tokenizer["sha256"])):
        if not Path(path).is_file() or lane._sha256_file(Path(path)) != digest:
            raise lane.HarnessError("the %s is missing or is not the requested file" % what)


def tokenizer_files(folder: Path) -> List[List[str]]:
    """Name and digest of every file a tokenizer may be read from. Several of them change prompts, and a new or missing one counts too."""
    return [[path.name, lane._sha256_file(path)] for path in sorted(folder.iterdir()) if path.is_file() and path.suffix not in _NOT_TOKENIZER]


def configuration(request: Mapping[str, Any], plan: List[Mapping[str, Any]]) -> Dict[str, Any]:
    """What was changed from HELMET's own file, and how many questions there really were. The number asked for is only a ceiling."""
    with open(request["data"]["test_file"], encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    key = "id" if rows and "id" in rows[0] else "question"
    changed = [name for name, differs in (("use_chat_template", True), ("input_max_length", request["input_tokens"] > 65536),
                                          ("max_test_samples", request["questions"] != FIXED["questions"]), ("thinking", request["thinking"])) if differs]
    return {"file": CONFIG, "use_chat_template": True, "changed_from_file": changed,
            "questions": {"at_most": request["questions"], "in_file": len({row[key] for row in rows}), "planned": len({item["group"] for item in plan})}}


def upstream(home: Path, spec: Mapping[str, Any]) -> Path:
    """The verified checkout. `eval.py` imports from its own folder, so nothing else may lie there."""
    folder, pinned = home / "scorers" / HARNESS, set(spec["scorers"][HARNESS]["files"])
    found = {path.relative_to(folder).as_posix() for path in folder.rglob("*") if not path.is_dir() or path.is_symlink()}
    if found != pinned:
        raise lane.HarnessError("the HELMET folder holds other files than the pinned ones: %s" % ", ".join(sorted(found ^ pinned)[:3]))
    return folder


def eval_command(python: Path, request: Mapping[str, Any], base: str, output: Path) -> List[str]:
    """HELMET's public options only. All three passes differ in the endpoint and the output folder, nothing else."""
    data = request["data"]
    command = [str(python), "eval.py", "--config", CONFIG, "--use_vllm_serving", "--endpoint_url", base + "/", "--api_key", "none",
               "--model_name_or_path", request["tokenizer"]["path"], "--use_chat_template", "True",  # rag_short.yaml says False. Its file for vLLM says True, as a chat endpoint needs
               "--datasets", request["dataset"], "--test_files", data["test_file"], "--demo_files", data["demo_file"],
               "--input_max_length", str(request["input_tokens"]), "--generation_max_length", str(FIXED["generation_max_length"]),
               "--max_test_samples", str(request["questions"]), "--shots", str(FIXED["shots"]), "--seed", str(FIXED["seed"]),
               "--no_cuda", "--num_workers", "0", "--output_dir", str(output)]
    # --thinking alone keeps the stop at the first newline, because HELMET clears it after the client copied it.
    return command + (["--thinking", "--stop_new_line", "False"] if request["thinking"] else [])


# The loopback endpoint -----------------------------------------------------------------------

def _completion(text: str) -> bytes:
    return json.dumps({"id": "plan", "object": "chat.completion", "created": 0, "model": "plan", "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                       "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}).encode()


def _read_reply(body: Any) -> Optional[Dict[str, Any]]:
    """What HELMET will take from a 200 answer, or None if it cannot use it."""
    try:
        reply = json.loads(body)
        choice, usage = reply["choices"][0], reply["usage"]
        message = choice["message"]
        content, thought = message.get("content"), message.get("reasoning_content") or message.get("reasoning")
        if content is not None and not isinstance(content, str):
            return None
        counts = [usage["prompt_tokens"], usage["completion_tokens"]]
        if any(type(count) is not int or count < 0 for count in counts):  # HELMET takes any value here, Runner does not count with it
            return None
        named, ending = reply.get("model"), choice.get("finish_reason")
        return {"choices": len(reply["choices"]), "model_sha256": hashlib.sha256(named.encode()).hexdigest() if isinstance(named, str) and named else None,
                "has_text": bool(content), "has_content": content is not None, "finish": ending if ending in ("stop", "length") else "missing" if ending is None else "other", "input_tokens": counts[0],
                "output_tokens": counts[1], "reasoning": bool(thought) or "</think>" in (content or "") or "<think>" in (content or ""),
                "reply_sha256": hashlib.sha256((content or "").encode()).hexdigest()}
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return None


class Endpoint:
    """One pass's loopback server. Never changes a request or a reply; `asked` holds what arrived."""

    def __init__(self, forward: Optional[str] = None, journal: Optional[Path] = None, saved: Optional[Mapping[str, List[str]]] = None,
                 constant: Optional[bytes] = None, attempt: int = 0, tokens_left: Optional[int] = None) -> None:
        self.forward = urllib.parse.urlsplit(forward) if forward else None
        self.journal, self.constant, self.attempt = journal, constant, attempt
        self.saved: Dict[str, Deque[str]] = {key: deque(bodies) for key, bodies in (saved or {}).items()}
        self.asked: List[Dict[str, Any]] = []
        self.unknown = 0
        self.tokens_left, self.out_of_tokens = tokens_left, False
        self.in_flight = self.most_in_flight = self.output_tokens = 0
        self.lock, self.stopping, self.started = threading.Lock(), threading.Event(), time.monotonic()

    def __enter__(self) -> "Endpoint":
        owner = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:
                self.close_connection = True  # one request per connection, so a readable socket means the client left
                owner._answer(self, self.rfile.read(int(self.headers["Content-Length"])))

            def log_message(self, *_args: Any) -> None:
                pass

        class Server(http.server.ThreadingHTTPServer):
            request_queue_size, daemon_threads = 128, True

            def handle_error(self, *_args: Any) -> None:
                pass

        self.server = Server(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = "http://127.0.0.1:%d/v1" % self.server.server_address[1]
        return self

    def __exit__(self, *_args: Any) -> None:
        self.stopping.set()
        self.server.shutdown()
        deadline = time.monotonic() + 10
        while self.in_flight and time.monotonic() < deadline:  # let the last requests reach the journal
            time.sleep(0.02)
        self.server.server_close()
        self.thread.join()

    def _answer(self, handler: Any, body: bytes) -> None:
        key, begun = hashlib.sha256(body).hexdigest(), time.monotonic()
        with self.lock:
            self.in_flight += 1
            self.most_in_flight = max(self.most_in_flight, self.in_flight)
            entry: Dict[str, Any] = {"attempt": self.attempt, "key": key, "begun": round(begun - self.started, 3), "in_flight": self.in_flight, "source": "server"}
            self.asked.append(entry)
            queue = self.saved.get(key)
            kept = queue.popleft() if queue else None
        reply: Optional[Tuple[int, List[Tuple[str, str]], bytes]] = None
        try:
            if self.constant is not None:
                reply, entry["source"] = (200, [("content-type", "application/json")], self.constant), "plan"
            elif kept is not None:
                reply, entry["source"] = (200, [("content-type", "application/json")], kept.encode()), "saved"
            elif self.forward is None:
                self.unknown += 1
                reply = (404, [("x-should-retry", "false")], b'{"error":{"message":"no saved reply to this request"}}')
            else:
                reply = self._ask(handler, body, entry)
            entry["status"] = reply[0] if reply else None
            read = _read_reply(reply[2]) if reply and reply[0] == 200 else None
            if read:
                entry["reply"] = read
                with self.lock:
                    self.output_tokens += read["output_tokens"] if entry["source"] == "server" else 0
            if reply is None:
                with contextlib.suppress(OSError):
                    handler.connection.shutdown(socket.SHUT_RDWR)  # the server gave no answer, so give none either
                return
            handler.send_response(reply[0])
            for name, value in reply[1] + [("Content-Length", str(len(reply[2]))), ("Connection", "close")]:
                handler.send_header(name, value)
            handler.end_headers()
            handler.wfile.write(reply[2])
        except OSError:
            entry["problem"] = "stopped" if self.stopping.is_set() else "client_left"  # Runner ended HELMET, or HELMET gave up
        finally:
            entry["seconds"] = round(time.monotonic() - begun, 3)
            with self.lock:
                if self.journal:
                    whole = {**entry, "request": body.decode("utf-8", "replace"), "response": reply[2].decode("utf-8", "replace") if reply else None}
                    with os.fdopen(os.open(str(self.journal), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "wb") as handle:
                        handle.write(json.dumps(whole).encode() + b"\n")
                self.in_flight -= 1

    def _ask(self, handler: Any, body: bytes, entry: Dict[str, Any]) -> Optional[Tuple[int, List[Tuple[str, str]], bytes]]:
        """Pass one request on. When the client gives up, hang up on the server too, as a direct connection would."""
        assert self.forward is not None
        connection = http.client.HTTPConnection(self.forward.hostname or "127.0.0.1", self.forward.port, timeout=30)
        try:
            with self.lock:  # requests already with the server cannot be counted yet, so up to 32 replies can still come on top
                self.out_of_tokens |= self.tokens_left is not None and self.output_tokens >= self.tokens_left
            if self.stopping.is_set() or self.out_of_tokens:
                entry["problem"] = "stopped"
                return None
            connection.request("POST", handler.path, body, {"Content-Type": handler.headers.get("Content-Type", "application/json"),
                                                            "Authorization": handler.headers.get("Authorization", "")})
            while True:
                ready, _, _ = select.select([connection.sock, handler.connection], [], [], 0.25)
                if self.stopping.is_set():
                    entry["problem"] = "stopped"
                    return None
                if connection.sock in ready:
                    break
                if handler.connection in ready:
                    entry["problem"] = "client_left"
                    return None
            response = connection.getresponse()
            data = response.read()
            return response.status, [(name, value) for name, value in response.getheaders() if name.lower() in _RETRY_HEADERS], data
        except (OSError, http.client.HTTPException) as error:
            entry["problem"] = "stopped" if self.stopping.is_set() else "no_answer: %s" % type(error).__name__
            return None
        finally:
            connection.close()


def read_journal(path: Path) -> List[Dict[str, Any]]:
    return lane._jsonl(path) if path.is_file() else []


def usable(entry: Mapping[str, Any]) -> bool:
    """HELMET received this reply whole, and its content and token counts can be read."""
    return entry.get("status") == 200 and entry.get("reply") is not None and not entry.get("problem")


def tokens_spent(entries: List[Mapping[str, Any]]) -> int:
    """What the server wrote for this run in all attempts, also in replies that HELMET no longer waited for."""
    return sum(entry["reply"]["output_tokens"] for entry in entries if entry["source"] == "server" and entry.get("reply"))


def saved_replies(entries: List[Mapping[str, Any]]) -> Dict[str, List[str]]:
    found: Dict[str, List[str]] = defaultdict(list)
    for entry in entries:
        if usable(entry) and entry["source"] == "server":
            found[entry["key"]].append(entry["response"])
    return found


# HELMET's own output -------------------------------------------------------------------------

def read_output(folder: Path) -> Optional[Dict[str, Any]]:
    """The one result file HELMET wrote, or None. Its separate score file has to agree."""
    files = sorted(folder.glob("*.json")) if folder.is_dir() else []
    if not files:
        return None
    if len(files) > 1:
        raise lane.HarnessError("HELMET wrote more than one result file")
    score = files[0].with_name(files[0].name + ".score")
    try:
        result = lane._load(files[0])
        if not score.is_file() or lane._load(score) != result["averaged_metrics"]:
            return None  # stopped while writing
        return result
    except (ValueError, KeyError):
        return None


def _prompt(messages: Any) -> str:
    return lane._digest(messages)


def planned(result: Mapping[str, Any], entries: List[Mapping[str, Any]], bodies: Mapping[str, bytes], special: List[str]) -> List[Dict[str, Any]]:
    """HELMET's schedule, item by item, from its own dry pass."""
    keys = {_prompt(json.loads(body)["messages"]): key for key, body in bodies.items()}
    plan = []
    for index, row in enumerate(result["data"]):
        prompt = _prompt(row["input_text"])
        if prompt not in keys:
            raise lane.HarnessError("HELMET saved a prompt that it did not send")
        shown = "\n".join(message["content"] for message in row["input_text"])
        source = json.dumps([row["question"], row["ctxs"], row["demos"]], ensure_ascii=False)
        plan.append({"index": index, "group": lane._digest(row.get("id") or row["question"]), "key": keys[prompt], "prompt_sha256": prompt, "gold_sha256": lane._digest(row["answer"]),
                     "passages": len(row["ctxs"]), "passages_sent_whole": sum(context["text"] in shown for context in row["ctxs"]),
                     "tokenizer_marks_in_prompt": any(mark in shown and mark not in source for mark in special),
                     "passes_with_any_reply": bool(row[HEADLINE])})
    if Counter(item["key"] for item in plan) != Counter(entry["key"] for entry in entries):
        raise lane.HarnessError("HELMET's dry pass did not return every item it asked about")
    return plan


def tokenizer_marks(folder: Path) -> List[str]:
    """Marks such as [CLS] that this tokenizer may add. HELMET can leave them in a shortened prompt."""
    path = folder / "tokenizer_config.json"
    config = lane._load(path) if path.is_file() else {}
    marks = [config.get(name) for name in ("bos_token", "cls_token", "eos_token", "sep_token")]
    return sorted({text for mark in marks for text in [mark.get("content") if isinstance(mark, dict) else mark] if isinstance(text, str) and text})


def match(plan: List[Mapping[str, Any]], result: Optional[Mapping[str, Any]], entries: List[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Every planned item once, with what became of it. HELMET leaves failed items out but keeps the order."""
    rows = deque(result["data"] if result else [])
    by_key: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for entry in entries:
        by_key[entry["key"]].append(entry)
    replies = {key: deque(entry for entry in found if usable(entry)) for key, found in by_key.items()}
    copies, items = Counter(item["key"] for item in plan), []
    for planned_item in plan:
        key = planned_item["key"]
        item = {name: value for name, value in planned_item.items() if name != "key"}
        reply = replies[key].popleft() if replies.get(key) else None
        item.update(requests=len(by_key[key]), scores=None, seconds=reply["seconds"] if reply else None, reply=reply["reply"] if reply else None)
        if copies[key] > 1:
            # HELMET names neither the row in a request nor the request in a result, and replies arrive in any order.
            # So nothing shows which reply got which grade. The summary still counts these replies.
            item.update(identical_rows=copies[key], seconds=None, reply=None)
        if rows and _prompt(rows[0]["input_text"]) == item["prompt_sha256"] and lane._digest(rows[0]["answer"]) == item["gold_sha256"]:
            row = rows.popleft()
            item["scores"] = {name: float(row[name]) for name in PER_ITEM}
            item["status"] = "graded"
        elif reply:
            item["status"] = "answered_without_content" if not reply["reply"]["has_content"] else "answered_not_graded"
        else:
            item["status"] = "failed" if any(entry.get("problem") != "stopped" for entry in by_key[key]) else "not_answered"
        items.append(item)
    if rows:
        raise lane.HarnessError("HELMET graded an item that it did not plan")
    return items


def summarize(plan: List[Mapping[str, Any]], items: List[Mapping[str, Any]], entries: List[Mapping[str, Any]], result: Optional[Mapping[str, Any]], complete: bool) -> Dict[str, Any]:
    replies = [entry["reply"] for entry in entries if usable(entry)]
    return {"items_planned": len(plan), "questions": len({item["group"] for item in plan}), "statuses": dict(sorted(Counter(item["status"] for item in items).items())),
            # HELMET's own averages, from 0 to 100, copied. Missing unless every planned item is in them.
            "scores": {name: result["averaged_metrics"][name] for name in PER_ITEM} if complete and result else None,
            "items_that_any_reply_passes": sum(item["passes_with_any_reply"] for item in plan),
            "items_with_passages_cut": sum(item["passages_sent_whole"] < item["passages"] for item in plan),
            "items_with_tokenizer_marks": sum(item["tokenizer_marks_in_prompt"] for item in plan),
            "replies_cut_at_token_limit": sum(reply["finish"] == "length" for reply in replies), "replies_with_reasoning": sum(reply["reasoning"] for reply in replies),
            "input_tokens": sum(reply["input_tokens"] for reply in replies), "output_tokens": sum(reply["output_tokens"] for reply in replies)}


# Passes --------------------------------------------------------------------------------------

@contextlib.contextmanager
def _pass(home: Path, spec: Mapping[str, Any], request: Mapping[str, Any], endpoint: Endpoint, output: Path, log: Path) -> Iterator[Any]:
    """One run of `eval.py`, with an empty home folder, so nothing that `datasets` cached before can be read."""
    folder = upstream(home, spec)
    output.mkdir(mode=0o700)  # must be new: HELMET takes a file it finds there for its own result
    with tempfile.TemporaryDirectory(dir=str(output.parent), prefix="home-") as scratch, \
            lane.leashed(eval_command(home / "venv/bin/python", request, endpoint.base, output), lane.harness_env(home, Path(scratch)), log, folder) as child:
        yield child


def _dry_pass(home: Path, spec: Mapping[str, Any], request: Mapping[str, Any], private: Path, endpoint: Endpoint, name: str,
              stop: Any, deadline: float) -> Dict[str, Any]:
    with _pass(home, spec, request, endpoint, private / name, private / (name + ".log")) as child:
        while child.poll() is None:
            if stop.reason or time.monotonic() > deadline:
                raise lane.HarnessError(stop.reason or "the wall time limit was reached in the %s pass" % name)
            time.sleep(0.1)
    result = read_output(private / name)
    if child.returncode or result is None:
        raise lane.HarnessError("HELMET gave no result in the %s pass; see private/%s.log" % (name, name))
    return result


def make_plan(home: Path, spec: Mapping[str, Any], request: Mapping[str, Any], private: Path, stop: Any, deadline: float) -> List[Dict[str, Any]]:
    journal = private / "plan-requests.jsonl"
    with Endpoint(constant=_completion(ANY_REPLY), journal=journal) as endpoint:
        result = _dry_pass(home, spec, request, private, endpoint, "plan", stop, deadline)
    entries = read_journal(journal)
    plan = planned(result, entries, {entry["key"]: entry["request"].encode() for entry in entries}, tokenizer_marks(Path(request["tokenizer"]["path"])))
    write_json_atomic(str(private / "plan.json"), plan)
    return plan


def _identity(request: Mapping[str, Any], harness: Mapping[str, Any], spec: Mapping[str, Any]) -> Dict[str, Any]:
    data = {key: value for key, value in request["data"].items() if not key.endswith("_file")}  # digests, not local paths
    return {"request_version": REQUEST_VERSION, "harness": dict(harness), "upstream_commit": spec["scorers"][HARNESS]["commit"], "dataset": request["dataset"], "data": data,
            "tokenizer_sha256": request["tokenizer"]["sha256"], "tokenizer_files_sha256": lane._digest(tokenizer_files(Path(request["tokenizer"]["path"]))),
            "tokenizer_path_sha256": hashlib.sha256(request["tokenizer"]["path"].encode()).hexdigest(),
            "input_tokens": request["input_tokens"], "questions": request["questions"], "thinking": request["thinking"], "server": request["server"], "limits": request["limits"],
            "generation": {"use_chat_template": True, "temperature": 0.0, "top_p": 1.0, "seed": FIXED["seed"], "max_tokens": FIXED["generation_max_length"] + (32768 if request["thinking"] else 0),
                           "stop": None if request["thinking"] else ["\n", "\n\n"], "shots": FIXED["shots"]},
            "runner": {"version": __version__, "lane_sha256": lane._digest([lane._sha256_file(Path(name)) for name in (__file__, lane.__file__)])}}


def request_problem(identity: Mapping[str, Any], entries: List[Mapping[str, Any]]) -> Optional[str]:
    """The settings HELMET really sent, read from the saved requests."""
    wanted = {**{key: identity["generation"][key] for key in ("temperature", "top_p", "seed", "max_tokens")}, "stop": identity["generation"]["stop"]}
    for entry in entries:
        body = json.loads(entry["request"])
        if {key: body.get(key) for key in wanted} != wanted or set(body) != {"model", "messages", *wanted}:
            return "helmet_sent_other_settings"
    return None


def reply_problem(identity: Mapping[str, Any], entries: List[Mapping[str, Any]]) -> Optional[str]:
    """HELMET grades the text of any 200 answer. This asks whether the answers can be those of one model that kept to the request.

    HELMET's own files and grades stay as they are; only the score is withheld.
    """
    replies = [entry["reply"] for entry in entries if usable(entry)]
    if any(reply["choices"] != 1 for reply in replies):
        return "server_sent_more_than_one_choice"
    if any(reply["finish"] not in ("stop", "length") for reply in replies):  # a reply cut at the limit is an ordinary, counted one
        return "server_did_not_end_a_reply_properly"
    if any(not reply["input_tokens"] or reply["output_tokens"] > identity["generation"]["max_tokens"] or (reply["has_text"] and not reply["output_tokens"]) for reply in replies):
        return "server_token_counts_do_not_fit_the_request"
    names = {reply["model_sha256"] for reply in replies}
    if None in names:
        return "server_did_not_name_its_model"
    return "server_named_more_than_one_model" if len(names) > 1 else None


def evidence_class(request: Mapping[str, Any]) -> str:
    """A stand-in server or invented data can only show that the machinery works."""
    return "plumbing_check" if request["server"]["stand_in"] or request["data"]["origin"] == "synthetic" else "community_observation"


def run(payload: Any, output: Path, cache: Path, *, resume: bool = False, say: Callable[[str], None] = lambda line: None,
        poll_seconds: float = 0.5) -> Dict[str, Any]:
    if os.name != "posix":
        raise lane.HarnessError("this experimental command supports macOS and Linux only")
    request, output = validate_request(payload), output.resolve()
    if output.exists() and not (output / "run.json").is_file() and any(path.name != ".lock" for path in output.iterdir()):
        raise lane.HarnessError("the output folder is not empty and holds no earlier run")
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    output.mkdir(parents=True, exist_ok=True)
    busy = "Another public benchmark run is active."
    with file_lock(cache / "benchmark.lock", blocking=False, busy_message=busy), file_lock(output / ".lock", blocking=False, busy_message=busy):
        return _run_locked(request, output, cache, resume, say, poll_seconds)


def _carried(private: Path, plan: List[Mapping[str, Any]], record: Mapping[str, Any]) -> Dict[str, List[str]]:
    """Replies to keep when a stopped run continues. An item HELMET was already failing on must not get new tries."""
    asked = [attempt for attempt in record["attempts"] if attempt.get("asked")]  # one refused before that changed nothing
    if asked and asked[-1]["outcome"] not in RESUMABLE:
        raise lane.HarnessError("HELMET finished this run, so there is nothing to continue; start a new folder")
    entries = read_journal(private / "requests.jsonl")
    saved = saved_replies(entries)
    problem = reply_problem(record["identity"], entries)
    if problem:
        raise lane.HarnessError("the saved replies cannot give a score (%s); start a new folder" % problem)
    if any(not usable(entry) and entry.get("problem") != "stopped" and entry["key"] not in saved for entry in entries):
        raise lane.HarnessError("a request had already failed when this run stopped, and continuing would give it extra tries; start a new folder")
    wanted = Counter(item["key"] for item in plan)
    if any(len(bodies) > wanted[key] for key, bodies in saved.items()):
        raise lane.HarnessError("the saved replies do not fit the plan; start a new folder")
    return saved


def _last(entries: List[Dict[str, Any]], number: int) -> List[Dict[str, Any]]:
    """What the last attempt saw. Replies it was given again from an earlier attempt are listed with source "saved"."""
    return [entry for entry in entries if entry["attempt"] == number]


def _verdict(request: Mapping[str, Any], identity: Mapping[str, Any], plan: List[Mapping[str, Any]], result: Optional[Mapping[str, Any]],
             everything: List[Dict[str, Any]], number: int) -> str:
    """HELMET ended by itself. Whether every planned item was answered, graded and accounted for is a separate question."""
    entries = _last(everything, number)
    if tokens_spent(everything) > request["limits"]["total_output_tokens"]:
        return "output_token_limit"
    if any(item["status"] != "graded" for item in match(plan, result, entries)):
        return "finished_without_every_item"
    if Counter(entry["key"] for entry in entries if usable(entry)) != Counter(item["key"] for item in plan):
        return "graded_replies_do_not_match_the_saved_ones"  # such as a reply whose token counts are not counts
    return request_problem(identity, entries) or reply_problem(identity, entries) or "finished"


def private_files(private: Path, number: int) -> Dict[str, str]:
    """Digests of the files a run keeps: HELMET's own, the journal and the plan."""
    files = [path for path in sorted((private / ("output-%d" % number)).glob("*")) + [private / "requests.jsonl", private / "plan.json"] if path.is_file()]
    return {str(path.relative_to(private)): lane._sha256_file(path) for path in files}


def build_report(request: Mapping[str, Any], identity: Mapping[str, Any], plan: List[Mapping[str, Any]], attempts: List[Mapping[str, Any]], private: Path) -> Dict[str, Any]:
    """The whole report from the request, the plan, the attempts and the saved files. `rescore` builds it again, so every field is compared."""
    attempt = attempts[-1]
    name, complete = "output-%d" % attempt["number"], attempt["outcome"] == "finished"
    entries, result = _last(read_journal(private / "requests.jsonl"), attempt["number"]), read_output(private / name)
    items = match(plan, result, entries)
    return {"report_version": REPORT_VERSION, "state": "complete" if complete else "incomplete", "outcome": attempt["outcome"], "experimental": True, "publishable": False,
            "evidence_class": evidence_class(request), "measures": "answers from fixed passages; not retrieval, not end-to-end RAG",
            "configuration": configuration(request, plan), "identity": identity, "identity_sha256": lane._digest(identity),
            "plan_sha256": lane._digest(plan), "reported_server": attempt["server"], "summary": summarize(plan, items, entries, result, complete),
            "load": {"helmet_threads": 32, "most_requests_at_once": attempt["most_requests_at_once"], "extra_requests": max(0, len(entries) - len(plan))},
            "items": items, "attempts": attempts, "private_files": private_files(private, attempt["number"])}


def _run_locked(request: Dict[str, Any], output: Path, cache: Path, resume: bool, say: Callable[[str], None], poll_seconds: float) -> Dict[str, Any]:
    spec = lane.harness_pins(lane.load_pins(), HARNESS)
    home = lane.harness_home(spec, cache)
    harness = lane.verify_prepared(home, spec)
    upstream(home, spec)
    check_files(request)
    record_path, private = output / "run.json", output / "private"
    identity, base = _identity(request, harness, spec), request["server"]["url"].rstrip("/")
    previous = lane._load(record_path) if record_path.is_file() else None
    if bool(previous) != resume:
        raise lane.HarnessError("this folder already holds a run; pass --resume to continue it, or choose a new folder" if previous else "there is no earlier run to resume in this folder")
    if previous and previous["identity"] != identity:
        raise lane.HarnessError("the earlier run used other settings (%s); start a new folder" % ", ".join(sorted(k for k in identity if previous["identity"].get(k) != identity[k])))
    attempts = list(previous["attempts"]) if previous else []
    for attempt in attempts:
        if attempt["outcome"] == "running":
            attempt["outcome"] = "killed"
    spent = sum(attempt["wall_seconds"] for attempt in attempts)
    before = lane.machine_sample()
    problem = lane.readiness_problem(before, lane.competing_benchmark(servers=False))
    if problem:
        raise lane.HarnessError("not started: %s" % problem)
    private.mkdir(exist_ok=True, mode=0o700)
    lane._trim_partial_line(private / "requests.jsonl")  # a kill can cut the last line
    plan = lane._load(private / "plan.json") if (private / "plan.json").is_file() else None
    if previous and plan and lane._digest(plan) != previous["plan_sha256"]:
        raise lane.HarnessError("the saved plan changed since the earlier attempt; start a new folder")
    carried = _carried(private, plan, {"identity": identity, "attempts": attempts}) if previous and plan else {}
    tokens_left = request["limits"]["total_output_tokens"] - tokens_spent(read_journal(private / "requests.jsonl"))
    # Over the limit no attempt can give a score. Right at the limit one can, if only the grading is missing.
    if plan and (tokens_left < 0 or tokens_left == 0 and sum(map(len, carried.values())) < len(plan)):
        raise lane.HarnessError("the output token limit of this run is used up; start a new folder")
    started, reason, seen, result = time.monotonic(), None, None, None
    deadline = started + request["limits"]["wall_seconds"] - spent
    attempt = {"number": len(attempts) + 1, "started_unix": int(time.time()), "wall_seconds": 0.0, "outcome": "running", "replies_carried": sum(map(len, carried.values()))}
    record: Dict[str, Any] = {"identity": identity, "identity_sha256": lane._digest(identity), "state": "incomplete", "plan_sha256": lane._digest(plan) if plan else None, "attempts": attempts + [attempt]}
    write_json_atomic(str(record_path), record)
    last = time.monotonic()
    try:
        with lane._Stop() as stop:
            if plan is None:
                say("planning: HELMET builds every prompt once, no model is asked")
                for leftover in ("plan", "plan-requests.jsonl", "plan.log"):  # of a kill during the plan
                    if (private / leftover).exists():
                        raise lane.HarnessError("the earlier attempt stopped while planning; start a new folder")
                plan = make_plan(home, spec, request, private, stop, deadline)
                record["plan_sha256"] = lane._digest(plan)
            lane._wait_ready(base + "/models", None, stop, min(time.monotonic() + 10, deadline), lambda: None)
            seen = lane.observe_server(base, {"server": {"mode": "attach"}}, None)
            problem = lane.server_change(seen, attempts, sum(map(len, carried.values())))
            if problem:
                raise lane.HarnessError(problem)
            attempt.update(server=seen, asked=True)
            write_json_atomic(str(record_path), record)
            wanted, name = Counter(item["key"] for item in plan), "output-%d" % attempt["number"]
            with Endpoint(forward=base, journal=private / "requests.jsonl", saved=carried,
                          attempt=attempt["number"], tokens_left=tokens_left) as endpoint:
                with _pass(home, spec, request, endpoint, private / name, private / (name + ".log")) as child:
                    shown = -1
                    while child.poll() is None and reason is None:
                        time.sleep(poll_seconds)
                        asked = list(endpoint.asked)
                        counts, answered = Counter(entry["key"] for entry in asked), sum(usable(entry) and "seconds" in entry for entry in asked)
                        if answered != shown:
                            shown = answered
                            say("%d of %d items answered" % (answered, len(plan)))
                        attempt["wall_seconds"] = round(time.monotonic() - started, 3)
                        if time.monotonic() - last >= 2:
                            last = time.monotonic()
                            write_json_atomic(str(record_path), record)
                        if stop.reason:
                            reason = stop.reason
                        elif any(key not in wanted for key in counts):
                            reason = "helmet_asked_something_unplanned"
                        elif any(count > REQUESTS_PER_ITEM * wanted[key] for key, count in counts.items()):
                            reason = "helmet_repeats_a_request_without_end"
                        elif time.monotonic() > deadline:
                            reason = "wall_time_limit"
                        elif endpoint.out_of_tokens or endpoint.output_tokens > tokens_left:
                            reason = "output_token_limit"
                        elif lane.machine_sample()["pressure_level"] == 4:
                            reason = "memory_pressure_critical"
                    if reason:
                        endpoint.stopping.set()  # before HELMET is ended, so open requests count as stopped and not as failed
            attempt.update(output_tokens=endpoint.output_tokens, most_requests_at_once=endpoint.most_in_flight)
            if reason is None:
                reason = "finished" if child.returncode == 0 else "harness_failed"
            after = attempt["server_after"] = lane.observe_server(base, {"server": {"mode": "attach"}}, None)
            if reason == "finished" and lane._replaced(seen, after):
                reason = "server_changed_during_the_run"
            if reason == "finished" and _identity(request, harness, spec) != identity:
                reason = "files_changed_during_the_run"
    except lane.HarnessError as error:
        reason = "refused: %s" % error
        raise
    finally:
        attempt.update(outcome=reason or "failed", wall_seconds=round(time.monotonic() - started, 3))
        write_json_atomic(str(record_path), record)
    result = read_output(private / name)
    if reason == "finished":
        reason = _verdict(request, identity, plan, result, read_journal(private / "requests.jsonl"), attempt["number"])
    attempt["outcome"], record["state"] = reason, "complete" if reason == "finished" else "incomplete"
    report = build_report(request, identity, plan, record["attempts"], private)
    write_json_atomic(str(output / "report.json"), report)
    write_json_atomic(str(record_path), record)
    return report


# Offline regrading ---------------------------------------------------------------------------

def rescore(output: Path, cache: Path, request_payload: Any) -> Dict[str, Any]:
    """Run HELMET again on the saved replies, with no model server. Needs the request, because the report holds no local paths."""
    output, request = output.resolve(), validate_request(request_payload)
    if not (output / "report.json").is_file():
        raise lane.HarnessError("there is no finished run in this folder")
    report, record, private = lane._load(output / "report.json"), lane._load(output / "run.json"), output / "private"
    if report.get("report_version") != REPORT_VERSION or report.get("state") != "complete":
        raise lane.HarnessError("only a complete run can be regraded")
    spec = lane.harness_pins(lane.load_pins(), HARNESS)
    home = lane.harness_home(spec, cache)
    check_files(request)
    identity = _identity(request, lane.verify_prepared(home, spec), spec)
    if lane._digest(record["identity"]) != lane._digest(identity):
        raise lane.HarnessError("the request, the tokenizer files, the prepared harness or this Runner is not the one of that run")
    attempt = record["attempts"][-1]
    found, listed = private_files(private, attempt["number"]), report.get("private_files")  # found first: no name is taken from the report
    if not isinstance(listed, dict) or set(listed) != set(found):
        raise lane.HarnessError("the report does not say what its saved files say: private_files")
    for name, digest in found.items():
        if listed[name] != digest:
            raise lane.HarnessError("a saved file changed since the run: %s" % name)
    plan, entries = lane._load(private / "plan.json"), read_journal(private / "requests.jsonl")
    first = read_output(private / ("output-%d" % attempt["number"]))
    # Nothing is taken from the report. Only times, the server's own words and the number of open requests have no other source than run.json.
    rebuilt = build_report(request, identity, plan, record["attempts"], private)
    # By their JSON, because Python takes 0 for False and 1 for True.
    wrong = sorted(key for key in {*report, *rebuilt} if key not in report or key not in rebuilt or lane._digest(report[key]) != lane._digest(rebuilt[key]))
    if {"state": record["state"], "plan": record["plan_sha256"], "identity": record["identity_sha256"]} != \
            {"state": "complete", "plan": lane._digest(plan), "identity": lane._digest(identity)}:
        wrong.append("run.json")
    if any(entry["key"] != hashlib.sha256(entry["request"].encode()).hexdigest() or
           entry.get("reply") != (_read_reply(entry["response"].encode()) if entry.get("status") == 200 else None) for entry in entries):
        wrong.append("requests.jsonl")
    if _verdict(request, identity, plan, first, entries, attempt["number"]) != "finished" or lane._replaced(attempt["server"], attempt["server_after"]):
        wrong.append("outcome")
    if wrong:
        raise lane.HarnessError("the report does not say what its saved files say: %s" % ", ".join(wrong))
    with tempfile.TemporaryDirectory(dir=str(private), prefix="rescore-") as scratch, lane._Stop() as stop:
        deadline = time.monotonic() + 3600
        if make_plan(home, spec, request, Path(scratch), stop, deadline) != plan:
            raise lane.HarnessError("HELMET plans other items now than the saved plan holds")
        with Endpoint(saved=saved_replies(entries)) as endpoint:
            again = _dry_pass(home, spec, request, Path(scratch), endpoint, "rescore", stop, deadline)
    assert first is not None
    # Rows with the same prompt may swap replies between two passes, so compare them as a set.
    rows = [sorted(lane._digest(row) for row in result["data"]) for result in (first, again)]
    result = {"rescore_version": RESCORE_VERSION, "identity_sha256": lane._digest(identity), "report_sha256": lane._digest(report), "model_server_used": False,
              "evidence_class": evidence_class(request), "publishable": False,
              "shows": "the saved replies get these grades again, and the report agrees with the saved files; no new observation, and nothing is signed",
              "items": len(plan), "requests_without_a_saved_reply": endpoint.unknown, "scores": {name: again["averaged_metrics"][name] for name in PER_ITEM},
              "identical": rows[0] == rows[1] and not endpoint.unknown and again["averaged_metrics"] == first["averaged_metrics"]}
    write_json_atomic(str(output / "rescore.json"), result)
    return result


def add_arguments(parser: argparse.ArgumentParser) -> None:
    actions = parser.add_subparsers(dest="helmet_action", required=True)
    ready = actions.add_parser("prepare", help="Download and verify the pinned HELMET code and its packages. Fetches no benchmark data.")
    ready.add_argument("--python", help="Python 3.11 to 3.13 to build the environment with.")
    execute = actions.add_parser("run", help="Run one request against a local model server that you started.")
    execute.add_argument("--request-file", required=True)
    execute.add_argument("--output", required=True, help="A new folder, or the folder of the run to resume.")
    execute.add_argument("--resume", action="store_true", help="Continue a run that was stopped, with identical settings.")
    regrade = actions.add_parser("rescore", help="Regrade a complete run offline with HELMET itself.")
    regrade.add_argument("--request-file", required=True)
    regrade.add_argument("--output", required=True)


def command(args: argparse.Namespace) -> int:
    cache = lane.default_cache()
    try:
        if args.helmet_action == "prepare":
            lane.prepare(cache, args.python, HARNESS)
            print(json.dumps({"prepared": [HARNESS]}))
            return 0
        try:
            payload = lane._load(Path(args.request_file))
        except (OSError, ValueError) as error:
            raise lane.HarnessError("could not read the request file: %s" % error) from None
        if args.helmet_action == "rescore":
            result = rescore(Path(args.output), cache, payload)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0 if result["identical"] else 4
        report = run(payload, Path(args.output), cache, resume=args.resume, say=lambda line: print(line, file=sys.stderr, flush=True))
    except (lane.HarnessError, RuntimeError, OSError) as error:
        print("error: %s" % error, file=sys.stderr)
        return 2
    print(json.dumps({key: report[key] for key in ("state", "outcome", "evidence_class", "measures", "summary", "load")}, indent=2, sort_keys=True))
    return lane.EXIT_CODES[report["state"]]
