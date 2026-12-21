"""Opt-in, private HTTP observations for development. Never a source of fresh measurements.

Callers give the observer a copy of an event, never a stream to consume or a request to send.
Only the allowlisted protocol metadata and bodies can be saved. No URLs, headers or environment.
"""

import base64
import fnmatch
import hashlib
import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from infergrade.contracts import repo_root
from infergrade.json_schema_subset import validate_json_schema
from infergrade.process_locks import file_lock


VERSION = "infergrade.session_recording.experimental_v1"
MAX_BYTES = 16 * 1024 * 1024
MAX_EVENTS = 65536
MAX_SESSIONS = 16
_SCHEMA = "schemas/json/session_recording.schema.json"
_STAGING_SUFFIX = ".partial"
# A backstop for controlled local workloads, not a way to anonymize arbitrary user data.
_SECRET = re.compile(r"(?i)authorization|bearer\s+|(?:api[_-]?key|(?:access|refresh|auth)[_-]?token|secret|password|cookie|private[_-]?key)[\"'\s]*[:=]"
                     r"|(?:sk-|hf_)[a-zA-Z0-9_-]{12,}|-----BEGIN [A-Z ]*PRIVATE KEY")


def _encode(record: dict) -> bytes:
    return json.dumps(record, separators=(",", ":"), allow_nan=False).encode("ascii")


def _event_data(text: str) -> Iterator[str]:
    """Read data fields for privacy inspection only. Keep the original bytes for replay."""
    data: List[str] = []
    for line in re.split(r"\r\n|\r|\n", text):
        if not line:
            if data:
                yield "\n".join(data)
                data.clear()
            continue
        key, _, value = line.partition(":")
        if key == "data":
            data.append(value[1:] if value.startswith(" ") else value)
        elif "\\" in line:
            # A JSON error mixed into a stream can otherwise bypass both
            # decoded-data inspection and the raw credential scan.
            raise ValueError("uninspectable escape outside stream data")
    if data:  # Inspect a final event even if the connection closed before the blank line.
        yield "\n".join(data)


def _sensitive_argument(value: Any) -> bool:
    """Inspect decoded tool input as ordinary data, without stream index semantics."""
    if isinstance(value, dict):
        return any(_SECRET.search(key + ":") or _sensitive_argument(child) for key, child in value.items())
    if isinstance(value, list):
        return any(_sensitive_argument(child) for child in value)
    return isinstance(value, str) and bool(_SECRET.search(value))


def _sensitive(body: bytes) -> bool:
    """Check after joining chunks. Include escaped keys and strings split over SSE deltas."""
    text = body.decode("utf-8").lstrip("\ufeff")
    if _SECRET.search(text):
        return True
    parts: List[str] = []
    channels: Dict[tuple, List[str]] = {}

    def inspect(item: Any, path: tuple = ()) -> None:
        if isinstance(item, dict):
            for key, value in item.items():
                parts.append(key + ":")
                inspect(value, path + (key,))
        elif isinstance(item, list):
            for index, child in enumerate(item):
                # Choices and tool calls can be interleaved and reordered between packets.
                number = child.get("index", index) if isinstance(child, dict) else index
                if type(number) is not int:
                    raise ValueError("unrecognized stream index")
                inspect(child, path + (number,))
        elif isinstance(item, str):
            parts.append(item)
            channels.setdefault(path, []).append(item)

    # A server can mislabel an SSE reply or send a JSON error after promising a stream.
    # Use the body for privacy checks and preserve the observed media type verbatim.
    if re.search(r"(?:^|[\r\n])data:", text):
        for data in _event_data(text):
            if data.strip() and data.strip() != "[DONE]":
                inspect(json.loads(data, object_pairs_hook=_unique))
    else:
        try:
            parsed = json.loads(text, object_pairs_hook=_unique)
        except json.JSONDecodeError:
            if "\\" in text:
                raise  # A partial escape can conceal a credential from the raw scan.
            return False  # Unescaped plain text already passed the raw credential check.
        inspect(parsed)
    if _SECRET.search(" ".join(parts)):
        return True
    for path, values in channels.items():
        joined = "".join(values)
        if _SECRET.search(joined):
            return True
        # Chat tool arguments carry a second JSON layer. An escape may span
        # deltas. As with the outer body, fail closed on unparseable escapes.
        if path[-1:] == ("arguments",) and "\\" in joined:
            if _sensitive_argument(json.loads(joined, object_pairs_hook=_unique)):
                return True
    return False


def problem(events: List[Dict[str, Any]], expected_requests: int) -> Optional[str]:
    """Check ordering, byte totals and privacy after structural validation. IDs can interleave."""
    if not events or events[0]["event"] != "start" or type(expected_requests) is not int or expected_requests < 1:
        return "missing_events"
    if type(events[0]["at_ns"]) is not int or events[0]["at_ns"] != 0:
        return "invalid_event"
    active: Dict[int, Optional[bytearray]] = {}
    ready, count, last = False, 0, 0
    for item in events[1:]:
        kind, when = item["event"], item["at_ns"]
        if when < last or kind == "start":
            return "invalid_event"
        last = when
        if kind == "ready":
            if ready:
                return "invalid_event"
            ready = True
            continue
        if kind == "sample":
            continue
        key = item["id"]
        if kind == "request":
            if key != count or (not ready and item["method"] == "POST"):
                return "missing_events"
            if _sensitive(base64.b64decode(item["body_b64"], validate=True)):
                return "sensitive_content"
            active[key] = None
            count += 1
        elif key not in active:
            return "missing_events"
        elif kind == "response":
            if active[key] is not None:
                return "invalid_event"
            active[key] = bytearray()
        elif kind == "chunk":
            body = active[key]
            if body is None:
                return "missing_events"
            body.extend(base64.b64decode(item["body_b64"], validate=True))
        elif kind == "end":
            body = active.pop(key)
            if body is None and item["outcome"] in ("complete", "incomplete"):
                return "missing_events"
            if item["response_bytes"] != len(body or b""):
                return "missing_events"
            if body and _sensitive(bytes(body)):
                return "sensitive_content"
    if active or not ready or count != expected_requests:
        return "missing_events"
    return None


def _invalid(record: dict, expected_requests: int) -> Optional[str]:
    schema_path = repo_root() / _SCHEMA
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    try:
        if validate_json_schema(record, schema, schema_path):
            return "invalid_event"
        if record["missing"]:
            return "missing_events"
        return problem(record["events"], expected_requests)
    except (ValueError, RecursionError, OverflowError):
        return "invalid_event"


def _unique(pairs: list) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate recording field")
    return result


def load_complete(path: Path, *, expected_requests: int) -> Dict[str, Any]:
    """Read one local recording. Require the caller's independent dispatch count on every read."""
    if path.suffix.lower() == _STAGING_SUFFIX:
        raise ValueError("recording was not committed")
    if path.is_symlink() or not path.is_file():
        raise ValueError("expected a local recording file")
    with path.open("rb") as stream:
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("recording exceeds the size limit")
    try:
        record = json.loads(data.decode("utf-8"), object_pairs_hook=_unique)
    except (ValueError, RecursionError, OverflowError):
        raise ValueError("invalid recording") from None
    if _invalid(record, expected_requests):
        raise ValueError("invalid or incomplete recording")
    return record


def digest_view(path: Path, *, expected_requests: int) -> Dict[str, Any]:
    """Whole-body hashes only. Per-chunk hashes could disclose short tokens by enumeration."""
    record = load_complete(path, expected_requests=expected_requests)
    exchanges: List[Dict[str, Any]] = []
    responses: Dict[int, Any] = {}
    for item in record["events"]:
        event = item["event"]
        if event == "request":
            request = base64.b64decode(item["body_b64"], validate=True)
            exchanges.append({"request_sha256": hashlib.sha256(request).hexdigest(), "response_sha256": None})
        elif event == "response":
            responses[item["id"]] = hashlib.sha256()
        elif event == "chunk":
            responses[item["id"]].update(base64.b64decode(item["body_b64"], validate=True))
        elif event == "end":
            key = item["id"]
            exchanges[key]["outcome"] = item["outcome"]
            if key in responses:
                exchanges[key]["response_sha256"] = responses.pop(key).hexdigest()
    return {"evidence_class": record["evidence_class"], "publishable": False, "exchanges": exchanges}


class Recorder:
    """One session. Reserve a private, incomplete record first, so a kill cannot imply success."""

    def __init__(self, directory: Path, *, simulated: bool, limit: int = MAX_BYTES) -> None:
        if type(simulated) is not bool or type(limit) is not int or not 256 <= limit <= MAX_BYTES:
            raise ValueError("invalid recording mode or size limit")
        self._record: Dict[str, Any] = {"recording_version": VERSION, "evidence_class": "simulated" if simulated else "replayed",
                                       "publishable": False, "events": [], "missing": ["interrupted"]}
        self._lock = threading.Lock()
        self._remaining = limit - len(_encode(self._record))
        self._closed = False
        self._error: Optional[str] = None
        self._start = 0
        folder = directory / "session-recordings-v1"
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        if folder.is_symlink() or (os.name == "posix" and (folder.stat().st_mode & 0o077 or folder.stat().st_uid != os.getuid())):
            raise ValueError("recording directory must be private")
        with file_lock(folder / ".lock"):
            # A glob can silently treat an unreadable directory as empty.
            with os.scandir(folder) as entries:
                if sum(1 for entry in entries if fnmatch.fnmatch(entry.name, "session-*.json")) >= MAX_SESSIONS:
                    raise ValueError("recording directory is full")
            fd, name = tempfile.mkstemp(prefix="session-", suffix=".json", dir=str(folder))
            self.path = Path(name)
            with os.fdopen(fd, "wb") as stream:
                stream.write(_encode(self._record))

    def observe(self, event: str, *, body: Optional[bytes] = None, **fields: Any) -> None:
        """Only copied bytes and scalar metadata. Leave transport decisions entirely to the client."""
        with self._lock:
            if self._closed or self._error:
                return
            try:
                events = self._record["events"]
                if type(event) is not str or any(type(v) not in (str, int, bool) for v in fields.values()) \
                        or fields.keys() & {"at_ns", "body_b64"} or (body is not None and type(body) is not bytes):
                    self._error = "invalid_event"
                    return
                if len(event) > 32 or len(fields) > 10 or any(len(key) > 64 or (isinstance(v, str) and len(v) > 128) for key, v in fields.items()):
                    self._error = "invalid_event"
                    return
                if len(events) >= MAX_EVENTS or (body is not None and len(body) > self._remaining):
                    self._error = "size_limit"
                    return
                now = time.monotonic_ns()
                if not events:
                    self._start = now
                item = {"event": event, "at_ns": now - self._start, **fields}
                if body is not None:
                    item["body_b64"] = base64.b64encode(body).decode("ascii")
                self._remaining -= len(_encode(item)) + 1
                if self._remaining < 0:
                    self._error = "size_limit"
                    return
                events.append(item)
            except (ValueError, TypeError, OverflowError):
                self._error = "invalid_event"

    def close(self, *, expected_requests: int) -> Path:
        """Validate and save once, after the run. On any gap, publish no bodies at all."""
        with self._lock:
            if self._closed:
                return self.path
            self._closed = True
            record = self._record
            record["missing"] = []
            reason = self._error
            if reason is None:
                reason = _invalid(record, expected_requests)
            if reason:
                record.update(events=[], missing=[reason])
            temporary = self.path.with_suffix(_STAGING_SUFFIX)
            fd = os.open(str(temporary), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as stream:
                stream.write(_encode(record))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(str(temporary), str(self.path))
            return self.path
