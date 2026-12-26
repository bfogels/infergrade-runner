"""tau2-bench for the public benchmark lane: service conversations with tools, and a second model that plays the customer.

Starts the customer's server for one start of the harness, reads whole conversations from Inspect's own
compressed log and counts what happened in them. Contains no prompt, parser or scorer: inspect_evals writes
the instructions of both sides, runs the simulated shop and grades. A conversation is one item.
See docs/tau2.md.
"""

from __future__ import annotations

from collections import Counter
import contextlib
import hashlib
import http.server
import json
import math
from pathlib import Path
import re
import shutil
import socket
import subprocess
import threading
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from infergrade import public_harness as lane
from infergrade import public_harness_inspect as inspect_log

BENCHMARK = "tau2_retail"
# For each benchmark: the harness's name for its agent, which is how it files the agent's side of a conversation, and its scorer.
BENCHMARKS = {BENCHMARK: ("RetailAgent", "retail_scorer")}
# Whether the agent gets its own earlier thinking back with every request: Inspect's option `reasoning_history`, "all" or "none". The
# agent gets every message and tool result either way. The model's chat template decides, and the server says what it does with earlier
# thinking (`keeps_earlier_thinking`). A template that keeps it writes an empty pair of thinking marks into every earlier reply that came
# without it, and after several of those a model answers with garbled or empty replies: in one run, 187 of 303 replies in mid-conversation.
GENERATE = {"reasoning_history": "none"}  # unless the server says that the template keeps it
HISTORY = "reasoning_history"  # in a report: what was sent, and why
KEEPS, DOES_NOT, NOT_SAID = "the_template_keeps_earlier_thinking", "the_template_does_not", "the_server_did_not_say"
# Replies of both sides together. The harness itself only stops after 100 rounds, and a round has no limit on the agent's
# tool calls. A conversation that asks more often ends there, and the harness grades it as it stands.
TURN_LIMIT = 200
ROUNDS = 100  # the harness's own limit: the customer speaks at most this often
ROLE, PROVIDER, ALIAS = "user", "customer", "customer"  # Inspect's model role, and the name the customer's server answers to
# The harness sends the customer no limit, so its server has one: a customer's message is a few sentences, and a model
# that never ends its reply would keep a processor busy until its context is full.
REPLY_LIMIT = 1024
CUSTOMER_FIELDS = {"label": str, "path": str, "sha256": str, "context_tokens": int, "threads": int}
STRATA = ("database_changes", "database_stays")  # whether the task's own solution leaves the shop's database as it was
# The words that end a conversation, in the order in which the harness looks for them.
ENDINGS = {"###STOP###": "stop", "###OUT-OF-SCOPE###": "out_of_scope", "###TRANSFER###": "transfer"}
_ENDED = (*ENDINGS.values(), "message_limit", "turn_limit")  # endings after which the harness's grade is an outcome
_ANSWERED = ("stop", "max_tokens", "tool_calls")
# How the scorer's explanation of a failure starts, and the word a report uses for it.
_REASONS = {"The retail database does not match": "database", "The agent did not communicate": "information"}
_CONTEXT = re.compile(r"context (size|length)")
# What Inspect logs when llama-server answers 500 because its chat parser could not read a finished reply, such as a broken tool
# call: the status and the first words of the server's message, "Failed to parse input at pos <n>: <the text it stopped at>".
_UNREADABLE = re.compile(r"Error code: 500 - Failed to parse input at pos \d+")
_REFUSAL = re.compile(r"Error code: (\d{3}) - (.*)", re.DOTALL)  # a request that a server answered with a status, as Inspect logs it
# What can keep the harness's grade of a saved conversation from being an outcome, by name. Three kinds, treated differently:
# OUTGREW: the conversation grew longer than the context of one side. The model did not complete the task within the context it
#   was given, so the conversation counts as not passed, like a reply that was cut off at its limit. The run keeps its score.
# SERVER: a server failed on one reply every time it was asked. Not the model's failure, so the conversation has no grade and the
#   run no score. The run ends there, and a continued run asks that conversation again.
# OTHER: nothing that can be trusted came out of the conversation. It counts as not passed too, and the run keeps its score while
#   such conversations are few: see too_many().
NO_OUTCOME = (
    "a_conversation_did_not_fit_the_context", "a_conversation_did_not_fit_the_customers_context",
    "the_server_kept_failing_on_one_reply", "the_customers_server_kept_failing_on_one_reply",
    "the_customer_ended_a_conversation_before_the_agent_replied", "a_conversation_ended_without_a_closing_word_or_a_known_limit",
    "a_reply_of_the_agent_has_no_known_ending_or_length", "a_reply_of_the_customer_has_no_known_ending_or_length",
    "the_harness_gave_a_conversation_no_single_grade")
OUTGREW, SERVER, OTHER = NO_OUTCOME[:2], NO_OUTCOME[2:4], NO_OUTCOME[4:]
# How a run ends that has more conversations of the OTHER kind than a score can carry. SHARE is the largest share of a panel that
# it can carry: the lane's own rule for items without a grade, see too_many().
TOO_MANY = "too_many_conversations_ended_without_an_outcome"
# The endings of a run that no continued run can change: the harness holds those conversations as finished. After the endings of
# SERVER the same command continues the run.
FINAL = (TOO_MANY,)
SHARE = 0.05
# Asks Inspect, in the harness's own environment, to mark saved conversations as invalid. Its `eval-retry` then runs them again.
_AGAIN = r'''
import sys
from inspect_ai.log import ProvenanceData, invalidate_samples, read_eval_log, write_eval_log
path, uuids = sys.argv[1], sys.argv[2:]
why = ProvenanceData(author="infergrade", reason="a server failed on one reply of this conversation every time it was asked")
write_eval_log(invalidate_samples(read_eval_log(path), uuids, why), path)
'''
# Runs in the harness's own environment: Inspect compresses its log with Zstandard, which Python reads by itself only
# from 3.14 on. Prints one line per log, then one per conversation that the caller does not know yet, without the
# shop's database, which Inspect saves several times with every conversation. As in Inspect's own reader, the last
# entry of a name is the one that counts.
_READ = r'''
import json, os, sys, zipfile
try:
    import zipfile_zstd  # noqa: F401
except ImportError:
    pass
folder, known, only = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3:]
for name in sorted(os.listdir(folder)):
    if not name.endswith(".eval") or (only and name not in only):
        continue
    try:
        log = zipfile.ZipFile(os.path.join(folder, name))
    except (OSError, zipfile.BadZipFile):
        continue
    with log:
        # A continued run can save a conversation twice under one name: first as it was when the run was stopped, then whole. The later one counts.
        found = list({info.filename: info for info in log.infolist() if info.filename.startswith("samples/")}.values())
        header = json.loads(log.read("header.json")) if "header.json" in log.namelist() else None
        print(json.dumps({"log": name, "header": header and {key: header.get(key) for key in ("status", "eval")},
                          "members": [[info.filename, info.CRC] for info in found]}), flush=True)
        for info in found:
            if [info.filename, info.CRC] in known.get(name, []):
                continue
            sample = json.loads(log.read(info))
            sample["store"] = {key: value for key, value in (sample.get("store") or {}).items() if key.endswith(":messages")}
            sample["events"] = [{key: value for key, value in event.items() if key not in ("input", "tools", "traceback", "result", "arguments", "view")}
                                for event in sample.get("events") or [] if event.get("event") in ("model", "tool", "sample_limit")]
            sample["events_data"] = {"calls": (sample.get("events_data") or {}).get("calls") or []}
            print(json.dumps({"log": name, "member": [info.filename, info.CRC], "sample": sample}), flush=True)
'''
_python: List[Path] = []  # the harness's interpreter, once a run or a regrade has verified it
_contexts: Dict[str, Any] = {}  # the context of the agent's server and of the customer's, as the run or the regrade at hand recorded them
_cache: Dict[str, Any] = {}  # each folder's logs as last read. Reading a conversation takes a moment, and Inspect writes its file again after each


# Request ---------------------------------------------------------------------------------

def checked_customer(value: Any) -> Dict[str, Any]:
    """The request's block that names the model which plays the customer. Its server runs on processors only."""
    customer = lane._exact(value, "customer", CUSTOMER_FIELDS)
    if not lane._LABEL.fullmatch(customer["label"]):
        raise lane.HarnessError("customer.label may use letters, digits, dots, dashes and underscores only")
    if not lane._SHA256.fullmatch(customer["sha256"]):
        raise lane.HarnessError("customer.sha256 must be a lowercase SHA-256")
    if not 512 <= customer["context_tokens"] <= 1_048_576 or not 1 <= customer["threads"] <= 1024:
        raise lane.HarnessError("customer.context_tokens or customer.threads is out of range")
    if re.search(r"-\d{5}-of-\d{5}\.gguf$", customer["path"], re.IGNORECASE):
        raise lane.HarnessError("split GGUF files are not supported yet: only the named part could be verified")
    return customer


def request_problem(request: Mapping[str, Any], panel: Mapping[str, Any]) -> Optional[str]:
    """Why this request cannot run this panel. A customer is needed here and refused everywhere else."""
    if panel["benchmark"] not in BENCHMARKS:
        return "only tau2 panels take a customer" if "customer" in request else None
    if "customer" not in request:
        return "%s needs a customer: the model that plays the other side of each conversation" % panel["panel_id"]
    if request["server"]["mode"] != "managed":
        return "%s needs a managed server: the customer runs on the same llama-server" % panel["panel_id"]
    return None


def server_command(request: Mapping[str, Any], port: int) -> List[str]:
    """The customer's server: the run's own llama-server, on processors only, with thinking off and the prompt cache on.

    The customer reads a growing conversation again with every reply, so its one slot keeps what it has read. The harness
    sends it a temperature of 0 and nothing else. A model file can bring a sampler of its own, such as a repetition penalty,
    which the server would then apply. Named here, every sampler is off, and the server's log has to agree.
    """
    customer = request["customer"]
    return [request["server"]["binary"], "-m", customer["path"], "--alias", ALIAS, "--host", "127.0.0.1", "--port", str(port),
            "-c", str(customer["context_tokens"]), "-np", "1", "-ngl", "0", "--threads", str(customer["threads"]), "--fit", "off", "--jinja",
            "--reasoning", "off", "--reasoning-format", "deepseek", "--predict", str(REPLY_LIMIT), "--cache-ram", "0", "--no-ui", "--verbosity", "4",
            "--temp", "0", "--repeat-penalty", "1.0", "--frequency-penalty", "0.0", "--presence-penalty", "0.0", "--dry-multiplier", "0.0",
            "--xtc-probability", "0.0", "--mirostat", "0", "--repeat-last-n", "64", "--samplers", "temperature"]


def identity(request: Mapping[str, Any], port: int) -> Dict[str, Any]:
    """What a run's identity says of its customer: the file, its server's arguments without the two paths, and the port.

    Inspect writes the customer's address into its log and reads it back when a run is continued, so the port is kept.
    It stands apart from the arguments: two runs with the same customer differ in nothing else.
    """
    words = server_command({**request, "customer": {**request["customer"], "path": "<model>"}, "server": {**request["server"], "binary": "<llama-server>"}}, port)
    words[words.index("--port") + 1] = "<port>"
    return {**{key: value for key, value in request["customer"].items() if key != "path"}, "port": port, "arguments": words}


def verified(home: Path, asked: Mapping[str, Any] = {}) -> Dict[str, Any]:
    """What the lane sets on top of the harness, for a run's identity.

    Also remembers what the reader of the logs needs: the harness's interpreter, and the two context sizes of the run at hand.
    """
    _python[:] = [home / "venv/bin/python"]
    _contexts.clear()
    _contexts.update(agent=(asked.get("server") or {}).get("context_tokens"), customer=(asked.get("customer") or {}).get("context_tokens"))
    # What a run sent is in its identity, which a regrade and a continued run bring with them. A request does not have it.
    sent = ((asked.get("harness") or {}).get("generate") or {}).get("reasoning_history")
    return {"generate": {"reasoning_history": sent} if sent in ("all", "none") else GENERATE, "turn_limit": TURN_LIMIT, "customer_reply_limit": REPLY_LIMIT}


def environment(base: str, folder: Path) -> Dict[str, str]:
    """Where the harness finds the customer, and where it may leave its temporary files.

    A regrade gives the endpoint that repeats saved replies; a run puts its customer's server in its place. The harness unpacks the
    shop's database into two temporary files for every conversation and never deletes them, 5.6 MB each time. In a folder of the
    run's own they go when the run's harness has ended, or with the regrade's folder.
    """
    (folder / "tmp").mkdir(exist_ok=True, mode=0o700)
    return {"%s_BASE_URL" % PROVIDER.upper(): base, "%s_API_KEY" % PROVIDER.upper(): "none", "TMPDIR": str(folder / "tmp")}


def keeps_earlier_thinking(base: str) -> Optional[bool]:
    """What llama-server's /props says of the loaded model's chat template. None where it cannot be read or does not say."""
    with contextlib.suppress(Exception):
        said = lane._http_json(base[:-3] + "/props")["chat_template_caps"]["supports_preserve_reasoning"]
        return said if type(said) is bool else None
    return None


def reasoning_history(keeps: Optional[bool]) -> Dict[str, str]:
    """Whether earlier thinking is sent back, and why."""
    return {"sent": "all" if keeps else "none", "because": NOT_SAID if keeps is None else KEEPS if keeps else DOES_NOT}


def settle_history(identity: Dict[str, Any], keeps: Optional[bool], attempts: Sequence[Mapping[str, Any]]) -> None:
    """Write what is sent into a run's identity, before the first question. Only the loaded model's server can say it, so the identity
    made before the start holds the default, or what an earlier attempt sent. Replies asked in two ways never join."""
    sent = {HISTORY: reasoning_history(keeps)["sent"]}
    if sent == identity["harness"]["generate"]:
        return
    if any(attempt.get("asked") for attempt in attempts):
        raise lane.HarnessError("the server now says something else of the model's earlier thinking than in the earlier attempt; start a new folder")
    identity["harness"] = {**identity["harness"], "generate": sent}


def report_fields(panel: Mapping[str, Any]) -> Dict[str, Any]:
    """What a report says beside its score: how many of the panel's tasks the harness passes when nothing is done at all."""
    return {"passes_when_nothing_is_done": panel["passes_when_nothing_is_done"]}


def server_problem(panel: Mapping[str, Any], seen: Mapping[str, Any]) -> Optional[str]:
    context = seen.get("context_tokens_per_slot")
    if context is not None and context < panel["min_context_tokens"]:
        return "this panel needs a context of at least %d tokens" % panel["min_context_tokens"]
    return None


# The customer's server ---------------------------------------------------------------------

class Customer:
    """The second server of one start of the harness, and what the run asks of it while it waits."""

    def __init__(self, process: Any, base: str, private: Path, panel: Mapping[str, Any], token_cap: int) -> None:
        self.process, self.environment, self._logs, self._panel, self._cap = process, environment(base, private), private / "harness", panel, token_cap

    def problem(self) -> Optional[str]:
        """Why the run has to end now: the customer's server is gone, a server failed for good, or too many conversations came to nothing."""
        if self.process.poll() is not None:
            return "customer_server_exited"
        try:
            return no_outcome(ingest(self._logs, self._panel, self._cap))
        except ValueError as error:
            raise lane.HarnessError(str(error)) from None


_PORT_TAKEN = ("another program is using port %d, which this run's customer needs: Inspect keeps the customer's address in its log, so a continued "
               "run has to start the customer on the port of the first start. Free the port and continue, or start again in a new folder")


def _taken(port: int) -> bool:
    with contextlib.suppress(OSError), socket.create_connection(("127.0.0.1", port), 1):
        return True
    return False


@contextlib.contextmanager
def customer(request: Mapping[str, Any], panel: Mapping[str, Any], port: int, private: Path, attempt: Dict[str, Any],
             wait: Callable[[str, Any], None]) -> Iterator[Customer]:
    """Start the customer's server for one start of the harness, and stop it with it.

    `attempt` gets what the server said of itself, and at the end what its log says of this attempt. `wait` is the run's own
    wait for a server, with its deadline and its stop.
    """
    log, base = private / "customer.log", "http://127.0.0.1:%d/v1" % port
    start = log.stat().st_size if log.is_file() else 0
    try:
        if _taken(port):
            raise lane.HarnessError(_PORT_TAKEN % port)
        with lane.leashed(server_command(request, port), lane._base_env({"HOME": str(private / "home")}), log, private) as process:
            try:
                wait(base[:-3] + "/health", process)
            except lane.HarnessError as error:
                if process.poll() is not None and _taken(port):  # another program took it between the look and the start
                    raise lane.HarnessError(_PORT_TAKEN % port) from None
                raise lane.HarnessError("the customer's server: %s" % str(error).replace("private/server.log", "private/customer.log")) from None
            seen = lane.observe_server(base, {"server": {}}, log, start)
            attempt["customer"] = {"server": seen, "server_log_start": start}
            wanted = request["customer"]["context_tokens"]
            if seen["context_tokens_per_slot"] != wanted or seen["slots"] != 1 or not seen["chat_template_sha256"]:
                raise lane.HarnessError("the customer's server did not confirm its context of %d tokens, one slot and a chat template" % wanted)
            if seen["gpu_layers_offloaded"]:
                raise lane.HarnessError("the customer's server put layers on the GPU")
            try:
                yield Customer(process, base, private, panel, request["limits"]["output_tokens_per_item"])
            finally:
                attempt["customer"]["server_logged"] = lane._without_lengths(lane._server_evidence(log, start))
    finally:
        shutil.rmtree(str(private / "tmp"), ignore_errors=True)  # the harness has ended by now, and what it unpacked is of no use to anyone


# The harness's command and log ---------------------------------------------------------------

def command(python: Path, panel: Mapping[str, Any], model: str, generation: Mapping[str, Any], logs: Path, generate: Mapping[str, str] = GENERATE) -> List[str]:
    """Inspect's command with its own log format, the customer as a second model, and the raw requests logged.

    As JSON one conversation is 25 MB, most of it the shop's database, and Inspect writes the whole file again after
    each. A resume takes the customer, the turn limit and the thinking option from the earlier log. `generate` is that option.
    """
    earlier = latest_log(logs)
    if earlier:
        ask_again(python, earlier)
        return [str(python), "-I", "-u", "-m", "inspect_ai", "eval-retry", str(earlier), *inspect_log._options(panel, logs), "--log-model-api"]
    built = inspect_log.command(python, panel, model, generation, logs)
    built[built.index("--log-format") + 1] = "eval"
    built.insert(2, "-u")  # the harness reports an error inside a conversation with a printed line and nothing else. Unbuffered, a stopped run keeps it
    return built + ["--model-role", "%s=openai-api/%s/%s" % (ROLE, PROVIDER, ALIAS), "--reasoning-history", generate["reasoning_history"],
                    "--turn-limit", str(TURN_LIMIT), "--log-model-api"]


def _server_failed(found: Mapping[str, Any]) -> List[bool]:
    """For the agent's side and the customer's: whether a request failed for good that was not refused as too long."""
    return [side["gave_up"] > side["did_not_fit"] for side in (found["agent"], found["customer"])]


def ask_again(python: Path, log: Path) -> List[str]:
    """Before a run is continued: have the harness ask again every saved conversation in which a server failed for good.

    The harness catches such a failure, goes on and saves the conversation as finished, and its `eval-retry` copies finished
    conversations. Inspect's own way to have one run again is to mark it as invalid in the log, which is what happens here, with
    Inspect's own functions. Returns the conversations that were marked. Inspect reads and writes the whole log for it.
    """
    again = [found for found in _saved(_logs(log.parent)[log.name]) if not found["error"] and any(_server_failed(found))]
    if again:
        done = subprocess.run([str(python), "-I", "-c", _AGAIN, str(log), *[str(found["uuid"]) for found in again]],
                              stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", cwd=str(log.parent))
        if done.returncode:
            raise lane.HarnessError("the harness could not mark a conversation to be asked again: %s" % done.stderr.strip()[-300:])
    return [found["id"] for found in again]


def _interpreter() -> Path:
    """The harness's own Python. Without a run or a regrade before, the one in the default cache."""
    if not _python:
        _python[:] = [lane.harness_home(lane.harness_pins(lane.load_pins(), "inspect"), lane.default_cache()) / "venv/bin/python"]
    if not _python[0].exists():
        raise lane.HarnessError("the harness is not prepared; run `infergrade public-benchmark prepare` first")
    return _python[0]


def _read(folder: Path, known: Mapping[str, List[List[Any]]], only: Sequence[str] = ()) -> Iterator[Dict[str, Any]]:
    """What the logs of a folder hold, a line at a time: each log, then each of its conversations that is not in `known`."""
    process = subprocess.Popen([str(_interpreter()), "-I", "-c", _READ, str(folder), json.dumps(known), *only],
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8")
    try:
        for line in process.stdout:  # type: ignore[union-attr]
            yield json.loads(line)
        if process.wait():
            raise lane.HarnessError("the harness's log could not be read: %s" % process.stderr.read().strip()[-300:])  # type: ignore[union-attr]
    finally:
        process.kill()
        process.wait()
        for stream in (process.stdout, process.stderr):
            stream.close()  # type: ignore[union-attr]


def _logs(folder: Path) -> Dict[str, Dict[str, Any]]:
    """Every log in the folder: its header once the evaluation has ended, and what each saved conversation shows.

    Only what was added since the last look is read. A conversation is known by its name in the log and its checksum.
    """
    files = sorted(folder.glob("*.eval")) if folder.is_dir() else []
    state = [(path.name, path.stat().st_size, path.stat().st_mtime_ns) for path in files]
    earlier = _cache.get(str(folder), {"logs": {}})
    if earlier.get("state") != state:
        logs: Dict[str, Dict[str, Any]] = {}
        for row in _read(folder, {name: [list(member) for member in log["facts"]] for name, log in earlier["logs"].items()}) if files else ():
            if "member" in row:
                logs[row["log"]]["facts"][tuple(row["member"])] = facts(row["sample"])
            else:
                kept = earlier["logs"].get(row["log"], {}).get("facts", {})
                members = [tuple(member) for member in row["members"]]
                logs[row["log"]] = {"header": row["header"], "members": members, "facts": {member: kept[member] for member in members if member in kept}}
        _cache[str(folder)] = {"state": state, "logs": logs}
    return _cache[str(folder)]["logs"]


def _saved(log: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """The conversations of one log, in the order in which they were saved."""
    return [log["facts"][member] for member in log["members"]]


def latest_log(logs: Path) -> Optional[Path]:
    """The log with the most finished conversations, newest first. A retry starts by copying them."""
    best: Tuple[int, str] = (0, "")
    for name, log in _logs(logs).items():
        best = max(best, (sum(not found["error"] for found in _saved(log)), name))
    return logs / best[1] if best[0] else None


def newest_status(logs: Path) -> Optional[str]:
    """Inspect can exit 0 after an evaluation that failed. Its log says so."""
    found = _logs(logs)
    return ((found[max(found)]["header"] or {}).get("status")) if found else None


def _used(path: Optional[Path]) -> Dict[str, Any]:
    """The settings that Inspect says it used, from the header of a finished log."""
    header = _logs(path.parent).get(path.name, {}).get("header") if path else None
    return (header or {}).get("eval") or {}


def settings_problem(path: Optional[Path], model: str, generation: Mapping[str, Any], also: Mapping[str, Any] = {}) -> Optional[str]:
    """As for the other Inspect panels: it also reads options from its environment, so compare what it says it used."""
    used = _used(path)
    wanted = {**{name: generation[name] for name in ("temperature", "seed", "max_tokens", "timeout", "extra_body")}, **also}
    config = {name: value for name, value in (used.get("model_generate_config") or {}).items()
              if value is not None and name not in ("max_connections", "max_retries")}
    return None if used.get("model") == "openai-api/%s/%s" % (inspect_log.PROVIDER, model) and config == wanted else "harness_used_other_settings"


# Reading conversations ---------------------------------------------------------------------

def _canonical(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def _whole(value: Any, texts: Mapping[str, str]) -> Any:
    """Inspect keeps long texts once, beside the events that use them."""
    if isinstance(value, str) and value.startswith("attachment://"):
        return texts.get(value[len("attachment://"):], value)
    if isinstance(value, list):
        return [_whole(part, texts) for part in value]
    if isinstance(value, dict):
        return {key: _whole(part, texts) for key, part in value.items()}
    return value


def _text(content: Any) -> str:
    return content if isinstance(content, str) else "".join(part.get("text") or "" for part in content or [] if part.get("type") == "text")


def _said(message: Mapping[str, Any]) -> List[Any]:
    """A reply's visible text and its tool calls, without the random call ids."""
    return [_text(message.get("content")), [[call.get("function"), call.get("arguments"), bool(call.get("parse_error"))] for call in message.get("tool_calls") or []]]


def _reasoning(message: Mapping[str, Any]) -> int:
    content = message.get("content") or ""
    return 0 if isinstance(content, str) else sum(len(part.get("reasoning") or "") for part in content if part.get("type") == "reasoning")


def _total(values: Sequence[Any]) -> Optional[float]:
    """The sum, or nothing at all if any part was not measured. A partial sum would look faster and shorter than it was."""
    if not values or any(type(value) not in (int, float) or not 0 < value < math.inf for value in values):
        return None
    return sum(values)


def exchanges(sample: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Every request of a conversation in the order sent: who was asked, what, and the reply or the error that came back.

    Inspect sends a failed request again. Tries that the client made by itself are one event with a count of them; a request that
    Inspect itself gave up on and then asked again is logged once more. A request that failed before it was sent leaves an event without a request.
    """
    texts, pool = sample.get("attachments") or {}, (sample.get("events_data") or {}).get("calls") or []
    found: List[Dict[str, Any]] = []
    for event in sample.get("events") or []:
        if event.get("event") != "model":
            continue
        call, output = event.get("call") or {}, event.get("output") or {}
        request = dict(call.get("request") or {})
        if call.get("call_refs") is not None:
            request["messages"] = [message for start, end in call["call_refs"] for message in pool[start:end]]
        choice = (output.get("choices") or [{}])[0]
        found.append(_whole({
            "customer": event.get("role") == ROLE, "place": len(found), "messages": request.get("messages") or [], "tools": request.get("tools"), "response": call.get("response"),
            "reply": choice.get("message") or {}, "stop": choice.get("stop_reason"), "usage": output.get("usage") or {},
            "seconds": output.get("time"), "error": event.get("error") or output.get("error") or call.get("error"),
            "retries": event["retries"] if type(event.get("retries")) is int and event["retries"] > 0 else 0}, texts))
    return found


def item_digest(sample: Mapping[str, Any]) -> str:
    """Identity of a task as Inspect loaded it: the customer's instructions and scenario, and what the scorer checks.

    Inspect gives each message a new id in every run.
    """
    given = [{key: value for key, value in message.items() if key != "id"} for message in sample.get("input") or []]
    return _canonical({"id": sample.get("id"), "input": given, "target": sample.get("target"), "metadata": sample.get("metadata")})


def _lost(talk: List[Mapping[str, Any]]) -> List[str]:
    """The errors of the requests that failed for good, on one side of a conversation.

    A failed request that is sent again unchanged and then answered is a retry. The harness asks the customer the same again
    in its next round, which uses up a round and changes nothing else. A failed request to the agent is never sent again unchanged.
    Where the log holds no request for a failure, the next request counts as the same one if the other side was not asked in between.
    """
    pending: Optional[Tuple[Optional[str], int, str]] = None
    lost = []
    for exchange in talk:
        key = _canonical([exchange["messages"], exchange["tools"]]) if exchange["messages"] else None
        if pending and (pending[0] != key if pending[0] and key else exchange["place"] != pending[1] + 1):
            lost.append(pending[2])
        pending = (key, exchange["place"], str(exchange["error"])) if exchange["error"] else None
    return lost + ([pending[2]] if pending else [])


def _side(talk: List[Mapping[str, Any]], kept: Optional[set] = None) -> Dict[str, Any]:
    """One side of a conversation: every reply's length, time and ending, and the requests that failed. No text.

    `kept` makes it the agent's side. There a reply that the server could not read is the model's failure and no server's: the
    harness drops the turn and goes on, and the conversation keeps its grade. It is counted apart from the requests that failed for good.
    """
    replies, lost = [exchange for exchange in talk if not exchange["error"]], _lost(talk)
    unreadable = [error for error in lost if kept is not None and _UNREADABLE.match(error)]
    lost = [error for error in lost if error not in unreadable]
    said = [_said(exchange["reply"]) for exchange in replies]
    return {
        "replies": [{"stop": exchange["stop"], "input_tokens": exchange["usage"].get("input_tokens"), "output_tokens": exchange["usage"].get("output_tokens"),
                     "seconds": exchange["seconds"], "calls": len(calls), "empty": not text.strip() and not calls, "reasoning_characters": _reasoning(exchange["reply"]),
                     "inline_think_tag": "<think>" in text or "</think>" in text, "kept": kept is None or exchange["reply"].get("id") in kept}
                    for exchange, (text, calls) in zip(replies, said)],
        # Every try that did not get a reply: the ones the client repeated by itself, and the request's last one if it has no reply either.
        "failed_attempts": sum(bool(exchange["error"]) + exchange["retries"] for exchange in talk), "gave_up": len(lost), "did_not_fit": sum(bool(_CONTEXT.search(error)) for error in lost),
        "unreadable": len(unreadable),
        "said_sha256": _canonical(said)}


def _state_problem(sample: Mapping[str, Any], agent: List[Mapping[str, Any]], asked: List[Mapping[str, Any]], kept: List[Mapping[str, Any]]) -> Optional[str]:
    """Whether what the harness graded is what the two servers said, and nothing else.

    The scorer reads the customer's side of the conversation, where the agent's messages stand as the customer's questions. The agent's side
    holds the customer's messages in the same way. Both sides must hold exactly the saved replies, in order. A reply whose turn ended in an
    error is on neither side: the harness drops that turn.
    """
    texts = sample.get("attachments") or {}
    given, messages, kept = (_whole(part, texts) for part in (sample.get("input") or [], sample.get("messages") or [], kept))
    if [(message.get("role"), _text(message.get("content"))) for message in messages[:len(given)]] != [(message.get("role"), _text(message.get("content"))) for message in given]:
        return "does not begin with the task's own messages"
    spoken = [_text(exchange["reply"].get("content")) for exchange in asked if not exchange["error"]]
    kept_ids = {message.get("id") for message in kept}
    answered = [exchange["reply"] for exchange in agent if not exchange["error"] and exchange["reply"].get("id") in kept_ids]
    if [_text(message.get("content")) for message in messages[len(given):] if message.get("role") == "assistant"] != spoken:
        return "was graded on other replies of the customer"
    # A turn of the agent ends with its first reply without a call, and that reply goes to the customer.
    if [_text(message.get("content")) for message in messages[len(given):] if message.get("role") == "user"] != [_text(reply.get("content")) for reply in answered if not reply.get("tool_calls")]:
        return "was graded on other replies of the agent"
    if [_said(message) for message in kept if message.get("role") == "assistant"] != [_said(reply) for reply in answered]:
        return "holds other replies of the agent than the server gave"
    heard = [_text(message.get("content")) for message in kept if message.get("role") == "user"]
    if heard != spoken[:len(heard)] or len(spoken) - len(heard) > 1:  # the customer's last word ends the conversation and is not passed on
        return "gave the agent other messages than the customer's"
    return None


def facts(sample: Mapping[str, Any]) -> Dict[str, Any]:
    """What the lane keeps of one saved conversation: counts, lengths, times, endings and digests. No question, reply or tool text."""
    talk = exchanges(sample)
    agent, asked = [exchange for exchange in talk if not exchange["customer"]], [exchange for exchange in talk if exchange["customer"]]
    instance = (sample.get("metadata") or {}).get("instance")
    kept = (sample.get("store") or {}).get("StoredAgentState:%s:messages" % instance) or []
    given = [[message.get("role"), _text(message.get("content"))] for message in sample.get("input") or []]
    last = _text(([exchange["reply"] for exchange in asked if not exchange["error"]] or [{}])[-1].get("content"))
    scores = sample.get("scores") or {}
    return {
        # A conversation that ended in an error, or that was marked as invalid, is asked again by a continued run and counts nowhere.
        "id": sample.get("id"), "uuid": sample.get("uuid"), "item_sha256": item_digest(sample), "error": bool(sample.get("error") or sample.get("invalidation")),
        "total_time": sample.get("total_time"),
        "limits": sorted({str(event.get("type")) for event in sample.get("events") or [] if event.get("event") == "sample_limit"}),
        "scores": {name: [score.get("value"), str(score.get("explanation"))[:200]] for name, score in scores.items()},
        "ended": next((word for token, word in ENDINGS.items() if token in last), None),
        "agent": _side(agent, {message.get("id") for message in kept}), "customer": _side(asked),
        # What the agent was given beside the conversation: the harness's instructions with the shop's policy, and the tools.
        "agent_sha256": sorted({_canonical({"system": [[message.get("role"), _text(message.get("content"))] for message in exchange["messages"][:1]], "tools": exchange["tools"]})
                                for exchange in agent if exchange["messages"]}),
        # The customer is given the task's own two messages first, and no tool.
        "customer_asked_as_pinned": all([[message.get("role"), _text(message.get("content"))] for message in exchange["messages"][:len(given)]] == given and not exchange["tools"]
                                        for exchange in asked if exchange["messages"]),
        "state_problem": _state_problem(sample, agent, asked, kept),
        "refused_tool_calls": sum(bool(event.get("error")) for event in sample.get("events") or [] if event.get("event") == "tool"),
        # Among them, calls that Inspect itself refused because their arguments are not JSON. That is how llama-server b13368 hands on a
        # call that was cut off or broken: with status 200 and the arguments as far as they got.
        "tool_calls_not_json": sum((event.get("error") or {}).get("type") == "parsing" for event in sample.get("events") or [] if event.get("event") == "tool")}


def _cut_by_the_context(replies: Sequence[Mapping[str, Any]], cap: int, context: Any) -> int:
    """How many of one side's replies ended because the context was full, and not by themselves or at their own limit.

    llama-server refuses a request that is longer than the context. One that fits with too little room is answered, and the reply
    ends where the context does, with the same finish reason as a reply that reached its limit. So a reply that was cut off below its
    limit was cut by the context, and so was one whose request and reply together fill the context, where that size is known.
    Inspect recognises some servers' refusals itself and hands the harness an empty reply that ended on "model_length".
    """
    def full(reply: Mapping[str, Any]) -> bool:
        read, written = reply["input_tokens"], reply["output_tokens"]
        return reply["stop"] == "model_length" or (reply["stop"] == "max_tokens" and type(written) is int and written < cap) or (
            type(context) is int and type(read) is int and type(written) is int and read + written >= context)
    return sum(map(full, replies))


def _elapsed(whole: Any, response_seconds: Optional[float]) -> Optional[float]:
    """Time per task by Inspect's own clock: from the first message to the end, with the customer's replies and the tools.

    Unknown if a reply has no valid time, or if the replies together took longer than the whole.
    """
    whole = _total([whole])
    if whole is None or response_seconds is None or whole < response_seconds - 0.05:  # both are rounded
        return None
    return whole


def conversation(found: Mapping[str, Any], panel: Mapping[str, Any], index: int, token_cap: int) -> Dict[str, Any]:
    """One outcome for one whole conversation. Raises ValueError if it is not the pinned task, asked as the benchmark asks it.

    A conversation that ended in an error is never counted, and a continued run asks it again. So nothing is checked in it: when a
    run is stopped, Inspect saves the conversation that was under way with an error and without the agent's side, and its two sides
    no longer agree.
    """
    item, agent, asked = found["id"], found["agent"], found["customer"]
    scorer = BENCHMARKS[panel["benchmark"]][1]
    if not found["error"]:
        if found["item_sha256"] != panel["item_sha256"][index]:
            raise ValueError("saved conversation %s is not the pinned one" % item)
        if found["agent_sha256"] not in ([], [panel["agent_sha256"]]) or not found["customer_asked_as_pinned"]:
            raise ValueError("conversation %s was not asked as the benchmark asks it" % item)
        if found["state_problem"]:
            raise ValueError("the saved conversation %s %s" % (item, found["state_problem"]))
    replies, words = agent["replies"], asked["replies"]
    tokens, heard = [reply["output_tokens"] for reply in replies], [reply["output_tokens"] for reply in words]
    limit = "turn" in found["limits"]
    # Without the customer's closing word and without the lane's limit, the harness's own 100 rounds are used up. Each asks the customer once.
    ended = "error" if found["error"] else found["ended"] or ("turn_limit" if limit else "message_limit" if len(words) + asked["failed_attempts"] >= ROUNDS else "unfinished")
    score = found["scores"].get(scorer) or [None, ""]
    full, crowded = _cut_by_the_context(replies, token_cap, _contexts.get("agent")), _cut_by_the_context(words, REPLY_LIMIT, _contexts.get("customer"))
    # The harness's grade is the outcome if the conversation has a reply of the model under test, a known ending, no request that a
    # server refused for good, replies of both sides that ended in a known way with a known length, and one grade. Whatever is
    # missing has a name, in the order of NO_OUTCOME. A conversation that ended in an error has none: it is asked again.
    agent_failed, customer_failed = _server_failed(found)
    missing = (agent["did_not_fit"] or full, asked["did_not_fit"] or crowded, agent_failed, customer_failed, ended in _ENDED and not replies,
               ended not in _ENDED or not set(found["limits"]) <= {"turn"},
               not all(reply["stop"] in _ANSWERED and type(count) is int and 0 < count <= token_cap for reply, count in zip(replies, tokens)),
               # The customer only talks: a reply of its that is a tool call is no message.
               not all(reply["stop"] in _ANSWERED[:2] and type(count) is int and 0 < count <= REPLY_LIMIT for reply, count in zip(words, heard)),
               len(found["scores"]) != 1 or score[0] not in ("C", "I"))
    held = [] if found["error"] else [name for name, holds in zip(NO_OUTCOME, missing) if holds]
    # A server's failure comes first: the conversation has no grade, and a continued run asks it again. Any other name means that
    # the conversation counts as not passed, whatever the harness's own grade of it was.
    why = next((name for name in held if name in SERVER), None)
    failed = None if why else next(iter(held), None)
    graded = not found["error"] and why is None
    # The server's finish reason decides: a reply that ended by itself at exactly the limit is whole. One that the context cut is counted apart.
    cut = sum((reply["stop"] == "max_tokens" and (count or 0) >= token_cap) or (count or 0) > token_cap for reply, count in zip(replies, tokens))
    read, response_seconds = [reply["input_tokens"] for reply in replies], _total([reply["seconds"] for reply in replies])
    listened = [reply["input_tokens"] for reply in words]
    return {
        "item_id": item, "stratum": panel["strata"][index], "status": "graded" if graded else "ungraded", "model_reply": graded,
        "scores": {"correct": 0.0 if failed else inspect_log.GRADES[score[0]]} if graded else None,
        # Why the conversation counts as not passed although the harness's own grade is not the reason, by name. Null otherwise.
        "counted_as_failed": failed,
        # The harness's own grade, also where it does not count: 1.0, 0.0, or null where it gave none or more than one.
        "harness_grade": inspect_log.GRADES[score[0]] if len(found["scores"]) == 1 and score[0] in ("C", "I") else None,
        # How the conversation ended. After "error" it is asked again.
        "finish_reason": ended, "hit_token_cap": cut > 0 or full > 0 or ended in ("turn_limit", "message_limit"),
        # The agent's alone, and null when any part is unknown. The customer's are below: they are not the model's.
        "input_tokens": _total(read), "output_tokens": _total(tokens),
        "seconds": _elapsed(found["total_time"], response_seconds),  # the whole conversation, with the customer's replies and the tools
        "response_seconds": response_seconds and round(response_seconds, 3),  # only the agent's replies, summed
        "rounds": len(words), "replies": len(replies), "reply_tokens": tokens,
        "largest_request_tokens": max(read) if _total(read) is not None else None,
        "tool_calls": sum(reply["calls"] for reply in replies), "refused_tool_calls": found["refused_tool_calls"],
        "tool_calls_not_json": found["tool_calls_not_json"], "replies_cut_off": cut,
        "replies_cut_by_the_context": full,  # ended where the context did. The conversation then counts as not passed
        # Replies that the harness threw away with their turn, because an error ended it. What their calls changed in the shop stays changed.
        "replies_dropped": sum(not reply["kept"] for reply in replies),
        # Replies that the server could not read, such as a broken tool call, each time it was asked. The model's failure: its turn is dropped
        # by the harness, the conversation goes on and is graded. The replies themselves are in no other count, as the server gave none.
        "replies_the_server_could_not_read": agent["unreadable"],
        "empty_answer": any(reply["empty"] for reply in replies),
        "reasoning_characters": sum(reply["reasoning_characters"] for reply in replies),
        "inline_think_tag": any(reply["inline_think_tag"] for reply in replies),
        "grading_note": next((note for start, note in _REASONS.items() if score[1].startswith(start)), None) if graded and not failed else None,
        # Requests that failed and were sent again, and those that failed for good: after those the harness goes on as if nothing had been asked.
        "failed_attempts": agent["failed_attempts"], "gave_up": agent["gave_up"] > 0, "did_not_fit": agent["did_not_fit"] > 0 or full > 0,
        "no_outcome": why,  # the server's failure that leaves it without a grade, by name. Null for every other conversation
        "customer": {
            "replies": len(words), "reply_tokens": heard, "input_tokens": _total(listened), "output_tokens": _total(heard),
            "largest_request_tokens": max(listened) if _total(listened) is not None else None,
            "response_seconds": (lambda seconds: seconds and round(seconds, 3))(_total([reply["seconds"] for reply in words])),
            "replies_cut_off": sum(reply["stop"] == "max_tokens" and (count or 0) >= REPLY_LIMIT for reply, count in zip(words, heard)),
            "replies_cut_by_the_context": crowded,
            "reasoning_characters": sum(reply["reasoning_characters"] for reply in words),
            "failed_attempts": asked["failed_attempts"], "gave_up": asked["gave_up"] > 0, "did_not_fit": asked["did_not_fit"] > 0 or crowded > 0},
        "reply_sha256": _canonical([agent["said_sha256"], asked["said_sha256"]])}


def ingest(logs: Path, panel: Mapping[str, Any], token_cap: int) -> List[Dict[str, Any]]:
    """One outcome per scheduled conversation, in panel order. Raises ValueError if any is not the pinned one."""
    path = latest_log(logs)
    positions = {item: index for index, item in enumerate(panel["item_ids"])}
    found: Dict[str, List[Dict[str, Any]]] = {}
    for saved in _saved(_logs(logs)[path.name]) if path else []:
        if saved["id"] not in positions:
            raise ValueError("the harness recorded items that were never scheduled")
        found.setdefault(saved["id"], []).append(conversation(saved, panel, positions[saved["id"]], token_cap))
    return [found[item][0] if len(found.get(item, [])) == 1 else
            {"item_id": item, "stratum": panel["strata"][index], "status": "duplicated" if item in found else "missing", "scores": None}
            for item, index in positions.items()]


def progress(logs: Path) -> Tuple[int, int]:
    """(finished conversations, the agent's output tokens) saved so far."""
    path = latest_log(logs)
    saved = [found for found in _saved(_logs(logs)[path.name]) if not found["error"]] if path else []
    return len(saved), sum(reply["output_tokens"] or 0 for found in saved for reply in found["agent"]["replies"])


def failure(items: Sequence[Mapping[str, Any]]) -> Optional[str]:
    """Why these conversations give no score, if a server is the reason and not the model.

    The harness catches every error inside a conversation and goes on, so a request that a server refused becomes a turn that never
    happened, and the conversation is graded all the same. The line is drawn at the request: if a request to either model failed for good,
    the conversation has no grade, the run ends there, and a continued run asks that conversation again. Two failures are the model's and
    no server's. A request that was refused as longer than the context: the conversation counts as not passed. And a reply of the agent
    that llama-server could not read, such as a broken tool call: with the same seed the model writes it again at every try, so there the
    harness's own way stands. The turn is dropped, the conversation goes on and is graded, and the reply is counted.
    Everything else the harness swallows, such as an error inside a tool, stays the model's as well.
    A conversation that itself ended in an error says nothing here: a stopped run leaves one behind, and a retry asks it again.
    """
    found = {item.get("no_outcome") for item in items}
    return next((name for name in SERVER if name in found), None)


def too_many(items: Sequence[Mapping[str, Any]], finished: bool) -> bool:
    """Whether more conversations came to nothing than a score can carry: the OTHER kind, which count as not passed.

    The limit is the lane's rule for items without a grade: one conversation in twenty, one on a panel of fewer than twenty, and,
    once the run has ended, never more than half the width of the score's 95% interval. Beyond it the bound that these conversations
    put on the score is no longer small beside what the score leaves open anyway. Conversations that outgrew a context have no
    limit: not finishing within the context is the model's result.
    """
    other = sum(item.get("counted_as_failed") in OTHER for item in items)
    most = max(1, int(SHARE * len(items)))
    if finished and other:
        low, high = lane.wilson_score_interval(sum(item["scores"]["correct"] == 1 for item in items if item.get("scores")), len(items), 0.95)
        most = min(most, int((high - low) / 2 * len(items) + 1e-9))
    return other > most


def no_outcome(items: Sequence[Mapping[str, Any]], finished: bool = False) -> Optional[str]:
    """Why these conversations give no score, by name: a server's failure, or too many conversations that came to nothing.

    The harness holds each saved conversation as finished. After a server's failure the run ends at once, so that a continued run can
    ask that conversation again before hours are spent on the rest. A conversation of the other kinds is never asked again: it
    counts as not passed, and the run goes on until there are too many of them for any score.
    """
    return failure(items) or (TOO_MANY if too_many(items, finished) else None)


def log_problem(logs: Path, items: List[Mapping[str, Any]], finished: bool) -> Optional[str]:
    """Why a run that ended has no score: a server's failure, too many conversations that came to nothing, or other settings than the declared ones."""
    reason = no_outcome(items, finished)
    if reason or not finished:
        return reason
    # The customer's replies need their own generations in its server's log, made greedily with every other sampler off.
    spoken = [{"model_reply": True, "output_tokens": 0, "reply_tokens": item["customer"]["reply_tokens"]} for item in items if item.get("model_reply")]
    reason = lane.evidence_problem({"protocol": "paired_v1"}, lane._server_evidence(logs.parent / "customer.log"), spoken)
    if reason:
        return reason.replace("server_", "customers_server_", 1)
    used = _used(latest_log(logs))
    config = used.get("config") or {}
    others = [config.get(name) for name in ("message_limit", "token_limit", "time_limit", "working_limit", "cost_limit")]
    role = (used.get("model_roles") or {}).get(ROLE) or {}
    if config.get("turn_limit") != TURN_LIMIT or any(others) or role.get("model") != "openai-api/%s/%s" % (PROVIDER, ALIAS) or role.get("config") or role.get("args"):
        return "harness_used_other_settings"
    return None


def _in_words(scheduled: int, passed: int, outgrew: Mapping[str, int], nothing: int) -> str:
    """What the conversations that count as not passed mean for the score, for a reader."""
    if not sum(outgrew.values()) + nothing:
        return "Every conversation's result is the harness's own grade."
    parts = ["%d grew longer than the %s context" % (count, "model's" if who == "agent" else "customer model's") for who, count in outgrew.items() if count]
    parts += ["%d came to nothing that can be trusted" % nothing] if nothing else []
    return ("Of %d conversations, %s. They count as not passed. The score is %d of %d; had all of them passed, it would be %d of %d."
            % (scheduled, " and ".join(parts), passed, scheduled, passed + sum(outgrew.values()) + nothing, scheduled))


def owns(items: Sequence[Mapping[str, Any]]) -> bool:
    """Whether all these items are tau2 conversations. Other benchmarks may use some of the same field names."""
    return bool(items) and all(item.get("stratum") in STRATA for item in items)


def summary(items: List[Mapping[str, Any]]) -> Dict[str, Any]:
    """What the lane's own summary says differently here: totals are unknown if any conversation's are, and the customer's are kept apart."""
    done = [item for item in items if "replies" in item]

    def total(values: List[Any]) -> Optional[float]:
        found = _total(values)
        return found if found is None or type(found) is int else round(found, 3)

    passed = [item for item in done if item["scores"] and item["scores"]["correct"] == 1]
    counted = Counter(item["counted_as_failed"] for item in done if item["counted_as_failed"])
    outgrew, nothing = {who: counted[name] for who, name in zip(("agent", "customer"), OUTGREW)}, {name: counted[name] for name in OTHER if counted[name]}
    whole = all(item["status"] == "graded" for item in items)
    return {"input_tokens": total([item["input_tokens"] for item in done]), "output_tokens": total([item["output_tokens"] for item in done]),
            "generation_seconds": total([item["response_seconds"] for item in done]), "conversations": {
            "elapsed_seconds_with_customer_and_tools": total([item["seconds"] for item in done]), "model_response_seconds": total([item["response_seconds"] for item in done]),
            "without_known_time": sum(item["seconds"] is None for item in done), "ended": dict(sorted(Counter(item["finish_reason"] for item in done).items())),
            **{name: sum(item[name] for item in done) for name in ("rounds", "replies", "tool_calls", "refused_tool_calls", "tool_calls_not_json", "replies_cut_off", "replies_cut_by_the_context",
                                                                    "replies_dropped", "replies_the_server_could_not_read", "failed_attempts")},
            # Requests that a server refused every time, as too long or for another reason.
            "with_a_request_that_failed_for_good": {"agent": sum(item["gave_up"] for item in done), "customer": sum(item["customer"]["gave_up"] for item in done)},
            # A server's failure, not the model's. Any of these leaves the run without a score until a continued run has asked it again.
            "without_an_outcome": dict(sorted(Counter(item["no_outcome"] for item in done if item["no_outcome"]).items())),
            # Conversations that count as not passed for another reason than the harness's grade: they grew longer than the context of
            # one side, or nothing that can be trusted came out of them. With the score if every one of them had passed, which no
            # score of this run could exceed.
            "counted_as_not_passed": {
                "outgrew_the_context": outgrew, "came_to_nothing": nothing, "conversations": sum(counted.values()),
                "passed_by_the_harness": sum(item["harness_grade"] == 1 for item in done if item["counted_as_failed"]),
                "passed_if_they_had_passed": len(passed) + sum(counted.values()) if whole else None,
                "rate_if_they_had_passed": (len(passed) + sum(counted.values())) / len(items) if whole else None,
                "in_words": _in_words(len(items), len(passed), outgrew, sum(nothing.values())) if whole else None},
            "failed_because_of": dict(sorted(Counter(item["grading_note"] for item in done if item["grading_note"]).items())),
            # In this benchmark every task begins with looking the customer up, so a pass without any call was not earned by the agent.
            "passed_without_a_tool_call": sum(not item["tool_calls"] for item in passed),
            # The harness grades a conversation that a limit stopped as it stands. On a task that needs no change, an agent that never
            # stopped calling passes.
            "passed_on_a_limit": sum(item["finish_reason"] in ("turn_limit", "message_limit") for item in passed),
            "customer": {**{name: total([item["customer"][name] for item in done]) for name in ("input_tokens", "output_tokens", "response_seconds")},
                         **{name: sum(item["customer"][name] for item in done) for name in ("replies", "replies_cut_off", "replies_cut_by_the_context", "failed_attempts")}},
            "by_category": {name: {"scheduled": sum(item["stratum"] == name for item in items),
                                   "graded": sum(item["stratum"] == name and item["status"] == "graded" for item in items),
                                   "passed": int(sum(item["scores"]["correct"] for item in items if item["stratum"] == name and item["scores"]))}
                            for name in sorted({item["stratum"] for item in items})}}}


# Offline regrading ---------------------------------------------------------------------------

def regrade_seconds(items: Sequence[Mapping[str, Any]]) -> int:
    """How long a regrade of these conversations may take before it is stopped.

    The harness plays each conversation again reply by reply, runs its tool calls and writes its 11 MB of log. With stand-in servers
    that took 3 seconds a conversation. The limit leaves twenty times that, and room for each reply and for the waits between the
    tries of a request that the server could not read.
    """
    done = [item for item in items if "replies" in item]
    return 900 + sum(60 + 2 * (item["replies"] + item["customer"]["replies"]) + 120 * item["replies_the_server_could_not_read"] for item in done)


@contextlib.contextmanager
def replay(path: Path) -> Iterator[str]:
    """A loopback endpoint that plays both sides: it repeats a saved reply only to exactly the same request of the same conversation.

    Two conversations can ask the agent the same and get different replies, as every one begins with the same instructions. The
    customer's first request holds the task's scenario, so it says which conversation is being played. They are played one at a time.
    A request that a server refused with a status, and never answered, gets that refusal again, as the conversation went on from there:
    one that was longer than the context, or one whose reply the server could not read.
    """
    saved: Dict[str, Dict[str, Any]] = {}
    unread: Dict[str, Dict[str, Tuple[int, str]]] = {}
    first: Dict[str, str] = {}
    for row in _read(path.parent, {}, [path.name]):
        if "member" not in row:
            continue
        sample, replies = row["sample"], {}  # type: Dict[str, Any], Dict[str, Any]
        for exchange in exchanges(sample):
            if exchange["error"]:
                refusal = _REFUSAL.match(str(exchange["error"]))
                if exchange["messages"] and refusal:
                    unread.setdefault(sample["id"], {})[_canonical([exchange["messages"], exchange["tools"]])] = (int(refusal[1]), refusal[2])
                continue
            key = _canonical([exchange["messages"], exchange["tools"]])
            if exchange["customer"] and not replies and first.setdefault(key, sample["id"]) != sample["id"]:
                raise ValueError("two saved conversations begin with the same request")
            if replies.setdefault(key, exchange["response"]) != exchange["response"]:
                raise ValueError("a saved conversation asked the same twice and got different replies")
        if sample["id"] in saved:
            raise ValueError("a conversation was saved twice")
        saved[sample["id"]] = replies
    playing: List[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            key = _canonical([asked.get("messages"), asked.get("tools")])
            if key in first:
                playing[:] = [first[key]]
            reply = saved[playing[0]].get(key) if playing else None
            failed = unread.get(playing[0], {}).get(key) if playing and reply is None else None
            if reply is None and failed is None:
                return self.send_error(404, "no saved reply to this request")
            # In llama-server's own form, with its name for a request that is longer than the context.
            body = json.dumps(reply if failed is None else {"error": {"code": failed[0], "message": failed[1], "type":
                              "exceed_context_size_error" if _CONTEXT.search(failed[1]) else "server_error"}}).encode()
            self.send_response(200 if failed is None else failed[0])
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args: Any) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield "http://127.0.0.1:%d/v1" % server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
