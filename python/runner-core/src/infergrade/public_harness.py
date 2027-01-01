"""Experimental: run a pinned public benchmark harness against one local model server.

Runner starts or attaches to the server, invokes the harness's own command line,
ingests its logs and counts outcomes. It writes no prompt, parses no answer and
scores nothing. The harness asks and grades. A second, offline pass regrades the
saved replies with the harness and with the benchmark authors' own scorer.

There is no simulated mode: a report exists only if a server answered. Results
are local evidence, are not result bundles, and feed no score or ranking.
See runtime/public_harness/README.md.
"""

from __future__ import annotations

import argparse
import base64
from collections import Counter
import concurrent.futures
import contextlib
import csv
import email.utils
import hashlib
import http.server
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple
import urllib.error
import urllib.parse
import urllib.request
import zipfile

from infergrade import __version__
from infergrade import public_harness_automation as automation
from infergrade import public_harness_bfcl as bfcl
from infergrade import public_harness_card_sampling as card_sampling
from infergrade import public_harness_documents as documents
from infergrade import public_harness_evidence
from infergrade import public_harness_gpqa as gpqa
from infergrade import public_harness_inspect as inspect_log
from infergrade import public_harness_kv_cache as kv_cache
from infergrade import public_harness_livecodebench as lcb
from infergrade import public_harness_mrcr as mrcr
from infergrade import public_harness_sandbox as sandbox
from infergrade import public_harness_scicode as scicode
from infergrade import public_harness_scoring as scoring
from infergrade import public_harness_tau2 as tau2
from infergrade import llama_cpp_sampler_defaults
from infergrade import split_model
from infergrade.atomic_json import write_json_atomic
from infergrade.paths import runner_root
from infergrade.process_locks import file_lock
from infergrade.statistical_bounds import wilson_score_interval

REQUEST_VERSION = "infergrade.public_harness_request.experimental_v1"
REPORT_VERSION = "infergrade.public_harness_report.experimental_v1"
RESCORE_VERSION = "infergrade.public_harness_rescore.experimental_v1"
# A GGUF file can carry its own sampling defaults, and llama-server applies them to
# whatever a request leaves out: LFM3 brings a repetition penalty of 1.1. So every
# sampler is named in every request, and the server's log must agree.
NEUTRAL = {"repeat_penalty": 1.0, "frequency_penalty": 0.0, "presence_penalty": 0.0, "dry_multiplier": 0.0,
           "xtc_probability": 0.0, "mirostat": 0, "repeat_last_n": 64}
# Off as well, unless the model's makers recommend a value. Greedy runs skip these entirely.
OPEN = {"top_k": 0, "top_p": 1.0, "min_p": 0.0}
SAMPLER_ORDER = ["penalties", "dry", "top_n_sigma", "top_k", "typ_p", "top_p", "min_p", "xtc", "temperature"]
# paired_v1 compares setups of one model. reference_v1 runs a model the way its makers
# recommend: thinking on, and the sampler the request quotes with its source.
# default_v1 uses the same quoted sampler and sends no thinking switch at all, as a chat
# app that knows nothing about the model does. The engine then decides. llama-server fills in
# its own default before the template runs, so this is not "the model's default".
# "thinking" is the switch that is sent. None means none, so never test it for truth: ask for
# True, False or None by name.
PROTOCOLS = {"paired_v1": {"thinking": False, "sampler": {"temperature": 0.0, **NEUTRAL}},
             "reference_v1": {"thinking": True, "sampler": None},
             "default_v1": {"thinking": None, "sampler": None}}
# Two fields of a request say more, for a managed server under reference_v1. `thinking`: "off" sends the switch as false, with the quoted
# sampler. `server.reasoning_effort` starts the server with that level for the model's chat template: the harness sends no level. `server.reasoning_levels`
# are all that the maker documents, the requested one among them.
THINKING, OFF, EFFORT, LEVELS = "thinking", "off", "reasoning_effort", "reasoning_levels"
# What the server's own rendering of a prompt says about the level, only in a report of a run that asked for one: true, false, or null where there is no other
# documented level to tell it from. And by what (`against`, the other level, and `because`).
EFFORT_CONFIRMED, EFFORT_PROOF = "reasoning_effort_confirmed", "reasoning_effort_proof"
# What a model's entry declares of its pinned chat template, where rendering two ways can show nothing: a `marker`, words that the prompt holds only at the one
# documented level, or a `fixed` mode, the digest of the whole prompt of ONE_WORD. Both name the template's own digest. The server's answer to `fixed` is FIXED_SHOWN.
EXPECTED, FIXED_SHOWN = "reasoning_expected", "fixed_mode"
OFF_PROOF = "thinking_off_proof"  # whether the prompt without thinking is another one than every prompt with it
USUAL_LEVELS = ("low", "medium", "high", "xhigh", "max")  # what templates call their levels, for a model whose levels nobody declared
NO_LEVEL, NAMES = "nosuchlevel", "level_names"  # a name that no template has, and what this server's template makes of the usual ones beside it (`_level_names`)
PRODUCTION = "production_render_matches"  # whether a request as the harness sends it, with every field, renders the prompt that was selected
PROMPTS = "prompts_as_rendered"  # of an attempt: how many of the questions reached the model as long as the server renders them so
ONE_WORD = [{"role": "user", "content": "x"}]
RENDER_TRIES = 3  # a server that is busy or answers with an error is asked again, a second later each time
THINKING_REQUESTED = {True: "on", False: "off", None: "no_switch_sent"}  # what a report says was asked for
# How the prompt of a request without the switch compares with the prompts of "on" and "off", as the server rendered them.
PROMPT_WITHOUT_SWITCH = ("same_as_on", "same_as_off", "differs_from_both", "template_has_no_switch")
SAMPLER_RANGES = {"temperature": (0.0, 2.0), "top_p": (0.0, 1.0), "top_k": (0, 1000), "min_p": (0.0, 1.0),
                  "repeat_penalty": (0.5, 2.0), "presence_penalty": (-2.0, 2.0), "frequency_penalty": (-2.0, 2.0)}
SEED = 1  # for paired_v1, and for the other protocols when the request names none
MAX_SEED = 2**31 - 1  # llama-server takes 2**32 - 1 to mean "pick one at random"
METRICS = {"ifbench": ("prompt_level_loose", "prompt_level_strict"), "super_gpqa": ("accuracy",), "openai_mrcr": ("mrcr_score",),
           documents.BENCHMARK: ("accuracy",), lcb.BENCHMARK: (lcb.METRIC,),
           "mmlu_pro": ("correct",), "bbeh_mini": ("correct",), bfcl.BENCHMARK: ("correct",), bfcl.SINGLE_TURN: ("correct",),
           gpqa.BENCHMARK: ("correct",),
           "scicode": ("subproblems", "main_problem"), tau2.BENCHMARK: ("correct",), automation.BENCHMARK: automation.METRICS}
# Tasks that are more than one plain question and one reply in words. Each has its own reader. All are Inspect's but AutomationBench.
_OWN = {bfcl.BENCHMARK: bfcl, bfcl.SINGLE_TURN: bfcl, "scicode": scicode, tau2.BENCHMARK: tau2, automation.BENCHMARK: automation}
# An item here is many replies. Time and tokens are totals over all of them, so nothing may be
# said per reply, such as "correct and finished within N tokens". A BFCL single-turn item is one reply, so it is not here.
MULTI_TIMING = {
    bfcl.BENCHMARK: "elapsed conversation time including tool calls",
    "scicode": "cumulative model response time per problem excluding tests and harness overhead",
    tau2.BENCHMARK: "elapsed conversation time including the customer's replies and tool calls",
    automation.BENCHMARK: automation.TIMING,
}
MANY_REPLIES = set(MULTI_TIMING)
# Weight 0 in any headline, whatever they score. Nothing may combine them with other results by default.
DIAGNOSTIC = {bfcl.BENCHMARK: "its checker's error rate has not been measured, see runtime/public_harness/bfcl/README.md",
              "super_gpqa": "its answer reader marks correct replies wrong, see runtime/public_harness/super_gpqa/README.md"}
# EvalScope benchmarks: the row field that names an item, and the one that splits the logs into files.
_ROW_ID = {"ifbench": "key", "super_gpqa": "uuid", "openai_mrcr": "random_string_to_prepend", documents.BENCHMARK: "_id", lcb.BENCHMARK: "question_id"}
_ROW_SUBSET = {"super_gpqa": "field", documents.BENCHMARK: "length"}
_CONTINUOUS = {"mrcr_score", automation.PARTIAL}  # anything from 0 to 1, not only wrong or right
_NON_BINARY = _CONTINUOUS | {scicode.STEPS}
# The largest share of a panel's items that may have no grade while the run keeps its score, each counted as not right. One item
# in twenty, and one item on a panel of fewer than twenty, and never more than half the width of the score's own 95% interval:
# what is missing then moves the score by less than the choice of questions already leaves open. See `without_a_grade`.
MOST_WITHOUT_A_GRADE = 0.05
# Why a run that asked everything has no score. An attempt's outcome carries the name.
TOO_MANY_WITHOUT_A_GRADE, RECORDED_TWICE = "too_many_items_without_a_grade", "an_item_was_recorded_twice"
_KINDS = {"no_reply_saved": "without a saved reply", "no_usable_reply": "whose saved reply is no finished reply of the model",
          "reply_not_graded": "whose reply the harness gave no grade", **lcb.NOT_GRADED}
# The two kinds of a regrade that did not end with grades. Only the first says that a score is wrong.
REGRADE_CONTRADICTED, REGRADE_NOT_RUN = "report_contradicts_its_saved_files", "could_not_run"
ESCALATION = "escalation"  # the request's field for escalating reply limits. See public_harness_escalate.py
REGRADE_FAILED = "rescore-failed.json"  # what `rescore` leaves in a run's folder when it ends with neither
NOT_REGRADABLE = "not_regradable"  # in place of an item's grades in a regrade: why the harness could not grade this one again
# Runs in the harness's own environment, which has a Parquet reader. Prints the row count, then the chosen rows.
_PARQUET_ROWS = (
    "import json,sys,pyarrow.parquet as pq,pyarrow.compute as pc,pyarrow as pa\n"
    "t=pq.read_table(sys.argv[1]); print(t.num_rows)\n"
    "for r in t.filter(pc.is_in(t[sys.argv[2]],value_set=pa.array(json.loads(sys.argv[3])))).to_pylist(): print(json.dumps(r))\n"
)
LIMITS = {  # name: (minimum, maximum)
    "output_tokens_per_item": (1, 65536),
    "total_output_tokens": (1, 50_000_000),
    "wall_seconds": (10, 7 * 24 * 3600),
    "request_timeout_seconds": (5, 7200),
}
EXIT_CODES = {"complete": 0, "incomplete": 3}
_SHA256 = re.compile(r"[0-9a-f]{64}")
_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_LOOPBACK = {"127.0.0.1", "localhost"}
_VLLM = "managed_vllm"  # the pinned container. Its code builds on this module, so it is imported where it is used
# Matched against running programs, not against text that merely mentions them.
# `replay_and_grade` starts the harness for LiveCodeBench's programs. Where Linux's own sandbox copies the harness's settings because the kernel
# will not move them, the harness under it is started by `python -c`, which names no module (public_harness_sandbox._start_copying).
_BENCHMARKS = {"llama-bench", "llama-batched-bench", "llama-perplexity", "harbor", "evalscope", "inspect", "inspect_ai", "aiperf", "replay_and_grade"}
_SERVERS = {"llama", "llama-server", "llama-cli", "llama-completion", "vllm", "sglang", "mlx_lm"}
_ANSWERED = ("stop", "max_tokens")  # any other stop reason is not a model's finished reply
_HEARTBEAT_SECONDS = 2.0
# What must not change between attempts that share one set of replies.
_SERVER_IDENTITY = ("build", "chat_template_sha256", "served_model_sha256", "context_tokens_per_slot", "slots",
                    "gpu_layers_offloaded", "gpu_layers_total")
# The child's stdin pipe is the leash: when Runner closes it or dies, the child's
# whole process group ends. Terminal signals never reach the child directly.
_LEASH = (
    "import os,signal,subprocess,sys,threading\n"
    # A shutdown sends its signal to every process. The leash outlives it, or nobody could say how its command ended.
    "signal.signal(signal.SIGTERM,lambda *a: None)\n"
    "c=subprocess.Popen(sys.argv[1:],stdin=subprocess.DEVNULL,start_new_session=True)\n"
    "def k(s):\n"
    "  try: os.killpg(c.pid,s)\n"
    "  except OSError: pass\n"
    "def w():\n"
    "  sys.stdin.buffer.read(); k(signal.SIGTERM)\n"
    "  try: c.wait(15)\n"
    "  except subprocess.TimeoutExpired: pass\n"
    "  k(signal.SIGKILL)\n"
    "threading.Thread(target=w,daemon=True).start()\n"
    "r=c.wait(); k(signal.SIGKILL); os._exit(r if r>=0 else 128-r)\n"
)


class HarnessError(RuntimeError):
    """A run was refused or could not continue. The message is safe to show."""


class CleanupUnconfirmed(RuntimeError):
    """What a program that a model wrote left running may still run, and Runner could not end it for certain.

    Not a HarnessError, on purpose. That one says that this benchmark cannot be asked or graded, and a caller goes on to the next.
    After this one nothing else should be started on the machine: what is left takes its processors and memory. A person has to look first.
    """

    def __init__(self, message: str, pids: Sequence[int] = ()) -> None:
        super().__init__(message)
        self.pids = list(pids)


class RescoreError(HarnessError):
    """A regrade that ended without grades. `kind` says which of two things happened.

    REGRADE_CONTRADICTED: the report is not what its own saved files say, so its score is in doubt.
    REGRADE_NOT_RUN: the regrade could not be done here. The harness is not prepared or is another one, it ran out of time, or
    another version of the lane made the run. That says nothing about the score.
    """

    def __init__(self, message: str, kind: str) -> None:
        super().__init__(message)
        self.kind = kind
        self.partial: Optional[Dict[str, Any]] = None  # what was graded again all the same, where only some items could not be


# Request -----------------------------------------------------------------------

def _exact(value: Any, where: str, required: Mapping[str, type], optional: Mapping[str, type] = {}) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise HarnessError("%s must be an object" % where)
    unknown = sorted(set(value) - set(required) - set(optional))
    if unknown:
        raise HarnessError("%s has unknown fields: %s" % (where, ", ".join(map(repr, unknown))))
    missing = sorted(set(required) - set(value))
    if missing:
        raise HarnessError("%s is missing: %s" % (where, ", ".join(missing)))
    for name, kind in {**required, **optional}.items():
        if name in value and type(value[name]) is not kind:
            raise HarnessError("%s.%s must be %s" % (where, name, kind.__name__))
    return dict(value)


def validate_request(payload: Any, cache_types: bool = False, vllm: bool = False) -> Dict[str, Any]:
    """Return a checked copy. Unknown fields are refused, never ignored.

    `cache_types` lets a managed server name its KV cache types. Only a caller that records and compares them may allow it.
    `vllm` allows the managed vLLM container. Only a caller that can start it may, or it would be taken for an attached server.
    """
    request = _exact(payload, "request", {
        "request_version": str, "panel": str, "protocol": str, "model": dict, "server": dict, "limits": dict},
        {"sampler": dict, "seed": int, "concurrency": int, "prompt_cache": bool, lcb.FIELD: str, "customer": dict, ESCALATION: dict, THINKING: str})
    if "customer" in request:  # the second model of a tau2 conversation. Whether the panel takes one is checked when it is loaded
        request["customer"] = tau2.checked_customer(request["customer"])
    if request["request_version"] != REQUEST_VERSION:
        raise HarnessError("request_version must be %s" % REQUEST_VERSION)
    if lcb.value_problem(request):
        raise HarnessError(lcb.value_problem(request))
    if request["protocol"] not in PROTOCOLS:
        raise HarnessError("protocol must be one of: %s" % ", ".join(sorted(PROTOCOLS)))
    if (PROTOCOLS[request["protocol"]]["sampler"] is None) != ("sampler" in request):
        raise HarnessError("sampler is required for reference_v1 and default_v1, and not allowed otherwise")
    if "sampler" in request:
        _check_sampler(request["sampler"])
    if not 1 <= request.get("concurrency", 1) <= documents.MAX_CONCURRENCY:
        raise HarnessError("concurrency must be between 1 and %d" % documents.MAX_CONCURRENCY)
    if "seed" in request:
        if "sampler" not in request or request["sampler"]["settings"]["temperature"] == 0:
            raise HarnessError("seed is only for reference_v1 and default_v1 with a temperature above 0; otherwise nothing is drawn at random")
        if not 1 <= request["seed"] <= MAX_SEED:
            raise HarnessError("seed must be between 1 and %d" % MAX_SEED)
    if not _LABEL.fullmatch(request["panel"]):
        raise HarnessError("panel is not a valid panel id")
    limits = _exact(request["limits"], "limits", {name: int for name in LIMITS})
    for name, (low, high) in LIMITS.items():
        if not low <= limits[name] <= high:
            raise HarnessError("limits.%s must be between %d and %d" % (name, low, high))
    mode = request["server"].get("mode")
    if THINKING in request and (request[THINKING] != OFF or request["protocol"] != "reference_v1" or mode != "managed"):  # on is what the protocol says already
        raise HarnessError("thinking can only be %s, under reference_v1 and on a server that Runner starts" % OFF)
    if mode == "managed":
        server = _exact(request["server"], "server", {
            "mode": str, "binary": str, "binary_sha256": str, "context_tokens": int, "gpu_layers": int}, {card_sampling.FIELD: bool, EFFORT: str, LEVELS: list, EXPECTED: dict, **({kv_cache.FIELD: dict} if cache_types else {})})
        if server.get(card_sampling.FIELD) is False:  # one way to say it, or two requests for the same run would have two identities
            raise HarnessError("server.%s is true or left out" % card_sampling.FIELD)
        if kv_cache.FIELD in server and kv_cache.request_problem(server[kv_cache.FIELD]):
            raise HarnessError(kv_cache.request_problem(server[kv_cache.FIELD]))
        if EFFORT in server and (not re.fullmatch(r"[a-z]{1,16}", server[EFFORT]) or server[EFFORT] in ("default", OFF, "none") or THINKING in request or request["protocol"] != "reference_v1"):
            raise HarnessError("server.%s is one level of the model's chat template, under reference_v1 and with thinking on" % EFFORT)
        named = server.get(LEVELS)
        without = THINKING in request  # then the levels are named alone: thinking off has to be another prompt than each of them
        if (EFFORT in server) != (LEVELS in server) and not (without and named) or named is not None and (not without and server[EFFORT] not in named or len(set(map(str, named))) != len(named) or not all(
                isinstance(one, str) and re.fullmatch(r"[a-z]{1,16}", one) for one in named)):
            raise HarnessError("server.%s goes with server.%s: every level that the model's maker documents, each once, the requested one among them" % (EFFORT, LEVELS))
        if EXPECTED in server and expected_problem(server[EXPECTED], server.get(LEVELS)):
            raise HarnessError("server.%s: %s" % (EXPECTED, expected_problem(server[EXPECTED], server.get(LEVELS))))
        split = isinstance(request["model"], dict) and split_model.FIELD in request["model"]  # then path is the first part, and there is no file's sha256
        model = _exact(request["model"], "model", {"label": str, "path": str, **({split_model.FIELD: dict} if split else {"sha256": str})})
        if not 512 <= server["context_tokens"] <= 1_048_576 or not 0 <= server["gpu_layers"] <= 999:
            raise HarnessError("server.context_tokens or server.gpu_layers is out of range")
        for where, digest in (*([] if split else [("model.sha256", model["sha256"])]), ("server.binary_sha256", server["binary_sha256"])):
            if not _SHA256.fullmatch(digest):
                raise HarnessError("%s must be a lowercase SHA-256" % where)
        if split:
            if split_model.request_problem(model):
                raise HarnessError(split_model.request_problem(model))
        elif re.search(r"-\d{5}-of-\d{5}\.gguf$", model["path"], re.IGNORECASE):
            raise HarnessError("split GGUF files are not supported yet: only the named part could be verified")
    elif mode == "attach":
        server = _exact(request["server"], "server", {"mode": str, "url": str, "model_name": str})
        model = _exact(request["model"], "model", {"label": str})
        url = urllib.parse.urlsplit(server["url"])
        if (url.scheme != "http" or url.hostname not in _LOOPBACK or url.username or url.password
                or url.query or url.fragment or not url.port):
            raise HarnessError("server.url must be a plain http loopback address with a port")
    elif mode == _VLLM and vllm:
        from infergrade import managed_vllm
        model, server = managed_vllm.validate(request["model"], request["server"])
    else:
        raise HarnessError("server.mode must be managed or attach" if not vllm else "server.mode must be managed, managed_vllm or attach")
    if not _LABEL.fullmatch(model["label"]):
        raise HarnessError("model.label may use letters, digits, dots, dashes and underscores only")
    request = {**request, "model": model, "server": server, "limits": limits}
    if ESCALATION in request:
        request[ESCALATION] = _checked_escalation(request)
    return request


def _checked_escalation(request: Mapping[str, Any]) -> Dict[str, Any]:
    """Escalating reply limits: ask at limits.output_tokens_per_item, then ask only what ran out again with more room, up to a ceiling.

    The factor is always spelled out in what comes back, so that a request with the default and one that names it are one run.
    """
    asked = _exact(request[ESCALATION], ESCALATION, {"ceiling_tokens": int}, {"factor": int, "limits": list})
    first, ceiling, factor = request["limits"]["output_tokens_per_item"], asked["ceiling_tokens"], asked.get("factor", 2)
    if not first < ceiling <= LIMITS["output_tokens_per_item"][1]:
        raise HarnessError("%s.ceiling_tokens must be more than limits.output_tokens_per_item and at most %d" % (ESCALATION, LIMITS["output_tokens_per_item"][1]))
    ladder = asked.get("limits")
    if ladder is not None:  # the limits by name, in place of a factor: a ladder can leave a step out
        if "factor" in asked:
            raise HarnessError("%s takes limits or a factor, not both" % ESCALATION)
        if not all(type(limit) is int for limit in ladder) or ladder != sorted(set(ladder)) or len(ladder) < 2 or ladder[0] != first or ladder[-1] != ceiling:
            raise HarnessError("%s.limits must rise from limits.output_tokens_per_item to %s.ceiling_tokens" % (ESCALATION, ESCALATION))
    elif not 2 <= factor <= 8:
        raise HarnessError("%s.factor must be between 2 and 8" % ESCALATION)
    server = request["server"]
    if server["mode"] == _VLLM:
        raise HarnessError("a run on managed vLLM cannot be continued, so it takes no %s" % ESCALATION)
    if "prompt_cache" in request:
        raise HarnessError("a run with prompt_cache takes no %s" % ESCALATION)
    if server["mode"] == "managed" and server["context_tokens"] + ceiling - first + 255 > 1_048_576:  # a rung's context is rounded up to a multiple of 256
        raise HarnessError("the context for %s.ceiling_tokens would be out of range" % ESCALATION)
    return {"ceiling_tokens": ceiling, "limits": list(ladder)} if ladder is not None else {"ceiling_tokens": ceiling, "factor": factor}


def _check_sampler(value: Any) -> None:
    if llama_cpp_sampler_defaults.names_them(value):  # the defaults of a pinned server, named by its build and their record. That is no page, and stands in the place of one
        chosen = _exact(value, "sampler", {"settings": dict, "defaults": dict})
        problem = llama_cpp_sampler_defaults.named_problem(chosen["defaults"]) or (None if set(chosen["settings"]) == set(SAMPLER_RANGES) else "a sampler with defaults names every one of the seven settings")
        if problem:
            raise HarnessError(problem)
    else:
        chosen = _exact(value, "sampler", {"settings": dict, "source": str})
    if "source" in chosen and not re.fullmatch(r"https://huggingface\.co/[\w.-]+/[\w.-]+/blob/[0-9a-f]{40}/[\w./-]+", chosen["source"]):
        raise HarnessError("sampler.source must be a Hugging Face file link at a fixed revision")
    unknown = sorted(set(chosen["settings"]) - set(SAMPLER_RANGES))
    if unknown or "temperature" not in chosen["settings"]:
        raise HarnessError("sampler.settings needs temperature, and allows only: %s" % ", ".join(sorted(SAMPLER_RANGES)))
    for name, (low, high) in SAMPLER_RANGES.items():
        setting = chosen["settings"].get(name, low)
        # The server logs three decimals, so anything finer could not be confirmed.
        if type(setting) not in (int, float) or not low <= setting <= high or round(setting, 3) != setting:
            raise HarnessError("sampler.settings.%s must be between %s and %s, with at most three decimals" % (name, low, high))


# Pinned files ------------------------------------------------------------------

def _resources() -> Path:
    return runner_root() / "runtime" / "public_harness"


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _canonical_row(row: Any) -> str:
    return json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n"


def _write_rows(folder: Path, rows: List[Any]) -> None:
    """The pinned rows, where EvalScope reads them."""
    (folder / "default_train.jsonl").write_text("".join(map(_canonical_row, rows)), encoding="utf-8")


def load_pins() -> Dict[str, Any]:
    return _load(_resources() / "harnesses.json")


IFBENCH_PILOT = "ifbench-all-pilot-v1"
IFBENCH_DATA_SHA = "a2bf7b8e7ed11d39c65b4ec781da8b99663ed0121f97033d70fcecb61f8a9d85"


# The fields of a panel that hold one entry for each item.
PER_ITEM = ("item_ids", "strata", "steps", "item_sha256", "sent_sha256", "prompt_tokens", "contest_dates", "tests")


def load_panel(panel_id: str) -> Dict[str, Any]:
    path = _resources() / "panels" / (panel_id + ".json")
    if not path.is_file():
        raise HarnessError("unknown panel: %s" % panel_id)
    panel = _load(path)
    if "first_of" in panel:  # the first items of a larger panel
        whole, count = load_panel(panel["first_of"]), panel["count"]
        if not 0 < count < len(whole["item_ids"]):
            raise HarnessError("panel %s is not a part of %s" % (panel_id, panel["first_of"]))
        panel = {**whole, **{key: whole[key][:count] for key in PER_ITEM if key in whole}, **panel}
    if len(set(panel["item_ids"])) != len(panel["item_ids"]) or not panel["item_ids"]:
        raise HarnessError("panel %s has repeated or no item ids" % panel_id)
    return panel


def diagnostic_mark(benchmark: str) -> Dict[str, Any]:
    """Goes into everything that shows a diagnostic's result. Taken from the panel, so that reports from before the mark get it too."""
    return {"diagnostic": {"headline_weight": 0, "why": DIAGNOSTIC[benchmark]}} if benchmark in DIAGNOSTIC else {}


def headline_reports(reports: List[Mapping[str, Any]], allow_diagnostic: bool = False) -> List[Mapping[str, Any]]:
    """Whatever combines results of several benchmarks has to pass them through here. Diagnostics are refused unless asked for."""
    for report in reports:
        benchmark = load_panel(report["identity"]["panel_id"])["benchmark"]  # not the report's own word
        if benchmark in DIAGNOSTIC and not allow_diagnostic:
            raise HarnessError("%s is a diagnostic with weight 0 and cannot be combined with other results: %s" % (benchmark, DIAGNOSTIC[benchmark]))
    return list(reports)


def list_panels() -> Dict[str, Dict[str, Any]]:
    return {path.stem: load_panel(path.stem) for path in sorted((_resources() / "panels").glob("*.json"))}


def data_pin(panel: Mapping[str, Any]) -> Dict[str, Any]:
    """Digest and size of the file that a panel is drawn from.

    A panel can carry them itself. Then a new data file does not rename the prepared harness, which other panels use.
    """
    own = panel["dataset"]
    return own if "sha256" in own else load_pins()["scorers"][panel["benchmark"]]["files"][own["file"]]


def read_rows(home: Path, panel: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """The panel's rows from the prepared copy of the pinned file."""
    path = home / "scorers" / panel["benchmark"] / panel["dataset"]["file"]
    fetch = "--panel %s" % panel["panel_id"] if "sha256" in panel["dataset"] else "--data %s" % panel["benchmark"]
    if not path.is_file():
        raise HarnessError("this panel's data is not here yet; run `infergrade public-benchmark prepare %s`" % fetch)
    if path.suffix == ".jsonl":
        raw = path.read_bytes()
        if panel.get("panel_id") == IFBENCH_PILOT:
            # Regrades must also preserve the original file order, even for identical row sets.
            if hashlib.sha256(raw).hexdigest() != IFBENCH_DATA_SHA:
                raise HarnessError("the prepared dataset differs from its pin")
        return panel_rows(panel, raw)
    if _sha256_file(path) != data_pin(panel)["sha256"]:
        raise HarnessError("this panel's data is damaged; run `infergrade public-benchmark prepare %s`" % fetch)
    if path.suffix == ".json":
        return panel_rows(panel, *documents.records(path, panel["item_ids"]))
    if lcb.applies(panel):
        return _parquet_panel(home, panel)
    done = subprocess.run([str(home / "venv/bin/python"), "-I", "-c", _PARQUET_ROWS, str(path), _ROW_ID[panel["benchmark"]], json.dumps(panel["item_ids"])],
                          stdin=subprocess.DEVNULL, capture_output=True, timeout=300)
    count, _, rows = done.stdout.partition(b"\n")
    if done.returncode or not count.isdigit():
        raise HarnessError("the panel's data could not be read")
    return panel_rows(panel, rows, int(count))


def _parquet_panel(home: Path, panel: Mapping[str, Any], target: Optional[Path] = None) -> List[Dict[str, Any]]:
    """LiveCodeBench: a row holds up to 15 MB of tests, so the rows stay in the harness's environment.

    It checks them against the panel's pin there and, with a target, writes them to that file for the harness, with the
    pinned file's own column types. What comes back is only each row's id.
    """
    key, source = _ROW_ID[panel["benchmark"]], home / "scorers" / panel["benchmark"] / panel["dataset"]["file"]
    done = subprocess.run([str(home / "venv/bin/python"), "-I", "-c", lcb.ROWS, str(source), key, json.dumps(panel["item_ids"]), *([str(target)] if target else [])],
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    found = done.stdout.split()
    if done.returncode or len(found) != 2 or not found[0].isdigit():
        raise HarnessError("the panel's data could not be read")
    if int(found[0]) != panel["dataset"]["rows"] or found[1] != panel["rows_sha256"]:
        raise HarnessError("the panel's rows differ from the pinned rows")
    return [{key: item} for item in panel["item_ids"]]


def _write_dataset(home: Path, folder: Path, panel: Mapping[str, Any], rows: List[Any]) -> None:
    """The panel's rows, where the harness reads them."""
    if not lcb.applies(panel):
        return _write_rows(folder, rows)
    target = folder / lcb.data_file()
    target.parent.mkdir(exist_ok=True, mode=0o700)
    _parquet_panel(home, panel, target)
    (folder / "README.md").write_text(lcb.card(), encoding="utf-8")


def _harness_folder(private: Path, panel: Mapping[str, Any]) -> Path:
    """Where the harness runs. LiveCodeBench runs the model's code, so there it is a folder that holds nothing else."""
    if not lcb.applies(panel):
        return private
    folder = private / lcb.FOLDER
    folder.mkdir(exist_ok=True, mode=0o700)
    return folder


def panel_rows(panel: Mapping[str, Any], dataset: bytes, total: Optional[int] = None) -> List[Dict[str, Any]]:
    """The panel's rows, unchanged and in panel order. `total` is the file's row count when `dataset` is only part of it."""
    rows = [json.loads(line) for line in dataset.decode("utf-8").split("\n") if line.strip()]
    by_id = {row[_ROW_ID[panel["benchmark"]]]: row for row in rows}
    if (len(rows) if total is None else total) != panel["dataset"]["rows"] or len(by_id) != len(rows):
        raise HarnessError("the dataset does not have the expected rows")
    try:
        chosen = [by_id[item] for item in panel["item_ids"]]
    except KeyError as error:
        raise HarnessError("the dataset has no item %s" % error) from None
    if hashlib.sha256("".join(map(_canonical_row, chosen)).encode()).hexdigest() != panel["rows_sha256"]:
        raise HarnessError("the panel's rows differ from the pinned rows")
    return chosen


# Preparation (the only step that uses the network) --------------------------------

def default_cache() -> Path:
    return Path(os.environ.get("INFERGRADE_HARNESS_CACHE_DIR") or Path.home() / ".cache" / "infergrade" / "harness").resolve()


def harness_pins(pins: Mapping[str, Any], name: str) -> Dict[str, Any]:
    """One harness with the scorers and datasets it needs. Changing another harness leaves it alone."""
    if name not in pins["harnesses"]:
        raise HarnessError("unknown harness: %s" % name)
    return {"name": name, **pins["harnesses"][name],
            "scorers": {key: value for key, value in pins["scorers"].items() if value["harness"] == name}}


def harness_home(spec: Mapping[str, Any], cache: Path) -> Path:
    return cache / ("%s-%s-%s" % (spec["name"], spec["packages"][0]["version"], _digest(spec)[:12]))


_LONGEST_RETRY_AFTER = 60  # seconds. `prepare` waits this long for a server that asks for it, and no longer
_PAUSES = (4, 8, 16, 32)  # seconds between the five tries of a download, a minute in all. Longer where the server asks for it
# What other programs say when the server was busy. The datasets library: "503 Server Error: ..." or "Server error '503 Service
# Unavailable' ...". uv: "HTTP status server error (503 ...". pip: "HTTP error 503 while getting" or "too many 503 error responses".
# Git: "The requested URL returned error: 503".
_BUSY_WORDS = re.compile(r"(?i)\b(?:429|50[234]) (?:client|server) error\b|\b(?:client|server) error [('\"]?(?:429|50[234])\b"
                         r"|\bhttp error (?:429|50[234])\b|\btoo many (?:429|50[234]) error responses\b|\breturned error: (?:429|50[234])\b")
# Data that one benchmark alone reads, by harness and by its name in the pins. `scorers` name their benchmark themselves. What is in
# neither list is fetched for every benchmark. Kept here and not in the pins, where it would rename every prepared harness.
_ONLY_FOR = {("evalscope", "tokenizers/punkt_tab"): "ifbench", ("evalscope", "corpora/stopwords"): "ifbench",
             ("evalscope", "taggers/averaged_perceptron_tagger_eng"): "ifbench",
             ("evalscope", "tiktoken/fb374d419588a4632f3f557e76b4b70aebbca790"): "openai_mrcr",
             ("inspect", "TIGER-Lab/MMLU-Pro"): "mmlu_pro", ("inspect", "BBEH/bbeh"): "bbeh_mini"}


def _asked_wait(error: OSError) -> Optional[float]:
    """The seconds for which a server asked to be left alone in `Retry-After`, a number or a date. 0 if it did not ask, None if it cannot be read."""
    said = (error.headers or {}).get("Retry-After") if isinstance(error, urllib.error.HTTPError) else None
    if said is None:
        return 0
    if re.fullmatch(r"\s*[0-9]{1,9}\s*", said):
        return int(said)
    try:
        return max(0.0, email.utils.parsedate_to_datetime(said).timestamp() - time.time())
    except (TypeError, ValueError, OverflowError):
        return None


def _transient_download_error(error: OSError) -> bool:
    if isinstance(error, urllib.error.HTTPError):
        error.close()
        # A longer wait is left to a later prepare. Never ask again sooner than the server said.
        asked = _asked_wait(error)
        return error.code in (408, 429, 500, 502, 503, 504) and asked is not None and asked <= _LONGEST_RETRY_AFTER
    reason = error.reason if isinstance(error, urllib.error.URLError) else error
    return isinstance(reason, (TimeoutError, ConnectionResetError, ConnectionAbortedError)) or (
        isinstance(reason, socket.gaierror) and reason.errno == socket.EAI_AGAIN)


def patiently(url: str, get: Callable[[], Any], ended: Optional[threading.Event] = None) -> Any:
    """What `get` returns, which downloads `url` from its start. Tried again after a pause where the server is busy or the
    connection broke. `ended` is set when nobody waits for it any more."""
    for tries, pause in enumerate((*_PAUSES, None), 1):
        try:
            return get()
        except OSError as error:
            if pause is None or not _transient_download_error(error):
                raise HarnessError("could not download %s: %s (asked %s)" % (url, error, "once" if tries == 1 else "%d times" % tries)) from None
            wait = max(pause, _asked_wait(error) or 0)
            if ended is None:
                time.sleep(wait)
            elif ended.wait(wait):
                raise HarnessError("could not download %s: %s" % (url, error)) from None


def run_patiently(command: Sequence[str], **options: Any) -> "subprocess.CompletedProcess[str]":
    """Run a program that downloads by itself. Run again after a pause, by the same rule, where it says that the server was busy."""
    for pause in (*_PAUSES, None):
        done = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True, **options)
        if not done.returncode or pause is None or not _BUSY_WORDS.search(done.stderr or ""):
            break
        time.sleep(pause)
    return done


def _download(url: str, sha256: str, limit: int, ended: Optional[threading.Event] = None) -> bytes:
    if urllib.parse.urlsplit(url).scheme != "https":
        raise HarnessError("downloads must use https")

    def get() -> bytes:
        with urllib.request.urlopen(url, timeout=60) as response:
            return response.read(limit + 1)

    data = patiently(url, get, ended)
    if len(data) > limit or hashlib.sha256(data).hexdigest() != sha256:
        raise HarnessError("%s is not the pinned file" % url)
    return data


def _python_for(spec: Mapping[str, Any], requested: Optional[str]) -> str:
    low, high = tuple(spec["python_min"]), tuple(spec["python_max"])
    # An AppImage has its own Python at another path after every start. An environment built from it would not last.
    own = [] if os.environ.get("APPIMAGE") else [sys.executable]
    names = [requested] if requested else own + ["python%d.%d" % (3, m) for m in range(high[1], low[1] - 1, -1)]
    for name in names:
        path = shutil.which(name)
        if not path:
            continue
        done = subprocess.run([path, "-I", "-B", "-c", "import sys;print(*sys.version_info[:2])"], capture_output=True, text=True)
        if done.returncode == 0 and low <= tuple(map(int, done.stdout.split())) <= high:
            return path
    raise HarnessError("the harness needs Python %d.%d to %d.%d; pass one with --python" % (low + high))


def prepare(cache: Path, python: Optional[str] = None, name: str = "evalscope", data: Tuple[str, ...] = (), panels: Tuple[str, ...] = (),
            benchmarks: Optional[Sequence[str]] = None) -> Path:
    """Install one harness, then fetch any large dataset that was asked for by name, or the one file that a named panel is drawn from.

    `benchmarks` are the ones whose usual data is fetched. All of the harness's if it is not given, and with none the tools alone.
    """
    spec = harness_pins(load_pins(), name)
    chosen = [load_panel(item) for item in panels]
    unknown = [item for item in data if not spec["scorers"].get(item, {}).get("on_request")]
    unknown += [panel["panel_id"] for panel in chosen if not _source(spec, panel)]
    if unknown:
        raise HarnessError("no separate dataset is called %s" % ", ".join(unknown))
    home = _install(cache, python, name, benchmarks)
    wanted = [(item, rel, pin, spec["scorers"][item]["base_url"]) for item in data for rel, pin in spec["scorers"][item]["files"].items()]
    wanted += [(panel["benchmark"], panel["dataset"]["file"], data_pin(panel), _source(spec, panel)) for panel in chosen]
    if wanted:
        with file_lock(cache / "prepare.lock", blocking=False, busy_message="Another harness preparation is running."):
            for item, rel, pin, source in wanted:
                target = home / "scorers" / item / rel
                if not target.is_file() or _sha256_file(target) != pin["sha256"]:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    partial = target.with_name(target.name + ".partial")
                    partial.write_bytes(_download(source + rel, pin["sha256"], pin["size_bytes"]))
                    os.replace(partial, target)
    return home


def _owner_alone_writes(folder: Path) -> None:
    """Take the group's and everybody's write permission off a folder of data and all it holds.

    NLTK reads no data from a folder or file that another account could write to, and then the unmodified harness
    tries to download the data while it scores. Where new files are group-writable (a umask of 002, the default for
    an ordinary account on Ubuntu and Debian) the pinned copy would be refused on every run.
    """
    for path in [folder, *folder.rglob("*")] if folder.is_dir() else []:
        with contextlib.suppress(OSError):
            mode = path.lstat().st_mode
            if not stat.S_ISLNK(mode) and mode & 0o022:
                os.chmod(path, stat.S_IMODE(mode) & ~0o022)


def _source(spec: Mapping[str, Any], panel: Mapping[str, Any]) -> Optional[str]:
    """Where a panel's own file is fetched from: its benchmark's separate dataset, or a place that the panel pins itself.

    A panel that names its own place and digest adds a benchmark without renaming the prepared harness, which other panels use.
    """
    own = panel["dataset"]
    if "base_url" in own and "sha256" in own:
        return own["base_url"]
    scorer = spec["scorers"].get(panel["benchmark"], {})
    return scorer["base_url"] if scorer.get("on_request") else None


def _data_files(spec: Mapping[str, Any], benchmarks: Optional[Sequence[str]]) -> List[Tuple[str, str, str, int]]:
    """The files that these benchmarks read, or all benchmarks: place in the prepared harness, address, digest, most bytes."""
    found = [("scorers/%s/%s" % (name, rel), scorer["base_url"] + rel, pin["sha256"], pin["size_bytes"])
             for name, scorer in spec["scorers"].items() if not scorer.get("on_request") and (benchmarks is None or name in benchmarks)
             for rel, pin in scorer["files"].items()]
    found += [("nltk_data/%s.zip" % item["path"], item["url"], item["sha256"], item["max_bytes"])
              for item in spec.get("nltk_data", []) if _is_read(spec, item["path"], benchmarks)]
    return found + [(item["path"], item["url"], item["sha256"], item["max_bytes"])
                    for item in spec.get("files", []) if _is_read(spec, item["path"], benchmarks)]


def _is_read(spec: Mapping[str, Any], part: str, benchmarks: Optional[Sequence[str]]) -> bool:
    owner = _ONLY_FOR.get((spec["name"], part))
    return benchmarks is None or owner is None or owner in benchmarks


def _datasets(spec: Mapping[str, Any], benchmarks: Optional[Sequence[str]]) -> Dict[str, Mapping[str, Any]]:
    return {repository: pin for repository, pin in spec.get("datasets", {}).items() if _is_read(spec, repository, benchmarks)}


def has_own_data(name: str, benchmark: str) -> bool:
    """Whether `prepare` fetches anything for this benchmark beyond the harness's tools."""
    spec = harness_pins(load_pins(), name)
    return bool(set(_data_files(spec, (benchmark,))) - set(_data_files(spec, ())) or set(_datasets(spec, (benchmark,))) - set(_datasets(spec, ())))


def _install(cache: Path, python: Optional[str], name: str, benchmarks: Optional[Sequence[str]] = None) -> Path:
    """Install the locked harness once, and fetch the data of these benchmarks that is not there yet. Every download is digest-checked.

    The tools come first and stay when some data cannot be had, so that a benchmark whose data is there can still be asked.
    A few locked packages exist only as source archives. They are built here with the
    hash-locked setuptools, never with a build tool chosen at install time.
    """
    spec = harness_pins(load_pins(), name)
    home = harness_home(spec, cache)
    if (home / "ready.json").is_file():
        with contextlib.suppress(HarnessError):  # incomplete, or damaged since it was prepared
            verify_prepared(home, spec, benchmarks)
            _loads_packages(home)
            _owner_alone_writes(home / "nltk_data")  # also one that was prepared before this was done
            return home
    lock = _resources() / spec["lock_file"]
    if _sha256_file(lock) != spec["lock_sha256"]:
        raise HarnessError("the harness lock file differs from its pin")
    env = {key: value for key, value in os.environ.items() if not key.startswith(("PIP_", "UV_", "PYTHON"))}
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    with file_lock(cache / "prepare.lock", blocking=False, busy_message="Another harness preparation is running."):
        if not _sound(home, spec, benchmarks):
            chosen = _python_for(spec, python)
            if home.exists():
                with file_lock(cache / "benchmark.lock", blocking=False, busy_message="Cannot replace a harness during a benchmark."):
                    shutil.rmtree(home)  # does not follow the shared venv link
            home.mkdir(mode=0o700)
            slot = _package_environment(cache, spec, chosen, lock, env)
            (home / "venv").symlink_to(os.path.relpath(slot / "venv", home), target_is_directory=True)
            ready = {"pins_sha256": _digest(spec), "environment": slot.name, "environment_sha256": _digest(_load(slot / "ready.json"))}
            write_json_atomic(str(home / "ready.json"), ready)
        _fetch_data(home, spec, benchmarks, env)
    return home


def _sound(home: Path, spec: Mapping[str, Any], benchmarks: Optional[Sequence[str]]) -> bool:
    """Whether the installed tools are right, and all of these benchmarks' data that is there. Data may be missing."""
    if (home / "ready.json").is_file():
        with contextlib.suppress(HarnessError):
            verify_prepared(home, spec, benchmarks, True)
            _loads_packages(home)
            return True
    return False


def _fetch_data(home: Path, spec: Mapping[str, Any], benchmarks: Optional[Sequence[str]], env: Mapping[str, str]) -> None:
    """Fetch what is not there. A file gets its name when it is whole, so what was fetched stays when another file cannot be had."""
    ended = threading.Event()  # a stop, or one file that cannot be had, ends the pauses of the others

    def fetch(entry: Tuple[str, str, str, int]) -> None:
        target = home / entry[0]
        data = _download(*entry[1:], ended)
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".partial")
        partial.write_bytes(data)
        if target.suffix == ".zip":
            with zipfile.ZipFile(str(partial)) as archive:
                archive.extractall(str(target.parent))
        os.replace(partial, target)

    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        try:
            for _ in pool.map(fetch, [entry for entry in _data_files(spec, benchmarks) if not (home / entry[0]).is_file()]):
                pass
        finally:
            ended.set()
    _owner_alone_writes(home / "nltk_data")
    for repository, pin in _datasets(spec, benchmarks).items():
        if not _has_dataset(home, pin):
            _fetch_dataset(home, repository, pin, env)


def _package_root(cache: Path, spec: Mapping[str, Any]) -> Path:
    # Exclude only data. A new installation setting must invalidate the environment by default.
    packages = {k: v for k, v in spec.items() if k not in ("datasets", "files", "nltk_data", "scorers")}
    return cache / "packages" / _digest(packages)


def _interpreter_identity(python: Path) -> str:
    """Bind both path and bytes. A venv may contain a copy or a link to its base interpreter."""
    if not python.is_file() or not os.access(python, os.X_OK):
        raise HarnessError("the package environment has no executable Python")
    target = python.resolve(strict=True)
    return _digest([str(target), _sha256_file(target), platform.machine()])


_CODESIGN = "/usr/bin/codesign"  # part of macOS
_MACH_O = {bytes.fromhex(magic) for magic in ("feedface", "feedfacf", "cefaedfe", "cffaedfe", "cafebabe", "cafebabf")}


def _private_python(slot: Path) -> Dict[str, str]:
    """What the record of a package environment also says on a Mac where it has a private copy of the app's Python: that the copy was signed again."""
    return {"private_python": "signed_ad_hoc"} if sys.platform == "darwin" and (slot / "python-runtime").is_dir() else {}


def _loads_packages(home: Path) -> None:
    """Refuse a verified harness that 0.4.0 prepared from the signed Mac app. Its files are right, but macOS keeps its Python from loading compiled packages.

    Only preparing asks this. `verify_prepared` does not: nothing in such an environment was changed.
    """
    slot = (home / "venv").resolve().parent
    wanted = _private_python(slot)
    if wanted and _load(slot / "ready.json").get("private_python") != wanted["private_python"]:
        raise HarnessError("the harness has a Python that cannot load its packages; run prepare again")


def _codesign(*arguments: str) -> str:
    """What codesign says, which it writes to its standard error."""
    try:
        done = subprocess.run([_CODESIGN, *arguments], stdin=subprocess.DEVNULL, capture_output=True, text=True)
    except OSError as error:
        raise HarnessError("the benchmark tools need %s, which is part of macOS, and it could not be started: %s" % (_CODESIGN, error)) from error
    if done.returncode:
        raise HarnessError("the private copy of the app's Python could not be signed for the benchmark tools: %s" % done.stderr.strip()[-400:])
    return done.stderr


def _sign_ad_hoc(runtime: Path) -> None:
    """Replace the app's signature on the programs of a private copy of its Python by an ad hoc one, as a Python installed by other means has.

    The app is signed with a Developer ID and the hardened runtime. macOS then lets its Python load only libraries of the same Team ID, and
    no package from PyPI has that. The rule is the program's, so its own libraries can keep the app's signature.
    Never call this on anything but the private copy: it would break the seal of the app.
    """
    programs = []
    for path in sorted((runtime / "bin").iterdir()):  # python, python3 and python3.12 are links to one file, or three files
        if path.is_file() and not path.is_symlink():
            with path.open("rb") as handle:
                if handle.read(4) in _MACH_O:
                    programs.append(path)
    if not programs:
        raise HarnessError("the private copy of the app's Python holds no program that macOS can sign")
    for path in programs:
        for written in (path.parent, path):  # codesign writes the new file beside the old one
            os.chmod(written, stat.S_IMODE(written.stat().st_mode) | stat.S_IWUSR)
        _codesign("--force", "--sign", "-", str(path))
        _codesign("--verify", "--strict", str(path))
        shown = _codesign("-dv", "--verbose=4", str(path))
        flags = re.search(r"\bflags=0x[0-9a-f]+\(([^)]*)\)", shown)
        names = set(flags.group(1).split(",")) if flags else set()
        if "adhoc" not in names or names & {"runtime", "library-validation"} or "TeamIdentifier=not set" not in shown:
            raise HarnessError("the private copy of the app's Python kept a signature that keeps it from loading the benchmark tools: %s" % path.name)


def _package_environment(cache: Path, spec: Mapping[str, Any], chosen: str, lock: Path, env: Mapping[str, str]) -> Path:
    """Return an immutable installation. Other homes can still be running its scripts."""
    root = _package_root(cache, spec)
    if root.is_symlink() or root.parent.is_symlink():
        raise HarnessError("refusing a linked package cache")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    identity = {"packages": root.name, "python": _interpreter_identity(Path(chosen))}
    with file_lock(root / "install.lock", blocking=False, busy_message="Another harness preparation is running."):
        for marker in sorted(root.glob("install-*/ready.json")):
            slot = marker.parent
            if slot.is_symlink() or marker.is_symlink() or (slot / "venv").is_symlink():
                continue
            try:
                if _load(marker) != {**identity, **_private_python(slot), "installed_python": _interpreter_identity(slot / "venv/bin/python")}:
                    continue
                _verified_packages(slot, spec)
                return slot
            except (HarnessError, OSError, ValueError, csv.Error):
                continue  # leave the damaged generation alone, even if another home uses it
        # Absolute paths appear in console scripts. Never rename the environment after building.
        slot = Path(tempfile.mkdtemp(prefix="install-", dir=root))
        _build_environment(slot, spec, chosen, lock, env)
        _verified_packages(slot, spec)
        write_json_atomic(str(slot / "ready.json"), {**identity, **_private_python(slot), "installed_python": _interpreter_identity(slot / "venv/bin/python")})
        return slot


def _build_environment(home: Path, spec: Mapping[str, Any], chosen: str, lock: Path, env: Mapping[str, str]) -> None:
    # A venv still imports its base Python's stdlib. Isolated children (including
    # pip) may cache modules beside it, invalidating the desktop app's signature.
    # Keep that base with this immutable installation, even after an app update.
    interpreter = Path(chosen).resolve()
    runtime = interpreter.parent.parent
    if (runtime.parts[-3:] == ("Contents", "Resources", "python-runtime")
            and interpreter.parent.name == "bin" and (runtime / "infergrade-python-runtime-receipt.json").is_file()):
        private = home / "python-runtime"
        shutil.copytree(runtime, private, symlinks=True)
        if sys.platform == "darwin":
            _sign_ad_hoc(private)
        chosen = str(private / "bin" / interpreter.name)
    venv = home / "venv"
    uv = shutil.which("uv")
    locked = lock.read_text(encoding="utf-8")
    if uv:
        install = [uv, "pip", "install", "-q", "--no-config", "--no-deps", "--require-hashes", "--python", str(venv / "bin/python")]
        steps = [[uv, "venv", "-q", "--no-config", "--python", chosen, str(venv)]]
    else:
        install = [str(venv / "bin/python"), "-m", "pip", "install", "-q", "--isolated", "--no-deps", "--require-hashes"]
        steps = [[chosen, "-m", "venv", str(venv)]]
    if spec.get("builds_from_source"):
        tools = home / "build-tools.txt"
        tools.write_text("".join(_lock_entry(locked, name) for name in spec.get("build_tools", ["setuptools"])), encoding="utf-8")
        steps += [install + ["-r", str(tools)], install + ["--no-build-isolation", "-r", str(lock)]]
    else:
        steps += [install + ["--only-binary", ":all:", "-r", str(lock)]]
    for step in steps:
        done = run_patiently(step, env=env)
        if done.returncode:
            raise HarnessError("installing the locked harness failed: %s" % done.stderr.strip()[-600:])


def _fetch_dataset(home: Path, repository: str, pin: Mapping[str, Any], env: Mapping[str, str]) -> None:
    """Load a dataset once through the harness's own library, so later runs need no network."""
    code = "import sys; from datasets import load_dataset; [load_dataset(sys.argv[1], split=s, revision=sys.argv[2]) for s in sys.argv[3:]]"
    done = run_patiently([str(home / "venv/bin/python"), "-I", "-c", code, repository, pin["revision"], *pin["splits"]],
                         env={**env, "HF_HOME": str(home / "hf"), "HF_HUB_DISABLE_TELEMETRY": "1"})
    if done.returncode:
        raise HarnessError("could not fetch %s: %s" % (repository, done.stderr.strip()[-400:]))
    _verify_dataset(home, repository, pin)


def _has_dataset(home: Path, pin: Mapping[str, Any]) -> bool:
    return any((home / "hf/datasets").glob("*/**/%s/*.arrow" % pin["revision"]))


def _verify_dataset(home: Path, repository: str, pin: Mapping[str, Any]) -> None:
    if not _has_dataset(home, pin):
        raise HarnessError("the prepared copy of %s is missing; run prepare again" % repository)
    snapshot = home / "hf/hub" / ("datasets--" + repository.replace("/", "--")) / "snapshots" / pin["revision"]
    for rel, sha256 in pin["files"].items():
        if not (snapshot / rel).is_file() or _sha256_file(snapshot / rel) != sha256:
            raise HarnessError("%s is not the pinned dataset file: %s" % (repository, rel))


def _lock_entry(lock: str, package: str) -> str:
    found = re.search(r"(?m)^%s==.*(?:\n    --hash=.*)+\n" % re.escape(package), lock)
    if not found:
        raise HarnessError("the harness lock has no %s" % package)
    return found.group(0)


def _verified(home: Path, spec: Mapping[str, Any], panel: Mapping[str, Any], cache: Path, settings: Mapping[str, Any] = {}) -> Dict[str, Any]:
    """Identity of everything that asks and grades. SciCode also needs its test container, and LiveCodeBench its sandbox.

    `settings` is the run's request or a finished run's identity. tau2 reads its two context sizes from it, to tell a reply that the
    context cut short.
    """
    return {**verify_prepared(home, spec, (panel["benchmark"],)), **(scicode.verified(cache) if panel["benchmark"] == "scicode" else {}),
            **(tau2.verified(home, settings) if panel["benchmark"] in tau2.BENCHMARKS else {}),
            **(gpqa.verified(home, panel) if panel["benchmark"] == gpqa.BENCHMARK else {}),
            **(automation.verified(home) if panel["benchmark"] == automation.BENCHMARK else {}),
            **(sandbox.verified(cache, home) if lcb.applies(panel) else {})}


def _logged(private: Path, label: str, panel: Mapping[str, Any], rows: List[Mapping[str, Any]], token_cap: int) -> List[Dict[str, Any]]:
    """One outcome per scheduled item, from the logs a run keeps. A LiveCodeBench run has the logs of two passes."""
    if lcb.applies(panel):
        return sandbox.items(private, label, panel, rows, token_cap)
    return ingest(private / "harness", label, panel, rows, token_cap)


def _site_packages(home: Path) -> Path:
    found = sorted((home / "venv" / "lib").glob("python3.*/site-packages"))
    if len(found) != 1:
        raise HarnessError("the harness environment is incomplete; run prepare again")
    return found[0]


def verify_prepared(home: Path, spec: Mapping[str, Any], benchmarks: Optional[Sequence[str]] = None, unfinished: bool = False) -> Dict[str, Any]:
    """Check the installed tools and the data of these benchmarks, or of all. With `unfinished`, data may be missing but not wrong."""
    ready = home / "ready.json"
    if not ready.is_file():
        raise HarnessError("the harness is not prepared; run `infergrade public-benchmark prepare` first")
    venv = home / "venv"
    try:
        saved = _load(ready)
        if not isinstance(saved, dict):
            raise HarnessError("invalid harness preparation record")
        if venv.is_symlink() or "environment" in saved:
            root = _package_root(home.parent.resolve(), spec)
            target = venv.resolve(strict=True)
            slot = target.parent
            marker = slot / "ready.json"
            if (saved.get("pins_sha256") != _digest(spec) or not venv.is_symlink()
                    or slot.parent != root or slot.name != saved.get("environment") or not slot.name.startswith("install-")
                    or target.name != "venv" or marker.is_symlink()):
                raise HarnessError("the package environment does not match this harness")
            built = _load(marker)
            if (_digest(built) != saved.get("environment_sha256") or built["packages"] != root.name
                    or built["installed_python"] != _interpreter_identity(venv / "bin/python")):
                raise HarnessError("the package environment changed after preparation")
        return _verify_files(home, spec, benchmarks, unfinished)
    except (OSError, ValueError, TypeError, KeyError, csv.Error) as error:
        raise HarnessError("incomplete harness environment; run prepare again") from error


def _verified_packages(home: Path, spec: Mapping[str, Any]) -> List[Dict[str, Any]]:
    site = _site_packages(home)
    return [_verify_package(site, package) for package in spec["packages"]]


def _verify_files(home: Path, spec: Mapping[str, Any], benchmarks: Optional[Sequence[str]] = None, unfinished: bool = False) -> Dict[str, Any]:
    """Prove the harness package and the authors' scorer are the published, unmodified files.

    Covers those two only. Their dependencies were digest-checked when downloaded.
    """
    packages = _verified_packages(home, spec)
    _verify_data(home, spec, benchmarks, unfinished)
    return {"name": spec["name"], "packages": packages, "lock_sha256": spec["lock_sha256"]}


def _verify_data(home: Path, spec: Mapping[str, Any], benchmarks: Optional[Sequence[str]], unfinished: bool) -> None:
    """A dataset on request is not looked at: it is checked when its own panel reads it, so it cannot block the others."""
    for place, _url, sha256, _limit in _data_files(spec, benchmarks):
        path = home / place
        if not path.is_file():
            if not unfinished:
                raise HarnessError("a prepared file is missing: %s; run prepare again" % place)
        elif _sha256_file(path) != sha256:
            raise HarnessError("a prepared file was modified: %s; run prepare again" % place)
    for repository, pin in _datasets(spec, benchmarks).items():
        if not unfinished or _has_dataset(home, pin):
            _verify_dataset(home, repository, pin)


def _verify_package(site: Path, spec: Mapping[str, Any]) -> Dict[str, Any]:
    record = site / ("%s-%s.dist-info" % (spec["name"], spec["version"])) / "RECORD"
    if not record.is_file():
        raise HarnessError("the pinned harness version is not installed")
    recorded, listing = set(), []
    with record.open(newline="", encoding="utf-8") as handle:
        for name, digest, _size in csv.reader(handle):
            if not name.startswith(spec["name"] + "/") or not digest:
                continue
            recorded.add(name)
            listing.append("%s,%s\n" % (name, digest))
            path = site / name
            actual = base64.urlsafe_b64encode(bytes.fromhex(_sha256_file(path))).rstrip(b"=").decode() if path.is_file() else ""
            if digest != "sha256=" + actual:
                raise HarnessError("the installed harness was modified: %s" % name)
    extra = [str(p.relative_to(site)) for p in (site / spec["name"]).rglob("*.py")
             if p.relative_to(site).as_posix() not in recorded]
    if extra or not recorded:
        raise HarnessError("the installed harness has unexpected files: %s" % ", ".join(sorted(extra)[:3]))
    if hashlib.sha256("".join(sorted(listing)).encode()).hexdigest() != spec["files_sha256"]:
        raise HarnessError("the installed harness was modified: its file list differs from the published package")
    return {"name": spec["name"], "version": spec["version"], "files_verified": len(recorded)}


# Machine and processes --------------------------------------------------------------

def _output(*command: str) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def machine_sample() -> Dict[str, Any]:
    """Memory state now. Missing signals are null, never assumed healthy."""
    sample: Dict[str, Any] = {"unix": int(time.time()), "system": platform.system(), "pressure_level": None,
                              "free_percent": None, "swap_used_mb": None, "available_mb": None}
    if sample["system"] == "Darwin":
        level = _output("sysctl", "-n", "kern.memorystatus_vm_pressure_level").strip()
        sample["pressure_level"] = int(level) if level.isdigit() else None
        free = re.search(r"free percentage: (\d+)%", _output("memory_pressure", "-Q"))
        swap = re.search(r"used = ([\d.]+)M", _output("sysctl", "-n", "vm.swapusage"))
        sample["free_percent"] = int(free.group(1)) if free else None
        sample["swap_used_mb"] = float(swap.group(1)) if swap else None
    elif Path("/proc/meminfo").is_file():
        found = re.search(r"MemAvailable:\s+(\d+) kB", Path("/proc/meminfo").read_text())
        sample["available_mb"] = int(found.group(1)) // 1024 if found else None
    return sample


def readiness_problem(sample: Mapping[str, Any], competing: bool) -> Optional[str]:
    if competing:
        return "another local model server or benchmark is running"
    if sample["system"] == "Darwin" and sample["pressure_level"] != 1:
        return "memory pressure is elevated or unknown (level %s)" % sample["pressure_level"]
    return None


def _python_target(words: List[str]) -> List[str]:
    """The script or module a Python command runs. Nothing for `-c` code or an idle prompt."""
    while words and words[0].startswith("-"):
        option = words.pop(0)
        if option == "-c":
            return []
        if option == "-m":
            break
        if option in ("-W", "-X") and words:
            words.pop(0)
    return [words[0].rsplit("/", 1)[-1].split(".")[0]] if words else []


def _running_programs(commands: str, arguments: str) -> List[str]:
    """Names of running programs, and for Python the script or module it runs.

    `commands` holds program paths alone, so a path with spaces is safe. Linux cuts those
    names to 15 characters. `arguments` is read only for Python processes.
    """
    names = [line.strip().rsplit("/", 1)[-1] for line in commands.splitlines()]
    for line in arguments.splitlines():
        words = line.split(None, 12)[:12]  # enough to pass every interpreter option
        if re.fullmatch(r"[Pp]ython[0-9.]*", words[0].rsplit("/", 1)[-1] if words else ""):
            names.extend(_python_target(words[1:]))
        elif len(words) > 1 and words[0].rsplit("/", 1)[-1] == "ollama" and words[1] == "runner":
            names.append("llama-server")
    return names


def competing_benchmark(servers: bool = True) -> Optional[bool]:
    """With servers=False an idle model server is allowed: it may be the one being measured. None if nobody could look."""
    unwanted = _BENCHMARKS | _SERVERS if servers else _BENCHMARKS
    listed = _output("ps", "-axo", "comm"), _output("ps", "-axo", "args")  # each names programs that the other hides
    running = _running_programs(*listed)
    if any(name in unwanted or (len(name) == 15 and any(full.startswith(name) for full in unwanted)) for name in running):
        return True
    return False if all(listed) else None  # even an empty list has a heading


@contextlib.contextmanager
def leashed(command: List[str], env: Mapping[str, str], log: Path, cwd: Path):
    with log.open("ab") as handle:
        # -I ignores PYTHONDONTWRITEBYTECODE. Keep stdlib caches out of the signed desktop bundle.
        process = subprocess.Popen([sys.executable, "-B", "-I", "-c", _LEASH, *command], env=dict(env), cwd=str(cwd),
                                   stdin=subprocess.PIPE, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        yield process
    finally:
        with contextlib.suppress(OSError):
            process.stdin.close()
        process.wait()


# Memory before a start ---------------------------------------------------------------------------
# An index run starts model servers in several places, some of them minutes after the memory was looked at. Every such start goes through `serving`, which takes
# the answer of the run's memory gate (`capability_index.Gate`) for exactly this start. While a run holds `every_start_needs_an_answer`, a start without one is refused.
FRESH_SECONDS = 5.0  # an answer whose reading is older than this is asked for again, whatever took the time: a file's digest, a lock, a wait


class NoRoom(HarnessError):
    """A model server was not started, because there is no room in memory for it now."""


class NoReading(NoRoom):
    """The same where it is not known whether there is room: the free memory, or what this model takes, could not be learned. That is no word on either being too little."""


class NotCleared(RuntimeError):
    """A model server was about to be started without the gate's answer for it. That is a fault in this code and no finding about the machine, so nothing may pass it over."""


class Go:
    """The gate's answer for one start of a server with `at_once` places of `context_tokens` each, by a reading that was made for it. It is good for one start.

    `look(at_once, context_tokens, reading)` reads the memory again and raises NoRoom. `ask(at_once, context_tokens, begun)` gives the answer for another start of the
    same run. `capped` is set where the gate allowed fewer than were asked for: how many that was, and the figures."""

    def __init__(self, at_once: int, context_tokens: int, look: Callable[[int, int, Any], None], ask: Optional[Callable[[int, int, bool], "Go"]] = None,
                 capped: Optional[Mapping[str, Any]] = None, read: bool = True) -> None:
        self.at_once, self.context_tokens, self.look, self.ask, self.capped = at_once, context_tokens, look, ask, capped
        self.until = time.monotonic() + FRESH_SECONDS if read else None

    def spend(self, at_once: int, context_tokens: int, reading: Any = None) -> None:
        """Called right before the start. `reading` is one that the caller made in this moment."""
        if (at_once, context_tokens) != (self.at_once, self.context_tokens):
            raise NotCleared("the memory was looked at for %d at once with %d tokens each, and a server for %d with %d was to be started" % (self.at_once, self.context_tokens, at_once, context_tokens))
        if reading is not None or self.until is None or time.monotonic() > self.until:
            self.look(at_once, context_tokens, reading)
        self.until = None

    def beside(self, model: Path) -> None:
        """Whether a second server may be started beside this one, on the processors. What it takes is not known, so it goes by the least: its model file."""
        self.look(0, 0, model)


_HELD: List[bool] = []


@contextlib.contextmanager
def every_start_needs_an_answer() -> Iterator[None]:
    """While an index run goes on. Not for one thread alone: one queue asks from several."""
    _HELD.append(True)
    try:
        yield
    finally:
        _HELD.pop()


def serving(request: Mapping[str, Any], port: int, places: int, env: Mapping[str, str], log: Path, cwd: Path, *, go: Optional[Go], command: Optional[List[str]] = None, reading: Any = None,
            last: Callable[[], None] = lambda: None) -> Any:
    """`leashed` for the model server of an index run or of anything that shares its lanes. `go` has to be given: None says that no gate watches this start.
    The parts of a split model are looked at right before, each where it lies. That and a new look at the memory can take long: `last` is called after them, with
    nothing between it and the start, and what it raises keeps the server from being started."""
    held = (request.get("model") or {}).get(split_model.FIELD)
    if held:
        check_parts(Path(request["model"]["path"]), held)
    if go is not None:
        go.spend(places, request["server"]["context_tokens"], reading)
    elif _HELD:
        raise NotCleared("a model server was to be started without a look at the memory")
    last()
    return leashed(command or server_command(request, port, places), env, log, cwd)


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _http_json(url: str, payload: Any = None, timeout: float = 10) -> Any:
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with _OPENER.open(request, timeout=timeout) as response:
        return json.loads(response.read(16 << 20))


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def server_command(request: Mapping[str, Any], port: int, slots: int = 1) -> List[str]:
    """`context_tokens` is per slot. llama-server takes the total. Named KV cache types, sampling on the card and a level of reasoning come last."""
    return _plain_command(request, port, slots) + kv_cache.arguments(request["server"]) + card_sampling.arguments(request["server"]) + (
        ["--reasoning-effort", request["server"][EFFORT]] if EFFORT in request["server"] else [])


def _plain_command(request: Mapping[str, Any], port: int, slots: int) -> List[str]:
    server = request["server"]
    return [server["binary"], "-m", request["model"]["path"], "--alias", request["model"]["label"],
            "--host", "127.0.0.1", "--port", str(port), "-c", str(server["context_tokens"] * slots), "-np", str(slots),
            "-ngl", str(server["gpu_layers"]), "--fit", "off", "--jinja", "--reasoning-format", "deepseek",
            "--no-cache-prompt", "--cache-ram", "0", "--no-ui", "--verbosity", "4"]


def _base_env(extra: Mapping[str, str]) -> Dict[str, str]:
    """A small fixed environment, so no LLAMA_ARG_*, proxy or credential leaks in."""
    keep = ("PATH", "LANG", "LC_ALL", "TMPDIR", "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "LD_LIBRARY_PATH")
    return {**{key: os.environ[key] for key in keep if key in os.environ}, **extra}


def usable_render(prompt: Any) -> bool:
    """Whether what a server gave for a prompt is one: text with something in it. Anything else is a failed rendering. It proves nothing, and it differs from nothing."""
    return isinstance(prompt, str) and bool(prompt.strip())


def _render(root: str, messages: Any, timeout: float = 10, **fields: Any) -> str:
    """The prompt that the server makes of these messages. ValueError where it gives none that is usable."""
    prompt = _http_json(root + "/apply-template", {"messages": messages, **fields}, timeout=timeout)["prompt"]
    if not usable_render(prompt):
        raise ValueError("the server rendered no prompt")
    return str(prompt)


def _alike(one: Optional[str], other: Optional[str]) -> Optional[bool]:
    """Whether two renderings are the same. None where either failed."""
    return None if one is None or other is None else one == other


def observe_server(base: str, request: Mapping[str, Any], log: Optional[Path], log_start: int = 0, production: bool = False) -> Dict[str, Any]:
    """What the server itself reports. Anything it does not report stays null.
    `production`: also whether a request as this lane's harnesses send it renders the prompt that was selected.

    Reads only this attempt's part of the log: an earlier attempt's GPU line proves nothing now.
    """
    seen: Dict[str, Any] = {"build": None, "served_model_sha256": None, "context_tokens_per_slot": None, "slots": None, "chat_template_sha256": None,
                            "gpu_layers_offloaded": None, "gpu_layers_total": None, "thinking_switch": None, "prompt_without_switch": None}
    root = base[:-3] if base.endswith("/v1") else base
    with contextlib.suppress(Exception):
        props = _http_json(root + "/props")
        seen["build"] = props.get("build_info")
        seen["slots"] = props.get("total_slots")
        seen["context_tokens_per_slot"] = (props.get("default_generation_settings") or {}).get("n_ctx")
        if isinstance(props.get("chat_template"), str):
            seen["chat_template_sha256"] = hashlib.sha256(props["chat_template"].encode()).hexdigest()
    with contextlib.suppress(Exception):
        served = [{"id": model["id"], "meta": model.get("meta")} for model in _http_json(root + "/v1/models")["data"]]
        if request.get("panel") == IFBENCH_PILOT and [m["id"] for m in served] != [request["model"]["label"]]:
            served = []
        seen["served_model_sha256"] = _digest(served) if served else None
    with contextlib.suppress(Exception):
        def rendered(**switch: Any) -> Optional[str]:
            """The prompt, or None where the server gave none after RENDER_TRIES."""
            for left in reversed(range(RENDER_TRIES)):
                try:
                    return _render(root, ONE_WORD, **switch)
                except (OSError, ValueError, KeyError, TypeError) as error:  # HTTP errors are among them. One that says "not like this" is final
                    if isinstance(error, urllib.error.HTTPError) and error.code < 500 and error.code != 429:
                        return None
                    if left:
                        time.sleep(1)
            return None
        off, on = (rendered(chat_template_kwargs={"enable_thinking": value}) for value in (False, True))
        seen["thinking_switch"] = None if _alike(off, on) is None else off != on
        # What this server makes of one short question when no switch is sent. It shows the prompt,
        # not what the model then does, and a server that cannot render it leaves this null.
        plain = rendered()
        seen["prompt_without_switch"] = None if None in (off, on, plain) else ("template_has_no_switch" if off == on else "same_as_on") if plain == on \
            else "same_as_off" if plain == off else "differs_from_both"
        if request.get(THINKING) == OFF or request["server"].get(LEVELS):
            seen[OFF_PROOF] = _has_an_off(rendered, on, off, request["server"].get(LEVELS) or [])
        if EFFORT in request["server"]:
            seen[EFFORT_CONFIRMED], seen[EFFORT_PROOF] = _took_the_level(rendered, on, request["server"][EFFORT], request["server"].get(LEVELS) or [],
                                                                         request["server"].get(EXPECTED), seen["chat_template_sha256"])
        elif EXPECTED in request["server"]:
            wanted = request["server"][EXPECTED]
            seen[FIXED_SHOWN] = None if on is None or off is None else (
                wanted["template_sha256"] == seen["chat_template_sha256"] and on == off and hashlib.sha256(on.encode()).hexdigest() == wanted["render_sha256"])
        if production and request["protocol"] == "reference_v1" and THINKING not in request and not {EFFORT, EXPECTED} & set(request["server"]):  # asked at the template's own default
            seen[NAMES] = _level_names(rendered, on)
        if production and request["protocol"] == "reference_v1":
            asks = generation_config(request)
            sent = rendered(**{name: asks[name] for name in ("temperature", "seed", "max_tokens")}, **asks["extra_body"])
            seen[PRODUCTION] = _alike(sent, off if request.get(THINKING) == OFF else on)
    if log is not None:
        logged = log.read_bytes()[log_start:]
        found = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", logged.decode("utf-8", errors="replace"))
        if found:
            seen["gpu_layers_offloaded"], seen["gpu_layers_total"] = map(int, found[-1])
        if kv_cache.FIELD in request["server"]:  # only where it was asked for: other reports keep their exact fields
            seen[kv_cache.FIELD] = kv_cache.read(logged)
    return seen


def expected_problem(value: Any, levels: Optional[Sequence[str]]) -> Optional[str]:
    """Why this is not what a model's entry can declare of its template, or None. A marker is for exactly one documented level, a fixed mode for none."""
    names = {"marker": {"marker", "template_sha256"}, "render_sha256": {"render_sha256", "template_sha256"}}.get("marker" if levels else "render_sha256", set())
    if not isinstance(value, dict) or set(value) != names or not all(isinstance(one, str) and one for one in value.values()) or levels and len(levels) != 1:
        return "it takes marker and template_sha256 for a model with one documented level, or render_sha256 and template_sha256 for one with a fixed mode"
    if not all(_SHA256.fullmatch(one) for name, one in value.items() if name != "marker"):
        return "its digests are 64 hexadecimal digits"
    return None


def prompts_are_checked(panel: Mapping[str, Any]) -> bool:
    """Whether a benchmark's saved replies hold the whole conversation that was sent: one plain question each. One that offers tools or goes on is not."""
    return panel["benchmark"] not in _OWN


def _saved_questions(work: Path, label: str, panel: Mapping[str, Any]) -> List[Tuple[Any, Mapping[str, Any]]]:
    """(the messages with the model's own as the last, what the harness saved of its answer) for every saved answer, of earlier attempts too."""
    if panel["harness"] == "evalscope":
        found = [(row["messages"], row["model_output"]) for path in _native_files(work, "predictions", label, panel["benchmark"]) for row in _jsonl(path)]
        return [one for one in found if one[1].get("choices")]
    log = inspect_log.latest_log(work)
    return [(sample["messages"], sample["output"]) for sample in inspect_log._finished(inspect_log._read(log))] if log else []


def _prompts_as_rendered(base: str, request: Mapping[str, Any], saved: Sequence[Tuple[Any, Mapping[str, Any]]], held: Dict[str, Tuple[bool, bool]]) -> Optional[Dict[str, int]]:
    """Of all saved answers: how many the server counted as many tokens for as it now renders and counts their question the selected way (`as_rendered`), and how
    many of the questions would have another number the other way (`told_apart`), thinking off for on, on for off, and every other documented level for a level.

    What the harness really sent decides that number, so this is of the benchmark's own requests. None without a saved answer. Nothing is asked of the model.
    `held` keeps what was found, so that each answer is looked at once, and stays known when the server is gone."""
    root, off = base[:-3], request.get(THINKING) == OFF
    level, documented = request["server"].get(EFFORT), request["server"].get(LEVELS) or []
    others = [{"enable_thinking": True, EFFORT: name} for name in documented if name != level] if level else [{"enable_thinking": off}]

    def tokens(messages: Any, **switch: Any) -> int:
        prompt = _render(root, messages, 20, chat_template_kwargs=switch)
        return len(_http_json(root + "/tokenize", {"content": prompt, "add_special": True, "parse_special": True}, timeout=20)["tokens"])

    names = [_digest([messages, output]) for messages, output in saved]
    with contextlib.suppress(OSError, ValueError, KeyError, TypeError):  # evidence for the report, never a reason to lose a run
        for name, (messages, output) in zip(names, saved):
            if name not in held:
                asked = [{"role": message["role"], "content": _split(message["content"])[0]} for message in messages[:-1]]
                mine = tokens(asked, enable_thinking=not off)
                held[name] = (mine == (output.get("usage") or {}).get("input_tokens"), bool(others) and all(tokens(asked, **other) != mine for other in others))
    known = [held[name] for name in names if name in held]
    return {"questions": len(known), "as_rendered": sum(same for same, _ in known), "told_apart": sum(apart for _, apart in known)} if known else None


def _took_the_level(rendered: Callable[..., Optional[str]], asked: Optional[str], level: str, documented: Sequence[str], expected: Optional[Mapping[str, str]] = None,
                    template: Optional[str] = None) -> Tuple[Optional[bool], Dict[str, Any]]:
    """Whether this server, as it was started, renders a question with the requested level of reasoning, and by what that is known.

    Only a prompt that was rendered is evidence. The prompt of a request that names no level has to be the one of a request that names this level, and another
    level that the maker documents has to render another prompt. A rendering that fails or is refused says nothing about the level, and neither does a name that
    nobody documents. With no other documented level there is nothing to tell this one from: that is no confirmation, and is null, unless the model's entry
    declares a `marker` of this very chat template, which then has to be in the prompt."""
    def at(name: str) -> Optional[str]:
        return rendered(chat_template_kwargs={"enable_thinking": True, EFFORT: name})

    mine = at(level)
    if mine is None or asked is None:
        return None, {"against": None, "because": "the_level_could_not_be_rendered"}
    if mine != asked:
        return False, {"against": None, "because": "the_server_renders_another_level_by_itself"}
    others = {name: at(name) for name in documented if name != level}
    if not others and expected:
        if expected["template_sha256"] != template:
            return False, {"against": None, "because": "the_file_has_another_chat_template_than_the_marker_is_of"}
        found = expected["marker"] in mine
        return found, {"against": None, "because": "the_declared_marker_is_in_the_prompt" if found else "the_declared_marker_is_not_in_the_prompt"}
    if not others:
        return None, {"against": None, "because": "no_other_level_is_documented"}
    against = next((name for name, prompt in others.items() if prompt is not None and prompt != mine), None)
    return True if against else None if None in others.values() else False, {"against": against, "because": "another_documented_level_renders_otherwise" if against else
                           "another_level_could_not_be_rendered" if None in others.values() else "every_documented_level_renders_alike"}


def _level_names(rendered: Callable[..., Optional[str]], on: Optional[str]) -> Optional[Dict[str, Any]]:
    """What a template makes of the usual names of a level, and which of them its default is rendered like. A fact about this template and one question: no level is chosen by it.

    `unknown_name` is what it makes of a name that no template has. Where it refuses that one, a name that it renders is one it knows, and the default is rendered like a name with the
    default's very prompt (`rendered_like`). Where that one renders the default, a usual name that does so too may be just as unknown, so only the names that render something
    else are known (`names`). Where that one gets a prompt of its own, the template takes any word, and nothing is known. Null where the default could not be rendered."""
    if on is None:
        return None
    prompts = {name: rendered(chat_template_kwargs={"enable_thinking": True, EFFORT: name}) for name in (*USUAL_LEVELS, NO_LEVEL)}
    control = prompts.pop(NO_LEVEL)
    unknown = "refused" if control is None else "the_default" if control == on else "a_prompt_of_its_own"
    return {"unknown_name": unknown, "rendered_like": [name for name, prompt in prompts.items() if prompt == on] if unknown == "refused" else [],
            "names": [] if control not in (None, on) else [name for name, prompt in prompts.items() if prompt is not None and (control is None or prompt != on)]}


def level_names_words(found: Optional[Mapping[str, Any]]) -> Optional[str]:
    """What `_level_names` found, for a reader. None where nothing was looked at."""
    if not found:
        return None
    if found["unknown_name"] == "a_prompt_of_its_own":
        return "The template renders a prompt of its own for any name of a level, also for one that does not exist, so it does not show which levels it has"
    if found["rendered_like"]:
        return "The template's default is rendered like %s: a request that names %s gets the same prompt, and a name that does not exist is refused" % (
            " and ".join("`%s`" % name for name in found["rendered_like"]), "it" if len(found["rendered_like"]) == 1 else "one of them")
    if not found["names"]:
        return "The template %s" % ("takes none of the usual names of a level" if found["unknown_name"] == "refused" else "renders one prompt whatever level is named")
    named = ", ".join("`%s`" % name for name in found["names"])
    return "The template has %s, and its default is rendered like none of these" % named if found["unknown_name"] == "refused" else \
        "The template renders another prompt than its default at %s. What its default is rendered like is not said, because a name that does not exist gets the default's prompt too" % named


def _has_an_off(rendered: Callable[..., Optional[str]], on: Optional[str], off: Optional[str], documented: Sequence[str]) -> Dict[str, Any]:
    """Whether this server's prompt without thinking is another one than every prompt with it: `apart`, `asks_at` and `because`.

    A template can ignore the switch, or turn off into one of its levels. Then there is no off, and `asks_at` is the level whose prompt it is, where that is one
    level. Every level that the maker documents has to be rendered, or nothing is shown. Where none is declared, the usual names are tried: one that renders the prompt
    of off is a level too, and one that the template does not know says nothing."""
    def told(apart: Optional[bool], because: str, level: Optional[str] = None) -> Dict[str, Any]:
        return {"apart": apart, "asks_at": level, "because": because}

    if on is None or off is None:
        return told(None, "the_prompt_with_or_without_thinking_could_not_be_rendered")
    if on == off and not documented:
        return told(False, "on_and_off_render_alike")
    prompts = {name: rendered(chat_template_kwargs={"enable_thinking": True, EFFORT: name}) for name in documented or USUAL_LEVELS}
    same = [name for name, prompt in prompts.items() if prompt == off]
    if same or on == off:
        return told(False, "off_renders_the_prompt_of_a_level" if same else "on_and_off_render_alike", same[0] if len(same) == 1 else None)
    if documented and None in prompts.values():
        return told(None, "a_documented_level_could_not_be_rendered")
    return told(True, "off_renders_another_prompt_than_every_level" if documented else "on_and_off_render_differently")


def no_off(level: Optional[str]) -> str:
    """Why a model is not asked without thinking: what its template does instead."""
    return "this model's template has no off: %s" % ("it asks at %s" % level if level else "its prompt is the same with thinking on and off")


def setting_shown(request: Mapping[str, Any], seen: Mapping[str, Any]) -> Optional[str]:
    """For the terminal, before the first question: how the model is asked to think, and by what the server showed it. None where the request says nothing of it."""
    server = request["server"]
    if server["mode"] != "managed" or request["protocol"] != "reference_v1":
        return None
    another, proof, levels = "the server's prompt is another one than", seen.get(EFFORT_PROOF) or {}, server.get(LEVELS) or []
    if request.get(THINKING) == OFF:  # `setting_problem` let it through, so it is shown
        asked, shown = "thinking off", "%s with thinking on%s" % (another, " and than at %s effort" % ", ".join(levels) if levels else "")
    elif EFFORT in server:
        asked = "thinking at %s effort" % server[EFFORT]
        shown = None if seen.get(EFFORT_CONFIRMED) is not True else "%s at %s effort" % (another, proof["against"]) if proof.get("against") else "the server's prompt has the words that its template shows at this level alone"
    elif EXPECTED in server:
        asked, shown = "its one fixed mode", "the server's prompt is the one of that mode" if seen.get(FIXED_SHOWN) is True else None
    else:
        asked, shown = "thinking on", "%s with thinking off" % another if seen["thinking_switch"] is True else None
    why = "" if shown else (proof.get("because") or ("on_and_off_render_alike" if seen["thinking_switch"] is False else "not_shown_by_the_server")).replace("_", " ")
    if shown and seen.get(PRODUCTION) is not True:
        shown, why = None, "the benchmark's own requests %s" % ("render another prompt" if seen.get(PRODUCTION) is False else "were not rendered")
    names = level_names_words(seen.get(NAMES))
    return ("asked with %s. Shown before the first question: %s" % (asked, shown) if shown else "asked with %s. NOT SHOWN before the first question: %s" % (asked, why)) + (". %s" % names if names else "")


def longest_conversation(base: str, request: Mapping[str, Any], panel: Mapping[str, Any], rows: List[Mapping[str, Any]], renders: bool) -> Optional[int]:
    """Tokens of the longest conversation, as llama-server itself renders and counts it. Null if the server cannot say.

    Asks about the ten that are longest with o200k_base. Another tokenizer needs more tokens, but for all of them alike.
    A server that `renders` one short question and then refuses a conversation has a chat template that cannot take it.
    """
    switch, longest, refused = {key: value for key, value in generation_config(request)["extra_body"].items() if key == "chat_template_kwargs"}, 0, False
    ranked = sorted(zip(panel["prompt_tokens"], range(len(rows))), reverse=True)[:10]
    with contextlib.suppress(Exception):
        for row in (rows[place] for _, place in ranked):
            try:
                prompt = _http_json(base[:-3] + "/apply-template", {"messages": json.loads(row["prompt"]), **switch}, timeout=60)["prompt"]
            except urllib.error.HTTPError as error:
                refused = renders and error.code in (400, 500)
                raise
            longest = max(longest, len(_http_json(base[:-3] + "/tokenize", {"content": prompt, "add_special": True, "parse_special": True}, timeout=60)["tokens"]))
        return longest
    if refused:
        raise HarnessError(mrcr.template_problem(panel))
    return None


def _replaced(before: Mapping[str, Any], after: Mapping[str, Any]) -> bool:
    """A field the server did not report the second time is unknown, not different."""
    return any(after.get(key) is not None and before.get(key) != after[key] for key in _SERVER_IDENTITY)


def server_change(seen: Mapping[str, Any], attempts: List[Mapping[str, Any]], carried: int) -> Optional[str]:
    """Why replies from this server must not join the carried ones.

    Only attempts that began asking count. One refused before that left no replies.
    """
    earlier = [attempt["server"] for attempt in attempts if attempt.get("asked")]
    if not earlier:
        return "saved replies have no record of the server that wrote them; start a new folder" if carried else None
    if not seen["build"] or not seen["chat_template_sha256"] or not seen["served_model_sha256"]:
        return "this server does not identify itself, so an interrupted run cannot be resumed; start a new folder"
    for attempt in attempts:
        if attempt.get("asked") and attempt.get("server_after") and _replaced(attempt["server"], attempt["server_after"]):
            return "an earlier attempt's server was replaced while it ran, so its replies are mixed; start a new folder"
    changed = sorted({key for server in earlier for key in _SERVER_IDENTITY if server.get(key) != seen[key]})
    if changed:
        return "the server changed since the earlier attempt (%s); start a new folder" % ", ".join(changed)
    return kv_cache.change(seen, earlier)


def setting_problem(request: Mapping[str, Any], seen: Mapping[str, Any], slots: int = 1) -> Optional[str]:
    """Refuse a managed server whose reported settings are not the requested ones."""
    server = request["server"]
    if server["mode"] != "managed":
        return None
    if seen["context_tokens_per_slot"] != server["context_tokens"] or seen["slots"] != slots:
        return "the server did not confirm the requested context size and slots"
    if not seen["chat_template_sha256"]:
        return "the server did not report the model's chat template"
    if server["gpu_layers"] > 0 and not seen["gpu_layers_offloaded"]:
        return "the server did not confirm that any layer runs on the GPU"
    if server["gpu_layers"] > 0 and seen["gpu_layers_offloaded"] < min(server["gpu_layers"], seen["gpu_layers_total"]):
        return "the server put fewer layers on the GPU than requested"
    if EFFORT in server and seen.get(EFFORT_CONFIRMED) is not True and (seen.get(EFFORT_PROOF) or {}).get("because") != "no_other_level_is_documented":
        return "the server did not show that the model's chat template takes the reasoning effort %s (%s)" % (
            server[EFFORT], (seen.get(EFFORT_PROOF) or {}).get("because", "it rendered no prompt").replace("_", " "))
    if request.get(THINKING) == OFF:
        proof = seen.get(OFF_PROOF) or {"apart": None, "asks_at": None, "because": "it rendered no prompt"}
        if proof["apart"] is not True:
            return no_off(proof["asks_at"]) if proof["apart"] is False else "the server did not show that this model's template has an off (%s)" % proof["because"].replace("_", " ")
    return kv_cache.problem(server, seen) if kv_cache.FIELD in server else None


# Harness ------------------------------------------------------------------------------

def sampler(request: Mapping[str, Any]) -> Dict[str, Any]:
    """Every sampler setting this run asks for, with the unused ones named and switched off."""
    fixed = PROTOCOLS[request["protocol"]]["sampler"]
    return dict(fixed) if fixed else {**NEUTRAL, **OPEN, **request["sampler"]["settings"]}


def thinking_switch(request: Mapping[str, Any]) -> Optional[bool]:
    """The switch that goes with each request: the protocol's, or off where the request (or a run's identity) says so."""
    return False if request.get(THINKING) == OFF else PROTOCOLS[request["protocol"]]["thinking"]


def generation_config(request: Mapping[str, Any]) -> Dict[str, Any]:
    limits, chosen = request["limits"], sampler(request)
    greedy, temperature = chosen["temperature"] == 0, chosen.pop("temperature")
    switch = thinking_switch(request)
    return {"temperature": temperature, "seed": request.get("seed", SEED), "max_tokens": limits["output_tokens_per_item"],
            "timeout": limits["request_timeout_seconds"],
            # Without a switch there is no chat_template_kwargs either: an empty one is still a field the server reads.
            "extra_body": {**({} if switch is None else {"chat_template_kwargs": {"enable_thinking": switch}}), **chosen,
                           **({"cache_prompt": request["prompt_cache"]} if "prompt_cache" in request else {}),
                           # vLLM's name for the same setting. llama-server ignores it.
                           "repetition_penalty": chosen["repeat_penalty"],
                           # A file can also replace the sampler order. Without temperature in it,
                           # "temperature 0" would still draw at random.
                           "samplers": ["temperature"] if greedy else SAMPLER_ORDER}}


def harness_command(home: Path, request: Mapping[str, Any], panel: Mapping[str, Any], base: str,
                    dataset: Path, work: Path, *, reuse: bool = False, rescore: bool = False, generate: Optional[Mapping[str, str]] = None) -> List[str]:
    """The harness's own command line. Only public options; nothing is patched. `generate` is for the regrade of a tau2 run that passed an option of its own."""
    name = request["server"].get("model_name") or request["model"]["label"]
    if panel["harness"] == "inspect":
        if panel["benchmark"] in _OWN:
            return _OWN[panel["benchmark"]].command(home / "venv/bin/python", panel, name, generation_config(request), work, **({"generate": generate} if generate else {}))
        return inspect_log.command(home / "venv/bin/python", panel, name, generation_config(request), work, request.get("concurrency", 1))
    if panel["benchmark"] == automation.BENCHMARK:  # EvalScope too, but its tasks come from the benchmark's package and not from a file
        return automation.command(home / "venv/bin/python", panel, name, request["model"]["label"], generation_config(request), base, work, reuse)
    command = [str(home / "venv/bin/python"), "-I", "-m", "evalscope.cli.cli", "eval",
               "--model", name, "--model-id", request["model"]["label"], "--eval-type", "openai_api",
               "--api-url", base, "--api-key", "none", "--datasets", panel["benchmark"],
               "--dataset-args", json.dumps({panel["benchmark"]: lcb.dataset_args(dataset) if lcb.applies(panel) else {"local_path": str(dataset)}}),
               "--eval-batch-size", str(request.get("concurrency", 1)), "--generation-config", json.dumps(generation_config(request)),
               "--work-dir", str(work), "--no-timestamp"]
    if reuse:
        command += ["--use-cache", str(work)]
    if rescore:
        command += ["--rerun-review"]
    return command


def _asked_before(work: Path, saved: int) -> bool:
    """EvalScope saves its settings just before the first question, and never goes on in a folder without them.

    An attempt that ended earlier asked nothing, so there is nothing to go on with. Replies without settings are left to EvalScope to refuse.
    """
    return saved > 0 or (work / "configs/task_config.yaml").is_file()


def harness_env(home: Path, scratch: Path, extra: Mapping[str, str] = {}) -> Dict[str, str]:
    """Offline: the only reachable host is the loopback server."""
    dead = "http://127.0.0.1:9"
    return _base_env({
        **extra,
        "HOME": str(scratch), "NLTK_DATA": str(home / "nltk_data"), "TIKTOKEN_CACHE_DIR": str(home / "tiktoken"), "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
        "DO_NOT_TRACK": "1", "HTTP_PROXY": dead, "HTTPS_PROXY": dead, "ALL_PROXY": dead,
        "http_proxy": dead, "https_proxy": dead, "all_proxy": dead,
        "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost",
        "PYTHONDONTWRITEBYTECODE": "1", "NO_COLOR": "1"})


def _inspect_env(home: Path, panel: Mapping[str, Any], base: str, folder: Path, silent_seconds: int = LIMITS["request_timeout_seconds"][1]) -> Dict[str, str]:
    """`silent_seconds` is for a run: how long the server may send nothing. A regrade asks no model, so nothing is waited for."""
    own = _OWN.get(panel["benchmark"])
    return {**inspect_log.environment(base, home, silent_seconds), **(own.environment(home, folder, panel["benchmark"]) if own is bfcl else {}),
            **(tau2.environment(base, folder) if own is tau2 else {}),
            **(gpqa.environment(home, folder, panel) if panel["benchmark"] == gpqa.BENCHMARK else {})}


def _log_of(panel: Mapping[str, Any]) -> Any:
    """Who reads this panel's Inspect log. tau2 keeps Inspect's own compressed format, as one of its logs holds gigabytes as JSON."""
    return tau2 if panel["benchmark"] in tau2.BENCHMARKS else inspect_log


def _jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    if path.is_file():
        # Not splitlines(): replies may contain U+2028 and similar characters unescaped.
        for line in path.read_bytes().decode("utf-8", errors="replace").split("\n"):
            with contextlib.suppress(ValueError):  # an interrupted write leaves a partial last line
                row = json.loads(line)
                if isinstance(row, dict):
                    rows.append(row)
    return rows


def _native_files(work: Path, kind: str, label: str, benchmark: str) -> List[Path]:
    return sorted((work / kind / label).glob(benchmark + "_*.jsonl"))


def _places(panel: Mapping[str, Any], rows: List[Mapping[str, Any]]) -> Dict[Tuple[str, int], int]:
    """(log file, index in it) to panel position. EvalScope numbers items separately in each subset."""
    field, seen, places = _ROW_SUBSET.get(panel["benchmark"]), {}, {}
    for position, row in enumerate(rows):
        subset = row[field] if field else lcb.SUBSET if lcb.applies(panel) else "default"
        places["%s_%s.jsonl" % (panel["benchmark"], subset), seen.setdefault(subset, 0)] = position
        seen[subset] += 1
    return places


def _split(content: Any) -> Tuple[str, str]:
    if isinstance(content, str):
        return content, ""
    text = "".join(part.get("text") or "" for part in content if part.get("type") == "text")
    return text, "".join(part.get("reasoning") or "" for part in content if part.get("type") == "reasoning")


def _reply(prediction: Mapping[str, Any]) -> Tuple[str, str]:
    """(answer text, reasoning text) exactly as the harness stored them."""
    return _split(prediction["model_output"]["choices"][0]["message"]["content"])


def _answer_key(row: Mapping[str, Any]) -> Optional[str]:
    """Which instructions IFBench checks, and with which values. EvalScope may add every other instruction's names, without a value.

    Null if it is not shaped like one. As text, or true would pass as 1. A whole number may come back as 3.0.
    """
    names, values = row.get("instruction_id_list"), row.get("kwargs")
    if not isinstance(names, list) or not isinstance(values, list) or len(names) != len(values) or not all(isinstance(one, dict) for one in values):
        return None

    def plain(value: Any) -> Any:
        if isinstance(value, list):
            return [plain(part) for part in value]
        return int(value) if isinstance(value, float) and value.is_integer() else value
    return _digest([names, [{name: plain(value) for name, value in one.items() if value is not None} for one in values]])


def _binding_problem(benchmark: str, row: Mapping[str, Any], asked: Any, recorded: Any) -> bool:
    """True unless a log row names the pinned item and carries its exact question, and for IFBench its answer key: EvalScope regrades with the saved one."""
    question = asked[0].get("content") if isinstance(asked, list) and asked and isinstance(asked[0], dict) else None
    key = _ROW_ID[benchmark]
    if not isinstance(recorded, dict) or recorded.get(key) != row[key] or question is None:
        return True
    if benchmark == "super_gpqa":  # the harness puts its own instruction above the question and the choices
        choices = "\n".join("%s) %s" % (chr(65 + n), option) for n, option in enumerate(row["options"]))
        return not _split(question)[0].endswith("\n\n%s\n\n%s" % (row["question"], choices))
    if benchmark == "openai_mrcr":  # a whole conversation, with the model's reply after it
        wanted = [(message["role"], message["content"]) for message in json.loads(row["prompt"])]
        return len(asked) != len(wanted) + 1 or [(message.get("role"), _split(message.get("content") or "")[0]) for message in asked[:-1]] != wanted
    if benchmark == documents.BENCHMARK:
        return not documents.asked_whole(row, _split(question)[0])
    if any(name in one for one in (row, recorded) for name in ("instruction_id_list", "kwargs")):  # else neither has a key
        if _answer_key(recorded) is None or _answer_key(recorded) != _answer_key(row):
            return True
    return recorded.get("prompt", row["prompt"]) != row["prompt"] or _split(question)[0] != row["prompt"]


def cut_off(stop: Any, output_tokens: Any, token_cap: int) -> bool:
    """Whether a reply ran into its limit. The server's finish reason decides when it gives one.

    A reply that ended by itself at exactly the limit is whole. With any other or no reason,
    reaching the limit counts as cut off. A reply longer than the limit is marked too.
    """
    tokens = output_tokens or 0
    return stop == "max_tokens" or tokens > token_cap or (tokens == token_cap and stop != "stop")


def _item(item_id: Any, content: Any, stop: Any, input_tokens: Any, output_tokens: Any, seconds: Any, error: Any,
          scores: Optional[Mapping[str, Any]], metrics: Tuple[str, ...], token_cap: int) -> Dict[str, Any]:
    """One outcome, the same for every harness. Holds no question or reply text.

    A harness may store a server error as if it were a reply, with another stop reason and
    no token count. A reply longer than its cap means the cap was ignored. Neither counts.
    """
    answer, reasoning = _split(content)
    real = not error and stop in _ANSWERED and type(output_tokens) is int and 0 < output_tokens <= token_cap
    graded = real and scores is not None and all(
        scores.get(name) in (0.0, 1.0) or (name in _CONTINUOUS and type(scores.get(name)) is float and 0 < scores[name] < 1) for name in metrics)
    return {"item_id": item_id, "status": "graded" if graded else "ungraded", "model_reply": real,
            "scores": {name: scores[name] for name in metrics} if graded else None, "finish_reason": stop,
            "hit_token_cap": cut_off(stop, output_tokens, token_cap),
            "input_tokens": input_tokens, "output_tokens": output_tokens, "seconds": seconds,
            "empty_answer": not answer.strip(), "reasoning_characters": len(reasoning),
            "inline_think_tag": "<think>" in answer or "</think>" in answer,
            "reply_sha256": hashlib.sha256(answer.encode()).hexdigest()}


def ingest(work: Path, label: str, panel: Mapping[str, Any], rows: List[Mapping[str, Any]],
           token_cap: int) -> List[Dict[str, Any]]:
    """One row per scheduled item, in panel order."""
    metrics = METRICS[panel["benchmark"]]
    if panel["harness"] == "evalscope":
        return _ingest_evalscope(work, label, panel, rows, token_cap, metrics)
    try:
        if panel["benchmark"] in _OWN:
            return _OWN[panel["benchmark"]].ingest(work, panel, token_cap)
        found = inspect_log.entries(inspect_log.latest_log(work), panel)
    except ValueError as error:
        raise HarnessError(str(error)) from None
    items = []
    for index, item_id in enumerate(panel["item_ids"]):
        logged = found.get(index, [])
        if len(logged) != 1:
            items.append({"item_id": item_id, "status": "duplicated" if logged else "missing", "scores": None})
            continue
        entry = logged[0]
        item = _item(item_id, entry["content"], entry["stop"], entry["input_tokens"], entry["output_tokens"], entry["seconds"],
                     entry["error"], entry["scores"], metrics, token_cap)
        items.append({**item, "stratum": panel["strata"][index], "grading_note": entry["grading_note"]})
    return items


def progress(work: Path, label: str, panel: Mapping[str, Any]) -> Tuple[int, int]:
    """(answered items, output tokens) saved so far."""
    if panel["harness"] == "inspect":
        return _OWN.get(panel["benchmark"], inspect_log).progress(work)
    rows = [row for path in _native_files(work, "predictions", label, panel["benchmark"]) for row in _jsonl(path)]
    return len(rows), sum(((row.get("model_output") or {}).get("usage") or {}).get("output_tokens") or 0 for row in rows)


def native_logs(work: Path, label: str, panel: Mapping[str, Any]) -> List[Path]:
    if panel["harness"] == "inspect":
        latest = _log_of(panel).latest_log(work)
        return [latest] if latest else []
    return [path for kind in ("predictions", "reviews") for path in _native_files(work, kind, label, panel["benchmark"])]


def _ingest_evalscope(work: Path, label: str, panel: Mapping[str, Any], rows: List[Mapping[str, Any]],
                      token_cap: int, metrics: Tuple[str, ...]) -> List[Dict[str, Any]]:
    """EvalScope saves each reply at once but publishes grades only when its pass ends,
    so after an interruption saved replies count as "ungraded". Resuming keeps the
    replies and lets the harness grade them.

    Log position alone proves nothing. Every prediction and every review must carry
    the pinned item's id and question, and a review must grade the saved reply.
    """
    benchmark, places, coded = panel["benchmark"], _places(panel, rows), lcb.applies(panel)
    logged: Dict[str, Dict[int, List[Dict[str, Any]]]] = {"predictions": {}, "reviews": {}}
    for kind, found_rows in logged.items():
        for path in _native_files(work, kind, label, benchmark):
            for row in _jsonl(path):
                if (path.name, row.get("index")) not in places:
                    raise HarnessError("the harness recorded items that were never scheduled")
                found_rows.setdefault(places[path.name, row["index"]], []).append(row)
    predictions, reviews = logged["predictions"], logged["reviews"]
    for index, found in predictions.items():
        for entry in found:
            if lcb.binding_problem(panel, index, entry.get("messages")) if coded else _binding_problem(benchmark, rows[index], entry.get("messages"), entry.get("metadata")):
                raise HarnessError("saved reply %d does not belong to pinned item %s" % (index, panel["item_ids"][index]))
    for index, found in reviews.items():
        for entry in found:
            if lcb.binding_problem(panel, index, entry.get("messages")) if coded else _binding_problem(benchmark, rows[index], entry.get("messages"), (entry.get("sample_score") or {}).get("sample_metadata")):
                raise HarnessError("saved grade %d does not belong to pinned item %s" % (index, panel["item_ids"][index]))
    items = []
    for index, item_id in enumerate(panel["item_ids"]):
        item: Dict[str, Any] = {"item_id": item_id, "status": "missing", "scores": None, **(lcb.labels(panel, index) if coded else {})}
        found, graded_rows = predictions.get(index, []), reviews.get(index, [])
        if len(found) > 1 or len(graded_rows) > 1:
            item["status"] = "duplicated"
        elif found:
            output = found[0]["model_output"]
            if not output.get("choices"):
                item["status"] = "ungraded"
                items.append(item)
                continue
            answer = _reply(found[0])[0]
            usage, choice = output.get("usage") or {}, output["choices"][0]
            review = graded_rows[0] if graded_rows else {}
            score = (review.get("sample_score") or {}).get("score") or {}
            if review and _split(review["messages"][-1].get("content") or "")[0] != answer:
                raise HarnessError("the saved grade for item %s is for a different reply" % item_id)
            item = _item(item_id, choice["message"]["content"], choice.get("stop_reason"), usage.get("input_tokens"),
                         usage.get("output_tokens"), output.get("time"), output.get("error"),
                         score.get("value") if score.get("status") == "success" else None, metrics, token_cap)
            if benchmark == documents.BENCHMARK:
                item.update(documents.notes(usage, score))
            if coded:
                item.update({**lcb.labels(panel, index), **(lcb.notes(score) if review else {})})
            if "strata" in panel:
                item["stratum"] = panel["strata"][index]
        items.append(item)
    return items


def _kind_without_a_grade(item: Mapping[str, Any]) -> str:
    """Why a scheduled item has no grade, by name. A benchmark's own reader may have named it already."""
    if item["status"] == "missing":
        return "no_reply_saved"
    if item.get("no_outcome"):
        return str(item["no_outcome"])
    if not item.get("model_reply"):
        return "no_usable_reply"
    return str(item.get("sandbox_problem") or "reply_not_graded")  # LiveCodeBench: why the problem's own sandbox gave no grade


def _half_interval(items: List[Mapping[str, Any]], metrics: Tuple[str, ...]) -> Optional[float]:
    """Half the width of the narrowest 95% interval among the pass-or-fail scores, with every item without a grade counted as not right."""
    graded = [item for item in items if item["status"] == "graded"]
    halves = []
    for name in metrics:
        if name not in _NON_BINARY and graded:
            low, high = wilson_score_interval(int(sum(item["scores"][name] for item in graded)), len(items), 0.95)
            halves.append((high - low) / 2)
    return min(halves) if halves else None


def without_a_grade(items: List[Mapping[str, Any]], metrics: Tuple[str, ...]) -> Optional[Dict[str, Any]]:
    """The scheduled items that have no grade, and whether a score can stand beside them. None if every item has one.

    Such an item counts as not right, as a reply that was cut off before its answer does, and the run keeps its score, while there are
    at most as many as `limit` says. More than that and the run has no score: nothing was measured, which is no 0%.
    An item that was recorded twice is another matter and is not counted here: it leaves the run without a score, because a question
    that is graded twice is a wrong count. SciCode's score is of steps inside problems, added up by its own module over whole
    panels, so there every problem still needs its grade.
    """
    lost = [item for item in items if item["status"] in ("ungraded", "missing")]
    if not lost:
        return None
    half = _half_interval(items, metrics)
    most = 0 if scicode.STEPS in metrics else max(1, int(MOST_WITHOUT_A_GRADE * len(items)))
    if half is not None:
        most = min(most, int(half * len(items) + 1e-9))
    stands = len(lost) <= most and len(lost) < len(items) and not any(item["status"] == "duplicated" for item in items)
    return {"items": len(lost), "share": len(lost) / len(items), "kinds": dict(sorted(Counter(map(_kind_without_a_grade, lost)).items())),
            "counted_as_not_right": stands, "limit": {"items": most, "share": MOST_WITHOUT_A_GRADE, "half_interval": half},
            "scores_if_all_were_right": None}


def summarize(items: List[Mapping[str, Any]], metrics: Tuple[str, ...]) -> Dict[str, Any]:
    """Counts over every scheduled item. A score needs a grade for every item, or for all but the few that `without_a_grade` allows."""
    counts = {status: sum(item["status"] == status for item in items)
              for status in ("graded", "ungraded", "missing", "duplicated")}
    answered = [item for item in items if "output_tokens" in item]
    result: Dict[str, Any] = {
        "scheduled": len(items), **counts,
        "hit_token_cap": sum(item["hit_token_cap"] for item in answered),
        "empty_answers": sum(item["empty_answer"] for item in answered),
        "items_with_reasoning": sum(item["reasoning_characters"] > 0 or item["inline_think_tag"] for item in answered),
        "input_tokens": sum(item["input_tokens"] or 0 for item in answered),
        "output_tokens": sum(item["output_tokens"] or 0 for item in answered),
        "generation_seconds": round(sum(item["seconds"] or 0 for item in answered), 3), "scores": None}
    if bfcl.owns(items):
        result.update(bfcl.summary(items))
    if lcb.owns(items):
        result.update(lcb.summary(items))
    if tau2.owns(items):
        result.update(tau2.summary(items))
    if automation.owns(items):
        result.update(automation.summary(items))
    if any("steps" in item for item in items):
        result.update(scicode.totals(items))
    lost = without_a_grade(items, metrics)
    if lost:  # only then, so that a report whose every item has a grade keeps its exact fields
        result["without_a_grade"] = lost
    if counts["graded"] == len(items) or (lost and lost["counted_as_not_right"]):
        graded = [item for item in items if item["status"] == "graded"]
        result["scores"] = {}
        for name in metrics:
            if name == scicode.STEPS:
                result["scores"][name] = scicode.rate(items)
                continue
            if name in _CONTINUOUS:
                result["scores"][name] = {"mean": math.fsum(item["scores"][name] for item in graded) / len(items)}
                continue
            passed = int(sum(item["scores"][name] for item in graded))
            low, high = wilson_score_interval(passed, len(items), 0.95)
            result["scores"][name] = {"passed": passed, "rate": passed / len(items), "wilson_95": [low, high]}
        if scicode.STEPS in metrics:
            scicode.check(result["scores"], items)
        if lost:  # the upper bound: what the scores would be if every item without a grade had been right
            more = lost["items"]
            lost["scores_if_all_were_right"] = {
                name: {"mean": score["mean"] + more / len(items)} if name in _CONTINUOUS else {"passed": score["passed"] + more, "rate": (score["passed"] + more) / len(items)}
                for name, score in result["scores"].items()}
    return result


def _kinds_in_words(kinds: Mapping[str, int]) -> str:
    return ", ".join("%d %s" % (count, _KINDS.get(kind) or "that the benchmark's reader calls %s" % kind) for kind, count in kinds.items())


def caveats(summary: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """What a reader has to know beside a score that stands: a name for programs, the count, and a sentence. From the summary alone.

    A caveat never takes a score away. What does is said by `no_score`.
    """
    found, lost, scores = [], summary.get("without_a_grade"), summary.get("scores")
    if lost and scores:
        moved = "; ".join("%s would be %.1f%% in place of %.1f%%" % (
            name, 100 * bound.get("rate", bound.get("mean")), 100 * scores[name].get("rate", scores[name].get("mean"))) for name, bound in lost["scores_if_all_were_right"].items())
        found.append({"caveat": "items_without_a_grade", "items": lost["items"], "of": summary["scheduled"],
                      "words": "%d of %d items have no grade and count as not right (%s). With all of them right, %s" % (
                          lost["items"], summary["scheduled"], _kinds_in_words(lost["kinds"]), moved)})
    return found + (automation.caveats(summary) if scores else [])


def no_score(summary: Mapping[str, Any], reason: str) -> Dict[str, str]:
    """Why a run that asked everything has no score, by name and in a sentence."""
    lost = summary.get("without_a_grade") or {"items": 0, "kinds": {}, "limit": {"items": 0}}
    if reason == RECORDED_TWICE:
        return {"reason": reason, "words": "%d of %d items were recorded twice, and a question that is graded twice is a wrong count" % (summary["duplicated"], summary["scheduled"])}
    most = lost["limit"]["items"]
    return {"reason": reason, "words": "%d of %d items have no grade (%s), and %s. Nothing was scored: this is not a score of 0%%" % (
        lost["items"], summary["scheduled"], _kinds_in_words(lost["kinds"]),
        "a score can stand beside at most %d here" % most if most else "this score needs a grade for every item")}


def reasoning_verdict(seen: Mapping[str, Any], summary: Mapping[str, Any]) -> str:
    """State only what the replies and the template showed, whatever was requested.

    A template that reacts to the switch proves the switch exists, not that the model
    obeyed it, so nothing is said until every scheduled item has a reply.
    """
    if summary["items_with_reasoning"]:
        return "thinking_observed"
    if summary["missing"] or summary["duplicated"] or not (seen or {}).get("chat_template_sha256") \
            or seen["thinking_switch"] is None:
        return "unknown"
    return "none_observed_switch_present" if seen["thinking_switch"] else "none_observed_no_switch"


# Run -----------------------------------------------------------------------------------

class _Stop:
    """Turns Ctrl-C and SIGTERM into an orderly stop.

    One can be entered inside another, as a reply limit's run is inside the whole run. A stop that either has heard counts for both.
    Only the main thread hears signals. A benchmark that runs in another thread (public_harness_queue.py) has the main thread's own one.
    """

    heard = 0  # how many such signals any of them took in this process, for a caller that has to know after the run has ended

    def __enter__(self) -> "_Stop":
        outer = getattr(signal.getsignal(signal.SIGTERM), "__self__", None)
        self._outer: Optional[_Stop] = outer if isinstance(outer, _Stop) else None
        self._old: Dict[Any, Any] = {}
        if self._outer and threading.current_thread() is not threading.main_thread():
            return self._outer
        self.reason: Optional[str] = self._outer.reason if self._outer else None
        self.at: Optional[float] = self._outer.at if self._outer else None  # when the first SIGTERM came: a shutdown sends one to every process, and Ctrl-C reaches Runner alone
        self._old = {s: signal.signal(s, self._set) for s in (signal.SIGINT, signal.SIGTERM)}
        return self

    def _set(self, number: int, _frame: Any) -> None:
        _Stop.heard += 1
        self._stopped(time.time() if number == signal.SIGTERM else None)

    def _stopped(self, at: Optional[float]) -> None:
        self.reason, self.at = "interrupted", self.at or at
        if self._outer:
            self._outer._stopped(at)

    def __exit__(self, *_args: Any) -> None:
        for number, handler in self._old.items():
            signal.signal(number, handler)


def _over_limit(request: Mapping[str, Any], wall: float, tokens: int) -> Optional[str]:
    """`request` is the request, or anything else that holds the `limits` to keep."""
    if wall > request["limits"]["wall_seconds"]:
        return "wall_time_limit"
    if tokens > request["limits"]["total_output_tokens"]:
        return "output_token_limit"
    return None


def _wait_ready(url: str, process: Any, stop: _Stop, deadline: float, tick: Callable[[], None]) -> None:
    while True:
        tick()
        if stop.reason:
            raise HarnessError("interrupted while the server was starting")
        if process is not None and process.poll() is not None:
            raise HarnessError("the server exited while loading the model; see private/server.log")
        with contextlib.suppress(Exception):
            _http_json(url, timeout=2)
            return
        if time.monotonic() > deadline:
            raise HarnessError("the server was not ready in time")
        time.sleep(0.5)


def _identity(request: Mapping[str, Any], panel: Mapping[str, Any], harness: Mapping[str, Any], port: Optional[int], second: Optional[int] = None,
              rung: Optional[Mapping[str, Any]] = None, one_queue: bool = False) -> Dict[str, Any]:
    """`rung` is for one rung of a run with escalating reply limits: the escalation it belongs to and the items it asks.
    `one_queue` is for a benchmark that shared its server with others."""
    server = {key: value for key, value in request["server"].items() if key not in ("binary", "model_name")}
    engine: List[str] = []
    if server["mode"] == _VLLM:
        from infergrade import managed_vllm, public_harness_vllm
        server["image_digest"], engine = managed_vllm.load_pin()["digest"], [managed_vllm.__file__, public_harness_vllm.__file__]
    if "model_name" in request["server"]:  # often a local path, so only its digest is kept
        server["model_name_sha256"] = hashlib.sha256(request["server"]["model_name"].encode()).hexdigest()
    if "binary" in request["server"]:
        server["beside_binary_sha256"] = _libraries_digest(Path(request["server"]["binary"]))
    model = {key: value for key, value in request["model"].items() if key not in ("path", "folder")}
    adapter = (documents if panel["benchmark"] == documents.BENCHMARK else mrcr if mrcr.applies(panel) else lcb if lcb.applies(panel)
               else gpqa if panel["benchmark"] == gpqa.BENCHMARK else _OWN.get(panel["benchmark"]))
    shares: Dict[str, Any] = {}
    if one_queue:  # only there, so that every other run keeps its exact fields
        from infergrade import public_harness_queue as queue  # here, because it builds on this module
        engine, shares = [*engine, queue.__file__], {queue.FIELD: True}
    cache = [kv_cache.__file__] if kv_cache.FIELD in request["server"] else []  # the code that reads the cache is part of a run that names its types
    cache += [card_sampling.__file__] if card_sampling.asked(request) else []
    cache += [split_model.__file__] if split_model.FIELD in model else []
    code = [__file__, inspect_log.__file__, *([adapter.__file__] if adapter else []), *([sandbox.__file__] if lcb.applies(panel) else [])]
    steps: Dict[str, Any] = {}
    if ESCALATION in request or rung:  # only there, so that every other run keeps its exact fields
        from infergrade import public_harness_escalate as escalate  # here, because it builds on this module
        code.append(escalate.__file__)
        steps = {**({ESCALATION: escalate.named(request, panel)} if ESCALATION in request else {}), **({"rung": dict(rung)} if rung else {})}
    return {"request_version": REQUEST_VERSION, "protocol": request["protocol"], "sampler": request.get("sampler"), **({THINKING: OFF} if request.get(THINKING) == OFF else {}), **documents.load_of(request), **lcb.where(request), "generation": generation_config(request),
            "limits": request["limits"], "model": model, "server": server, "port": port, "harness": dict(harness),
            **({"customer": tau2.identity(request, second)} if second else {}), **steps, **shares,
            "panel_id": panel["panel_id"], "panel_sha256": _digest(panel),
            # The digest says which code exactly. The scoring version is kept by hand and says whether results may be pooled.
            "runner": {"version": __version__, "lane_sha256": _digest([_sha256_file(Path(name)) for name in [*code, *cache, *engine]]),
                       "scoring_version": scoring.version(panel["benchmark"])}}


def _libraries_digest(binary: Path) -> str:
    """Digest of the shared libraries next to the server. Libraries elsewhere are not covered."""
    folder = binary.resolve().parent
    names = sorted(path.name for path in folder.glob("*") if re.search(r"\.(dylib|metallib|so(\.[\d.]+)?)$", path.name)) \
        if folder.is_dir() else []
    return _digest([[name, _sha256_file(folder / name)] for name in names])


def _server_evidence(log: Path, start: int = 0, end: Optional[int] = None) -> Dict[str, Any]:
    """What llama-server itself logged: the length of every generation and each sampler it used."""
    data = log.read_bytes()[start:end] if log.is_file() else b""
    lengths = [int(n) for n in re.findall(rb"print_timing: [^\n]*\| +eval time = +[\d.]+ ms / +(\d+) tokens", data)]
    samplers = set()
    for block in re.findall(rb"sampler params:([^|]*)", data):
        values = dict(re.findall(rb"(\w+) = (-?[\d.]+)", block))
        samplers.add(tuple((name, float(values[key.encode()]) if key.encode() in values else None)
                           for name, key in (("temperature", "temp"), *((k, k) for k in (*NEUTRAL, *OPEN)))))
    chains = {chain.strip().decode("utf-8", errors="replace") for chain in re.findall(rb"sampler chain: ([^\n]*)", data)}
    return {"generations": len(lengths), "output_tokens": sum(lengths), "lengths": lengths, "sampler_chains": sorted(chains),
            "samplers": [dict(sampler) for sampler in sorted(samplers, key=repr)]}


NEAR_LIMIT = "cancelled_near_the_time_limit"  # in an attempt's `server_logged`, only where it is not 0
ASKED_AGAIN = "same_prompt_again_after_that"  # and after how many of those at least the same prompt was asked again. Only for these panels:
# No two questions of these have one prompt, and their harness sends one request for each. Both were looked up in whole saved runs of each panel. A panel that is not
# here can have two (the 1,000 questions of MMLU-Pro have three such pairs), so there a prompt that comes back says nothing.
ONE_PROMPT_EACH = frozenset(("gpqa-diamond-50-v1", "mmlu-pro-compare-batch-1-v1", "ifbench-30-v1", "livecodebench-v6-30-v1",
                             "gpqa-diamond-100-v1", "mmlu-pro-compare-batches-1-2-v1", "ifbench-batches-1-3-v1", "livecodebench-v6-90-v1"))
_CLOCK = re.compile(rb"(\d+)\.(\d\d)\.(\d{3})\.(\d{3}) ")  # how llama-server begins a line: minutes, seconds, thousandths, millionths since its start
_LAUNCHED = re.compile(rb"slot launch_slot_: id +(\d+) \| task (\d+) \| processing task")
_PROMPT = re.compile(rb"\| task (\d+) \| new prompt, [^\n]*task\.n_tokens = (\d+)")
# Before a launch the server compares the new prompt with what each idle place holds: how many tokens from the start are the same, of how many the new prompt has.
_COMPARED = re.compile(rb"slot +select: id +(\d+) \| task -1 \| +- checking sim = [\d.]+ \((\d+)/(\d+)\)")
_CANCELLED = re.compile(rb"stop: cancel task, id_task = (\d+)")
# A harness counts from when it sends a request, and the server from when it gives it a place, a moment later. So a little less than the whole limit is enough.
_NEARLY = 0.97


# How long after the cancellation the same prompt still is its retry. The longest wait of the pinned harnesses before they ask again is EvalScope's: 10, 20, 40, then
# 80 seconds (`retry_call`, with its 5 attempts and interval of 10). Its client's own and Inspect's are under 10. The place that the request had is free by then.
_RETRY_WITHIN_SECONDS = 90.0
# A rule of thumb. At a stop every open request is cancelled and the server ends, in the saved logs within 3.4 s. Where it goes on for longer than this it is taken as not
# stopped. A slower stop would be counted as cancellations, and a server that ends right after a real one hides it.
_STOPS_WITHIN_SECONDS = 10.0


def cancelled_near_the_limit(log: Path, limit_seconds: float, start: int = 0) -> Tuple[int, int]:
    """(how many requests were cancelled near the request time limit, after how many of these at least the same prompt was asked again), by llama-server's own log
    of one attempt, which begins at `start`. Neither number says why.

    **Cancelled.** The server writes "cancel task" for every request whose client went away, also when a run is stopped. So one counts only after it had run for
    nearly the whole limit by the server's clock, and only where the server went on afterwards, which cannot tell every stop.

    **The same prompt again.** What is launched next can be another question, also one with as long a prompt, with the same beginning, or in the same moment. So a
    launch counts only with all of these, in one start of the server:

    - the server compared the new prompt with the place that the cancelled request had, and all n of its n tokens are the same (`server_slot_sched::select`: the
      common prefix of the place's tokens and the whole new prompt, and that prompt's length);
    - nothing else was launched in that place since, and the cancelled request's own prompt was n tokens long as well. From its launch on the place holds the start
      of that prompt, then all of it, then what was written to it (`pre_decode`: `keep_first`, `push_back`). Context shift, which would change that, is off;
    - it came within the time in which the harnesses ask again. Each launch counts for one request.

    Then the two prompts are the same, token for token. That it is the same question follows only where no two questions have one prompt: see `ONE_PROMPT_EACH`.
    "At least", because the server compares nothing where the place is still busy or was given to another request first, and in a part of a log that one queue shares
    out. In saved logs a quarter of the launches have no such line. No saved log has a real retry near the limit: that one looks like this follows from the server's
    source (b13368 and b13714) and was not seen. The harnesses' own logs are no better: Inspect's says nothing at the level that we ask for, and the client's
    "Retrying request" names no request. Only the two numbers leave this function."""
    if not log.is_file():
        return 0, 0
    near = again = 0
    tasks: Dict[bytes, Dict[str, Any]] = {}  # when each was launched and given up, and its prompt's length
    holder: Dict[bytes, bytes] = {}  # the last task of each place
    whole: Set[Tuple[bytes, int]] = set()  # the places that hold the whole of the prompt that is launched next, from its start on, and its length
    now = 0.0

    def went_on() -> int:
        """Those of this start of the server that no stop cancelled."""
        return sum(one["late"] is not None and (one["again"] or now - one["late"] > _STOPS_WITHIN_SECONDS) for one in tasks.values())

    with log.open("rb") as lines:
        lines.seek(start)
        for line in lines:
            if b"load_model: loading model" in line:  # another start of the server: its clock, its places and its tasks begin again
                near += went_on()
                tasks, holder, whole, now = {}, {}, set(), 0.0
                continue
            clock = _CLOCK.match(line)
            if not clock:
                continue
            now = int(clock.group(1)) * 60 + int(clock.group(2)) + int(clock.group(3)) / 1000
            compared, launched, prompt, cancelled = _COMPARED.search(line), _LAUNCHED.search(line), _PROMPT.search(line), _CANCELLED.search(line)
            if compared:
                if compared.group(2) == compared.group(3):
                    whole.add((compared.group(1), int(compared.group(3))))
            elif launched:
                same = [tasks[holder[place]] for place, tokens in whole if place in holder and tasks[holder[place]]["tokens"] == tokens]
                given_up = [one for one in same if one["late"] is not None and not one["again"] and now - one["late"] <= _RETRY_WITHIN_SECONDS]
                if given_up:  # one launch stands for one request
                    max(given_up, key=lambda one: one["late"])["again"] = True
                    again += 1
                tasks[launched.group(2)] = {"at": now, "late": None, "tokens": None, "again": False}
                holder[launched.group(1)], whole = launched.group(2), set()
            elif prompt and prompt.group(1) in tasks:
                tasks[prompt.group(1)]["tokens"] = int(prompt.group(2))
            elif cancelled and cancelled.group(1) in tasks:
                one = tasks[cancelled.group(1)]
                one["late"] = now if now - one["at"] >= _NEARLY * limit_seconds else None
    return near + went_on(), again


def _server_logged(request: Mapping[str, Any], log: Path, start: int) -> Dict[str, Any]:
    """An attempt's `server_logged`. One without a request that was cancelled near the time limit keeps its exact fields."""
    near, again = cancelled_near_the_limit(log, request["limits"]["request_timeout_seconds"], start)
    return {**_without_lengths(_server_evidence(log, start)), **({NEAR_LIMIT: near} if near else {}), **({ASKED_AGAIN: again} if again and request["panel"] in ONE_PROMPT_EACH else {})}


_REPLY = re.compile(rb"print_timing: [^\n]*\| +eval time = +([\d.]+) ms / +(\d+) tokens")
LONG_REPLY = 2000  # tokens. A shorter one says little about how a reply slows as it grows


def reply_speeds(log: Path) -> Dict[str, Any]:
    """The extremes of the replies that llama-server finished, by its own times for writing them, without the reading of the prompt. Empty where it finished none."""
    replies = [(float(ms) / 1000, int(tokens)) for ms, tokens in _REPLY.findall(log.read_bytes())] if log.is_file() else []
    if not replies:
        return {}
    long = [tokens / seconds for seconds, tokens in replies if tokens >= LONG_REPLY and seconds > 0]
    return {"replies": len(replies), "longest_reply_seconds": round(max(seconds for seconds, _ in replies), 1), "most_tokens_in_a_reply": max(tokens for _, tokens in replies),
            "slowest_long_reply_tokens_per_second": round(min(long), 2) if long else None}


def _active_samplers(settings: Mapping[str, float]) -> Set[str]:
    """Names, as llama-server logs them, of the samplers these settings switch on."""
    on = {"top-k": settings["top_k"] > 0, "top-p": settings["top_p"] < 1, "min-p": settings["min_p"] > 0,
          "penalties": settings["repeat_penalty"] != 1 or settings["presence_penalty"] != 0 or settings["frequency_penalty"] != 0}
    return {name for name, active in on.items() if active}


def evidence_problem(request: Mapping[str, Any], evidence: Mapping[str, Any], items: List[Mapping[str, Any]]) -> Optional[str]:
    """Every saved reply needs its own logged generation of the same length, under the requested sampler."""
    if Counter(length for item in items if item.get("model_reply") for length in item.get("reply_tokens", [item["output_tokens"]])) - Counter(evidence["lengths"]):
        return "server_log_does_not_account_for_every_reply"
    wanted = {name: round(float(value), 3) for name, value in sampler(request).items()}  # the log shows three decimals
    if not evidence["samplers"] or any(used.get(name) != value for used in evidence["samplers"] for name, value in wanted.items()):
        return "server_used_another_sampler"
    # A sampler that ran on the card is logged with a leading "+", and one that the card could not run with a "-". It is the same sampler with the same settings.
    chains = [card_sampling.plain(chain) for chain in evidence["sampler_chains"]]
    if wanted["temperature"] == 0:
        if not chains or not all(chain.endswith("-> greedy") for chain in chains):
            return "server_did_not_sample_greedily"
    # Samplers that do nothing are logged with a leading "?".
    elif not chains or not all(chain.endswith("-> dist") and _active_samplers(wanted) <= set(chain.split(" -> ")) for chain in chains):
        return "server_used_another_sampler"
    return None


def early_problem(request: Mapping[str, Any], evidence: Mapping[str, Any]) -> Optional[str]:
    """After the first replies: would this run be refused a score at the end anyway?"""
    if not evidence["lengths"]:
        return "server_log_does_not_account_for_every_reply"
    return evidence_problem(request, evidence, [])


def _without_lengths(evidence: Mapping[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in evidence.items() if key != "lengths"}


def _trim_partial_line(path: Path) -> None:
    """Drop an unterminated last line, or the harness would append the next reply to it."""
    if path.is_file():
        data = path.read_bytes()
        if data and not data.endswith(b"\n"):
            os.truncate(path, data.rfind(b"\n") + 1)


def run(request_payload: Any, output: Path, cache: Path, *, resume: bool = False,
        say: Callable[[str], None] = lambda line: None, poll_seconds: float = 1.0, beside_others: bool = False,
        by_this_macs_memory: bool = False, settle: Optional[Callable[..., Any]] = None, go: Optional[Go] = None) -> Dict[str, Any]:
    """`beside_others` starts although another benchmark or model server is running. Only a caller that has given this run
    cards of its own may say so. The other run needs its own cache folder, and times measured beside it are no timing evidence.
    `by_this_macs_memory` and `settle` are for limits that escalate: see public_harness_escalate.run_locked. `go`: the memory gate's answer for this start."""
    if os.name != "posix":
        raise HarnessError("this experimental command supports macOS and Linux only")
    request = validate_request(request_payload, cache_types=True, vllm=True)
    if request["panel"] == IFBENCH_PILOT:
        raise HarnessError("plan only: the pilot requires audited forwarding and attempt accounting")
    output = output.resolve()
    if output.exists() and not (output / "run.json").is_file() and any(p.name != ".lock" for p in output.iterdir()):
        raise HarnessError("the output folder is not empty and holds no earlier run")
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    output.mkdir(parents=True, exist_ok=True)
    busy = "Another public benchmark run is active."
    # Both locks come before anything is read: one per machine cache, one per run folder.
    with file_lock(cache / "benchmark.lock", blocking=False, busy_message=busy), \
            file_lock(output / ".lock", blocking=False, busy_message=busy):
        saved = (_load(output / "run.json").get("identity") or {}) if (output / "run.json").is_file() else {}
        if lcb.saved_problem(saved):  # whatever the request says now
            raise HarnessError(lcb.saved_problem(saved))
        if ESCALATION in request:
            from infergrade import public_harness_escalate  # here, because it builds on this module
            return public_harness_escalate.run_locked(request, output, cache, resume, say, poll_seconds, beside_others, by_this_macs_memory, settle, go)
        return _run_locked(request, output, cache, resume, say, poll_seconds, beside_others, go=go)


_READ: Dict[str, Tuple[Tuple[int, ...], str]] = {}  # the parts of split models that this process has read: what the file was then, and its SHA-256


def is_this_part(path: Path, part: Mapping[str, Any], afresh: bool = False) -> bool:
    """Whether this very path is the part: a file and no link, of its size and SHA-256. One that did not change since it was read here is not read again, unless `afresh`."""
    try:
        def now() -> Tuple[int, ...]:
            seen = os.lstat(path)
            return (seen.st_mode, seen.st_dev, seen.st_ino, seen.st_size, seen.st_mtime_ns, seen.st_ctime_ns)
        before = now()
        if not stat.S_ISREG(before[0]) or before[3] != part["size_bytes"]:
            return False
        known = _READ.get(str(path))
        if afresh or known is None or known[0] != before:
            known = (before, _sha256_file(path))
            if now() != before:  # it was written while it was read
                return False
            _READ[str(path)] = known
        return known[1] == part["sha256"]
    except OSError:
        return False


def check_parts(first: Path, manifest: Mapping[str, Any], afresh: bool = False) -> None:
    """Every numbered file that llama.cpp will open beside the first has to be the part that the split manifest names."""
    for path, part in zip(split_model.beside(first, len(manifest["parts"])), manifest["parts"]):
        if not is_this_part(path, part, afresh):
            raise HarnessError("a part of the split model is missing or is not the file that its split manifest names: %s" % path.name)


def check_files(request: Mapping[str, Any]) -> None:
    model = request["model"]
    split = split_model.FIELD in model
    if split:
        check_parts(Path(model["path"]), model[split_model.FIELD], afresh=True)
    for where, path, digest in (*([] if split else [("model", model["path"], model["sha256"])]),
                                ("server binary", request["server"]["binary"], request["server"]["binary_sha256"]),
                                *([("customer's model", request["customer"]["path"], request["customer"]["sha256"])] if "customer" in request else [])):
        if not Path(path).is_file() or _sha256_file(Path(path)) != digest:
            raise HarnessError("the %s is missing or is not the requested file" % where)


def _run_locked(request: Dict[str, Any], output: Path, cache: Path, resume: bool,
                say: Callable[[str], None], poll_seconds: float, beside_others: bool = False, rung: Optional[Mapping[str, Any]] = None,
                lent: Any = None, go: Optional[Go] = None) -> Dict[str, Any]:
    """`lent` is a server that this benchmark shares with others, with the door in front of it (public_harness_queue.Benchmark).
    `rung` makes this one rung of a run with escalating reply limits (public_harness_escalate.py): `asks` names the items of the
    panel that are asked, `left` the wall time and output tokens that the whole run has left for this rung, and `names` is what its
    identity says about it."""
    panel = load_panel(request["panel"])
    allowed = {"limits": {**request["limits"], **(rung["left"] if rung else {})}}
    if lcb.request_problem(request, panel):  # before anything else: this panel runs the model's code
        raise HarnessError(lcb.request_problem(request, panel))
    request, problem = documents.with_load(request, panel)
    reply = request["limits"]["output_tokens_per_item"]
    problem = problem or mrcr.room_problem(panel, reply, request["server"].get("context_tokens")) or lcb.room_problem(panel, reply, request["server"].get("context_tokens")) \
        or tau2.request_problem(request, panel) or automation.request_problem(request, panel)
    if problem:
        raise HarnessError(problem)
    container = request["server"]["mode"] == _VLLM
    if container:
        from infergrade import managed_vllm as vllm, public_harness_vllm as on_vllm
        problem = on_vllm.request_problem(request, panel)
        if problem:
            raise HarnessError(problem)
    slots = request.get("concurrency", 1)
    spec = harness_pins(load_pins(), panel["harness"])
    home = harness_home(spec, cache)
    harness = _verified(home, spec, panel, cache, request)
    part: Optional[List[Dict[str, Any]]] = None
    if rung:  # only the items that this rung asks, with the digest of their rows. Before the identity, which names the panel as it is asked
        from infergrade import public_harness_escalate
        panel, part = public_harness_escalate.part(home, panel, rung["asks"])
    managed = request["server"]["mode"] == "managed"
    confined = lcb.applies(panel)  # always: the harness never sees the model's programs outside a sandbox
    record_path = output / "run.json"
    previous = _load(record_path) if record_path.is_file() else None
    if previous and container:  # vLLM's counters start again with each container, so they could not account for the earlier replies
        raise HarnessError("this folder already holds a run, and a run on managed vLLM cannot be resumed; choose a new folder")
    if previous and not resume:
        raise HarnessError("this folder already holds a run; pass --resume to continue it, or choose a new folder")
    if resume and not previous:
        raise HarnessError("there is no earlier run to resume in this folder")
    if previous and previous["state"] == "complete":
        raise HarnessError("this run is already complete")
    cards: List[Dict[str, Any]] = []
    if managed:
        check_files(request)
    elif container:  # also removes what a killed run left behind
        owner = vllm.owner_of(cache)
        cards = vllm.check_machine(request, owner)
    port = _free_port() if container else None if not managed else previous["identity"]["port"] if previous else _free_port()
    second = None  # the port of a tau2 run's customer, which a continued run has to use again as well
    while "customer" in request and second in (None, port):
        second = previous["identity"]["customer"]["port"] if previous else _free_port()
    identity = _identity(request, panel, harness, port, second, rung["names"] if rung else None, lent is not None)
    if previous and previous["identity"] != identity:
        changed = sorted(k for k in identity if previous["identity"].get(k) != identity[k])
        raise HarnessError("the earlier run used a different %s; start a new folder" % ", ".join(changed))
    if previous and panel["benchmark"] == "scicode" and scicode.resume_problem(output / "private/harness"):  # before anything in the folder is changed
        raise HarnessError(scicode.resume_problem(output / "private/harness"))
    attempts = list(previous["attempts"]) if previous else []
    server_log = output / "private" / "server.log"
    if lent:
        lent.continued()
    log_start = server_log.stat().st_size if managed and server_log.is_file() else 0
    for attempt in attempts:  # a killed Runner left its last saved time behind; that time was used
        if attempt["outcome"] == "running":
            if managed:
                # SIGKILL skips the final counter write. Only the last attempt can own the tail of the append-only log.
                offset = attempt.get("server_log_start")
                if attempt is not attempts[-1] or type(offset) is not int or not 0 <= offset <= log_start or (attempt.get("asked") and not server_log.is_file()):
                    raise HarnessError("cannot recover the killed attempt's server log")
                attempt["server_logged"] = _server_logged(request, server_log, offset)
                if attempt.get(card_sampling.FIELD):
                    attempt[card_sampling.FIELD].update(card_sampling.read(server_log.read_bytes()[offset:] if server_log.is_file() else b""))
            attempt["outcome"] = "killed"
    spent = sum(attempt["wall_seconds"] for attempt in attempts)
    if spent >= allowed["limits"]["wall_seconds"]:
        raise HarnessError("the wall time limit for this run is already used up")
    before = machine_sample()
    # A lent server was started by whoever lends it, after this same look. It takes memory by now, which is no reason against asking it.
    problem = None if lent else readiness_problem(before, not beside_others and competing_benchmark(servers=managed or container))
    if problem:
        raise HarnessError("not started: %s" % problem)
    own = _OWN.get(panel["benchmark"])
    # Read before any folder is made, so a missing dataset leaves nothing behind. Inspect loads its own pinned dataset.
    rows: List[Dict[str, Any]] = part if part is not None else read_rows(home, panel) if panel["harness"] == "evalscope" else []
    private = output / "private"
    for folder in (private, private / "dataset", private / "harness", private / "home"):
        folder.mkdir(exist_ok=True, mode=0o700)
    (private / ".env").write_text("")  # Inspect loads the nearest .env above it, which could change the prompts
    if lent:
        lent.joins()
    tried = None
    if confined:  # before anything of this benchmark is asked: a machine whose sandbox cannot run the harness would only find out after every reply
        tried = sandbox.ready(home, private)
    if panel["harness"] == "evalscope":
        _write_dataset(home, private / "dataset", panel, rows)
    work, label = private / "harness", request["model"]["label"]
    # In a sandbox run the harness first collects replies in a folder of its own, and `work` gets the grading pass's logs.
    asking = private / sandbox.COLLECT if confined else work
    if confined:  # grades of an earlier attempt's pass are made again
        shutil.rmtree(str(work), ignore_errors=True)
    for kind in ("predictions", "reviews"):
        for path in _native_files(asking, kind, label, panel["benchmark"]):
            _trim_partial_line(path)
    if previous and panel["benchmark"] == automation.BENCHMARK:  # a task that a server's failure ended is asked again, with those after it
        automation.ask_again(asking, panel, request["limits"]["output_tokens_per_item"])
        if automation.resume_problem(asking, panel, request["limits"]["output_tokens_per_item"]):
            raise HarnessError(automation.resume_problem(asking, panel, request["limits"]["output_tokens_per_item"]))
    done_before = sum(item["status"] in ("graded", "ungraded") for item in
                      ingest(asking, label, panel, rows, request["limits"]["output_tokens_per_item"]))
    base = "http://127.0.0.1:%d/v1" % port if port else request["server"]["url"].rstrip("/")
    started, reason, seen = time.monotonic(), None, None
    deadline = started + allowed["limits"]["wall_seconds"] - spent  # covers loading and probes too
    peak = {"pressure_level": before["pressure_level"], "swap_used_mb": before["swap_used_mb"]}
    # Recorded first, so even a killed Runner leaves a resumable record.
    attempt: Dict[str, Any] = {"number": len(attempts) + 1, "started_unix": int(time.time()), "wall_seconds": 0.0,
                               "outcome": "running", "items_already_answered": done_before, "machine_before": before}
    if managed or container:
        attempt["server_log_start"] = log_start
    if tried:  # Linux's own sandbox: what the kernel offered it at this attempt. Only there, so that every other run keeps its exact fields
        attempt["sandbox"] = tried
    on_card = managed and card_sampling.asked(request)  # a wish: the server goes on without it where it cannot
    if on_card:
        left_off = card_sampling.left_off(attempts)
        attempt[card_sampling.FIELD] = {"option_given": not left_off, **({"left_off_because": left_off} if left_off else {})}
    record = {"identity": identity, "identity_sha256": _digest(identity), "state": "incomplete",
              "attempts": attempts + [attempt]}
    write_json_atomic(str(record_path), record)
    saved = [time.monotonic()]

    def tick() -> None:
        """Keep the spent time on disk, so a kill cannot make it free."""
        attempt["wall_seconds"] = round(time.monotonic() - started, 3)
        if time.monotonic() - saved[0] >= _HEARTBEAT_SECONDS:
            saved[0] = time.monotonic()
            write_json_atomic(str(record_path), record)

    process: Any = None
    customer: Any = None  # a tau2 run's second server
    count = last_count = ""  # vLLM's own counters, before the first question and after the last
    try:
        with _Stop() as stop, contextlib.ExitStack() as stack:
            if managed or container:
                with contextlib.suppress(OSError), socket.create_connection(("127.0.0.1", port), 1):
                    raise HarnessError("port %d, which this run must reuse, is taken; try again later" % port)
            if lent:
                process = lent.process
                stack.enter_context(lent.listens(port))
                _wait_ready(base[:-3] + "/health", process, stop, min(time.monotonic() + 600, deadline), tick)
            elif managed:
                def launched(how: Mapping[str, Any]) -> Any:
                    """The server, ready to be asked. One that does not get there is stopped before this ends."""
                    with contextlib.ExitStack() as opening:
                        server = opening.enter_context(serving(how, port, slots, _base_env({"HOME": str(private / "home")}), server_log, private, go=go))
                        say("loading the model")
                        _wait_ready(base[:-3] + "/health", server, stop, min(time.monotonic() + 600, deadline), tick)
                        stack.enter_context(opening.pop_all())
                        return server
                if on_card and attempt[card_sampling.FIELD]["option_given"]:
                    try:
                        process = launched(request)
                    except HarnessError as error:
                        if stop.reason or time.monotonic() > deadline or isinstance(error, NoRoom):
                            raise
                        attempt[card_sampling.FIELD] = {"option_given": False, "left_off_because": card_sampling.set_aside(server_log, log_start)}
                        say("the server did not start with sampling on the card; starting it without")
                        process = launched(card_sampling.without(request))
                else:
                    process = launched(card_sampling.without(request) if on_card else request)
            elif container:
                process = stack.enter_context(vllm.container(request, cards, port, server_log, owner))
                say("loading the model")
                vllm.wait_ready(base, process, stop, min(time.monotonic() + vllm.LOAD_SECONDS, deadline), server_log, tick)
                seen = vllm.observe(base, request, process, server_log)
                vllm.check_settings(request, seen)
                count = vllm.metrics(base[:-3])
            else:
                _wait_ready(base + "/models", None, stop, min(time.monotonic() + 10, deadline), tick)
            if not container:
                seen = observe_server(base, request, server_log if managed else None, log_start, **({"production": True} if managed else {}))
            if documents.load_of(request) and not managed and not container:
                with contextlib.suppress(Exception):
                    seen["context_tokens_per_slot"] = documents.attached_context(seen, _http_json(base + "/models"), request["server"]["model_name"])
            problem = setting_problem(request, seen, slots) or documents.attached_problem(request, seen, panel) or server_change(seen, attempts, done_before) or (own.server_problem(panel, seen) if own in (bfcl, tau2, automation) else None)
            if mrcr.applies(panel) and not problem:  # hours of reading would come before the refusal
                longest = longest_conversation(base, request, panel, rows, seen["thinking_switch"] is not None) if managed else None
                problem = mrcr.room_problem(panel, reply, seen["context_tokens_per_slot"], longest)
            if problem:
                raise HarnessError(problem)
            if time.monotonic() > deadline:
                raise HarnessError("the wall time limit was reached before the first question")
            if managed and setting_shown(request, seen):
                say(str(setting_shown(request, seen)))
            # On disk before the first question, so replies always have a recorded author.
            attempt.update(server=seen, asked=True, **({"server_log_start": log_start} if documents.load_of(request) else {}))
            write_json_atomic(str(record_path), record)
            extra = _inspect_env(home, panel, base, private, request["limits"]["request_timeout_seconds"]) if panel["harness"] == "inspect" else {}
            if panel["benchmark"] == "scicode":
                extra.update(stack.enter_context(scicode.bench(private, cache)))
            heard = stack.enter_context(sandbox.relay(lent.server if lent else base, private / sandbox.REPLIES, request["limits"]["request_timeout_seconds"],
                                                      **({"turn": lent.turn} if lent else {}))) if confined else base
            if second:  # started for this start of the harness, and stopped with it
                say("loading the customer's model")
                customer = stack.enter_context(tau2.customer(request, panel, second, private, attempt, lambda url, server: _wait_ready(
                    url, server, stop, min(time.monotonic() + 600, deadline), tick), go))
                extra.update(customer.environment)
            if lent:
                lent.begins(len(panel["item_ids"]) - done_before)
            looks = managed and request["protocol"] == "reference_v1" and prompts_are_checked(panel)
            looked: Dict[str, Tuple[bool, bool]] = {}

            def look() -> None:
                """At every saved answer, while the server can still be asked: whether its question reached the model as the selected prompt."""
                if looks:
                    with contextlib.suppress(Exception):
                        found = _prompts_as_rendered(base, request, _saved_questions(asking, label, panel), looked)
                        attempt.update({PROMPTS: found} if found else {})
            tools = stack.enter_context(contextlib.ExitStack())  # the harness alone, so that it can be ended before its server
            child = tools.enter_context(leashed(
                harness_command(home, request, panel, heard, private / "dataset", asking, reuse=previous is not None and _asked_before(asking, done_before)),
                harness_env(home, private / "home", extra),
                private / "harness.log", _harness_folder(private, panel)))
            own_check = panel["benchmark"] == documents.BENCHMARK or mrcr.applies(panel)
            shown, carried, checked = -1, progress(asking, label, panel)[0], not managed and not container and not own_check
            while child.poll() is None and reason is None:
                time.sleep(poll_seconds)
                answered, tokens = progress(asking, label, panel)
                now = machine_sample()
                for key in peak:
                    if now[key] is not None:
                        peak[key] = max(peak[key] or 0, now[key])
                if not checked and answered - carried >= 2:  # do not spend an hour to find out
                    if lent:
                        lent.write_log()
                    checked, reason = True, early_problem(request, _server_evidence(server_log, log_start)) if managed \
                        else on_vllm.early_problem(request, vllm._text(server_log)) if container else None
                    if own_check and reason is None:
                        early = ingest(work, label, panel, rows, reply)
                        reason = documents.run_problem(request, panel, early, None) if panel["benchmark"] == documents.BENCHMARK else mrcr.run_problem(reply, panel, early)
                if answered != shown and reason is None and panel["benchmark"] == automation.BENCHMARK:  # no more tasks are asked for a score that cannot be
                    reason = automation.stop_asking(asking, panel, reply)
                if answered != shown:
                    look()  # as they come: a server that goes away can no longer be asked
                    shown = answered
                    say("%d of %d items answered" % (shown, len(panel["item_ids"])))
                tick()
                if stop.reason:
                    reason = stop.reason
                elif process is not None and process.poll() is not None:
                    reason = "server_exited"
                elif customer is not None and customer.problem():
                    reason = customer.problem()
                elif _over_limit(allowed, spent + attempt["wall_seconds"], tokens):
                    reason = _over_limit(allowed, spent + attempt["wall_seconds"], tokens)
                elif now["pressure_level"] == 4:
                    reason = "memory_pressure_critical"
            if lent:
                lent.asked = True
            if reason is None:
                # A signal that was sent to Runner may have ended the harness too. That is a stop, and no failure of the harness.
                failed = stop.reason or "harness_failed"
                reason = "finished" if child.returncode == 0 else failed
                if panel["harness"] == "inspect" and _log_of(panel).newest_status(work) != "success":
                    reason = failed
            if confined and reason == "finished":
                def watch(grading: Any) -> Optional[str]:
                    """Wait for the grading pass under the same limits as the questions. The total of output tokens no longer grows."""
                    while grading.poll() is None:
                        with contextlib.suppress(subprocess.TimeoutExpired):
                            grading.wait(poll_seconds)  # no longer than it runs: the pass starts one process for each problem
                        tick()
                        if stop.reason:
                            return stop.reason
                        if process is not None and process.poll() is not None:
                            return "server_exited"
                        if _over_limit(allowed, spent + attempt["wall_seconds"], 0):
                            return _over_limit(allowed, spent + attempt["wall_seconds"], 0)
                        if machine_sample()["pressure_level"] == 4:
                            return "memory_pressure_critical"
                    return None
                held_up = None
                if lent and lent.others.poll() is None:  # the programs have time limits, and a busy server beside them could change a grade
                    say("waiting for the last questions of the other benchmarks before the programs are tested")
                    held_up = watch(lent.others)
                if held_up is None:
                    say("testing the programs in the sandbox")
                reason = held_up or sandbox.grade(home, private, panel, label, request, work, watch) or reason
            if container:
                if reason in ("finished", "harness_failed") and (process.poll() is not None or not vllm.alive(base[:-3])):
                    reason = "server_exited"  # its web server can outlive the engine and refuse every question politely
                last_count = vllm.metrics(base[:-3])
                if reason == "finished":  # all settings again. A container that was started a second time has two start-ups in its log
                    attempt["server_after"] = vllm.observe(base, request, process, server_log)
                    if _replaced(seen, attempt["server_after"]) or not vllm.still_as_requested(request, attempt["server_after"]):
                        reason = "server_changed_during_the_run"
            tools.close()  # however it ended: a harness that is stopped can save another answer on its way out
            look()
            # A managed server is ours from start to stop. An attached one can be replaced meanwhile,
            # so look again however the attempt ended. No answer proves nothing either way.
            if not managed and not container and reason != "memory_pressure_critical":
                attempt["server_after"] = observe_server(base, request, None)
                if reason == "finished" and _replaced(seen, attempt["server_after"]):
                    reason = "server_changed_during_the_run"
    except (HarnessError, CleanupUnconfirmed) as error:
        reason = "refused: %s" % error
        raise
    finally:
        if lent:
            lent.write_log()
        attempt.update(outcome=reason or "failed", wall_seconds=round(time.monotonic() - started, 3), server=seen,
                       server_logged=_server_logged(request, server_log, log_start) if managed else None, machine_peak=peak, machine_after=machine_sample())
        if on_card:
            attempt[card_sampling.FIELD].update(card_sampling.read(server_log.read_bytes()[log_start:] if server_log.is_file() else b""))
        if container:
            attempt["server_logged"] = on_vllm.logged(vllm._text(server_log), count, last_count)
            attempt["server_removed"] = process.stopped if process else None
        write_json_atomic(str(record_path), record)
    items = _logged(private, label, panel, rows, request["limits"]["output_tokens_per_item"])
    summary = summarize(items, METRICS[panel["benchmark"]])
    # A harness that ends between two checks must not slip past a limit.
    reason = _over_limit(allowed, spent + attempt["wall_seconds"], summary["output_tokens"] or 0) or reason  # unknown tokens never score
    # Over the whole log, so replies carried from any earlier attempt need evidence too.
    if managed and reason == "finished":
        reason = evidence_problem(request, _server_evidence(server_log), items) or reason
    if container and reason == "finished":
        reason = on_vllm.evidence_problem(request, vllm._text(server_log), count, last_count, items, on_vllm.origins(work, label, panel)) \
            or (None if process.stopped else "server_could_not_be_removed") or reason
    load = None
    if panel["benchmark"] == documents.BENCHMARK:
        load = documents.load_seen(request, panel, items, server_log if managed or container else None, record["attempts"])
        if reason == "finished":
            reason = documents.run_problem(request, panel, items, load["most_at_once"]) or reason
    if reason == "finished":
        reason = mrcr.run_problem(reply, panel, items) or lcb.run_problem(items) or reason
    if reason == "finished" and panel["harness"] == "inspect":
        name = request["server"].get("model_name") or label
        reason = _log_of(panel).settings_problem(_log_of(panel).latest_log(work), name, generation_config(request), getattr(own, "GENERATE", {})) or reason
    if own and reason in ("finished", "harness_failed"):
        reason = own.log_problem(work, items, reason == "finished") or reason
    if reason == "finished" and not summary["scores"]:  # everything was asked, and still there is no score: say why, by name
        reason = RECORDED_TWICE if summary["duplicated"] else TOO_MANY_WITHOUT_A_GRADE
    attempt["outcome"] = reason
    record["state"] = "complete" if reason == "finished" and summary["scores"] else "incomplete"
    if record["state"] != "complete":
        summary["scores"] = None
        if "without_a_grade" in summary:  # without a score nothing is counted as anything
            summary["without_a_grade"].update(counted_as_not_right=False, scores_if_all_were_right=None)
    # Keep recovery offsets in run.json. Document loads use them for offline concurrency checks, and named
    # cache types to read each attempt's part of the server log again.
    cache = kv_cache.FIELD in request["server"]
    reported_attempts = [attempt.copy() for attempt in record["attempts"]]
    for entry in reported_attempts:
        if not cache and (not load or not entry.get("asked")):
            entry.pop("server_log_start", None)
    report = {
        "report_version": REPORT_VERSION, "state": record["state"], "experimental": True,
        "evidence_tier": "managed_local_run" if managed or container else "community_observation",
        "publishable": False, "model_label": label, "identity": identity, "identity_sha256": record["identity_sha256"],
        "requested_server": None if not managed else {
            "arguments": server_command({**request, "model": {**request["model"], "path": "<model>"},
                                         "server": {**request["server"], "binary": "<llama-server>"}}, lent.queue.port if lent else port, slots)},
        "reported_server": seen, "thinking": {"requested": THINKING_REQUESTED[thinking_switch(request)], "verdict": reasoning_verdict(seen, summary)},
        "summary": summary, **({"load": load} if load else {}), "items": items, "attempts": reported_attempts,
        # Worked out from the items alone, and only when every one of them was graded.
        "observed": public_harness_evidence.observed(items, METRICS[panel["benchmark"]], _NON_BINARY, request["limits"]["output_tokens_per_item"],
                                                      multi_timing=MULTI_TIMING.get(panel["benchmark"])) if summary["scores"] else None,
        "native_logs": {str(path.relative_to(private)): _sha256_file(path) for path in [*native_logs(work, label, panel), *(sandbox.kept_logs(private, label, panel) if confined else [])]}}
    report.update({**diagnostic_mark(panel["benchmark"]), **lcb.where(identity), **lcb.integrity(identity)})  # adds nothing to other panels, whose reports keep their exact fields
    if panel["benchmark"] in tau2.BENCHMARKS:  # the floor under a tau2 score, beside it
        report.update(tau2.report_fields(panel))
    if panel["benchmark"] == "scicode":
        report[tau2.HISTORY] = dict(scicode.HISTORY)
    if panel["benchmark"] == automation.BENCHMARK:  # what its tasks score when nothing is done
        report.update(automation.report_fields(panel))
    if container:
        report.update(on_vllm.report_fields(request, seen, reason, process.stopped, vllm._text(server_log), items, attempt["server_logged"], on_vllm.origins(work, label, panel), cards))
    if cache:  # what was asked for, beside what the server said
        report[kv_cache.FIELD] = kv_cache.section(request["server"], seen)
    if lent:  # its times are of a harness whose questions waited for those of others, so nothing is said of when a reply came
        del report["observed"]
        report["one_queue"] = lent.section()
    if on_card:  # where the replies were sampled, and why there
        report[card_sampling.SECTION] = card_sampling.section(report["attempts"])
    if caveats(summary):  # beside a score that stands. A report without any keeps its exact fields
        report["caveats"] = caveats(summary)
    if reason in (TOO_MANY_WITHOUT_A_GRADE, RECORDED_TWICE):
        report["no_score"] = no_score(summary, reason)
    if ESCALATION in identity:  # asked for on a benchmark that keeps a fixed limit: the report says that it did, and why
        report[ESCALATION] = public_harness_escalate_fixed(identity)
    write_json_atomic(str(output / "report.json"), report)
    write_json_atomic(str(record_path), record)
    return report


def public_harness_escalate_fixed(identity: Mapping[str, Any]) -> Dict[str, Any]:
    from infergrade import public_harness_escalate  # here, because it builds on this module
    return public_harness_escalate.fixed(identity)


# Offline regrading -------------------------------------------------------------------------

def _record_problem(output: Path, report: Mapping[str, Any], panel: Mapping[str, Any]) -> Optional[str]:
    """Whether the report is what this run left behind: its settings, its attempts and the server that it names.

    In every version of this lane the attempts of a complete report are those of run.json, except that a report can leave the log
    offsets out. This finds a report that contradicts itself or its own folder. It cannot find a folder in which every file was
    changed to fit.
    """
    identity, server, attempts, record = report["identity"], report["identity"]["server"], report["attempts"], output / "run.json"
    if report["identity_sha256"] != _digest(identity):
        return "the digest of the settings is not theirs"
    saved = _load(record) if record.is_file() else {}
    if _digest(saved.get("identity")) != _digest(identity) or saved.get("identity_sha256") != report["identity_sha256"]:
        return "run.json holds other settings"
    if saved["state"] != "complete":  # the report is written first, so a stop between the two leaves this
        return "run.json does not say that the run was completed"
    if len(saved["attempts"]) != len(attempts) or any(_digest({name: value for name, value in earlier.items() if name != "server_log_start" or name in entry}) != _digest(entry)
                                                      for entry, earlier in zip(attempts, saved["attempts"])):
        return "run.json holds other attempts"
    if not attempts or attempts[-1]["outcome"] != "finished" or _digest(attempts[-1]["server"]) != _digest(report["reported_server"]):
        return "its last attempt did not finish, or on another server"
    if panel["benchmark"] in tau2.BENCHMARKS and tau2.HISTORY in report and (
            report[tau2.HISTORY]["sent"] != identity["harness"]["generate"].get("reasoning_history", tau2.DEFAULT)):
        return "it does not say what was sent of the model's earlier thinking"
    if any(type(entry.get("started_unix")) is not int or entry["started_unix"] <= 0 for entry in attempts):
        return "an attempt does not say when it started"
    attached = server["mode"] == "attach"
    if server["mode"] not in ("managed", _VLLM, "attach") or report["evidence_tier"] != ("community_observation" if attached else "managed_local_run") or any(
            attached != sign for sign in (identity["port"] is None, report["requested_server"] is None, not (output / "private/server.log").is_file())):
        return "it is not clear whether Runner started the server"
    if not attached and (type(identity["port"]) is not int or not 0 < identity["port"] < 65536):
        return "it does not name the port of the server"
    if (server["mode"] == _VLLM) != (report.get("engine") == "vllm"):
        return "it is not clear which engine ran"
    if server["mode"] == _VLLM:
        from infergrade import managed_vllm, public_harness_vllm as on_vllm
        return on_vllm.saved_problem(report, panel, managed_vllm._text(output / "private/server.log"), on_vllm.origins(output / "private/harness", report["model_label"], panel))
    return None


def _saved_log_problem(output: Path, identity: Mapping[str, Any], items: List[Mapping[str, Any]]) -> Optional[str]:
    """The run checked llama-server's log before it gave a score. Check it again, because everyone after this trusts the report's copy.

    run.json says where each attempt begins in the one log, so each must say what its own part says. Earlier versions did not
    always keep that place. An attempt without one belongs to the part before it, and only their sum can be checked.
    """
    log, parts = output / "private/server.log", [(0, [])]
    for attempt in _load(output / "run.json")["attempts"]:
        if "server_log_start" in attempt:
            parts.append((attempt["server_log_start"], []))
        parts[-1][1].append(attempt.get("server_logged") or {})
    places = [start for start, _said in parts] + [log.stat().st_size]
    if any(type(place) is not int for place in places) or places != sorted(places):
        return "run.json does not say where each attempt begins in server.log"
    for (start, said), end in zip(parts, places[1:]):
        seen = _server_evidence(log, start, end)
        if any(sum(one.get(count, 0) for one in said) != seen[count] for count in ("generations", "output_tokens")) or any(
                {_digest(value) for one in said for value in one.get(name, [])} != set(map(_digest, seen[name])) for name in ("samplers", "sampler_chains")):
            return "its attempts do not say what server.log says"
    return evidence_problem(_asked(identity), _server_evidence(log), items)


@contextlib.contextmanager
def _regrade_step(kind: str):
    """Whatever this step of a regrade refuses is of this kind, unless it names its own."""
    try:
        yield
    except RescoreError:
        raise
    except HarnessError as error:
        raise RescoreError(str(error), kind) from None


def _made_by_this_code(identity: Mapping[str, Any], panel: Mapping[str, Any]) -> bool:
    """Whether the lane code that made a run is the code that reads it now. If it is not, a report that this code reads another way proves nothing."""
    try:
        return _identity(_asked(identity), panel, {}, None, rung=identity.get("rung"), one_queue=bool(identity.get("one_queue")))["runner"]["lane_sha256"] == identity["runner"]["lane_sha256"]
    except (HarnessError, LookupError, TypeError, AttributeError, OSError):
        return False


def failed_regrade(output: Path, report: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """What `rescore` left when it last ended without grades for exactly this report, or None: `kind` and `reason`.

    For commands that read run folders and ask no harness. A note about another report says nothing about this one.
    """
    try:
        found = _load(output / REGRADE_FAILED)
        same = found["identity_sha256"] == report["identity_sha256"] and found["report_sha256"] == _digest(report)
        return found if same and found["kind"] in (REGRADE_CONTRADICTED, REGRADE_NOT_RUN) else None
    except (OSError, ValueError, LookupError, TypeError):
        return None


def rescore(output: Path, cache: Path, *, model_code_on_this_machine: bool = False) -> Dict[str, Any]:
    """Regrade saved replies twice, with no model server: the harness, then the authors' scorer.

    This proves the scoring of the saved text. It says nothing about where the text came from.
    A regrade that ends without grades raises RescoreError, whose `kind` tells a report that contradicts its own saved files from a
    regrade that could not be done here, and leaves both in the run's folder for `failed_regrade`.

    `model_code_on_this_machine` allows nothing any more. It is there for callers that still pass False, and True is refused.
    """
    if model_code_on_this_machine:
        raise RescoreError(lcb.REFUSED, REGRADE_NOT_RUN)
    output = output.resolve()
    try:
        result = _regrade(output, cache)
    except RescoreError as error:
        with contextlib.suppress(OSError, ValueError, LookupError, TypeError):  # a folder without a readable report gets no note
            report = _load(output / "report.json")
            write_json_atomic(str(output / REGRADE_FAILED), {"rescore_version": RESCORE_VERSION, "identity_sha256": report["identity_sha256"],
                                                             "report_sha256": _digest(report), "kind": error.kind, "reason": str(error),
                                                             **({"partial": error.partial} if getattr(error, "partial", None) else {})})
        raise
    with contextlib.suppress(OSError):
        (output / REGRADE_FAILED).unlink()
    return result


def _regrade(output: Path, cache: Path) -> Dict[str, Any]:
    if not (output / "report.json").is_file():
        raise RescoreError("there is no finished run in this folder", REGRADE_NOT_RUN)
    report = _load(output / "report.json")
    if report.get("report_version") != REPORT_VERSION or report["state"] != "complete":
        raise RescoreError("only a complete run can be regraded", REGRADE_NOT_RUN)
    private, label, identity = output / "private", report["model_label"], report["identity"]
    if lcb.saved_problem(identity):  # a regrade runs the saved programs again
        raise RescoreError(lcb.saved_problem(identity), REGRADE_NOT_RUN)
    if (identity.get(ESCALATION) or {}).get("escalates"):  # its replies and their grades are in the folders of its rungs
        from infergrade import public_harness_escalate
        return public_harness_escalate.regrade(output, cache, report)
    for name, digest in report["native_logs"].items():
        if not (private / name).is_file() or _sha256_file(private / name) != digest:
            raise RescoreError("saved log changed since the run: %s" % name, REGRADE_CONTRADICTED)
    panel = load_panel(identity["panel_id"])
    if "rung" not in identity and _digest(panel) != identity["panel_sha256"]:
        raise RescoreError("the panel changed since the run", REGRADE_NOT_RUN)
    problem = lcb.request_problem(identity, panel)  # a regrade runs the saved programs again
    if problem:
        raise RescoreError(problem, REGRADE_NOT_RUN)
    spec = harness_pins(load_pins(), panel["harness"])
    home = harness_home(spec, cache)
    part: Optional[List[Dict[str, Any]]] = None
    if "rung" in identity:  # one rung of a run with escalating reply limits: the items that it asked, whose rows the prepared harness holds
        from infergrade import public_harness_escalate
        with _regrade_step(REGRADE_NOT_RUN):
            panel, part = public_harness_escalate.part(home, panel, identity["rung"]["asks"])
        if _digest(panel) != identity["panel_sha256"]:
            raise RescoreError("the panel changed since the run", REGRADE_NOT_RUN)
    with _regrade_step(REGRADE_NOT_RUN):  # a harness that is not prepared, or damaged
        if _verified(home, spec, panel, cache, identity) != identity["harness"]:
            raise HarnessError("the prepared harness is not the one that produced this run")
        rows = part if part is not None else read_rows(home, panel) if panel["harness"] == "evalscope" else []
    benchmark, metrics = panel["benchmark"], METRICS[panel["benchmark"]]
    # A report that this code reads another way contradicts its files only if this code also wrote it.
    reads_as = REGRADE_CONTRADICTED if _made_by_this_code(identity, panel) else REGRADE_NOT_RUN
    # Lengths, times, endings and grades must be what the saved logs say, not only the grades that are worked out again below.
    with _regrade_step(reads_as):
        logged = _logged(private, label, panel, rows, identity["limits"]["output_tokens_per_item"])
    if _digest(logged) != _digest(report["items"]) or not public_harness_evidence.same(summarize(logged, metrics), report["summary"]) \
            or _digest(report.get("caveats") or []) != _digest(caveats(report["summary"])) \
            or ("observed" in report and public_harness_evidence.observed_problem(report, metrics, _NON_BINARY, multi_timing=MULTI_TIMING.get(benchmark))) \
            or _digest(report.get("load")) != _digest(documents.load_seen(identity, panel, logged, private / "server.log" if identity["server"]["mode"] != "attach" else None, report["attempts"])
                                      if benchmark == documents.BENCHMARK else None):
        if reads_as == REGRADE_NOT_RUN:
            raise RescoreError("the report does not say what this version of Runner reads from its saved logs, and another version made the run, so this one cannot check it", reads_as)
        raise RescoreError("the report does not say what its saved logs say, so it was edited", reads_as)
    if benchmark == documents.BENCHMARK:
        problem = documents.run_problem(identity, panel, logged, report["load"]["most_at_once"])
        if problem:
            raise RescoreError("this run should have had no score: %s" % problem, REGRADE_CONTRADICTED)
    problem = mrcr.run_problem(identity["limits"]["output_tokens_per_item"], panel, logged) or lcb.run_problem(logged)
    if problem:
        raise RescoreError("this run should have had no score: %s" % problem, REGRADE_CONTRADICTED)
    if kv_cache.FIELD in identity["server"]:
        problem = kv_cache.recorded_problem(report) or kv_cache.saved_log_problem(report, private / "server.log")
        if problem:
            raise RescoreError(problem, REGRADE_CONTRADICTED)
    problem = _record_problem(output, report, panel) or card_sampling.recorded_problem(
        report, (private / "server.log").read_bytes() if card_sampling.asked(identity) and (private / "server.log").is_file() else None)
    if not problem and identity["server"]["mode"] == "managed":
        problem = _saved_log_problem(output, identity, logged)
    if problem:
        raise RescoreError("the report is not what this run left behind: %s" % problem, REGRADE_CONTRADICTED)
    original = [item["scores"] for item in report["items"]]
    with tempfile.TemporaryDirectory(dir=str(private), prefix="rescore-") as temporary, _regrade_step(REGRADE_NOT_RUN):
        scratch = Path(temporary)
        if panel["benchmark"] == "scicode":
            again = scicode.regrade(home, private, scratch, panel, label, identity, cache)
        elif lcb.applies(panel):
            again = sandbox.regrade(home, private, scratch, panel, label, identity)
        elif panel["benchmark"] == automation.BENCHMARK:
            again = automation.regrade(home, private, scratch, panel)
        else:
            again = (_regrade_inspect if panel["harness"] == "inspect" else _regrade_evalscope)(home, private, scratch, panel, label, identity)
        # SuperGPQA pins only a dataset here, not a separate scorer.
        has_scorer = "run_eval.py" in spec["scorers"].get(benchmark, {}).get("files", {})
        official = _authors_grades(home, private, scratch, panel, label) if has_scorer else None
    # Items that the harness could not grade again are left out of the comparison, by name and with the reason. One that the run
    # gave no grade either has nothing to compare: a program that leaves a process behind does so each time.
    unread = {str(item): grade[NOT_REGRADABLE] for item, scores, grade in zip(panel["item_ids"], original, again) if NOT_REGRADABLE in grade and scores is not None}
    comparison = {}
    for metric in metrics:
        first = [(scores or {}).get(metric) for scores in original]  # None: the run gave this item no grade, and counted it as not right
        held = [value for value in first if value is not None]
        compared = [None if NOT_REGRADABLE in g else value for value, g in zip(first, again)]
        comparison[metric] = {"run": math.fsum(held) / len(first) if metric in _CONTINUOUS else int(sum(held)), "harness_regrade_mismatches": _differences(panel, compared, [g.get(metric) for g in again])}
        if official:
            comparison[metric].update(authors_scorer=int(sum(value for value, own in zip(official[metric], first) if own is not None)),
                                      authors_scorer_mismatches=_differences(panel, first, official[metric]))
    result = {"rescore_version": RESCORE_VERSION, **diagnostic_mark(benchmark), "identity_sha256": report["identity_sha256"], "report_sha256": _digest(report), "items": len(original),
              "model_server_used": False, **({"test_container_used": True} if panel["benchmark"] == "scicode" else {}), **lcb.where(identity), **lcb.integrity(identity), "metrics": comparison,
              # Items that the run gave no grade have none to compare. How many the regrade could grade is said, and changes nothing.
              **({"without_a_grade": {"items": sum(scores is None for scores in original),
                                      "graded_by_the_regrade": sum(scores is None and all(name in g for name in metrics) for scores, g in zip(original, again))}}
                 if None in original else {}),
              "authors_scorer_commit": spec["scorers"][benchmark]["commit"] if official else None,
              "harness_regrade_identical": not any(v["harness_regrade_mismatches"] for v in comparison.values()),
              # None: no separate scorer is pinned for this benchmark, so nothing independent was checked.
              "authors_scorer_identical": not any(v["authors_scorer_mismatches"] for v in comparison.values()) if official else None}
    if unread and result["harness_regrade_identical"]:
        # Not a regrade of the whole run, so no rescore.json says that it matched. The rest is in the note that `rescore` leaves.
        same = sum(scores is not None for scores in original) - len(unread)
        told = RescoreError("%d of %d items could not be graded again (%s). The other %d got the same grades as in the run" % (
            len(unread), len(original), "; ".join("%s: %s" % one for one in sorted(unread.items())[:3]), same), REGRADE_NOT_RUN)
        told.partial = {"items": len(original), "regraded": same, NOT_REGRADABLE: unread, "metrics": comparison}
        raise told
    if unread:
        result[NOT_REGRADABLE] = unread
    write_json_atomic(str(output / "rescore.json"), result)
    return result


def _differences(panel: Mapping[str, Any], first: List[Any], second: List[Any]) -> List[Any]:
    """The items whose grade in the run is not the regrade's. An item that the run gave no grade has none to differ from."""
    return [item for item, a, b in zip(panel["item_ids"], first, second) if a is not None and a != b]


def _offline(command: List[str], env: Mapping[str, str], cwd: Path, failure: str, timeout: float = 900) -> None:
    try:
        done = subprocess.run(command, env=dict(env), cwd=str(cwd), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise HarnessError("%s: it was not done within %d seconds, and was stopped" % (failure, timeout)) from None
    if done.returncode:
        raise HarnessError("%s: %s" % (failure, (done.stderr.strip() or done.stdout.strip())[-400:]))


def _closed_base() -> str:
    """A closed port: a regrade that tried to generate would fail, not answer."""
    return "http://127.0.0.1:%d/v1" % _free_port()


def _only_question(asked: List[Mapping[str, Any]]) -> Optional[str]:
    return inspect_log._text(asked[-1]["content"]) if len(asked) == 1 else None


@contextlib.contextmanager
def _replay(replies: Mapping[str, Any], key: Callable[[List[Mapping[str, Any]]], Optional[str]] = _only_question):
    """A loopback endpoint that can only repeat saved replies to exactly the same questions.

    A question that was asked in several items has a list of replies. They are given in turn, and the last one again.
    """
    left = {asked: list(saved) if isinstance(saved, list) else [saved] for asked, saved in replies.items()}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["messages"]
            saved = left.get(key(asked))  # type: ignore[arg-type]
            if not saved:
                return self.send_error(404, "no saved reply to this question")
            reply = saved.pop(0) if len(saved) > 1 else saved[0]
            text, reasoning = _split(reply["content"])
            message = {"role": "assistant", "content": text, **({"reasoning_content": reasoning} if reasoning else {})}
            used = reply["usage"]
            body = json.dumps({"id": "replay", "object": "chat.completion", "created": 0, "model": "replay", "choices": [
                {"index": 0, "message": message, "finish_reason": "length" if reply["stop"] == "max_tokens" else "stop"}],
                "usage": {"prompt_tokens": used.get("input_tokens") or 0, "completion_tokens": used.get("output_tokens") or 0,
                          "total_tokens": used.get("total_tokens") or 0}}).encode()
            self.send_response(200)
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


def _asked(identity: Mapping[str, Any]) -> Dict[str, Any]:
    """The finished run's request, as far as its settings depend on it."""
    return {**{key: identity[key] for key in ("protocol", "sampler", "limits", "model", "server")}, "seed": identity["generation"]["seed"], **({THINKING: OFF} if identity.get(THINKING) == OFF else {}), **documents.load_of(identity), **lcb.where(identity),
            **({ESCALATION: {"ceiling_tokens": identity[ESCALATION]["ceiling_tokens"], **({"limits": identity[ESCALATION]["ladder"]} if "ladder" in identity[ESCALATION]
                                                                                             else {"factor": identity[ESCALATION]["factor"]})}} if ESCALATION in identity else {})}


def _regrade_inspect(home: Path, private: Path, scratch: Path, panel: Mapping[str, Any], label: str,
                     identity: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Run the whole upstream task again on the saved replies, so its own parser reads them again.

    `inspect score` would not do: for multiple choice it trusts marks made during the run.
    """
    cap, saved = identity["limits"]["output_tokens_per_item"], _log_of(panel).latest_log(private / "harness")
    logs, request = scratch / "harness", _asked(identity)
    (scratch / ".env").write_text("")
    before = ingest(private / "harness", label, panel, [], cap)
    # A tau2 conversation is dozens of replies, and the harness runs every tool call of it again. Its limit grows with what was saved.
    allowed = tau2.regrade_seconds(before) if panel["benchmark"] in tau2.BENCHMARKS else 900
    with _OWN[panel["benchmark"]].replay(saved) if panel["benchmark"] in _OWN else _replay(inspect_log.saved_replies(saved)) as base:
        _offline(harness_command(home, request, panel, base, scratch, logs, generate=identity["harness"]["generate"] if panel["benchmark"] in tau2.BENCHMARKS else None),
                 harness_env(home, scratch, _inspect_env(home, panel, base, scratch)), scratch, "the harness could not regrade the saved replies", allowed)
    items = ingest(logs, label, panel, [], cap)
    if [item.get("reply_sha256") for item in items] != [item.get("reply_sha256") for item in before]:
        raise RescoreError("regrading did not see the saved replies", REGRADE_CONTRADICTED)
    return [item["scores"] or {} for item in items]


def _regrade_evalscope(home: Path, private: Path, scratch: Path, panel: Mapping[str, Any], label: str,
                       identity: Mapping[str, Any], *, fresh_reviews: bool = False,
                       validate_reviews: Optional[Callable[[Path], None]] = None) -> List[Dict[str, Any]]:
    if lcb.applies(panel):  # the harness would run the saved programs here, outside a sandbox. sandbox.regrade is their only way
        raise HarnessError(lcb.REFUSED)
    work, dataset, rows = scratch / "harness", scratch / "dataset", read_rows(home, panel)
    if fresh_reviews:
        shutil.copytree(private / "harness/predictions", work / "predictions")
    else:
        shutil.copytree(private / "harness", work)
    # The answers to grade against come from the pinned dataset, never from the copy in the run's own folder.
    dataset.mkdir(mode=0o700)
    _write_dataset(home, dataset, panel, rows)
    request = _asked(identity)
    _offline(harness_command(home, request, panel, _closed_base(), dataset, work, reuse=True, rescore=True),
             harness_env(home, scratch), scratch, "the harness could not regrade the saved replies")
    replies = [{path.name: _sha256_file(path) for path in _native_files(folder, "predictions", label, panel["benchmark"])}
               for folder in (work, private / "harness")]
    if replies[0] != replies[1]:
        raise RescoreError("regrading changed the saved replies", REGRADE_CONTRADICTED)
    if validate_reviews is not None:
        validate_reviews(work)
    return [item["scores"] or {} for item in ingest(work, label, panel, rows, identity["limits"]["output_tokens_per_item"])]


def _pilot_author_rows(path: Path) -> List[Dict[str, Any]]:
    """A completed official grade file must decode in full, unlike interrupted logs."""
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError
        return obj

    def invalid_constant(_):
        raise ValueError

    rows = []
    try:
        with path.open("r", encoding="utf-8", newline="\n") as stream:
            for line in stream:
                row = json.loads(line, object_pairs_hook=unique, parse_constant=invalid_constant)
                if not isinstance(row, dict):
                    raise ValueError
                rows.append(row)
    except (ValueError, RecursionError, OSError):
        raise HarnessError("invalid IFBench official grade file") from None
    return rows


def _check_author_output(output: dict, row: dict, answer: str) -> None:
    """Bind the pinned IFBench OutputExample to the exact answer and ordered rules."""
    flags = output.get("follow_instruction_list")
    rules = row.get("instruction_id_list")
    if (output.get("response") != answer or not isinstance(rules, list) or not rules
            or output.get("instruction_id_list") != rules or not isinstance(flags, list)
            or len(flags) != len(rules) or any(type(flag) is not bool for flag in flags)
            or output.get("follow_all_instructions") is not all(flags)):
        raise HarnessError("invalid IFBench author grade")


def _authors_grades(home: Path, private: Path, scratch: Path, panel: Mapping[str, Any], label: str) -> Dict[str, List[float]]:
    """IFBench only: Ai2's own evaluation script, unchanged, on the same replies."""
    scorer = home / "scorers" / panel["benchmark"]
    rows = read_rows(home, panel)
    saved = {row["index"]: row for path in _native_files(private / "harness", "predictions", label, panel["benchmark"]) for row in _jsonl(path)}
    (scratch / "input.jsonl").write_text("".join(map(_canonical_row, rows)), encoding="utf-8")
    def answer(place: int) -> str:
        """The saved answer, or none for an item without a usable reply. The run gave such an item no grade, so nothing is compared for it."""
        try:
            return _reply(saved[place])[0]
        except (LookupError, TypeError, AttributeError):
            return ""

    (scratch / "replies.jsonl").write_text("".join(
        json.dumps({"prompt": row["prompt"], "response": answer(i)}) + "\n" for i, row in enumerate(rows)), encoding="utf-8")
    _offline([str(home / "venv/bin/python"), str(scorer / "run_eval.py"), "--input_data", str(scratch / "input.jsonl"),
              "--input_response_data", str(scratch / "replies.jsonl"), "--output_dir", str(scratch / "official")],
             harness_env(home, scratch), scratch, "the authors' scorer failed")
    grades = {}
    for metric, name in (("prompt_level_strict", "strict"), ("prompt_level_loose", "loose")):
        path = scratch / "official" / ("replies-eval_results_%s.jsonl" % name)
        graded = _pilot_author_rows(path) if panel.get("panel_id") == IFBENCH_PILOT else _jsonl(path)
        if [row["prompt"] for row in graded] != [row["prompt"] for row in rows]:
            raise HarnessError("the authors' scorer did not return every item")
        if panel.get("panel_id") == IFBENCH_PILOT:
            for i, output in enumerate(graded):
                _check_author_output(output, rows[i], _reply(saved[i])[0])
        grades[metric] = [float(row["follow_all_instructions"]) for row in graded]
    return grades


# Command line --------------------------------------------------------------------------------

def add_arguments(parser: argparse.ArgumentParser) -> None:
    actions = parser.add_subparsers(dest="harness_action", required=True)
    recovery = actions.add_parser("recover-prefix", help="Read a frozen first Spark pilot copy after exit. No execution.")
    recovery.add_argument("--frozen", type=Path, required=True)
    recovery.add_argument("--packet-a", type=Path, required=True)
    recovery.add_argument("--dataset", type=Path, required=True, help="Separate copy of the pinned IFBench_test.jsonl")
    recovery.add_argument("--propose-extra-seconds", type=int, help="Preview an explicit extension without granting it.")
    component = actions.add_parser("component", help="List index coverage, plan a panel or inspect saved results.")
    component.add_argument("--panel", help="Pinned panel ID. Omit to see the draft and open decisions.")
    component.add_argument("--request-file", type=Path, help="Check a run's request file against the panel, for panels that are started from one. Starts nothing.")
    component.add_argument("--output", type=Path, help="Inspect a private Runner output folder.")
    component.add_argument("--advance", action="store_true", help="Request one attempt, subject to admission.")
    component.add_argument("--setups", type=Path)
    component.add_argument("--packet-a", type=Path)
    preview = actions.add_parser("plan", help="Preview a private benchmark plan offline. Does not queue or run it.")
    preview.add_argument("--panel", required=True, help="Planned panel ID, currently ifbench-all-pilot-v1.")
    preview.add_argument("--setups", type=Path, help="Check a local experimental setup and its files.")
    preview.add_argument("--packet-a", type=Path, help="Match the local setup to a verified Packet A CUDA archive.")
    preview.add_argument("--check-data", action="store_true", help="Verify the already prepared dataset.")
    ready = actions.add_parser("prepare", help="Download and verify the pinned harness. The only step that uses the network.")
    ready.add_argument("--harness", choices=("evalscope", "inspect", "aiperf", automation.HARNESS, "all"), default="all",
                       help="all: every harness but automation, which needs Python 3.13 and is prepared when it is named.")
    ready.add_argument("--python", help="Python 3.11 to 3.13 to build the harness environment with.")
    ready.add_argument("--scicode", action="store_true", help="Also fetch SciCode (1 GB) and build its test container. Needs Docker.")
    ready.add_argument("--livecodebench", action="store_true", help="Also build the container that LiveCodeBench's programs are tested in. Needs Docker. Not needed on macOS, which has a sandbox of its own.")
    ready.add_argument("--data", action="append", default=[], choices=("openai_mrcr", documents.BENCHMARK, "cuad"), help="Also fetch this large dataset (MRCR: 191 MB, LongBench v2: 466 MB, CUAD contracts: 40 MB).")
    ready.add_argument("--panel", action="append", default=[], help="Also fetch the one large file that this panel is drawn from.")
    execute = actions.add_parser("run", help="Run one request against a real local model server.")
    execute.add_argument("--request-file", required=True)
    execute.add_argument("--output", required=True, help="A new folder, or the folder of the run to resume.")
    execute.add_argument("--resume", action="store_true", help="Continue an interrupted run with identical settings.")
    regrade = actions.add_parser("rescore", help="Regrade a finished run offline, without a model server.")
    regrade.add_argument("--output", required=True)
    load = actions.add_parser("check-load", help="Compare one setup's document answers asked one at a time with those asked at a load. Asks no model.")
    load.add_argument("--alone", required=True, metavar="RUN", help="Folder of the run at concurrency 1.")
    load.add_argument("--loaded", required=True, metavar="RUN", help="Folder of the run of the same setup at the chosen load.")
    load.add_argument("--margin", type=float, required=True, help="The loss you accept, as a fraction, chosen before the runs.")
    load.add_argument("--alpha", type=float, default=0.05, help="Error rate. Divide 0.05 by the number of planned claims.")
    pair = actions.add_parser("compare", help="Compare two finished and regraded runs question by question. Asks no model.")
    pair.add_argument("--comparator", "--reference", nargs="+", required=True, metavar="RUN", help="Folder of the run to compare against, such as Q8. With several seeds, one folder for each.")
    pair.add_argument("--candidate", nargs="+", required=True, metavar="RUN", help="Folder of the other run, such as Q4, with the same seeds.")
    pair.add_argument("--repeat", metavar="RUN", help="A second run of one side's setup. Shows how much changes when nothing was changed.")
    pair.add_argument("--margin", type=float, required=True, help="The loss you accept, as a fraction, chosen before the runs. 0.03 is 3 points.")
    pair.add_argument("--alpha", type=float, default=0.05, help="Error rate. Divide 0.05 by the number of planned claims.")
    curve = actions.add_parser("check-curve", help="Check a run's completion curve against a real run of the same setup at a smaller limit. Asks no model.")
    curve.add_argument("--longer", required=True, metavar="RUN", help="Folder of the run with the larger limit.")
    curve.add_argument("--shorter", required=True, metavar="RUN", help="Folder of the run with the smaller limit.")


def command(args: argparse.Namespace) -> int:
    cache = default_cache()
    say = lambda line: print(line, file=sys.stderr, flush=True)  # noqa: E731 - progress only; results go to stdout
    try:
        if args.harness_action == "recover-prefix":
            from . import ifbench_recovery
            try:
                result = ifbench_recovery.inspect(args.frozen, args.packet_a, args.dataset)
                if args.propose_extra_seconds is not None:
                    result["proposal"] = ifbench_recovery.proposal(result, args.propose_extra_seconds)
            except (OSError, RuntimeError, ValueError, LookupError, TypeError, AttributeError):
                print("Frozen evidence did not reconcile. Preserve all files. Do not retry.", file=sys.stderr)
                return 2
            print(json.dumps(result, indent=2, sort_keys=True))
            return 3 if result["ambiguous_draw"] else 0
        if args.harness_action == "component":
            from . import public_benchmark_plans
            try:
                bundle = public_benchmark_plans.component(args, cache)
            except (OSError, RuntimeError, ValueError, LookupError, TypeError, AttributeError, HarnessError):
                print("Component unavailable. Check panel, private inputs and admission. No score exported.", file=sys.stderr)
                return 2
            print(json.dumps(bundle, indent=2, sort_keys=True))
            return 0 if (bundle.get("result") or {}).get("state") not in ("refused", "ambiguous") else 4
        if args.harness_action == "plan":
            from . import public_benchmark_plans
            preview = public_benchmark_plans.plan(args.panel, setups=args.setups, packet_a=args.packet_a,
                                                  cache=cache if args.check_data else None)
            print(json.dumps(preview, indent=2, sort_keys=True))
            return 0
        if args.harness_action == "prepare":
            owner = {item: load_pins()["scorers"][item]["harness"] for item in args.data}
            for item in args.data:
                if args.harness not in (owner[item], "all"):
                    raise HarnessError("--data %s belongs to the %s harness" % (item, owner[item]))
            drawn = {item: load_panel(item)["harness"] for item in args.panel}
            for item in args.panel:
                if args.harness not in (drawn[item], "all"):
                    raise HarnessError("--panel %s belongs to the %s harness" % (item, drawn[item]))
            if args.scicode and args.harness not in ("inspect", "all"):
                raise HarnessError("--scicode belongs to the inspect harness")
            if args.livecodebench and args.harness not in ("evalscope", "all"):
                raise HarnessError("--livecodebench belongs to the evalscope harness")
            names = ["aiperf", "evalscope", "inspect"] if args.harness == "all" else [args.harness]  # Harbor has its own command
            for name in names:
                say("preparing %s" % name)
                home = prepare(cache, args.python, name, tuple(item for item in args.data if owner[item] == name),
                               tuple(item for item in args.panel if drawn[item] == name))
                if args.scicode and name == "inspect":
                    say("preparing scicode")
                    scicode.prepare(cache, home)
                if args.livecodebench and name == "evalscope":
                    say("preparing the sandbox for livecodebench")
                    sandbox.prepare(cache, home)
                if name == automation.HARNESS:
                    automation.prepare(home)
            print(json.dumps({"prepared": names, "panels": sorted(list_panels())}))
            return 0
        if args.harness_action == "rescore":
            result = rescore(Path(args.output), cache)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0 if result["harness_regrade_identical"] and result["authors_scorer_identical"] is not False else 4
        if args.harness_action == "check-load":
            from . import public_harness_load  # here, because it builds on this module
            print(json.dumps(public_harness_load.run(Path(args.alone), Path(args.loaded), args.margin, args.alpha), indent=2, sort_keys=True))
            return 0
        if args.harness_action in ("compare", "check-curve"):
            from . import public_harness_compare  # here, because it builds on this module
            found = (public_harness_compare.run(args.comparator, args.candidate, args.margin, args.alpha, args.repeat) if args.harness_action == "compare"
                     else public_harness_compare.check_curve(args.longer, args.shorter))
            print(json.dumps(found, indent=2, sort_keys=True))
            return 0
        try:
            payload = _load(Path(args.request_file))
        except (OSError, ValueError) as error:
            raise HarnessError("could not read the request file: %s" % error) from None
        report = run(payload, Path(args.output), cache, resume=args.resume, say=say)
    except (HarnessError, RuntimeError, OSError) as error:
        print("error: %s" % error, file=sys.stderr)
        return 2
    except (ValueError, LookupError, TypeError, AttributeError) as error:
        print("error: a saved or harness file has an unexpected shape (%s)" % type(error).__name__, file=sys.stderr)
        return 2
    print(json.dumps({key: report[key] for key in ("state", "evidence_tier", "diagnostic", lcb.FIELD, "grade_integrity", "thinking", kv_cache.FIELD, "summary", ESCALATION, "caveats", "no_score", "load", "observed") if key in report}, indent=2, sort_keys=True))
    return EXIT_CODES[report["state"]]
