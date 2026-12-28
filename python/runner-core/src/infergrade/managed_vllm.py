"""Experimental: start, inspect and stop the one pinned vLLM container for a speed or quality run.

Linux with NVIDIA cards only. The request names typed options, never a command. The container
sees the model folder read-only, the chosen cards and one loopback port. What the server then
says about itself must match the request, and the cards must show its processes, or there is
no measurement. See docs/endpoint_performance.md.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import stat
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple
import urllib.parse
import uuid

from . import artifacts, public_harness as lane
from .cuda import version_at_least
from .paths import runner_root
from .tls import verified_https_context

MODE = "managed_vllm"
RUN_LABEL, LOCK_LABEL = "infergrade.vllm-run", "infergrade.vllm-lock"
PROMPT_ROOM = 2048  # tokens a request may need besides its reply; documents need more, see endpoint_performance
LOAD_SECONDS = 1800
_COMMIT = re.compile(r"[0-9a-f]{40}")
_REPOSITORY = re.compile(r"[A-Za-z0-9][\w.-]{0,95}/[A-Za-z0-9][\w.-]{0,95}")
# Weights as safetensors, plus settings and tokenizer. No Python and no pickles, which could run code.
_PARSER = re.compile(r"[a-z0-9_]{1,40}")  # a name, never a file; vLLM refuses names it does not know
_MODEL_FILE = re.compile(r"[A-Za-z0-9][\w.-]{0,199}\.(safetensors|json|jinja|txt|model|tiktoken)")

# Why a server failed, each with the text in the log that shows it. The first match wins, because
# one failure often causes others. The wording comes from vLLM v0.35.0, Docker and NVIDIA's toolkit.
FAILURES = {
    "driver_too_old": "the NVIDIA driver is older than Runner or the image accepts",
    "gpu_container_support_missing": "Docker cannot pass NVIDIA cards to a container; install the NVIDIA Container Toolkit",
    "image_missing": "the pinned image is not on this machine",
    "docker_unavailable": "Docker is missing or does not answer",
    "unsupported_architecture": "this vLLM release does not support the model's architecture",
    "format_not_offered": "config.json names an FP4 format or describes 4-bit floating-point numbers; NVIDIA reports wrong results for one such format, NVFP4, in this image's CUDA version, so none is offered",
    "unsupported_option": "vLLM does not accept one of the options for this model",
    "context_longer_than_the_model_allows": "the model was not made for a context this long",
    "context_does_not_fit": "the memory left beside the weights cannot hold one full context",
    "context_too_small": "a question and its reply do not fit in the context",
    "out_of_memory_at_load": "the cards ran out of memory while loading",
    "out_of_memory_while_running": "the cards ran out of memory during the run",
    "out_of_system_memory": "the machine ran out of main memory",
    "no_card_in_the_container": "vLLM found no NVIDIA card",
    "not_ready_in_time": "it was not ready in time",
    "exited_while_loading": "it ended while loading",
    "container_died": "the container ended during the run",
    "setting_not_as_requested": "it runs with other settings than requested",
    "cards_not_shown": "nothing shows that it runs on exactly the requested cards",
}
_SIGNS = (
    ("driver_too_old", r"unsatisfied condition: cuda|NVIDIA driver on your system is too old"),
    ("gpu_container_support_missing", r"could not select device driver|unknown or invalid runtime name|nvidia-container-cli: initialization error"),
    ("image_missing", r"No such image|Unable to find image"),
    ("docker_unavailable", r"Cannot connect to the Docker daemon|permission denied while trying to connect to the [Dd]ocker"),
    ("unsupported_architecture", r"Model architectures? .{1,200}? (?:are|is) not supported|Model architectures .{1,200}? failed to be inspected|was supported in vLLM until"),
    ("unsupported_option", r"error: (?:unrecognized arguments|argument )|Unknown quantization method|Quantization method specified in the model config|invalid reasoning parser"),
    ("context_longer_than_the_model_allows", r"User-specified max_model_len \(\d+\) is greater than the derived max_model_len"),
    ("context_does_not_fit", r"To serve at least one request with the model's max seq len"),
    ("out_of_memory", r"CUDA out of memory|OutOfMemoryError|No available memory for the cache blocks|is less than desired GPU memory utilization"),
    ("no_card_in_the_container", r"No CUDA GPUs are available|Failed to infer device type"),
    ("out_of_system_memory", r'container state \{[^\n]*"OOMKilled":true'),
)
# Names in every request that vLLM has no field for. It drops them without a word at its normal log level.
NOT_USED_BY_VLLM = {
    "repeat_penalty": "llama.cpp's name; the same value is sent as repetition_penalty",
    "repeat_last_n": "vLLM has no such window; without a penalty it changes nothing",
    "dry_multiplier": "vLLM has no DRY sampler", "xtc_probability": "vLLM has no XTC sampler", "mirostat": "vLLM has no mirostat sampler",
    "samplers": "vLLM has no sampler order; at temperature 0 it takes the likeliest token",
    "cache_prompt": "reuse is a setting of the server, see prefix_caching"}
# What vLLM's log has to show for each request: every field that SamplingParams prints in the pinned release, in its order.
# Any other value, field or order is another sampler. Sending temperature 0 makes it fix top_p, top_k and min_p itself.
_GREEDY: Dict[str, Any] = {
    "n": 1, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "temperature": 0.0, "watermarking": None, "top_p": 1.0, "top_k": 0, "min_p": 0.0,
    "seed": lane.SEED, "stop": [], "stop_token_ids": [], "bad_words": [], "thinking_token_budget": None, "include_stop_str_in_output": False, "ignore_eos": False,
    "max_tokens": None,  # the reply limit of the run
    "min_tokens": 0, "logprobs": None, "prompt_logprobs": None, "skip_special_tokens": True, "spaces_between_special_tokens": True, "structured_outputs": None, "extra_args": None}
LEAST_TEMPERATURE = 0.01  # sampling_params.py: vLLM raises any other temperature above 0 to this
# The same for a request that samples. Another order than llama-server's is another distribution wherever the temperature is not 1.
NOT_USED_WHEN_SAMPLING = {
    **NOT_USED_BY_VLLM,
    "repeat_last_n": "vLLM has no such window: a penalty looks at the whole prompt and reply, where llama-server looks at the last tokens",
    "samplers": "vLLM takes no order: penalties, temperature, min-p, then top-k and top-p. Runner has llama-server apply the temperature last"}
# What that line leaves out although it can change a reply, and what neither the log nor the counters say.
NOT_IN_THE_LOG = {
    "logit_bias, allowed_token_ids, repetition_detection and trace_decode_token_ids": "vLLM does not print them. Runner asks for none of them",
    "end tokens": "vLLM adds those the model's own files name after it has written the line",
    "tokens of one request": "with Runner's options the log has no count per ID, so tokens are checked in total only",
    "question of one request": "the line does not hold it. The ID ties a saved reply to a request, not the request to its question"}

# The keeper owns the container. It ends it when Runner closes the pipe or dies, also before the
# container exists, and it is in its own session, so Ctrl-C in the terminal never reaches it.
_KEEPER = (
    "import os,subprocess,sys,threading\n"
    "name,command=sys.argv[1],sys.argv[2:]\n"
    "quiet={'stdout':subprocess.DEVNULL,'stderr':subprocess.DEVNULL}\n"
    "def docker(*a,**k):\n"
    "  try: subprocess.run([command[0],*a],stdin=subprocess.DEVNULL,timeout=60,**(k or quiet))\n"
    "  except (OSError,subprocess.SubprocessError): pass\n"
    "client=subprocess.Popen(command,stdin=subprocess.DEVNULL,start_new_session=True)\n"
    "def leash():\n"
    "  sys.stdin.buffer.read(); docker('stop','-t','20',name)\n"
    "  for _ in range(30):\n"
    "    if client.poll() is not None: return\n"
    "    docker('rm','-f','-v',name)\n"
    "    try: client.wait(2)\n"
    "    except subprocess.TimeoutExpired: pass\n"
    "  client.kill()\n"
    "threading.Thread(target=leash,daemon=True).start()\n"
    "code=client.wait()\n"
    "docker('inspect','--format','infergrade: container state {{json .State}}',name,stderr=subprocess.DEVNULL)\n"
    "docker('rm','-f','-v',name); docker('network','rm',name)\n"
    "os._exit(code if code>=0 else 128-code)\n"
)


class ServerFailure(lane.HarnessError):
    """A refusal with a fixed `code`, so that a caller need not read the sentence."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__("the vLLM server cannot be used (%s): %s%s" % (code, FAILURES[code], detail and "; " + detail))
        self.code = code


def load_pin() -> Dict[str, Any]:
    return lane._load(runner_root() / "runtime" / "vllm_container.json")


def image_reference(pin: Mapping[str, Any]) -> str:
    return "%s@%s" % (pin["image"], pin["digest"])


def image_ids(pin: Mapping[str, Any]) -> List[str]:
    """Docker names an image by its settings or, with the newer image store, by its manifest. Each fixes every byte."""
    return [pin["config_digest"], pin["digest"], pin["index_digest"]]


# Request ----------------------------------------------------------------------------------------

def validate(model: Any, server: Any) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return checked copies. Every option is typed. There is no place for a command, a path inside the container or an environment variable."""
    pin = load_pin()
    model = lane._exact(model, "model", {"label": str, "repository": str, "revision": str, "folder": str, "files": dict})
    server = lane._exact(server, "server", {"mode": str, "cards": list, "format": str, "context_tokens": int, "max_sessions": int,
                                            "memory_share": float, "prefix_caching": bool}, {"reasoning_parser": str})
    if not lane._LABEL.fullmatch(model["label"]):
        raise lane.HarnessError("model.label may use letters, digits, dots, dashes and underscores only")
    if not _REPOSITORY.fullmatch(model["repository"]) or not _COMMIT.fullmatch(model["revision"]):
        raise lane.HarnessError("model.repository must be a Hugging Face name like org/model, and model.revision a full commit")
    if not os.path.isabs(model["folder"]) or re.search(r'[,"\r\n]', model["folder"]):
        raise lane.HarnessError("model.folder must be an absolute path without commas, quotes or line breaks")
    files = model["files"]
    if not all(_MODEL_FILE.fullmatch(name) and type(digest) is str and lane._SHA256.fullmatch(digest) for name, digest in files.items()):
        raise lane.HarnessError("model.files must map plain file names (safetensors, JSON, Jinja, tokenizer) to lowercase SHA-256 digests")
    if "config.json" not in files or not any(name.endswith(".safetensors") for name in files):
        raise lane.HarnessError("model.files needs config.json and the safetensors files")
    cards = server["cards"]
    if any(type(card) is not int or not 0 <= card <= 15 for card in cards) or sorted(set(cards)) != cards or len(cards) not in (1, 2, 4, 8):
        raise lane.HarnessError("server.cards must be 1, 2, 4 or 8 increasing card numbers as nvidia-smi counts them")
    if server["format"] not in pin["formats"]:
        raise lane.HarnessError("server.format must be one of: %s" % ", ".join(pin["formats"]))
    if not 512 <= server["context_tokens"] <= 1_048_576 or not 1 <= server["max_sessions"] <= 256:
        raise lane.HarnessError("server.context_tokens or server.max_sessions is out of range")
    if not 0.1 <= server["memory_share"] <= 0.98 or round(server["memory_share"], 2) != server["memory_share"]:
        raise lane.HarnessError("server.memory_share must be between 0.1 and 0.98, with at most two decimals")
    if "reasoning_parser" in server and not _PARSER.fullmatch(server["reasoning_parser"]):
        raise lane.HarnessError("server.reasoning_parser must be the name of one of vLLM's own parsers, such as qwen3")
    return model, server


def weights_sha256(model: Mapping[str, Any]) -> str:
    """One digest for all weight files, whatever they are called."""
    return lane._digest(sorted(digest for name, digest in model["files"].items() if name.endswith(".safetensors")))


# This machine -------------------------------------------------------------------------------------

def _environment() -> Dict[str, str]:
    """For the Docker command. None of it enters the container."""
    keep = ("HOME", "DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG", "DOCKER_CERT_PATH", "DOCKER_TLS_VERIFY", "XDG_RUNTIME_DIR")
    return lane._base_env({key: os.environ[key] for key in keep if key in os.environ})


def _docker(*arguments: str, timeout: float = 60) -> "subprocess.CompletedProcess[str]":
    try:
        return subprocess.run(["docker", *arguments], env=_environment(), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        raise ServerFailure("docker_unavailable") from None


def owner_of(cache: Path) -> str:
    """Names this cache folder on this machine. Two machines or containers that share one Docker can have the same path, but not the same random file and host name.

    Call it with the benchmark lock held.
    """
    path = cache / "vllm-owner"
    if not path.is_file() or len(path.read_bytes()) != 32:  # also after a write that was cut short
        path.write_text(uuid.uuid4().hex, encoding="utf-8")
    return lane._digest([path.read_text(encoding="utf-8"), platform.node()])[:16]


def clean_up(label: str, value: str) -> bool:
    """Remove the containers and networks that carry this label, and nothing else. True if none is left."""
    left = []
    with contextlib.suppress(ServerFailure):
        for listing, remove in ((("ps", "-aq"), ("rm", "-f", "-v")), (("network", "ls", "-q"), ("network", "rm"))):
            find = (*listing, "--filter", "label=%s=%s" % (label, value))
            found = _docker(*find).stdout.split()
            if found:
                _docker(*remove, *found)
            left.append(_docker(*find))
    return len(left) == 2 and not any(answer.returncode or answer.stdout.split() for answer in left)


def cards_here() -> List[Dict[str, Any]]:
    """The cards as nvidia-smi numbers them, which is also how the container toolkit does."""
    fields = ("index", "uuid", "name", "driver_version", "memory.total")
    rows = [[part.strip() for part in line.split(",")] for line in
            lane._output("nvidia-smi", "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits").splitlines()]
    return [dict(zip(fields, row)) for row in rows if len(row) == len(fields) and row[0].isdigit()]


def _on_cards() -> List[Tuple[str, str, Optional[int]]]:
    """(card, process, MiB) of every program that computes on a card. MiB is None if the driver does not say."""
    rows = [[part.strip() for part in line.split(",")] for line in
            lane._output("nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits").splitlines()]
    return [(row[0], row[1], int(row[2]) if row[2].isdigit() else None) for row in rows if len(row) == 3]


def check_files(model: Mapping[str, Any]) -> None:
    """The folder holds exactly the named files, with exactly the named bytes."""
    folder = Path(model["folder"])
    if folder.is_symlink() or not folder.is_dir():
        raise lane.HarnessError("the model folder is missing or is a link")
    found = {entry.name: entry for entry in os.scandir(folder)}
    if set(found) != set(model["files"]) or not all(entry.is_file(follow_symlinks=False) for entry in found.values()):
        raise lane.HarnessError("the model folder must hold exactly the files in model.files, as plain files and not links; make it with --prepare-vllm")
    if not stat.S_IMODE(folder.stat().st_mode) & 0o005 == 0o005 or not all(entry.stat().st_mode & stat.S_IROTH for entry in found.values()):
        raise lane.HarnessError("the model folder and its files must be readable by everyone, because the server runs as another user")
    wrong = sorted(name for name, digest in model["files"].items() if lane._sha256_file(folder / name) != digest)
    if wrong:
        raise lane.HarnessError("these model files are not the requested ones: %s" % ", ".join(wrong))


def _quantizations(settings: Any) -> Iterator[Dict[str, Any]]:
    """Every description of quantization in config.json. Models with several parts have more than one place for it."""
    for key, value in settings.items() if isinstance(settings, dict) else ():
        if key in ("quantization_config", "compression_config") and isinstance(value, dict) and value:
            yield value
        else:
            yield from _quantizations(value)


def _four_bit_floats(part: Any) -> bool:
    """Whether any level names an FP4 format, such as NVFP4 or MXFP4, or describes 4-bit floats."""
    if isinstance(part, dict):
        return str(part.get("type")).lower() == "float" and _number(part.get("num_bits")) == 4 or any(map(_four_bit_floats, (*part, *part.values())))
    return any(map(_four_bit_floats, part)) if isinstance(part, list) else isinstance(part, str) and "fp4" in part.lower()


def weight_format(model: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """How config.json says the weights are stored. None if it describes no quantization."""
    try:
        sections = list(_quantizations(lane._load(Path(model["folder"]) / "config.json")))
    except (OSError, ValueError, RecursionError):
        raise lane.HarnessError("the model's config.json cannot be read") from None
    if not sections:
        return None
    groups = [group for found in sections if isinstance(found.get("config_groups"), dict) for group in found["config_groups"].values() if isinstance(group, dict)]

    def name(value: Any) -> str:  # these words come from a stranger's file
        return value if isinstance(value, str) and re.fullmatch(r"[\w.-]{1,40}", value) else "other"
    stored = [group["weights"] for group in groups if isinstance(group.get("weights"), dict)] or [{"num_bits": found["bits"]} for found in sections if "bits" in found]
    return {"methods": sorted({name(found.get("quant_method")) for found in sections}), "formats": sorted({name(part["format"]) for part in (*sections, *groups) if part.get("format")}),
            "weight_types": sorted({"%s%s" % (name(one.get("type", "int")), _number(one.get("num_bits")) or "?") for one in stored}),
            "four_bit_floats": _four_bit_floats(sections)}


def check_machine(request: Mapping[str, Any], owner: str) -> List[Dict[str, Any]]:
    """Refuse before anything starts. Returns the requested cards. Call it with the benchmark lock held."""
    pin = load_pin()
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "amd64"):
        raise lane.HarnessError("managed vLLM needs Linux on x86-64 with NVIDIA cards")
    _check_docker(pin)
    # Whoever holds the lock is alone, so a container with its label was left by a Runner and a keeper that were both killed.
    if not clean_up(LOCK_LABEL, owner):
        raise lane.HarnessError("a vLLM container of an earlier run could not be removed")
    known = {int(card["index"]): card for card in cards_here()}
    missing = [card for card in request["server"]["cards"] if card not in known]
    if missing:
        raise lane.HarnessError("nvidia-smi does not list card %s" % ", ".join(map(str, missing)))
    cards = [known[card] for card in request["server"]["cards"]]
    _check_driver(pin, cards)
    busy = {card for card, _process, _memory in _on_cards()}
    if any(card["uuid"] in busy for card in cards):
        raise lane.HarnessError("not started: another program is computing on a requested card")
    check_files(request["model"])
    if (weight_format(request["model"]) or {}).get("four_bit_floats"):
        raise ServerFailure("format_not_offered")
    return cards


def _check_docker(pin: Mapping[str, Any]) -> None:
    if _docker("version", "--format", "{{.Server.Version}}").returncode:
        raise ServerFailure("docker_unavailable")
    image = _docker("image", "inspect", "--format", "{{.Id}}", image_reference(pin))
    if image.returncode:
        raise ServerFailure("image_missing" if "no such image" in image.stderr.lower() else "docker_unavailable", "run --prepare-vllm first")
    if image.stdout.strip() not in image_ids(pin):
        raise ServerFailure("image_missing", "Docker has another image under that name")


def _check_driver(pin: Mapping[str, Any], cards: Sequence[Mapping[str, Any]]) -> None:
    # Drivers from R610 on print "CUDA UMD Version".
    offered = re.search(r"CUDA (?:UMD )?Version:\s*([\d.]+)", lane._output("nvidia-smi"))
    if not offered or not version_at_least(offered.group(1), pin["minimum_driver_cuda"]) \
            or not all(version_at_least(card["driver_version"], pin["minimum_driver"]) for card in cards):
        raise ServerFailure("driver_too_old", "Runner asks for driver %s or newer, which offers CUDA %s; this limit is Runner's own and cautious, see docs/endpoint_performance.md"
                            % (pin["minimum_driver"], pin["minimum_driver_cuda"]))


# Container ----------------------------------------------------------------------------------------

def gpu_option(cards: Sequence[Mapping[str, Any]]) -> List[str]:
    return ["--gpus", '"device=%s"' % ",".join(card["uuid"] for card in cards)]  # the quotes are part of Docker's syntax


def serve_options(request: Mapping[str, Any]) -> List[str]:
    """vLLM's own options. Runner fills in values and nothing else."""
    server = request["server"]
    options = ["/model", "--served-model-name", request["model"]["label"], "--host", "0.0.0.0", "--port", "8000",
               "--max-model-len", str(server["context_tokens"]), "--max-num-seqs", str(server["max_sessions"]),
               "--gpu-memory-utilization", str(server["memory_share"]), "--tensor-parallel-size", str(len(server["cards"])),
               "--dtype", load_pin()["formats"][server["format"]]["dtype"], "--load-format", "safetensors",
               "--model-impl", "vllm",  # or an unknown architecture would silently run on another, slower implementation
               "--generation-config", "vllm",  # or sampling defaults from the model folder would fill what a request leaves out
               "--enable-prefix-caching" if server["prefix_caching"] else "--disable-prefix-caching",
               "--enable-prompt-tokens-details",  # without it nobody sees how much of a prompt was reused
               "--enable-log-requests", "--enable-tokenizer-info-endpoint"]
    return options + (["--reasoning-parser", server["reasoning_parser"]] if "reasoning_parser" in server else [])


def run_command(request: Mapping[str, Any], cards: Sequence[Mapping[str, Any]], port: int, name: str, labels: Sequence[str]) -> List[str]:
    """One loopback port, the cards, the model folder. No host network, socket, credential or extra capability.

    The network hands out no way back from outside this machine, and the name server does not exist.
    """
    offline = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1", "NO_COLOR": "1", "VLLM_LOGGING_LEVEL": "INFO",
               "VLLM_LOG_STATS_INTERVAL": "1",  # seconds. Its log then shows how many requests really ran at once; every 10 would miss short ones
               # Docker copies proxies from the user's settings into every container, and those can hold passwords.
               **{key: "" for proxy in ("http_proxy", "https_proxy", "ftp_proxy", "all_proxy") for key in (proxy, proxy.upper())}}
    # Wide limits, so that a runaway server is stopped, and named by Docker, before it takes the machine down.
    pin, memory = load_pin(), "%db" % (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") * 9 // 10)
    return ["docker", "run", "--name", name, *labels, "--pull", "never", "--platform", pin["platform"], "--init", "--network", name, "--dns", "127.0.0.1",
            "--publish", "127.0.0.1:%d:8000" % port, *gpu_option(cards),
            "--mount", "type=bind,source=%s,target=/model,readonly" % request["model"]["folder"],
            "--user", "2000:0", "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--shm-size", "8g",
            "--pids-limit", "8192", "--memory", memory, "--memory-swap", memory,
            *(part for key, value in offline.items() for part in ("--env", "%s=%s" % (key, value))),
            image_reference(pin), *serve_options(request)]


@contextlib.contextmanager
def container(request: Mapping[str, Any], cards: Sequence[Mapping[str, Any]], port: int, log: Path, owner: str) -> Iterator[SimpleNamespace]:
    """The running server. On the way out `stopped` says whether Docker confirms that nothing of it is left."""
    run = uuid.uuid4().hex
    name = "infergrade-vllm-" + run[:12]
    labels = ["--label", "%s=%s" % (RUN_LABEL, run), "--label", "%s=%s" % (LOCK_LABEL, owner)]
    server = SimpleNamespace(name=name, cards=list(cards), poll=lambda: None, stopped=None)
    try:
        # Without masquerading an answer from outside cannot find its way back. Publishing on loopback still works.
        if _docker("network", "create", *labels, "--opt", "com.docker.network.bridge.enable_ip_masquerade=false", name).returncode:
            raise lane.HarnessError("Docker could not create a network for the server")
        with log.open("ab") as handle:
            keeper = subprocess.Popen([sys.executable, "-I", "-c", _KEEPER, name, *run_command(request, cards, port, name, labels)], env=_environment(),
                                      stdin=subprocess.PIPE, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        server.poll = keeper.poll
        try:
            yield server
        finally:
            with contextlib.suppress(OSError):
                keeper.stdin.close()
            keeper.wait()
    finally:
        server.stopped = clean_up(RUN_LABEL, run)
        if not server.stopped:  # said here, because a server that is refused at load leaves no report
            print("warning: Docker did not confirm that the vLLM container is gone. It may still hold the cards. To remove it: docker rm -f %s; docker network rm %s" % (name, name),
                  file=sys.stderr, flush=True)


def still_as_requested(request: Mapping[str, Any], seen: Mapping[str, Any]) -> bool:
    """The same checks again, for the look at the end."""
    try:
        check_settings(request, seen)
    except ServerFailure:
        return False
    return True


def wait_ready(base: str, server: Any, stop: Any, deadline: float, log: Path, tick: Callable[[], None] = lambda: None) -> None:
    while True:
        tick()
        if stop.reason:
            raise lane.HarnessError("interrupted while the server was starting")
        if server.poll() is not None:
            raise ServerFailure(diagnose(_text(log), loading=True), "see private/server.log")
        with contextlib.suppress(Exception):
            lane._http_json(base + "/models", timeout=2)
            return
        if time.monotonic() > deadline:
            raise ServerFailure("not_ready_in_time")
        time.sleep(0.5)


def _text(log: Path, start: int = 0) -> str:
    return log.read_bytes()[start:].decode("utf-8", errors="replace") if log.is_file() else ""


def diagnose(text: str, loading: bool) -> str:
    """The name of a failure. The log can hold paths and prompts, so nothing else is taken from it."""
    for code, sign in _SIGNS:
        if re.search(sign, text):
            return ("out_of_memory_at_load" if loading else "out_of_memory_while_running") if code == "out_of_memory" else code
    return "exited_while_loading" if loading else "container_died"


# What the server says about itself ----------------------------------------------------------------

def _configuration(text: str) -> Dict[str, str]:
    """vLLM's own line about its final settings. Empty unless there is exactly one."""
    lines = re.findall(r"Initializing a V1 LLM engine \(v([^)\s]+)\) with config: ([^\r\n]*)", text)
    found = {}
    for key in ("model", "speculative_config", "trust_remote_code", "dtype", "max_seq_len", "tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size",
                "quantization", "quantization_config", "kv_cache_dtype", "device_config", "enable_prefix_caching"):
        values = re.findall(r"(?:^|, )%s=([^,]*)" % key, lines[0][1]) if len(lines) == 1 else []
        if len(values) == 1:
            found[key] = values[0].strip("'")
    return {**found, "version": lines[0][0]} if len(lines) == 1 else {}


def from_log(text: str) -> Dict[str, Any]:
    """What an observation takes from single lines of the start-up log, so that a saved one can be held against the same lines. Null is unknown."""
    used, batch = _configuration(text), set(re.findall(r"Chunked prefill is enabled with max_num_batched_tokens=(\d+)", text))
    architecture = re.findall(r"Resolved architecture: (\w+)", text)
    return {"architecture": architecture[-1] if architecture else None, "quantization_method": used.get("quantization"),
            "compute_dtype": (re.findall(r"^(?:torch\.)?(\w{1,20})$", used.get("dtype", "")) or [None])[0],  # for a quantized model the model's own files choose it
            "kv_cache_dtype": used.get("kv_cache_dtype"), "tokens_per_batch": int(batch.pop()) if len(batch) == 1 else None}


def _arguments(text: str) -> Dict[str, Any]:
    """The options as the server understood them."""
    found = re.findall(r"non-default args: (\{[^\r\n]*\})", text)
    with contextlib.suppress(ValueError, SyntaxError):
        parsed = ast.literal_eval(found[0]) if len(found) == 1 else {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def metrics(root: str) -> str:
    with contextlib.suppress(Exception):
        with lane._OPENER.open(root + "/metrics", timeout=10) as response:
            return response.read(16 << 20).decode("utf-8", errors="replace")
    return ""


def counter(text: str, name: str) -> Optional[float]:
    """A total over all its labels. None if the server does not report it."""
    values = re.findall(r"^vllm:%s_total(?:\{[^\n]*\})? ([\d.eE+-]+)$" % name, text, re.MULTILINE)
    return sum(map(float, values)) if values else None


def _cache_settings(text: str) -> Dict[str, str]:
    lines = re.findall(r"^vllm:cache_config_info\{([^\n]*)\} 1(?:\.0)?$", text, re.MULTILINE)
    return dict(re.findall(r'(\w+)="((?:[^"\\]|\\.)*)"', lines[0])) if len(lines) == 1 else {}


def _agreed(*values: Any) -> Any:
    """A value that every source reports alike, else None."""
    return values[0] if all(value == values[0] for value in values) else None


def _number(value: Any, kind: Callable[[Any], Any] = int) -> Any:
    with contextlib.suppress(TypeError, ValueError):
        return kind(value)
    return None


_BOOLEAN = {"True": True, "False": False}


def _used_format(configuration: Mapping[str, str], formats: Mapping[str, Any]) -> Optional[str]:
    """Our name for the weights in use, or vLLM's if it is none we offer. None if the log does not say."""
    if "quantization" not in configuration or "dtype" not in configuration:
        return None
    method, dtype = configuration["quantization"], configuration["dtype"].replace("torch.", "")
    if method == "None":
        return dtype
    return next((name for name, made in formats.items() if method in made["quantization"]), method)


def placement(server: Any) -> List[Dict[str, Any]]:
    """Memory that the container's own processes hold on each card, by nvidia-smi. Empty if nothing shows it."""
    table = _docker("top", server.name, "-eo", "pid").stdout.split()
    held: Dict[str, List[Optional[int]]] = {}
    for card, process, memory in _on_cards():
        if process in table[1:]:
            held.setdefault(card, []).append(memory)
    return [{"card": int(card["index"]), "name": card["name"], "memory_mib": None if None in held[card["uuid"]] else sum(held[card["uuid"]])}  # type: ignore[arg-type]
            for card in cards_here() if card["uuid"] in held]


_COUNT = r"(\d{1,3}(?:,\d{3}){1,4}|\d{1,15})"  # as vLLM prints it, with or without commas


def _capacity(text: str, context: int) -> Tuple[Optional[int], Optional[float]]:
    """Tokens the KV cache holds, and how many requests of `context` tokens that is. Null if the log says it for another length, or says two things."""
    lines = set(re.findall(r"GPU KV cache size:[^\r\n]*", text))
    # The whole rest of the line has to be understood. A torn or garbled one makes the capacity unknown, also beside a good one.
    found = re.fullmatch(r"GPU KV cache size: %s tokens(?:, Maximum concurrency for %s tokens per request: (\d{1,9}(?:\.\d{1,9})?)x)?\s*" % (_COUNT, _COUNT), lines.pop(), re.ASCII) if len(lines) == 1 else None
    if not found:
        return None, None
    tokens, length, times = int(found.group(1).replace(",", "")), found.group(2), float(found.group(3) or 0)
    if not tokens or length and (int(length.replace(",", "")) != context or not times):
        return None, None
    return tokens, times or None


def asked_for(server: Mapping[str, Any]) -> Dict[str, Any]:
    """Every setting that a server has to confirm, with its value. The request chooses some of them, the others are the same for all."""
    pin = load_pin()
    return {"engine_version": pin["engine_version"], "model": "/model", "format": server["format"], "context_tokens": server["context_tokens"], "device": "cuda",
            "cards": len(server["cards"]), "copies_and_stages": 1, "max_sessions": server["max_sessions"], "memory_share": server["memory_share"],
            "prefix_caching": server["prefix_caching"], "reports_reuse": True, "sampler_defaults": "vllm", "implementation": "vllm", "remote_code": False,
            "speculative_decoding": "None", "online_quantization": "None",
            **({"reasoning_parser": server["reasoning_parser"]} if "reasoning_parser" in server else {}), "image": pin["digest"]}


def observe(base: str, request: Mapping[str, Any], server: Any, log: Path) -> Dict[str, Any]:
    """Requested and effective settings side by side, each with its source. Anything the server does not report is null."""
    root, label, asked, pin, text = base[:-3], request["model"]["label"], request["server"], load_pin(), _text(log)
    used, given, info = _configuration(text), _arguments(text), _cache_settings(metrics(root))
    listed: Dict[str, Any] = {}
    template, version, switch = None, None, None
    with contextlib.suppress(Exception):
        listed = next(model for model in lane._http_json(base + "/models")["data"] if model["id"] == label)
    with contextlib.suppress(Exception):
        version = lane._http_json(root + "/version")["version"]
    with contextlib.suppress(Exception):
        chat = lane._http_json(root + "/tokenizer_info")["chat_template"]
        template = hashlib.sha256(chat.encode()).hexdigest() if isinstance(chat, str) else None
    with contextlib.suppress(Exception):
        rendered = [lane._http_json(root + "/tokenize", {"model": label, "messages": [{"role": "user", "content": "x"}],
                                                         "chat_template_kwargs": {"enable_thinking": on}})["tokens"] for on in (False, True)]
        switch = rendered[0] != rendered[1]
    worlds = set(re.findall(r"rank \d+ in world size (\d+) is assigned as", text))  # only the first worker writes this line
    logged = from_log(text)
    start, options, point = "start-up configuration", "options as the server read them", "/v1/models"
    running = _docker("inspect", "--format", "{{.Image}}", server.name).stdout.strip()
    found = {
        "engine_version": (_agreed(version, used.get("version")), start + " and /version"),
        "model": (_agreed(used.get("model"), listed.get("root")), start + " and " + point),
        "format": (_used_format(used, pin["formats"]), start),
        "context_tokens": (_agreed(_number(used.get("max_seq_len")), listed.get("max_model_len")), start + " and " + point),
        "device": (used.get("device_config"), start),
        "cards": (_agreed(_number(used.get("tensor_parallel_size")), _number(worlds.pop()) if len(worlds) == 1 else None), start + " and worker group"),
        "copies_and_stages": (_agreed(_number(used.get("pipeline_parallel_size")), _number(used.get("data_parallel_size"))), start),
        "max_sessions": (given.get("max_num_seqs"), options),
        "memory_share": (_number(info.get("gpu_memory_utilization"), float), "/metrics"),
        "prefix_caching": (_agreed(_BOOLEAN.get(used.get("enable_prefix_caching", "")), _BOOLEAN.get(info.get("enable_prefix_caching", ""))), start + " and /metrics"),
        "reports_reuse": (given.get("enable_prompt_tokens_details"), options),
        "sampler_defaults": (given.get("generation_config"), options),
        "implementation": (given.get("model_impl") if logged["architecture"] and not logged["architecture"].startswith("Transformers") else None, options + " and the resolved architecture"),
        "remote_code": (_BOOLEAN.get(used.get("trust_remote_code", "")), start),
        "speculative_decoding": (used.get("speculative_config"), start),
        "online_quantization": (used.get("quantization_config"), start),
        "reasoning_parser": (given.get("reasoning_parser"), options),
        "image": (pin["digest"] if running in image_ids(pin) else running or None, "docker inspect of the container")}
    cache_tokens, full_contexts = _capacity(text, asked["context_tokens"])
    return {"engine": "vllm", "build": version, "served_model_sha256": lane._digest([listed.get("id"), listed.get("root")]) if listed else None,
            "context_tokens_per_slot": listed.get("max_model_len"), "slots": given.get("max_num_seqs"), "chat_template_sha256": template,
            "gpu_layers_offloaded": None, "gpu_layers_total": None, "thinking_switch": switch,
            "settings": {name: {"requested": wanted, "effective": found[name][0], "source": found[name][1]} for name, wanted in asked_for(asked).items()},
            "placement": placement(server), **logged,
            "weight_format": weight_format(request["model"]),  # from the verified config.json, because the server only names the method
            "weights_gib_per_worker": [float(size) for size in re.findall(r"Model loading took ([\d.]+) GiB", text)],
            # max_sessions reserves nothing. This is how many full contexts really fit at once.
            "kv_cache_tokens": cache_tokens, "full_contexts_that_fit": full_contexts,
            # Reports without this field did not check which length the log meant.
            "full_context_tokens_per_request": asked["context_tokens"] if full_contexts is not None else None,
            # A property of the cards. Without it two cards exchange data through main memory.
            "cards_reach_each_other": None if len(asked["cards"]) == 1 else False if "Custom allreduce is disabled" in text else None}


def check_settings(request: Mapping[str, Any], seen: Mapping[str, Any]) -> None:
    """Refuse a server that does not confirm every requested setting, or is not shown on exactly the requested cards."""
    for name, setting in seen["settings"].items():
        if setting["effective"] is None:
            raise ServerFailure("setting_not_as_requested", "nothing confirms %s" % name)
        if type(setting["effective"]) is not type(setting["requested"]) or setting["effective"] != setting["requested"]:
            raise ServerFailure("setting_not_as_requested", "%s is %s, not %s" % (name, setting["effective"], setting["requested"]))
    if not seen["chat_template_sha256"]:
        raise ServerFailure("setting_not_as_requested", "nothing confirms the model's chat template")
    # Worker logs can arrive in either order. A feasible assignment exists
    # only if matching each worker to a card by increasing size succeeds.
    weights = sorted(seen["weights_gib_per_worker"])
    memory = sorted(card["memory_mib"] or 0 for card in seen["placement"])
    if ([card["card"] for card in seen["placement"]] != request["server"]["cards"]
            or len(weights) != len(memory)
            or any(not 0 < weight * 1024 <= available for weight, available in zip(weights, memory))):
        raise ServerFailure("cards_not_shown")


def record_problem(request: Mapping[str, Any], first: Mapping[str, Any], last: Mapping[str, Any]) -> Optional[str]:
    """Why two saved observations do not show the one server that was asked for. For reports, which can have been changed since: a setting that is missing,
    one with another requested value, and two places that say different things about one property all count."""
    wanted, made = asked_for(request["server"]), load_pin()["formats"][request["server"]["format"]]
    for seen in (first, last):
        if lane._digest({name: setting["requested"] for name, setting in seen["settings"].items()}) != lane._digest(wanted) or not still_as_requested(request, seen):
            return "the server did not confirm the settings"
        told = [seen["engine"], seen["build"], seen["context_tokens_per_slot"], seen["slots"]]
        if lane._digest(told) != lane._digest(["vllm", wanted["engine_version"], wanted["context_tokens"], wanted["max_sessions"]]):
            return "its engine, build, context or sessions are not the confirmed ones"
        # A Runner before this check did not record the number type. That is unknown, not wrong. If only one of the two states lacks it, they differ below.
        if (None if seen["quantization_method"] == "None" else seen["quantization_method"]) not in made["quantization"] \
                or "compute_dtype" in seen and made["dtype"] not in ("auto", seen["compute_dtype"]):
            return "what it says about the weights does not fit the confirmed format"
    # All of it comes from the start-up log or cannot change while the server runs, except the memory in use. Only the probe for the thinking switch may fail at the end.
    states = [{**seen, "placement": [[card["card"], card["name"]] for card in seen["placement"]]} for seen in (first, last)]
    if last.get("thinking_switch", 0) is None:
        states[1]["thinking_switch"] = first["thinking_switch"]
    changed = sorted(name for name in {*first, *last} if name not in first or name not in last or lane._digest(states[0][name]) != lane._digest(states[1][name]))
    return "the server was another one at the end: " + ", ".join(changed) if changed else None


# During the run -----------------------------------------------------------------------------------

def alive(root: str) -> bool:
    """False as soon as the engine behind the web server has died."""
    with contextlib.suppress(Exception):
        with lane._OPENER.open(root + "/health", timeout=30) as response:
            return response.status == 200
    return False


def logged_requests(text: str) -> List[Optional[Tuple[str, str]]]:
    """ID and sampler of every request that vLLM logged for generation. None is a request no client of this run sends."""
    found: List[Optional[Tuple[str, str]]] = []
    for line in text.split("\n"):
        if "Received request " not in line:
            continue
        # Two requests on one line are a torn line. It counts as unexplained and is not read as the harmless half.
        parts = re.search(r"Received request (\S+): params: (.*), lora_request: None\.\s*$", line) if line.count("Received request ") == 1 else None
        if parts and parts.group(1).startswith("tokenize-") and parts.group(2) == "None":
            continue  # Runner's own look at the chat template. It generates nothing
        sampler = re.fullmatch(r"SamplingParams\((.*)\)", parts.group(2)) if parts and parts.group(1).startswith("chatcmpl-") else None
        found.append((parts.group(1), sampler.group(1)) if parts and sampler else None)
    return found


def _sampler(printed: str) -> Optional[Dict[str, Any]]:
    """The printed fields, in order. None if they are not plain values, as with a constraint on the output."""
    with contextlib.suppress(SyntaxError, ValueError, TypeError, RecursionError, MemoryError):
        call = ast.parse("f(%s)" % printed, mode="eval").body
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and not call.args:
            fields = [(word.arg, ast.literal_eval(word.value)) for word in call.keywords]
            if None not in dict(fields) and len(dict(fields)) == len(fields):
                return dict(fields)  # type: ignore[arg-type]
    return None


def sampled(sent: Mapping[str, Any]) -> Dict[str, Any]:
    """What the log has to show for a request with a temperature above 0, from the settings that the harness was given to send."""
    more = sent["extra_body"]
    return {**_GREEDY, "temperature": sent["temperature"], "seed": sent["seed"], "repetition_penalty": more["repetition_penalty"],
            **{name: more[name] for name in ("presence_penalty", "frequency_penalty", "top_p", "top_k", "min_p")}}


def sampler_problem(request: Mapping[str, Any], text: str) -> Optional[str]:
    """Whether every request logged so far used the requested sampler and no other setting: the plain greedy one, unless the request
    holds what `sampled` made of another. It says nothing about completeness."""
    logged, limit, wanted = logged_requests(text), request["reply"]["max_tokens"], request.get("sampler") or _GREEDY
    if not logged:
        return "server_log_does_not_account_for_every_reply"
    for line in logged:
        if line is None:
            return "server_logged_more_than_this_run"
        found = _sampler(line[1])
        if found is None or list(found) != list(_GREEDY):
            return "server_used_another_sampler"
        room = found.pop("max_tokens")
        if any(isinstance(value, bool) != isinstance(wanted[name], bool) or value != wanted[name] for name, value in found.items()) \
                or type(room) is not int or room > limit:
            return "server_used_another_sampler"
        if room < limit:
            return "context_too_small"  # vLLM shortens the reply limit without telling the client
    return None


def accounting_problem(request: Mapping[str, Any], text: str, before: str, after: str, replies: Sequence[Mapping[str, Any]], unanswered: int = 0) -> Optional[str]:
    """The server belongs to this run, so its requests and tokens must be those of the replies: no fewer, and no more.

    `unanswered` counts questions that were or may have been sent and brought no usable reply. Each of them can explain
    one more request and up to one full reply of tokens. Without any, both numbers must match exactly.
    """
    logged, counts = logged_requests(text), [counter(state, "generation_tokens") for state in (before, after)]
    if None in counts:
        return "server_log_does_not_account_for_every_reply"
    made, held = counts[1] - counts[0], sum(row["tokens"] or 0 for row in replies)  # type: ignore[operator]
    if len(logged) < len(replies) or made < held:
        return "server_log_does_not_account_for_every_reply"
    if None in logged or len(logged) > len(replies) + unanswered or made > held + unanswered * request["reply"]["max_tokens"]:
        return "server_logged_more_than_this_run"
    return None


def evidence_problem(request: Mapping[str, Any], text: str, before: str, after: str, replies: Sequence[Mapping[str, Any]], unanswered: int = 0) -> Optional[str]:
    """The final check, over everything the server did. NOT_IN_THE_LOG says what it cannot show."""
    return accounting_problem(request, text, before, after, replies, unanswered) or sampler_problem(request, text)


def preemptions(before: str, after: str) -> Optional[int]:
    """How often vLLM had to throw out a running request to make room. Each one starts over and arrives late."""
    counts = [counter(state, "num_preemptions") for state in (before, after)]
    return None if None in counts else int(counts[1] - counts[0])  # type: ignore[operator]


# Getting the files. The only step that uses the network --------------------------------------------

def _hub_json(url: str) -> Any:
    with artifacts.open_artifact_request(artifacts._request_for_url(url), context=verified_https_context(url), timeout=60) as response:
        return json.loads(response.read(16 << 20))


def needed_files(listing: Sequence[Mapping[str, Any]]) -> Dict[str, Mapping[str, Any]]:
    """Top-level settings and tokenizer files and one set of safetensors. Repositories often hold a second copy of the weights."""
    plain = {entry["path"]: entry for entry in listing if entry.get("type") == "file" and _MODEL_FILE.fullmatch(entry["path"])}
    weights = {name for name in plain if name.endswith(".safetensors")}
    standard = {name for name in weights if re.fullmatch(r"model(-\d{5}-of-\d{5})?\.safetensors", name)}
    kept = {name: entry for name, entry in plain.items() if name not in weights or name in (standard or weights)}
    if "config.json" not in kept or not weights:
        raise lane.HarnessError("the repository has no config.json or no safetensors files at its top level")
    return kept


def _fetch(url: str, target: Path, entry: Mapping[str, Any]) -> str:
    """Stream one file and return its SHA-256. The Hub's own digest has to match: SHA-256 for large files, Git's for small ones."""
    whole, git = hashlib.sha256(), hashlib.sha1(b"blob %d\0" % entry["size"])  # noqa: S324 - Git's own identity, not a security claim
    partial = target.with_name(target.name + ".part")
    with artifacts.open_artifact_request(artifacts._request_for_url(url), context=verified_https_context(url), timeout=120) as response, partial.open("wb") as handle:
        for block in iter(lambda: response.read(1 << 20), b""):
            handle.write(block)
            whole.update(block)
            git.update(block)
    large = (entry.get("lfs") or {}).get("oid")
    if partial.stat().st_size != entry["size"] or (whole.hexdigest() != large if large else git.hexdigest() != entry["oid"]):
        partial.unlink()
        raise lane.HarnessError("%s does not match the digest Hugging Face lists for it" % target.name)
    partial.chmod(0o644)
    partial.replace(target)
    return whole.hexdigest()


def prepare(source: str, folder: Path, say: Callable[[str], None]) -> Dict[str, Any]:
    """Pull the pinned image, fetch one model at one commit, and return the `model` part of a request."""
    repository, _, revision = source.partition("@")
    if not _REPOSITORY.fullmatch(repository) or not _COMMIT.fullmatch(revision):
        raise lane.HarnessError("name the model as org/model@<full commit>")
    folder = folder.resolve()
    if folder.exists() and any(folder.iterdir()):
        raise lane.HarnessError("the model folder is not empty")
    pin = load_pin()
    host = "https://huggingface.co"
    files = needed_files(_hub_json("%s/api/models/%s/tree/%s?recursive=false&limit=1000" % (host, repository, revision)))
    needed = sum(entry["size"] for entry in files.values())
    folder.mkdir(parents=True, exist_ok=True)
    folder.chmod(0o755)
    if shutil.disk_usage(folder).free < needed + 5 * 10**9:
        raise lane.HarnessError("the model needs %.1f GB and 5 GB should stay free" % (needed / 1e9))
    say("image %s:%s, %.1f GB to download if it is not here" % (pin["image"], pin["tag"], pin["download_bytes"] / 1e9))
    if _docker("pull", "--quiet", "--platform", pin["platform"], image_reference(pin), timeout=4 * 3600).returncode:
        raise lane.HarnessError("the pinned image could not be pulled")
    digests = {}
    for name, entry in sorted(files.items()):
        say("%s, %.2f GB" % (name, entry["size"] / 1e9))
        digests[name] = _fetch("%s/%s/resolve/%s/%s" % (host, repository, revision, urllib.parse.quote(name)), folder / name, entry)
    return {"label": repository.split("/")[1][:64], "repository": repository, "revision": revision, "folder": str(folder), "files": digests}
