#!/usr/bin/env python3
"""Hold the record of a pinned llama.cpp build's sampler defaults to a running server of that build.

  python3 scripts/check_llama_cpp_sampler_defaults.py --build b13714 --kind metal --archive llama-b13714-bin-macos-arm64.tar.gz --model small.gguf [--write]

It fetches nothing. The archive has to be the one that runtime/llama_cpp_index_builds.json pins, by its SHA-256, and is unpacked into a temporary folder. `--model` is any GGUF file whose
header names no sampler (general.sampling.*): a tiny one does, since one token is asked for. The server is started with the command line of the benchmark lane, and its requests have
the lane's fields. What each request was sampled with is read from the server's own log, as the lane reads it. Then the same is done with a copy of the file whose header names settings.

What it shows, each of which has to hold: the server says the recorded values itself; a request that names no setting is sampled with them; so is one that names all seven, as a run under
step S4 does; a header's settings go before them where a request leaves them out; what a request names goes before the header; and the order of the samplers is the lane's own.

With `--write` what was checked is put beside the record. Exit 1 where anything differs, and nothing is written.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python/runner-core/src"))
from infergrade import gguf, llama_cpp_builds, llama_cpp_sampler_defaults as defaults, public_harness as lane  # noqa: E402

IN_A_HEADER = {"general.sampling.temp": 0.25, "general.sampling.top_k": 7, "general.sampling.top_p": 0.5, "general.sampling.min_p": 0.125, "general.sampling.penalty_repeat": 1.5}
AS_SETTINGS = {"temperature": 0.25, "top_k": 7, "top_p": 0.5, "min_p": 0.125, "repeat_penalty": 1.5}
ANOTHER = {"temperature": 0.5, "min_p": 0.25}  # what a request names where it names only some


def with_a_header(source: Path, target: Path) -> None:
    """A copy of a GGUF file whose header also names the settings of IN_A_HEADER. What is put in is a multiple of 32 bytes long, so that the tensors stay where the header says."""
    content = source.read_bytes()
    text = lambda value: struct.pack("<Q", len(value)) + value  # noqa: E731
    pairs = [text(name.encode()) + (struct.pack("<Ii", 5, value) if isinstance(value, int) else struct.pack("<If", 6, value)) for name, value in IN_A_HEADER.items()]
    empty = text(b"general.padding") + struct.pack("<I", 8) + text(b"")
    pairs.append(text(b"general.padding") + struct.pack("<I", 8) + text(b"x" * (-(len(b"".join(pairs)) + len(empty)) % 32)))
    count = struct.unpack_from("<Q", content, 16)[0]
    target.write_bytes(content[:16] + struct.pack("<Q", count + len(pairs)) + b"".join(pairs) + content[24:])


class Server:
    """The pinned server as the lane starts it, on the processor, for one file."""

    def __init__(self, binary: Path, model: Path, log: Path, sampler: dict) -> None:
        self.request = {"protocol": "reference_v1", "model": {"path": str(model), "label": "checked"}, "server": {"binary": str(binary), "context_tokens": 256, "gpu_layers": 0},
                        "sampler": {"settings": sampler}, "limits": {"output_tokens_per_item": 1, "request_timeout_seconds": 60}, "seed": 1}
        self.port, self.log = lane._free_port(), log
        self.command = lane.server_command(self.request, self.port)

    def __enter__(self) -> "Server":
        self.handle = self.log.open("wb")
        self.process = subprocess.Popen(self.command, stdout=self.handle, stderr=subprocess.STDOUT, env=lane._base_env({}))
        for _ in range(240):
            try:
                with urllib.request.urlopen("http://127.0.0.1:%d/health" % self.port, timeout=2) as answer:
                    if answer.status == 200:
                        return self
            except OSError:
                if self.process.poll() is not None:
                    break
                time.sleep(0.25)
        self.__exit__()
        raise SystemExit("the server did not start:\n%s" % self.log.read_text(errors="replace")[-2000:])

    def __exit__(self, *_: object) -> None:
        self.process.terminate()
        self.process.wait(timeout=30)
        self.handle.close()

    def ask(self, path: str, body: object = None) -> dict:
        sent = urllib.request.Request("http://127.0.0.1:%d%s" % (self.port, path), data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(sent, timeout=60) as answer:
            return json.loads(answer.read())

    def sampled(self, fields: dict) -> tuple:
        """(the seven settings, the chain) by which a chat request with these fields beside its message was sampled, from the server's log."""
        start = self.log.stat().st_size
        self.ask("/v1/chat/completions", {"model": "checked", "messages": lane.ONE_WORD, "max_tokens": 1, **fields})
        for _ in range(40):
            seen = lane._server_evidence(self.log, start)
            if seen["samplers"]:
                break
            time.sleep(0.25)
        if len(seen["samplers"]) != 1 or len(seen["sampler_chains"]) != 1:
            raise SystemExit("the server's log does not show one sampler for one request")
        return {name: seen["samplers"][0][name] for name in defaults.SETTINGS}, seen["sampler_chains"][0]


def as_a_run_sends(request: dict) -> dict:
    """The fields of a request as the lane gives them to its harnesses, which send `extra_body` beside the rest."""
    asked = lane.generation_config(request)
    return {"temperature": asked["temperature"], "seed": asked["seed"], **asked["extra_body"]}


def same(found: dict, wanted: dict) -> bool:
    return set(found) == set(wanted) and all(found[name] is not None and round(float(found[name]), 3) == round(float(wanted[name]), 3) for name in wanted)


def checked(binary: Path, model: Path, folder: Path, record: dict) -> dict:
    own, all_seven = dict(record["settings"]), {}
    if gguf.read_gguf_sampling(str(model)) is not None:
        raise SystemExit("--model has to be a file whose header names no sampler")
    named = folder / "named.gguf"
    with_a_header(model, named)
    held = gguf.read_gguf_sampling(str(named))
    if {name: round(value, 3) for name, value in (held or {}).items()} != IN_A_HEADER:
        raise SystemExit("the copy with a header does not read")
    with Server(binary, model, folder / "plain.log", own) as server:
        props = server.ask("/props")
        told = props["default_generation_settings"]["params"]
        # Without one setting, and with no order of the samplers either: whatever is left to the server.
        nothing, chain_of_nothing = server.sampled({})
        all_seven, chain = server.sampled(as_a_run_sends(server.request))
        some, _ = server.sampled(ANOTHER)
    with Server(binary, named, folder / "named.log", own) as server:
        said_with_header = server.ask("/props")["default_generation_settings"]["params"]
        from_header, _ = server.sampled({})
        over_header, _ = server.sampled(as_a_run_sends(server.request))
    header_first = {**own, **AS_SETTINGS}
    shows = dict(zip(defaults.CHECKS, (
        same({name: told.get(name) for name in own}, own), same(nothing, own) and same(some, {**own, **ANOTHER}), same(all_seven, own),
        same({name: said_with_header.get(name) for name in own}, header_first) and same(from_header, header_first), same(over_header, own),
        told.get("samplers") == lane.SAMPLER_ORDER and chain_of_nothing == chain)))
    left = {name: value for name, value in sorted(told.items()) if name in ("typical_p", "top_n_sigma", "dynatemp_range", "dynatemp_exponent", "dry_base", "dry_allowed_length", "dry_penalty_last_n", "xtc_threshold",
                                                                             "mirostat_tau", "mirostat_eta", "adaptive_target", "adaptive_decay", "min_keep", "n_probs", "backend_sampling")}
    print(json.dumps({"build_info": props.get("build_info"), "says": {name: told.get(name) for name in own}, "nothing_named": nothing, "two_named": some, "all_seven": all_seven, "header_alone": from_header,
                      "all_seven_over_a_header": over_header, "samplers": told.get("samplers"), "chain": chain, "left_to_the_server": left}, indent=1))
    print("\n".join("%-45s %s" % (name, "holds" if holds else "DOES NOT HOLD") for name, holds in shows.items()))
    return {"shows": shows, "build_info": props.get("build_info"), "left": left, "chain": chain}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build", required=True)
    parser.add_argument("--kind", required=True, choices=sorted(llama_cpp_builds.MACHINES))
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--write", action="store_true", help="put what was checked beside the record")
    args = parser.parse_args()
    pin, path = llama_cpp_builds.archive(args.kind, args.build), ROOT / defaults.FILE
    table = json.loads(path.read_text(encoding="utf-8"))
    record = table["builds"][args.build]["record"]
    if lane._digest(record) != defaults.RECORDS[args.build]:
        raise SystemExit("the record is not the one whose digest is pinned")
    digest = hashlib.sha256(args.archive.read_bytes()).hexdigest()
    if pin is None or digest != pin["sha256"]:
        raise SystemExit("%s is not the pinned archive of %s for %s" % (args.archive.name, args.build, args.kind))
    with tempfile.TemporaryDirectory() as folder:
        with tarfile.open(args.archive) as bundle:
            bundle.extractall(Path(folder) / "server", **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
        binary = next((Path(folder) / "server").rglob("llama-server"))
        programs = {"server_sha256": lane._sha256_file(binary), "beside_server_sha256": lane._libraries_digest(binary)}
        if programs != {name: pin[name] for name in programs}:
            raise SystemExit("what was unpacked is not what the table says of this archive")
        found = checked(binary, args.model.resolve(), Path(folder), record)
    if not str(found["build_info"]).startswith("%s-%s" % (args.build, record["commit"][:7])):
        raise SystemExit("the server says that it is %s" % found["build_info"])
    if not all(found["shows"].values()):
        return 1
    if args.write:
        table["builds"][args.build]["checked"][args.kind] = {"check": defaults.CHECK, "record_sha256": defaults.RECORDS[args.build], **programs, "build_info": found["build_info"],
                                                             "showed": list(defaults.CHECKS), "chain": found["chain"], "left_to_the_server": found["left"]}
        path.write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
