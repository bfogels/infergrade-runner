"""Experimental: the inference engines that a capability index run can start, behind one small interface.

The index asks the same pinned questions whichever engine serves the model, and the harnesses' graders do not know which it was. What
differs is how a model is named and fetched, how the server is asked for, who decides how many questions run at once, whether a stopped
benchmark can go on, and what a report has to say about the setup. That, and nothing else, is here.

llama.cpp is the default, and everything it does is still in `capability_index` and in the public benchmark lane. vLLM has to be named
with `--engine vllm`. It runs in the one pinned container that `managed_vllm` starts, on Linux with NVIDIA cards. No InferGrade machine
has run it yet: its log lines and answers were taken from vLLM's own source, not recorded. See docs/engine_vllm_proposal.md.

`index` is the `capability_index` module, handed in because that module builds on this one.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from infergrade import managed_vllm as vllm
from infergrade import public_harness as lane
from infergrade import public_harness_vllm as on_vllm
from infergrade.atomic_json import write_json_atomic

LLAMA_CPP, VLLM = "llama.cpp", "vllm"
SAMPLES_ITSELF = "the_engine_samples_itself"  # why a vLLM run asks neither for sampling on the card nor on the processor
VLLM_SAMPLER = "vllm_sampler"  # what its sampling counts as when runs are matched: alike with other vLLM runs, and with nothing else
MEMORY_SHARE = 0.9  # of each card. A budget that vLLM fills when it starts, not a measurement; a model file can name another
AT_ONCE = 16  # where a tier names no number. It reserves nothing: vLLM lets in as many as its cache holds, and the rest wait
CANNOT_GO_ON = "a benchmark on vLLM cannot be continued, because the server's counters begin again and could not account for the earlier replies"
_NAMED = re.compile(r"([A-Za-z0-9][\w.-]{0,95})/([A-Za-z0-9][\w.-]{0,95})@([0-9a-f]{40})")
_FIELDS = {"repository", "revision", "sampler", "label", "cards", "reasoning_parser", "memory_share"}  # of a model file for vLLM


class LlamaCpp:
    """One GGUF file on the pinned llama-server."""

    name = LLAMA_CPP
    continues = True  # a stopped benchmark goes on from its saved replies, and a reply that ran out can be asked again
    asks_once = False  # with the last reply limit alone. Here the definition and the cards' memory say when
    memory_decides = True  # each question has a context of its own, reserved at the start, so the cards' free memory says how many fit

    def load_model(self, index: Any, args: Any) -> Dict[str, Any]:
        if getattr(args, "reasoning_parser", None):
            raise index.IndexError_("--reasoning-parser is for --engine vllm. llama-server separates the thinking by the model's chat template")
        return index.load_model(args.model, args.sampler, args.sampler_source, args.label)

    def refuse(self, index: Any, args: Any, kind: str, panels: Mapping[str, str], ladders: Mapping[str, Sequence[int]]) -> None:
        """Nothing: what this engine cannot do on a machine, the run finds out where it always did."""

    def fetch(self, index: Any, args: Any, model: Dict[str, Any], files: Path, kind: str, cards: Optional[str], say: Callable[[str], None]) -> Dict[str, Any]:
        found = index.server_files(files, kind, args.server_binary, say)
        found["model"], found["model_sha256"] = index.model_file(model, files, say)
        return found

    def usual_at_once(self, index: Any, tier: str, kind: str, model: Mapping[str, Any]) -> int:
        return index.default_slots(kind, model)

    def model_part(self, model: Mapping[str, Any], found: Mapping[str, Any]) -> Dict[str, Any]:
        return {"label": model["label"], "path": found["model"], "sha256": found["model_sha256"]}

    def server_part(self, found: Mapping[str, Any], kind: str, context: int, slots: int) -> Dict[str, Any]:
        """`context` is one question's. The lane starts the server with that much for each of `slots`."""
        return {"mode": "managed", "binary": found["server"], "binary_sha256": found["server_sha256"],
                "context_tokens": context, "gpu_layers": 0 if kind == "cpu" else 99}

    def setup(self, found: Mapping[str, Any]) -> Dict[str, Any]:
        """What a run's setup says of the engine beside its `runtime` and `server_sha256`: nothing, so that setups keep their exact fields."""
        return {}

    def model_source(self, index: Any, model: Mapping[str, Any]) -> Optional[Dict[str, str]]:
        return index.model_source(model.get("url"))


class Vllm:
    """One model folder, as a Hugging Face repository holds it at one commit, on the pinned vLLM container."""

    name = VLLM
    continues = False
    asks_once = True
    memory_decides = False

    def load_model(self, index: Any, args: Any) -> Dict[str, Any]:
        """ORG/MODEL@COMMIT with its sampler on the command line, or a JSON file with `repository`, `revision` and `sampler`."""
        path, one = Path(args.model).expanduser(), _NAMED.fullmatch(args.model)
        if not one and path.suffix.lower() == ".gguf":
            raise index.IndexError_("vLLM is given a Hugging Face repository at a commit, not a GGUF file: vLLM's own guide calls its GGUF plugin highly experimental. "
                                    "Without --engine vllm this file runs on llama.cpp")
        if one:
            if not args.sampler:
                raise index.IndexError_("--engine vllm needs --sampler and --sampler-source, quoted from the model's card")
            model: Dict[str, Any] = {"repository": "%s/%s" % one.group(1, 2), "revision": one.group(3), "sampler": index.sampler_from(args.sampler, args.sampler_source)}
        elif path.is_file():
            try:
                model = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                raise index.IndexError_("%s is no JSON file that can be read" % path) from None
            if not isinstance(model, dict) or set(model) - _FIELDS or not isinstance(model.get("sampler"), dict) \
                    or not _NAMED.fullmatch("%s@%s" % (model.get("repository"), model.get("revision"))):
                raise index.IndexError_("for --engine vllm the model file needs repository, revision (a full commit) and sampler, "
                                        "and may name label, cards, reasoning_parser and memory_share")
        else:
            raise index.IndexError_("--engine vllm takes --model ORG/MODEL@<40-digit commit>, or a JSON file that names repository, revision and sampler")
        # The name says the engine, so that two runs of one model on two engines are told apart in every list.
        plain = re.sub(r"[^a-z0-9._-]+", "-", model["repository"].split("/")[1].lower()).strip("-.")[:58]
        model.update(engine=VLLM, label=args.label or model.get("label") or plain + "-vllm")
        model.setdefault("cards", "0")
        if getattr(args, "reasoning_parser", None):
            model["reasoning_parser"] = args.reasoning_parser
        return model

    def refuse(self, index: Any, args: Any, kind: str, panels: Mapping[str, str], ladders: Mapping[str, Sequence[int]]) -> None:
        """Why this machine or this choice of questions cannot be asked on vLLM, before anything is fetched."""
        if kind != "cuda":
            raise index.IndexError_("--engine vllm needs Linux on x86-64 with NVIDIA cards, and this machine has none that Runner can use. Without it the run uses llama.cpp")
        if getattr(args, "server_binary", None):
            raise index.IndexError_("--server-binary is a llama-server. --engine vllm starts its own pinned container")
        for component, panel in panels.items():
            spec = index.COMPONENTS[component]
            problem = "agent tasks start a llama-server of their own" if spec.get("agent") else on_vllm.panel_problem(lane.load_panel(panel))
            if problem:
                raise index.IndexError_("%s cannot be asked on vLLM yet: %s" % (spec["name"], problem))
        rising = [index.COMPONENTS[name]["name"] for name in panels if len(ladders.get(name) or []) > 1]
        if rising and not index.definition.one_limit(index.DEFINITION, args.tier):
            raise index.IndexError_("the %s tier asks a reply that ran out again with a larger limit (%s), and %s. Use --tier quick, which asks once with its last limit, "
                                    "with --batch for more questions. Or name benchmarks with --components and one limit for each with --reply-limit" % (
                                        args.tier, ", ".join(rising), CANNOT_GO_ON))

    def fetch(self, index: Any, args: Any, model: Dict[str, Any], files: Path, kind: str, cards: Optional[str], say: Callable[[str], None]) -> Dict[str, Any]:
        """The pinned image and the model's files, each file with its SHA-256. The caller holds the lock on `files`."""
        pin = _pin(index)
        folder = files / VLLM / ("%s-%s" % (model["repository"].replace("/", "--"), model["revision"][:12]))
        note, fresh = folder.with_name(folder.name + ".files.json"), folder.with_name(folder.name + ".fetching")
        if folder.is_dir() and note.is_file():  # its bytes are held against these digests at every start of the server
            held = json.loads(note.read_text(encoding="utf-8"))
            say("using the model files already in %s" % folder)
        elif folder.exists():
            raise index.IndexError_("%s is there without the list of its files. Remove that folder when no run is using it, and run this again" % folder)
        else:
            shutil.rmtree(fresh, ignore_errors=True)  # only this name, which only this step makes
            held = vllm.prepare("%s@%s" % (model["repository"], model["revision"]), fresh, say)
            write_json_atomic(str(note), held)
            fresh.rename(folder)
        held = {"label": model["label"], "repository": model["repository"], "revision": model["revision"], "folder": str(folder), "files": held["files"]}
        stored, form = vllm.weight_format(held), format_of(held, pin)
        if form is None:
            raise index.IndexError_("the model's config.json describes weights that Runner cannot ask vLLM for (%s). It can ask for: %s" % (
                ", ".join((stored or {}).get("methods") or ["no number type that it knows"]), ", ".join(pin["formats"])))
        parser = model.get("reasoning_parser")
        if not parser:
            say("no --reasoning-parser was named, so vLLM leaves the model's thinking in its answers. The report counts the answers that hold any")
        return {"engine": VLLM, "engine_version": pin["engine_version"], "cuda": pin["cuda"], "runtime": "vllm-%s-linux-x86_64-cuda" % pin["engine_version"],
                "server": vllm.image_reference(pin), "server_sha256": pin["digest"].split(":", 1)[1], "model": str(folder), "model_sha256": files_sha256(held),
                "vllm_model": held, "weights": stored,
                "vllm_server": {"cards": sorted(int(card) for card in (cards or model["cards"]).split(",")), "format": form,
                                "memory_share": model.get("memory_share", MEMORY_SHARE), **({"reasoning_parser": parser} if parser else {})}}

    def usual_at_once(self, index: Any, tier: str, kind: str, model: Mapping[str, Any]) -> int:
        """The most requests that Runner keeps with the server. How many run at one moment is vLLM's own choice, by the room in its cache."""
        return index.definition.most_at_once(index.DEFINITION, tier) or AT_ONCE

    def model_part(self, model: Mapping[str, Any], found: Mapping[str, Any]) -> Dict[str, Any]:
        return dict(found["vllm_model"])

    def server_part(self, found: Mapping[str, Any], kind: str, context: int, slots: int) -> Dict[str, Any]:
        """`context` is the most that one request may hold. Unlike llama.cpp's it is not reserved for each question.

        Reuse of earlier prompts is off, as it is for llama.cpp in the index."""
        return {"mode": vllm.MODE, "context_tokens": context, "max_sessions": slots, "prefix_caching": False, **found["vllm_server"]}

    def setup(self, found: Mapping[str, Any]) -> Dict[str, Any]:
        server = found["vllm_server"]
        return {"engine": {"name": VLLM, "version": found["engine_version"], "image": found["server"], "cuda": found["cuda"], "weight_format": server["format"],
                           "weights": found["weights"], "memory_share": server["memory_share"], "reasoning_parser": server.get("reasoning_parser")}}

    def model_source(self, index: Any, model: Mapping[str, Any]) -> Optional[Dict[str, str]]:
        return {"repository": model["repository"], "revision": model["revision"]}  # no `provider`: a report would call its owner the maker of a quantization


ENGINES: Dict[str, Any] = {LLAMA_CPP: LlamaCpp(), VLLM: Vllm()}


def _pin(index: Any) -> Dict[str, Any]:
    try:
        return vllm.load_pin()
    except (OSError, ValueError):
        raise index.IndexError_("this copy of Runner does not carry the pinned vLLM container (runtime/vllm_container.json)") from None


def named(name: Optional[str]) -> Any:
    return ENGINES[name or LLAMA_CPP]


def of(held: Mapping[str, Any]) -> Any:
    """The engine of a model, or of the files found for one. llama.cpp is never written there, as before there was another."""
    return named(held.get("engine"))


def of_setup(setup: Optional[Mapping[str, Any]]) -> str:
    """The name of the engine in a run's setup."""
    return ((setup or {}).get("engine") or {}).get("name") or LLAMA_CPP


def of_request(settings: Mapping[str, Any]) -> Any:
    """The engine that a request to the lane, or the identity of one of its runs, asks for."""
    return named(VLLM if (settings.get("server") or {}).get("mode") == vllm.MODE else LLAMA_CPP)


# How a model is known ------------------------------------------------------------------------------

def files_sha256(model: Mapping[str, Any]) -> str:
    """One digest for a folder of model files: of every file's name and SHA-256. Weights, tokenizer, chat template and settings are all part of it."""
    return lane._digest(model["files"])


def model_sha256(model: Mapping[str, Any]) -> Optional[str]:
    """What a saved run says about its model: the digest of its one file, or of its files."""
    return model.get("sha256") or (files_sha256(model) if model.get("files") else None)


def format_of(model: Mapping[str, Any], pin: Mapping[str, Any]) -> Optional[str]:
    """Runner's name for how the weights are stored, from the model's own config.json. None where it says nothing that Runner knows."""
    stored = vllm.weight_format(model)
    if stored:
        return stored["methods"][0] if len(stored["methods"]) == 1 and stored["methods"][0] in pin["formats"] else None
    settings = lane._load(Path(model["folder"]) / "config.json")
    inside = settings.get("text_config") if isinstance(settings.get("text_config"), dict) else {}
    kinds = {part[key].replace("torch.", "") for part in (settings, inside) for key in ("dtype", "torch_dtype") if isinstance(part.get(key), str)}
    kind = kinds.pop() if len(kinds) == 1 else None
    return kind if kind in pin["formats"] else None


# What a report says --------------------------------------------------------------------------------

def sampling() -> Dict[str, Any]:
    return {"asked": False, "ran_on": VLLM, "because": SAMPLES_ITSELF}


def machine(report: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """The machine of a run on vLLM, in the shape that llama-server's log gives for its own. Runner read the cards before the start; nothing names the processor."""
    attempts = report.get("attempts") or [{}]
    return [{"cards": [{"name": card["name"], "memory_mib": None} for card in report["cards"]], "processor": None,
             "system": (attempts[-1].get("machine_before") or {}).get("system")}] if report.get("cards") else []


def seen(report: Mapping[str, Any]) -> Dict[str, Any]:
    """What vLLM said about its memory and its work in one benchmark, for that benchmark's row. Null is unknown."""
    said, attempts = report.get("reported_server") or {}, report.get("attempts") or [{}]
    return {"weights_gib": sum(said["weights_gib_per_worker"]) if said.get("weights_gib_per_worker") else None, "computes_in": said.get("compute_dtype"),
            "cache_tokens": said.get("kv_cache_tokens"), "full_contexts_that_fit": said.get("full_contexts_that_fit"), "context_tokens": said.get("context_tokens_per_slot"),
            "preemptions": (attempts[-1].get("server_logged") or {}).get("preemptions"), "failure": report.get("server_failure")}


def failure_words(report: Mapping[str, Any]) -> Optional[str]:
    """Why a run on vLLM broke off, where its log says so."""
    why = vllm.FAILURES.get(str(report.get("server_failure")))
    return "vLLM stopped: %s; %s" % (why, CANNOT_GO_ON) if why else None


def report_lines(setup: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> List[str]:
    """What the text report says about the engine. Nothing for llama.cpp, whose reports stay as they are."""
    if of_setup(setup) != VLLM:
        return []
    about = setup["engine"]
    kinds = ", ".join((about.get("weights") or {}).get("weight_types") or [])
    where = setup["model"].get("source") or {}
    lines = ["", "Engine: vLLM %s in its pinned container, with the files of %s at %s. Weights as %s%s, %d%% of each card for vLLM, %s." % (
        about["version"], where.get("repository", "a repository that is not recorded"), str(where.get("revision"))[:12], about["weight_format"], " (%s)" % kinds if kinds else "", round(100 * about["memory_share"]),
        "thinking separated by vLLM's parser %s" % about["reasoning_parser"] if about.get("reasoning_parser") else "no parser named for the thinking"),
        "vLLM itself decides how many questions run at one moment. The number at once above is the most that were sent."]
    for row in rows:
        one = row.get("engine_seen") or {}
        if one.get("cache_tokens"):
            lines.append("  %-16s room for %s tokens, %s full contexts of %s; %s" % (
                row["name"], format(one["cache_tokens"], ","), "an unknown number of" if one["full_contexts_that_fit"] is None else "%.2f" % one["full_contexts_that_fit"],
                format(one["context_tokens"] or 0, ","), "not known whether a question had to give way" if one["preemptions"] is None else
                "no question had to give way" if not one["preemptions"] else "%d times a question had to give way and was read again, which costs time" % one["preemptions"]))
    return lines + ["This is another setup than a run on llama.cpp, also for one model: other weights files, another sampler (vLLM applies the temperature before top-p and min-p,",
                    "llama-server after them), and other code for the chat template and the tokens. The two are never pooled, and `compare` gives no difference between them."]
