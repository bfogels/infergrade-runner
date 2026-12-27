"""Opt-in generation preset: ask every chat model in the format its own file carries.

The older presets apply a chat template only to a fixed list of model families, so
a new family is silently asked to continue raw text. ``model_chat_template_v1``
has no list. If the GGUF embeds ``tokenizer.chat_template``, llama-server applies
it; if not, the run is refused. It never falls back to raw text.

Presence is read from the file, not inferred from the server: llama-server
applies a built-in ChatML template when a model has none (``common/chat.cpp``,
``common_chat_templates_init``), so a working chat endpoint proves nothing.
"""

import functools
import hashlib
import os
import re
import struct
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

MODEL_CHAT_TEMPLATE_PRESET = "model_chat_template_v1"
CHAT_TEMPLATE_KEY = "tokenizer.chat_template"
MAX_TEMPLATE_BYTES = 4 * 1024 * 1024
MAX_METADATA_KEYS = 1000000

# Free-form instruction tasks need room to finish; other tasks keep their own cap.
REPLY_CAPS = {"instruction_following": 2048}

# Benchmarks whose prompt is a written-out conversation to continue. Any other
# prompt is one question, even when it quotes a dialogue.
TRANSCRIPT_CHECKS = frozenset(("multiturn_chat_memory_v1",))

# Settings that would load another file, replace the file's template, or change
# how the prompt is tokenized or how thinking is requested and reported.
_OVERRIDE_FLAGS = frozenset((
    "-m", "--model", "-mu", "--model-url", "-dr", "--docker-repo", "-hf", "-hfr", "--hf-repo", "-hff", "--hf-file",
    "--models-dir", "--models-preset", "--override-kv",
    "--chat-template", "--chat-template-file", "--chat-template-kwargs", "--no-jinja",
    "--skip-chat-parsing", "--no-skip-chat-parsing", "--chat-input-special", "--no-chat-input-special",
    "-rea", "--reasoning", "--reasoning-format", "--reasoning-effort", "--reasoning-budget",
    "--reasoning-budget-message", "--reasoning-preserve", "--no-reasoning-preserve",
    # Not sampling settings, but both change which token wins even at temperature 0.
    "-l", "--logit-bias", "--ignore-eos",
))
_OVERRIDE_ENVIRONMENT = (
    "LLAMA_ARG_MODEL_URL", "LLAMA_ARG_DOCKER_REPO", "LLAMA_ARG_HF_REPO", "LLAMA_ARG_HF_FILE",
    "LLAMA_ARG_MODELS_DIR", "LLAMA_ARG_MODELS_PRESET",
    "LLAMA_ARG_CHAT_TEMPLATE", "LLAMA_ARG_CHAT_TEMPLATE_FILE", "LLAMA_ARG_CHAT_TEMPLATE_KWARGS",
    "LLAMA_ARG_SKIP_CHAT_PARSING", "LLAMA_ARG_CHAT_INPUT_SPECIAL",
    "LLAMA_ARG_REASONING", "LLAMA_ARG_THINK", "LLAMA_ARG_REASONING_EFFORT", "LLAMA_ARG_THINK_BUDGET",
    "LLAMA_ARG_THINK_BUDGET_MESSAGE", "LLAMA_ARG_REASONING_PRESERVE",
)
_INLINE_THINKING = re.compile(r"</?think(?:ing)?>|\[/?THINK\]|<\|?channel\|?>", re.IGNORECASE)


class ModelChatTemplateError(RuntimeError):
    """The preset cannot be honoured, so nothing was generated."""


# A GGUF can carry its own sampling defaults, and llama-server applies them to
# every request that does not say otherwise (common_init_sampler_from_model in
# common/common.cpp). LFM3-1.7B's sets a 1.1 repetition penalty, which changes
# even temperature-0 replies, so each setting that can do so is sent explicitly.
# A file can also name the sampler steps to run, and a list without "temperature"
# would ignore temperature 0 and draw at random, so the steps are sent too.
PLAIN_GREEDY_ID = "plain_greedy_v1"
PLAIN_GREEDY = {
    "samplers": ["temperature"],
    "repeat_penalty": 1.0,
    "frequency_penalty": 0.0,
    "presence_penalty": 0.0,
    "dry_multiplier": 0.0,
    "xtc_probability": 0.0,
    "dynatemp_range": 0.0,
    "adaptive_target": -1.0,
    "mirostat": 0,
}


def sampler_fields(request: Any) -> Optional[Dict[str, Any]]:
    """Request fields that switch off a model file's own sampling; None for any other preset."""
    return dict(PLAIN_GREEDY) if uses_model_chat_template(request) else None


def reply_rules(request: Any) -> Dict[str, Any]:
    """What saved replies depend on beyond the request itself; empty for any other preset."""
    if request.simulate or not uses_model_chat_template(request):
        return {}
    return {"model_chat_template": {"chat_template_id": require_chat_template_id(request), "sampling": PLAIN_GREEDY_ID}}


def uses_model_chat_template(request: Any) -> bool:
    return getattr(request, "generation_preset", None) == MODEL_CHAT_TEMPLATE_PRESET


def reply_cap(request: Any, benchmark_kind: str, default: int) -> int:
    """The token cap for one reply. Only this preset changes a benchmark's own cap."""
    return REPLY_CAPS.get(benchmark_kind, default) if uses_model_chat_template(request) else default


def read_gguf_chat_template(path: str) -> Optional[bytes]:
    """Return the exact bytes of the default chat template, or None when the file has none.

    Raises ``ValueError`` for metadata that cannot be walked to its end: a
    damaged file must not be mistaken for a model without a template, or trusted
    because the damage comes after the template.
    """
    # The same bounded header helpers context_capacity uses: they seek past
    # vocabularies of any realistic size instead of rejecting them.
    from infergrade.speed_bench import BenchError, _read_exact, _read_gguf_string, _skip_gguf_value

    template = None
    try:
        with open(path, "rb") as handle:
            if handle.read(4) != b"GGUF":
                raise ValueError("not a GGUF file")
            size = os.fstat(handle.fileno()).st_size
            _read_exact(handle, 12)  # version, tensor count
            count = struct.unpack("<Q", _read_exact(handle, 8))[0]
            if count > MAX_METADATA_KEYS:
                raise ValueError("implausible metadata count")
            for _ in range(count):
                key = _read_gguf_string(handle)
                value_type = struct.unpack("<I", _read_exact(handle, 4))[0]
                if key == CHAT_TEMPLATE_KEY:
                    if template is not None:
                        raise ValueError("%s appears twice" % CHAT_TEMPLATE_KEY)
                    if value_type != 8:
                        raise ValueError("%s is not a string" % CHAT_TEMPLATE_KEY)
                    length = struct.unpack("<Q", _read_exact(handle, 8))[0]
                    if length > MAX_TEMPLATE_BYTES:
                        raise ValueError("%s is unexpectedly large" % CHAT_TEMPLATE_KEY)
                    template = _read_exact(handle, length)
                else:
                    _skip_gguf_value(handle, value_type)
                # Skipping seeks, and a seek past the end of a file succeeds.
                if handle.tell() > size:
                    raise ValueError("the metadata ended unexpectedly")
    except (BenchError, struct.error) as exc:
        raise ValueError(str(exc)) from exc
    except (RecursionError, OverflowError) as exc:
        raise ValueError("the metadata is nested or sized implausibly") from exc
    # llama-server swaps an empty template, or the bare name "chatml", for its built-in one.
    return None if template is None or template.strip() in (b"", b"chatml") else template


@functools.lru_cache(maxsize=8)
def _cached_template(path: str, size: int, modified_ns: int) -> Optional[bytes]:
    return read_gguf_chat_template(path)


def _overrides(request: Any) -> List[str]:
    words = [word for flag in (getattr(request, "backend_flags", None) or []) for word in str(flag).split()]
    # llama.cpp reads "--chat_template" as "--chat-template".
    names = {word.split("=", 1)[0] for word in words}
    flags = {name.replace("_", "-") if name.startswith("--") else name for name in names}
    return sorted(flags & _OVERRIDE_FLAGS) + [name for name in _OVERRIDE_ENVIRONMENT if os.environ.get(name)]


def refuse_unsupported_run(request: Any) -> None:
    """Refuse setups that cannot apply the model's own template, before any work starts."""
    if not uses_model_chat_template(request) or request.simulate:
        return
    prefix = "Generation preset %s " % MODEL_CHAT_TEMPLATE_PRESET
    if request.backend != "llama.cpp":
        raise ModelChatTemplateError(prefix + "supports only the llama.cpp backend, not %s." % request.backend)
    if request.execution_mode != "local_native":
        raise ModelChatTemplateError(
            prefix + "needs execution mode local_native, not %s. Container and cloud runs send raw text, "
            "which this preset exists to avoid." % request.execution_mode)
    overrides = _overrides(request)
    if overrides:
        raise ModelChatTemplateError(
            prefix + "uses the template inside the model file. Remove these settings, which would change it, "
            "how thinking is handled or which reply is chosen: %s." % ", ".join(overrides))


def _require_template(request: Any) -> bytes:
    refuse_unsupported_run(request)
    prefix = "Generation preset %s " % MODEL_CHAT_TEMPLATE_PRESET
    path = getattr(request, "quant_artifact_resolved_path", None) or getattr(request, "quant_artifact", None)
    try:
        stat = os.stat(path or "")
        template = _cached_template(os.path.abspath(path), stat.st_size, stat.st_mtime_ns)
    except (OSError, ValueError) as exc:
        raise ModelChatTemplateError(prefix + "could not read the model file's metadata: %s." % exc) from exc
    if template is None:
        raise ModelChatTemplateError(
            prefix + "needs a chat template inside the model file, and this file has none. It may be a base model, or "
            "a conversion that lost its template. Use a chat version of the file, or choose another preset to test "
            "raw text completion.")
    return template


def require_chat_template_id(request: Any) -> str:
    """Identify the template this run will use, or refuse the run."""
    return "gguf:" + hashlib.sha256(_require_template(request)).hexdigest()


# Error checks llama.cpp cuts out of templates it recognises (common_chat_templates_init in common/chat.cpp):
# marker, text that must also be present, the exact check removed. v1.2.0 applies the first; b11429 applies both.
_SERVER_PATCHES = (
    ("<|channel|>", "in message.content or",
     '{%- if "<|channel|>analysis<|message|>" in message.content or '
     '"<|channel|>final<|message|>" in message.content %}'),
    ("[TOOL_CALLS]", "if (message['content'] is none or",
     "{%- if (message['content'] is none or message['content'] == '' or message['content']|length == 0) and "
     "(message['tool_calls'] is not defined or message['tool_calls'] is none or message['tool_calls']|length == 0) %}"),
)


def _server_sources(template: bytes) -> Set[str]:
    """Every form in which llama-server may report this exact template.

    Builds differ in which known patches they apply. Each then rewrites line
    endings to ``\\n`` and drops one final newline (``common/jinja/lexer.cpp``).
    """
    raw = template.decode("utf-8", errors="replace")
    variants = {raw}
    for marker, hint, check in _SERVER_PATCHES:
        if marker in raw and hint in raw:
            variants |= {value.replace(check, "{%- if false %}") for value in variants}
    sources = {raw}
    for value in variants:
        plain = value.replace("\r\n", "\n").replace("\r", "\n")
        sources.add(plain[:-1] if value.endswith("\n") else plain)
    return sources


def confirm_server_template(request: Any, read_props: Callable[[], Dict[str, Any]]) -> None:
    """Check that a running server loaded the template this run will be credited with.

    The flag checks above can only name settings we know. This asks the server
    itself, so anything else that swaps the template also stops the run. A server
    that does not report its template is refused too: nothing would prove which
    one it applied.
    """
    expected = _server_sources(_require_template(request))
    prefix = "Generation preset %s " % MODEL_CHAT_TEMPLATE_PRESET
    try:
        reported = read_props().get("chat_template")
    except Exception as exc:
        raise ModelChatTemplateError(prefix + "could not ask llama-server which template it loaded: %s" % exc) from exc
    if not isinstance(reported, str) or not reported:
        raise ModelChatTemplateError(
            prefix + "needs llama-server to report its chat template, and this build does not. Use a newer llama.cpp.")
    if reported not in expected:
        raise ModelChatTemplateError(
            prefix + "stopped because llama-server loaded a different chat template from the one in the model file.")


def result_chat_template_id(request: Any) -> Optional[str]:
    """The id for a result record, or None when the preset did not run for real."""
    return require_chat_template_id(request) if uses_model_chat_template(request) and not request.simulate else None


def transcript_messages(prompt: str) -> List[Dict[str, str]]:
    """Turn a written-out conversation into the turns it describes.

    Text before the first turn becomes the system message. The conversation must
    alternate from ``User:`` and end by handing over to ``Assistant:``.
    """
    messages: List[Dict[str, str]] = []
    preamble: List[str] = []
    for line in str(prompt or "").strip().split("\n"):
        speaker, separator, rest = line.partition(":")
        if separator and speaker in ("User", "Assistant"):
            messages.append({"role": speaker.lower(), "content": rest.strip()})
        elif messages:
            messages[-1]["content"] += "\n" + line
        else:
            preamble.append(line)
    for message in messages:
        message["content"] = message["content"].strip()
    roles = [message["role"] for message in messages]
    if (len(messages) < 2 or roles != (["user", "assistant"] * len(messages))[: len(messages)]
            or messages[-1] != {"role": "assistant", "content": ""}
            or not all(message["content"] for message in messages[:-1])):
        raise ModelChatTemplateError("This benchmark prompt is not a conversation that ends with the assistant's turn.")
    system = "\n".join(preamble).strip()
    return ([{"role": "system", "content": system}] if system else []) + messages[:-1]


def chat_messages(prompt: str, transcript: bool = False) -> Tuple[List[Dict[str, str]], str]:
    """Build the messages for one prompt, and say which shape was used."""
    if not str(prompt or "").strip():
        raise ModelChatTemplateError("The prompt is empty.")
    if transcript:
        return transcript_messages(prompt), "conversation_turns"
    return [{"role": "user", "content": str(prompt)}], "single_user_message"


def transcript_arguments(request: Any, benchmark_id: str) -> Dict[str, bool]:
    """Extra generation arguments for checks that are conversations; none for any other preset."""
    return {"transcript": True} if uses_model_chat_template(request) and benchmark_id in TRANSCRIPT_CHECKS else {}


def prompt_transform(request: Any, placement: str) -> Dict[str, str]:
    return {
        "id": MODEL_CHAT_TEMPLATE_PRESET,
        "policy_id": MODEL_CHAT_TEMPLATE_PRESET,
        "state": "embedded_template_thinking_off_requested",
        "placement": placement,
        "chat_template_id": require_chat_template_id(request),
        "sampling": PLAIN_GREEDY_ID,
    }


def observe_thinking(text: str, reasoning_chars: int) -> Dict[str, Any]:
    """What one reply showed. Templates may ignore the request to switch thinking off."""
    return {
        "requested": "off",
        "reasoning_content_chars": int(reasoning_chars),
        "inline_think_tags": len(_INLINE_THINKING.findall(str(text or ""))),
    }


def summarize_replies(predictions: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Counts for one benchmark, or None when no reply used this preset's path."""
    rows = [row for row in predictions if isinstance(row.get("thinking"), dict)]
    if not rows:
        return None
    return {
        "generation_preset_id": MODEL_CHAT_TEMPLATE_PRESET,
        "chat_template_ids": sorted({str(row["chat_template_id"]) for row in rows}),
        "thinking_requested": "off",
        "reply_count": len(rows),
        "truncated_reply_count": sum(row.get("token_budget_exhausted") is True for row in rows),
        "replies_with_hidden_thinking": sum(row["thinking"]["reasoning_content_chars"] > 0 for row in rows),
        "replies_with_inline_think_tags": sum(row["thinking"]["inline_think_tags"] > 0 for row in rows),
    }


def summarize_deployment(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Say how often the speed test's replies had a visible answer, or {} for older presets.

    A model that spends its whole reply thinking still has a real generation
    speed. It has no time to first visible token, so that stays unmeasured.
    """
    seen = [run["thinking"] for run in runs if isinstance(run.get("thinking"), dict)]
    if not seen:
        return {}
    return {
        "visible_answer_rate": round(sum(item["visible_answer"] for item in seen) / len(seen), 4),
        "hidden_thinking_rate": round(sum(item["reasoning_content_chars"] > 0 for item in seen) / len(seen), 4),
    }
