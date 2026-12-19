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
from typing import Any, Dict, List, Optional, Tuple

MODEL_CHAT_TEMPLATE_PRESET = "model_chat_template_v1"
CHAT_TEMPLATE_KEY = "tokenizer.chat_template"
MAX_TEMPLATE_BYTES = 4 * 1024 * 1024
MAX_METADATA_KEYS = 1000000

# Free-form instruction tasks need room to finish; other tasks keep their own cap.
REPLY_CAPS = {"instruction_following": 2048}

# Anything here would replace the file's template or change how thinking is requested or reported.
_OVERRIDE_FLAGS = frozenset((
    "--chat-template", "--chat-template-file", "--chat-template-kwargs", "--no-jinja",
    "--reasoning", "-rea", "--reasoning-format", "--reasoning-effort", "--reasoning-budget",
    "--reasoning-budget-message", "--skip-chat-parsing",
))
_OVERRIDE_ENVIRONMENT = (
    "LLAMA_ARG_CHAT_TEMPLATE", "LLAMA_ARG_CHAT_TEMPLATE_FILE", "LLAMA_ARG_CHAT_TEMPLATE_KWARGS",
    "LLAMA_ARG_REASONING", "LLAMA_ARG_THINK",
    "LLAMA_ARG_REASONING_EFFORT", "LLAMA_ARG_THINK_BUDGET", "LLAMA_ARG_THINK_BUDGET_MESSAGE",
    "LLAMA_ARG_SKIP_CHAT_PARSING",
)
_INLINE_THINKING = re.compile(r"</?think(?:ing)?>|\[/?THINK\]|<\|?channel\|?>", re.IGNORECASE)


class ModelChatTemplateError(RuntimeError):
    """The preset cannot be honoured, so nothing was generated."""


def uses_model_chat_template(request: Any) -> bool:
    return getattr(request, "generation_preset", None) == MODEL_CHAT_TEMPLATE_PRESET


def reply_cap(request: Any, benchmark_kind: str, default: int) -> int:
    """The token cap for one reply. Only this preset changes a benchmark's own cap."""
    return REPLY_CAPS.get(benchmark_kind, default) if uses_model_chat_template(request) else default


def read_gguf_chat_template(path: str) -> Optional[bytes]:
    """Return the exact bytes of the default chat template, or None when the file has none.

    Raises ``ValueError`` for a header that cannot be read in full: an unreadable
    header must not be mistaken for a model without a template.
    """
    # The same bounded header helpers context_capacity uses: they seek past
    # vocabularies of any realistic size instead of rejecting them.
    from infergrade.speed_bench import BenchError, _read_exact, _read_gguf_string, _skip_gguf_value

    try:
        with open(path, "rb") as handle:
            if handle.read(4) != b"GGUF":
                raise ValueError("not a GGUF file")
            _read_exact(handle, 12)  # version, tensor count
            count = struct.unpack("<Q", _read_exact(handle, 8))[0]
            if count > MAX_METADATA_KEYS:
                raise ValueError("implausible metadata count")
            for _ in range(count):
                key = _read_gguf_string(handle)
                value_type = struct.unpack("<I", _read_exact(handle, 4))[0]
                if key != CHAT_TEMPLATE_KEY:
                    _skip_gguf_value(handle, value_type)
                    continue
                if value_type != 8:
                    raise ValueError("%s is not a string" % CHAT_TEMPLATE_KEY)
                length = struct.unpack("<Q", _read_exact(handle, 8))[0]
                if length > MAX_TEMPLATE_BYTES:
                    raise ValueError("%s is unexpectedly large" % CHAT_TEMPLATE_KEY)
                template = _read_exact(handle, length)
                # llama-server swaps an empty template, or the bare name "chatml", for its built-in one.
                return None if template.strip() in (b"", b"chatml") else template
    except (BenchError, struct.error) as exc:
        raise ValueError(str(exc)) from exc
    return None


@functools.lru_cache(maxsize=8)
def _template_id(path: str, size: int, modified_ns: int) -> Optional[str]:
    template = read_gguf_chat_template(path)
    return None if template is None else "gguf:" + hashlib.sha256(template).hexdigest()


def _overrides(request: Any) -> List[str]:
    words = [word for flag in (getattr(request, "backend_flags", None) or []) for word in str(flag).split()]
    flags = {word.split("=", 1)[0] for word in words}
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
            prefix + "uses the template inside the model file. Remove these settings, which would change it or "
            "how thinking is handled: %s." % ", ".join(overrides))


def require_chat_template_id(request: Any) -> str:
    """Identify the template this run will use, or refuse the run."""
    refuse_unsupported_run(request)
    prefix = "Generation preset %s " % MODEL_CHAT_TEMPLATE_PRESET
    path = getattr(request, "quant_artifact_resolved_path", None) or getattr(request, "quant_artifact", None)
    try:
        stat = os.stat(path or "")
        identity = _template_id(os.path.abspath(path), stat.st_size, stat.st_mtime_ns)
    except (OSError, ValueError) as exc:
        raise ModelChatTemplateError(prefix + "could not read the model file's metadata: %s." % exc) from exc
    if identity is None:
        raise ModelChatTemplateError(
            prefix + "needs a chat template inside the model file, and this file has none. It may be a base model, or "
            "a conversion that lost its template. Use a chat version of the file, or choose another preset to test "
            "raw text completion.")
    return identity


def result_chat_template_id(request: Any) -> Optional[str]:
    """The id for a result record, or None when the preset did not run for real."""
    return require_chat_template_id(request) if uses_model_chat_template(request) and not request.simulate else None


def chat_messages(prompt: str) -> Tuple[List[Dict[str, str]], str]:
    """Turn a benchmark prompt into messages, and say which shape was used.

    A prompt written as a transcript ends by handing over to the assistant; its
    last user turn becomes the user message. Anything else is one user message,
    even when the question quotes a conversation.
    """
    raw = str(prompt or "")
    if not raw.strip():
        raise ModelChatTemplateError("The prompt is empty.")
    trimmed = raw.rstrip()
    if trimmed.endswith("\nAssistant:"):
        body = trimmed[: -len("\nAssistant:")]
        index = body.rfind("\nUser:")
        if index >= 0 and body[index + len("\nUser:"):].strip():
            messages = [{"role": "user", "content": body[index + len("\nUser:"):].strip()}]
            if body[:index].strip():
                messages.insert(0, {"role": "system", "content": body[:index].strip()})
            return messages, "structured_messages"
    return [{"role": "user", "content": raw}], "single_user_message"


def prompt_transform(request: Any, placement: str) -> Dict[str, str]:
    return {
        "id": MODEL_CHAT_TEMPLATE_PRESET,
        "policy_id": MODEL_CHAT_TEMPLATE_PRESET,
        "state": "embedded_template_thinking_off_requested",
        "placement": placement,
        "chat_template_id": require_chat_template_id(request),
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
