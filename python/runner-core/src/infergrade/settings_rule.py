"""The settings rule, v1: the sampler and the level of reasoning that a model file is asked with, read from what its maker publishes.

Experimental, and used by no run: nothing that executes a benchmark imports this module. It is the Runner's side of a contract. There is
one implementation: the Hub uses these same reviewed bytes, pinned by digest and checked against the vectors in `schemas/settings_rule/v1/`.

`resolve` is a pure function of documents that its caller fetched at pinned commits. It opens no file, contacts no host and uses the
standard library only. Nothing that a repository published is rendered, imported or run: a chat template is read as text, and JSON is
parsed with fixed bounds on size, depth and the length of a number. Whatever a repository published, `resolve` answers: a document that
cannot be used gives no settings, and the result says why. Only an input of another shape than the one below raises, always `SettingsRuleError`.

The rule itself, in short. An entry that was reviewed for this very file goes first. Else the sampler is the maker's `generation_config.json`,
else the file's own header, which is the maker's word only with a reviewed maker row, else the server's defaults. The upstream's documents are
the maker's where the file's card names the upstream as the model it is a quantization of, or a reviewed maker row covers it. A source that
says something wrong is invalid, and the rule ends there with `settings_invalid`: nothing else answers in its place. A level of reasoning, or
the switch for thinking, is taken only where the maker's chat template declares it, the word that was sent reaches every use unchanged, and
the template in this very file's header says the same. Everything else is asked at the template's default, with its reason.

What `resolve` takes, a mapping with these keys:

  file         repository ("owner/name", as Hugging Face spells it), revision (40 hexadecimal digits), path (of the GGUF file), sha256 (of the file),
               sampling (the `general.sampling.*` keys of the file's header with their values, or None where the header has none or was not read),
               template (a chat template for the file, or None) and template_from, which says what that template is: "header", read out of
               this very file's header; "repository_copy", what Hugging Face shows for the repository's GGUF files, which need not be this
               file's; None with no template. Only "header" can confirm what the maker's template says of thinking
  lineage      what step 0 needs of each repository, the file's own first and then each one that was followed, in order. Of each:
               repository, base_model (the `base_model` of its card's front matter: a name, a list of names, or None) and tags (Hugging Face's
               tags of it, of which only `base_model:<relation>:<name>` is read). One that could not be read has `"readable": False` instead.
  same_owner_name  only where the file's card names no base that Hugging Face relates as quantized, and its name ends in -GGUF: the
               repository of that name without the ending, as Hugging Face spells it, or None where there is none. The name is a place
               to look and proves nothing: what is found there is a maker's only with a maker row for it
  upstream     revision (the pinned commit of the upstream model, or None where it cannot be read), generation_config (its
               `generation_config.json`, or None), templates (a list of `{"path", "text"}`: each of `chat_template.jinja`,
               `tokenizer_config.json`, `chat_template.json` and `<folder>/chat_template.jinja` that the repository has at that commit;
               `text` is None for one that is there and was not read. Of several templates one folder down none is read, so two of
               them, without text, say all there is to say of any number)
  maker_row    optional. A reviewed row that says the file's publisher is its maker, which nothing else establishes:
               `{"kind": "owner_of_upstream", "owner": account, "upstream": repository}`, an account as the maker of that one upstream model, or
               `{"kind": "original_publication", "repository": repository}`, this very repository as a maker's own publication. A row is for one
               upstream or one repository, never for all that an account publishes, and the shape cannot say so. The caller finds it in
               reviewed data. It must never make one up from the same owner, a matching name, or a repository that is its own upstream
  exception    optional. A reviewed entry with `sampler` and, where it has one, `reasoning`, as the listed models have them, found in one
               of two ways and no other: `{"by": "digest", "sha256": the file's own, "entry": {...}}`, or
               `{"by": "mapping", "mapping": {...}, "entry": {...}}` with a reviewed mapping row: reviewed_sha256 (the file the entry is of),
               other_sha256 (this file), same_weights and compatible_template (both true), reviewed_by and reviewed_at
  defaults     optional. `{"settings": {...}, "source": "..."}`: the pinned server's own defaults, for a file that nothing else answers for

A document (`template`, `generation_config`, `text`) is a `str`, or `bytes` as they were fetched, or None. "None" always means that the
repository at that commit has no such document, or that it cannot be read without credentials. A request that failed for another reason
is the caller's to repeat, never to pass as None.

What it returns is described at `resolve`. The names of the outcomes are in `SAMPLER`, `REASONING`, `MARKS` and `KINDS`.
"""

import bisect
import decimal
import json
import math
import re
import struct
from typing import Any, Dict, List, Mapping, Optional, Tuple

RULE = "v1"

# The index that an outcome belongs to. A maker's settings run under v0.2 as it is. A file's own settings and default settings need v0.2.1.
INDEX_MAKERS, INDEX_OTHER = "capability-index-v0.2", "capability-index-v0.2.1"
# The steps of the rule and their names. A step is tried in this order, and the first that applies is the outcome.
SAMPLER = {"S0": "exception", "S1": "maker_config", "S2": "maker_file", "S3": "file_header", "S4": "default"}
INVALID = "settings_invalid"  # the sampler's outcome where a source is invalid: no step, no settings and no index
# What a chat template can say of thinking by itself, and what the two templates of a file can come to together.
TEMPLATE_DEFAULT_REASONS = ("no_selector", "switch_rebound", "free_form", "not_exhaustive", "unknown_level", "incomplete_declaration", "conflicting_declarations", "fewer_than_two_levels", "selector_rebound",
                            "guard_bypassed")
REASONING = {"R0": ("reviewed",), "R1": ("declared_levels",), "R2": ("switch",),
             "R3": TEMPLATE_DEFAULT_REASONS + ("no_template", "no_maker_template", "templates_disagree", "file_template_not_read")}
KINDS = {"exception": "makers", "maker_config": "makers", "maker_file": "makers", "file_header": "file", "default": "default", INVALID: "invalid"}
MARKS = ("default_settings", "file_settings", "template_default_thinking")  # in the order a result lists them
ON, TEMPLATE_DEFAULT = "on", "template_default"  # what a model is asked at where it is not one of its levels
ASKED_AS = ("level", "switch", TEMPLATE_DEFAULT)  # the three ways of asking, which a result names beside what was asked
MUST_SEND = {"level": "reasoning_effort", "switch": "enable_thinking", TEMPLATE_DEFAULT: None}  # what a worker has to be able to send for each. One that cannot must not get the job
TEMPLATE_FROM = ("header", "repository_copy")  # what a file-side template is
SOURCE_STATES = ("none", "not_the_makers", "absent", "invalid", "valid")  # of a sampler source: no document; not a maker's; no temperature; invalid; a sampler

# Word for word `public_harness.SAMPLER_RANGES`, which this module does not import. A test holds the two equal.
SAMPLER_RANGES = {"temperature": (0.0, 2.0), "top_p": (0.0, 1.0), "top_k": (0, 1000), "min_p": (0.0, 1.0),
                  "repeat_penalty": (0.5, 2.0), "presence_penalty": (-2.0, 2.0), "frequency_penalty": (-2.0, 2.0)}
# What a run sends for a setting that a sampler leaves out: each one switched off. A test holds it equal to the lane's own values.
OFF = {"top_k": 0, "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0}
# The fields that are read of each source, and the setting that each one is. No other field of either document is read.
CONFIG_FIELDS = (("temperature", "temperature"), ("top_p", "top_p"), ("top_k", "top_k"), ("min_p", "min_p"), ("repetition_penalty", "repeat_penalty"))
HEADER_FIELDS = (("general.sampling.temp", "temperature"), ("general.sampling.top_p", "top_p"), ("general.sampling.top_k", "top_k"),
                 ("general.sampling.min_p", "min_p"), ("general.sampling.penalty_repeat", "repeat_penalty"))
# The levels of reasoning, the lowest first. A model is asked at the highest that its maker's template declares.
LEVELS = ("minimal", "low", "medium", "high", "xhigh", "max")
EFFORT_WORDS = frozenset(("none", "off") + LEVELS)  # what a declared set may hold. "none" and "off" are no levels
SELECTOR, SWITCH = "reasoning_effort", "enable_thinking"
STRAIGHT_FILTERS = frozenset(("default", "d", "string", "lower", "trim"))  # a name set from the selector through these alone is the selector

# Bounds. A document above its bound is not read at all.
MOST_CONFIG_BYTES = 64 * 1024  # generation_config.json
MOST_TEMPLATE_BYTES = 256 * 1024  # a chat template, wherever it was found
MOST_JSON_BYTES = 2 * 1024 * 1024  # tokenizer_config.json and chat_template.json, which hold a template among other things
MOST_DEPTH = 64  # of objects and lists inside one another in a JSON document
MOST_NUMBER = 64  # characters of one number in a JSON document
MOST_FOLLOWED = 4  # repositories that step 0 follows from the file's own
MOST_BASES, MOST_TAGS, MOST_TEMPLATES = 64, 4096, 16  # of a card's base models and a repository's tags that are looked at, and template files that may be given
MOST_WORD = 32  # characters of a quoted word in a template that is kept. A longer one is no word of any set
MOST_INLINE = 512  # words of a mapping written on the spot that are looked through

HF = "https://huggingface.co/"
_REPOSITORY = re.compile(r"[A-Za-z0-9][\w.-]{0,95}/[A-Za-z0-9][\w.-]{0,95}", re.ASCII)
_REVISION = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_GGUF_PATH = re.compile(r"(?:[\w+-][\w.+-]*/)*[\w+-][\w.+-]*\.gguf", re.ASCII)
_ONE_DOWN = re.compile(r"[\w+-][\w.+-]*/chat_template\.jinja", re.ASCII)
_SOURCE = re.compile(r"https://huggingface\.co/[\w.-]+/[\w.-]+/blob/[0-9a-f]{40}/[\w./-]+", re.ASCII)  # the job's own rule for a cited source
_GGUF_ENDING = re.compile(r"[-_.](?:gguf|GGUF)$")
_LEVEL = re.compile(r"[a-z]{1,16}")
_NO_LEVEL = frozenset(("highest", "off", "on", "none", "default"))  # what a reviewed entry may not call a level, as in the Runner's own check
TEMPLATE, TOKENIZER_CONFIG, TEMPLATE_JSON = "chat_template.jinja", "tokenizer_config.json", "chat_template.json"


class SettingsRuleError(ValueError):
    """The one error of this module: the input is not what `resolve` takes. What a repository published never raises it."""


# Reading documents --------------------------------------------------------------------------------

def _text(document: Any, most: int) -> Tuple[Optional[str], Optional[str]]:
    """A document as text, or why it is not read: not_read, too_large or not_utf8."""
    if document is None:
        return None, "not_read"
    if isinstance(document, (bytes, bytearray)):
        if len(document) > most:
            return None, "too_large"
        try:
            return bytes(document).decode("utf-8"), None
        except UnicodeDecodeError:
            return None, "not_utf8"
    if len(document) > most:  # a character is at least one byte
        return None, "too_large"
    try:
        size = len(document.encode("utf-8"))
    except UnicodeEncodeError:  # half of a surrogate pair: no text that UTF-8 can hold
        return None, "not_utf8"
    return (document, None) if size <= most else (None, "too_large")


class _Duplicate(ValueError):
    pass


def _pairs(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    found: Dict[str, Any] = {}
    for key, value in pairs:
        if key in found:
            raise _Duplicate(key)
        found[key] = value
    return found


def _whole(text: str) -> int:
    if len(text) > MOST_NUMBER:
        raise ValueError("a number is too long")
    return int(text)


def _fraction(text: str) -> decimal.Decimal:
    """A JSON number with a fraction or an exponent, exactly as it is written. No float stands between the text and what is checked of it."""
    if len(text) > MOST_NUMBER:
        raise ValueError("a number is too long")
    try:
        value = decimal.Decimal(text)
    except (decimal.DecimalException, ValueError):  # an exponent beyond any number that can be held
        raise ValueError("a number is out of range") from None
    if not value.is_finite():
        raise ValueError("a number is out of range")
    return value


def _no_constant(text: str) -> Any:
    raise ValueError("%s is no JSON" % text)


_STRUCTURE = re.compile(r'["\\\[\]{}]')


def _too_deep(text: str) -> bool:
    """Whether objects and lists lie more than MOST_DEPTH inside one another. Brackets inside strings do not count."""
    depth, in_string, escaped = 0, False, -1
    for found in _STRUCTURE.finditer(text):
        at, mark = found.start(), found.group()
        if in_string:
            if at == escaped:
                continue
            if mark == "\\":
                escaped = at + 1
            elif mark == '"':
                in_string = False
        elif mark == '"':
            in_string = True
        elif mark in "[{":
            depth += 1
            if depth > MOST_DEPTH:
                return True
        elif mark in "]}":
            depth -= 1
    return False


def _json_object(document: Any, most: int) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """A JSON document that is one object, or why it is not read. A key that stands twice anywhere in it, NaN and the infinities make it no document.

    Its numbers are exact: an int, or a Decimal of the very text. One of more than MOST_NUMBER characters, or with an exponent beyond any number
    that can be held, makes it no document.
    """
    text, why = _text(document, most)
    if text is None:
        return None, why
    if _too_deep(text):
        return None, "too_deep"
    try:
        found = json.loads(text, object_pairs_hook=_pairs, parse_int=_whole, parse_float=_fraction, parse_constant=_no_constant)
    except _Duplicate:
        return None, "duplicate_key"
    except (ValueError, RecursionError, OverflowError):
        return None, "not_json"
    return (found, None) if isinstance(found, dict) else (None, "not_an_object")


# The sampler --------------------------------------------------------------------------------------

# A number of generation_config.json is checked as it is written: an int, or a Decimal that holds the text exactly (`_fraction`). A number of a
# file's header is what the file holds in 32 or 64 bits: an int or a float. The two kinds never meet. Each of the two readers below takes its
# own kind and calls the other's no number, so a float can never stand in for a written value, nor a written value for a header's.
_EXACT = {name: (decimal.Decimal(repr(low)), decimal.Decimal(repr(high))) for name, (low, high) in SAMPLER_RANGES.items()}
_MINUS_ONE = decimal.Decimal(-1)


def _thousandths(value: Any) -> Optional[int]:
    """A written number as a whole number of thousandths, exactly, or None where it has a digit behind the third decimal.

    Only for a number within a sampler's range, so nothing here is large. No arithmetic of decimals is used, which a caller's settings could bend.
    """
    if isinstance(value, int):
        return value * 1000
    sign, digits, exponent = value.as_tuple()
    if not any(digits):
        return 0
    whole, shift = int("".join(map(str, digits))) * (-1 if sign else 1), exponent + 3
    if shift >= 0:
        return whole * 10 ** shift
    if -shift >= len(digits) or any(digits[shift:]):
        return None
    return int("".join(map(str, digits[:shift]))) * (-1 if sign else 1)


def _written_setting(name: str, value: Any) -> Tuple[Any, Optional[str]]:
    """A value of generation_config.json as a job may carry it, or why it is none. It is judged as it is written, digit for digit.

    The range first: 1.0000000000000001 is no top_p, and -1.0000000000000001 is no top_k of -1. Then at most three decimals, because that is
    what a server logs and what a job may carry; a whole number for top_k. How a value is written does not matter: 0.700 and 7e-1 are 0.7,
    20.0 is 20, and -1.0 is -1. The one translation is a top_k of -1, which is 0. What is returned is the value's whole number of
    thousandths over 1000, which is the float nearest to it: the number that a job carries for that very value.
    """
    if value is None:
        return None, "null"
    if isinstance(value, bool) or not isinstance(value, (int, decimal.Decimal)):
        return None, "not_a_number"
    low, high = _EXACT[name]
    if not (_MINUS_ONE if name == "top_k" else low) <= value <= high:
        return None, "out_of_range"
    count = _thousandths(value)
    if name == "top_k":
        return (None, "not_a_whole_number") if count is None or count % 1000 else (max(count // 1000, 0), None)  # -1 is "off" in generation_config.json. Here 0 is
    return (None, "more_than_three_decimals") if count is None else (count / 1000 + 0.0, None)  # + 0.0: no negative zero


def _as_a_file_holds(value: float) -> float:
    """The number that a file's header holds for this one: the nearest of 32 bits."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _header_setting(name: str, value: Any) -> Tuple[Any, Optional[str]]:
    """A value of a file's header as a job may carry it, or why it is none. It is the number that the file holds, an int or a float.

    The range first, on the number as it is held. Then at most three decimals: the value itself, or exactly what 32 bits hold for a value of
    three decimals, as 0.949999988 is for 0.95. Nothing nearer or further counts. A top_k of -1 is 0, and no other negative is anything.
    """
    if value is None:
        return None, "null"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None, "not_a_number"
    if isinstance(value, float) and not math.isfinite(value):
        return None, "not_a_number"
    low, high = SAMPLER_RANGES[name]
    if name == "top_k":
        if not -1 <= value <= high:
            return None, "out_of_range"
        return (None, "not_a_whole_number") if value != int(value) else (max(int(value), 0), None)
    if not low <= value <= high:
        return None, "out_of_range"
    short = round(float(value), 3) + 0.0  # + 0.0: no negative zero
    if short != value and _as_a_file_holds(short) != value:
        return None, "more_than_three_decimals"
    return short, None


def _read_sampler(found: Mapping[str, Any], fields: Tuple[Tuple[str, str], ...], written_out: bool) -> Tuple[str, Optional[Dict[str, Any]], List[str]]:
    """One source's state, its sampler, and every reason why it gives none.

    invalid: `do_sample` is false, or a field that is there is null, no number, out of range or finer than three decimals. That is looked
    at first, so a source that says something wrong is never taken for one that says nothing. absent: nothing is wrong and it names no
    temperature, so it recommends no sampler. An invalid source is rejected as a whole. Only the fields of `fields` are read. `written_out`
    says which kind of number the source holds: those of generation_config.json as they are written, or those of a file's header as held.
    """
    settings: Dict[str, Any] = {}
    reasons: List[str] = []
    if written_out and "do_sample" in found and found["do_sample"] is not True:
        reasons.append("do_sample_false" if found["do_sample"] is False else "null:do_sample" if found["do_sample"] is None else "do_sample_not_boolean")
    for theirs, ours in fields:
        if theirs in found:
            value, why = (_written_setting if written_out else _header_setting)(ours, found[theirs])
            if why:
                reasons.append("%s:%s" % (why, theirs))
            else:
                settings[ours] = value
    if reasons:
        return "invalid", None, reasons
    if "temperature" not in settings:
        return "absent", None, ["no_temperature"]
    return "valid", {name: settings[name] for name in SAMPLER_RANGES if name in settings}, []


def as_sent(settings: Mapping[str, Any]) -> Dict[str, Any]:
    """A sampler in full, as a run sends it: every setting it leaves out switched off. Two samplers are the same where these are."""
    return {name: settings[name] if name in settings else OFF[name] for name in SAMPLER_RANGES}


def _job_settings(settings: Any, name: str) -> Dict[str, Any]:
    """Settings that somebody wrote down, held to the job's own rule for them. They are returned as they are."""
    _need(isinstance(settings, Mapping) and "temperature" in settings and not set(settings) - set(SAMPLER_RANGES),
          "%s needs temperature, and allows only: %s" % (name, ", ".join(sorted(SAMPLER_RANGES))))
    for key, value in settings.items():
        low, high = SAMPLER_RANGES[key]
        _need(type(value) in (int, float) and low <= value <= high and round(value, 3) == value and (key != "top_k" or type(value) is int),
              "%s.%s must be between %s and %s, with at most three decimals" % (name, key, low, high))
    return {key: settings[key] for key in SAMPLER_RANGES if key in settings}


# Reasoning ----------------------------------------------------------------------------------------
# A chat template is text here, and nothing in it is rendered. The reader goes over the text once: it takes each tag apart into words, then
# walks the tags in order with a stack for `if` and its kin. Nothing backtracks and nothing recurses, so no template can make it slow.

_SPACE = frozenset(" \t\r\n\f\v")
_NAME_START = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_")
_DIGITS = frozenset("0123456789")
_NAME = _NAME_START | _DIGITS
_QUOTES = "'\""
_TWO = frozenset(("==", "!=", "<=", ">=", "//", "**"))
_READS_EFFORT = re.compile(r"\breasoning_effort\b", re.ASCII)
_BLOCKS = frozenset(("for", "macro", "call", "filter", "block", "with", "autoescape", "raw", "trans"))  # what opens a part of a template beside `if`
_IS, _NOT, _IN, _AND, _SET, _FOR = ("name", "is"), ("name", "not"), ("name", "in"), ("name", "and"), ("name", "set"), ("name", "for")
_OPENS, _CLOSES, _COMMA, _COLON, _EQUALS, _SAME = (("op", "["), ("op", "(")), (("op", "]"), ("op", ")")), ("op", ","), ("op", ":"), ("op", "="), ("op", "==")
Word = Tuple[str, Optional[str]]  # a word of a tag: its kind (name, attr, string, number or op) and its text. A string longer than MOST_WORD has none


def _without_comments(text: str) -> str:
    """The template without its `{# ... #}` comments. One that never ends stays."""
    kept, at = [], 0
    while True:
        start = text.find("{#", at)
        end = text.find("#}", start + 2) if start != -1 else -1
        if end == -1:
            kept.append(text[at:])
            return "".join(kept)
        kept.append(text[at:start])
        at = end + 2


def _tag(text: str, at: int, statement: bool) -> Tuple[List[Word], Optional[int]]:
    """The words of one tag from behind its opening mark, and where the tag ends: None where it never does."""
    words: List[Word] = []
    size, close, depth = len(text), "%" if statement else "}", 0
    if at < size and text[at] in "-+":
        at += 1
    while at < size:
        mark = text[at]
        if mark in _SPACE:
            at += 1
        elif mark == close and text.startswith("}", at + 1) and not depth:
            return words, at + 2
        elif mark in "-+" and text.startswith(close + "}", at + 1) and not depth:
            return words, at + 3
        elif mark in _QUOTES:
            end = at + 1
            while end < size and text[end] != mark:
                end += 2 if text[end] == "\\" else 1
            words.append(("string", text[at + 1:end] if end - at - 1 <= MOST_WORD else None))
            at = end + 1
        elif mark in _NAME_START:
            end = at + 1
            while end < size and text[end] in _NAME:
                end += 1
            words.append(("attr" if words and words[-1] == ("op", ".") else "name", text[at:end]))
            at = end
        elif mark in _DIGITS:
            end = at + 1
            while end < size and (text[end] in _NAME or text[end] == "."):
                end += 1
            words.append(("number", None))
            at = end
        elif text[at:at + 2] in _TWO:
            words.append(("op", text[at:at + 2]))
            at += 2
        else:
            if not statement:  # `}}` ends an expression only outside a mapping written in it
                depth += 1 if mark == "{" else -1 if mark == "}" and depth else 0
            words.append(("op", mark))
            at += 1
    return words, None


def _tags(text: str) -> List[Tuple[bool, List[Word]]]:
    """Every tag of a template in order: whether it is a statement (`{% %}`) or an expression (`{{ }}`), and its words. Nothing after a tag that never ends."""
    found: List[Tuple[bool, List[Word]]] = []
    at = text.find("{")
    while at != -1 and at + 1 < len(text):
        if text[at + 1] not in "%{":
            at = text.find("{", at + 1)
            continue
        words, end = _tag(text, at + 2, text[at + 1] == "%")
        if end is None:
            break
        found.append((text[at + 1] == "%", words))
        at = text.find("{", end)
    return found


def _straight(words: List[Word]) -> Optional[Tuple[str, str]]:
    """The two names of `set a = b`, where b comes through `default`, `string`, `lower` and `trim` alone: a is then what b is."""
    if len(words) < 4 or words[0] != _SET or words[1][0] != "name" or words[2] != _EQUALS:
        return None
    first, last = (4, len(words) - 1) if words[3] == ("op", "(") and words[-1] == ("op", ")") else (3, len(words))
    if first >= last or words[first][0] != "name":
        return None
    at = first + 1
    while at < last:
        if words[at] != ("op", "|") or at + 1 >= last or words[at + 1][0] != "name" or words[at + 1][1] not in STRAIGHT_FILTERS:
            return None
        at += 2
        if at < last and words[at] == ("op", "("):
            at += 1
            while at < last and words[at] != ("op", ")"):
                if words[at] == ("op", "("):
                    return None
                at += 1
            if at >= last:
                return None
            at += 1
    return str(words[1][1]), str(words[first][1])


def _selector_names(tags: List[Tuple[bool, List[Word]]]) -> frozenset:
    """`reasoning_effort` and every name that the template sets from it and nothing else: straight, or as a copy with a default for input that was not sent."""
    set_from: Dict[str, List[str]] = {}
    for statement, words in tags:
        pair = _set_from(words) if statement else None
        if pair:
            set_from.setdefault(pair[1], []).append(pair[0])
    names, todo = {SELECTOR}, [SELECTOR]
    while todo:
        for name in set_from.get(todo.pop(), ()):
            if name not in names:
                names.add(name)
                todo.append(name)
    return frozenset(names)


def _mapping(words: List[Word]) -> Optional[Tuple[str, List[Optional[str]], bool]]:
    """Of `set name = {...}`, a mapping from quoted words that holds no other mapping: its name, its keys, and whether a value of it is a quoted word."""
    last = len(words) - 1
    if last < 5 or words[0] != _SET or words[1][0] != "name" or words[2] != _EQUALS or words[3] != ("op", "{") or words[last] != ("op", "}"):
        return None
    keys: List[Optional[str]] = []
    to_words = False
    at = 4
    while at < last:
        if words[at][0] != "string" or words[at + 1] != _COLON:
            return None
        keys.append(words[at][1])
        at, inside = at + 2, 0
        start = at
        while at < last and (inside or words[at] != _COMMA):
            if words[at] in _OPENS:
                inside += 1
            elif words[at] in _CLOSES:
                inside -= 1
            if inside < 0 or words[at] in (("op", "{"), ("op", "}")):
                return None
            at += 1
        if at == start or inside:
            return None
        to_words = to_words or (at - start == 1 and words[start][0] == "string")
        at += 1
    return str(words[1][1]), keys, to_words


def _mappings(tags: List[Tuple[bool, List[Word]]]) -> Dict[str, List[Optional[str]]]:
    """The keys of each mapping that the template defines once by name."""
    return {name: held[0] for name, held in _mappings_and_kind(tags).items()}


def _mappings_and_kind(tags: List[Tuple[bool, List[Word]]]) -> Dict[str, Tuple[List[Optional[str]], bool]]:
    """Each mapping that the template defines once by name: its keys, and whether it leads from words to words."""
    found: Dict[str, Tuple[List[Optional[str]], bool]] = {}
    twice = set()
    for statement, words in tags:
        held = _mapping(words) if statement else None
        if held and held[0] in found:
            twice.add(held[0])
        elif held:
            found[held[0]] = (held[1], held[2])
    return {name: held for name, held in found.items() if name not in twice}


def _membership(words: List[Word], at: int, names: frozenset) -> Optional[Tuple[int, bool]]:
    """Where a membership test of the selector begins at this word: the place of what it is tested against, and whether the test is `not in`."""
    if at >= len(words) or words[at][0] != "name" or words[at][1] not in names or (at and words[at - 1] == _FOR):
        return None
    after = at + 1
    negated = after < len(words) and words[after] == _NOT
    after += negated
    return (after + 1, negated) if after < len(words) and words[after] == _IN else None


def _set_at(words: List[Word], at: int, maps: Mapping[str, List[Optional[str]]]) -> Optional[Tuple[List[Optional[str]], str, int]]:
    """The set at this place: a list of quoted words, or a mapping that the template defines. Its words, which of the two it is, and where it ends."""
    if at < len(words) and words[at][0] == "name" and words[at][1] in maps:
        return maps[str(words[at][1])], "mapping", at + 1  # the mapping's own list, not a copy: a template may name one mapping many times
    if at >= len(words) or words[at] not in _OPENS:
        return None
    held: List[Optional[str]] = []
    at += 1
    while at < len(words) and words[at][0] == "string":
        held.append(words[at][1])
        at += 1
        if at < len(words) and words[at] == _COMMA:
            at += 1
    return (held, "list", at + 1) if held and at < len(words) and words[at] in _CLOSES else None


def _presence(words: List[Word], at: int, names: frozenset) -> Optional[int]:
    """Where a test that the selector is there at all ends, with the `and` behind it: `x and`, `x is defined and`, `x is not none and`, `x is string and`."""
    if at >= len(words) or words[at][0] != "name" or words[at][1] not in names:
        return None
    after = at + 1
    if after < len(words) and words[after] == _IS:
        negated = after + 1 < len(words) and words[after + 1] == _NOT
        after += 1 + negated
        if after >= len(words) or words[after] not in ((("name", "none"), ("name", "undefined")) if negated else (("name", "defined"), ("name", "string"))):
            return None
        after += 1
    return after + 1 if after < len(words) and words[after] == _AND else None


def _guard(condition: List[Word], names: frozenset, maps: Mapping[str, List[Optional[str]]]) -> Optional[Tuple[List[Optional[str]], str]]:
    """The set that a condition holds the selector to, where the whole condition is that and nothing else.

    `x not in SET`, with tests before it that x is there at all; `not (x in SET)`, with such tests inside; `not x in SET`. The condition then
    holds for every word outside the set, and for nothing that the set names.
    """
    if condition[:2] == [_NOT, ("op", "(")] and condition[-1:] == [("op", ")")]:
        inner, positive, prefixed = condition[2:-1], True, True
    elif condition[:1] == [_NOT]:
        inner, positive, prefixed = condition[1:], True, False
    else:
        inner, positive, prefixed = condition, False, True
    at = 0
    while prefixed:
        end = _presence(inner, at, names)
        if end is None:
            break
        at = end
    test = _membership(inner, at, names)
    if test is None or test[1] == positive:
        return None
    held = _set_at(inner, test[0], maps)
    return (held[0], held[1]) if held and held[2] == len(inner) else None


def _tests(words: List[Word], names: frozenset, maps: Mapping[str, List[Optional[str]]]) -> Tuple[bool, List[Optional[str]]]:
    """Of one tag: whether it tests the selector for membership in a list or a mapping, and each quoted word that it compares the selector with by `==`."""
    tested = False
    compared: List[Optional[str]] = []
    for at, word in enumerate(words):
        if word[0] == "name" and word[1] in names:
            test = _membership(words, at, names)
            tested = tested or bool(test and test[0] < len(words) and (words[test[0]] in _OPENS or words[test[0]][0] == "name" and words[test[0]][1] in maps))
        elif word == _SAME and 0 < at < len(words) - 1:
            left, right = words[at - 1], words[at + 1]
            if left[0] == "name" and left[1] in names and right[0] == "string":
                compared.append(right[1])
            elif right[0] == "name" and right[1] in names and left[0] == "string":
                compared.append(left[1])
    return tested, compared


def _operative(statement: bool, words: List[Word]) -> bool:
    """Whether this tag tests `enable_thinking`: in the condition of an `if` or `elif`, or behind the `if` of a conditional expression."""
    if ("name", SWITCH) not in words:
        return False
    if statement and words[:1] in ([("name", "if")], [("name", "elif")]):
        return True
    return ("name", "if") in words and words.index(("name", "if")) < len(words) - 1 - words[::-1].index(("name", SWITCH))


def _absent(condition: List[Word], names: frozenset) -> bool:
    """Whether a condition can hold only where the input was not sent: what a branch under it sets is a default, not a new value.

    A test that the name is not there is `x is not defined`, `x is undefined`, `x is none`, `not x is defined` or `not x`. The condition is
    such tests joined by `or`, or anything joined by `and` with one such test in it. A condition with brackets is none.
    """
    if ("op", "(") in condition or ("op", ")") in condition:
        return False
    joined = ("name", "or") if ("name", "or") in condition else _AND
    if joined == ("name", "or") and _AND in condition:
        return False
    tests: List[bool] = []
    part: List[Word] = []
    for word in condition + [joined]:
        if word != joined:
            part.append(word)
            continue
        named = [one for one in part if one[0] == "name" and one[1] in names]
        rest = [one for one in part if one not in named]
        tests.append(len(named) == 1 and (part == [_NOT, named[0]] or part[:1] == [named[0]] and rest in ([_IS, _NOT, ("name", "defined")], [_IS, ("name", "undefined")], [_IS, ("name", "none")])
                                          or part == [_NOT, named[0], _IS, ("name", "defined")]))
        part = []
    return all(tests) if joined == ("name", "or") else any(tests)


def _copy(words: List[Word]) -> Optional[Tuple[str, str]]:
    """The two names of `set x = y if y is defined else ...`: x is what was sent as y, and a default only where nothing was.

    The test may also be `y is not none`, or y alone, or these joined by `and`. Where x is y, the name keeps what was sent.
    """
    if len(words) < 7 or words[0] != _SET or words[1][0] != "name" or words[2] != _EQUALS or words[3][0] != "name" or words[4] != ("name", "if") or ("name", "else") not in words:
        return None
    part: List[Word] = []
    for word in words[5:words.index(("name", "else"))] + [_AND]:
        if word != _AND:
            part.append(word)
        elif part not in ([words[3]], [words[3], _IS, ("name", "defined")], [words[3], _IS, _NOT, ("name", "none")], [words[3], _IS, _NOT, ("name", "undefined")]):
            return None
        else:
            part = []
    return str(words[1][1]), str(words[3][1])


def _set_from(words: List[Word]) -> Optional[Tuple[str, str]]:
    """The two names of a `set` that makes one name what another is: straight (`_straight`), or as a copy with a default for input that was not sent (`_copy`)."""
    return _straight(words) or _copy(words)


_FALSE, _TRUE = (("name", "false"), ("name", "False")), (("name", "true"), ("name", "True"))


def _thinking(condition: List[Word]) -> Optional[bool]:
    """What a condition says of the switch, where it says it plainly: False where it can hold only with thinking switched off, True where it is the switch being on, else None.

    Off: `not enable_thinking`, `enable_thinking is false` or `enable_thinking == false`, alone or joined with anything by `and`. On:
    `enable_thinking`, `enable_thinking is true` or `enable_thinking == true`, and nothing else. A condition with brackets or `or` says nothing plainly.
    """
    switch = ("name", SWITCH)
    if condition == [switch] or len(condition) == 3 and condition[0] == switch and condition[1] in (_IS, _SAME) and condition[2] in _TRUE:
        return True
    if ("op", "(") in condition or ("name", "or") in condition:
        return None
    part: List[Word] = []
    for word in condition + [_AND]:
        if word != _AND:
            part.append(word)
            continue
        if part == [_NOT, switch] or len(part) == 3 and part[0] == switch and part[1] in (_IS, _SAME) and part[2] in _FALSE:
            return False
        part = []
    return None


def _to_words(words: List[Word], close: int) -> bool:
    """Whether the mapping written on the spot that ends at this place leads to quoted words. One too long to look through is taken to."""
    back, depth = close, 0
    while back >= 0 and close - back <= MOST_INLINE:
        depth += 1 if words[back] == ("op", "}") else -1 if words[back] == ("op", "{") else 0
        if back < close and words[back] == _COLON and words[back + 1][0] == "string" and depth == 1:
            return True
        if not depth:
            return False
        back -= 1
    return True


def _renamed(words: List[Word], names: frozenset, kinds: Mapping[str, Tuple[List[Optional[str]], bool]]) -> bool:
    """Whether this tag looks the selector up in a mapping that leads from words to words: what comes out is another word than what went in.

    By `m[x]` or `m.get(x`, in a mapping that the template defines by name or writes on the spot. A mapping from levels to numbers is the
    template's own measure of each level. A mapping from words to words can turn high into low.
    """
    for at in range(1, len(words) - 1):
        if words[at + 1][0] != "name" or words[at + 1][1] not in names:
            continue
        if words[at] == ("op", "[") and at + 2 < len(words) and words[at + 2] == ("op", "]"):
            held = at - 1
        elif words[at] == ("op", "(") and words[at - 1] == ("attr", "get") and at >= 3 and words[at - 2] == ("op", "."):
            held = at - 3
        else:
            continue
        if words[held][0] == "name" and words[held][1] in kinds and kinds[str(words[held][1])][1] or words[held] == ("op", "}") and _to_words(words, held):
            return True
    return False


def _spans(found: List[Tuple[int, int]]) -> Tuple[List[int], List[int]]:
    """Parts of a template, each from one tag to another, as one sorted list of parts that do not overlap: where each begins, and where it ends."""
    begins: List[int] = []
    ends: List[int] = []
    for begin, end in sorted(found):
        if ends and begin <= ends[-1]:
            ends[-1] = max(ends[-1], end)
        else:
            begins.append(begin)
            ends.append(end)
    return begins, ends


def _inside(spans: Tuple[List[int], List[int]], at: int) -> bool:
    """Whether a tag lies strictly inside one of the parts."""
    place = bisect.bisect_left(spans[0], at) - 1
    return place >= 0 and at < spans[1][place]


def _targets(word: Optional[str], words: List[Word]) -> List[Word]:
    """The names that a tag gives a value: of `set`, of the variable of a `for`, of `with`, and of the parameters of a `macro`."""
    if word == "set":
        return words[1:words.index(_EQUALS) if _EQUALS in words else len(words)]
    if word == "for":
        return words[1:words.index(_IN) if _IN in words else len(words)]
    if word == "with":
        return [one for place, one in enumerate(words[:-1]) if words[place + 1] == _EQUALS]
    return words[2:] if word == "macro" else []


def _walk(tags: List[Tuple[bool, List[Word]]], names: frozenset, kinds: Mapping[str, Tuple[List[Optional[str]], bool]]) -> Dict[str, Any]:
    """What a template does with the effort selector, and with the switch.

    guards    the set of each guard, and whether it is written as a list or is a mapping. A guard is a branch of an `if` whose condition is
              `_guard`'s and whose body, for every word outside the set, raises or sets the selector to a word of the set. "Raises" is a call
              of `raise_exception` in the branch itself, or an `if` with an `else` there whose every branch raises.
    compared  each quoted word that the selector is compared with by `==`
    others    whether the selector is tested for membership anywhere in a way that is no guard
    rebound   whether the selector gets another value anywhere in the template, before a guard or behind it: a name that is the selector is
              set, by anything but a guard's own reset, a default for input that was not sent, or `off` in a branch for thinking switched
              off; or it is looked up in a mapping from words to words; or a level is given out that is not the one it was compared with or
              tested for, in a branch or in one expression; or a name that is made from it is also set to a level outright
    bypassed  whether the selector is used at a place that a guard need not have stood before. A guard counts for the part of the template
              that it stands in and for nothing outside it; one that only resets counts from itself on; and one in an `elif` counts for
              nothing unless every branch before it is for input that was not sent
    switch_rebound  whether `enable_thinking` is set by anything but a default for input that was not sent
    """
    maps = {name: held[0] for name, held in kinds.items()}
    switch = frozenset((SWITCH,))
    # Names that the template makes from the selector in some other way than as the selector: `set x = <something with the selector in it>`.
    made = frozenset(str(words[1][1]) for statement, words in tags if statement and len(words) > 3 and words[0] == _SET and words[1][0] == "name" and words[2] == _EQUALS
                     and words[1][1] not in names and any(one[0] == "name" and one[1] in names for one in words[3:]))
    compared: List[Optional[str]] = []
    others = renamed = switch_rebound = False
    guards: List[Dict[str, Any]] = []
    uses: List[int] = []
    sets: List[int] = []
    no_guard: List[int] = []  # each test that is written as a guard and lets words pass
    sets_of: Dict[int, frozenset] = {}  # the words of each set, made once: a mapping that many guards name is one set
    stack: List[List[Any]] = []  # of each open part: its word, its finished branches (of an `if`), the part or branch that is open, and whether an `if` has an `else`

    def part(at: int, condition: Optional[List[Word]] = None, within: Optional[Dict[str, Any]] = None, skippable: bool = False) -> Dict[str, Any]:
        equal = _tests(condition, names, maps)[1] if condition is not None else []
        return {"guard": _guard(condition, names, maps) if condition is not None else None, "raises": False, "resets": [], "begin": at, "end": len(tags), "within": within, "skippable": skippable,
                "absent": condition is not None and _absent(condition, names), "switch_absent": condition is not None and _absent(condition, switch), "equal": equal,
                "thinking": _thinking(condition) if condition is not None else None}

    def words_of(held: List[Optional[str]]) -> frozenset:
        if id(held) not in sets_of:
            sets_of[id(held)] = frozenset(held)
        return sets_of[id(held)]

    def close(branches: List[Dict[str, Any]]) -> None:
        for one in branches:
            if one["guard"] is not None and (one["raises"] or any(reset in words_of(one["guard"][0]) for reset in one["resets"])):
                guards.append(one)
            elif one["guard"] is not None:
                uses.append(one["begin"])  # a test that lets words pass uses the selector, and guards nothing
                no_guard.append(one["begin"])

    for at, (statement, words) in enumerate(tags):
        tested, equal = _tests(words, names, maps)
        compared.extend(equal)
        renamed = renamed or _renamed(words, names, kinds)
        top = stack[-1] if stack else None
        inside = top is not None and top[0] == "if"
        word = words[0][1] if statement and words and words[0][0] == "name" else None
        named = any(one[0] == "name" and one[1] in names for one in words)
        if word in ("if", "elif") and (word == "if" or inside):
            if word == "if":
                stack.append(["if", [], part(at, words[1:], top[2] if top else None), False])
            else:
                top[2]["end"] = at
                top[1].append(top[2])
                top[2] = part(at, words[1:], top[2]["within"], not all(one["absent"] for one in top[1]))
            others = others or (tested and stack[-1][2]["guard"] is None)
            if named and stack[-1][2]["guard"] is None:
                uses.append(at)
            continue
        others = others or tested
        straight = _set_from(words) if word == "set" else None
        if named and not (straight and straight[1] in names):  # `set a = reasoning_effort` uses nothing: it makes a the selector
            uses.append(at)
        targets = [one[1] for one in _targets(word, words) if one[0] == "name"]
        off = inside and word == "set" and top[2]["thinking"] is False and len(words) == 4 and words[3] in (("string", "off"), ("string", "none"), ("name", "none"))  # no level, where thinking is switched off
        if any(name in names for name in targets) and not (straight and straight[1] in names) and not (inside and top[2]["absent"] and word == "set") and not off:
            sets.append(at)
        if SWITCH in targets and straight != (SWITCH, SWITCH) and not (inside and top[2]["switch_absent"] and word == "set"):
            switch_rebound = True
        if inside and word == "set" and len(words) == 4 and words[3][0] == "string" and words[3][1] in EFFORT_WORDS and any(other != words[3][1] for other in top[2]["equal"]):
            renamed = True  # under `x == 'high'` a name is set to `low`: another word than the one that was sent, under whatever name
        if (tested or equal) and any(one[0] == "string" and one[1] in EFFORT_WORDS and (tested or any(other != one[1] for other in equal))
                                     and (words[place + 1:place + 2] == [("name", "if")] or place and words[place - 1] == ("name", "else")) for place, one in enumerate(words)):
            renamed = True  # the same in one expression: `'low' if x == 'high' else 'high'`, or `x if x in [...] else 'low'`
        if word == "set" and len(words) == 4 and words[1][0] == "name" and words[1][1] in made and words[3][0] == "string" and words[3][1] in LEVELS and not (inside and top[2]["absent"]):
            renamed = True  # a name that the template makes from the selector is also set to a level outright
        if not statement:
            if inside and words[:2] == [("name", "raise_exception"), ("op", "(")]:
                top[2]["raises"] = True
        elif word == "else":
            if inside:
                top[2]["end"] = at
                top[1].append(top[2])
                top[2], top[3] = part(at, None, top[2]["within"]), True
                top[2]["thinking"] = False if any(one["thinking"] for one in top[1]) else None  # the `else` of `if enable_thinking`: thinking is not on there
        elif word == "endif":
            if inside:
                stack.pop()
                top[2]["end"] = at
                branches = top[1] + [top[2]]
                close(branches)
                if top[3] and all(one["raises"] for one in branches) and stack and stack[-1][0] == "if":
                    stack[-1][2]["raises"] = True
        elif word in _BLOCKS:
            stack.append([word, [], part(at), False])
        elif word is not None and word[:3] == "end":
            if top is not None and top[0] == word[3:]:
                stack.pop()
                top[2]["end"] = at
        elif word == "set":
            if _EQUALS not in words:
                stack.append(["set", [], part(at), False])  # `set x` up to `endset`
            elif inside and len(words) == 4 and words[1][0] == "name" and words[1][1] in names and words[2] == _EQUALS and words[3][0] == "string":
                top[2]["resets"].append(words[3][1])
    for frame in stack:  # an `if` that never ends guards nothing
        if frame[0] == "if":
            for one in frame[1] + [frame[2]]:
                if one["guard"] is not None:
                    no_guard.append(one["begin"])
                    uses.append(one["begin"])
    sides = _spans([(one["begin"], one["end"]) for one in guards])  # what a guard does on its failing side is the guard, not a use and not a new value
    counted = [one for one in guards if not one["skippable"]]
    everywhere = any(one["within"] is None and one["raises"] for one in counted)
    governed = _spans([(one["within"]["begin"] if one["raises"] else one["end"], one["within"]["end"] if one["within"] is not None else len(tags)) for one in counted if one["within"] is not None or not one["raises"]])
    return {"guards": [(words_of(one["guard"][0]), one["guard"][1]) for one in guards], "compared": compared, "others": others or bool(no_guard),
            "rebound": renamed or any(not _inside(sides, at) for at in sets), "switch_rebound": switch_rebound,
            "bypassed": not everywhere and any(not _inside(sides, at) and not _inside(governed, at) for at in uses)}


def read_template(text: str) -> Dict[str, Any]:
    """What a chat template says of thinking, read as text: nothing is rendered.

    `reads_switch`: it tests `enable_thinking`, in a condition. The name in a string, in a comment or as part of another name is no test.
    `reads_effort`: it names `reasoning_effort` anywhere, which is enough to make it no template with a plain switch. `outcome` is what the
    template says by itself:

      switch, no_selector       it does not name `reasoning_effort`, and does or does not test `enable_thinking`
      switch_rebound            it tests `enable_thinking` and also sets it, so what was sent need not be what is tested
      declared_levels           it holds the effort selector to one set of words, with `levels` those of the set, the lowest first
      free_form                 it names the selector and tests it against nothing
      not_exhaustive            it tests the selector, and no test is a guard: other words pass
      conflicting_declarations  its guards hold the selector to different sets
      unknown_level             the set of its guards holds a word that is none of the six levels, `none` or `off`
      incomplete_declaration    it compares the selector with a word that the set does not hold
      fewer_than_two_levels     the set holds one level or none
      selector_rebound          the selector gets another value somewhere, before the guard or behind it, so the word that was sent need not be the one that the template goes on with
      guard_bypassed            the selector is used where its guard need not have run

    The selector is straight from the input to its uses, or the template declares nothing. Straight is: `reasoning_effort` itself, and a name
    set from a straight name and nothing else: `set x = y`, also through `default`, which acts only where nothing was sent, and through
    `string`, `lower` and `trim`, which leave every word that a run sends as it is; or as a copy with a default, `set x = y if y is not none
    else ...` (`_copy`). Every such name is the selector from then on, and is held to all of this. A straight name stays straight where it
    gets a default for input that was not sent, by a `set` in a branch whose condition holds only where nothing was sent (`_absent`); and
    where it is set to `off` or `none` in a branch that holds only with thinking switched off (`_thinking`), which no run that asks at a
    level reaches. A guard's own reset to a word of its set is the guard. Anything else that gives a straight name a value is not straight
    (`_walk`), wherever it stands. A name made from the selector in any other way is not followed. `levels_by` says whether the set is
    written as a `list` or is a `mapping` that the template defines. Where the reader is not sure, the template declares nothing.
    """
    text = _without_comments(text)
    tags = _tags(text)
    read: Dict[str, Any] = {"reads_switch": any(_operative(statement, words) for statement, words in tags), "reads_effort": bool(_READS_EFFORT.search(text)), "levels": [], "levels_by": None}
    found = _walk(tags, _selector_names(tags), _mappings_and_kind(tags))
    if not read["reads_effort"]:
        return dict(read, outcome=("switch_rebound" if found["switch_rebound"] else "switch") if read["reads_switch"] else "no_selector")
    if not found["guards"]:
        return dict(read, outcome="not_exhaustive" if found["others"] or found["compared"] else "free_form")
    words = found["guards"][0][0]
    levels = [level for level in LEVELS if level in words]
    if any(held is not words and held != words for held, _ in found["guards"]):
        return dict(read, outcome="conflicting_declarations")
    if words - EFFORT_WORDS:
        return dict(read, outcome="unknown_level")
    if set(found["compared"]) - words:
        return dict(read, outcome="incomplete_declaration")
    if len(levels) < 2:
        return dict(read, outcome="fewer_than_two_levels")
    if found["rebound"] or found["bypassed"]:
        return dict(read, outcome="selector_rebound" if found["rebound"] else "guard_bypassed")
    return dict(read, outcome="declared_levels", levels=levels, levels_by=found["guards"][0][1])


def _template_outcome(text: str) -> Dict[str, Any]:
    read = read_template(text)
    return {"outcome": read["outcome"], "levels": read["levels"], "levels_by": read["levels_by"]}


def _usable_template(document: Any) -> Tuple[Optional[str], Optional[str]]:
    text, why = _text(document, MOST_TEMPLATE_BYTES)
    return (None, "empty") if text is not None and not text.strip() else (text, why)


def _template_in(document: Any) -> Tuple[Optional[str], Optional[str]]:
    """The chat template that a JSON file holds as `chat_template`: the text itself, or of a list the entry named `default`."""
    found, why = _json_object(document, MOST_JSON_BYTES)
    if found is None:
        return None, why
    held = found.get("chat_template")
    if isinstance(held, list):
        held = next((one.get("template") for one in held if isinstance(one, dict) and one.get("name") == "default"), None)
    return _usable_template(held) if isinstance(held, str) else (None, "no_chat_template")


def _makers_template(templates: List[Mapping[str, Any]]) -> Tuple[Optional[str], Optional[str], List[str]]:
    """The maker's chat template and the file it was read from, the first that can be read in the rule's order, and a note for each that cannot."""
    by_path = {one["path"]: one["text"] for one in templates}
    below = sorted(path for path in by_path if path not in (TEMPLATE, TOKENIZER_CONFIG, TEMPLATE_JSON))
    notes: List[str] = []
    for path in (TEMPLATE, TOKENIZER_CONFIG, TEMPLATE_JSON, *(below if len(below) == 1 else ())):
        if path not in by_path:
            continue
        text, why = _template_in(by_path[path]) if path.endswith(".json") else _usable_template(by_path[path])
        if text is not None:
            return text, path, notes
        notes.append("maker_template:%s:%s" % (path, why))
    if len(below) > 1:
        notes.append("maker_template:several_one_folder_down")
    return None, None, notes


# Step 0 -------------------------------------------------------------------------------------------

def quantized_base(repository: Mapping[str, Any]) -> Optional[str]:
    """The first base model of a repository's card that Hugging Face relates as quantized, or None. `base_model` and `tags` as `resolve` takes them.

    For the caller's own loop: this is the repository to read next, at most four times from the file's own.
    """
    named = repository.get("base_model")
    bases = [named] if isinstance(named, str) else list(named[:MOST_BASES]) if isinstance(named, (list, tuple)) else []
    related: Dict[str, str] = {}
    tags = repository.get("tags")
    for tag in (tags[:MOST_TAGS] if isinstance(tags, (list, tuple)) else ()):
        parts = tag.split(":", 2) if isinstance(tag, str) else ()
        if len(parts) == 3 and parts[0] == "base_model":
            related[parts[2]] = parts[1]
    return next((base for base in bases if isinstance(base, str) and _REPOSITORY.fullmatch(base) and related.get(base) == "quantized"), None)


def name_without_gguf(repository: str) -> Optional[str]:
    """The same owner's repository of the same name without `-GGUF` at its end, or None where the name has no such ending."""
    owner, _, name = repository.partition("/")
    plain = _GGUF_ENDING.sub("", name)
    return "%s/%s" % (owner, plain) if plain and plain != name else None


def _owner(repository: str) -> str:
    return repository.partition("/")[0].lower()


# The input ----------------------------------------------------------------------------------------

def _need(holds: Any, words: str) -> None:
    if not holds:
        raise SettingsRuleError(words)


def _object(value: Any, name: str, needed: Tuple[str, ...], optional: Tuple[str, ...] = ()) -> Mapping[str, Any]:
    _need(isinstance(value, Mapping) and all(isinstance(key, str) for key in value) and set(needed) <= set(value) <= set(needed) | set(optional),
          "%s must have %s%s" % (name, ", ".join(needed), " and may have %s" % ", ".join(optional) if optional else ""))
    return value


def _document(value: Any, name: str) -> Any:
    _need(value is None or isinstance(value, (str, bytes, bytearray)), "%s must be text, bytes or None" % name)
    return value


def _repository(value: Any, name: str) -> str:
    _need(isinstance(value, str) and _REPOSITORY.fullmatch(value), "%s must be a repository as owner/name" % name)
    return value


def _digest(value: Any, name: str) -> str:
    _need(isinstance(value, str) and _SHA256.fullmatch(value), "%s must be the 64 hexadecimal digits of a SHA-256" % name)
    return value


def _upstream_of(documents: Mapping[str, Any], file: Mapping[str, Any]) -> Dict[str, Any]:
    """Step 0. The upstream model of the file: by its card, else by the same owner's name, else the repository itself."""
    lineage = documents["lineage"]
    _need(isinstance(lineage, (list, tuple)) and 1 <= len(lineage) <= MOST_FOLLOWED + 1, "lineage must be the file's repository and at most %d that were followed" % MOST_FOLLOWED)
    for place, one in enumerate(lineage):
        if isinstance(one, Mapping) and one.get("readable") is False:
            _need(place and set(one) == {"repository", "readable"}, "lineage: a repository that could not be read has repository and readable alone, and the file's own is never one")
        else:
            _object(one, "lineage[%d]" % place, ("repository", "base_model", "tags"), ("readable",))
            _need(one.get("readable", True) is True, "lineage[%d].readable must be true or false" % place)
        _repository(one["repository"], "lineage[%d].repository" % place)
    _need(lineage[0]["repository"] == file["repository"], "lineage must begin with the file's own repository")
    followed: List[Dict[str, str]] = []
    at = lineage[0]
    while len(followed) < MOST_FOLLOWED and at.get("readable", True):
        named = quantized_base(at)
        if named is None:
            break
        _need(len(lineage) > len(followed) + 1, "lineage is incomplete: %s names %s as the model it is a quantization of, and that one is not given" % (at["repository"], named))
        at = lineage[len(followed) + 1]
        followed.append({"named": named, "repository": at["repository"]})
    _need(len(lineage) == len(followed) + 1, "lineage holds a repository that the rule does not follow")
    plain = name_without_gguf(file["repository"]) if not followed else None
    if plain is None:
        _need(documents.get("same_owner_name") is None, "same_owner_name goes with a file whose card names no quantized base and whose repository's name ends in -GGUF")
        same = None
    else:
        _need("same_owner_name" in documents, "same_owner_name is needed: the repository %s as Hugging Face spells it, or None where there is none" % plain)
        same = documents["same_owner_name"]
        _need(same is None or isinstance(same, str) and same.lower() == plain.lower(), "same_owner_name must be the repository %s, or None" % plain)
    if followed:
        return {"repository": followed[-1]["repository"], "found_by": "card", "followed": followed, "readable": bool(at.get("readable", True))}
    if same is not None:
        return {"repository": _repository(same, "same_owner_name"), "found_by": "same_owner_name", "followed": [], "readable": True}
    return {"repository": file["repository"], "found_by": "itself", "followed": [], "readable": True}


def _maker_row(documents: Mapping[str, Any], file: Mapping[str, Any], found: Mapping[str, Any]) -> Optional[str]:
    """The kind of the reviewed row that says the file's publisher is its maker, held to this file. Nothing here infers one."""
    row = documents.get("maker_row")
    if row is None:
        return None
    _need(isinstance(row, Mapping) and row.get("kind") in ("owner_of_upstream", "original_publication"), "maker_row.kind must be owner_of_upstream or original_publication")
    if row["kind"] == "owner_of_upstream":
        _object(row, "maker_row", ("kind", "owner", "upstream"))
        _need(isinstance(row["owner"], str) and row["owner"].lower() == _owner(file["repository"]) and _repository(row["upstream"], "maker_row.upstream").lower() == found["repository"].lower(),
              "maker_row names another account than the file's publisher, or another upstream than the file's")
    else:
        _object(row, "maker_row", ("kind", "repository"))
        _need(_repository(row["repository"], "maker_row.repository").lower() == file["repository"].lower(), "maker_row names another repository than the file's")
    return str(row["kind"])


def _reviewed(documents: Mapping[str, Any], file: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The reviewed entry that the caller found for this very file, by its digest or by a mapping row, held to the Runner's own rules for a listed model.

    An entry reaches a file in these two ways alone. Not by a parent that a card claims, not by an owner's name, not by a missing base.
    """
    given = documents.get("exception")
    if given is None:
        return None
    _need(isinstance(given, Mapping) and given.get("by") in ("digest", "mapping"), "exception.by must be digest or mapping")
    if given["by"] == "digest":
        _object(given, "exception", ("by", "sha256", "entry"))
        _need(_digest(given["sha256"], "exception.sha256") == file["sha256"], "exception.sha256 is not this file's digest: an entry by digest is for that very file")
    else:
        _object(given, "exception", ("by", "mapping", "entry"))
        row = _object(given["mapping"], "exception.mapping", ("reviewed_sha256", "other_sha256", "same_weights", "compatible_template", "reviewed_by", "reviewed_at"))
        _need(_digest(row["other_sha256"], "exception.mapping.other_sha256") == file["sha256"] and _digest(row["reviewed_sha256"], "exception.mapping.reviewed_sha256") != file["sha256"],
              "exception.mapping must name the reviewed file and, as the other one, this file")
        _need(row["same_weights"] is True and row["compatible_template"] is True, "exception.mapping must say that the weights are the same and the template is compatible: nothing else shares an entry")
        _need(all(isinstance(row[key], str) and 1 <= len(row[key]) <= 100 for key in ("reviewed_by", "reviewed_at")), "exception.mapping needs who reviewed it and when")
    entry = given["entry"]
    _need(isinstance(entry, Mapping) and isinstance(entry.get("sampler"), Mapping) and set(entry["sampler"]) == {"settings", "source"}, "exception.entry needs a sampler with settings and source")
    sampler = {"settings": _job_settings(entry["sampler"]["settings"], "exception.entry.sampler.settings"), "source": entry["sampler"]["source"]}
    _need(isinstance(sampler["source"], str) and len(sampler["source"]) <= 300 and _SOURCE.fullmatch(sampler["source"]), "exception.entry.sampler.source must be a Hugging Face file link at a fixed revision")
    reasoning = entry.get("reasoning")
    if reasoning is not None:
        _need(isinstance(reasoning, Mapping) and {"switch", "levels", "source"} <= set(reasoning) and type(reasoning["switch"]) is bool and isinstance(reasoning["levels"], (list, tuple))
              and len(reasoning["levels"]) <= 16 and all(isinstance(level, str) and _LEVEL.fullmatch(level) for level in reasoning["levels"]),
              "exception.entry.reasoning needs switch (true or false), levels (the lowest first, each one word) and source")
        _need(len(set(reasoning["levels"])) == len(reasoning["levels"]) and not set(reasoning["levels"]) & _NO_LEVEL and (reasoning["switch"] or not reasoning["levels"]),
              "exception.entry.reasoning.levels are the efforts that the maker names, each once, of a model that thinks")
        _need(isinstance(reasoning["source"], str) and len(reasoning["source"]) <= 300 and _SOURCE.fullmatch(reasoning["source"]), "exception.entry.reasoning.source must be a Hugging Face file link at a fixed revision")
        reasoning = {"switch": reasoning["switch"], "levels": list(reasoning["levels"]), "source": reasoning["source"]}
    return {"by": given["by"], "sampler": sampler, "reasoning": reasoning}


def _checked(documents: Any) -> Dict[str, Any]:
    """The input, held to its shape. Everything that may raise for an input of another shape is here or in what this calls."""
    _object(documents, "the input", ("file", "lineage", "upstream"), ("same_owner_name", "maker_row", "exception", "defaults"))
    file = _object(documents["file"], "file", ("repository", "revision", "path", "sha256", "sampling", "template", "template_from"))
    _repository(file["repository"], "file.repository")
    _need(isinstance(file["revision"], str) and _REVISION.fullmatch(file["revision"]), "file.revision must be a commit of 40 hexadecimal digits")
    _need(isinstance(file["path"], str) and len(file["path"]) <= 300 and _GGUF_PATH.fullmatch(file["path"]), "file.path must be the path of one GGUF file")
    _digest(file["sha256"], "file.sha256")
    _need(file["sampling"] is None or isinstance(file["sampling"], Mapping), "file.sampling must be the general.sampling keys of the file's header, or None")
    _document(file["template"], "file.template")
    _need(file["template_from"] in TEMPLATE_FROM if file["template"] is not None else file["template_from"] is None,
          "file.template_from must say what file.template is: header, read from this very file, or repository_copy; and None with no template")
    upstream = _object(documents["upstream"], "upstream", ("revision", "generation_config", "templates"))
    _need(upstream["revision"] is None or isinstance(upstream["revision"], str) and _REVISION.fullmatch(upstream["revision"]), "upstream.revision must be a commit of 40 hexadecimal digits, or None")
    _document(upstream["generation_config"], "upstream.generation_config")
    templates = upstream["templates"]
    _need(isinstance(templates, (list, tuple)) and len(templates) <= MOST_TEMPLATES, "upstream.templates must be a list of at most %d files" % MOST_TEMPLATES)
    for one in templates:
        _object(one, "each of upstream.templates", ("path", "text"))
        _need(isinstance(one["path"], str) and len(one["path"]) <= 300 and (one["path"] in (TEMPLATE, TOKENIZER_CONFIG, TEMPLATE_JSON) or _ONE_DOWN.fullmatch(one["path"])),
              "upstream.templates takes %s, %s, %s and <folder>/%s" % (TEMPLATE, TOKENIZER_CONFIG, TEMPLATE_JSON, TEMPLATE))
        _document(one["text"], "upstream.templates: text")
    _need(len({one["path"] for one in templates}) == len(templates), "upstream.templates names a file twice")
    found = _upstream_of(documents, file)
    _need(upstream["revision"] is not None or upstream["generation_config"] is None and not templates, "upstream has documents and no revision that they were read at")
    _need(found["readable"] or upstream["revision"] is None, "upstream has a revision, and lineage says that the upstream could not be read")
    maker_row = _maker_row(documents, file, found)
    defaults = documents.get("defaults")
    if defaults is not None:
        _object(defaults, "defaults", ("settings", "source"))
        _need(isinstance(defaults["source"], str) and 1 <= len(defaults["source"]) <= 300, "defaults.source must say where the defaults are from, in at most 300 characters")
        defaults = {"settings": _job_settings(defaults["settings"], "defaults.settings"), "source": defaults["source"]}
    # Only a card that names the upstream as the model this file is a quantization of makes its documents a maker's by itself. An upstream that
    # was found by the same owner's name, and a repository that is its own upstream, were only located: their documents are a maker's with a
    # reviewed row for that upstream, or for a repository that is its own upstream a row for that very repository, and not without.
    covered = maker_row == "owner_of_upstream" or maker_row is not None and found["found_by"] == "itself"
    return {"file": file, "upstream": upstream, "found": found, "templates": list(templates), "maker_row": maker_row, "makers_documents": found["found_by"] == "card" or covered,
            "exception": _reviewed(documents, file), "defaults": defaults}


# The rule -----------------------------------------------------------------------------------------

def _blob(repository: str, revision: str, path: str) -> str:
    return "%s%s/blob/%s/%s" % (HF, repository, revision, path)


def _sampler(given: Mapping[str, Any], notes: List[str]) -> Dict[str, Any]:
    file, upstream, found = given["file"], given["upstream"], given["found"]

    def outcome(step: Optional[str], settings: Optional[Dict[str, Any]], source: Optional[str], states: Dict[str, str]) -> Dict[str, Any]:
        name = SAMPLER[step] if step else INVALID
        return {"step": step, "outcome": name, "settings": settings, "effective": as_sent(settings) if settings is not None else None,
                "origins": {key: name if key in settings else "off" for key in SAMPLER_RANGES} if settings is not None else {}, "source": source, "sources": states}

    if given["exception"]:  # S0
        return outcome("S0", dict(given["exception"]["sampler"]["settings"]), given["exception"]["sampler"]["source"], {})
    states = {"maker_config": "none", "file_header": "none"}
    config = header = None
    if upstream["generation_config"] is not None and not given["makers_documents"]:
        states["maker_config"] = "not_the_makers"
        notes.append("maker_config:not_the_makers")
    elif upstream["generation_config"] is not None:
        held, why = _json_object(upstream["generation_config"], MOST_CONFIG_BYTES)
        states["maker_config"], config, reasons = _read_sampler(held, CONFIG_FIELDS, True) if held is not None else ("invalid", None, [str(why)])
        notes.extend("maker_config:%s" % reason for reason in reasons)
    if file["sampling"] is not None:
        states["file_header"], header, reasons = _read_sampler(file["sampling"], HEADER_FIELDS, False)
        notes.extend("file_header:%s" % reason for reason in reasons)
    if config is not None:  # S1, which goes before the header whatever that holds
        if header is not None and as_sent(header) != as_sent(config):
            notes.append("file_header:differs_from_maker_config")
        return outcome("S1", config, _blob(found["repository"], upstream["revision"], "generation_config.json"), states)
    if states["maker_config"] == "invalid":  # a source that is there and wrong ends the rule: nothing else answers in its place
        return outcome(None, None, None, states)
    if header is not None:  # S2 or S3
        return outcome("S2" if given["maker_row"] is not None else "S3", header, _blob(file["repository"], file["revision"], file["path"]), states)
    if states["file_header"] == "invalid":
        return outcome(None, None, None, states)
    defaults = given["defaults"]  # S4
    return outcome("S4", dict(defaults["settings"]) if defaults else None, defaults["source"] if defaults else None, states)


def _reasoning(given: Mapping[str, Any], notes: List[str]) -> Dict[str, Any]:
    file, upstream, found = given["file"], given["upstream"], given["found"]

    def outcome(step: str, name: str, levels: List[str], switch: bool, origin: Optional[str], source: Optional[str], read: List[Dict[str, Any]]) -> Dict[str, Any]:
        """`level` is the level that the model has to be asked at, and is None wherever no level is asked: nobody can take the template's default for the highest."""
        asked_as = "level" if levels else "switch" if switch else TEMPLATE_DEFAULT
        return {"step": step, "outcome": name, "asked": levels[-1] if levels else ON if switch else TEMPLATE_DEFAULT, "asked_as": asked_as, "level": levels[-1] if levels else None,
                "worker_must_send": MUST_SEND[asked_as], "levels": levels,
                "from": origin, "source": source, "file_template": file["template_from"], "templates": [{key: one[key] for key in ("from", "path", "outcome", "levels", "levels_by")} for one in read]}

    if given["exception"]:  # R0
        held = given["exception"]["reasoning"]
        return outcome("R0", "reviewed", list(held["levels"]) if held else [], bool(held and held["switch"]), "exception", held["source"] if held else None, [])
    maker = file_side = None
    if given["templates"] and not given["makers_documents"]:
        notes.append("maker_template:not_the_makers")
    else:
        text, path, why = _makers_template(given["templates"])
        notes.extend(why)
        if text is not None:
            maker = {"from": "maker_template", "path": path, "source": _blob(found["repository"], upstream["revision"], str(path)), **_template_outcome(text)}
    if file["template"] is not None:
        text, problem = _usable_template(file["template"])
        if text is None:
            notes.append("file_template:%s" % problem)
        else:
            file_side = {"from": "file_template", "path": file["path"], "source": _blob(file["repository"], file["revision"], file["path"]), **_template_outcome(text)}
    read = [one for one in (maker, file_side) if one is not None]
    selects = ("declared_levels", "switch")
    if maker is None:  # only a maker's template can say how the model is asked. What the file's says is kept, and counts for nothing
        name = "no_template" if file_side is None else "no_maker_template" if file_side["outcome"] in selects else file_side["outcome"]
        return outcome("R3", name, [], False, "file_template" if file_side else None, file_side["source"] if file_side else None, read)
    if maker["outcome"] not in selects:
        name = maker["outcome"]
    elif file_side is not None and (file_side["outcome"], file_side["levels"]) != (maker["outcome"], maker["levels"]):
        name = "templates_disagree"
    elif file_side is None or file["template_from"] != "header":  # what the maker's template selects counts only where this very file's own says the same
        name = "file_template_not_read"
    else:
        name = maker["outcome"]
    step = next(step for step, names in REASONING.items() if name in names)
    return outcome(step, name, list(maker["levels"]) if step == "R1" else [], step == "R2", "maker_template", maker["source"], read)


def _resolve(documents: Any) -> Dict[str, Any]:
    given = _checked(documents)
    found = given["found"]
    notes: List[str] = []
    sampler = _sampler(given, notes)
    reasoning = _reasoning(given, notes)
    kind = KINDS[sampler["outcome"]]
    marked = {"default_settings": kind == "default", "file_settings": kind == "file", "template_default_thinking": reasoning["step"] == "R3"}
    return {"settings_rule": RULE, "index": {"makers": INDEX_MAKERS, "invalid": None}.get(kind, INDEX_OTHER), "kind": kind, "marks": [mark for mark in MARKS if marked[mark]],
            "exception": given["exception"]["by"] if given["exception"] else None,
            "upstream": {"repository": found["repository"], "revision": given["upstream"]["revision"], "found_by": found["found_by"], "followed": found["followed"], "maker_row": given["maker_row"]},
            "sampler": sampler, "reasoning": reasoning, "notes": notes}


def resolve(documents: Mapping[str, Any]) -> Dict[str, Any]:
    """The settings that the rule gives one model file. The module's text says what `documents` holds.

    Returns a plain dictionary that JSON can hold, the same for the same input, byte for byte where it is written with sorted keys:

      settings_rule  "v1"
      index          the index that the outcome belongs to: capability-index-v0.2 for a maker's settings, capability-index-v0.2.1 for a file's own
                     and for default settings, None where a source is invalid
      kind           makers, file, default or invalid: whose sampler it is
      marks          of default_settings, file_settings and template_default_thinking those that apply, in that order
      exception      digest or mapping where a reviewed entry answered, else None
      upstream       repository, revision, found_by (card, same_owner_name or itself), followed (each step of the card's way: the name
                     that was written and the repository that answered) and maker_row (the kind of the row that was given, or None)
      sampler        step (S0 to S4, or None), outcome (exception, maker_config, maker_file, file_header, default or settings_invalid),
                     settings (what the source names; None where nothing gives any), effective (every setting as a run sends it, those that the
                     source leaves out switched off), origins (of each effective setting the outcome it came from, or "off"), source (the link to
                     the file that was read, at its commit) and sources (the state of the maker's config and of the file's header, of SOURCE_STATES)
      reasoning      step (R0 to R3), outcome (of REASONING), asked (a level, "on" or "template_default"), asked_as (level, switch or
                     template_default), level (the level that a run has to be asked at; None wherever none is asked), worker_must_send
                     (reasoning_effort or enable_thinking where a level or the switch is asked: a worker that cannot send it must not get the
                     job, since it would ask at the template's default; None where nothing is sent), levels (the declared ones,
                     the lowest first; empty unless the outcome is declared_levels or reviewed), from (exception, maker_template, file_template or
                     None), source, file_template (what the file-side template was: header, repository_copy or None) and templates (what each
                     template that could be read says by itself)
      notes          why a source was not used, as `<source>:<reason>`, in the order the rule came to them

    Raises `SettingsRuleError`, and nothing else, for an input of another shape.
    """
    try:
        return _resolve(documents)
    except SettingsRuleError:
        raise
    except Exception as error:  # nothing is known to come here. Should something, it is still this module's one error
        raise SettingsRuleError("the input could not be read (%s)" % type(error).__name__) from None
