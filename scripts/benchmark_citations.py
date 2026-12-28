#!/usr/bin/env python3
"""Which benchmarks do the model cards of new open-weight models cite? A count that can be run again.

    python3 scripts/benchmark_citations.py collect --since 2026-10-14 --until 2026-12-24 --output FOLDER
    python3 scripts/benchmark_citations.py tally FOLDER [--definition capability-index-v1.0-candidate.4]

`collect` asks the Hugging Face Hub, without a token, which text models the makers in
runtime/capability_index/model_makers.json published in the window, and saves the README of each with its id, date,
revision, licence, size and whether it is gated. A gated repository is never read. It also names organisations
outside the list whose new models are downloaded a lot. `tally` reads those READMEs and counts, for every benchmark in
runtime/capability_index/benchmark_names.json, in how many releases a card cites it as an evaluation and in how many
it stands in a list of training data, overall and by model size, and holds the count against an index definition.
It writes citations.json (ids, dates, revisions and counts; of the cards' text only short table labels) and citations.txt.

Only huggingface.co is asked, slowly. Nothing here runs a model or a benchmark. docs/benchmark_citations.md is the guide.
"""
from __future__ import annotations

import argparse
import bisect
from datetime import date, datetime, timedelta, timezone
import hashlib
import html
import http.client
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import capability_index_definition as index_definition  # noqa: E402

FOLDER = ROOT / "runtime/capability_index"
CACHE = Path.home() / ".cache/infergrade/benchmark_cards"  # the cards of a collection stay on this machine
MAKERS, NAMES = FOLDER / "model_makers.json", FOLDER / "benchmark_names.json"
MAKERS_SCHEMA, NAMES_SCHEMA = "infergrade.model_makers.experimental_v1", "infergrade.benchmark_names.experimental_v1"
COLLECTION_SCHEMA, TALLY_SCHEMA = "infergrade.benchmark_citations.collection.experimental_v1", "infergrade.benchmark_citations.experimental_v1"
HUB = "https://huggingface.co/"
AGENT = "benchmark-citations/1 (python-urllib)"  # names no person and no project
LARGEST_REPLY, LARGEST_CARD = 64_000_000, 2_000_000  # bytes: a page of the Hub's list with its chat templates is about 1 MB, a card a few hundred KB at most
# By total parameters. A mixture-of-experts model is placed by its total, and its active parameters are noted.
SIZE_CLASSES = (("small", "up to 8B", 8e9), ("medium", "over 8B to 20B", 20e9), ("large", "over 20B", float("inf")))
UNKNOWN_SIZE = "unknown"
# The definition's rules, as far as a count can apply them. A person applies the rest.
ADMIT_AT = 3  # "cited in current model release cards": at least this many releases in the window, overall or in one size class
# A count the rules may be applied to: nothing went wrong while collecting, a card was read for at least half of the releases,
# and at least this many releases cite a known benchmark. Otherwise "no card cites it" says something about the count, not the benchmark.
FIT_CITING = 10
LONGEST_LABEL = 60  # characters of a table label that is kept as an unrecognised name. Nothing longer of a card is ever written down
NOT_HELD_SHOWN = 20
RELEASE_RULE = (
    "A release is one model, or several variants of one model published together, by a maker in the makers file.",
    "Its repositories were created in the window (Hugging Face createdAt, UTC) and are public. Each has one of the makers file's pipeline "
    "tags, or no pipeline tag and a chat template.",
    "Left out: a quantisation, adapter, merge or draft model of another organisation's model; an adapter, merge or draft model of the "
    "maker's own; and a helper model, which has one of the makers file's helper tags (speculative-decoding) or helper words in its name (draft).",
    "Kept: a fine-tune, of the maker's own base model or of another organisation's. Makers publish such models under their own names "
    "with their own evaluations. The makers file can leave fine-tunes of other organisations' models out.",
    "Formats are one model: repositories whose names differ only by a format word of the makers file (GGUF, MLX, NVFP4, BF16 ...), or that "
    "declare themselves a quantisation of the maker's own repository, count as that model. A new format of a model from before the window "
    "is left out, and so is a format of a model that the rule leaves out or that has another pipeline tag.",
    "Variants are one release: models of one maker with the same base name, which is the name up to the first size (35B, A3B, E2B) "
    "without the makers file's variant words (mini, flash, base, preview ...), first published within {days} days of the first of them.",
    "Organisations that the makers file gives the same 'who' are one maker: one model under two of them is one model.",
    "One card is read for each model: the repository named like the model, else its other repositories, full copies before quantised "
    "ones and the oldest first. A gated repository is never read; a model whose repositories are all gated is 'gated, not read'.",
)
BLIND_SPOTS = (
    "Tables published as images are not read. A card with a picture that looks like results is counted as such, and its benchmarks are under-counted.",
    "Gated repositories are not read. They are listed.",
    "Only the README is read: not a paper, a blog post, or the card's metadata block.",
    "A benchmark counts as an evaluation when a card names it anywhere outside a training-data section. Most such names stand in tables "
    "or evaluation sections; the number of releases that name one only elsewhere is in citations.json, and may include a passing remark.",
    "Training data is found by section headings that name data (training data, datasets, corpus). A card that names its training data "
    "under a heading such as 'Training', or in running text, is missed.",
    "A name in a training-data section is a reason to look, not proof: a card may list a benchmark's separate training split, or tasks 'like' a benchmark.",
    "Only the makers file's organisations are counted. Unlisted organisations are looked for only among the Hub's most downloaded and trending text models.",
    "The release rule goes by names, dates, tags and declared base models. Makers also publish checkpoints, helper models and narrow "
    "fine-tunes, which count as releases when nothing declares what they are; most cite no benchmark, so shares are given of the releases "
    "that cite at least one. Versions published together (4 and 4.1) are two releases. Two models whose names differ before the size are two releases.",
    "A repository that was created before the window and made public inside it is taken for an older model and left out with its formats: "
    "the Hub gives the day a repository was created, not the day it was published.",
    "A model's size is what its name states, else the Hub's parameter count, else the card's text. The Hub's count can differ from the name.",
    "Unrecognised names come from tables only, are table labels of at most 60 characters, and include labels that are not benchmarks. A label in one release is kept only "
    "when it looks like a benchmark's name (bench, eval, QA ...), so a new benchmark with another kind of name shows up with its second release.",
)


class Problem(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------------------- the Hub

class _OnlyTheHub(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D102
        if not newurl.startswith(HUB):
            raise urllib.error.HTTPError(newurl, code, "redirected away from huggingface.co", headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class Hub:
    """huggingface.co without a login: one request at a time, a pause before each, and a wait when it says to slow down."""

    def __init__(self, pause: float = 1.0, sleep: Callable[[float], None] = time.sleep) -> None:
        self.pause, self.sleep, self.requests = pause, sleep, 0
        self._opener = urllib.request.build_opener(_OnlyTheHub)

    def get(self, url: str, most: int = LARGEST_REPLY) -> Tuple[int, Mapping[str, str], bytes]:
        """Status, headers and body. Raises Problem when the Hub does not answer after five tries, or answers more than `most` bytes."""
        if not url.startswith(HUB):
            raise Problem("only huggingface.co is asked, not %s" % url)
        last: Any = "it kept asking to slow down"
        for attempt in range(5):
            self.sleep(self.pause)
            self.requests += 1
            try:
                with self._opener.open(urllib.request.Request(url, headers={"User-Agent": AGENT}), timeout=60) as reply:
                    body = reply.read(most + 1)
                    if len(body) > most:
                        raise Problem("the reply to %s is larger than %d MB" % (url, most // 1_000_000))
                    return reply.status, dict(reply.headers.items()), body
            except urllib.error.HTTPError as error:
                if error.code == 429 or error.code >= 500:
                    wait = error.headers.get("Retry-After", "") if error.headers else ""
                    self.sleep(min(300.0, float(wait) if wait.isdigit() else 30.0 * (attempt + 1)))
                    continue
                return error.code, dict(error.headers.items()) if error.headers else {}, b""
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as error:  # a reply cut short is an HTTPException
                last = error
                self.sleep(10.0 * (attempt + 1))
        raise Problem("huggingface.co did not answer %s: %s" % (url, last))

    def json(self, url: str) -> Tuple[int, Mapping[str, str], Any]:
        status, headers, body = self.get(url)
        try:
            return status, headers, json.loads(body) if status == 200 else None
        except ValueError:
            raise Problem("the reply to %s is not JSON" % url) from None


def written(value: Any, depth: int = 0) -> str:
    """JSON that a person can read and a diff can follow: one release, one model, one benchmark to a line."""
    compact = json.dumps(value, ensure_ascii=False, separators=(", ", ": "))
    if not isinstance(value, (dict, list)) or not value or depth >= 4 or (depth and len(compact) <= 1500):
        return compact
    pad = " " * (depth + 1)
    if isinstance(value, dict):
        inside = [pad + json.dumps(key, ensure_ascii=False) + ": " + written(item, depth + 1) for key, item in value.items()]
    else:
        inside = [pad + written(item, depth + 1) for item in value]
    return "%s\n%s\n%s%s" % ("{" if isinstance(value, dict) else "[", ",\n".join(inside), " " * depth, "}" if isinstance(value, dict) else "]")


def _next_page(headers: Mapping[str, str]) -> str:
    found = re.search(r'<([^>]+)>;\s*rel="next"', {key.lower(): value for key, value in headers.items()}.get("link", ""))
    return found.group(1) if found else ""


def listed(hub: Any, query: Sequence[Tuple[str, str]], stop: Callable[[Mapping[str, Any]], bool] = lambda repo: False, pages: int = 50) -> List[Dict[str, Any]]:
    """The Hub's list of models for a query, page by page, up to the first repository at which `stop` says enough."""
    url, found = HUB + "api/models?" + urllib.parse.urlencode(query), []
    for _ in range(pages):
        status, headers, page = hub.json(url)
        if status != 200 or not isinstance(page, list):
            raise Problem("the Hub answered %s to %s" % (status if status != 200 else "something that is no list", url))
        for repo in page:
            if stop(repo):
                return found
            found.append(repo)
        url = _next_page(headers)
        if not url or not page:
            break
    return found


# ------------------------------------------------------------------------------------------- what counts as a release

def load_makers(path: Path = MAKERS) -> Dict[str, Any]:
    text = Path(path).read_bytes()
    makers = json.loads(text)
    if makers.get("schema_version") != MAKERS_SCHEMA:
        raise Problem("%s is not a makers file in the format %s" % (path, MAKERS_SCHEMA))
    names = [one["organisation"] for one in makers["makers"]]
    if len({name.lower() for name in names}) != len(names):
        raise Problem("%s names an organisation twice" % path)
    makers["sha256"] = hashlib.sha256(text).hexdigest()
    return makers


_SIZE = re.compile(r"^(?:(\d+(?:\.\d+)?)([kmbt]))?(?:-?([ae])(\d+(?:\.\d+)?)b)?$", re.I)
_UNITS = {"k": 1e3, "m": 1e6, "b": 1e9, "t": 1e12}
_FULL_PRECISION = ("bf16", "fp32")  # a copy in these formats holds every parameter, so the Hub's count of it is the model's


def _tokens(name: str) -> List[str]:
    return [token for token in re.split(r"[-_ ]+", name) if token]


def _is_size(token: str) -> bool:
    return bool(_SIZE.match(token)) and bool(re.search(r"\d", token))


def _format_words(makers: Mapping[str, Any]) -> "re.Pattern[str]":
    words = "|".join(sorted((re.escape(word) for word in makers["format_words"]), key=len, reverse=True))
    return re.compile(r"(?:^|(?<=[-_. ]))(?:%s|q\d+(?:_[0-9a-z]+)*|\d+bits?|w\d+a\d+)(?=$|[-_. ])" % words, re.I)


def model_name(repository: str, makers: Mapping[str, Any]) -> str:
    """The repository's name without its format words: `Dory2.0-4B-NVFP4` and `Dory2.0-4B-GGUF` are the model `Dory2.0-4B`."""
    name = repository.split("/")[-1]
    bare = re.sub(r"[-_. ]{2,}", "-", _format_words(makers).sub("", name)).strip("-_. ")
    return bare or name


def stem(name: str, makers: Mapping[str, Any]) -> str:
    """What the variants of one model share: the name up to its first size, without variant words, in lower case.
    `Sage-NCP-Preview-9B-Base` and `Sage-NCP-Preview-9B-Instruct` are both `sage-ncp`; a name without a size keeps all its other words."""
    words, kept = {word.lower() for word in makers["variant_words"]}, []
    for token in _tokens(name):
        if _is_size(token):
            if kept:
                break
            continue
        if token.lower() not in words:
            kept.append(token.lower())
    return "-".join(kept) or name.lower()


def size_in_name(name: str) -> Tuple[Optional[float], Optional[float], str]:
    """Total and active parameters as a name states them: 35B-A3B, 35BA3B, 105b, 1T. E2B is an effective size: noted, and not a total."""
    total = active = None
    note = ""
    for token in _tokens(name):
        if not _is_size(token):
            continue
        found = _SIZE.match(token)
        if found.group(1) and found.group(2).lower() in "bt" and total is None:
            total = float(found.group(1)) * _UNITS[found.group(2).lower()]
        if found.group(3) and found.group(3).lower() == "a" and active is None:
            active = float(found.group(4)) * 1e9
        if found.group(3) and found.group(3).lower() == "e":
            note = "the name states an effective size of %sB, not a total" % found.group(4)
    return total, active, note


_STATED = re.compile(r"(\d+(?:\.\d+)?)\s*[- ]?(trillion|billion|[bt])\b(?:[- ]+(?:total|dense|sparse|text|language|model))*[- ]+param", re.I)
_STATED_ACTIVE = re.compile(r"(\d+(?:\.\d+)?)\s*[- ]?(billion|b)\b[- ]+(?:active|activated)\b", re.I)


def size_in_card(card: str) -> Tuple[Optional[float], Optional[float]]:
    """The first '1.1 trillion parameter' and '55 billion active' of a card."""
    text = _front_matter(card)[1]
    total, active = _STATED.search(text), _STATED_ACTIVE.search(text)
    unit = {"t": 1e12, "b": 1e9}
    return (float(total.group(1)) * unit[total.group(2)[0].lower()] if total else None,
            float(active.group(1)) * 1e9 if active else None)


def size_class(parameters: Optional[float]) -> str:
    if not parameters:
        return UNKNOWN_SIZE
    return next(name for name, _, limit in SIZE_CLASSES if parameters <= limit)


def _bases(repo: Mapping[str, Any]) -> List[Tuple[str, str]]:
    """(relation, repository) for each base model the repository's tags declare. A base named without a relation is a fine-tune."""
    found: Dict[str, str] = {}
    for tag in repo.get("tags") or []:
        if not tag.startswith("base_model:"):
            continue
        relation, _, base = tag[len("base_model:"):].partition(":")
        if not base or "/" in relation:
            relation, base = "", tag[len("base_model:"):]
        if "/" in base and (relation or base not in found):
            found[base] = relation or found.get(base, "")
    return [(relation or "finetune", base) for base, relation in found.items()]


_RELATION = {"quantized": "quantisation", "finetune": "fine-tune"}


def _day(repo: Mapping[str, Any]) -> str:
    return str(repo.get("createdAt") or "")[:10]


def _chat_template(repo: Mapping[str, Any]) -> bool:
    config = repo.get("config") or {}
    return bool((config.get("tokenizer_config") or {}).get("chat_template") or config.get("chat_template_jinja") or (repo.get("gguf") or {}).get("chat_template"))


def _licence(repo: Mapping[str, Any]) -> Optional[str]:
    card = repo.get("cardData") if isinstance(repo.get("cardData"), dict) else {}
    licence = card.get("license") or next((tag.split(":", 1)[1] for tag in repo.get("tags") or [] if tag.startswith("license:")), None)
    if isinstance(licence, list):
        licence = ", ".join(str(one) for one in licence)
    return "%s (%s)" % (licence, card["license_name"]) if licence == "other" and card.get("license_name") else licence


def releases_of(repos: Sequence[Mapping[str, Any]], makers: Mapping[str, Any], since: str, until: str,
                created_before: Callable[[str], Optional[str]] = lambda repository: None) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, int]]:
    """Apply the release rule to the listed makers' repositories: the releases, the text models left out with the reason, and how
    many repositories of each other kind there were. `created_before` gives the creation day of a repository that is not among
    `repos`, or None when there is none: it settles whether a format belongs to a model from before the window."""
    tags, helpers = set(makers["pipeline_tags"]), set(makers.get("helper_tags", []))
    helper_words = {word.lower() for word in makers.get("helper_words", [])}
    skip = {one["id"]: one["why"] for one in makers.get("skip", [])}
    company = {one["organisation"].lower(): (one.get("who") or one["organisation"]).lower() for one in makers["makers"]}
    formats = _format_words(makers)
    by_id = {repo["id"]: repo for repo in repos}
    excluded: List[Dict[str, Any]] = []
    other_kinds: Dict[str, int] = {}
    models: Dict[Tuple[str, str], Dict[str, Any]] = {}
    gone: Dict[Tuple[str, str], str] = {}  # the models the rule left out: their formats go with them

    def of(repository: str) -> str:
        """Whose a repository is. Two organisations of one company in the makers file (the same `who`) are one maker."""
        organisation = repository.split("/")[0].lower()
        return company.get(organisation, organisation)

    def leave_out(repo: Mapping[str, Any], why: str, base: str = "") -> None:
        excluded.append({"id": repo["id"], "created": _day(repo), "why": why, **({"of": base} if base else {})})
        gone.setdefault((of(repo["id"]), model_name(repo["id"], makers).lower()), repo["id"])

    for repo in sorted(repos, key=lambda one: (one.get("createdAt") or "", one["id"])):
        organisation, name = repo["id"].split("/", 1)
        if organisation.lower() not in company or repo.get("private") or not since <= _day(repo) <= until:
            continue
        if repo.get("pipeline_tag") not in tags and (repo.get("pipeline_tag") or not _chat_template(repo)):
            kind = repo.get("pipeline_tag") or "no pipeline tag and no chat template"
            other_kinds[kind] = other_kinds.get(kind, 0) + 1
            if repo.get("pipeline_tag"):  # a model of another kind: a copy of it in another format is of that kind too
                gone.setdefault((of(repo["id"]), model_name(repo["id"], makers).lower()), repo["id"])
            continue
        if repo["id"] in skip:
            leave_out(repo, "left out by the makers file: " + skip[repo["id"]])
            continue
        helper = sorted(helpers & set(repo.get("tags") or [])) or sorted(helper_words & {token.lower() for token in _tokens(name)})
        if helper:
            leave_out(repo, "a helper model (%s)" % helper[0])
            continue
        bases = [(relation, base) for relation, base in _bases(repo) if base != repo["id"]]
        mine = lambda base: of(base) == of(repo["id"])  # noqa: E731
        derived = next(((relation, base) for relation, base in bases if relation != "finetune" and not (relation == "quantized" and mine(base))), None)
        if derived:
            kind = _RELATION.get(derived[0], derived[0])
            leave_out(repo, "%s %s of %s model" % ("an" if kind[:1] in "aeiou" else "a", kind, "the maker's own" if mine(derived[1]) else "another organisation's"), derived[1])
            continue
        tuned = next((base for relation, base in bases if relation == "finetune" and not mine(base)), "")
        if tuned and not makers.get("count_fine_tunes_of_other_makers", True):
            leave_out(repo, "a fine-tune of another organisation's model", tuned)
            continue
        # A declared quantisation of an own repository is that repository's model, whatever it is called.
        origin = next((base for relation, base in bases if relation == "quantized"), "")
        model = model_name(origin or name, makers)
        entry = models.setdefault((of(repo["id"]), model.lower()), {"model": model, "repositories": []})
        words = {found.group(0).lower() for found in formats.finditer(name)}
        entry["repositories"].append({
            "id": repo["id"], "created_at": repo.get("createdAt"), "revision": repo.get("sha"), "gated": bool(repo.get("gated")),
            "licence": _licence(repo), "pipeline_tag": repo.get("pipeline_tag"), "downloads": repo.get("downloads"),
            "parameters_on_the_hub": (repo.get("safetensors") or {}).get("total"), "format": bool(origin or words),
            "full_precision": not origin and words <= set(_FULL_PRECISION),
            **({"quantisation_of": origin} if origin else {}), **({"fine_tune_of": tuned} if tuned else {})})

    for key in sorted(models):
        entry = models[key]
        if not all(one["format"] for one in entry["repositories"]):
            continue
        # Only formats of this model are in the window. Was the model itself left out, or is it older than the window?
        origins = {one["quantisation_of"] for one in entry["repositories"] if one.get("quantisation_of")} | {
            "%s/%s" % (one["id"].split("/")[0], entry["model"]) for one in entry["repositories"]}
        days = [day for day in (_day(by_id[origin]) if origin in by_id else created_before(origin) for origin in sorted(origins)) if day]
        why = "a format of %s, which is left out" % gone[key] if key in gone else "a new format of a model from before the window" if days and min(days) < since else ""
        if why:
            excluded.extend({"id": one["id"], "created": str(one["created_at"])[:10], "why": why} for one in entry["repositories"])
            del models[key]

    for entry in models.values():
        # The repository named like the model first, then full copies before quantised ones, then the oldest.
        entry["repositories"].sort(key=lambda one: (one["id"].split("/")[1].lower() != entry["model"].lower(), one["format"], one["created_at"] or "", one["id"]))
        entry["created"] = min(str(one["created_at"])[:10] for one in entry["repositories"])
        entry["maker"] = entry["repositories"][0]["id"].split("/")[0]

    # Variants published together are one release: within the makers file's number of days of the first of them.
    releases: List[Dict[str, Any]] = []
    families: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for key, entry in models.items():
        families.setdefault((key[0], stem(entry["model"], makers)), []).append(entry)
    for _, members in sorted(families.items()):
        members.sort(key=lambda entry: (entry["created"], entry["model"].lower()))
        first = ""
        for entry in members:
            if first and (date.fromisoformat(entry["created"]) - date.fromisoformat(first)).days <= int(makers["together_days"]):
                releases[-1]["models"].append(entry)
            else:
                releases.append({"created": entry["created"], "models": [entry]})
                first = entry["created"]
    who = {one["organisation"].lower(): one["who"] for one in makers["makers"] if one.get("who")}
    for release in releases:
        # A release is called after its most downloaded model: the one people came for, not its base model or checkpoints.
        main = max(release["models"], key=lambda entry: (sum(one["downloads"] or 0 for one in entry["repositories"]), -len(entry["model"]), entry["model"].lower()))
        release.update({"release": "%s/%s" % (main["maker"], main["model"]), "maker": main["maker"], **({"who": who[main["maker"].lower()]} if main["maker"].lower() in who else {})})
        for entry in release["models"]:
            del entry["maker"]
    releases = [{key: release[key] for key in ("release", "maker", "who", "created", "models") if key in release} for release in releases]
    releases.sort(key=lambda release: (release["created"], release["release"].lower()))
    excluded.sort(key=lambda one: (one["created"], one["id"].lower()))
    return releases, excluded, other_kinds


def unlisted_makers(found: Iterable[Mapping[str, Any]], makers: Mapping[str, Any], since: str, until: str) -> List[Dict[str, Any]]:
    """Organisations outside the makers file that published a model of their own in the window, by the downloads of that
    model and its formats, most downloaded first. A model of their own has no format in its name and no other organisation's base."""
    known = {one["organisation"].lower() for one in makers["makers"]} | {one["organisation"].lower() for one in makers.get("not_makers", [])}
    rules, formats, tags = makers["discovery"], _format_words(makers), set(makers["pipeline_tags"])
    by_maker: Dict[str, Dict[str, Mapping[str, Any]]] = {}
    own: Dict[str, Dict[str, Mapping[str, Any]]] = {}
    for repo in found:
        organisation, name = repo["id"].split("/", 1) if "/" in repo["id"] else ("", repo["id"])
        if not organisation or organisation.lower() in known or repo.get("private") or not since <= _day(repo) <= until or repo.get("pipeline_tag") not in tags:
            continue
        if any(base.split("/")[0].lower() != organisation.lower() for _, base in _bases(repo)):
            continue
        by_maker.setdefault(organisation, {})[repo["id"]] = repo
        if not formats.search(name) and not any(tag in ("gguf", "mlx", "onnx") for tag in repo.get("tags") or []) \
                and all(relation == "finetune" for relation, _ in _bases(repo)):
            own.setdefault(organisation, {})[repo["id"]] = repo
    rows = [{"organisation": organisation, "downloads": sum(repo.get("downloads") or 0 for repo in by_maker[organisation].values()),
             "models": [{"id": repo["id"], "created": _day(repo)} for repo in sorted(repos.values(), key=lambda repo: -(repo.get("downloads") or 0))[:5]]}
            for organisation, repos in own.items()]
    rows = [row for row in rows if row["downloads"] >= rules["min_downloads"]]
    rows.sort(key=lambda row: (-row["downloads"], row["organisation"].lower()))
    return rows[:int(rules["show"])]


# ------------------------------------------------------------------------------------------------------------ collect

_LISTED = ("createdAt", "pipeline_tag", "tags", "private", "gated", "sha", "downloads", "safetensors", "cardData", "config", "gguf")


def _card_file(repository: str) -> str:
    return "cards/%s.md" % repository.replace("/", "__")


def kept_cards(folder: Path) -> Dict[Tuple[str, str], bytes]:
    """The cards of an earlier collection by repository and revision. One whose text is no longer what the collection says is not used."""
    folder, kept = Path(folder), {}
    collection = json.loads((folder / "collection.json").read_text(encoding="utf-8"))
    if collection.get("schema_version") != COLLECTION_SCHEMA:
        raise Problem("%s is not a collection in the format %s" % (folder / "collection.json", COLLECTION_SCHEMA))
    for release in collection["releases"]:
        for entry in release["models"]:
            card = entry.get("card")
            if card and card.get("revision") and (folder / card["file"]).is_file():
                body = (folder / card["file"]).read_bytes()
                if hashlib.sha256(body).hexdigest() == card["sha256"]:
                    kept[(card["repository"], card["revision"])] = body
    return kept


def read_model(hub: Any, entry: Dict[str, Any], output: Path, problems: List[str], kept: Optional[Mapping[Tuple[str, str], bytes]] = None) -> None:
    """Save the one card that is read for a model, and settle the model's size. A gated repository is never asked for its README.
    A README that is not there is no problem. One that the Hub refuses, cuts short or sends too large is: the count would be wrong.
    `kept` holds cards of an earlier collection. One at the same revision is not asked for again."""
    passed: List[str] = []
    entry["card"], text = None, ""
    for one in entry["repositories"]:
        if one["gated"]:
            passed.append("%s: gated, not read" % one["id"])
            continue
        try:
            if (one["id"], one["revision"]) in (kept or {}):
                status, body = 200, kept[(one["id"], one["revision"])]
            else:
                status, _, body = hub.get("%s%s/raw/%s/README.md" % (HUB, urllib.parse.quote(one["id"], safe="/"), one["revision"] or "main"), LARGEST_CARD)
        except Problem as problem:
            problems.append("%s: its README could not be read: %s" % (one["id"], problem))
            passed.append("%s: its README could not be read" % one["id"])
            continue
        if status not in (200, 404):
            problems.append("%s is not gated and the Hub answered %s to its README" % (one["id"], status))
        if status != 200 or not body.strip():
            passed.append("%s: %s" % (one["id"], "no README" if status in (200, 404) else "the Hub answered %s to its README" % status))
            continue
        text = body.decode("utf-8", "replace")
        (output / _card_file(one["id"])).write_text(text, encoding="utf-8")
        entry["card"] = {"repository": one["id"], "revision": one["revision"], "sha256": hashlib.sha256(body).hexdigest(), "file": _card_file(one["id"])}
        break
    named, active, note = size_in_name(entry["model"])
    stated, stated_active = size_in_card(text)
    full = next((one["parameters_on_the_hub"] for one in entry["repositories"] if one["parameters_on_the_hub"] and (not one["format"] or one["full_precision"])), None)
    packed = next((one["parameters_on_the_hub"] for one in entry["repositories"] if one["parameters_on_the_hub"]), None)
    entry["parameters"], entry["parameters_from"] = next(
        ((float(parameters), source) for parameters, source in ((named, "the name"), (full, "the Hub's count"), (stated, "the card's text"),
                                                                 (packed, "the Hub's count of a quantised copy")) if parameters), (None, None))
    entry["active_parameters"] = active or (stated_active if stated_active and entry["parameters"] and stated_active < entry["parameters"] else None)
    entry["size_class"] = size_class(entry["parameters"])
    if note:
        entry["size_note"] = note
    for one in entry["repositories"]:
        del one["format"], one["full_precision"]
    if not entry["card"]:
        entry["not_read"] = "; ".join(passed) or "no repository to read"
    elif passed:
        entry["passed_over"] = passed


def collect(hub: Any, makers: Mapping[str, Any], since: str, until: str, output: Path, log: Callable[[str], None] = lambda line: None,
            now: Optional[datetime] = None, kept: Optional[Mapping[Tuple[str, str], bytes]] = None, page: int = 100) -> Dict[str, Any]:
    (output / "cards").mkdir(parents=True, exist_ok=True)
    problems: List[str] = []
    repos: List[Dict[str, Any]] = []
    for one in makers["makers"]:
        query = [("author", one["organisation"]), ("sort", "createdAt"), ("direction", "-1"), ("limit", str(page))] + [("expand[]", field) for field in _LISTED]
        seen: List[str] = []

        def older(repo: Mapping[str, Any], seen: List[str] = seen) -> bool:
            """Newest first, so the first repository from before the window ends the list. One without a date ends nothing."""
            seen.append(repo["id"])
            return bool(_day(repo)) and _day(repo) < since

        try:
            mine = listed(hub, query, stop=older)
        except Problem as problem:
            problems.append("%s: %s" % (one["organisation"], problem))
            continue
        if not seen:  # the Hub answers an organisation it does not know with an empty list
            problems.append("%s: the Hub lists no model of this organisation. Is it renamed, removed or misspelled in the makers file?" % one["organisation"])
        undated = [repo["id"] for repo in mine if not _day(repo)]
        if undated:
            problems.append("%s: the Hub gave no creation date for %s, so it could not be placed in or out of the window" % (one["organisation"], ", ".join(undated)))
        mine = [repo for repo in mine if _day(repo) and repo["id"].split("/")[0].lower() == one["organisation"].lower()]
        log("%-22s %3d repositories since %s" % (one["organisation"], len(mine), since))
        repos += mine

    days: Dict[str, Optional[str]] = {}

    def created_before(repository: str) -> Optional[str]:
        """The day a repository outside the lists was created, or None when there is none. The Hub answers 401 or 404 for a
        repository that does not exist; any other refusal leaves the question open, which is a problem."""
        if repository not in days:
            try:
                status, _, info = hub.json(HUB + "api/models/" + urllib.parse.quote(repository, safe="/"))
            except Problem as problem:
                status, info = 0, None
                problems.append("%s: could not be looked up: %s" % (repository, problem))
            if status not in (0, 200, 401, 404):
                problems.append("%s: the Hub answered %s when asked whether it exists, so a format of it may be counted as a new model" % (repository, status))
            days[repository] = _day(info) if status == 200 and info else None
        return days[repository]

    releases, excluded, other_kinds = releases_of(repos, makers, since, until, created_before)
    for release in releases:
        for entry in release["models"]:
            read_model(hub, entry, output, problems, kept)
        log("%s  %-50s %s" % (release["created"], release["release"], ", ".join(
            "%s (%s)" % (entry["model"], "read" if entry["card"] else "not read") for entry in release["models"])))

    found: List[Dict[str, Any]] = []
    for tag in makers["pipeline_tags"]:
        for order in ("downloads", "trendingScore"):
            try:
                found += listed(hub, [("pipeline_tag", tag), ("sort", order), ("direction", "-1"), ("limit", "1000")], pages=int(makers["discovery"]["pages"]))
            except Problem as problem:
                problems.append("looking for unlisted makers (%s by %s): %s" % (tag, order, problem))
    collection = {
        "schema_version": COLLECTION_SCHEMA, "since": since, "until": until,
        "collected_at": (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "huggingface.co, without a login", "makers_file_sha256": makers["sha256"], "makers": [one["organisation"] for one in makers["makers"]],
        "release_rule": [line.replace("{days}", str(makers["together_days"])) for line in RELEASE_RULE], "releases": releases, "left_out": excluded, "other_kinds_of_model": dict(sorted(other_kinds.items())),
        "unlisted_makers": unlisted_makers(found, makers, since, until), "problems": problems, "requests": hub.requests}
    (output / "collection.json").write_text(written(collection) + "\n", encoding="utf-8")
    return collection


# ------------------------------------------------------------------------------------------------- benchmark names

_SEPARATORS = r"[ \t\-_\u2010\u2011\u2013]*"
_SPELLED = str.maketrans({"τ": "tau", "Τ": "tau", "²": "2", "³": "3", "’": "'", "\u00a0": " "})


class Names:
    """The names file: every benchmark with the spellings a card may use. The longest spelling at a place wins, so
    `HLE-Diamond` is never also `HLE`, and `Terminal-Bench 2.1` never also a `Terminal-Bench` without a version."""

    def __init__(self, path: Path = NAMES) -> None:
        text = Path(path).read_bytes()
        data = json.loads(text)
        if data.get("schema_version") != NAMES_SCHEMA:
            raise Problem("%s is not a names file in the format %s" % (path, NAMES_SCHEMA))
        self.sha256 = hashlib.sha256(text).hexdigest()
        self.benchmarks: Dict[str, Dict[str, Any]] = {}
        spellings: List[Tuple[str, str]] = []
        seen: Dict[str, str] = {}
        for one in data["benchmarks"]:
            if one["id"] in self.benchmarks:
                raise Problem("%s names the benchmark %s twice" % (path, one["id"]))
            self.benchmarks[one["id"]] = {**one, "family": one.get("family") or one["name"]}
            for alias in [re.sub(r"\s*\([^)]*\)", "", one["name"]), *one.get("aliases", [])]:  # "Terminal-Bench (no version)" is spelled Terminal-Bench
                key = self._pattern(alias).lower()
                if seen.setdefault(key, one["id"]) != one["id"]:
                    raise Problem("%s: the spelling %r belongs to both %s and %s" % (path, alias, seen[key], one["id"]))
                spellings.append((alias, one["id"]))
        spellings.sort(key=lambda pair: (-len(pair[0]), pair[0]))
        # With each spelling its longest run of letters: a text that does not hold those letters cannot hold the spelling.
        self._spellings = [(re.compile(self._pattern(alias), 0 if self.benchmarks[benchmark].get("exact_case") else re.I), benchmark,
                            max(re.findall(r"[^\W\d_]+", alias.translate(_SPELLED)) or [""], key=len).lower())
                           for alias, benchmark in dict.fromkeys(spellings)]
        self.ignore = {self.label(one) for one in data.get("not_benchmarks", [])}
        self.looks_like = re.compile(data.get("looks_like_a_benchmark") or r"(?!x)x", re.I)

    @staticmethod
    def _pattern(alias: str) -> str:
        pieces = re.findall(r"[^\W\d_]+|\d+(?:\.\d+)*|[^\s\w\-]", alias.translate(_SPELLED))
        pieces = [piece for index, piece in enumerate(pieces) if not (piece.lower() == "v" and index + 1 < len(pieces) and pieces[index + 1][0].isdigit())]
        joined = ""
        for index, piece in enumerate(pieces):
            if index:
                joined += _SEPARATORS + ("v?" if piece[0].isdigit() else "")
            joined += re.escape(piece)
        # After a number no further digits: `Terminal-Bench 4` is not found in `Terminal-Bench 4.2`.
        return r"(?<![^\W_])" + joined + (r"(?![^\W_]|\.\d)" if pieces[-1][0].isdigit() else r"(?![^\W_])")

    def find(self, text: str) -> List[Tuple[int, int, str]]:
        """(start, end, benchmark id) of every benchmark named in the text, none overlapping another."""
        text = text.translate(_SPELLED)  # positions are those of the translated text; lines_of gives lines already translated
        lower = text.lower()
        taken: List[Tuple[int, int, str]] = []
        starts: List[int] = []
        for pattern, benchmark, letters in self._spellings:
            if letters not in lower:
                continue
            for found in pattern.finditer(text):
                at = bisect.bisect_right(starts, found.start())
                if (at and taken[at - 1][1] > found.start()) or (at < len(taken) and taken[at][0] < found.end()):
                    continue
                starts.insert(at, found.start())
                taken.insert(at, (found.start(), found.end(), benchmark))
        return taken

    def new_version(self, text: str, end: int, benchmark: str) -> str:
        """`Terminal-Bench 5.0` when the names file knows versions of Terminal-Bench and not this one."""
        if not self.benchmarks[benchmark].get("versions_follow"):
            return ""
        found = re.match(r"[ \t\-_]*(v?\d{1,2}(?:\.\d+)?)(?![\d%]|\.\d)", text[end:end + 12], re.I)  # a version, not a score such as 46.2%
        return "%s %s" % (self.benchmarks[benchmark]["family"], found.group(1)) if found else ""

    @staticmethod
    def label(cell: str) -> str:
        cell = re.sub(r"\([^)]*\)|\[[^\]]*\]|[*†‡§↑↓✓✗`]|<[^>]+>", " ", cell.translate(_SPELLED))
        return re.sub(r"\s+", " ", cell).strip(" :-–—.,").lower()


# ---------------------------------------------------------------------------------------------------- reading a card

_DATA = re.compile(r"\bdata\b|\bdatasets?\b|\bcorpus\b|\bcorpora\b", re.I)
_TRAINING = re.compile(r"train|fine[- ]?tun|distill|calibrat", re.I)
_EVALUATION = re.compile(r"\beval|bench|result|performance|score|leaderboard|\btest(?:ing|s)?\b|comparison|highlight|capabilit", re.I)  # not "retrieval"
_RESULTS = re.compile(r"bench|result|performance|score|leaderboard", re.I)  # 'Results of training on our data' is about results
_PICTURE = re.compile(r"bench|(?<![a-z])eval|result|score|performance|comparison|leaderboard", re.I)


def _front_matter(card: str) -> Tuple[str, str]:
    found = re.match(r"\ufeff?---\s*\n(.*?)\n---\s*(?:\n|$)", card, re.S)
    return (found.group(1), card[found.end():]) if found else ("", card)


_TAG = r"<%s\b[^<>]{0,2000}>"  # a tag is short and holds no other tag: a card of nothing but "<img" costs no more than its length


def _plain(text: str) -> str:
    """A line of a card as a reader sees it: no tags, no link targets, an image as its description."""
    text = re.sub(r"<img\b[^<>]{0,2000}?\balt\s*=\s*(\"([^\"<>]{0,500})\"|'([^'<>]{0,500})')[^<>]{0,2000}>", lambda found: " %s " % (found.group(2) or found.group(3) or ""), text, flags=re.I)
    for _ in range(2):  # twice: a picture inside a link
        text = re.sub(r"!?\[([^\[\]]{0,500})\]\([^()\s]{0,2000}(?:\s[^()]{0,200})?\)", r"\1", text)
    text = re.sub(r"<[^<>]{0,2000}>", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    return html.unescape(text).replace("**", "").replace("__", "").replace("`", "").translate(_SPELLED)


def _spans(text: str, opening: "re.Pattern[str]", closing: Callable[["re.Match[str]"], str], made: Callable[["re.Match[str]", str], str]) -> str:
    """Replace everything from an opening tag to its closing tag. An opening that is never closed is left as it is, and
    the closing tag is looked for once more at most, so a card of unclosed tags takes no longer than any other."""
    parts, at, never = [], 0, set()
    for found in opening.finditer(text):
        close = closing(found)
        if found.start() < at or close in never:
            continue
        end = re.compile(re.escape(close), re.I).search(text, found.end())
        if not end:
            never.add(close)
            continue
        parts += [text[at:found.start()], made(found, text[found.end():end.start()])]
        at = end.end()
    return "".join(parts) + text[at:]


def _table(found: "re.Match[str]", inside: str) -> str:
    rows = []
    for row in re.split(_TAG % "tr", inside, flags=re.I)[1:]:
        cells = [re.split(r"</t[dh]\s*>", cell, maxsplit=1, flags=re.I)[0]
                 for cell in re.split(_TAG % "t[dh]", re.split(r"</tr\s*>", row, maxsplit=1, flags=re.I)[0], flags=re.I)[1:]]
        if cells:
            rows.append("| " + " | ".join(" ".join(cell.replace("|", "/").split()) for cell in cells) + " |")
    return "\n\n" + "\n".join(rows) + "\n\n"


def _heading_kind(heading: str, inside_evaluation: bool) -> str:
    """What a heading opens: a section of training data, a section of evaluation, nothing new ("same"), or something else ("").
    'Training data' and 'Datasets' open training data; so does 'Training, testing and evaluation datasets', whose parts follow.
    'Evaluation dataset', 'Post-training results' and 'Results of training on our data' are evaluation. 'Training' or
    'Fine-tuning' alone says nothing about data and changes nothing, and a list of datasets inside an evaluation section is
    a list of what was evaluated."""
    data, training, evaluation = bool(_DATA.search(heading)), bool(_TRAINING.search(heading)), bool(_EVALUATION.search(heading))
    if data and not _RESULTS.search(heading) and (training or not evaluation):
        return "same" if inside_evaluation and not training else "training"
    return "evaluation" if evaluation else "same" if training else ""


def lines_of(card: str) -> Tuple[List[Dict[str, Any]], int]:
    """A card as lines, each with the kind of section it stands in (training, evaluation or other) and whether it is a table
    row, and the number of pictures that look like results. Code blocks, comments and the metadata block are left out."""
    kept: List[str] = []
    block: List[str] = []
    fence = ""
    for raw in _front_matter(card)[1].split("\n"):  # a code block runs from its opening line to the line that closes it
        mark = re.match(r"[ \t]*(```|~~~)", raw)
        if fence and mark and mark.group(1) == fence and not raw.strip().strip("`~"):
            fence, block = "", []
        elif fence:
            block.append(raw)
        elif mark:
            fence = mark.group(1)
        else:
            kept.append(raw)
    kept += block  # a block that is never closed is no block
    text = _spans("\n".join(kept), re.compile(r"<!--"), lambda found: "-->", lambda found, inside: " ")
    pictures = sum(1 for found in re.finditer(_TAG % "img" + r"|!\[[^\[\]]{0,500}\]\([^()]{0,2000}\)", text, flags=re.I)
                   if _PICTURE.search(found.group(0)) and "shields.io" not in found.group(0))
    text = _spans(text, re.compile(_TAG % "h([1-6])", re.I), lambda found: "</h%s>" % found.group(1),
                  lambda found, inside: "\n%s %s\n" % ("#" * int(found.group(1)), " ".join(inside.split())))
    text = _spans(text, re.compile(_TAG % "table", re.I), lambda found: "</table>", _table)
    lines: List[Dict[str, Any]] = []
    kind, shallowest, table_id, in_table = "", 0, 0, False
    raws = text.split("\n")
    rule = re.compile(r"^\|?[\s:\-|]+\|?$")  # the line of dashes under a table's first row
    for number, raw in enumerate(raws):
        heading = re.match(r"^\s{0,3}(#{1,6})\s+(.*)$", raw)
        if heading:
            level, title = len(heading.group(1)), _plain(heading.group(2))
            new = _heading_kind(title, kind == "evaluation" and level > shallowest)
            if new in ("training", "evaluation"):
                shallowest = level if new != kind else min(shallowest, level)
                kind = new
            elif not new and kind and level <= shallowest:
                kind, shallowest = "", 0  # a heading about something else, at the same level or above: the section is over
            in_table = False
            lines.append({"text": title, "kind": kind, "table": 0, "heading": True})
            continue
        row = raw.strip()
        after = raws[number + 1].strip() if number + 1 < len(raws) else ""
        is_row = row.startswith("|") or ("|" in row and (in_table or ("-" in after and "|" in after and bool(rule.match(after)))))
        if is_row and not in_table:
            table_id += 1
        in_table = is_row
        if is_row and "-" in row and rule.match(row):
            continue
        lines.append({"text": _plain(raw), "kind": kind, "table": table_id if is_row else 0, "heading": False})
    return lines, pictures


def _cells(row: str) -> List[Tuple[str, int, int]]:
    """The cells of a table row, each with where it begins and ends in the row. The bars at the edges make no cell."""
    cells, at = [], 0
    for part in row.split("|"):
        cells.append((part.strip(), at, at + len(part)))
        at += len(part) + 1
    if len(cells) > 1 and not cells[0][0]:
        cells = cells[1:]
    if len(cells) > 1 and not cells[-1][0]:
        cells = cells[:-1]
    return cells


_NUMBER = re.compile(r"^[\s~≈<>±+\-–—]*\d[\d.,]*\s*(?:%|k|m|b|pts?|x|×)?(?:\s*[±/(].*)?$", re.I)


def read_card(card: str, names: Names) -> Dict[str, Any]:
    """Which benchmarks a card cites as evaluations (and where: a table, an evaluation section, or elsewhere), which it
    names in its training-data sections, and which labels in its result tables are in no list of spellings."""
    lines, pictures = lines_of(card)
    evaluations: Dict[str, str] = {}
    training: Dict[str, bool] = {}
    unrecognised: Dict[str, str] = {}
    order = {"elsewhere": 0, "evaluation section": 1, "table": 2}
    # The spellings are looked for once in the whole card, not line by line: no spelling runs over the end of a line.
    text, begins, at = "\n".join(line["text"] for line in lines), [], 0
    for line in lines:
        begins.append(at)
        at += len(line["text"]) + 1
    named: Dict[int, List[int]] = {}  # for each line, where in it a benchmark's name begins
    for start, end, benchmark in names.find(text):
        number = bisect.bisect_right(begins, start) - 1
        line = lines[number]
        named.setdefault(number, []).append(start - begins[number])
        version = names.new_version(text, end, benchmark)
        if version and line["kind"] != "training":
            unrecognised.setdefault(names.label(version), version)
        if line["kind"] == "training":
            training[benchmark] = True
        else:
            where = "table" if line["table"] else "evaluation section" if line["kind"] == "evaluation" else "elsewhere"
            if order[where] >= order.get(evaluations.get(benchmark, ""), -1):
                evaluations[benchmark] = where
    tables: Dict[int, List[List[Tuple[str, bool]]]] = {}  # the rows of each table: every cell, and whether it names a benchmark
    for number, line in enumerate(lines):
        if line["table"] and line["kind"] != "training":
            tables.setdefault(line["table"], []).append([(cell, any(first <= start < last for start in named.get(number, ())))
                                                         for cell, first, last in _cells(line["text"])])
    for rows in tables.values():
        if len(rows) < 2:
            continue
        head, body = rows[0], rows[1:]
        in_rows = sum(1 for cells in body if cells[0][1])
        in_head = sum(1 for _, known in head[1:] if known)
        numeric = sum(1 for cells in body for cell, _ in cells[1:] if _NUMBER.match(cell))
        if in_rows and in_rows >= in_head:
            labels = [cells[0][0] for cells in body if not cells[0][1]]
        elif in_head:
            labels = [cell for cell, known in head[1:] if not known]
        elif numeric >= len(body):  # a table of numbers that names no known benchmark: only what looks like one
            labels = [cell for cell in [cells[0][0] for cells in body] + [cell for cell, _ in head[1:]] if names.looks_like.search(cell)]
        else:
            labels = []
        for label in labels:
            label, key = " ".join(label.split()), names.label(label)
            if key and key not in names.ignore and len(label) <= LONGEST_LABEL and re.search(r"[^\W\d_]{2}", key) and not _NUMBER.match(key):
                unrecognised.setdefault(key, label)
    return {"evaluations": dict(sorted(evaluations.items())), "training_data": sorted(training),
            "unrecognised": [unrecognised[key] for key in sorted(unrecognised)], "result_pictures": pictures}


# -------------------------------------------------------------------------------------------------------------- tally

def _by_class(releases: Iterable[Mapping[str, Any]], counts: Callable[[Mapping[str, Any]], bool]) -> Dict[str, int]:
    """In how many releases, and in how many releases of each size class, some model's card does what `counts` asks."""
    found = {"all": 0, **{name: 0 for name, _, _ in SIZE_CLASSES}, UNKNOWN_SIZE: 0}
    for release in releases:
        hit = {entry["size_class"] for entry in release["models"] if counts(entry)}
        found["all"] += bool(hit)
        for name in hit:
            found[name] += 1
    return found


def as_a_reader_said(read: Dict[str, Any], verdicts: Mapping[str, Iterable[str]]) -> Dict[str, Any]:
    """What a card cites by a reader's verdicts, in place of the section a name stands in. `verdicts` gives the kinds of a benchmark's
    mentions (scripts/benchmark_mentions.py). Where a name stood stays as the script found it; a benchmark it had only under training
    data stands `elsewhere`."""
    places = read["evaluations"]
    return {**read, "evaluations": {one: places.get(one, "elsewhere") for one in sorted(verdicts) if "reported_evaluation" in verdicts[one]},
            "training_data": sorted(one for one in verdicts if "training_data" in verdicts[one])}


def tally(collection: Mapping[str, Any], cards: Mapping[str, str], names: Names, definition: Optional[Mapping[str, Any]] = None,
          readings: Optional[Mapping[Tuple[str, str], Mapping[str, Iterable[str]]]] = None) -> Dict[str, Any]:
    """Count the citations of a collection. `cards` gives the text of each card by its file name in the collection. `readings` gives, for
    the cards that a reader has read, by repository and revision, the kinds of every benchmark's mentions: they decide in place of the script."""
    readings = readings or {}
    releases: List[Dict[str, Any]] = []
    gated: List[Dict[str, Any]] = []
    order = [name for name, _, _ in SIZE_CLASSES] + [UNKNOWN_SIZE]
    for release in collection["releases"]:
        models = []
        for entry in release["models"]:
            card = entry.get("card")
            read = read_card(cards[card["file"]], names) if card else {"evaluations": {}, "training_data": [], "unrecognised": [], "result_pictures": 0}
            said = readings.get((card["repository"], card["revision"])) if card else None
            if said is not None:
                read = {**as_a_reader_said(read, said), "read_by": "a reader"}
            models.append({
                "model": entry["model"], "parameters": entry.get("parameters"), "parameters_from": entry.get("parameters_from"),
                "active_parameters": entry.get("active_parameters"), "size_class": entry.get("size_class") or size_class(entry.get("parameters")),
                **({"size_note": entry["size_note"]} if entry.get("size_note") else {}),
                "repositories": [{key: value for key, value in one.items() if value is not None and key not in ("downloads", "pipeline_tag")} for one in entry["repositories"]],
                "card": {key: card[key] for key in ("repository", "revision", "sha256")} if card else None,
                **({"not_read": entry.get("not_read", "not read")} if not card else {}), **read})
            if not card:
                gated += [{"id": one["id"], "release": release["release"]} for one in entry["repositories"] if one.get("gated")]
        releases.append({"release": release["release"], "maker": release["maker"], **({"who": release["who"]} if release.get("who") else {}), "created": release["created"],
                         "size_classes": sorted({entry["size_class"] for entry in models}, key=order.index), "models": models})
    read = [release for release in releases if any(entry["card"] for entry in release["models"])]
    benchmarks = []
    for benchmark, spec in names.benchmarks.items():
        cited = [release["release"] for release in read if any(benchmark in entry["evaluations"] for entry in release["models"])]
        trained = [release["release"] for release in read if any(benchmark in entry["training_data"] for entry in release["models"])]
        if not cited and not trained:
            continue
        benchmarks.append({
            "id": benchmark, "name": spec["name"], "family": spec["family"],
            "evaluation": _by_class(read, lambda entry: benchmark in entry["evaluations"]),
            "only_outside_tables_and_evaluation_sections": sum(1 for release in read if any(benchmark in entry["evaluations"] for entry in release["models"])
                                                               and all(entry["evaluations"].get(benchmark, "elsewhere") == "elsewhere" for entry in release["models"])),
            "training_data": _by_class(read, lambda entry: benchmark in entry["training_data"]),
            "evaluation_releases": cited, "training_data_releases": trained})
    benchmarks.sort(key=lambda one: (-one["evaluation"]["all"], -one["training_data"]["all"], one["name"].lower()))
    families = []
    for family in dict.fromkeys(label for spec in names.benchmarks.values() for label in (spec.get("group"), spec["family"]) if label):
        members = {benchmark for benchmark, spec in names.benchmarks.items() if family in (spec.get("group"), spec["family"])}
        if len(members) < 2:
            continue
        count = _by_class(read, lambda entry: bool(members & set(entry["evaluations"])))
        if count["all"]:
            families.append({"family": family, "evaluation": count, "members": sorted(one["id"] for one in benchmarks if one["id"] in members)})
    families.sort(key=lambda one: (-one["evaluation"]["all"], one["family"].lower()))
    seen: Dict[str, Dict[str, Any]] = {}
    for release in read:
        for entry in release["models"]:
            for label in entry["unrecognised"]:
                one = seen.setdefault(names.label(label), {"name": label, "releases": []})
                if release["release"] not in one["releases"]:
                    one["releases"].append(release["release"])
    for release in releases:
        for entry in release["models"]:
            del entry["unrecognised"]
    # Most labels beside a benchmark are not benchmarks. One is kept when two releases have it, or when it looks like a benchmark's name.
    unrecognised = sorted((one for one in seen.values() if len(one["releases"]) > 1 or names.looks_like.search(one["name"])),
                          key=lambda one: (-len(one["releases"]), one["name"].lower()))
    result = {
        "schema_version": TALLY_SCHEMA, "window": {"since": collection["since"], "until": collection["until"]}, "collected_at": collection.get("collected_at"),
        "source": collection.get("source"), "names_file_sha256": names.sha256, "makers_file_sha256": collection.get("makers_file_sha256"),
        "what_counts": "A benchmark counts once for a release when the card of any of its models names it. In a size class it counts when the card of a "
                       "model of that class names it, so a release with models in two classes can count in both.",
        "release_rule": list(collection.get("release_rule") or [line.replace("{days}", "the makers file's number of") for line in RELEASE_RULE]),
        "blind_spots": list(BLIND_SPOTS),
        "size_classes": [{"id": name, "is": label} for name, label, _ in SIZE_CLASSES] + [{"id": UNKNOWN_SIZE, "is": "no size found"}],
        "counts": {"releases": len(releases), "makers_with_a_release": len({(release.get("who") or release["maker"]).lower() for release in releases}),
                   "releases_by_size_class": _by_class(releases, lambda entry: True),
                   "releases_with_a_card_read": _by_class(read, lambda entry: bool(entry["card"])),
                   "releases_citing_a_benchmark": _by_class(read, lambda entry: bool(entry["evaluations"])),
                   "releases_with_result_pictures": _by_class(read, lambda entry: bool(entry["result_pictures"]))},
        "pictures_and_no_benchmark_in_text": [release["release"] for release in read if any(entry["result_pictures"] for entry in release["models"])
                                              and not any(entry["evaluations"] for entry in release["models"])],
        "benchmarks": benchmarks, "families": families,
        "unrecognised": unrecognised,
        "releases": releases, "gated_not_read": gated, "left_out": collection.get("left_out", []),
        "other_kinds_of_model": collection.get("other_kinds_of_model", {}), "unlisted_makers": collection.get("unlisted_makers", []),
        "problems": collection.get("problems", [])}
    if readings:
        result["cards_read_by_a_reader"] = sum(1 for release in releases for entry in release["models"] if entry.get("read_by"))
    result["fit_for_the_rules"] = fit_for_the_rules(result["counts"], result["problems"])
    if definition:
        result["definition"] = against(definition, result, names)
    return result


def fit_for_the_rules(counts: Mapping[str, Any], problems: Sequence[str]) -> Dict[str, Any]:
    """Whether a count may be held against a definition's rules. A collection in which the Hub refused the cards has no
    citations at all, and would otherwise read as every benchmark having gone out of use."""
    releases, read, citing = counts["releases"], counts["releases_with_a_card_read"]["all"], counts["releases_citing_a_benchmark"]["all"]
    why = []
    if problems:
        why.append("%d problem%s while collecting" % (len(problems), "" if len(problems) == 1 else "s"))
    if read * 2 < releases:
        why.append("a card was read for %d of %d releases, fewer than half" % (read, releases))
    if citing < FIT_CITING:
        why.append("%d release%s a known benchmark, fewer than %d" % (citing, " cites" if citing == 1 else "s cite", FIT_CITING))
    return {"fit": not why, "why_not": why, "needs": "no problem while collecting, a card read for at least half of the releases, and at least "
                                                     "%d releases that cite a known benchmark" % FIT_CITING}


_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def against(definition: Mapping[str, Any], result: Mapping[str, Any], names: Names) -> Dict[str, Any]:
    """The count held against an index definition: its components, what it does not hold, and what its rules say about both.
    The rules are applied only to a count that is fit for them; an unfit one keeps its numbers and raises no flag."""
    fit = result.get("fit_for_the_rules", {"fit": True, "why_not": []})["fit"]
    counted = {one["id"]: one for one in result["benchmarks"]}
    empty = {"all": 0, **{name: 0 for name, _, _ in SIZE_CLASSES}, UNKNOWN_SIZE: 0}
    by_component = {component: benchmark for benchmark, spec in names.benchmarks.items() for component in spec.get("components", [])}
    components, held = [], set()
    for component, spec in definition["components"].items():
        benchmark = by_component.get(component)
        if not benchmark:
            named = names.find(spec.get("name", ""))
            benchmark = named[0][2] if named else None
        row: Dict[str, Any] = {"component": component, "name": spec.get("name", component), "role": spec["role"], "benchmark": benchmark,
                               "the_definition_names": list(spec.get("cited_in_2026_cards") or [])}
        if not benchmark:
            row["flags"] = ["no benchmark of the names file belongs to this component, so it could not be counted"]
            components.append(row)
            continue
        family = names.benchmarks[benchmark]["family"]
        held |= {other for other, other_spec in names.benchmarks.items() if other_spec["family"] == family}
        cited = counted.get(benchmark, {}).get("evaluation", empty)
        trained = counted.get(benchmark, {}).get("training_data", empty)
        others = [{"id": other, "name": counted[other]["name"], "evaluation": counted[other]["evaluation"]} for other, other_spec in names.benchmarks.items()
                  if other != benchmark and other_spec["family"] == family and other in counted and counted[other]["evaluation"]["all"]]
        flags = []
        if fit and spec["role"] == "counted":
            if not cited["all"]:
                flags.append("retirement rule: no card in the window cites it")
            if trained["all"]:
                flags.append("retirement rule: %s it in a training-data section; check what was used" % (
                    "1 release names" if trained["all"] == 1 else "%d releases name" % trained["all"]))
        more = [other for other in others if other["evaluation"]["all"] > cited["all"]]
        if fit and more:
            flags.append("cards cite another version more: " + ", ".join("%s %d" % (other["name"], other["evaluation"]["all"]) for other in more))
        row.update({"benchmark_name": names.benchmarks[benchmark]["name"], "evaluation": cited, "training_data": trained, "same_family": others, "flags": flags})
        components.append(row)
    not_held = [{"id": one["id"], "name": one["name"], "family": one["family"], "evaluation": one["evaluation"], "training_data": one["training_data"]["all"],
                 "meets_the_citation_test": fit and max(count for key, count in one["evaluation"].items() if key != UNKNOWN_SIZE) >= ADMIT_AT}
                for one in result["benchmarks"] if one["id"] not in held and one["evaluation"]["all"]]
    found = {"index": definition["index"], "sha256": definition.get("sha256"), "admission_rules": list(definition.get("admission", [])),
             "retirement_rule": definition.get("retirement"), "rules_applied": fit,
             "what_was_applied": "Of the admission rules only the first, as: cited by at least %d releases in the window, overall or within one size class. "
                                 "Of the retirement rule: no longer cited (no release in the window), and questions in training data (named in a "
                                 "training-data section). Whether a benchmark still tells models apart, and every other admission test, needs a person." % ADMIT_AT
                                 if fit else "Nothing: this count is not fit for the definition's rules (%s). No component is flagged and no candidate is "
                                             "starred." % "; ".join(result["fit_for_the_rules"]["why_not"]),
             "components": components, "not_held": not_held}
    window, counts, day = result.get("window"), result.get("counts"), str(result.get("collected_at") or "")[:10]
    if fit and window and counts and day:
        # The definition's own record of the count, for the next definition file. A person pastes it: no definition is ever edited.
        short = lambda count: {key: number for key, number in count.items() if key != UNKNOWN_SIZE or number}  # noqa: E731
        found["citation_count"] = {
            "counted_on": "%d %s %s" % (int(day[8:]), _MONTHS[int(day[5:7]) - 1], day[:4]), "window": dict(window),
            "releases": counts["releases"], "releases_that_cite_a_benchmark": short(counts["releases_citing_a_benchmark"]),
            "of": "releases of open-weight text models by the makers in runtime/capability_index/model_makers.json, %s to %s" % (window["since"], window["until"]),
            "size_classes": "small up to 8B, medium over 8B to 20B, large over 20B, by total parameters; a release with models in two classes is in both",
            "cited_by": {row["component"]: short(row["evaluation"]) for row in components if row["benchmark"]},
            "counted_as": {row["component"]: row["benchmark_name"] for row in components if row["benchmark"]},
            "named_as_training_data": {row["component"]: row["training_data"]["all"] for row in components if row["benchmark"] and row["training_data"]["all"]},
            "note": "In how many of those releases a model card cites each component's benchmark as an evaluation, in the version counted_as names. "
                    "Counted by scripts/benchmark_citations.py; the releases behind every number are in runtime/capability_index/citations/%s_%s/citations.json."
                    % (window["since"], window["until"])}
    return found


# ------------------------------------------------------------------------------------------------------------- report

def _row(count: Mapping[str, int]) -> str:
    return "%5d %7d %7d %7d" % (count["all"], count["small"], count["medium"], count["large"]) + ("  +%d of unknown size" % count[UNKNOWN_SIZE] if count[UNKNOWN_SIZE] else "")


def report(result: Mapping[str, Any], shown: int = 30) -> str:
    counts, window = result["counts"], result["window"]
    read, citing, pictures = counts["releases_with_a_card_read"], counts["releases_citing_a_benchmark"], counts["releases_with_result_pictures"]
    head = "%-36s %5s %7s %7s %7s" % ("", "all", "small", "medium", "large")
    lines = [
        "Benchmarks cited in the model cards of open-weight text models, %s to %s" % (window["since"], window["until"]),
        "From huggingface.co on %s. %d releases of %d makers; a card was read for %d, and %d of those cite at least one known benchmark." % (
            str(result.get("collected_at") or "")[:10], counts["releases"], counts["makers_with_a_release"], read["all"], citing["all"]),
        "Size classes by total parameters: small %s, medium %s, large %s. A release with models in two classes is in both." % tuple(
            label for _, label, _ in SIZE_CLASSES),
        *([] if result["fit_for_the_rules"]["fit"] else ["", "NOT A COUNT TO ACT ON: %s. A count needs %s." % (
            "; ".join(result["fit_for_the_rules"]["why_not"]), result["fit_for_the_rules"]["needs"])]),
        "", head,
        "%-36s %s" % ("Releases with a card read", _row(read)),
        "%-36s %s" % ("... that cite a known benchmark", _row(citing)),
        "%-36s %s" % ("... with a picture of results", _row(pictures)),
        "", "Cited as an evaluation, in how many releases", head]
    cited = [one for one in result["benchmarks"] if one["evaluation"]["all"]]
    for one in cited[:shown]:
        lines.append("%-36s %s" % (one["name"][:36], _row(one["evaluation"])))
    if len(cited) > shown:
        lines.append("... and %d more with %d or fewer, in citations.json" % (len(cited) - shown, cited[shown]["evaluation"]["all"]))
    if result["families"]:
        lines += ["", "Versions taken together", head]
        lines += ["%-36s %s" % (one["family"][:36], _row(one["evaluation"])) for one in result["families"]]
    trained = sorted((one for one in result["benchmarks"] if one["training_data"]["all"]), key=lambda one: -one["training_data"]["all"])
    lines += ["", "Named in a training-data section, in how many releases (a reason to look, not proof)"]
    lines += ["  %-34s %d  (%s)" % (one["name"][:34], one["training_data"]["all"], ", ".join(one["training_data_releases"])) for one in trained] or ["  none"]
    definition = result.get("definition")
    if definition:
        lines += ["", "Against %s" % definition["index"], "  " + definition["what_was_applied"], "", "%-36s %5s %7s %7s %7s" % ("Components", "all", "small", "medium", "large")]
        for row in definition["components"]:
            label = "%s (%s)" % (row["name"], row["role"])
            lines.append("%-36s %s" % (label[:36], _row(row["evaluation"]) if row.get("evaluation") else "    -"))
            lines += ["    %s" % flag for flag in row.get("flags", [])]
        if definition.get("citation_count"):
            lines.append("  These counts, in the shape a definition records them, are in citations.json under definition.citation_count.")
        lines += ["", "Most cited benchmarks the definition does not hold (* meets the citation test of the admission rules; a person applies the rest)", head]
        for one in definition["not_held"][:NOT_HELD_SHOWN]:
            lines.append("%-36s %s" % (("* " if one["meets_the_citation_test"] else "  ") + one["name"][:34], _row(one["evaluation"])))
    names = [one for one in result["unrecognised"] if len(one["releases"]) >= 2]
    lines += ["", "Names in result tables that are in no list of spellings, in two or more releases (%d more that look like a benchmark, in one release, in citations.json)" % (
        len(result["unrecognised"]) - len(names))]
    lines += ["  %-40s %d" % (one["name"][:40], len(one["releases"])) for one in names[:20]] or ["  none"]
    not_read = [entry["not_read"] for release in result["releases"] for entry in release["models"] if not entry["card"]]
    hidden = result["pictures_and_no_benchmark_in_text"]
    lines += ["", "A picture that looks like results and no known benchmark in the text (%d releases; their tables may be pictures)" % len(hidden)]
    lines += ["  " + ", ".join(hidden[index:index + 4]) for index in range(0, len(hidden), 4)] or ["  none"]
    lines += ["", "Not read"]
    lines += ["  " + reason for reason in not_read] or ["  nothing"]
    if result["unlisted_makers"]:
        lines += ["", "Organisations outside the makers file with much-downloaded new models of their own (for the makers file, or its not_makers)"]
        lines += ["  %-28s %12s downloads  %s" % (one["organisation"], format(one["downloads"], ","), ", ".join(repo["id"].split("/")[1] for repo in one["models"][:3]))
                  for one in result["unlisted_makers"]]
    if result["problems"]:
        lines += ["", "Problems while collecting"] + ["  " + problem for problem in result["problems"]]
    lines += ["", "What this cannot see"] + ["  - " + spot for spot in result["blind_spots"]]
    lines += ["", "The release rule"] + ["  - " + rule for rule in result["release_rule"]]
    lines += ["", "%d text-model repositories of listed makers were left out by the rule, each with its reason in citations.json." % len(result["left_out"])]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------------------------ commands

def _collect(args: argparse.Namespace) -> int:
    until = args.until or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    try:
        since = args.since or (date.fromisoformat(until) - timedelta(days=args.days)).isoformat()
        since, until = date.fromisoformat(since).isoformat(), date.fromisoformat(until).isoformat()
    except ValueError:
        raise Problem("a day is written YYYY-MM-DD") from None
    if since > until:
        raise Problem("the window ends before it begins")
    output = Path(args.output) if args.output else CACHE / ("%s_%s" % (since, until))
    if not 1 <= args.page <= 100:
        raise Problem("a page of the Hub's list holds 1 to 100 repositories")
    collection = collect(Hub(pause=max(args.pause, 0.5)), load_makers(Path(args.makers)), since, until, output, log=lambda line: print(line, file=sys.stderr, flush=True),
                         kept=kept_cards(Path(args.known)) if args.known else None, page=args.page)
    models = [entry for release in collection["releases"] for entry in release["models"]]
    print("%d releases (%d models) from %s to %s; %d cards read, %d not read; %d requests. Written to %s" % (
        len(collection["releases"]), len(models), since, until, sum(1 for entry in models if entry["card"]),
        sum(1 for entry in models if not entry["card"]), collection["requests"], output))
    for problem in collection["problems"]:
        print("problem: " + problem, file=sys.stderr)
    return 0


def _tally(args: argparse.Namespace) -> int:
    folder = Path(args.folder)
    collection = json.loads((folder / "collection.json").read_text(encoding="utf-8"))
    if collection.get("schema_version") != COLLECTION_SCHEMA:
        raise Problem("%s is not a collection in the format %s" % (folder / "collection.json", COLLECTION_SCHEMA))
    cards = {entry["card"]["file"]: (folder / entry["card"]["file"]).read_text(encoding="utf-8")
             for release in collection["releases"] for entry in release["models"] if entry.get("card")}
    definition = None if args.definition == "none" else index_definition.load(args.definition or index_definition.CURRENT)
    readings = None
    if args.records:
        import benchmark_mentions  # imports this module, so not at the top

        names = Names(Path(args.names))
        records = benchmark_mentions.load_records(Path(args.records))
        if args.resolutions:
            records = benchmark_mentions.as_settled(records, json.loads(Path(args.resolutions).read_text(encoding="utf-8")))
        readings = benchmark_mentions.readings(records, collection, cards, names)
    result = tally(collection, cards, Names(Path(args.names)), definition, readings)
    output = Path(args.output or folder)
    output.mkdir(parents=True, exist_ok=True)
    text = report(result)
    (output / "citations.json").write_text(written(result) + "\n", encoding="utf-8")
    (output / "citations.txt").write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("collect", help="save the model cards of the releases in a window")
    one.add_argument("--since", help="first day of the window, YYYY-MM-DD (UTC)")
    one.add_argument("--until", help="last day of the window; today when left out")
    one.add_argument("--days", type=int, default=60, help="without --since: this many days up to --until (default 60)")
    one.add_argument("--output", help="folder for collection.json and cards/ (default: %s/<since>_<until>, outside the repository)" % CACHE)
    one.add_argument("--makers", default=str(MAKERS))
    one.add_argument("--known", help="folder of an earlier collection: a card at the same revision is copied from there and not asked for again")
    one.add_argument("--page", type=int, default=100, help="repositories in one page of the Hub's list (default 100, at most 100)")
    one.add_argument("--pause", type=float, default=1.0, help="seconds before every request (default 1, at least 0.5)")
    one.set_defaults(run=_collect)
    one = commands.add_parser("tally", help="count the citations in a collected folder")
    one.add_argument("folder")
    one.add_argument("--definition", help="an index name in runtime/capability_index, 'none' for no comparison; the current one when left out")
    one.add_argument("--names", default=str(NAMES))
    one.add_argument("--records", help="folder of a reader's records (scripts/benchmark_mentions.py): where a card has one, its verdicts decide")
    one.add_argument("--resolutions", help="with --records: a file that says which verdict stands where two readings differed")
    one.add_argument("--output", help="folder for citations.json and citations.txt; the collected folder when left out")
    one.set_defaults(run=_tally)
    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except (Problem, index_definition.DefinitionError, FileNotFoundError) as problem:
        print("benchmark_citations: %s" % problem, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
