#!/usr/bin/env python3
"""What a model card means when it names a benchmark: the reader's records, checked by script. Experimental.

  python3 scripts/benchmark_mentions.py pending COLLECTION --output to_read.json       # cards without a record, newest first
  python3 scripts/benchmark_mentions.py validate [--cards COLLECTION | --fetch]         # every record against its card
  python3 scripts/benchmark_mentions.py second-pass --cards COLLECTION --output sheet.json
  python3 scripts/benchmark_mentions.py agreement sheet.json --output agreement.json
  python3 scripts/benchmark_mentions.py settled comparison.json resolutions.json        # every disagreement has one resolution

`scripts/benchmark_citations.py collect` saves the cards, and its names file says which words are a benchmark. This file finds each line
of a card that names one. An agent reads those lines and writes one record for each card: for every mention its kind and the words it
rests on, quoted. Nothing here judges a mention. `benchmark_citations.py tally --records` then counts by the records.

A card is untrusted text. So a record is refused when
  - it is not in the format of schemas/json/benchmark_card_record.schema.json,
  - its card is not the one at that revision, by the digest of its text,
  - a quote is not found word for word in the line it is said to come from, or does not name the benchmark,
  - a mention that the script finds has no verdict, or a verdict belongs to no mention,
  - a score is not in the quote, or is given for a mention that is no reported evaluation,
  - a mention that repeats a third party's figures carries any figure. Those are marked and never copied,
  - a line gives a third party's index, and a result beside it has no such mark.

Where two readings differ, a resolution says which verdict stands. It is a file of its own: both readings stay as they were.

Only `validate --fetch` uses the network, and it asks huggingface.co alone, slowly and without a login.
docs/benchmark_status_refresh.md is the guide.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path
import random
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import urllib.parse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "python/runner-core/src"))
import benchmark_citations as citations  # noqa: E402
from infergrade.json_schema_subset import validate_json_schema  # noqa: E402

RECORDS = ROOT / "runtime/capability_index/card_records"
JSON_SCHEMA = ROOT / "schemas/json/benchmark_card_record.schema.json"
SCHEMA = "infergrade.benchmark_card_record.experimental_v1"
TO_READ, SHEET, AGREEMENT = ("infergrade.benchmark_mentions.%s.experimental_v1" % name for name in ("to_read", "second_pass", "agreement"))
KINDS = {
    "reported_evaluation": "The card gives a result of this model on the benchmark, in words, in a table or in a picture that it describes.",
    "training_data": "The card says that the benchmark, a part of it, or data made from it or after its pattern was used to train the model.",
    "comparison": "The card names the benchmark for a result of another model, or beside another benchmark, and gives no result of this model there.",
    "other": "Anything else: how a test was run, a footnote, a link, a list of contents, a word that is not the benchmark at all.",
}
THIRD_PARTY_INDEXES = ("aa_intelligence_index",)  # benchmarks of the names file that are a third party's own index
RESOLUTIONS = "infergrade.benchmark_mentions.resolutions.experimental_v1"
Problem = citations.Problem


def file_name(repository: str, revision: str) -> str:
    return "%s@%s.json" % (repository.replace("/", "__"), revision[:12])


def link(repository: str, revision: str) -> str:
    return "%s%s/blob/%s/README.md" % (citations.HUB, repository, revision)


def plain(text: str) -> str:
    """Words as a reader sees them: no markup, no bars of a table, single spaces. A card's line and a quote are compared like this."""
    return " ".join(html.unescape(citations._plain(text)).replace("|", " ").replace("*", "").split())


def mentions_of(card: str, names: citations.Names) -> List[Dict[str, Any]]:
    """Every line of a card that names a benchmark, once for each benchmark in it, in the card's order. `line` counts the lines a reader sees."""
    found, heading, header, table = [], "", "", 0
    lines, _ = citations.lines_of(card)
    for number, line in enumerate(lines):
        if line["heading"]:
            heading = line["text"].strip()
        if line["table"] != table:  # the first row of a table names its columns: whose scores they are
            header, table = line["text"] if line["table"] else "", line["table"]
        for benchmark in dict.fromkeys(benchmark for _, _, benchmark in names.find(line["text"])):
            found.append({"line": number, "benchmark": benchmark, "text": line["text"].strip(), "under": heading, **({"table_begins": header.strip()} if header else {})})
    return found


def without_names(text: str, names: citations.Names) -> str:
    """The text without the names of benchmarks, so that the 4.1 of Terminal-Bench 4.1 is no figure."""
    text = text.translate(citations._SPELLED)
    for start, end, _ in reversed(names.find(text)):
        text = text[:start] + " " + text[end:]
    return text


def problems_in(record: Any, card: Optional[str], names: citations.Names) -> List[str]:
    """What is wrong with one record. Without the card's text only its format can be checked, and that is itself a problem."""
    found = list(validate_json_schema(record, citations_read(JSON_SCHEMA), JSON_SCHEMA))
    if found:
        return found
    if record["link"] != link(record["card"]["repository"], record["card"]["revision"]):
        found.append("the link is not the card at its revision")
    if card is None:
        return found + ["the card was not there to check the quotes against"]
    if hashlib.sha256(card.encode("utf-8")).hexdigest() != record["card"]["sha256"]:
        return found + ["the card's text is not the one the record was written from"]
    there = {(one["line"], one["benchmark"]): one for one in mentions_of(card, names)}
    answered = set()
    for one in record["mentions"]:
        key, where = (one["line"], one["benchmark"]), "line %d, %s" % (one["line"], one["benchmark"])
        if key in answered:
            found.append("%s: answered twice" % where)
        answered.add(key)
        if key not in there:
            found.append("%s: the card does not name it there" % where)
            continue
        quote = plain(one["quote"])
        if quote not in plain(there[key]["text"]):
            found.append("%s: the quote is not in the card word for word: %s" % (where, one["quote"]))
        if one["benchmark"] not in {benchmark for _, _, benchmark in names.find(quote)}:
            found.append("%s: the quote does not name the benchmark: %s" % (where, one["quote"]))
        figures = [figure.replace(",", "") for figure in re.findall(r"(?:(?<![\w.])-)?\d+(?:[.,]\d+)*", without_names(quote, names))]
        if one["repeats_third_party_figures"] and (figures or one["score"] is not None):
            found.append("%s: a third party's figure is copied. Quote the name alone, and give no score" % where)
        if one["score"] is not None:
            if one["kind"] != "reported_evaluation":
                found.append("%s: a score belongs to a reported evaluation only" % where)
            if float(one["score"]) not in {float(figure) for figure in figures if re.fullmatch(r"-?\d+(?:\.\d+)?", figure)}:
                found.append("%s: the score %s is not in the quote" % (where, one["score"]))
    with_an_index = {line for line, benchmark in there if benchmark in THIRD_PARTY_INDEXES}
    for one in record["mentions"]:
        if one["line"] in with_an_index and one["kind"] == "reported_evaluation" and not one["repeats_third_party_figures"]:
            found.append("line %d, %s: the paragraph gives a third party's index, so its results need the mark" % (one["line"], one["benchmark"]))
    text = plain(card)
    for note in record["notes"]:
        if note["quote"] is not None and plain(note["quote"]) not in text:
            found.append("a note's quote is not in the card word for word: %s" % note["quote"])
    for line, benchmark in sorted(set(there) - answered):
        found.append("line %d, %s: no verdict" % (line, benchmark))
    return found


def citations_read(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_records(folder: Path = RECORDS) -> List[Dict[str, Any]]:
    """Every record of a folder, each under the name that its card gives it: one card at one revision has one record."""
    records = []
    for path in sorted(Path(folder).glob("*.json")):
        record = citations_read(path)
        card = record.get("card") if isinstance(record, dict) else None
        if not isinstance(card, dict) or path.name != file_name(str(card.get("repository")), str(card.get("revision"))):
            raise Problem("%s is not named after its card and revision" % path)
        records.append(record)
    return records


def load_collection(folder: Path) -> Tuple[Dict[str, Any], Dict[str, str]]:
    collection = citations_read(Path(folder) / "collection.json")
    if collection.get("schema_version") != citations.COLLECTION_SCHEMA:
        raise Problem("%s holds no collection in the format %s" % (folder, citations.COLLECTION_SCHEMA))
    return collection, {entry["card"]["file"]: (Path(folder) / entry["card"]["file"]).read_text(encoding="utf-8") for _, entry in models_with_card(collection)}


def models_with_card(collection: Mapping[str, Any]) -> List[Tuple[Mapping[str, Any], Mapping[str, Any]]]:
    return [(release, entry) for release in collection["releases"] for entry in release["models"] if entry.get("card")]


def by_card(records: Sequence[Mapping[str, Any]]) -> Dict[Tuple[str, str], Mapping[str, Any]]:
    return {(record["card"]["repository"], record["card"]["revision"]): record for record in records}


def readings(records: Sequence[Mapping[str, Any]], collection: Mapping[str, Any], cards: Mapping[str, str], names: citations.Names) -> Dict[Tuple[str, str], Dict[str, List[str]]]:
    """The kinds of every benchmark's mentions in each card that has a record, for the count. A record with a problem stops the count:
    a verdict that does not hold must not decide a number. A record of a card that is not in the collection is not used."""
    found, known = {}, by_card(records)
    for _, entry in models_with_card(collection):
        key = (entry["card"]["repository"], entry["card"]["revision"])
        if key in known:
            wrong = problems_in(known[key], cards[entry["card"]["file"]], names)
            if wrong:
                raise Problem("the record of %s: %s" % (key[0], "; ".join(wrong[:3])))
            kinds: Dict[str, List[str]] = {}
            for one in known[key]["mentions"]:
                kinds.setdefault(one["benchmark"], []).append(one["kind"])
            found[key] = kinds
    return found


def pending(collection: Mapping[str, Any], cards: Mapping[str, str], records: Sequence[Mapping[str, Any]], names: citations.Names,
            before: Optional[Mapping[str, Any]] = None, most: int = 15, also: Sequence[str] = ()) -> Dict[str, Any]:
    """The cards to read next: those a person asked for (`also`), new ones, then edited ones, then those of the backlog about which the script is least sure, which are cards
    that name a benchmark under training data or only in passing. What the script made of a mention is not in the list: the reader judges alone."""
    known = by_card(records)
    old = {entry["card"]["repository"]: entry["card"]["sha256"] for _, entry in models_with_card(before)} if before else None
    rows, none = [], 0
    for release, entry in models_with_card(collection):
        card = entry["card"]
        if (card["repository"], card["revision"]) in known:
            continue
        mentions = mentions_of(cards[card["file"]], names)
        why = "asked for" if card["repository"] in also else "backlog" if old is None else "new" if card["repository"] not in old else "edited" if old[card["repository"]] != card["sha256"] else "backlog"
        if not mentions and why == "backlog":
            none += 1  # nothing in it for a reader, and it was counted before
            continue
        read = citations.read_card(cards[card["file"]], names)
        unsure = len(read["training_data"]) + sum(1 for where in read["evaluations"].values() if where == "elsewhere")
        rows.append((("asked for", "new", "edited", "backlog").index(why), -unsure if why == "backlog" else 0, release["created"], card["repository"],
                     {"card": {key: card[key] for key in ("repository", "revision", "sha256")}, "link": link(card["repository"], card["revision"]), "release": release["release"],
                      "file": card["file"], "why": why, "mentions": mentions}))
    rows.sort(key=lambda row: row[:4])
    return {"schema_version": TO_READ, "kinds": KINDS, "cards": [row[4] for row in rows[:most]], "waiting": max(0, len(rows) - most), "without_a_benchmark": none}


def second_pass(records: Sequence[Mapping[str, Any]], cards: Mapping[Tuple[str, str], str], names: citations.Names, share: float = 1 / 3) -> Dict[str, Any]:
    """A random part of the mentions, in random order and without the first verdicts, for a second reading. The draw follows from the records
    themselves, so nobody can choose it, and it can be made again."""
    everything = []
    for record in records:
        key = (record["card"]["repository"], record["card"]["revision"])
        there = {(one["line"], one["benchmark"]): one for one in mentions_of(cards[key], names)}
        everything += [{"repository": key[0], "revision": key[1], **there[(one["line"], one["benchmark"])]} for one in record["mentions"]]
    everything.sort(key=lambda one: (one["repository"], one["revision"], one["line"], one["benchmark"]))
    draw = random.Random(seed_of(records))
    drawn = draw.sample(everything, min(len(everything), max(1, round(len(everything) * share)))) if everything else []
    return {"schema_version": SHEET, "drawn_from": seed_of(records), "of": len(everything), "kinds": KINDS,
            "mentions": [{**one, "kind": None, "repeats_third_party_figures": None} for one in drawn]}


def seed_of(records: Sequence[Mapping[str, Any]]) -> str:
    return hashlib.sha256(json.dumps(sorted((json.dumps(record, sort_keys=True) for record in records)), sort_keys=True).encode("utf-8")).hexdigest()


def agreement(records: Sequence[Mapping[str, Any]], sheet: Mapping[str, Any], on: str, by: str) -> Dict[str, Any]:
    """How often the second reading said the same. The records are not changed by it: a person settles what differs."""
    if sheet.get("schema_version") != SHEET or sheet.get("drawn_from") != seed_of(records):
        raise Problem("the sheet was not drawn from these records")
    first = {(record["card"]["repository"], record["card"]["revision"], one["line"], one["benchmark"]): one for record in records for one in record["mentions"]}
    drawn, differ, marks = sheet["mentions"], [], 0
    for one in drawn:
        if one["kind"] not in KINDS or not isinstance(one["repeats_third_party_figures"], bool):
            raise Problem("%s, line %d, %s has no second verdict" % (one["repository"], one["line"], one["benchmark"]))
        before = first[(one["repository"], one["revision"], one["line"], one["benchmark"])]
        marks += before["repeats_third_party_figures"] == one["repeats_third_party_figures"]
        if before["kind"] != one["kind"]:
            differ.append({"repository": one["repository"], "line": one["line"], "benchmark": one["benchmark"], "first": before["kind"], "second": one["kind"]})
    return {"schema_version": AGREEMENT, "on": on, "by": by, "mentions": sheet["of"], "read_again": len(drawn), "same_kind": len(drawn) - len(differ),
            "same_third_party_mark": marks, "differ": differ, "drawn_from": sheet["drawn_from"]}


def _place(one: Mapping[str, Any]) -> Tuple[str, int, str]:
    return one["repository"], one["line"], one["benchmark"]


def unsettled(comparison: Mapping[str, Any], resolutions: Mapping[str, Any], records: Sequence[Mapping[str, Any]]) -> List[str]:
    """What is wrong with a file of resolutions: a disagreement without one, one without a disagreement, or a verdict that neither reader gave."""
    if resolutions.get("schema_version") != RESOLUTIONS:
        return ["it is not in the format %s" % RESOLUTIONS]
    found = []
    written = {_place({"repository": record["card"]["repository"], **one}): one for record in records for one in record["mentions"]}
    for part, differ in (("kind", comparison["differ_on_kind"]), ("third_party_mark", comparison["differ_on_mark"])):
        settled = {_place(one): one for one in resolutions[part]}
        if len(settled) != len(resolutions[part]):
            found.append("%s: one mention is settled twice" % part)
        for place in sorted({_place(one) for one in differ} ^ set(settled)):
            found.append("%s: %s, line %d, %s is %s" % ((part,) + place + ("settled and was no disagreement" if place in settled else "not settled",)))
        for one in differ:
            answer = settled.get(_place(one))
            if not answer:
                continue
            name = "%s: %s, line %d, %s" % ((part,) + _place(one))
            if (answer["first"], answer["second"]) != (one["first"], one["second"]):
                found.append(name + " does not repeat what the readers said")
            if answer["stands"] not in ("first", "second") or answer["verdict"] != one[answer["stands"]]:
                found.append(name + " has a verdict that is not the one of the reader it names")
            if not answer["why"]:
                found.append(name + " gives no reason")
            # A kind is settled here and the record keeps the first reading. A mark must be right in the record itself: it keeps figures out.
            if part == "kind" and written[_place(one)]["kind"] != one["first"]:
                found.append(name + " was changed in the record, which should keep the first reading")
            if part == "third_party_mark" and written[_place(one)]["repeats_third_party_figures"] != answer["verdict"]:
                found.append(name + " is settled otherwise than the record has it")
    return found


def as_settled(records: Sequence[Mapping[str, Any]], resolutions: Optional[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """The records with the kinds that the resolutions let stand. The records given are not changed."""
    stands = {_place(one): one["verdict"] for one in (resolutions or {}).get("kind", [])}
    made = []
    for record in records:
        settled = []
        for one in record["mentions"]:
            kind = stands.get((record["card"]["repository"], one["line"], one["benchmark"]), one["kind"])
            settled.append({**one, "kind": kind, "score": one["score"] if kind == "reported_evaluation" else None})  # a score goes with its evaluation
        made.append({**record, "mentions": settled})
    return made


def fetched(records: Sequence[Mapping[str, Any]], hub: Any) -> Dict[Tuple[str, str], str]:
    """The cards of the records, each at its revision. One that the Hub no longer gives is left out, and its record then fails."""
    cards = {}
    for repository, revision in by_card(records):
        status, _, body = hub.get("%s%s/raw/%s/README.md" % (citations.HUB, urllib.parse.quote(repository, safe="/"), urllib.parse.quote(revision, safe="")), citations.LARGEST_CARD)
        if status == 200:
            cards[(repository, revision)] = body.decode("utf-8", "replace")
    return cards


def cards_of(folder: Path) -> Dict[Tuple[str, str], str]:
    collection, cards = load_collection(folder)
    return {(entry["card"]["repository"], entry["card"]["revision"]): cards[entry["card"]["file"]] for _, entry in models_with_card(collection)}


def _write(path: str, value: Any) -> None:
    Path(path).write_text(json.dumps(value, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def main(arguments: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--records", default=str(RECORDS), help="folder of the records")
    parser.add_argument("--names", default=str(citations.NAMES))
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("pending", help="the cards to read next")
    one.add_argument("collection")
    one.add_argument("--before", help="folder of the collection before: tells new and edited cards from the backlog")
    one.add_argument("--most", type=int, default=15)
    one.add_argument("--also", action="append", default=[], help="a repository whose card a person wants read. May be given more than once")
    one.add_argument("--output", required=True)
    one = commands.add_parser("validate", help="hold every record against its card")
    source = one.add_mutually_exclusive_group(required=True)
    source.add_argument("--cards", help="folder of a collection that holds the cards")
    source.add_argument("--fetch", action="store_true", help="fetch each card at its revision from huggingface.co")
    one = commands.add_parser("second-pass", help="draw a random third of the mentions, without the first verdicts")
    one.add_argument("--cards", required=True)
    one.add_argument("--output", required=True)
    one = commands.add_parser("agreement", help="compare a filled second-pass sheet with the records")
    one.add_argument("sheet")
    one.add_argument("--on", required=True, help="the day of the second reading, YYYY-MM-DD")
    one.add_argument("--by", required=True, help="who read again, in a few words")
    one.add_argument("--output", required=True)
    one = commands.add_parser("settled", help="hold a file of resolutions against the comparison of two readings")
    one.add_argument("comparison")
    one.add_argument("resolutions")
    options = parser.parse_args(arguments)
    try:
        names, records = citations.Names(Path(options.names)), load_records(Path(options.records))
        if options.command == "pending":
            collection, cards = load_collection(Path(options.collection))
            made = pending(collection, cards, records, names, load_collection(Path(options.before))[0] if options.before else None, options.most, options.also)
            _write(options.output, made)
            print("%d cards to read with %d mentions, %d more waiting. Written to %s" % (
                len(made["cards"]), sum(len(card["mentions"]) for card in made["cards"]), made["waiting"], options.output))
        elif options.command == "validate":
            cards = fetched(records, citations.Hub()) if options.fetch else cards_of(Path(options.cards))
            wrong = 0
            for record in records:
                key = (str(record["card"].get("repository")), str(record["card"].get("revision")))
                for problem in problems_in(record, cards.get(key), names):
                    wrong += 1
                    print("%s: %s" % (file_name(*key), problem), file=sys.stderr)
            print("%d records with %d mentions, %d problem%s" % (len(records), sum(len(record.get("mentions") or []) for record in records), wrong, "" if wrong == 1 else "s"))
            return 1 if wrong else 0
        elif options.command == "settled":
            resolutions = citations_read(Path(options.resolutions))
            wrong = unsettled(citations_read(Path(options.comparison)), resolutions, records)
            for problem in wrong:
                print(problem, file=sys.stderr)
            print("%d disagreements settled, %d problem%s" % (len(resolutions.get("kind", [])) + len(resolutions.get("third_party_mark", [])), len(wrong), "" if len(wrong) == 1 else "s"))
            return 1 if wrong else 0
        elif options.command == "second-pass":
            made = second_pass(records, cards_of(Path(options.cards)), names)
            _write(options.output, made)
            print("%d of %d mentions drawn. Written to %s" % (len(made["mentions"]), made["of"], options.output))
        else:
            made = agreement(records, citations_read(Path(options.sheet)), options.on, options.by)
            _write(options.output, made)
            print("%d of %d second verdicts are the same" % (made["same_kind"], made["read_again"]))
    except (Problem, OSError, KeyError, json.JSONDecodeError) as problem:
        print("benchmark_mentions: %s" % problem, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
