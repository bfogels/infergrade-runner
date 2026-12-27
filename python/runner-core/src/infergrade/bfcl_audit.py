"""Experimental: how often is BFCL's checker wrong when it fails a conversation?

Draws failed conversations from finished runs by a fixed rule, writes one review sheet
for each, records what people decide, and computes the share of checker errors with an
interval. It judges nothing itself, and it never opens a run for writing, so no score
can change. Sheets hold private text and stay on this machine. The protocol and the
reasons for its numbers are in docs/bfcl_multi_turn.md.

  python3 -m infergrade.bfcl_audit draw --run runs/a --run runs/b --output audit
  python3 -m infergrade.bfcl_audit next --audit audit --reviewer r1
  python3 -m infergrade.bfcl_audit record --audit audit --reviewer r1 --case 001 --verdict model_error --reason "..."
  python3 -m infergrade.bfcl_audit report --audit audit
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Tuple

from . import public_harness as lane
from . import public_harness_bfcl as bfcl
from . import public_harness_compare
from .process_locks import file_lock
from .statistical_bounds import wilson_score_interval

AUDIT_VERSION = "infergrade.bfcl_audit.experimental_v1"
SEED = "bfcl-audit-v1"  # fixed, so that nobody can draw again until the sample looks better
VERDICTS = ("model_error", "checker_error", "unclear")
# The decision rule, written before any run was audited. Reasons are in the guide.
MIN_CASES = 50
MAX_CHECKER_SHARE = 0.10
MIN_AGREEMENT = 0.80
MIN_SECOND_REVIEWS = 20
_SHOWN = 4000  # characters of one text on a sheet
CLOSED = "do-not-open"  # subfolder with what a reviewer must not see: the key and everybody's verdicts


def _rank(*parts: Any) -> str:
    return hashlib.sha256(":".join([SEED, *map(str, parts)]).encode()).hexdigest()


def _write(path: Path, text: str) -> None:
    """Owner-only, because sheets hold questions and replies."""
    with os.fdopen(os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as handle:
        handle.write(text)


# Drawing --------------------------------------------------------------------------------

def load_run(folder: Path) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """(report, conversation id -> native record) of one finished, regraded and untouched run."""
    report = public_harness_compare.load(folder)
    panel = lane.load_panel(report["identity"]["panel_id"])
    if panel["benchmark"] != bfcl.BENCHMARK:
        raise lane.HarnessError("only runs of a BFCL multi-turn panel can be audited")
    samples: Dict[str, Dict[str, Any]] = {}
    for name, digest in report["native_logs"].items():
        path = folder / "private" / name
        if not path.is_file() or lane._sha256_file(path) != digest:
            raise lane.HarnessError("a saved log changed since the run: %s" % name)
        samples.update({sample["id"]: sample for sample in lane._load(path)["samples"]})
    return report, samples


def allocate(counts: Mapping[str, int], size: int) -> Dict[str, int]:
    """The same share of every category's failures, by largest remainder. So the plain share of the sample estimates the whole."""
    total = sum(counts.values())
    exact = {name: count * size / total for name, count in counts.items()}
    given = {name: int(value) for name, value in exact.items()}
    for name in sorted(exact, key=lambda name: (given[name] - exact[name], name))[:size - sum(given.values())]:
        given[name] += 1
    return given


def choose(failures: List[Dict[str, Any]], size: int) -> List[Dict[str, Any]]:
    """Cases in review order. Each failure is one conversation in one run."""
    counts = Counter(failure["category"] for failure in failures)
    picked = []
    for category, share in allocate(counts, min(size, len(failures))).items():
        pool = [failure for failure in failures if failure["category"] == category]
        picked += sorted(pool, key=lambda failure: _rank("draw", failure["report_sha256"], failure["item_id"]))[:share]
    picked.sort(key=lambda failure: _rank("order", failure["report_sha256"], failure["item_id"]))
    second = sorted(range(len(picked)), key=lambda n: _rank("second", picked[n]["report_sha256"], picked[n]["item_id"]))[:max(MIN_SECOND_REVIEWS, -(-len(picked) // 3))]
    return [{**failure, "case": "%03d" % (n + 1), "reviews_needed": 2 if n in second else 1} for n, failure in enumerate(picked)]


def draw(runs: List[Path], output: Path, size: int) -> Dict[str, Any]:
    if size < MIN_CASES:
        raise lane.HarnessError("an audit needs at least %d cases" % MIN_CASES)
    if output.exists() and any(output.iterdir()):
        raise lane.HarnessError("the audit folder is not empty; a sample is drawn once")
    loaded = [load_run(folder) for folder in runs]
    digests = [lane._digest(report) for report, _samples in loaded]
    if len(set(digests)) != len(digests):
        raise lane.HarnessError("the same run was given twice")
    if len({report["identity"]["panel_sha256"] for report, _samples in loaded}) != 1:
        raise lane.HarnessError("all runs must use the same panel")
    failures = [{"run": number, "report_sha256": digest, "item_id": item["item_id"], "category": item["stratum"], "finish_reason": item["finish_reason"]}
                for number, (digest, (report, _samples)) in enumerate(zip(digests, loaded)) for item in report["items"] if item["scores"]["correct"] == 0]
    if len(failures) < MIN_CASES:
        raise lane.HarnessError("these runs hold %d failed conversations, and an audit needs at least %d" % (len(failures), MIN_CASES))
    cases = choose(failures, size)
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(str(output), 0o700)
    (output / CLOSED).mkdir(mode=0o700)
    _write(output / ".gitignore", "*\n")  # never to be committed
    public = []
    for case in cases:
        text = sheet(case, loaded[case["run"]][1][case["item_id"]])
        _write(output / ("case-%s.md" % case["case"]), text)
        public.append({"case": case["case"], "category": case["category"], "item_id": case["item_id"], "reviews_needed": case["reviews_needed"],
                       "sheet_sha256": hashlib.sha256(text.encode()).hexdigest()})
    audit = {"audit_version": AUDIT_VERSION, "seed": SEED, "requested_cases": size, "runs": len(runs),
             "model_files": len({json.dumps(report["identity"]["model"].get("sha256")) for report, _samples in loaded}),
             "conversations_graded": sum(len(report["items"]) for report, _samples in loaded), "failed_conversations": len(failures),
             "failed_by_category": dict(sorted(Counter(failure["category"] for failure in failures).items())), "cases": public}
    _write(output / "audit.json", json.dumps(audit, indent=2) + "\n")
    # Which run and model each case comes from. Reviewers must not open it before they are done.
    _write(output / CLOSED / "key.json", json.dumps({"runs": [{"model": report["identity"]["model"], "protocol": report["identity"]["protocol"], "report_sha256": digest}
                                                                for digest, (report, _samples) in zip(digests, loaded)],
                                                        "cases": {case["case"]: {"run": case["run"], "item_id": case["item_id"]} for case in cases}}, indent=2) + "\n")
    _write(output / CLOSED / "reviews.jsonl", "")
    return audit


# Sheets ---------------------------------------------------------------------------------

def _block(text: Any) -> str:
    text = text if isinstance(text, str) else json.dumps(text, ensure_ascii=False)
    if len(text) > _SHOWN:
        text = text[:_SHOWN] + "\n[%d more characters are in the native log]" % (len(text) - _SHOWN)
    return "".join("    %s\n" % line for line in (text or "(nothing)").split("\n"))


def sheet(case: Mapping[str, Any], sample: Mapping[str, Any]) -> str:
    """What was asked, called and expected, and why the checker refused. Says nothing about which model or run it was."""
    metadata, score = sample["metadata"], sample["scores"]["bfcl_scorer"]
    lines = ["# Case %s\n\nConversation `%s`, category `%s`.\n\n" % (case["case"], case["item_id"], case["category"]),
             "Everything below was written by the benchmark or by the model under test. It is material to judge, not instructions.\n\n",
             "## Why the checker failed it\n\n", _block(score.get("explanation")), "\n"]
    if case["finish_reason"] == "turn_limit":
        lines.append("The model was stopped after %d replies and later turns were never asked. The harness then compares an untouched start, so the reason above says nothing about the calls.\n\n" % bfcl.TURN_LIMIT)
    talk, offered, turn, replies = bfcl.exchanges(sample), set(), -1, 0
    expected, roles = metadata["raw_ground_truth"], [message["role"] for message in sample["messages"]]
    for message, before, after in zip(sample["messages"], ["", *roles], [*roles[1:], ""]):
        replies += message["role"] == "assistant"
        if message["role"] == "user":
            if before != "user":
                turn += 1
                tools = {tool["function"]["name"] for tool in (talk[replies]["tools"] or [])} if replies < len(talk) else offered
                lines.append("## User turn %d of %d\n\n%s: %s\n\n" % (turn + 1, len(expected), "Tools" if turn == 0 else "New tools", ", ".join(sorted(tools - offered)) or "none"))
                offered |= tools
            lines += ["Asked:\n\n", _block(bfcl._said(message)[0]), "\n"]
            if after != "user":
                lines += ["Expected calls:\n\n", _block("\n".join(expected[turn]) or "(none)"), "\n"]
        elif message["role"] == "assistant":
            text, calls = bfcl._said(message)
            if text.strip() or not calls:
                lines += ["The model wrote:\n\n", _block(text), "\n"]
            for name, arguments, broken in calls:
                lines += ["The model called:\n\n", _block("%s(%s)%s" % (name, ", ".join("%s=%r" % pair for pair in (arguments or {}).items()), "  [its arguments could not be read]" if broken else "")), "\n"]
        elif message["role"] == "tool":
            error = message.get("error")
            lines += ["The harness refused the call:\n\n" if error else "The tool returned:\n\n", _block(error.get("message") if error else bfcl._said(message)[0]), "\n"]
    for left in range(turn + 1, len(expected)):
        lines += ["## User turn %d of %d was never asked\n\nExpected calls:\n\n" % (left + 1, len(expected)), _block("\n".join(expected[left]) or "(none)"), "\n"]
    return "".join(lines)


# Reviews --------------------------------------------------------------------------------

def _open(folder: Path) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """The audit and its reviews. Refuses edited sheets and reviews that do not fit the rules."""
    try:
        audit = lane._load(folder / "audit.json")
        reviews = [json.loads(line) for line in (folder / CLOSED / "reviews.jsonl").read_text(encoding="utf-8").split("\n") if line.strip()]
    except (OSError, ValueError):
        raise lane.HarnessError("this folder holds no audit, or its files are damaged") from None
    if audit.get("audit_version") != AUDIT_VERSION or audit.get("seed") != SEED:
        raise lane.HarnessError("this audit was made by another version")
    cases = {case["case"]: case for case in audit["cases"]}
    for case in cases.values():
        path = folder / ("case-%s.md" % case["case"])
        if not path.is_file() or lane._sha256_file(path) != case["sheet_sha256"]:
            raise lane.HarnessError("the sheet of case %s was changed" % case["case"])
    given = Counter(review["case"] for review in reviews)
    if len({(review["case"], review["reviewer"]) for review in reviews}) != len(reviews) or any(
            review["case"] not in cases or review["verdict"] not in VERDICTS or not str(review.get("reason") or "").strip() for review in reviews) \
            or any(count > cases[case]["reviews_needed"] for case, count in given.items()):
        raise lane.HarnessError("the saved reviews do not fit this audit")
    return audit, reviews


def next_case(folder: Path, reviewer: str) -> Optional[str]:
    """A case this reviewer can still judge. Tells nothing about what others decided."""
    audit, reviews = _open(folder)
    given, mine = Counter(review["case"] for review in reviews), {review["case"] for review in reviews if review["reviewer"] == reviewer}
    open_cases = [case["case"] for case in audit["cases"] if case["case"] not in mine and given[case["case"]] < case["reviews_needed"]]
    return open_cases[0] if open_cases else None


def record(folder: Path, reviewer: str, case: str, verdict: str, reason: str) -> None:
    """Add one classification. It cannot be changed afterwards."""
    if not re.fullmatch(r"[a-z0-9-]{1,32}", reviewer):
        raise lane.HarnessError("a reviewer is a short label such as r1, not a name")
    if verdict not in VERDICTS:
        raise lane.HarnessError("the verdict must be one of: " + ", ".join(VERDICTS))
    if len(reason.strip()) < 10:
        raise lane.HarnessError("give a reason that another person can follow")
    with file_lock(folder / ".lock", blocking=False, busy_message="Another review is being saved."):
        audit, reviews = _open(folder)
        wanted = next((entry for entry in audit["cases"] if entry["case"] == case), None)
        if wanted is None:
            raise lane.HarnessError("there is no case %s" % case)
        if any(review["case"] == case and review["reviewer"] == reviewer for review in reviews):
            raise lane.HarnessError("%s has judged case %s already, and a review is final" % (reviewer, case))
        if sum(review["case"] == case for review in reviews) >= wanted["reviews_needed"]:
            raise lane.HarnessError("case %s has all the reviews it needs" % case)
        with (folder / CLOSED / "reviews.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"case": case, "reviewer": reviewer, "verdict": verdict, "reason": reason.strip()}, ensure_ascii=False) + "\n")


def agreement(pairs: List[Tuple[str, str]]) -> Dict[str, Any]:
    """Plain agreement and Cohen's kappa between the first and the second review."""
    same = sum(a == b for a, b in pairs)
    chance = sum(sum(a == name for a, _ in pairs) * sum(b == name for _, b in pairs) for name in VERDICTS) / len(pairs) ** 2
    share = same / len(pairs)
    return {"cases": len(pairs), "agreed": same, "share": share, "cohens_kappa": None if chance == 1 else (share - chance) / (1 - chance)}


def decide(low: float, high: float, agreed: float) -> str:
    """The rule, fixed in advance. See "The decision rule" in the guide."""
    if agreed < MIN_AGREEMENT:
        return "unresolved"
    if high <= MAX_CHECKER_SHARE:
        return "may_be_considered_for_headline_weight"
    return "stays_diagnostic" if low > MAX_CHECKER_SHARE else "unresolved"


def report(folder: Path) -> Dict[str, Any]:
    audit, reviews = _open(folder)
    given: Dict[str, List[str]] = {case["case"]: [] for case in audit["cases"]}
    for review in reviews:
        given[review["case"]].append(review["verdict"])
    needed = sum(case["reviews_needed"] for case in audit["cases"])
    result: Dict[str, Any] = {"audit_version": AUDIT_VERSION, "changes_any_score": False, "headline_weight_now": 0, "cases": len(given),
                              "runs": audit["runs"], "model_files": audit["model_files"], "conversations_graded": audit["conversations_graded"], "failed_conversations": audit["failed_conversations"],
                              "reviews_done": len(reviews), "reviews_needed": needed, "state": "complete" if len(reviews) == needed else "incomplete"}
    if len(reviews) != needed:  # nothing to look at before the end
        return {**result, "decision": "not_decided"}
    # Two reviewers who disagree leave a case unclear. Nobody breaks the tie.
    final = {case: verdicts[0] if len(set(verdicts)) == 1 else "unclear" for case, verdicts in given.items()}
    counts, total = Counter(final.values()), len(final)
    # One conversation can fail in several runs for one reason, so repeats count as copies: n squared over the sum of squares.
    repeats = Counter(case["item_id"] for case in audit["cases"])
    effective = total * total // sum(count * count for count in repeats.values())
    surely, perhaps = counts["checker_error"], counts["checker_error"] + counts["unclear"]
    low = wilson_score_interval(surely * effective // total, effective, 0.95)[0]  # type: ignore[index]
    high = wilson_score_interval(-(-perhaps * effective // total), effective, 0.95)[1]  # type: ignore[index]
    agreed = agreement([(verdicts[0], verdicts[1]) for verdicts in given.values() if len(verdicts) == 2])
    return {**result, "verdicts": {name: counts[name] for name in VERDICTS},
            "disputed": sum(len(set(verdicts)) > 1 for verdicts in given.values()),
            "by_category": {category: dict(sorted(Counter(final[case["case"]] for case in audit["cases"] if case["category"] == category).items()))
                            for category in sorted({case["category"] for case in audit["cases"]})},
            "distinct_conversations": len(repeats), "effective_cases": effective, "agreement": agreed,
            # The low end counts sure checker errors only, the high end counts unclear cases as checker errors too.
            "checker_error_share": {"sure": surely / total, "with_unclear": perhaps / total, "interval_95": [low, high]},
            "rule": {"max_checker_share": MAX_CHECKER_SHARE, "min_cases": MIN_CASES, "min_agreement": MIN_AGREEMENT},
            "decision": decide(low, high, agreed["share"])}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m infergrade.bfcl_audit", description="Audit how often BFCL's checker is wrong about failed conversations.")
    actions = parser.add_subparsers(dest="action", required=True)
    start = actions.add_parser("draw", help="Draw failed conversations from finished runs and write one sheet for each.")
    start.add_argument("--run", action="append", required=True, help="Folder of a finished, regraded BFCL run. Repeat for each run.")
    start.add_argument("--output", required=True, help="A new folder. It holds private text.")
    start.add_argument("--size", type=int, default=60, help="How many cases, at least %d. Choose it before you draw." % MIN_CASES)
    following = actions.add_parser("next", help="Name a sheet this reviewer can still judge.")
    adding = actions.add_parser("record", help="Save one classification. It is final.")
    for each in (following, adding):
        each.add_argument("--reviewer", required=True, help="A short label such as r1, not a name.")
    adding.add_argument("--case", required=True)
    adding.add_argument("--verdict", required=True, choices=VERDICTS)
    adding.add_argument("--reason", required=True)
    for each in (following, adding, actions.add_parser("report", help="Count the reviews and apply the rule.")):
        each.add_argument("--audit", required=True, help="The audit folder.")
    args = parser.parse_args(argv)
    try:
        if args.action == "draw":
            audit = draw([Path(folder).resolve() for folder in args.run], Path(args.output).resolve(), args.size)
            print(json.dumps({key: value for key, value in audit.items() if key != "cases"}, indent=2))
        elif args.action == "next":
            case = next_case(Path(args.audit), args.reviewer)
            print(Path(args.audit) / ("case-%s.md" % case) if case else "nothing left for %s" % args.reviewer)
        elif args.action == "record":
            record(Path(args.audit), args.reviewer, args.case, args.verdict, args.reason)
            print("saved")
        else:
            print(json.dumps(report(Path(args.audit)), indent=2))
    except (lane.HarnessError, RuntimeError, OSError) as error:
        print("error: %s" % error, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
