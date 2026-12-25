"""Escalating reply limits for the public benchmark lane.

A fixed reply limit cuts different models off at different rates. The rule here is the same for every model: ask every item
at a first limit; ask only the items whose reply ran out again, with the limit multiplied by a factor; repeat up to a
ceiling. An item whose reply has still not ended at the ceiling keeps that reply, which the harness grades as it is, and
the report says how many there are.

Each rung is an ordinary run of the lane in a folder of its own, `rungs/<limit>/`, over the items that it asks: the same
unmodified harness, the same checks, its own server with the context that its limit needs. So a rung can be stopped and
continued like any run, and its saved replies can be graded again. This module only decides what the next rung asks,
adds the rungs up, and says what a re-ask was. It writes no prompt, reads no answer and grades nothing.

What a re-ask is. llama-server draws a reply from the request's seed and sampler, and the reply limit is not part of
what is drawn. Asked one at a time on a server that Runner started, a re-ask with more room is therefore the same reply,
continued. With several at once, or on a server that somebody else started, the numbers behind a reply depend on what
else the server is doing, so a re-ask is another draw. A report says `continued` only where the setup makes it so and
every re-asked reply was read and begins with the reply that ran out. Anything else is `asked_again`.

See "Escalating reply limits" in docs/public_harness_lane.md.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from infergrade import public_harness as lane
from infergrade import public_harness_bfcl as bfcl
from infergrade import public_harness_evidence as evidence
from infergrade import public_harness_inspect as inspect_log
from infergrade import public_harness_livecodebench as lcb
from infergrade import public_harness_sandbox as sandbox
from infergrade.atomic_json import write_json_atomic

FIELD = lane.ESCALATION
# One reply for each item, so a reply that ran out can be asked again alone. LiveCodeBench's reply is the program, and each
# rung's own grading pass tests what that rung holds.
ESCALATES = ("gpqa_diamond", "mmlu_pro", "bbeh_mini", "ifbench", "openai_mrcr", bfcl.SINGLE_TURN, lcb.BENCHMARK)
MANY_REPLIES = ("one item of this benchmark is many replies. The unmodified harness applies the limit to each of them and goes on with the conversation, "
                "so a single reply that ran out cannot be asked again with more room. The run keeps the fixed limit")
NOT_AMONG = "this benchmark is not among those that are asked with escalating limits. The run keeps the fixed limit"
CONTINUED, ASKED_AGAIN, NONE = "continued", "asked_again", "none"
WHY = {CONTINUED: "Runner started this llama-server and every rung asked one item at a time with the same seed and sampler, so a re-ask with more room draws the same reply and goes on with it",
       "several_at_once": "the first rung asked several items at once. What a server computes for one reply then depends on the others beside it, so a re-ask, which is asked alone, is another draw",
       "attached": "Runner did not start this server and cannot know what else it was doing or whether it honours the seed, so a re-ask counts as another draw"}
# What a run's budgets are, which may be raised when a run is continued. Everything else in its settings has to stay.
BUDGETS = ("wall_seconds", "total_output_tokens")
# A reply that ran out can end in the middle of a character or of a tag that the server holds back. This many characters at its end are not compared.
SLACK = 16
RUNGS = "rungs"


def escalates(panel: Mapping[str, Any]) -> bool:
    return panel["benchmark"] in ESCALATES


def why_fixed(panel: Mapping[str, Any]) -> str:
    return MANY_REPLIES if panel["benchmark"] in lane.MANY_REPLIES else NOT_AMONG


def limits_of(request: Mapping[str, Any]) -> List[int]:
    """The reply limit of each rung: the first, times the factor each time, and the ceiling itself as the last."""
    limit, asked, found = request["limits"]["output_tokens_per_item"], request[FIELD], []
    while limit < asked["ceiling_tokens"]:
        found.append(limit)
        limit *= asked.get("factor", 2)
    return found + [asked["ceiling_tokens"]]


def named(request: Mapping[str, Any], panel: Mapping[str, Any]) -> Dict[str, Any]:
    """What a run's identity says about its reply limits."""
    first, asked = request["limits"]["output_tokens_per_item"], request[FIELD]
    return {"first_tokens": first, "factor": asked.get("factor", 2), "ceiling_tokens": asked["ceiling_tokens"],
            "limits": limits_of(request) if escalates(panel) else [first], "escalates": escalates(panel)}


def fixed(identity: Mapping[str, Any]) -> Dict[str, Any]:
    """For the report of a run that was asked to escalate on a benchmark that cannot: that it kept one limit, and why."""
    return {"escalates": False, "limits": [identity["limits"]["output_tokens_per_item"]], "why": why_fixed(lane.load_panel(identity["panel_id"]))}


def expected(request: Mapping[str, Any]) -> Tuple[str, str]:
    """(what a re-ask is in this setup, why). `request` can be a run's identity."""
    if request["server"]["mode"] != "managed":
        return ASKED_AGAIN, WHY["attached"]
    if request.get("concurrency", 1) > 1:
        return ASKED_AGAIN, WHY["several_at_once"]
    return CONTINUED, WHY[CONTINUED]


# One rung ------------------------------------------------------------------------------------

def _narrowed(whole: Mapping[str, Any], asks: List[Any]) -> Dict[str, Any]:
    """The panel of the items that a rung asks, in the panel's order. Without the digest of their rows."""
    places = {item: place for place, item in enumerate(whole["item_ids"])}
    if len(set(asks)) != len(asks) or not asks or any(item not in places for item in asks) or [places[item] for item in asks] != sorted(places[item] for item in asks):
        raise lane.HarnessError("a rung asks items that are not the panel's, or not in its order")
    return {name: [value[places[item]] for item in asks] if name in lane.PER_ITEM else value for name, value in whole.items()}


def part(home: Path, whole: Mapping[str, Any], asks: List[Any]) -> Tuple[Dict[str, Any], Optional[List[Dict[str, Any]]]]:
    """(the panel of the items that a rung asks, their rows where the lane writes the harness's dataset).

    The rows are read with the whole panel, which checks them against its pin. The part's own digest is then worked out from
    those rows, so that every later check of "the panel's rows" holds for the part as it does for a whole panel.
    """
    panel = _narrowed(whole, asks)
    if whole["harness"] != "evalscope":
        return panel, None
    rows = lane.read_rows(home, whole)
    if asks == whole["item_ids"]:
        return panel, rows
    chosen = [rows[whole["item_ids"].index(item)] for item in asks]
    if lcb.applies(whole):  # its rows stay in the harness's environment, and so does their digest
        key, source = lane._ROW_ID[whole["benchmark"]], home / "scorers" / whole["benchmark"] / whole["dataset"]["file"]
        done = subprocess.run([str(home / "venv/bin/python"), "-I", "-c", lcb.ROWS, str(source), key, json.dumps(asks)], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
        found = done.stdout.split()
        if done.returncode or len(found) != 2 or int(found[0]) != whole["dataset"]["rows"]:
            raise lane.HarnessError("the panel's data could not be read")
        panel["rows_sha256"] = found[1]
    else:
        panel["rows_sha256"] = hashlib.sha256("".join(map(lane._canonical_row, chosen)).encode()).hexdigest()
    return panel, chosen


def rung_request(request: Mapping[str, Any], limit: int, place: int) -> Dict[str, Any]:
    """The lane's request for one rung: this limit, the context that it needs, and after the first rung one item at a time.

    Its budgets are the lane's largest: the whole run's budget is handed to each rung as what is left of it, so that
    continuing with a larger budget does not make a rung another run.
    """
    first = request["limits"]["output_tokens_per_item"]
    rung = {name: value for name, value in request.items() if name != FIELD and (name != "concurrency" or not place)}
    rung["limits"] = {**request["limits"], "output_tokens_per_item": limit, **{name: lane.LIMITS[name][1] for name in BUDGETS}}
    if request["server"]["mode"] == "managed" and place:
        # As much more context as the limit is larger. llama-server rounds a slot's context up to a multiple of 256, and the lane
        # wants the exact figure confirmed, so a ceiling that is no such multiple is rounded up here.
        rung["server"] = {**request["server"], "context_tokens": -(-(request["server"]["context_tokens"] + limit - first) // 256) * 256}
    return rung


def ran_out(item: Mapping[str, Any]) -> bool:
    """A reply of the model that reached its limit before it ended. Only such an item is asked again."""
    return bool(item.get("model_reply") and item.get("hit_token_cap"))


def _folder(output: Path, limit: int) -> Path:
    return output / RUNGS / str(limit)


def _saved(folder: Path) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """(a rung's report, its run.json), each None if it is not there or cannot be read."""
    found: List[Optional[Dict[str, Any]]] = []
    for name in ("report.json", "run.json"):
        try:
            value = lane._load(folder / name)
        except (OSError, ValueError):
            value = None
        found.append(value if isinstance(value, dict) else None)
    return found[0], found[1]


def _complete(folder: Path) -> Optional[Dict[str, Any]]:
    """The report of a rung that asked and graded everything it had to, or None."""
    report, record = _saved(folder)
    if report and record and record.get("state") == "complete" and report.get("state") == "complete" and record.get("identity_sha256") == report.get("identity_sha256"):
        return report
    return None


def _spent(output: Path, limits: List[int], but: Optional[int] = None) -> Tuple[float, int]:
    """(wall seconds, output tokens) that the rungs have used, model loading and stopped attempts included. `but` leaves one rung out."""
    seconds, tokens = 0.0, 0
    for limit in limits:
        report, record = _saved(_folder(output, limit))
        if limit == but:
            continue
        seconds += sum(attempt.get("wall_seconds") or 0 for attempt in (record or {}).get("attempts") or [])
        tokens += ((report or {}).get("summary") or {}).get("output_tokens") or 0
    return seconds, tokens


# What the replies of two rungs show ------------------------------------------------------------

def _texts(private: Path, label: str, panel: Mapping[str, Any], confined: bool) -> Dict[Any, Tuple[str, str]]:
    """Item -> (the reply's text, its thinking) as a rung's own logs hold them. An item that cannot be read is left out, never guessed."""
    try:
        if lcb.applies(panel) and confined:  # the harness saw placeholders. The relay kept what the model wrote
            answers = sandbox.kept_answers(private / sandbox.REPLIES, sandbox.recorded_ids(private / sandbox.COLLECT, label, panel))
            kept = {said: sandbox._reply(answer["response"]) for said, answer in answers.items()}
            return {item: (kept[said]["text"], kept[said]["thinking"]) for item, said in zip(panel["item_ids"], panel["sent_sha256"]) if said in kept}
        work = private / "harness"
        if panel["harness"] == "evalscope":
            places, found = lane._places(panel, [{}] * len(panel["item_ids"])), {}
            for path in lane._native_files(work, "predictions", label, panel["benchmark"]):
                for row in lane._jsonl(path):
                    if (path.name, row.get("index")) in places and (row.get("model_output") or {}).get("choices"):
                        found[panel["item_ids"][places[path.name, row["index"]]]] = lane._reply(row)
            return found
        path = inspect_log.latest_log(work)
        log = inspect_log._read(path) if path else {}
        if panel["benchmark"] == bfcl.SINGLE_TURN:
            talks = {sample["id"]: bfcl.exchanges(sample) for sample in bfcl._samples(log)}
            return {item: lane._split(talk[-1]["reply"].get("content") or "") for item, talk in talks.items() if talk and talk[-1]["reply"]}
        return {sample["id"]: lane._split(sample["output"]["choices"][0]["message"].get("content") or "") for sample in inspect_log._finished(log)}
    except (OSError, ValueError, LookupError, TypeError, AttributeError, lane.HarnessError):
        return {}


def continues(earlier: Tuple[str, str], later: Tuple[str, str]) -> bool:
    """Whether a reply begins with the reply that ran out before it: the same thinking and text, as far as the earlier one got.

    The last characters of the earlier reply are not compared, and it has to hold more than those: an empty reply shows nothing.
    """
    (text, thinking), (more_text, more_thinking) = ((part.strip() for part in reply) for reply in (earlier, later))
    if text:  # it had finished thinking and begun its answer
        return more_thinking == thinking and len(text) > SLACK and more_text.startswith(text[:-SLACK])
    return len(thinking) > SLACK and more_thinking.startswith(thinking[:-SLACK])


# Adding the rungs up ---------------------------------------------------------------------------

def assemble(settings: Mapping[str, Any], whole: Mapping[str, Any], output: Path) -> Optional[Dict[str, Any]]:
    """Everything a run's report says, from the folders of its rungs alone. None while the first rung has no report.

    `settings` is the request or the run's identity. Used when a run ends and again when it is regraded, so a report that says
    anything else than its rungs do is found.
    """
    limits, metrics = limits_of(_as_request(settings)), lane.METRICS[whole["benchmark"]]
    label, confined = settings["model"]["label"], lcb.applies(whole) and lcb.confined(settings)
    latest: Dict[Any, Tuple[int, Dict[str, Any]]] = {}
    asked_at: Dict[Any, List[int]] = {item: [] for item in whole["item_ids"]}
    began: Dict[Any, bool] = {}
    rungs, reports, attempts, logs = [], [], [], {}
    before: Optional[Dict[Any, Tuple[str, str]]] = None
    again = same = repeated = 0
    waiting: Optional[int] = len(whole["item_ids"])  # how many items the next rung has to ask, or None if that is not known yet
    due = list(whole["item_ids"])  # which ones
    for place, limit in enumerate(limits):
        folder = _folder(output, limit)
        report, record = _saved(folder)
        done = _complete(folder)
        for attempt in (record or {}).get("attempts") or []:
            attempts.append({**attempt, "rung": limit})
        entry: Dict[str, Any] = {"limit": limit, "context_tokens": rung_request(_as_request(settings), limit, place)["server"].get("context_tokens"),
                                 "at_once": settings.get("concurrency", 1) if not place else 1,
                                 "state": "complete" if done else "incomplete" if record else "not_needed" if waiting == 0 else "not_asked_yet"}
        # A stopped rung's report says what it cost so far. Its replies count only on the first rung, which holds a row for every item:
        # on a later one, an item that it has not reached yet keeps the reply of the rung before.
        usable = done or (report if record and waiting else None)
        if usable:
            items = usable["items"]
            if [item["item_id"] for item in items] != due:  # each rung is a run of its own, so what joins them is checked here
                raise lane.HarnessError("the rung at %d tokens did not ask exactly the items whose reply ran out on the rung before it" % limit)
            texts = _texts(folder / "private", label, _narrowed(whole, [item["item_id"] for item in items]), confined)
            for item in items if done or not place else []:
                name = item["item_id"]
                if name in latest and ran_out(latest[name][1]):
                    repeated += latest[name][1].get("output_tokens") or 0
                if item.get("model_reply") and asked_at[name]:  # a reply to a re-ask: does it begin with the one that ran out?
                    again += 1
                    held = before is not None and name in before and name in texts and continues(before[name], texts[name]) \
                        and (item.get("output_tokens") or 0) >= (latest[name][1].get("output_tokens") or 0)
                    same += held
                    began[name] = began.get(name, True) and held
                latest[name] = (limit, item)
                asked_at[name].append(limit)
            before = texts
            summary = usable["summary"]
            entry.update(asked=len(items), ended=sum(bool(item.get("model_reply")) and not ran_out(item) for item in items), ran_out=sum(map(ran_out, items)),
                         output_tokens=summary["output_tokens"], generation_seconds=summary["generation_seconds"],
                         wall_seconds=round(sum(attempt.get("wall_seconds") or 0 for attempt in record["attempts"]), 3),
                         server_starts=sum(bool(attempt.get("asked")) for attempt in record["attempts"]),
                         identity_sha256=usable["identity_sha256"], report_sha256=lane._digest(usable))
            entry["without_a_reply"] = entry["asked"] - entry["ended"] - entry["ran_out"]
            so_far = [latest[item][1] for item in whole["item_ids"] if item in latest]
            # What the run would have scored had it stopped after this rung: the harness's grades of each item's latest reply so far.
            entry["scores_up_to_here"] = lane.summarize(so_far, metrics)["scores"] if done and len(so_far) == len(whole["item_ids"]) else None
            logs.update({"%s/%d/private/%s" % (RUNGS, limit, name): digest for name, digest in usable["native_logs"].items()})
            reports.append(usable)
        waiting = entry["ran_out"] if done else 0 if waiting == 0 else None
        due = [item["item_id"] for item in done["items"] if ran_out(item)] if done else []
        rungs.append(entry)
    if not reports or len(latest) != len(whole["item_ids"]):
        return None
    items = [{**latest[item][1], "reply_limit": latest[item][0], "asked_at": asked_at[item], "continued": began.get(item)} for item in whole["item_ids"]]
    settled = all(entry["state"] in ("complete", "not_needed") for entry in rungs)
    kind, why = expected(settings)
    section = {
        "escalates": True, "limits": limits,
        # Never "continued" on the setup's word alone: every re-asked reply has to have been read and to begin with the one before it.
        "re_asks": NONE if not again else CONTINUED if kind == CONTINUED and same == again else ASKED_AGAIN,
        "re_asks_expected": kind, "re_asks_why": why, "re_asks_checked": {"replies_asked_again": again, "began_with_the_earlier_reply": same},
        "rungs": rungs, "not_ended_at_the_ceiling": rungs[-1].get("ran_out", 0) if settled else None,
        "output_tokens": sum(entry.get("output_tokens") or 0 for entry in rungs), "output_tokens_asked_again": repeated,
        "generation_seconds": round(math.fsum(entry.get("generation_seconds") or 0 for entry in rungs), 3),
        "wall_seconds": round(math.fsum(entry.get("wall_seconds") or 0 for entry in rungs), 3), "server_starts": sum(entry.get("server_starts") or 0 for entry in rungs)}
    return {"items": items, "section": section, "settled": settled, "attempts": attempts, "native_logs": logs, "first": reports[0], "summary": lane.summarize(items, metrics)}


def _as_request(settings: Mapping[str, Any]) -> Dict[str, Any]:
    """A request, or a run's identity read as one, as far as the rungs' limits and contexts depend on it."""
    return {name: settings[name] for name in ("limits", "server", "model", FIELD, "concurrency") if name in settings}


def caveats(made: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """What is to be said beside the score of an escalated run, after the lane's own caveats."""
    section, items = made["section"], made["items"]
    found, left, checked = [], section["not_ended_at_the_ceiling"], section["re_asks_checked"]
    if left:
        found.append({"caveat": "replies_not_ended_at_the_ceiling", "items": left, "of": len(items),
                      "words": "%d of %d replies had not ended at the ceiling of %d tokens. They are not answered, and count as the harness graded what was there" % (
                          left, len(items), section["limits"][-1])})
    if section["re_asks_expected"] == CONTINUED and section["re_asks"] == ASKED_AGAIN:
        other = checked["replies_asked_again"] - checked["began_with_the_earlier_reply"]
        found.append({"caveat": "re_asks_did_not_continue", "items": other, "of": checked["replies_asked_again"],
                      "words": "%d of %d replies to a re-ask do not begin with the reply that ran out, or could not be read, although this setup should give the same reply again. "
                               "The run counts as asked again, not as continued" % (other, checked["replies_asked_again"])})
    return found


def _report(identity: Mapping[str, Any], whole: Mapping[str, Any], made: Mapping[str, Any], stopped: Optional[str]) -> Dict[str, Any]:
    """The whole run's report: the lane's fields, about each item's final reply, and the escalation beside them."""
    metrics, first, summary = lane.METRICS[whole["benchmark"]], made["first"], made["summary"]
    reason = stopped or ("finished" if made["settled"] else "stopped")
    if reason == "finished" and not summary["scores"]:
        reason = lane.RECORDED_TWICE if summary["duplicated"] else lane.TOO_MANY_WITHOUT_A_GRADE
    state = "complete" if reason == "finished" else "incomplete"
    if state != "complete":
        summary["scores"] = None
        if "without_a_grade" in summary:
            summary["without_a_grade"].update(counted_as_not_right=False, scores_if_all_were_right=None)
    report = {
        "report_version": lane.REPORT_VERSION, "state": state, "experimental": True, "evidence_tier": first["evidence_tier"], "publishable": False,
        "model_label": first["model_label"], "identity": dict(identity), "identity_sha256": lane._digest(identity),
        # The first rung's server. Each later rung had its own, with more context, and says so in its own folder.
        "requested_server": first["requested_server"], "reported_server": first["reported_server"],
        "thinking": {"requested": first["thinking"]["requested"], "verdict": lane.reasoning_verdict(first["reported_server"], summary)},
        "summary": summary, "items": made["items"], "attempts": made["attempts"],
        # About each item's final reply. What the rungs cost together is in the escalation section.
        "observed": evidence.observed(made["items"], metrics, lane._NON_BINARY, identity[FIELD]["ceiling_tokens"]) if summary["scores"] else None,
        "native_logs": made["native_logs"], FIELD: made["section"],
        **lane.diagnostic_mark(whole["benchmark"]), **lcb.where(identity), **lcb.integrity(identity)}
    said = (lane.caveats(summary) + caveats(made)) if summary["scores"] else []
    if said:
        report["caveats"] = said
    if reason in (lane.TOO_MANY_WITHOUT_A_GRADE, lane.RECORDED_TWICE):
        report["no_score"] = lane.no_score(summary, reason)
    if state != "complete" and reason not in (lane.TOO_MANY_WITHOUT_A_GRADE, lane.RECORDED_TWICE):
        report[FIELD]["stopped_by"] = reason  # as the stopped rung's last attempt ended, or the budget that ran out between two rungs
    return report


# Run -------------------------------------------------------------------------------------------

def _without_budgets(identity: Mapping[str, Any]) -> Dict[str, Any]:
    return {**identity, "limits": {name: value for name, value in identity["limits"].items() if name not in BUDGETS}}


def run_locked(request: Dict[str, Any], output: Path, cache: Path, resume: bool, say: Callable[[str], None], poll_seconds: float,
               beside_others: bool = False) -> Dict[str, Any]:
    """Run or continue a request that names escalating reply limits. Called with the lane's locks held."""
    whole = lane.load_panel(request["panel"])
    if not escalates(whole):  # one fixed limit, as without the field. The run's identity and report say that it was asked for, and why not
        return lane._run_locked(request, output, cache, resume, say, poll_seconds, beside_others)
    if lcb.request_problem(request, whole):
        raise lane.HarnessError(lcb.request_problem(request, whole))
    record_path = output / "run.json"
    previous = lane._load(record_path) if record_path.is_file() else None
    if previous and not resume:
        raise lane.HarnessError("this folder already holds a run; pass --resume to continue it, or choose a new folder")
    if resume and not previous:
        raise lane.HarnessError("there is no earlier run to resume in this folder")
    if previous and previous["state"] == "complete":
        raise lane.HarnessError("this run is already complete")
    spec = lane.harness_pins(lane.load_pins(), whole["harness"])
    home = lane.harness_home(spec, cache)
    identity = lane._identity(request, whole, lane._verified(home, spec, whole, cache, request), None)
    if previous and _without_budgets(previous["identity"]) != _without_budgets(identity):  # only the budgets may be raised
        changed = sorted(name for name in identity if _without_budgets(previous["identity"]).get(name) != _without_budgets(identity)[name])
        raise lane.HarnessError("the earlier run used a different %s; start a new folder" % ", ".join(changed))
    limits = limits_of(request)
    record = {"identity": identity, "identity_sha256": lane._digest(identity), "state": "incomplete", "attempts": (previous or {}).get("attempts", [])}
    write_json_atomic(str(record_path), record)
    asks, stopped = list(whole["item_ids"]), None
    try:
        with lane._Stop() as stop:
            for place, limit in enumerate(limits):
                folder = _folder(output, limit)
                report = _complete(folder)
                if not report:
                    (used_seconds, used_tokens), (seconds, tokens) = _spent(output, limits), _spent(output, limits, but=limit)
                    # What this rung may use: the run's budget less what the other rungs used. Its own earlier attempts count in the lane.
                    left = {"wall_seconds": request["limits"]["wall_seconds"] - seconds, "total_output_tokens": request["limits"]["total_output_tokens"] - tokens}
                    # A budget that is used up starts no server. The run stays as it is, and goes on when it is continued with a larger one.
                    stopped = stop.reason or ("wall_time_limit" if used_seconds >= request["limits"]["wall_seconds"] else
                                              "output_token_limit" if used_tokens >= request["limits"]["total_output_tokens"] else None)
                    if stopped:
                        break
                    folder.mkdir(parents=True, exist_ok=True)
                    say("reply limit %d: %d of %d items" % (limit, len(asks), len(whole["item_ids"])))
                    names = {"limit": limit, "of": identity[FIELD]["limits"], "asks": asks}
                    report = lane._run_locked(rung_request(request, limit, place), folder, cache, (folder / "run.json").is_file(), say, poll_seconds, beside_others,
                                              rung={"asks": asks, "left": left, "names": names})
                    if report["state"] != "complete":
                        stopped = report["attempts"][-1]["outcome"]
                        break
                asks = [item["item_id"] for item in report["items"] if ran_out(item)]
                if not asks:
                    break
    finally:
        made = assemble(request, whole, output)
        record["attempts"] = made["attempts"] if made else [{**attempt, "rung": limit} for limit in limits for attempt in (_saved(_folder(output, limit))[1] or {}).get("attempts") or []]
        write_json_atomic(str(record_path), record)
    if not made:
        raise lane.HarnessError("the first rung left no report")
    report = _report(identity, whole, made, stopped)
    record["state"] = report["state"]
    write_json_atomic(str(output / "report.json"), report)
    write_json_atomic(str(record_path), record)
    return report


# Offline regrading -----------------------------------------------------------------------------

def regrade(output: Path, cache: Path, report: Mapping[str, Any], model_code_on_this_machine: bool) -> Dict[str, Any]:
    """Grade the saved replies of every rung again, and compare the grades of each item's final reply.

    First the report has to be what its rungs' folders say: the same items, counts, rungs and what the re-asks were.
    Then each rung is regraded as any run of the lane is, with all of that regrade's own checks.
    """
    identity = report["identity"]
    whole = lane.load_panel(identity["panel_id"])
    if lane._digest(whole) != identity["panel_sha256"]:
        raise lane.RescoreError("the panel changed since the run", lane.REGRADE_NOT_RUN)
    problem = lcb.request_problem(identity, whole) or lcb.regrade_problem(identity, whole, model_code_on_this_machine)  # before anything else: a regrade runs the saved programs again
    if problem:
        raise lane.RescoreError(problem, lane.REGRADE_NOT_RUN)
    metrics, benchmark = lane.METRICS[whole["benchmark"]], whole["benchmark"]
    spec = lane.harness_pins(lane.load_pins(), whole["harness"])
    with lane._regrade_step(lane.REGRADE_NOT_RUN):
        if lane._verified(lane.harness_home(spec, cache), spec, whole, cache, identity) != identity["harness"]:
            raise lane.HarnessError("the prepared harness is not the one that produced this run")
    reads_as = lane.REGRADE_CONTRADICTED if lane._made_by_this_code(identity, whole) else lane.REGRADE_NOT_RUN
    with lane._regrade_step(reads_as):
        made = assemble(identity, whole, output)
        if not made:
            raise lane.HarnessError("the folders of its rungs do not hold every item")
    try:
        saved = lane._load(output / "run.json")
    except (OSError, ValueError):
        saved = {}
    if lane._digest(saved.get("identity")) != lane._digest(identity) or report["identity_sha256"] != lane._digest(identity) or saved.get("state") != "complete":
        raise lane.RescoreError("the report is not what this run left behind: run.json holds other settings, or does not say that the run was completed", lane.REGRADE_CONTRADICTED)
    again = _report(identity, whole, made, None)
    if any(lane._digest(again.get(name)) != lane._digest(report.get(name)) for name in ("items", FIELD, "caveats", "native_logs", "attempts", "state")) \
            or not evidence.same(again["summary"], report["summary"]) or not evidence.same(again["observed"], report.get("observed")):
        if reads_as == lane.REGRADE_NOT_RUN:
            raise lane.RescoreError("the report does not say what this version of Runner reads from the folders of its rungs, and another version made the run, so this one cannot check it", reads_as)
        raise lane.RescoreError("the report does not say what the folders of its rungs say, so it was edited", reads_as)
    results = {entry["limit"]: lane._regrade(_folder(output, entry["limit"]), cache, model_code_on_this_machine) for entry in report[FIELD]["rungs"] if entry["state"] == "complete"}
    final = {item["item_id"]: item["reply_limit"] for item in report["items"]}
    official = any("authors_scorer" in found for result in results.values() for found in result["metrics"].values())
    comparison = {}
    for metric in metrics:
        first = [(item["scores"] or {}).get(metric) for item in report["items"]]
        held = [value for value in first if value is not None]
        comparison[metric] = {"run": math.fsum(held) / len(first) if metric in lane._CONTINUOUS else int(sum(held))}
        for name in ("harness_regrade_mismatches", *(["authors_scorer_mismatches"] if official else [])):
            comparison[metric][name] = [item for item in whole["item_ids"] if item in results[final[item]]["metrics"][metric][name]]
        if official:  # pass or fail, so another grade for an item is the other grade
            comparison[metric]["authors_scorer"] = int(sum(held)) + int(sum(1 - 2 * value for item, value in zip(whole["item_ids"], first) if item in comparison[metric]["authors_scorer_mismatches"]))
    # An item that a rung's regrade could not grade again matters here only if that rung holds its final reply.
    unread = {name: reason for limit, result in results.items() for name, reason in (result.get(lane.NOT_REGRADABLE) or {}).items()
              if name in {str(item) for item, place in final.items() if place == limit}}
    result = {"rescore_version": lane.RESCORE_VERSION, **lane.diagnostic_mark(benchmark), "identity_sha256": report["identity_sha256"], "report_sha256": lane._digest(report),
              "items": len(report["items"]), "model_server_used": False, **lcb.where(identity), **lcb.integrity(identity), "metrics": comparison,
              **({"without_a_grade": {"items": sum(item["scores"] is None for item in report["items"])}} if any(item["scores"] is None for item in report["items"]) else {}),
              "authors_scorer_commit": spec["scorers"][benchmark]["commit"] if official else None,
              "harness_regrade_identical": not any(found["harness_regrade_mismatches"] for found in comparison.values()),
              "authors_scorer_identical": not any(found["authors_scorer_mismatches"] for found in comparison.values()) if official else None,
              # Every rung was graded again. Only the grades of final replies are compared above: the others are of replies that were asked again.
              FIELD: {"rungs_regraded": sorted(results)}, **({lane.NOT_REGRADABLE: unread} if unread else {})}
    write_json_atomic(str(output / "rescore.json"), result)
    return result
