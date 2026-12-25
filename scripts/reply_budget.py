#!/usr/bin/env python3
"""How much of a model's score on a benchmark depends on how many tokens a reply may take? (experimental)

  python3 scripts/reply_budget.py plan   --model spark-x2.6-4b --panels gpqa-diamond-50-v1
  python3 scripts/reply_budget.py run    --model spark-x2.6-4b --panels gpqa-diamond-50-v1 --limits 8192,16384,32768
  python3 scripts/reply_budget.py report --output budget-runs/spark-x2.6-4b-q4_k_m
  python3 scripts/reply_budget.py report --runs runs/gpqa-8k runs/gpqa-16k --output budget

A ladder is one model asked the same questions under several reply limits, each limit a run of its own through the
public benchmark lane, as the index run asks them: thinking on, the makers' sampler, one seed. `run` asks every rung and
writes the report; the same command again continues a stopped ladder. `report` reads finished runs and asks no model.

Nothing here writes a prompt, reads a reply or grades. A rung's score, its interval and its counts are the index run's
own reading of the lane's report (capability_index.component_result), which rungs may be paired is the lane's rule
(public_harness_compare.unfair), and the interval of a difference is the one setup effects uses (paired_difference,
exact_margin). This command sets the rungs side by side, works out what smaller limits would have scored from a run's
token counts as the index report does, and says the result in words.
See docs/reply_budget.md.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "python/runner-core/src")]
import capability_index as index  # noqa: E402 - the model presets, the pinned server, one panel through the lane, and how a run is read
import reply_budget_html  # noqa: E402
import setup_effects as effects  # noqa: E402 - which index component asks a benchmark, the draft rules, the exact check of a paired difference
from infergrade import index_components as rules  # noqa: E402
from infergrade import paired_difference as paired  # noqa: E402
from infergrade import public_harness as lane  # noqa: E402
from infergrade import public_harness_compare as pair  # noqa: E402
from infergrade.atomic_json import write_json_atomic  # noqa: E402
from infergrade.process_locks import file_lock  # noqa: E402

VERSION = "infergrade.reply_budget.experimental_1"
RECORD, REPORT = "budget-run.json", "budget-report"
LOWEST, HIGHEST = 64, lane.LIMITS["output_tokens_per_item"][1]  # what the index run takes as a reply limit
# What may differ between two rungs: the limit, what the lane works out from it, the context that the index sizes for it, and how
# many questions were asked at once. That number changes which replies are drawn, not what they are drawn from: two rungs are then
# two draws, as two rungs asked several at once already are, and the report says so from the replies themselves.
MAY_DIFFER = ("generation.max_tokens", "limits.output_tokens_per_item", "limits.total_output_tokens", "limits.wall_seconds", "server.context_tokens", "concurrency")
SCOPE = ("This is not a capability score and not a recommendation of a reply limit. A result holds for this model file, this sampler, "
         "this seed and these questions.")
REACHED = ("The score among the replies that reached an answer is a diagnostic. It is biased by which questions got answered: the replies "
           "that ran out are not a random part of the questions, so it is not the score that a larger limit would give.")
DERIVED = ("A derived point is worked out from one run's token counts, as the index report does: what was earned by the replies that ended "
           "within that many tokens. No model was asked at that limit. It cannot see a cut-off reply that the harness grades right all the "
           "same, and it says nothing above the run's own limit.")
INTERVAL = ("An interval treats the questions as a random draw from questions like them. Where two rungs hold the same replies it covers the "
            "choice of questions alone; where they are separate draws it also holds the luck of both.")
MANY_AT_ONCE = ("Questions were asked several at once (%s). The benchmark runner's guide says that replies are then not reproducible from the seed, so two "
                "rungs are two draws, and a derived point need not be what a run at that limit scores.")
FEW_CHECKED = 10  # below this many replies that could be checked, "the same replies" rests on little, and the report says so
THINKING_UNIT = "A run records the characters of a reply's thinking text, not its tokens."


class BudgetError(RuntimeError):
    """The message is for the person at the terminal."""


# What can be asked ------------------------------------------------------------------------------------------

def supported(panel: str) -> Tuple[str, Dict[str, Any]]:
    """(the index component that asks this panel's benchmark, the pinned panel), or the reason why it has no ladder.

    A ladder needs one reply for each question, because a limit bounds a reply. Where one item is many replies, such as a
    conversation or a SciCode problem, the lane records lengths for the whole item, draws no curve and refuses its own
    curve check, so nothing could be said per limit.
    """
    pinned = lane.load_panel(panel)
    component = effects.component_of(pinned["benchmark"])
    spec = index.COMPONENTS[component] if component else {}
    if pinned["benchmark"] in lane.MANY_REPLIES or spec.get("conversations") or spec.get("clustered") or spec.get("no_limit_curve"):
        unit = index.unit_of(component) if component else "item"
        raise BudgetError("%s has no ladder: one %s of %s is many replies, the limit bounds each of them, and the lane records lengths for the whole %s only" % (
            panel, unit, spec.get("name", pinned["benchmark"]), unit))
    if not component:
        raise BudgetError("%s is not a benchmark the index run has settings for" % panel)
    return component, pinned


def ladder(component: str, given: Optional[str]) -> List[int]:
    """The reply limits of one benchmark: the given ones, or the index's own.

    Where the index asks a benchmark with escalating limits, its own are those limits: the first, twice that, and so on to the
    last, each here as a run of its own with that one fixed limit. Where the index has one fixed limit, they are that limit
    with half and double of it.
    """
    spec = index.COMPONENTS[component]
    own, ceiling = spec["reply"], spec.get("reply_ceiling")
    if given is None and ceiling:
        factor, limits = (index.DEFINITION.get("reply_limits") or {}).get("factor", 2), []
        while own < ceiling:
            limits.append(own)
            own *= factor
        return [limit for limit in (*limits, ceiling) if LOWEST <= limit <= HIGHEST]
    if given is None:
        return sorted({limit for limit in (own // 2, own, own * 2) if LOWEST <= limit <= HIGHEST})
    try:
        limits = sorted({int(word.replace("_", "")) for word in given.split(",") if word.strip()})
    except ValueError:
        limits = []
    if not limits or not all(LOWEST <= limit <= HIGHEST for limit in limits):
        raise BudgetError("--limits takes reply limits in tokens from %d to %s, such as 8192,16384,32768" % (LOWEST, format(HIGHEST, ",")))
    return limits


def chosen(args: argparse.Namespace) -> Dict[str, Dict[str, Any]]:
    """The panels of this call with their component and their ladder. One panel for each benchmark."""
    found: Dict[str, Dict[str, Any]] = {}
    for panel in [name.strip() for name in args.panels.split(",") if name.strip()]:
        component, _ = supported(panel)
        twice = [other for other, one in found.items() if one["component"] == component]
        if twice:
            raise BudgetError("%s and %s are the same benchmark. Give one panel of each" % (twice[0], panel))
        found[panel] = {"component": component, "limits": ladder(component, args.limits)}
    if not found:
        raise BudgetError("--panels names no panel")
    return found


# Reading one rung -------------------------------------------------------------------------------------------

def questions_of(report: Mapping[str, Any], spec: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """One row for each question, as the index run reads a reply, with what the lane recorded of its thinking and its text."""
    answered = [item for item in report["items"] if "output_tokens" in item]
    return [{"id": row["group"], "points": row["points"], "tokens": row["tokens"], "ran_out": row["cut_off"],
             "thinking_characters": item.get("reasoning_characters") or 0, "empty": bool(item.get("empty_answer")), "reply": item.get("reply_sha256")}
            for row, item in zip(index.replies_of(report, spec), answered)]


def derived(rows: Sequence[Mapping[str, Any]], limit: int, continuous: bool) -> Dict[str, Any]:
    """What a run's replies would have scored under a smaller limit: a reply counts only if it ended within it. The index report's rule."""
    kept = [row["points"] if not row["ran_out"] and row["tokens"] <= limit else 0.0 for row in rows]
    points, ended = math.fsum(kept), sum(not row["ran_out"] and row["tokens"] <= limit for row in rows)
    if continuous:
        interval = index.spread_interval(*index.mean_and_error({str(place): (value, 1) for place, value in enumerate(kept)}), len(rows))
    else:
        interval = index.wilson(points, len(rows))
    return {"limit": limit, "points": round(points, 9), "share": points / len(rows), "interval": list(interval), "reached_an_answer": ended, "ran_out": len(rows) - ended}


def nearest_rank(ordered: Sequence[float], share: float) -> Optional[float]:
    return ordered[max(0, math.ceil(share * len(ordered)) - 1)] if ordered else None


def read_rung(component: str, panel: str, folder: Path, limit: Optional[int] = None) -> Dict[str, Any]:
    """One rung from its run folder. A run that is not finished and regraded is a rung without a score, with the reason."""
    spec = index.COMPONENTS[component]
    rung: Dict[str, Any] = {"limit": limit, "state": "not_run", "folder": str(folder), "reason": None}
    saved = folder / "report.json" if (folder / "report.json").is_file() else folder / "run.json"
    if not saved.is_file():
        return rung
    try:
        record = json.loads(saved.read_text(encoding="utf-8"))
        identity = record["identity"]
        rung["limit"] = identity["limits"]["output_tokens_per_item"]
        if identity["panel_id"] != panel:
            return {**rung, "state": "refused", "reason": "its saved run asked %s" % identity["panel_id"]}
        answered = (record.get("summary") or {}).get("graded")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {**rung, "state": "refused", "reason": "it holds no readable run of the public benchmark lane"}
    try:
        report = pair.load(folder)  # complete, regraded, and its summary is the one its items give
    except lane.HarnessError as error:
        unfinished = record.get("state") != "complete"
        return {**rung, "state": "not_finished" if unfinished else "refused",
                "reason": "the run is not finished%s. The same command continues it" % (
                    "" if answered is None else " (%s of %s answered)" % (answered, index.scheduled(lane.load_panel(panel)))) if unfinished else str(error)}
    except (KeyError, TypeError, AttributeError, IndexError, ValueError):
        return {**rung, "state": "refused", "reason": "its report is not one that the public benchmark lane wrote"}
    one = index.component_result(component, panel, folder, {})
    if one.get("problem") or one["score"] is None:
        return {**rung, "state": "refused", "reason": one.get("problem") or "the index run reads no score from it"}
    rows = questions_of(report, spec)
    tokens, thinking = sorted(row["tokens"] for row in rows), sorted(row["thinking_characters"] for row in rows)
    out = [row for row in rows if row["ran_out"]]
    count, seen = one["questions"], report.get("reported_server") or {}
    rung.update(
        state="measured", questions=count, score=one["score"], interval=list(one["interval"]), passed=one.get("passed"),
        interval_from=one.get("interval_from") or "Wilson's interval for a share",
        ran_out=one["cut_off"], ran_out_while_thinking=sum(row["empty"] and row["thinking_characters"] > 0 for row in out), ran_out_and_scored=one["cut_off_and_passed"],
        reached_an_answer=one["ended"], reached_and_scored=one["ended_points"], score_among_reached=one["ended_points"] / one["ended"] if one["ended"] else None,
        tokens={"median": one["median_tokens"], "p90": nearest_rank(tokens, 0.9), "longest": tokens[-1], "total": one["output_tokens"], "per_question": one["output_tokens"] / count},
        thinking={"replies_with_thinking": one.get("replies_with_thinking"), "characters_median": thinking[len(thinking) // 2], "characters_total": sum(thinking),
                  "inside_answers": one["thinking_in_answers"], "verdict": one.get("thinking")},
        seconds={"wall": one["wall_seconds"], "per_question": one["wall_seconds"] / count if one["wall_seconds"] else None, "generation": one.get("generation_seconds")},
        tokens_per_second=one.get("tokens_per_second"), context_tokens=identity["server"].get("context_tokens") or seen.get("context_tokens_per_slot"),
        at_once=identity.get("concurrency", 1), seed=(identity.get("generation") or {}).get("seed"), protocol=identity.get("protocol"),
        model={"label": identity["model"].get("label"), "sha256": identity["model"].get("sha256")}, regrade=one.get("regrade"), index_remarks=one.get("remarks") or [])
    rung["_report"], rung["_rows"] = report, rows
    return rung


# Two rungs on the same questions ------------------------------------------------------------------------------

def differs_otherwise(first: Mapping[str, Any], second: Mapping[str, Any]) -> Optional[str]:
    """What two runs differ in beside the reply limit, the context sized for it and the number asked at once, by the lane's own
    rule, or None.

    The lane also compares the context and the slots that each server reported. Here they may differ, so they are left out of that
    look; every other value that the servers reported, and every other setting, has to be the same.
    """
    def without_context(report: Mapping[str, Any]) -> Dict[str, Any]:
        return {**report, "reported_server": {**(report.get("reported_server") or {}), "context_tokens_per_slot": None, "slots": None}}

    return pair.unfair(without_context(first), without_context(second), MAY_DIFFER)


def sign_test(up: int, down: int) -> float:
    """The exact two-sided sign test (McNemar's exact test) on the questions whose grade changed: the chance of a split at least
    this uneven if a change were as likely up as down. It uses nothing but those questions, so it is stricter than the interval
    and than exact_margin's check, which also count the questions that did not change: 4 up and none down is p = 0.125 here."""
    changed = up + down
    if not changed:
        return 1.0
    return min(1.0, 2 * sum(math.comb(changed, k) for k in range(min(up, down) + 1)) / 2 ** changed)


def told_apart(found: Mapping[str, Any]) -> Optional[str]:
    """"gain" or "loss" where a pair's difference is told apart from no change by the interval, by the exact check and, for right-or-wrong
    grades, by the sign test as well: the sentence says no more than the strictest of them supports."""
    test = found.get("sign_test")
    return found["change"] if found["change"] and (test is None or test["p_value"] <= test["needed"]) else None


def level_words(level: float) -> str:
    return "%s%%" % ("%.1f" % (100 * level)).rstrip("0").rstrip(".")


def between(low: Mapping[str, Any], high: Mapping[str, Any], spec: Mapping[str, Any], margin: float, alpha: float) -> Dict[str, Any]:
    """The larger limit minus the smaller, question by question, and whether the larger limit continued the same replies."""
    found: Dict[str, Any] = {"from": low["limit"], "to": high["limit"], "state": "refused", "reason": None}
    try:
        problem = differs_otherwise(low["_report"], high["_report"])
        changes = pair.changes(low["_report"]["items"], high["_report"]["items"], spec["metric"])
    except lane.HarnessError as error:
        problem, changes = str(error), {}
    except (KeyError, TypeError, AttributeError, IndexError, ValueError):
        problem, changes = "a report is not one that the public benchmark lane wrote", {}
    if problem:
        return {**found, "reason": problem}
    values = [change for (change,) in changes.values()]
    gained, lost = [name for name, (change,) in changes.items() if change > 0], [name for name, (change,) in changes.items() if change < 0]
    check = None
    if spec.get("continuous"):  # scores from 0 to 1: whole questions are resampled, with half the error rate, as the lane does
        answer = paired.compare_groups(changes, margin, alpha)
        how, change = "resampling whole questions", answer["change_detected"]
    else:
        answer = paired.compare(len(gained), len(lost), len(values), margin, alpha)
        check = effects.exact_check(answer, margin, alpha)  # it can only take a gain or a loss back
        how, change = "Tango's score interval for paired right-or-wrong answers", check["change"]
    # What the smaller limit did to each reply, and what became of it under the larger one.
    pairs = list(zip(low["_rows"], high["_rows"], values))
    out = [(a, b, change_) for a, b, change_ in pairs if a["ran_out"]]
    ended = [(a, b, change_) for a, b, change_ in pairs if not a["ran_out"]]
    same = sum(a["reply"] == b["reply"] and a["tokens"] == b["tokens"] and a["thinking_characters"] == b["thinking_characters"] for a, b, _ in ended)
    # A reply that ran out and is continued can only be longer, with at least as much thinking. Anything else is another reply.
    other = sum(b["tokens"] < a["tokens"] or b["thinking_characters"] < a["thinking_characters"] for a, b, _ in out)
    differ = len(ended) - same + other
    below = derived(high["_rows"], low["limit"], bool(spec.get("continuous")))
    unlike = [(a, b) for a, b in zip(low["_rows"], high["_rows"])
              if abs(a["points"] - (b["points"] if not b["ran_out"] and b["tokens"] <= low["limit"] else 0.0)) > 1e-9]
    unseen = sum(a["ran_out"] and a["points"] > 0 for a, _ in unlike)
    found.update(
        state="compared", reason=None, questions=len(values), score={"from": low["score"], "to": high["score"]},
        difference_points=100 * answer["difference"], interval_points=[100 * end for end in answer["interval"]] if answer["interval"] else None,
        level=answer["confidence"], interval_from=how, no_interval_because=answer.get("withheld_because"), change=change,
        exact_check={"needed": check["needed"], "p_value": check["change_p_value"], "confirms": check["change"] is not None} if check and answer["change_detected"] else None,
        gained=len(gained), lost=len(lost), flipped={"gained": gained, "lost": lost},
        # For right-or-wrong grades: the exact sign test on the questions that changed, two-sided, at the same error rate.
        sign_test=None if spec.get("continuous") else {"p_value": sign_test(len(gained), len(lost)), "needed": alpha},
        ran_out_at_the_smaller_limit={"questions": len(out), "ended_at_the_larger": sum(not b["ran_out"] for _, b, _ in out),
                                      "gained": sum(change_ > 0 for _, _, change_ in out), "lost": sum(change_ < 0 for _, _, change_ in out), "cannot_be_the_same_reply": other},
        ended_at_the_smaller_limit={"questions": len(ended), "same_reply": same, "another_reply": len(ended) - same,
                                    "gained": sum(change_ > 0 for _, _, change_ in ended), "lost": sum(change_ < 0 for _, _, change_ in ended)},
        # True: every reply that could be checked is the same reply. None: no reply had ended at the smaller limit, so nothing shows it.
        replies_repeat=False if differ else True if ended else None, at_once=[low["at_once"], high["at_once"]],
        derived_check={"limit": low["limit"], "from": high["limit"], "derived_points": below["points"], "derived_share": below["share"],
                       "measured_points": round(math.fsum(row["points"] for row in low["_rows"]), 9), "measured_share": low["score"],
                       "questions_that_differ": len(unlike), "cut_off_and_scored_all_the_same": unseen, "another_reply": len(unlike) - unseen, "matches": not unlike})
    found["words"] = pair_words(found, spec)
    return found


def tokens(value: Any) -> str:
    return format(value, ",")


def percent(value: Optional[float]) -> str:
    return "-" if value is None else "%.1f%%" % (100 * value)


def of_them(count: int, whole: int) -> str:
    return "all %d" % whole if count == whole and whole > 1 else "none" if not count else "%d" % count


def pair_words(found: Mapping[str, Any], spec: Mapping[str, Any]) -> List[str]:
    """One pair in sentences: the difference, where it came from, whether the replies are the same ones, and derived against measured."""
    out, ended, check = found["ran_out_at_the_smaller_limit"], found["ended_at_the_smaller_limit"], found["derived_check"]
    low, high = tokens(found["from"]), tokens(found["to"])
    said = ["From %s to %s tokens: %s" % (low, high, difference_words(found))]
    if out["questions"]:
        said.append("Of the %d replies that had run out at %s, %s ended at %s%s." % (
            out["questions"], low, of_them(out["ended_at_the_larger"], out["questions"]), high,
            ", and %s" % ("%d scored higher%s" % (out["gained"], " and %d lower" % out["lost"] if out["lost"] else "") if spec.get("continuous") else
                          "%d became right%s" % (out["gained"], " and %d wrong" % out["lost"] if out["lost"] else ""))))
    else:
        said.append("No reply had run out at %s." % low)
    if ended["questions"]:
        flips = ended["gained"] + ended["lost"]
        said.append("Of the %d that had ended, %s the same reply at %s (same text, same length, same thinking)%s." % (
            ended["questions"], "%s are" % of_them(ended["same_reply"], ended["questions"]) if ended["same_reply"] != 1 else "1 is", high,
            "; %d changed %s (%d up, %d down), which more room cannot explain: it is another draw" % (
                flips, "score" if spec.get("continuous") else "grade", ended["gained"], ended["lost"]) if flips else ""))
    if out["cannot_be_the_same_reply"]:
        one = out["cannot_be_the_same_reply"] == 1
        said.append("%d of the replies that had run out %s shorter at %s than at %s, so %s another reply too." % (
            out["cannot_be_the_same_reply"], "is" if one else "are", high, low, "it is" if one else "they are"))
    if found["at_once"][0] != found["at_once"][1]:
        said.append("The smaller limit was asked %d at once and the larger %d, so nothing but the seed ties their replies together." % tuple(found["at_once"]))
    said.append({True: "Every reply that could be checked is the same under the larger limit, so the difference comes from the replies that had run out.",
                 False: "These two runs are in part separate draws, so part of the difference is the luck of the draw.",
                 None: "No reply had ended at the smaller limit, so nothing shows whether the larger limit continued the same replies."}[found["replies_repeat"]])
    said.append("Derived against measured at %s: the run at %s says %s, the run at %s scored %s. %s" % (
        low, high, percent(check["derived_share"]), low, percent(check["measured_share"]),
        "They agree on every question." if check["matches"] else "They differ on %d question%s: %s." % (
            check["questions_that_differ"], "" if check["questions_that_differ"] == 1 else "s", " and ".join(
                ["%d cut-off repl%s scored all the same, which token counts cannot show" % (check["cut_off_and_scored_all_the_same"], "y" if check["cut_off_and_scored_all_the_same"] == 1 else "ies")]
                * bool(check["cut_off_and_scored_all_the_same"]) + ["on %d the reply was not the same reply" % check["another_reply"]] * bool(check["another_reply"])))))
    return said


def difference_words(found: Mapping[str, Any]) -> str:
    """"+12.0 points (95% interval +2.0 to +22.0) on the same 50 questions", and whether that is told apart from no change."""
    if found["interval_points"] is None:
        return "%+.1f points on the same %d questions, with no interval: %s." % (found["difference_points"], found["questions"], found["no_interval_because"] or "too few scores changed")
    words = "%+.1f points (%s interval %+.1f to %+.1f) on the same %d questions" % (
        found["difference_points"], level_words(found["level"]), found["interval_points"][0], found["interval_points"][1], found["questions"])
    if told_apart(found):
        return words + "."
    if found["change"]:  # the interval and the exact check say a change, and the sign test on the questions that changed does not
        check = found.get("exact_check") or {}
        return words + ". The interval%s would call that a %s. An exact sign test on the %d question%s whose grade changed (%d up, %d down) gives p = %.3f, and %.2f is needed, so by the stricter test it is not told apart from no change." % (
            " and the exact check (p = %.3f, and %.3f is needed)" % (check["p_value"], check["needed"]) if check.get("p_value") is not None else "",
            "rise" if found["change"] == "gain" else "fall", found["gained"] + found["lost"], "" if found["gained"] + found["lost"] == 1 else "s",
            found["gained"], found["lost"], found["sign_test"]["p_value"], found["sign_test"]["needed"])
    taken_back = found["exact_check"] and not found["exact_check"]["confirms"]
    return words + (". The interval alone would say a change; the exact check does not confirm it (p = %.3f, and %.3f is needed)." % (
        found["exact_check"]["p_value"], found["exact_check"]["needed"]) if taken_back else ", which is not told apart from no change.")


# One benchmark ------------------------------------------------------------------------------------------------

def ran_out_words(rung: Mapping[str, Any], first: bool) -> str:
    count = rung["ran_out"]
    return "%s of %d replies ran out" % ("none" if not count else "%d" % count, rung["questions"]) if first else "no reply ran out" if not count else "%d ran out" % count


def conclusion(rungs: Sequence[Mapping[str, Any]], pairs: Sequence[Mapping[str, Any]], below: Sequence[Mapping[str, Any]]) -> str:
    """What the ladder showed, in plain words. No limit is recommended."""
    have = [rung for rung in rungs if rung["state"] == "measured"]
    if not have:
        return "No rung has a finished run yet."
    said = ["At %s tokens %s and the score was %s." % (tokens(have[0]["limit"]), ran_out_words(have[0], True), percent(have[0]["score"]))]
    for rung, found in zip(have[1:], pairs):
        start = "At %s tokens %s" % (tokens(rung["limit"]), ran_out_words(rung, False))
        if found["state"] != "compared":
            said.append("%s and the score was %s. The two runs are not compared question by question: %s." % (start, percent(rung["score"]), found["reason"]))
            continue
        moved = "rose to" if found["difference_points"] > 0 else "fell to" if found["difference_points"] < 0 else "stayed at"
        if found["interval_points"] is None:
            inside = "difference %+.1f points on the same %d questions, with no interval" % (found["difference_points"], found["questions"])
        else:
            inside = "difference %+.1f points, %s interval %+.1f to %+.1f on the same %d questions" % (
                found["difference_points"], level_words(found["level"]), found["interval_points"][0], found["interval_points"][1], found["questions"])
            inside += "" if told_apart(found) else "; not told apart from no change"
        said.append("%s, and the score %s %s (%s)." % (start, moved, percent(rung["score"]), inside))
    if len(have) == 1:
        said.append("No other limit was measured, so what more budget gains is not known.")
    else:
        said.append("More budget than %s tokens was not measured." % tokens(have[-1]["limit"]))
    if below:
        said.append("Below %s tokens nothing was measured. By the token counts of that run, a limit of %s (derived, not measured)." % (
            tokens(have[0]["limit"]), ", ".join("%s would have scored %s" % (tokens(point["limit"]), percent(point["share"])) for point in reversed(below))))
    return " ".join(said)


def short_limit(limit: int) -> str:
    return "%gK" % (limit / 1024) if limit % 1024 == 0 else format(limit, ",")


def headline(rungs: Sequence[Mapping[str, Any]], whole: Optional[Mapping[str, Any]]) -> str:
    """The ladder in one sentence: "More room helped: 48% at 8K, 56% at 16K, 62% at 32K; 12 of 50 still ran out."
    `whole` is the smallest limit against the largest, question by question. "Helped" is said only where that pair is told apart from no change."""
    have = [rung for rung in rungs if rung["state"] == "measured"]
    if not have:
        return "No limit has a finished run yet."
    scores = ", ".join("%.0f%% at %s" % (100 * rung["score"], short_limit(rung["limit"])) for rung in have)
    last = have[-1]
    out = "%s of %d %s ran out" % ("none" if not last["ran_out"] else "%d" % last["ran_out"], last["questions"], "still" if len(have) > 1 and last["ran_out"] else "replies")
    if len(have) == 1:
        return "One limit measured: %s; %s." % (scores, out)
    moved = told_apart(whole) if whole and whole["state"] == "compared" else None
    return "%s: %s; %s." % ({"gain": "More room helped", "loss": "The score fell with more room", None: "No clear effect of more room"}[moved], scores, out)


def about_derived(pairs: Sequence[Mapping[str, Any]]) -> str:
    """How far the derived points of this benchmark can be read as what a run at that limit would score, from its own rungs."""
    compared = [found for found in pairs if found["state"] == "compared"]
    if not compared:
        return "No two rungs here could be set side by side, so nothing shows whether a run at a smaller limit gives the same replies cut short. %s" % DERIVED
    checked = sum(found["ended_at_the_smaller_limit"]["questions"] for found in compared)
    same = sum(found["ended_at_the_smaller_limit"]["same_reply"] for found in compared)
    unseen = sum(found["derived_check"]["cut_off_and_scored_all_the_same"] for found in compared)
    if not checked and not any(found["replies_repeat"] is False for found in compared):
        return "On these rungs no reply had ended under a smaller limit, so nothing shows whether a larger limit continues the same replies. %s" % DERIVED
    if not any(found["replies_repeat"] is False for found in compared):
        return ("Checked on these rungs: %s under the next larger one, and no reply that had "
                "run out came back shorter. So here a smaller limit gave the same replies cut short, and a derived point is what a run at that limit scores%s. "
                "That holds for this machine, this server build and this way of asking; it is checked, not proven: llama-server does not log the seed.%s" % (
                    "the 1 reply that had ended under a smaller limit is the same reply" if checked == 1 else
                    "%d of the %d replies that had ended under a smaller limit are the same reply" % (same, checked),
                    ", except for cut-off replies that are graded right all the same (%d here), which it cannot see and which make it too low" % unseen
                    if unseen else ", except that it cannot see a cut-off reply that is graded right all the same",
                    " With %d repl%s to check, that rests on little." % (checked, "y" if checked == 1 else "ies") if checked < FEW_CHECKED else ""))
    return ("Checked on these rungs: %d of the %d replies that had ended under a smaller limit are the same reply under the next larger one. The others are "
            "another reply, so these rungs are in part separate draws. A derived point then says what this run's replies would have scored if cut short, "
            "not what another run at that limit scores, and a difference between two rungs holds the luck of the draw as well." % (same, checked))


def one_benchmark(panel: str, component: str, folders: Mapping[int, Path], margin: float, alpha: float) -> Dict[str, Any]:
    """Every rung of one panel, the pairs of neighbouring rungs, and what the lowest rung says about smaller limits."""
    spec, pinned = index.COMPONENTS[component], lane.load_panel(panel)
    rungs = [read_rung(component, panel, folder, limit) for limit, folder in sorted(folders.items())]
    have = [rung for rung in rungs if rung["state"] == "measured"]
    limits = [rung["limit"] for rung in have]
    for rung in have:  # what each run says about every smaller limit: the index report's steps, and the limits of the rungs below it
        steps = sorted({step for step in (*index.LIMIT_STEPS, *limits) if step < rung["limit"]})
        rung["derived"] = [derived(rung["_rows"], step, bool(spec.get("continuous"))) for step in steps]
    pairs = [between(low, high, spec, margin, alpha) for low, high in zip(have, have[1:])]
    # The smallest limit against the largest, on the same questions: what the one-sentence result rests on.
    whole = between(have[0], have[-1], spec, margin, alpha) if len(have) > 1 else None
    below = have[0]["derived"] if have else []
    several = [rung for rung in have if rung["at_once"] > 1]
    notes = [MANY_AT_ONCE % ("%d at once at every limit" % several[0]["at_once"] if len(several) == len(have) and len({rung["at_once"] for rung in several}) == 1 else
                             ", ".join("%d at once at %s tokens" % (rung["at_once"], tokens(rung["limit"])) for rung in several))] if several else []
    for rung in have:
        if rung["thinking"]["inside_answers"]:
            notes.append("At %s tokens %d replies hold thinking text inside the answer, which the harness then grades as answer." % (tokens(rung["limit"]), rung["thinking"]["inside_answers"]))
        if rung["protocol"] == index.PROTOCOL and rung["thinking"]["replies_with_thinking"] == 0:
            notes.append("At %s tokens no reply shows any thinking, although it was switched on." % tokens(rung["limit"]))
    notes += ["The rung at %s tokens has no score: %s." % (tokens(rung["limit"]) if rung["limit"] else "an unknown limit", rung["reason"] or "it was not asked yet")
              for rung in rungs if rung["state"] != "measured"]
    found = {"panel": panel, "benchmark": pinned["benchmark"], "component": component, "name": spec["name"], "metric": spec["metric"], "continuous": bool(spec.get("continuous")),
             "questions": index.scheduled(pinned), "index_reply_limit": spec["reply"], "index_reply_ceiling": spec.get("reply_ceiling"), "counted_in_the_index": not spec.get("diagnostic"),
             "floor": index.floor_of(component, panel), "floor_is": spec.get("without_the_skill", "guessing"),
             "rungs": rungs, "pairs": pairs, "derived_from": have[0]["limit"] if have else None, "derived": below,
             "headline": headline(rungs, whole), "smallest_to_largest": None if whole is None else {key: whole.get(key) for key in (
                 "from", "to", "state", "reason", "questions", "difference_points", "interval_points", "level", "change", "exact_check", "gained", "lost", "sign_test")},
             "conclusion": conclusion(rungs, pairs, below), "about_derived": about_derived(pairs), "notes": notes}
    for rung in rungs:
        rung.pop("_report", None)
        rung.pop("_rows", None)
    return found


# The report ---------------------------------------------------------------------------------------------------

def build_report(panels: Mapping[str, Mapping[int, Path]], setup: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """`panels` names the run folder of every rung, by panel and reply limit. Writes nothing and asks no model."""
    drafted = effects.draft_rules()
    benchmarks = [one_benchmark(panel, supported(panel)[0], folders, drafted["margin"], drafted["alpha"]) for panel, folders in panels.items()]
    have = [rung for one in benchmarks for rung in one["rungs"] if rung["state"] == "measured"]
    models = {json.dumps(rung["model"], sort_keys=True): rung["model"] for rung in have}
    if len(models) > 1:
        raise BudgetError("these runs are of more than one model file (%s). A ladder is one model" % ", ".join(sorted(model["label"] or "?" for model in models.values())))
    notes = []
    other = sorted({rung["protocol"] for rung in have} - {index.PROTOCOL})
    if other:
        notes.append("Not asked as the index asks, with thinking on and the makers' sampler (%s): %s. A reply limit then bounds another kind of reply." % (index.PROTOCOL, ", ".join(other)))
    protocols = sorted({rung["protocol"] for rung in have})
    return {"version": VERSION, "experimental": True, "publishable": False, "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "model": next(iter(models.values()), (setup or {}).get("model")), "protocols": protocols,
            "asked_as": "thinking on, the makers' sampler (%s)" % index.PROTOCOL if protocols == [index.PROTOCOL] else ", ".join(protocols) or "nothing asked yet",
            "seeds": sorted({rung["seed"] for rung in have if rung["seed"] is not None}), "at_once": sorted({rung["at_once"] for rung in have}),
            "setup": dict(setup) if setup else None, "benchmarks": benchmarks, "notes": notes,
            "statistics": {"score": "each rung's score and interval are the index run's own reading of the lane's report",
                           "difference": "Tango's score interval for a paired difference of right-or-wrong answers (paired_difference.compare), 95%, and a gain or a "
                                         "loss counts only if its exact p-value is at most alpha / 2 (exact_margin); scores from 0 to 1 are resampled by question",
                           "interval": INTERVAL, "reached": REACHED, "derived": DERIVED, "thinking": THINKING_UNIT, "scope": SCOPE}}


def _digest(sha256: Optional[str]) -> str:
    return "sha256 %s..." % sha256[:16] if sha256 else "file not recorded"


def _at_once(counts: Sequence[int]) -> str:
    return "one question at a time" if list(counts) in ([], [1]) else "%s questions at once" % " and ".join(map(str, counts))


def _seconds(value: Optional[float]) -> str:
    return "-" if value is None else "%.0f s" % value if value < 600 else "%.0f min" % (value / 60)


def text_report(result: Mapping[str, Any]) -> str:
    model, setup = result["model"] or {}, result["setup"] or {}
    lines = ["InferGrade reply budget (experimental)", "",
             "How much of a model's score on a benchmark depends on how many tokens a reply may take.", SCOPE, "",
             "Model     %s  (%s)" % (model.get("label") or "not known yet", _digest(model.get("sha256"))),
             "Asked     %s · seed %s · %s%s" % (result["asked_as"], ", ".join(map(str, result["seeds"])) or "-", _at_once(result["at_once"]),
                                              " · %s" % setup["runtime"] if setup.get("runtime") else "")]
    lines += ["Runner    %s" % setup["commit"]] if setup.get("commit") else []
    for one in result["benchmarks"]:
        lines += ["", "%s  (%s, %d questions; the index asks it with %s tokens and %s it)" % (
            one["name"], one["panel"], one["questions"], tokens(one["index_reply_limit"]) + (" first and up to %s" % tokens(one["index_reply_ceiling"]) if one.get("index_reply_ceiling") else ""),
            "counts" if one["counted_in_the_index"] else "shows"),
            "  RESULT   %s" % one["headline"], "           %s" % one["conclusion"], "",
            "  %-11s %-22s %7s %15s %8s %8s %15s %9s %9s %10s %10s %14s" % (
                "reply limit", "", "score", "95% interval", "ran out", "reached", "right of those*", "med. tok", "p90 tok", "tok/quest.", "time/quest.", "thinking chars")]
        have = [rung for rung in one["rungs"] if rung["state"] == "measured"]
        for point in one["derived"]:
            lines.append("  %-11s %-22s %7s %15s %8d %8d" % (tokens(point["limit"]), "derived from %s" % tokens(one["derived_from"]), percent(point["share"]),
                                                            "%4.1f to %4.1f" % (100 * point["interval"][0], 100 * point["interval"][1]), point["ran_out"], point["reached_an_answer"]))
        for rung in one["rungs"]:
            if rung["state"] != "measured":
                lines.append("  %-11s %-22s no score: %s" % (tokens(rung["limit"]) if rung["limit"] else "?", rung["state"].replace("_", " "), rung["reason"] or "not asked yet"))
                continue
            among = "-" if rung["score_among_reached"] is None else "%g of %d" % (rung["reached_and_scored"], rung["reached_an_answer"])
            lines.append("  %-11s %-22s %7s %15s %8d %8d %15s %9s %9s %10s %10s %14s" % (
                tokens(rung["limit"]), "measured", percent(rung["score"]), "%4.1f to %4.1f" % (100 * rung["interval"][0], 100 * rung["interval"][1]), rung["ran_out"],
                rung["reached_an_answer"], among, tokens(rung["tokens"]["median"]), tokens(rung["tokens"]["p90"]), tokens(round(rung["tokens"]["per_question"])),
                _seconds(rung["seconds"]["per_question"]), tokens(rung["thinking"]["characters_median"])))
        if have:
            lines += ["  * %s" % REACHED, "  %s Thinking is the median of a reply's thinking text, in characters: %s" % (
                "Tokens are of the whole reply, thinking included.", THINKING_UNIT[0].lower() + THINKING_UNIT[1:])]
            out = ["%s: %d of %d while still thinking, with no answer text at all" % (tokens(rung["limit"]), rung["ran_out_while_thinking"], rung["ran_out"]) for rung in have if rung["ran_out"]]
            lines += ["  Ran out at %s." % "; at ".join(out)] if out else []
        if one["derived"]:
            lines.append("  %s" % DERIVED)
        for found in one["pairs"]:
            lines.append("")
            if found["state"] != "compared":
                lines.append("  %s to %s tokens: not compared question by question: %s." % (tokens(found["from"]), tokens(found["to"]), found["reason"]))
                continue
            lines += ["  %s" % line for line in found["words"]]
            for name, words in (("gained", "Higher at the larger limit"), ("lost", "Lower at the larger limit")):
                if found["flipped"][name]:
                    lines.append("    %s: %s" % (words, ", ".join(found["flipped"][name])))
        lines += ["", "  Derived points   %s" % one["about_derived"]]
        lines += ["  Read first       %s" % note for note in one["notes"]]
    lines += [""] + ["Read first: %s" % note for note in result["notes"]]
    lines += [INTERVAL, "It does not cover what a whole run shares, such as a busy machine.", ""]
    return "\n".join(lines)


def write_report(output: Path, result: Mapping[str, Any]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    write_json_atomic(str(output / (REPORT + ".json")), dict(result))
    (output / (REPORT + ".txt")).write_text(text_report(result), encoding="utf-8")
    (output / (REPORT + ".html")).write_text(reply_budget_html.page(result), encoding="utf-8")


def rung_folder(output: Path, panel: str, limit: int) -> Path:
    return output / "runs" / panel / str(limit)


def saved_ladder(output: Path) -> Tuple[Dict[str, Any], Dict[str, Dict[int, Path]]]:
    """A ladder folder's setup, and the run folder of every rung it plans."""
    saved = output / RECORD
    if not saved.is_file():
        raise BudgetError("there is no reply-budget ladder in %s" % output)
    setup = json.loads(saved.read_text(encoding="utf-8"))["setup"]
    return setup, {panel: {limit: rung_folder(output, panel, limit) for limit in one["limits"]} for panel, one in setup["panels"].items()}


def given_runs(paths: Sequence[str]) -> Dict[str, Dict[int, Path]]:
    """Run folders of the lane, sorted into panels and reply limits by what each run says it asked."""
    found: Dict[str, Dict[int, Path]] = {}
    for folder in effects.run_folders(paths):
        try:
            record = json.loads((folder / ("report.json" if (folder / "report.json").is_file() else "run.json")).read_text(encoding="utf-8"))
            panel, limit = record["identity"]["panel_id"], record["identity"]["limits"]["output_tokens_per_item"]
        except (OSError, ValueError, KeyError, TypeError):
            raise BudgetError("%s holds no readable run of the public benchmark lane" % folder) from None
        if limit in found.setdefault(panel, {}):
            raise BudgetError("two runs of %s have a reply limit of %s tokens (%s and %s). Give one for each limit" % (panel, tokens(limit), found[panel][limit].name, folder.name))
        found[panel][limit] = folder
    return found


def report(args: argparse.Namespace) -> int:
    if args.runs:
        result = build_report(given_runs(args.runs))
    elif args.output:
        setup, folders = saved_ladder(Path(args.output).resolve())
        result = build_report(folders, setup)
    else:
        raise BudgetError("give --output with a ladder's folder, or --runs with finished runs of the public benchmark lane")
    print(text_report(result))
    if args.output:
        write_report(Path(args.output).resolve(), result)
        print(Path(args.output).resolve() / (REPORT + ".html"))
    return 0 if any(rung["state"] == "measured" for one in result["benchmarks"] for rung in one["rungs"]) else 2


# Asking the questions -------------------------------------------------------------------------------------------

def request_for(panel: str, one: Mapping[str, Any], limit: int, model: Mapping[str, Any], found: Mapping[str, str], kind: str, slots: int, seed: int, hours: float) -> Dict[str, Any]:
    """The index run's own request for this panel with this reply limit: its protocol, its sampler and seed, and its context for that limit."""
    request = index.request_for(one["component"], panel, model, found, kind, slots, seed, limit, hours)
    lane.validate_request(request)
    return request


NOWHERE = {"model": "<model>", "model_sha256": "0" * 64, "server": "<llama-server>", "server_sha256": "0" * 64}  # for a request that is only looked at


def plan(args: argparse.Namespace) -> int:
    model, kind, panels = index.load_model(args.model, args.sampler, args.sampler_source, args.label), index.accelerator(), chosen(args)
    slots = args.slots or 1
    print("%s on %s, %s, thinking on, the makers' sampler, seed %d" % (model["label"], kind, _at_once([slots]), args.seed))
    print("%-18s %-26s %9s %11s %9s %14s %14s" % ("benchmark", "panel", "questions", "reply limit", "context", "tokens, guess", "tokens at most"))
    guess = most = 0
    for panel, one in panels.items():
        spec, count = index.COMPONENTS[one["component"]], index.scheduled(lane.load_panel(panel))
        for limit in one["limits"]:
            request = request_for(panel, one, limit, model, NOWHERE, kind, slots, args.seed, args.hours)
            rough = count * min(spec["tokens_guess"], limit)
            guess, most = guess + rough, most + count * limit
            print("%-18s %-26s %9d %11s %9s %14s %14s" % (spec["name"], panel, count, tokens(limit), tokens(request["server"]["context_tokens"]), tokens(rough), tokens(count * limit)))
    print("\nAbout %s tokens in all by the guess, and at most %s: no reply can be longer than its limit." % (tokens(guess), tokens(most)))
    print("The guess is the index's figure for a small model at the index's own limit, the same for every rung. A larger limit costs more than")
    print("that wherever replies ran out at the smaller one, because each of them may then use the larger limit; a smaller limit costs less.")
    print("Each rung is a run of its own with a fresh server. The lowest rung also shows, from its token counts and without asking again,")
    print("what smaller limits would have scored.")
    if slots == 1:
        print("One question at a time, so that a larger limit continues the same replies and each difference is what the limit did. --slots asks")
        print("several at once and is faster; replies are then not reproducible from the seed, and each rung is another draw.")
    for panel, one in panels.items():
        spec = index.COMPONENTS[one["component"]]
        if spec.get("model_code"):
            none = index.sandbox_problem(lane.default_cache())
            print("%s is graded by running the programs that the model writes, in a sandbox and nowhere else.%s" % (spec["name"], " This machine has none: %s" % none if none else ""))
    if not model.get("path"):
        print("Downloads: the model (%.1f GB), the pinned llama-server, and the benchmark tools and data on first use." % (model["bytes"] / 1e9))
    return 0


def run(args: argparse.Namespace) -> int:
    def say(text: str) -> None:
        print(text, flush=True)

    model, kind, panels = index.load_model(args.model, args.sampler, args.sampler_source, args.label), index.accelerator(), chosen(args)
    slots = args.slots or 1
    cards = ",".join(sorted(set((args.cards or model["cards"]).replace(" ", "").split(",")))) if kind == "cuda" else None
    output = Path(args.output or "budget-runs/%s" % model["label"]).resolve()
    files = Path(args.files).resolve() if args.files else output.parent / "files"
    cache = index.cache_for(cards, False)
    by_component = {one["component"]: panel for panel, one in panels.items()}
    for panel, one in panels.items():  # before anything is fetched: every request is one that the lane takes
        for limit in one["limits"]:
            request_for(panel, one, limit, model, NOWHERE, kind, slots, args.seed, args.hours)
    index.with_a_sandbox(by_component, cache, True, say)  # refuses a benchmark that runs the model's programs where there is no sandbox
    no_python = index.harness_python_problem({index.COMPONENTS[name]["harness"] for name in by_component}, args.python, cache)
    if no_python:
        raise BudgetError(no_python)
    output.mkdir(parents=True, exist_ok=True)
    say("reply budget: %s, %s, %s -> %s" % (model["label"], "; ".join("%s at %s" % (panel, ", ".join(map(tokens, one["limits"]))) for panel, one in panels.items()), _at_once([slots]), output))
    unprepared = index.prepare(by_component, say, cache, python=args.python)
    if unprepared:
        raise BudgetError("; ".join("%s %s" % (index.COMPONENTS[name]["name"], why) for name, why in unprepared.items()))
    files.mkdir(parents=True, exist_ok=True)
    with file_lock(files / ".fetch.lock", blocking=True):
        found = index.server_files(files, kind, args.server_binary, say)
        found["model"], found["model_sha256"] = index.model_file(model, files, say)
    setup: Dict[str, Any] = {
        "model": {"label": model["label"], "sha256": found["model_sha256"], "file": Path(found["model"]).name, "sampler": model["sampler"]},
        "protocol": index.PROTOCOL, "seed": args.seed, "slots": slots, "cards": cards, "hours": args.hours, "runtime": found["runtime"], "server_sha256": found["server_sha256"],
        "machine": index.machine(kind), "commit": index.commit(), "panels": {panel: {"component": one["component"], "limits": list(one["limits"])} for panel, one in panels.items()}}
    saved, notes = output / RECORD, {}
    if saved.is_file():
        record = json.loads(saved.read_text(encoding="utf-8"))
        before, notes = record["setup"], record.get("notes", {})
        changed = [key.replace("_", " ") for key in ("seed", "slots", "cards", "hours", "server_sha256") if before.get(key) != setup[key]]
        changed += ["model %s" % key for key in ("sha256", "label", "sampler") if before["model"].get(key) != setup["model"][key]]
        if changed:
            raise BudgetError("%s holds a ladder with another setup (%s). Choose another --output, or the same options as before" % (output, ", ".join(changed)))
        # A ladder can grow: a later call adds a rung or a panel, and what was asked stays.
        setup["panels"] = {**before["panels"], **{panel: {"component": one["component"], "limits": sorted({*before["panels"].get(panel, {}).get("limits", []), *one["limits"]})}
                                                 for panel, one in setup["panels"].items()}}
    write_json_atomic(str(saved), {"version": VERSION, "setup": setup, "notes": notes})
    todo = [(panel, limit) for panel, one in panels.items() for limit in one["limits"]]
    started, code = time.monotonic(), 0

    def write() -> Dict[str, Any]:
        result = build_report({panel: {limit: rung_folder(output, panel, limit) for limit in one["limits"]} for panel, one in setup["panels"].items()}, setup)
        write_report(output, result)
        return result

    for number, (panel, limit) in enumerate(todo, 1):
        say("[%d of %d] %s, replies of up to %s tokens" % (number, len(todo), panel, tokens(limit)))
        note = index.run_component(rung_folder(output, panel, limit), request_for(panel, panels[panel], limit, model, found, kind, slots, args.seed, args.hours), cards, say, cache)
        notes.setdefault(panel, {})[str(limit)] = note
        write_json_atomic(str(saved), {"version": VERSION, "setup": setup, "notes": notes})
        result = write()  # after every rung, so that a stopped ladder has a report of what is there
        if note.get("outcome") in ("interrupted", "killed"):
            say("stopped. The same command continues.")
            return 3
        if note.get("gave_up"):
            say("the machine stayed busy, so the ladder ends here. The same command continues it later.")
            return 2
        rung = next((rung for one in result["benchmarks"] if one["panel"] == panel for rung in one["rungs"] if rung["limit"] == limit), {"state": "not_run", "reason": None})
        if rung["state"] == "measured":
            say("   %s, %s" % (percent(rung["score"]), ran_out_words(rung, True)))
        else:
            say("   no score: %s" % (note.get("problem") or rung["reason"] or note.get("outcome")))
            code = 2
    result = write()
    say("")
    say(text_report(result))
    say("%s  (%s in this call)" % (output / (REPORT + ".html"), index.duration(time.monotonic() - started)))
    return code if all(rung["state"] == "measured" for one in result["benchmarks"] for rung in one["rungs"]) else 2


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "run"):
        sub = commands.add_parser(name, help="What a ladder would ask; starts nothing." if name == "plan" else "Ask every rung of the ladder, then report.")
        sub.add_argument("--model", required=True, help="One of: %s. Or a GGUF file with --sampler and --sampler-source, or a model JSON file as the index run takes it." % ", ".join(sorted(index.MODELS)))
        sub.add_argument("--sampler", metavar="SETTINGS", help="For a GGUF file: what its model card recommends, such as temperature=0.6,top_p=0.95,top_k=20.")
        sub.add_argument("--sampler-source", metavar="URL", help="The model card that names those settings, at a fixed revision.")
        sub.add_argument("--label", help="A short name for a GGUF file in reports. Default: from its file name.")
        sub.add_argument("--panels", required=True, help="Comma-separated panels of the lane, one for each benchmark, such as gpqa-diamond-50-v1,ifbench-30-v1.")
        sub.add_argument("--limits", metavar="TOKENS", help="Comma-separated reply limits for every panel, such as 8192,16384,32768. Default: the index's own limit for the benchmark, half of it and double it.")
        sub.add_argument("--slots", type=int, choices=range(1, 9), metavar="1-8", help="Questions asked at once. Default 1, so that a larger limit continues the same replies.")
        sub.add_argument("--seed", type=int, default=1, help="The seed of every rung. Default 1.")
        sub.add_argument("--hours", type=float, default=12.0, help="Most hours for one rung. Default 12.")
        if name == "run":
            sub.add_argument("--output", help="Folder of this ladder. Default: budget-runs/<model>")
            sub.add_argument("--files", help="Folder for the model and the server. Default: beside the ladder's folder.")
            sub.add_argument("--cards", help="NVIDIA cards to use, as nvidia-smi numbers them, such as 0 or 0,1. Default: the model's own.")
            sub.add_argument("--server-binary", help="A llama-server to use in place of the pinned one.")
            sub.add_argument("--python", metavar="PATH", help="A Python 3.11 to 3.13 to install the benchmark tools with, where the system's python3 is older.")
    shown = commands.add_parser("report", help="From a ladder's folder, or from finished runs of the public benchmark lane. Asks no model.")
    shown.add_argument("--output", help="A ladder's folder, to read it again. With --runs: where to write %s.json, .txt and .html." % REPORT)
    shown.add_argument("--runs", nargs="+", metavar="FOLDER", help="Finished and regraded runs of one model on the same panel with different reply limits: the run folders, or folders that hold them.")
    args = parser.parse_args(argv)
    try:
        with index.orderly_stop():
            return {"plan": plan, "run": run, "report": report}[args.command](args)
    except (BudgetError, effects.EffectsError, index.IndexError_, lane.HarnessError, index.packet.PacketError, rules.RuleError) as error:
        print("reply budget: %s" % error, file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("stopped. The same command continues.", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
