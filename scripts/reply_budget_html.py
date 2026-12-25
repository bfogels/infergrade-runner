"""One self-contained HTML page for a reply budget report: no script, no network, light and dark.

`page(result)` takes what `reply_budget.build_report` returns. Every number on the page is in that result; nothing is
computed here but positions. The style is the capability index page's. For each benchmark there are two charts on the same
scale of reply limits, the score above and the share of replies that ran out beneath it, never two measures on one chart.
A measured point is filled and joined by a solid line; a derived point is hollow and joined by a dashed one. Each mark
carries its value as a tooltip, and the tables under the charts hold every figure again.
"""

from __future__ import annotations

from html import escape
import math
from typing import Any, List, Mapping, Optional, Sequence, Tuple

from capability_index_html import STYLE

MORE_STYLE = """
.result { margin:0 0 14px; }
.legend.marks { justify-content:flex-start; margin:0 0 2px; }
.legend.marks svg { width:26px; height:12px; display:inline-block; flex:none; overflow:visible; }
h3 { font-size:13px; font-weight:600; margin:14px 0 4px; }
table.budget td:first-child, table.budget th:first-child { white-space:nowrap; }
table.budget td.words, table.budget th.words { min-width:260px; white-space:normal; }
.ids { overflow-wrap:anywhere; }
"""
MEASURED = '<line x1="0" y1="6" x2="26" y2="6" stroke="var(--series)" stroke-width="2"/><circle cx="13" cy="6" r="4.5" fill="var(--series)" stroke="var(--surface)" stroke-width="2"/>'
DERIVED = '<line x1="0" y1="6" x2="26" y2="6" stroke="var(--series)" stroke-width="2" stroke-dasharray="5 4"/><circle cx="13" cy="6" r="4" fill="var(--surface)" stroke="var(--series)" stroke-width="2"/>'
RING = '<circle cx="13" cy="6" r="5" fill="none" stroke="var(--series)" stroke-width="1.5" stroke-dasharray="2 2"/>'


def _tokens(value: Any) -> str:
    return "-" if value is None else format(value, ",")


def _percent(value: Optional[float]) -> str:
    return "-" if value is None else "%.1f%%" % (100 * value)


def _short(limit: int) -> str:
    return "%gK" % (limit / 1024) if limit % 1024 == 0 else format(limit, ",")


def _seconds(value: Optional[float]) -> str:
    return "-" if value is None else "%.0f s" % value if value < 600 else "%.0f min" % (value / 60)


def _chart(name: str, what: str, limits: Sequence[int], derived: Sequence[Tuple[int, float, str]], measured: Sequence[Tuple[int, float, Optional[Sequence[float]], str, str]],
           rings: Sequence[Tuple[int, float, str]] = (), floor: Optional[Tuple[float, str]] = None, tall: bool = True) -> str:
    """One measure against the reply limit, from 0 to 100%, on a doubling scale. `derived` and `rings` are (limit, share, tooltip);
    `measured` is (limit, share, interval or none, the label over the point, tooltip); `floor` is (share, tooltip)."""
    width, height, left, right, top, bottom = 640.0, 250.0 if tall else 130.0, 44.0, 24.0, 22.0, 24.0
    plot_w, plot_h = width - left - right, height - top - bottom
    low, high = math.log2(min(limits)), math.log2(max(limits))

    def x(limit: int) -> float:
        return left + (plot_w * (math.log2(limit) - low) / (high - low) if high > low else plot_w / 2)

    def y(share: float) -> float:
        return top + plot_h * (1 - share)

    parts = ['<svg viewBox="0 0 %d %d" role="img" aria-label="%s: %s by reply limit">' % (width, height, escape(name), escape(what))]
    for tick in ((0.0, 0.25, 0.5, 0.75, 1.0) if tall else (0.0, 0.5, 1.0)):
        parts.append('<line x1="%g" y1="%.1f" x2="%g" y2="%.1f" stroke="%s"/><text x="%g" y="%.1f" text-anchor="end">%d%%</text>' % (
            left, y(tick), left + plot_w, y(tick), "var(--axis)" if tick == 0 else "var(--grid)", left - 6, y(tick) + 4, 100 * tick))
    for limit in limits:
        parts.append('<text x="%.1f" y="%g" text-anchor="middle">%s</text>' % (x(limit), height - 6, _short(limit)))
    if floor and floor[0] > 0:
        parts.append('<line x1="%g" y1="%.1f" x2="%g" y2="%.1f" stroke="var(--ink-2)" stroke-width="1.5" stroke-dasharray="4 3"><title>%s</title></line>'
                     '<text x="%g" y="%.1f">floor</text>' % (left, y(floor[0]), left + plot_w, y(floor[0]), escape(floor[1]), left + 6, y(floor[0]) - 5))
    # The derived line runs on into the first measured point, which is the run it was worked out from.
    dashed = [(x(limit), y(share)) for limit, share, _ in derived] + [(x(limit), y(share)) for limit, share, *_ in measured[:1]]
    if len(dashed) > 1:
        parts.append('<polyline fill="none" stroke="var(--series)" stroke-width="2" stroke-dasharray="5 4" stroke-linejoin="round" points="%s"/>' % " ".join("%.1f,%.1f" % point for point in dashed))
    if len(measured) > 1:
        parts.append('<polyline fill="none" stroke="var(--series)" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="%s"/>' % " ".join(
            "%.1f,%.1f" % (x(limit), y(share)) for limit, share, *_ in measured))
    for limit, share, interval, _, _ in measured:
        if interval:
            a, b, at = y(interval[0]), y(interval[1]), x(limit)
            parts.append('<g stroke="var(--ink)" stroke-width="1.5"><line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/><line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>'
                         '<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/><title>95%% interval: %s to %s</title></g>' % (
                             at, a, at, b, at - 4, a, at + 4, a, at - 4, b, at + 4, b, _percent(interval[0]), _percent(interval[1])))
    for limit, share, tip in rings:
        parts.append('<circle cx="%.1f" cy="%.1f" r="9" fill="none" stroke="var(--series)" stroke-width="1.5" stroke-dasharray="2 2"><title>%s</title></circle>' % (x(limit), y(share), escape(tip)))
    for limit, share, tip in derived:
        parts.append('<circle cx="%.1f" cy="%.1f" r="4.5" fill="var(--surface)" stroke="var(--series)" stroke-width="2"><title>%s</title></circle>' % (x(limit), y(share), escape(tip)))
    for limit, share, interval, label, tip in measured:
        parts.append('<circle cx="%.1f" cy="%.1f" r="5" fill="var(--series)" stroke="var(--surface)" stroke-width="2"><title>%s</title></circle>' % (x(limit), y(share), escape(tip)))
        parts.append('<text x="%.1f" y="%.1f" text-anchor="middle" style="fill:var(--ink)">%s</text>' % (x(limit), max(10.0, y(interval[1] if interval else share) - 8), escape(label)))
    return "".join(parts) + "</svg>"


def _charts(one: Mapping[str, Any]) -> str:
    have = [rung for rung in one["rungs"] if rung["state"] == "measured"]
    if not have:
        return ""
    limits = sorted({point["limit"] for point in one["derived"]} | {rung["limit"] for rung in have})
    source = _tokens(one["derived_from"])
    compared = [found for found in one["pairs"] if found["state"] == "compared"]
    score = _chart(
        one["name"], "score", limits,
        [(point["limit"], point["share"], "Derived from the run at %s tokens, not asked: a limit of %s would have scored %s" % (source, _tokens(point["limit"]), _percent(point["share"])))
         for point in one["derived"]],
        [(rung["limit"], rung["score"], rung["interval"], _percent(rung["score"]), "Measured at %s tokens: %s, 95%% interval %s to %s" % (
            _tokens(rung["limit"]), _percent(rung["score"]), _percent(rung["interval"][0]), _percent(rung["interval"][1]))) for rung in have],
        [(found["from"], found["derived_check"]["derived_share"], "Derived from the run at %s tokens: a limit of %s would have scored %s. Measured there: %s" % (
            _tokens(found["to"]), _tokens(found["from"]), _percent(found["derived_check"]["derived_share"]), _percent(found["derived_check"]["measured_share"]))) for found in compared],
        (one["floor"], "Floor, what %s scores: %s" % (one["floor_is"], _percent(one["floor"]))))
    out = _chart(
        one["name"], "share of replies that ran out", limits,
        [(point["limit"], point["ran_out"] / one["questions"], "Derived from the run at %s tokens, not asked: %d of %d replies did not end within %s tokens" % (
            source, point["ran_out"], one["questions"], _tokens(point["limit"]))) for point in one["derived"]],
        [(rung["limit"], rung["ran_out"] / rung["questions"], None, "%d of %d" % (rung["ran_out"], rung["questions"]), "Measured at %s tokens: %d of %d replies ran out, %d of them while still thinking" % (
            _tokens(rung["limit"]), rung["ran_out"], rung["questions"], rung["ran_out_while_thinking"])) for rung in have], tall=False)
    legend = ['<span><svg viewBox="0 0 26 12" role="presentation">%s</svg>Measured: a run with that reply limit</span>' % MEASURED]
    if one["derived"]:
        legend.append('<span><svg viewBox="0 0 26 12" role="presentation">%s</svg>Derived from the run at %s tokens, not asked</span>' % (DERIVED, source))
    if compared:
        legend.append('<span><svg viewBox="0 0 26 12" role="presentation">%s</svg>What the next larger run says about this limit</span>' % RING)
    return ('<div class="legend marks">%s</div><h3>Score by reply limit</h3>%s<h3>Replies that ran out, by reply limit</h3>%s'
            '<p class="note">Across: the reply limit in tokens, each step double the one before. Up: a share from 0 to 100%%. The line through a measured score is its 95%% interval; '
            'derived points have theirs in the table.%s</p>' % (
                "".join(legend), score, out, " The dashed line across is the floor, what %s scores: %s." % (escape(one["floor_is"]), _percent(one["floor"])) if one["floor"] else ""))


def _table(one: Mapping[str, Any]) -> str:
    out = ['<div class="scroll"><table class="budget"><thead><tr><th>Reply limit</th><th>Kind</th><th>Score</th><th>95% interval</th><th>Ran out</th><th>Still thinking</th>'
           '<th>Reached an answer</th><th>Right among those*</th><th>Median tokens</th><th>90th percentile</th><th>Tokens per question</th><th>Time per question</th>'
           '<th>Thinking characters, median</th><th>Context</th><th>At once</th></tr></thead><tbody>']
    for point in one["derived"]:
        out.append('<tr><td>%s</td><td>derived from %s</td><td>%s</td><td>%s to %s</td><td>%d</td><td>-</td><td>%d</td>%s</tr>' % (
            _tokens(point["limit"]), _tokens(one["derived_from"]), _percent(point["share"]), _percent(point["interval"][0]), _percent(point["interval"][1]),
            point["ran_out"], point["reached_an_answer"], "<td>-</td>" * 8))
    for rung in one["rungs"]:
        if rung["state"] != "measured":
            out.append('<tr><td>%s</td><td class="words" colspan="14">No score: %s</td></tr>' % (_tokens(rung["limit"]), escape(rung["reason"] or "not asked yet")))
            continue
        among = "-" if rung["score_among_reached"] is None else "%g of %d (%s)" % (rung["reached_and_scored"], rung["reached_an_answer"], _percent(rung["score_among_reached"]))
        out.append('<tr><td>%s</td><td>measured</td><td>%s</td><td>%s to %s</td><td>%d</td><td>%d</td><td>%d</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%d</td></tr>' % (
            _tokens(rung["limit"]), _percent(rung["score"]), _percent(rung["interval"][0]), _percent(rung["interval"][1]), rung["ran_out"], rung["ran_out_while_thinking"],
            rung["reached_an_answer"], among, _tokens(rung["tokens"]["median"]), _tokens(rung["tokens"]["p90"]), _tokens(round(rung["tokens"]["per_question"])),
            _seconds(rung["seconds"]["per_question"]), _tokens(rung["thinking"]["characters_median"]), _tokens(rung["context_tokens"]), rung["at_once"]))
    return "".join(out) + "</tbody></table></div>"


def _pairs(one: Mapping[str, Any]) -> List[str]:
    out: List[str] = []
    compared = [found for found in one["pairs"] if found["state"] == "compared"]
    if compared:
        out.append('<h3>Between neighbouring limits, on the same questions</h3><div class="scroll"><table class="budget"><thead><tr><th>From → to</th><th>Difference</th><th>Interval</th>'
                   '<th>Higher</th><th>Lower</th><th>Had run out</th><th>… ended at the larger</th><th>Had ended</th><th>… same reply</th><th>Derived at the smaller</th><th>Measured there</th>'
                   '</tr></thead><tbody>')
        for found in compared:
            before, ended, check = found["ran_out_at_the_smaller_limit"], found["ended_at_the_smaller_limit"], found["derived_check"]
            out.append('<tr><td>%s → %s</td><td>%+.1f</td><td>%s</td><td>%d</td><td>%d</td><td>%d</td><td>%d</td><td>%d</td><td>%d</td><td>%s</td><td>%s</td></tr>' % (
                _tokens(found["from"]), _tokens(found["to"]), found["difference_points"],
                "%+.1f to %+.1f" % tuple(found["interval_points"]) if found["interval_points"] else "none", found["gained"], found["lost"],
                before["questions"], before["ended_at_the_larger"], ended["questions"], ended["same_reply"], _percent(check["derived_share"]), _percent(check["measured_share"])))
        out.append('</tbody></table></div><p class="note">Differences are the larger limit minus the smaller, in points. "Higher" and "lower" count questions whose grade or score changed.</p>')
    for found in one["pairs"]:
        if found["state"] != "compared":
            out.append('<div class="flag">%s to %s tokens: not compared question by question: %s.</div>' % (_tokens(found["from"]), _tokens(found["to"]), escape(found["reason"] or "")))
            continue
        out.append('<p class="note" style="color:var(--ink)">%s</p>' % escape(" ".join(found["words"])))
        for name, words in (("gained", "Higher at the larger limit"), ("lost", "Lower at the larger limit")):
            if found["flipped"][name]:
                out.append('<p class="note ids">%s: %s</p>' % (words, escape(", ".join(found["flipped"][name]))))
    return out


def page(result: Mapping[str, Any]) -> str:
    model, statistics = result["model"] or {}, result["statistics"]
    label = model.get("label") or "a model"
    at_once = "one question at a time" if result["at_once"] in ([], [1]) else "%s questions at once" % " and ".join(map(str, result["at_once"]))
    out: List[str] = ['<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
                      '<title>Reply budget: %s</title><style>%s%s</style></head><body class="viz-root"><div class="wrap">' % (escape(label), STYLE, MORE_STYLE),
                      "<h1>Reply budget of %s</h1>" % escape(label),
                      '<p class="sub">InferGrade, experimental · how much of a score depends on how many tokens a reply may take · %s · seed %s · %s · written %s</p>' % (
                          escape(result["asked_as"]), escape(", ".join(map(str, result["seeds"])) or "-"), at_once, escape(result["written"]))]
    for one in result["benchmarks"]:
        out.append('<section class="card"><h2>%s <span class="note">%s · %d questions · the index asks it with %s tokens and %s it</span></h2><p class="result">%s</p>' % (
            escape(one["name"]), escape(one["panel"]), one["questions"], _tokens(one["index_reply_limit"]) + (" first and up to %s" % _tokens(one["index_reply_ceiling"]) if one.get("index_reply_ceiling") else ""),
            "counts" if one["counted_in_the_index"] else "shows", escape(one["conclusion"])))
        out.append(_charts(one))
        if any(rung["state"] == "measured" for rung in one["rungs"]):
            out.append(_table(one))
            out.append('<p class="note">* %s Tokens are of the whole reply, thinking included. %s</p>' % (escape(statistics["reached"]), escape(statistics["thinking"])))
        out += _pairs(one)
        out.append('<div class="flag"><strong>Derived points.</strong> %s</div>' % escape(one["about_derived"]))
        out += ['<div class="flag">%s</div>' % escape(note) for note in one["notes"]]
        out.append("</section>")
    if result["notes"]:
        out.append('<section class="card"><h2>Read first</h2>%s</section>' % "".join('<div class="flag">%s</div>' % escape(note) for note in result["notes"]))
    out.append('<p class="note">%s %s %s It does not cover what a whole run shares, such as a busy machine. Model file sha256 %s.</p></div></body></html>' % (
        escape(statistics["scope"]), escape(statistics["derived"]), escape(statistics["interval"]), escape(model.get("sha256") or "not recorded")))
    return "\n".join(out)
