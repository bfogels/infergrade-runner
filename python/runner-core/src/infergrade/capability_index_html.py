"""One self-contained HTML page for a capability index report: no script, no network, light and dark.

`page(summary)` takes what `capability_index.write_report` saves as index-report.json. Every number on the
page is in that file; nothing is computed here but positions. Charts are inline SVG, each mark carries its
value as a tooltip, and the table at the end holds every figure again.
"""

from __future__ import annotations

from html import escape
import math
from typing import Any, List, Mapping, Optional, Sequence, Tuple

from . import capability_index_definition as definition

# The same names and reasons as the text report. The index run puts its own definition's here when it works with another one.
_, _, _, _, CATEGORIES, NO_COUNTED = definition.tables(definition.load())
ESTIMATED = "An estimated index: not everything that the index counts was measured, and the mean of what was measured stands in for the whole."
# A score is measured when the harness graded it. Verified is more, and is said where it holds. A number that is not verified is shown
# as any other, with one line of what lacks it and why: it carries no mark, because nothing about the number is less than it says.
VERIFIED = "Verified: an offline regrade of the saved answers gave the same grades for every counted score, and no answer holds thinking text."
ALL_VERIFIED = "Every run here is verified: an offline regrade of the saved answers gave the same grades for each score that is compared, and no answer holds thinking text."
STYLE = """
.viz-root { color-scheme: light; --plane:#f9f9f9; --surface:#ffffff; --ink:#191919; --ink-2:#666666; --grid:#e7e7e7; --axis:#c2c2c2;
  --series:#257de0; --series-2:#f47230; --series-3:#00b894; --wash:#cce3fd; --ring:rgba(11,11,11,0.10); }
@media (prefers-color-scheme: dark) { .viz-root { color-scheme: dark; --plane:#0b0b0b; --surface:#191919; --ink:#efefef; --ink-2:#9c9c9c;
  --grid:#303030; --axis:#474747; --series:#338ced; --series-2:#e76624; --series-3:#00a888; --wash:#0e3d7e; --ring:rgba(255,255,255,0.10); } }
* { box-sizing: border-box; }
body { margin:0; }
.viz-root { background:var(--plane); color:var(--ink); font:15px/1.5 -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; padding:28px 20px 48px; }
.wrap { max-width:960px; margin:0 auto; }
h1 { font-size:20px; margin:0 0 2px; font-weight:600; }
h2 { font-size:15px; margin:0 0 12px; font-weight:600; }
.sub { color:var(--ink-2); margin:0 0 20px; }
.card { background:var(--surface); border:1px solid var(--ring); border-radius:10px; padding:18px 20px; margin:0 0 16px; }
.hero { display:flex; flex-wrap:wrap; gap:28px; align-items:flex-end; }
.hero .value { font-size:56px; font-weight:600; line-height:1; font-variant-numeric:tabular-nums; }
.hero .label, .tile .label { color:var(--ink-2); font-size:13px; }
.tiles { display:grid; grid-template-columns:repeat(auto-fit, minmax(150px, 1fr)); gap:12px; }
.tile { border:1px solid var(--ring); border-radius:8px; padding:10px 12px; }
.tile .value { font-size:24px; font-weight:600; font-variant-numeric:tabular-nums; }
.note { color:var(--ink-2); font-size:13px; margin:10px 0 0; }
.flag { border-left:3px solid var(--ink-2); padding:2px 0 2px 10px; margin:6px 0; }
.rows { display:grid; grid-template-columns:minmax(110px, 160px) minmax(0, 1fr) 132px; gap:10px 14px; align-items:center; }
.rows .name { font-weight:600; }
.rows .meta { color:var(--ink-2); font-size:12px; font-weight:400; }
.rows .figure { font-variant-numeric:tabular-nums; text-align:right; }
svg { display:block; width:100%; height:auto; overflow:visible; }
svg text { fill:var(--ink-2); font:11px -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }
.multiples { display:grid; grid-template-columns:repeat(auto-fill, minmax(210px, 1fr)); gap:16px; }
.multiples h3 { font-size:13px; font-weight:600; margin:0 0 4px; }
table { border-collapse:collapse; width:100%; font-size:13px; font-variant-numeric:tabular-nums; }
th, td { text-align:right; padding:6px 8px; border-bottom:1px solid var(--grid); white-space:nowrap; }
th:first-child, td:first-child, td.words, th.words { text-align:left; white-space:normal; }
th { color:var(--ink-2); font-weight:500; }
.scroll { overflow-x:auto; }
.radar { max-width:540px; margin:0 auto; }
.legend { display:flex; flex-wrap:wrap; gap:6px 18px; justify-content:center; margin:0 0 6px; font-size:13px; }
.legend span { display:inline-flex; align-items:center; gap:6px; }
.legend i { width:10px; height:10px; border-radius:3px; display:inline-block; flex:none; }
h1, .rows .name, .rows > .meta, .legend span, td:first-child, td.words { overflow-wrap:anywhere; min-width:0; }
"""


def _percent(value: Optional[float]) -> str:
    return "-" if value is None else "%.1f%%" % (100 * value)


def _time(seconds: Optional[float]) -> str:
    if seconds is None:
        return "-"
    return "%d min" % round(seconds / 60) if seconds < 5400 else "%.1f h" % (seconds / 3600)


def _state(one: Mapping[str, Any]) -> str:
    if one.get("problem"):
        return "No score: %s" % one["problem"]
    if one["state"] == "complete" and not one["counted"]:
        return "Diagnostic, not counted" if one.get("diagnostic") else "Not counted"
    if one["state"] == "complete":
        return "OK, verified" if one.get("verified") else "OK" if one.get("regrade") in ("matches", "graded once") else "OK, regrade %s" % (one.get("regrade") or "missing")
    if one["state"] == "not_run":
        return "Not run"
    return "No score: %s (%s of %d answered)" % (one.get("outcome_in_words") or one.get("outcome"), one.get("answered", 0), one["questions"])


def _budget(one: Mapping[str, Any], which: str) -> str:
    """A count of replies with its share: "34 of 50 (68%)". `which` is reached_an_answer or ran_out_of_tokens."""
    budget = one.get("reply_budget") or {}
    if budget.get(which) is None:
        return "-"
    return "%d of %d (%.0f%%)" % (budget[which], budget["replies"], 100 * budget[which + "_share"])


def _bar(one: Mapping[str, Any]) -> str:
    """One score from 0 to 100%: a thin bar from the baseline, its 95% interval as a line, and the floor as a dashed tick."""
    width, height, mid = 600.0, 30.0, 15.0
    if one["score"] is None:
        return '<svg viewBox="0 0 %d %d" role="img" aria-label="no score"><line x1="0" y1="%g" x2="%g" y2="%g" stroke="var(--axis)"/></svg>' % (width, height, mid, width, mid)
    score, (low, high) = one["score"], one["interval"]
    end = max(4.0, score * width)
    parts = ['<svg viewBox="0 0 %d %d" role="img" aria-label="%s: %s, 95%% interval %s to %s">' % (
        width, height, escape(one["name"]), _percent(score), _percent(low), _percent(high)),
        '<line x1="0" y1="%g" x2="%g" y2="%g" stroke="var(--grid)"/>' % (height - 1, width, height - 1)]
    for tick in (0.25, 0.5, 0.75, 1.0):
        parts.append('<line x1="%g" y1="3" x2="%g" y2="%g" stroke="var(--grid)"/>' % (tick * width, tick * width, height - 1))
    parts.append('<path d="M0 %g H%g a4 4 0 0 1 4 4 V%g a4 4 0 0 1 -4 4 H0 Z" fill="var(--series)"><title>%s: %s</title></path>' % (
        mid - 8, end - 4, mid + 4, escape(one["name"]), _percent(score)))
    parts.append('<g stroke="var(--ink)" stroke-width="1.5"><line x1="%g" y1="%g" x2="%g" y2="%g"/><line x1="%g" y1="%g" x2="%g" y2="%g"/>'
                 '<line x1="%g" y1="%g" x2="%g" y2="%g"/><title>95%% interval: %s to %s</title></g>' % (
                     low * width, mid, high * width, mid, low * width, mid - 4, low * width, mid + 4, high * width, mid - 4, high * width, mid + 4,
                     _percent(low), _percent(high)))
    if one.get("floor"):
        x = one["floor"] * width
        parts.append('<line x1="%g" y1="1" x2="%g" y2="%g" stroke="var(--ink-2)" stroke-width="1.5" stroke-dasharray="4 3"><title>Floor, the score without the skill: %s</title></line>' % (
            x, x, height - 1, _percent(one["floor"])))
    return "".join(parts) + "</svg>"


def _curve(one: Mapping[str, Any]) -> str:
    """Share of all questions earned by replies that ended within each reply limit. One hue, one line."""
    steps = list(one["passed_within"].items())
    width, height, left, bottom, top = 220.0, 120.0, 30.0, 18.0, 8.0
    plot_w, plot_h = width - left - 8, height - bottom - top
    def x(index: int) -> float:
        return left + (plot_w * index / max(1, len(steps) - 1) if len(steps) > 1 else plot_w / 2)
    def y(share: float) -> float:
        return top + plot_h * (1 - share)
    shares = [points / one["questions"] for _, points in steps]
    parts = ['<svg viewBox="0 0 %d %d" role="img" aria-label="%s: score kept at smaller reply limits">' % (width, height, escape(one["name"]))]
    for tick in (0.0, 0.5, 1.0):
        parts.append('<line x1="%g" y1="%g" x2="%g" y2="%g" stroke="%s"/><text x="%g" y="%g" text-anchor="end">%d%%</text>' % (
            left, y(tick), width - 8, y(tick), "var(--axis)" if tick == 0 else "var(--grid)", left - 5, y(tick) + 4, 100 * tick))
    if len(steps) > 1:
        parts.append('<polyline fill="none" stroke="var(--series)" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="%s"/>' % " ".join(
            "%g,%g" % (x(index), y(share)) for index, share in enumerate(shares)))
    for index, ((step, points), share) in enumerate(zip(steps, shares)):
        parts.append('<circle cx="%g" cy="%g" r="4" fill="var(--series)" stroke="var(--surface)" stroke-width="2"><title>Within %s tokens: %s (%g points of %d)</title></circle>' % (
            x(index), y(share), format(int(step), ","), _percent(share), points, one["questions"]))
        if index in (0, len(steps) - 1) or len(steps) <= 4:
            parts.append('<text x="%g" y="%g" text-anchor="middle">%s</text>' % (x(index), height - 4, "%dK" % (int(step) // 1024)))
    parts.append('<text x="%g" y="%g" text-anchor="end" fill="var(--ink)">%s</text>' % (width - 8, max(top + 8, y(shares[-1]) - 8), _percent(shares[-1])))
    return "".join(parts) + "</svg>"


# The first three categorical slots of the palette: the ones that stay apart pair by pair, also for colour-blind readers.
STAYS_HERE = ("This report is experimental. The run uploads nothing: only a worker that took the run as a job from a Hub sends "
              "the report there.")  # the same words as the text report
COMPARISON_STAYS_HERE = "This comparison is experimental and stays on this machine: nothing uploads it."
SERIES = ("var(--series)", "var(--series-2)", "var(--series-3)")
RADAR_NOTE = ("Each spoke is one benchmark, from 0 at the centre to 100% at the rim. A short dashed tick across a spoke is that benchmark's "
              "floor, the score without the skill. A gap means not measured. Intervals are not drawn here: the rows below have them.")


def _radar(axes: Sequence[Tuple[str, str, float, str]], series: Sequence[Tuple[str, Mapping[str, Mapping[str, Any]]]]) -> str:
    """Every benchmark as a spoke, every model as an outline. `axes` are (component, name, floor, a word under the name
    such as "not counted", or none); `series` are (label, {component: its result}). At most three outlines: more would not stay apart."""
    count = len(axes)
    if count < 3 or not series:
        return ""
    width, height, cx, cy, radius = 480.0, 350.0, 240.0, 178.0, 112.0

    def at(index: int, share: float) -> Tuple[float, float]:
        angle = -math.pi / 2 + 2 * math.pi * index / count
        return cx + radius * share * math.cos(angle), cy + radius * share * math.sin(angle)

    def points(shares: Sequence[Tuple[int, float]]) -> str:
        return " ".join("%.1f,%.1f" % at(index, share) for index, share in shares)

    alone = len(series) == 1
    parts = ['<svg viewBox="0 0 %d %d" role="img" aria-label="%s on %d benchmarks, each from 0 to 100%%">' % (
        width, height, escape(series[0][0]) if alone else "%d models" % len(series), count)]
    for ring in (0.25, 0.5, 0.75, 1.0):
        parts.append('<polygon points="%s" fill="none" stroke="%s"/>' % (points([(index, ring) for index in range(count)]), "var(--axis)" if ring == 1.0 else "var(--grid)"))
        x, y = at(0, ring)
        parts.append('<text x="%.1f" y="%.1f">%d%%</text>' % (x + 4, y + 11, 100 * ring))
    for index, (component, name, floor, mark) in enumerate(axes):
        x, y = at(index, 1.0)
        parts.append('<line x1="%g" y1="%g" x2="%.1f" y2="%.1f" stroke="var(--grid)"/>' % (cx, cy, x, y))
        across, down = math.cos(-math.pi / 2 + 2 * math.pi * index / count), math.sin(-math.pi / 2 + 2 * math.pi * index / count)
        anchor = "middle" if abs(across) < 0.3 else "start" if across > 0 else "end"
        lx, ly = at(index, 1.0 + 12 / radius)
        ly += -16 if down < -0.3 else 12 if down > 0.3 else -2
        under = []
        if alone:
            under.append(_percent((series[0][1].get(component) or {}).get("score")) if (series[0][1].get(component) or {}).get("score") is not None else "not measured")
        if mark:
            under.append(mark)
        parts.append('<text x="%.1f" y="%.1f" text-anchor="%s" style="fill:var(--ink);font-weight:600">%s</text>' % (lx, ly, anchor, escape(name)))
        if under:
            parts.append('<text x="%.1f" y="%.1f" text-anchor="%s">%s</text>' % (lx, ly + 13, anchor, escape(" · ".join(under))))
    for index, (_, name, floor, _) in enumerate(axes):
        if floor:  # a short tick across the spoke: a floor belongs to its own benchmark, and no line joins it to another's
            angle, (x, y) = -math.pi / 2 + 2 * math.pi * index / count, at(index, floor)
            parts.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="var(--ink-2)" stroke-width="1.5" stroke-dasharray="3 2"><title>Floor of %s, the score without the skill: %s</title></line>' % (
                x + 7 * math.sin(angle), y - 7 * math.cos(angle), x - 7 * math.sin(angle), y + 7 * math.cos(angle), escape(name), _percent(floor)))
    for colour, (label, results) in zip(SERIES, series):
        have = [(index, results[component]["score"]) for index, (component, _, _, _) in enumerate(axes)
                if results.get(component) and results[component].get("score") is not None]
        if len(have) == count:
            parts.append('<polygon points="%s" fill="%s" fill-opacity="%s" stroke="%s" stroke-width="2" stroke-linejoin="round"/>' % (
                points(have), colour, "0.14" if alone else "0.08", colour))
        else:  # an outline with gaps: only neighbours that both have a score are joined, round the circle
            there = {index for index, _ in have}
            for index, share in have:
                after = (index + 1) % count
                if after in there and after != index:
                    parts.append('<polyline points="%s" fill="none" stroke="%s" stroke-width="2" stroke-linecap="round"/>' % (
                        points([(index, share), (after, dict(have)[after])]), colour))
        for index, share in have:
            component, name = axes[index][0], axes[index][1]
            one, (x, y) = results[component], at(index, share)
            parts.append('<circle cx="%.1f" cy="%.1f" r="4" fill="%s" stroke="var(--surface)" stroke-width="2"><title>%s · %s: %s%s%s</title></circle>' % (
                x, y, colour, escape(label), escape(name), _percent(share),
                " (95%% interval %s to %s)" % (_percent(one["interval"][0]), _percent(one["interval"][1])) if one.get("interval") else "",
                "" if one.get("counted", True) else " · not counted"))
    legend = "" if alone else '<div class="legend">%s</div>' % "".join(
        '<span title="%s"><i style="background:%s"></i>%s</span>' % (escape(label), colour, escape(label)) for colour, (label, _) in zip(SERIES, series))
    return '%s<div class="radar">%s</svg></div>' % (legend, "".join(parts))


def _mark(found: Sequence[Mapping[str, Any]]) -> str:
    """The word under a spoke's name: whether the scores drawn on it are in the index. `found` are the results drawn there."""
    scored = [one for one in found if one.get("score") is not None]
    out = [one for one in scored if not one.get("counted")]
    return "" if not out else "not counted" if len(out) == len(scored) else "not counted for %d of %d" % (len(out), len(scored))


def _by_category(components: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    """Neighbouring spokes belong to one category, in the order the index lists its categories."""
    order = list(CATEGORIES)
    return sorted(components, key=lambda one: order.index(one["category"]) if one.get("category") in order else len(order))


def page(summary: Mapping[str, Any]) -> str:
    index, setup, components = summary["index"], summary["setup"], summary["components"]
    machine = ", ".join(gpu["name"] for gpu in setup["machine"]["gpus"]) or setup["machine"].get("chip") or setup["machine"]["system"]
    out: List[str] = ['<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
                      "<title>Capability index: %s</title><style>%s</style></head><body class=\"viz-root\"><div class=\"wrap\">" % (escape(setup["model"]["label"]), STYLE),
                      '<h1 title="%s">%s</h1>' % (escape(setup["model"]["label"]), escape(setup["model"]["label"])),
                      '<p class="sub">InferGrade capability index, experimental candidate, measured on this model file, on this machine · tier %s · %s · thinking on, the makers\' sampler · seed %s%s · written %s</p>' % (
                          escape(setup["tier"]), escape(machine), escape(str(setup["seed"])),
                          escape(" · customer %s" % setup["customer"]["label"]) if setup.get("customer") else "", escape(summary["written"]))]
    # The headline number and its categories.
    out.append('<section class="card"><div class="hero">')
    if index["value"] is None:
        out.append('<div><div class="label">Index</div><div class="value">-</div></div><p class="note">None: no component is counted. %s.</p>' % escape(
            "; ".join("%s: %s" % (one["name"], one.get("why_not_counted") or "not counted") for one in components)))
    else:
        out.append('<div><div class="label">Index%s%s</div><div class="value">%.1f%s</div><div class="label">95%% interval %.1f to %.1f%s</div></div>' % (
            ", estimated" if index.get("estimated") else "" if index.get("complete") else ", partial", ", verified" if index.get("verified") else "", index["value"],
            "*" if index.get("estimated") else "", index["interval"][0], index["interval"][1],
            " · %d questions" % index["questions"] if index.get("questions") else ""))
    out.append('<div class="tiles" style="flex:1 1 420px">')
    for name, label in CATEGORIES.items():
        found = index["categories"].get(name)
        parts = [one["name"] for one in components if one["category"] == name and one["counted"]]
        beside = ["%s %s" % (one["name"], _percent(one["score"])) for one in components if one["category"] == name and one.get("diagnostic") and one["score"] is not None]
        here = [one["name"] for one in components if one["category"] == name and not one.get("diagnostic")]
        out.append('<div class="tile"><div class="label">%s</div><div class="value">%s</div><div class="label">%s</div></div>' % (
            escape(label), "%.1f" % found["value"] if found else "-",
            escape(", ".join(parts)) if found else escape(
                ("no counted score: %s" % ", ".join(here) if here else "not measured" + "".join(": " + why for why in NO_COUNTED.get(name, []))) + (". Diagnostic, not counted: " + ", ".join(beside) if beside else ""))))
    out.append("</div></div>")
    # With the number: at most two caveats, the ones a reader needs before the number is used. Everything else that is true of the
    # index is under "Read before using a score", in full, as in the text report.
    if index["value"] is not None:
        out += ['<p class="note" style="color:var(--ink)">%s.</p>' % escape(one["words"].rstrip(".")) for one in index.get("says_first") or []]
    out.append('<p class="note">The index is the mean of the measured categories, each the mean of its components.%s</p></section>' % (
                   ("" if index.get("complete") or index["value"] is None else " Without a counted score here: %s." % escape(
                       ", ".join(one["name"] for one in components if not one["counted"] and not one.get("diagnostic"))))
                   + (" It holds %s." % escape(index["holds"].rstrip(".")) if index.get("holds") and index.get("complete") and index["value"] is not None else "")))
    # The extension: apart from the index, each benchmark with its own number of tasks passed.
    beyond = summary.get("extension") or {}
    if beyond.get("components") or beyond.get("left_out"):
        out.append('<section class="card"><h2>%s</h2><p class="note" style="margin:0 0 12px">%s Its own numbers, never part of the index and not averaged with each other.</p><div class="rows">' % (
            escape(beyond.get("name") or "The extension"), escape(beyond.get("question") or "")))
        for one in beyond.get("components") or []:
            out.append('<div class="name">%s<div class="meta">%s</div></div><div>%s</div><div class="figure">%s<div class="meta">%s</div></div>' % (
                escape(one["name"]), escape(one["panel"]), _bar(one), "%d of %d tasks" % (one["passed"], one["tasks"]) if one["score"] is not None else "no result",
                "%s to %s" % (_percent(one["interval"][0]), _percent(one["interval"][1])) if one.get("interval") else escape(_state(one))))
        out.append("</div>%s</section>" % "".join('<p class="note">%s was not asked: %s.</p>' % (escape(name), escape(why)) for name, why in (beyond.get("left_out") or {}).items()))
    # The shape across the benchmarks.
    drawn = _radar([(one["component"], one["name"], one.get("floor") or 0.0, _mark([one])) for one in _by_category(components)],
                   [(setup["model"]["label"], {one["component"]: one for one in components})])
    if drawn:
        out.append('<section class="card"><h2>Across the benchmarks</h2>%s<p class="note">%s</p></section>' % (drawn, RADAR_NOTE))
    # Scores.
    out.append('<section class="card"><h2>Component scores</h2><div class="rows">')
    for one in components:
        budget = one.get("reply_budget") or {}  # beside the score: how many replies got as far as an answer, and how many the limit cut off
        spent = "".join(" · %s %.0f%%" % (words, 100 * budget[key]) for key, words in (("reached_an_answer_share", "reached an answer"), ("ran_out_of_tokens_share", "ran out of tokens"))
                        if budget.get(key) is not None)
        out.append('<div class="name">%s<div class="meta">%s</div></div><div>%s</div><div class="figure">%s<div class="meta">%s</div></div>' % (
            escape(one["name"]), escape(one["panel"] + spent), _bar(one), _percent(one["score"]),
            "%s to %s" % (_percent(one["interval"][0]), _percent(one["interval"][1])) if one.get("interval") else "no score"))
    out.append('<div></div><div><svg viewBox="0 0 600 14" role="presentation">%s</svg></div><div></div>' % "".join(
        '<text x="%g" y="11" text-anchor="%s">%d%%</text>' % (6 * tick, "start" if tick == 0 else "end" if tick == 100 else "middle", tick) for tick in (0, 25, 50, 75, 100)))
    floors = ["%s, %s" % (one["name"], one.get("floor_is") or definition.GUESSING) for one in components if one.get("floor")]
    out.append('</div><p class="note">The thin line across the end of each bar is the 95%% interval.%s</p></section>' % escape(
        " A dashed tick marks the floor where it is not zero, which is what scores: %s." % "; ".join(floors) if floors else ""))
    # What a reader must know first.
    noted = [("The index", line) for line in index.get("read_before") or []] + [(one["name"], line) for one in components for line in one.get("remarks", [])] + [
        (one["name"], line) for one in beyond.get("components") or [] for line in one.get("remarks", [])] + [
        (one["name"], _state(one)) for one in components if one["score"] is None]
    if noted:
        out.append('<section class="card"><h2>Read before using a score</h2>')
        out += ['<div class="flag"><strong>%s.</strong> %s</div>' % (escape(name), escape(line)) for name, line in noted]
        out.append("</section>")
    # Reply limits.
    curved = [one for one in components if one.get("passed_within") and one["score"] is not None]
    if curved:
        out.append('<section class="card"><h2>Would a smaller reply limit have changed the score?</h2><div class="multiples">')
        for one in curved:
            out.append("<div><h3>%s</h3>%s</div>" % (escape(one["name"]), _curve(one)))
        out.append('</div><p class="note">Each point is the score if only replies that ended within that many tokens had counted. A line that is '
                   "still rising at its last point means the limit used may be too small; a line that went flat early means a smaller one would do.</p></section>")
    # Every figure again, as a table.
    out.append('<section class="card"><h2>All figures</h2><div class="scroll"><table><thead><tr><th>Component</th><th>Score</th><th>95% interval</th><th>Questions</th>'
               '<th>Reached an answer</th><th>Ran out of tokens</th><th>Median tokens</th><th>Time</th><th>Tokens/s</th><th class="words">State</th></tr></thead><tbody>')
    for one in components:
        out.append('<tr><td>%s</td><td>%s</td><td>%s</td><td>%d</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td class="words">%s</td></tr>' % (
            escape(one["name"]), _percent(one["score"]),
            "%s to %s" % (_percent(one["interval"][0]), _percent(one["interval"][1])) if one.get("interval") else "-", one["questions"],
            _budget(one, "reached_an_answer"), _budget(one, "ran_out_of_tokens") if one.get("reply_budget") else "-" if one.get("cut_off") is None else one["cut_off"],
            one.get("median_tokens") or "-", _time(one.get("wall_seconds")),
            one.get("tokens_per_second") or "-", escape(_state(one))))
    out.append("</tbody></table></div>")
    if any(one.get("reply_budget") for one in components):
        without = ["%s: %s" % (one["name"], one["reply_budget"]["no_reached_an_answer_because"]) for one in components
                   if one.get("reply_budget") and one["reply_budget"].get("no_reached_an_answer_because")]
        out.append('<p class="note">Reached an answer: the reply ended on its own with text outside its thinking, or for programs the harness found one. Ran out of tokens: '
                   "the reply limit cut the reply off, or for conversations a reply of it. A reply cut off in its thinking has no answer at all.%s</p>" % escape(
                       " No figure for %s." % "; ".join(without) if without else ""))
    if summary.get("projected_hours"):
        lacks = {name: names for name, names in (summary.get("projection_lacks") or {}).items() if name in summary["projected_hours"]}
        out.append('<p class="note">At the speed and reply lengths seen here, the components of this run would need about: %s.%s</p>' % (escape(
            ", ".join("%s %.1f h" % pair for pair in summary["projected_hours"].items())), escape(
            " Not in those figures, because this run did not ask them: %s." % "; ".join("%s %s" % (name, ", ".join(names)) for name, names in lacks.items())) if lacks else ""))
    if setup.get("shared_machine"):  # the same words as the text report
        out.append('<p class="note" style="color:var(--ink)">This run shared the machine with other work on other cards. Its scores stand, its times and speeds are no timing evidence.</p>')
    out.append('<p class="note">Model file sha256 %s · %s · %d at once · Runner %s%s</p></section>' % (
        escape(setup["model"]["sha256"]), escape(setup["runtime"]), setup["slots"], escape(setup["commit"] or "unknown"),
        escape("".join(" · " + line for line in summary.get("other_versions") or []))))
    out.append('<p class="note">An interval treats each question as one draw, so it covers the choice of questions and the luck of this one run together. '
               "Scores belong to this model file, this sampler, these reply limits and this machine's setup, and are not comparable with published numbers.</p>"
               '<p class="note">%s</p></div></body></html>' % STAYS_HERE)
    return "\n".join(out)


def _row_bar(label: str, score: Optional[float], interval: Optional[List[float]], floor: float = 0.0) -> str:
    return _bar({"name": label, "score": score, "interval": interval, "floor": floor})


def comparison_page(tier: str, summaries: List[Mapping[str, Any]], pairs: List[Mapping[str, Any]], used: List[str], widened: Optional[str] = None,
                    no_shared: str = "", verified_note: Optional[str] = None, said: Sequence[str] = (), told: Sequence[str] = (), extension: Sequence[str] = ()) -> str:
    """Several models on the same panels: their index and each component as rows on one scale, then every pair's difference.
    `widened` says by how much the intervals of the differences were widened for the number of pairs, when there are several.
    Without a component that every run counts (`used` is empty) there is no index to set side by side: `no_shared` says so.
    `verified_note` is the one sentence about which runs are verified; runs that are not are drawn and compared as any others.
    `said` are the sentences about what the runs differ in beyond their model, and what the comparison did about each.
    `told` are the caveats beside the scores that are compared: what counts as not right without a grade that says so, and what grades are not protected against."""
    ranked = sorted(summaries, key=lambda one: -(one["index"]["value"] or -1))
    names = [(one["component"], one["name"], one.get("floor") or 0.0) for one in summaries[0]["components"]]
    axis = '<div></div><div><svg viewBox="0 0 600 14" role="presentation">%s</svg></div><div></div>' % "".join(
        '<text x="%g" y="11" text-anchor="%s">%d%%</text>' % (6 * tick, "start" if tick == 0 else "end" if tick == 100 else "middle", tick) for tick in (0, 25, 50, 75, 100))
    out: List[str] = ['<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
                      "<title>Capability index: %d models</title><style>%s</style></head><body class=\"viz-root\"><div class=\"wrap\">" % (len(summaries), STYLE),
                      "<h1>Capability index: %d models</h1>" % len(summaries),
                      '<p class="sub">InferGrade capability index, experimental candidate · tier %s · %s</p>' % (
                          escape(tier), "the same mode for every model; what else differs is said with the index" if said else "the same questions, limits and mode for every model")]
    if used:
        out.append('<section class="card"><h2>Index</h2><div class="rows">')
        for one in ranked:
            index = one["index"]
            value, interval = (index["value"] / 100, [index["interval"][0] / 100, index["interval"][1] / 100]) if index["value"] is not None else (None, None)
            out.append('<div class="name" title="%s">%s<div class="meta">%s</div></div><div>%s</div><div class="figure">%s<div class="meta">%s</div></div>' % (
                escape(one["setup"]["model"]["label"]), escape(one["setup"]["model"]["label"]),
                "over the components every run counts" if index.get("shared_only") else "all components" if index.get("complete") else "partial",
                _row_bar(one["setup"]["model"]["label"], value, interval), "-" if value is None else "%.1f%s" % (index["value"], "*" if index.get("estimated") else ""),
                "%.1f to %.1f" % tuple(index["interval"]) if value is not None else "no score"))
        out.append(axis + '</div><p class="note">The thin line across the end of each bar is the 95%% interval.%s%s</p>%s</section>' % (
            " Two overlapping intervals decide nothing: the differences below, paired by question, do." if pairs else "",
            " * " + ESTIMATED if any(one["index"].get("estimated") for one in ranked) else "",
            ('<p class="note">%s.</p>' % escape(verified_note.rstrip(".")) if verified_note else "")
            + "".join('<p class="note flag">%s.</p>' % escape(line) for line in (*said, *told))))
    else:
        out.append('<section class="card"><h2>Index</h2><p class="note" style="color:var(--ink)">%s</p>%s</section>' % (
            escape(no_shared), "".join('<p class="note flag">%s.</p>' % escape(line) for line in said)))
    shown = [(one["setup"]["model"]["label"], {item["component"]: item for item in one["components"]}) for one in ranked[:len(SERIES)]]
    drawn = _radar([(one["component"], one["name"], one.get("floor") or 0.0, _mark([results[one["component"]] for _, results in shown]))
                    for one in _by_category(summaries[0]["components"])], shown)
    if drawn:
        out.append('<section class="card"><h2>Across the benchmarks</h2>%s<p class="note">%s%s</p></section>' % (
            drawn, RADAR_NOTE, " The chart shows the three highest; every model is in the rows below." if len(ranked) > len(SERIES) else ""))
    out.append('<section class="card"><h2>Components</h2>')
    for component, name, floor in names:
        out.append('<h3 style="font-size:13px;margin:14px 0 6px">%s</h3><div class="rows">' % escape(name))
        for one in ranked:
            part = next(item for item in one["components"] if item["component"] == component)
            out.append('<div class="meta" style="color:var(--ink)" title="%s">%s</div><div>%s</div><div class="figure">%s<div class="meta">%s</div></div>' % (
                escape(one["setup"]["model"]["label"]), escape(one["setup"]["model"]["label"]), _row_bar(one["setup"]["model"]["label"], part["score"], part.get("interval"), part.get("floor") or floor), _percent(part["score"]),
                escape(_state(part)) if part["score"] is None or not part["counted"] else "%s to %s" % (_percent(part["interval"][0]), _percent(part["interval"][1]))))
        out.append("</div>")
    out.append('<div class="rows">%s</div></section>' % axis)
    if pairs:
        out.append('<section class="card"><h2>Differences on the same questions</h2><div class="scroll"><table><thead><tr><th>First minus second</th><th>Index</th>'
                   '<th>Interval</th><th class="words">Verdict</th>%s</tr></thead><tbody>' % "".join("<th>%s</th>" % escape(name) for component, name, _ in names if component in used))
        for pair in pairs:
            verdict = pair["sentence"]
            cells = "".join("<td>%+.1f<br><span style=\"color:var(--ink-2)\">%+.1f to %+.1f</span></td>" % (
                pair["components"][component]["difference"], *pair["components"][component]["interval"]) for component, _, _ in names if component in used)
            out.append('<tr><td>%s − %s</td><td>%+.1f</td><td>%+.1f to %+.1f</td><td class="words">%s</td>%s</tr>' % (
                escape(pair["first"]), escape(pair["second"]), pair["index_difference"], pair["interval"][0], pair["interval"][1], escape(verdict), cells))
        out.append('</tbody></table></div><p class="note">In points. A pair counts as different only when the interval of its difference excludes zero. %s'
                   "Only components that every model has a counted score for are used: %s.</p>" % (
                       escape(widened[0].upper() + widened[1:] + ". ") if widened else "The intervals are at 95%. ",
                       escape(", ".join(name for component, name, _ in names if component in used))))
        out += ['<p class="note flag">%s − %s: %s.</p>' % (escape(pair["first"]), escape(pair["second"]), escape(pair["caution"])) for pair in pairs if pair.get("caution")]
        out.append("</section>")
    if extension:  # apart from the index: each run's tasks passed, and each pair on the tasks that both asked
        out.append('<section class="card"><h2>The extension</h2><p class="note" style="margin:0 0 8px">Its own numbers, never part of an index or of its difference.</p>%s</section>' % "".join(
            '<p class="note flag">%s.</p>' % escape(line) for line in extension))
    out.append('<p class="note">Each interval treats a question as one draw for each model, so it covers the choice of questions and the luck of these runs together. '
               "Scores belong to each model file, its sampler and the reply limits used, and are not comparable with published numbers.</p>"
               '<p class="note">%s</p></div></body></html>' % COMPARISON_STAYS_HERE)
    return "\n".join(out)
