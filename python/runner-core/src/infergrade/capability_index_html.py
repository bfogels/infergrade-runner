"""One self-contained HTML page for a capability index report: no script, no network, light and dark.

`page(summary)` takes what `capability_index.write_report` saves as index-report.json. Every number on the page is in that
file; nothing is computed here but positions and the rounding of the headline. Charts are inline SVG, each mark carries its
value as a tooltip, and the table "All figures" holds every figure again, with its decimal.

The look is one stylesheet, runtime/capability_index/report.css, which every page writer inlines: this module, and
scripts/setup_effects_html.py, scripts/speed_grid_html.py and scripts/reply_budget_html.py, which take `head`, `closed`,
`AXIS` and the small formatters from here. The Hub serves a copy of that file; `STYLE_SHA256` is what a copy is held to.
"""

from __future__ import annotations

import hashlib
from html import escape
import math
import re
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from . import capability_index_at_once as at_once_measured
from . import capability_index_batches as batches
from . import capability_index_definition as definition
from . import capability_index_evidence as evidence
from . import public_harness_card_sampling as card_sampling
from . import split_model
from .paths import runner_root

# The same names and reasons as the text report. The index run puts its own definition's here when it works with another one.
_PARTS, _, _, _, CATEGORIES, NO_COUNTED = definition.tables(definition.load())
STATE = definition.state_words(definition.load())
NAME = definition.index_words(definition.load())  # "capability index v0.2"
ESTIMATED = "An estimated index: not everything that the index counts was measured, and the mean of what was measured stands in for the whole."
# A score is measured when the harness graded it. Verified is more, and is said where it holds. A number that is not verified is shown
# as any other, with one line of what lacks it and why: it carries no mark, because nothing about the number is less than it says.
VERIFIED = "Verified: an offline regrade gave the same grades for every counted score, and no answer holds thinking text."
ALL_VERIFIED = "Every run here is verified: an offline regrade gave the same grades for each compared score, and no answer holds thinking text."

STYLE_FILE = "runtime/capability_index/report.css"  # below Runner's root, and in capability_index_files.needed()
# A copy of Runner without the file still writes a report that can be read: the page then has the system's own look.
_PLAIN = ".ig-report{font:15px/1.5 system-ui,sans-serif;max-width:960px;margin:0 auto;padding:20px}.ig-report svg{display:block;width:100%;height:auto;overflow:visible}"


def _style() -> str:
    try:
        return (runner_root() / STYLE_FILE).read_text(encoding="utf-8")
    except OSError:
        return _PLAIN


STYLE = _style()
STYLE_SHA256 = hashlib.sha256(STYLE.encode("utf-8")).hexdigest()  # of the file's bytes: it is read and inlined as it is
MUCH_RAN_OUT = 0.10  # a score is marked where it stands when more than this share of its replies ran out of tokens
MISSING = "—"  # no value. A minus is "−", so the two are never the same mark
TAIL = "</div></body></html>"
# The scale under the bars is text of the page, so it keeps its size when a narrow screen shrinks the bars.
AXIS = '<div class="ci-axis" aria-hidden="true">%s</div>' % "".join('<span style="left:%d%%">%d%%</span>' % (tick, tick) for tick in (0, 25, 50, 75, 100))
AXIS_ROW = '<div class="ci-row ci-axis-row"><div></div><div class="ci-plot">%s</div><div></div></div>' % AXIS


def head(title: str, eyebrow: str, heading: str, lede: str = "") -> str:
    """The top of every report page: the document's head with the stylesheet inlined, what kind of report it is, whose, and one line under it."""
    return ('<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">\n'
            '<title>%s</title><style>%s</style></head><body class="ig-report"><div class="wrap">\n'
            '<p class="eyebrow">%s</p><h1>%s</h1>%s' % (escape(title), STYLE, escape(eyebrow), escape(heading), '<p class="lede">%s</p>' % escape(lede) if lede else ""))


def closed(title: str, inside: str, beside: str = "") -> str:
    """A section that is closed until the reader opens it. No script: a <details>. `beside` is a word or two next to its title."""
    return '<details class="card"><summary><h2>%s</h2>%s</summary>%s</details>' % (
        escape(title), '<span class="note">%s</span>' % escape(beside) if beside else "", inside)


def day(written: Optional[str]) -> str:
    """"24 Dec 2026" for a report's own time stamp, or the stamp itself where it is of another form."""
    try:
        found = time.strptime(str(written)[:10], "%Y-%m-%d")
    except ValueError:
        return str(written or "")
    return "%d %s %d" % (found.tm_mday, ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")[found.tm_mon - 1], found.tm_year)


def minus(text: str) -> str:
    """A number's hyphen as a minus sign."""
    return re.sub(r"(?<![\w.])-(?=\d)", "−", text)


def sentence(text: str) -> str:
    """A remark as a sentence of a page: it starts with a capital, and one of a thing is one."""
    text = re.sub(r"\b1 programs were\b", "1 program was", text.strip())
    return text[:1].upper() + text[1:]


def machine_of(seen: Mapping[str, Any]) -> str:
    """The cards of a machine by name, each name once, or its chip, or its system."""
    names = [gpu["name"] for gpu in seen.get("gpus") or []]
    counted = ["%s%s" % ("%d × " % names.count(name) if names.count(name) > 1 else "", name) for name in dict.fromkeys(names)]
    return ", ".join(counted) or seen.get("chip") or seen["system"]


COMPONENT_NAMES: Dict[str, str] = {name: spec["name"] for name, spec in _PARTS.items()}  # of the index in use, also set there
TIER_NAMES: Dict[str, str] = {}  # what a reader sees for a tier's id, where the index in use gives its tiers names (capability_index.use)
SEVERAL_MACHINES = "Its benchmarks ran on different machines, so times and speeds are each row's own, and there is no estimate for other tiers"


def machine_key(seen: Optional[Mapping[str, Any]]) -> Any:
    """What tells a row's machine from another: the names of its cards, its processor and its system. None where it is not known."""
    return (tuple(card["name"] for card in seen["cards"]), seen["processor"], seen["system"]) if seen else None


def machine_words(seen: Mapping[str, Any], among: Sequence[Mapping[str, Any]]) -> str:
    """A row's machine by its cards, with its processor where another machine of the run has the same cards."""
    name = machine_of({"gpus": seen["cards"], "chip": seen["processor"], "system": seen["system"]})
    alike = sum([card["name"] for card in one["cards"]] == [card["name"] for card in seen["cards"]] for one in among) > 1
    return "%s with %s" % (name, seen["processor"]) if alike and seen["cards"] and seen["processor"] else name


def row_machine(one: Mapping[str, Any], among: Sequence[Mapping[str, Any]]) -> str:
    return " and ".join(machine_words(seen, among) for seen in [one["machine"], *one.get("other_machines", [])]) if one.get("machine") else MISSING


def _percent(value: Optional[float]) -> str:
    return MISSING if value is None else "%.1f%%" % (100 * value)


def _whole(value: float) -> int:
    return int(math.floor(value + 0.5))


def _time(seconds: Optional[float]) -> str:
    if seconds is None:
        return MISSING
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
    if budget.get(which) is None or budget.get(which + "_share") is None:  # no share without a reply: the harness broke off before the first one
        return MISSING
    return "%d of %d (%.0f%%)" % (budget[which], budget["replies"], 100 * budget[which + "_share"])


def _questions(count: Any, unit: str = "question") -> str:
    return "%s %s%s" % (format(count, ","), unit, "" if count == 1 else "s")


def _ran_out(one: Mapping[str, Any]) -> Tuple[str, bool]:
    """("3 of 50 hit the reply limit", whether that is much): the replies behind a score that ran out of room, and with escalating limits the
    ones that ran out even at the last limit, since what a report says of a question is about its last reply. Nothing where none did: a row of
    zeros says nothing. Much is more than a tenth, and is then set in the text's own colour."""
    budget, climbed = one.get("reply_budget") or {}, one.get("escalation") or {}
    count, whole = (budget.get("ran_out_of_tokens"), budget.get("replies")) if budget.get("replies") else (one.get("cut_off"), one.get("questions"))
    if climbed.get("not_ended_at_the_ceiling") is not None:
        count = climbed["not_ended_at_the_ceiling"]
    if one.get("score") is None or not count or not whole:
        return "", False
    thinking = "" if climbed.get("rungs") or not budget.get("ran_out_while_thinking") else ", %d still thinking" % budget["ran_out_while_thinking"]
    return "%d of %d hit the %sreply limit%s" % (count, whole, "last " if climbed.get("rungs") else "", thinking), count > MUCH_RAN_OUT * whole


def _beside(one: Mapping[str, Any]) -> Tuple[str, bool]:
    """What stands beside a score on its row: many empty replies first, because the score may then say nothing about the model, and the replies that ran out."""
    ran_out, much = _ran_out(one)
    found = one.get("empty_replies") or {}
    if one.get("score") is None or not found.get("many"):
        return ran_out, much
    return "Many empty replies: %d of %d%s" % (found["unexplained"], found["of"], " · " + ran_out if ran_out else ""), True


def _bar(one: Mapping[str, Any], colour: str = "var(--series)") -> str:
    """One score from 0 to 100%: a bar from the baseline, its 95% interval as a line across its end, and the floor as a dashed tick.
    The interval and the tick have a rim in the colour of the card, so they can be seen on a bar of any colour. The Hub draws the same bar."""
    width, height, mid = 600.0, 30.0, 15.0
    if one["score"] is None:
        return '<svg class="ci-bar" viewBox="0 0 %d %d" role="img" aria-label="%s: no score"><line x1="0" y1="%g" x2="%g" y2="%g" stroke="var(--line2)" stroke-dasharray="2 6"/></svg>' % (
            width, height, escape(one["name"]), mid, width, mid)
    score, (low, high) = one["score"], one["interval"]
    end = max(4.0, score * width)
    parts = ['<svg class="ci-bar" viewBox="0 0 %d %d" role="img" aria-label="%s: %s, 95%% interval %s to %s">' % (
        width, height, escape(one["name"]), _percent(score), _percent(low), _percent(high)),
        '<line x1="0" y1="%g" x2="%g" y2="%g" stroke="var(--line)"/>' % (height - 1, width, height - 1)]
    for tick in (0.25, 0.5, 0.75, 1.0):
        parts.append('<line x1="%g" y1="3" x2="%g" y2="%g" stroke="var(--line)"/>' % (tick * width, tick * width, height - 1))
    parts.append('<path d="M0 %g H%g a4 4 0 0 1 4 4 V%g a4 4 0 0 1 -4 4 H0 Z" fill="%s"><title>%s: %s</title></path>' % (
        mid - 8, end - 4, mid + 4, colour, escape(one["name"]), _percent(score)))
    for stroke, wide in (("var(--surface)", 4.5), ("var(--text)", 1.5)):
        parts.append('<g stroke="%s" stroke-width="%g" stroke-linecap="round"><line x1="%g" y1="%g" x2="%g" y2="%g"/><line x1="%g" y1="%g" x2="%g" y2="%g"/>'
                     '<line x1="%g" y1="%g" x2="%g" y2="%g"/><title>95%% interval: %s to %s</title></g>' % (
                         stroke, wide, low * width, mid, high * width, mid, low * width, mid - 4, low * width, mid + 4, high * width, mid - 4, high * width, mid + 4,
                         _percent(low), _percent(high)))
    if one.get("floor"):
        x = one["floor"] * width
        parts.append('<line x1="%g" y1="1" x2="%g" y2="%g" stroke="var(--surface)" stroke-width="4.5"/>'
                     '<line x1="%g" y1="1" x2="%g" y2="%g" stroke="var(--text)" stroke-width="1.5" stroke-dasharray="4 3"><title>Floor, the score without the skill: %s</title></line>' % (
                         x, x, height - 1, x, x, height - 1, _percent(one["floor"])))
    return "".join(parts) + "</svg>"


def _row(name: str, meta: str, drawn: str, figure: str, under: str, mark: Tuple[str, bool] = ("", False), title: str = "", swatch: str = "") -> str:
    """One row of a block of bars: the name with a line under it, the bar, and the figure with its interval and what a reader must see beside it."""
    return ('<div class="ci-row"><div class="ci-name"%s><b>%s%s</b>%s</div><div class="ci-plot">%s</div><div class="ci-figure"><b>%s</b><span class="meta">%s</span>%s</div></div>' % (
        ' title="%s"' % escape(title) if title else "", '<i class="ci-swatch" style="background:%s"></i>' % swatch if swatch else "", escape(name),
        '<span class="meta">%s</span>' % escape(meta) if meta else "", drawn, escape(figure), escape(under), '<span class="%s">%s</span>' % ("mark" if mark[1] else "meta", escape(mark[0])) if mark[0] else ""))


def _component_row(one: Mapping[str, Any], name: Optional[str] = None, meta: Optional[str] = None) -> str:
    asked = _questions(one["questions"], _unit(one))
    role = "" if one["counted"] or one["score"] is None else " · diagnostic, not counted" if one.get("diagnostic") else " · not counted"
    return _row(name or one["name"], asked + role if meta is None else meta, _bar(one), _percent(one["score"]) if one["score"] is not None else "No score",
                "%s to %s" % (_percent(one["interval"][0]), _percent(one["interval"][1])) if one.get("interval") else _state(one) if one["score"] is None else "", _beside(one))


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
            left, y(tick), width - 8, y(tick), "var(--line2)" if tick == 0 else "var(--line)", left - 5, y(tick) + 4, 100 * tick))
    if len(steps) > 1:
        parts.append('<polyline fill="none" stroke="var(--series)" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="%s"/>' % " ".join(
            "%g,%g" % (x(index), y(share)) for index, share in enumerate(shares)))
    for index, ((step, points), share) in enumerate(zip(steps, shares)):
        parts.append('<circle cx="%g" cy="%g" r="4" fill="var(--series)" stroke="var(--surface)" stroke-width="2"><title>Within %s tokens: %s (%g points of %d)</title></circle>' % (
            x(index), y(share), format(int(step), ","), _percent(share), points, one["questions"]))
        if index in (0, len(steps) - 1) or len(steps) <= 4:
            parts.append('<text x="%g" y="%g" text-anchor="middle">%s</text>' % (x(index), height - 4, "%dK" % (int(step) // 1024)))
    parts.append('<text x="%g" y="%g" text-anchor="end" style="fill:var(--text)">%s</text>' % (width - 8, max(top + 8, y(shares[-1]) - 8), _percent(shares[-1])))
    return "".join(parts) + "</svg>"


STAYS_HERE = "Experimental. The run uploads nothing. Only a worker that took it as a Hub job, or `deliver`, sends the report, which can become public there."  # the same words as the text report
COMPARISON_STAYS_HERE = "Experimental. This comparison stays on this machine: nothing uploads it."
# Blue, orange, and the text colour for a third: the Hub's three, which stay apart pair by pair, also for colour-blind readers.
SERIES = ("var(--series)", "var(--series-2)", "var(--series-3)")
# What a row counts, where it is not questions. A display map by benchmark: the report's own count is `questions` for every row.
UNITS = {"tau2_retail": "conversation", "terminal_bench": "task", "terminal_bench_4": "task"}


def _unit(one: Mapping[str, Any]) -> str:
    return UNITS.get(one.get("component"), "question")


def _radar(axes: Sequence[Tuple[str, str]], series: Sequence[Tuple[str, Mapping[str, Optional[float]]]]) -> str:
    """Every category as a spoke, every run as an outline: small, in a closed section under the bars, for a reader who wants the shape.
    `axes` are (category, its name); `series` are (label, {category: its value as a share, or none}). At most three outlines: more would not stay apart."""
    count = len(axes)
    if count < 3 or not 1 <= len(series) <= len(SERIES) or any(sum(values.get(name) is not None for name, _ in axes) < 3 for _, values in series):
        return ""  # an outline needs three corners: with fewer categories measured it is a stroke that says nothing
    width, height, cx, cy, radius = 400.0, 330.0, 200.0, 166.0, 92.0

    def angle(index: float) -> float:
        return -math.pi / 2 + 2 * math.pi * index / count

    def at(index: float, share: float) -> Tuple[float, float]:
        return cx + radius * share * math.cos(angle(index)), cy + radius * share * math.sin(angle(index))

    def points(shares: Sequence[Tuple[int, float]]) -> str:
        return " ".join("%.1f,%.1f" % at(index, share) for index, share in shares)

    parts = ['<svg viewBox="0 0 %d %d" role="img" aria-label="%s on the %d categories of the index, each from 0 to 100. The same figures are in the rows above.">' % (
        width, height, escape(series[0][0]) if len(series) == 1 else "%d runs" % len(series), count)]
    for ring in (0.25, 0.5, 0.75, 1.0):
        parts.append('<polygon points="%s" fill="none" stroke="%s"/>' % (points([(index, ring) for index in range(count)]), "var(--line2)" if ring == 1.0 else "var(--line)"))
        if ring in (0.5, 1.0):  # the scale is written on the rings half-way between two spokes, where no score is marked
            x, y = at(0.5, ring * math.cos(math.pi / count))
            parts.append('<text x="%.1f" y="%.1f">%d</text>' % (x + 3, y - 2, 100 * ring))
    for index, (_, name) in enumerate(axes):
        x, y = at(index, 1.0)
        across, down = math.cos(angle(index)), math.sin(angle(index))
        anchor = "middle" if abs(across) < 0.3 else "start" if across > 0 else "end"
        words = name.split(" and ") if len(name) > 14 and " and " in name else [name]
        words = [word + (" and" if place < len(words) - 1 else "") for place, word in enumerate(words)]
        lx, ly = at(index, 1.0 + 13 / radius)
        ly += -13 * (len(words) - 1) - 2 if down < -0.3 else 12 if down > 0.3 else -6.5 * (len(words) - 1) + 4
        parts.append('<line x1="%g" y1="%g" x2="%.1f" y2="%.1f" stroke="var(--line)"/>' % (cx, cy, x, y))
        parts += ['<text class="ci-spoke" x="%.1f" y="%.1f" text-anchor="%s">%s</text>' % (lx, ly + 13 * line, anchor, escape(word)) for line, word in enumerate(words)]
    for colour, (label, values) in zip(SERIES, series):
        have = [(index, values[name]) for index, (name, _) in enumerate(axes) if values.get(name) is not None]
        if len(have) == count:
            parts.append('<polygon points="%s" fill="%s" fill-opacity="%s" stroke="%s" stroke-width="2" stroke-linejoin="round"/>' % (
                points(have), colour, "0.14" if len(series) == 1 else "0.07", colour))
        else:  # an outline with gaps: only neighbours that both have a value are joined, round the circle
            there = dict(have)
            for index, share in have:
                after = (index + 1) % count
                if after in there and after != index:
                    parts.append('<polyline points="%s" fill="none" stroke="%s" stroke-width="2" stroke-linecap="round"/>' % (points([(index, share), (after, there[after])]), colour))
        for index, share in have:
            x, y = at(index, share)
            parts.append('<circle cx="%.1f" cy="%.1f" r="4" fill="%s" stroke="var(--surface)" stroke-width="2"><title>%s · %s: %.1f</title></circle>' % (
                x, y, colour, escape(label), escape(axes[index][1]), 100 * share))
    return '<div class="ci-radar">%s</svg></div>' % "".join(parts)


def _by_category(components: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    """Benchmarks of one category stand together, in the order the index lists its categories."""
    order = list(CATEGORIES)
    return sorted(components, key=lambda one: order.index(one["category"]) if one.get("category") in order else len(order))


def _headline(index: Mapping[str, Any], components: Sequence[Mapping[str, Any]]) -> str:
    """The index where it stands first: a whole number, because its interval is many points wide. The decimal is its tooltip, and in "All figures"."""
    label = "Capability index%s" % ("" if index.get("estimated") or index.get("complete") or index["value"] is None else ", partial")
    if index["value"] is None:
        return ('<div class="ci-hero"><p class="ci-label">%s</p><p class="ci-value">%s</p><p class="note">No component is counted. %s.</p></div>' % (
            label, MISSING, escape("; ".join("%s: %s" % (one["name"], one.get("why_not_counted") or "not counted") for one in components))))
    star = "*" if index.get("estimated") else ""
    return ('<div class="ci-hero"><p class="ci-label">%s</p><p class="ci-value" title="%.1f%s, 95%% interval %.1f to %.1f">%d%s</p>'
            '<p class="ci-of">likely %d to %d%s</p>%s</div>' % (
                label, index["value"], star, index["interval"][0], index["interval"][1], _whole(index["value"]), star, _whole(index["interval"][0]), _whole(index["interval"][1]),
                " · %s" % _questions(index["questions"]) if index.get("questions") else "",
                '<p class="meta">%s</p>' % escape(index["holds"].rstrip(".")) if index.get("holds") and index.get("complete") and not index.get("estimated") else ""))


def _categories(index: Mapping[str, Any], components: Sequence[Mapping[str, Any]]) -> str:
    """The index's categories as rows on one scale. A category that is one counted benchmark is one row, with the benchmark under its name;
    a category of several has a line of its own with its value, and a row for each benchmark."""
    out = ['<div class="rows">']
    for name, label in CATEGORIES.items():
        found, here = index["categories"].get(name), [one for one in components if one["category"] == name]
        if found and len(here) == 1 and here[0]["counted"]:
            out.append(_component_row(here[0], label, "%s · %s" % (here[0]["name"], _questions(here[0]["questions"], _unit(here[0])))))
            continue
        beside = ["%s %s" % (one["name"], _percent(one["score"])) for one in here if one.get("diagnostic") and one["score"] is not None]
        asked = [one["name"] for one in here if not one.get("diagnostic")]
        # A benchmark that is shown has its own row beneath, with its number: the line over it says only that the category has no counted score.
        without = "no counted score" if asked or beside else "not measured" + "".join(": " + why for why in NO_COUNTED.get(name, []))
        out.append('<div class="ci-group"><span>%s</span><span%s>%s</span></div>' % (
            escape(label), "" if found else ' class="meta"', "%.1f" % found["value"] if found else escape(without)))
        out += [_component_row(one) for one in here]
    out.append(AXIS_ROW + "</div>")
    return "".join(out)


def _setup(summary: Mapping[str, Any]) -> str:
    """How the run was set up, as a table: what a reader needs to repeat it, and nothing that the first line has to carry."""
    setup, index, components = summary["setup"], summary["index"], summary["components"]
    model, sampler = setup["model"], setup["model"].get("sampler") or {}
    held = model.get(split_model.FIELD)
    parts = len(held["parts"]) if held else 0
    rows = [("Model file", "%s%s" % (escape(model["label"]), " (%s%s)" % (escape(model["file"]), ", the first of %d files" % parts if parts else "") if model.get("file") else "")),
            ("Its split manifest digest" if held else "Its sha256", '<span class="mono">%s</span>' % escape(held["sha256"] if held else model["sha256"])),
            *([("Quant by", "%s <span class=\"meta\">%s at %s</span>" % (escape(maker_words(model)), escape(model["source"].get("repository") or ""),
                                                                      escape(str(model["source"].get("revision") or "")[:12])))] if provider_of(model) else []),
            ("Machines", escape("; ".join(machine_words(seen, setup["machines"]) for seen in setup["machines"]))) if setup.get("machines") else
            ("Machine", escape(machine_of(setup["machine"]) + (" · %s" % setup["machine"]["os"] if setup["machine"].get("os") else ""))),
            ("Tier", escape(TIER_NAMES.get(setup["tier"], str(setup["tier"])))),
            ("How it was asked", "%s%s" % (escape(sentence(evidence.way_words(setup))), "" if evidence.sampler_that_followed(setup) else escape(": " + ", ".join("%s %s" % (key.replace("_", " "), value) for key, value in sampler["settings"].items()))
                                                                      if sampler.get("settings") else "")),
            ("Seed", escape(str(setup["seed"]))), ("Questions asked at once", escape((("at most %s, by this Mac's memory" if setup["at_once"].get("chosen_by") == "this_macs_free_memory" else "at most %s, by the cards' memory") if setup.get("at_once") else
                                                                                                          "%s, given for this run and not chosen by memory" if setup.get("slots_given") else "%s") % setup["slots"]))]
    if sampler.get("source"):
        rows.insert(5, ("The sampler is from", '<span class="mono">%s</span>' % escape(sampler["source"])))
    unnamed = [name for name in ("top_k", "top_p", "min_p") if name in (model.get("sampler_sent") or {}) and name not in (sampler.get("settings") or {})]
    if unnamed:
        rows.append(("Not named there, so sent as off", escape(", ".join("%s %s" % (name.replace("_", " "), model["sampler_sent"][name]) for name in unnamed))))
    sampled = card_sampling.in_words(components)
    if sampled:
        rows.append(("Sampling ran", escape(sampled)))
    if batches.reasoning_history_words(components):
        rows.append(("Earlier reasoning", escape(batches.reasoning_history_words(components))))
    if setup.get("customer"):
        rows.append(("Customer model", escape("%s plays the customer in the tool-use conversations" % setup["customer"]["label"])))
    shown = evidence.setup_rows(setup, lambda component: COMPONENT_NAMES.get(component, component))
    rows += [("Question sets", escape("; ".join("%s: %s" % (one["name"], one["panel"]) for one in components) or MISSING)),
             *([("Server build", escape(setup["runtime"]))] if not shown else [(label, escape(words)) for label, words in shown]),
             ("Runner version", '<span class="mono">%s</span>%s' % (escape(setup["commit"] or "unknown"), escape("".join(" · " + line for line in summary.get("other_versions") or []))))]
    if index.get("index"):
        rows.append(("Index definition", escape(index["index"])))
    return '<table class="setup"><tbody>%s</tbody></table>' % "".join("<tr><th>%s</th><td>%s</td></tr>" % pair for pair in rows)


def _times(summary: Mapping[str, Any]) -> List[str]:
    """How long one task took, a row for each benchmark. Nothing for a report without times."""
    rows = evidence.time_rows(summary)
    if not rows:
        return []
    head_ = "".join("<th>%s</th>" % escape(word) for word in ("", "Half within", "9 of 10 within", "Longest", ""))
    body = "".join("<tr><th>%s</th>%s<td>%s</td></tr>" % (escape(name), "".join('<td>%s</td>' % escape(one) for one in figures), escape(words)) for name, figures, words in rows)
    whole = summary.get("time_per_task")
    return [closed("Time per task", '<div class="scroll"><table><thead><tr>%s</tr></thead><tbody>%s</tbody></table></div>%s' % (head_, body, notes([evidence.TIME_IS])),
                   "half of the questions within %s" % evidence.seconds_words(whole["median_seconds"]) if whole else "")]


def notes(items: Sequence[str], capital: bool = True) -> str:
    """Notes as a list: one fact an item, each a sentence of its own. `capital` False for items that begin with a name as somebody wrote it."""
    return '<ul class="notes">%s</ul>' % "".join("<li>%s</li>" % escape(_stop(sentence(item) if capital else item)) for item in items) if items else ""


def _stop(text: str) -> str:
    return text if text.endswith((".", "…", "?", "!", ":")) else text + "."


def labelled(groups: Sequence[Tuple[str, Sequence[str]]]) -> str:
    """Notes under labels: what each is about is said once, over its items, and not again in every sentence."""
    return "".join("<h3>%s</h3>%s" % (escape(name), notes(items)) for name, items in groups if items)


def how_to_read(items: Sequence[str]) -> str:
    """The one closed section that holds how a page is made and read. Nothing of it is needed to read the numbers."""
    return closed("How to read this", notes(items))


def maker_words(model: Mapping[str, Any]) -> str:
    """`provider_of` for a reader. A repository that a person named for a local file is said to be that: nobody here checked it."""
    return provider_of(model) + (" (as stated, not checked)" if provider_of(model) and model["source"].get("known_from") == "stated" else "")


def provider_of(model: Optional[Mapping[str, Any]]) -> str:
    """Who made a model file, where its report says where the file came from. Nothing where it does not: no guess from a file's name."""
    return ((model or {}).get("source") or {}).get("provider") or ""


def other_providers(models: Sequence[Optional[Mapping[str, Any]]]) -> str:
    """One line where files that are set side by side come from different makers. Said only of files whose maker is known."""
    return "Files are from different quant providers." if len({provider_of(model) for model in models if provider_of(model)}) > 1 else ""


LONG = 30  # words: a note longer than this is cut at the end of its first sentence, with a mark that it goes on in the report's JSON
NOT_PROTECTED = "Programs run beside the expected outputs, so one could pass unsolved. No independent regrade: rest no decision on this alone"


def clip(line: str) -> str:
    """A note of a page: the standing sentence about grades that nothing protects in a short one, and the reason a definition gives for a
    diagnostic or against published scores cut after its first part where it runs long, with … for what the JSON and the text report hold in full."""
    line = re.sub(r"(?:The benchmark's own test runner executes a program inside|A program can pass its own problem without solving it:).*$", NOT_PROTECTED, line, flags=re.S)
    if not line.startswith(("a diagnostic, shown and never counted: ", "not comparable with published scores: ")) or len(line.split()) <= LONG:
        return line  # only what a definition says of a benchmark is cut: a caveat of this run is said whole
    first = re.split(r"(?<=[a-z0-9)%])[.;] (?=[A-Za-z])", line, maxsplit=1)
    return line if len(first) == 1 else first[0] + " …"


def _own_words(one: Mapping[str, Any]) -> List[str]:
    """A benchmark's remarks as the page says them: each a short item."""
    return [clip(line) for line in one.get("remarks", [])]


def _read_before(summary: Mapping[str, Any]) -> List[Tuple[str, List[str]]]:
    """What to read before using a score, as labelled lists: the index's own lines, what holds for several benchmarks said once, then each benchmark.
    The index's lines that repeat a benchmark's own remark (many replies empty or cut off, thinking text in answers, shown and not counted) are left to
    the benchmark, where the count already stands."""
    index, components = summary["index"], summary["components"]
    rows = [*components, *((summary.get("extension") or {}).get("components") or [])]
    about = [line for line in index.get("read_before") or [] if not line.startswith(("EMPTY REPLIES:", "REPLY LIMIT:", "THINKING TEXT:", "Shown and not counted in this run"))]
    told = [(one["name"], _own_words(one) + ([_state(one)] if one["score"] is None and one in components else [])) for one in rows]
    shared = [line for line in dict.fromkeys(line for _, lines in told for line in lines) if sum(line in lines for _, lines in told) > 1]
    several = ["%s: %s" % (", ".join(name for name, lines in told if line in lines), line) for line in shared]
    return [("The index", about), ("Several benchmarks", several)] + [(name, [line for line in lines if line not in shared]) for name, lines in told]


def page(summary: Mapping[str, Any]) -> str:
    index, setup, components = summary["index"], summary["setup"], summary["components"]
    label, maker = setup["model"]["label"], maker_words(setup["model"])
    out: List[str] = [head("Capability index: %s" % label, "InferGrade %s · %s" % (NAME, STATE), label,
                           "Measured on this model file, on %s · %s · %s tier%s" % (
                               "%d machines: see each row under All figures" % len(setup["machines"]) if setup.get("machines") else "this machine: %s" % machine_of(setup["machine"]), day(summary["written"]), TIER_NAMES.get(setup["tier"], setup["tier"]), " · quant by %s" % maker if maker else ""))]
    # One block: the headline number, and beside it the categories it is the mean of, each with its interval and its number of questions.
    out.append('<section class="card"><div class="block">%s%s</div>' % (_headline(index, components), _categories(index, components)))
    # With the number: at most two short lines, the ones a reader needs before the number is used. How many replies hit the reply limit
    # stands on each row, so it is not said again here. Everything else is under "Read before using a score".
    if index["value"] is not None:
        said = [one["words"].rstrip(".") for one in index.get("says_first") or [] if one.get("caveat") != "never_answered"]
        without = [one["name"] for one in components if not one["counted"] and not one.get("diagnostic")]
        if not index.get("complete") and not index.get("estimated") and without:
            said.append("No counted score: %s" % ", ".join(without))
        out += ['<p class="note said">%s.</p>' % escape(line) for line in said[:2]]
    out.append("</section>")
    # The extension: apart from the index, each benchmark with its own number of tasks passed.
    beyond = summary.get("extension") or {}
    if beyond.get("components") or beyond.get("left_out"):
        out.append('<section class="card"><h2>%s</h2><p class="note" style="margin:0 0 12px">%s Not part of the index.</p><div class="rows">' % (
            escape(beyond.get("name") or "The extension"), escape(beyond.get("question") or "")))
        for one in beyond.get("components") or []:
            out.append(_row(one["name"], _questions(one["tasks"], "task"), _bar(one), "%d of %d tasks" % (one["passed"], one["tasks"]) if one["score"] is not None else "No result",
                            "%s to %s" % (_percent(one["interval"][0]), _percent(one["interval"][1])) if one.get("interval") else _state(one)))
        out.append("%s</div>%s</section>" % (AXIS_ROW if beyond.get("components") else "", "".join(
            '<p class="note">%s was not asked: %s.</p>' % (escape(name), escape(why)) for name, why in (beyond.get("left_out") or {}).items())))
    # The same categories as an outline, for a reader who wants the shape. Closed, and never above the bars: it shows no interval.
    drawn = _radar(list(CATEGORIES.items()), [(label, {name: found["value"] / 100 for name, found in index["categories"].items()})]) if index["value"] is not None else ""
    if drawn:
        out.append(closed("Shape by category", drawn, "the same numbers as an outline, without intervals"))
    # What a reader must know first: the index's own lines, then each benchmark's, one fact an item.
    told = [(name, lines) for name, lines in _read_before(summary) if lines]
    if told:
        out.append(closed("Read before using a score", labelled(told), _questions(sum(len(lines) for _, lines in told), "note")))
    # Reply limits.
    curved = [one for one in components if one.get("passed_within") and one["score"] is not None]
    if curved:
        out.append(closed("Would a smaller reply limit have changed the score?", '<div class="multiples">%s</div><p class="note">The score if only replies that ended '
                          "within that many tokens had counted. Still rising at the last point: the limit may be too small.</p>" % "".join(
                              "<div><h3>%s</h3>%s</div>" % (escape(one["name"]), _curve(one)) for one in curved)))
    # Every figure again, as a table, with the decimals that the headline leaves out.
    table = ['<div class="scroll"><table><thead><tr><th>Component</th><th>Score</th><th>95%% interval</th><th>Questions</th>'
             '<th>Reached an answer</th><th>Ran out of tokens</th><th>Median tokens</th><th>Time</th><th>Tokens/s</th>%s<th class="words">State</th></tr></thead><tbody>' % ('<th class="words">Machine</th>' if setup.get("machines") else "")]
    if index["value"] is not None:
        table.append('<tr class="total"><td>Capability index</td><td>%.1f%s</td><td>%.1f to %.1f</td><td>%s</td>%s<td class="words">%s</td></tr>' % (
            index["value"], "*" if index.get("estimated") else "", index["interval"][0], index["interval"][1], index.get("questions") or MISSING, "<td></td>" * (6 if setup.get("machines") else 5),
            "Estimated" if index.get("estimated") else "All counted components" if index.get("complete") else "Partial"))
    for one in components:
        table.append('<tr><td>%s</td><td>%s</td><td>%s</td><td>%d</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td>%s<td class="words">%s</td></tr>' % (
            escape(one["name"]), _percent(one["score"]),
            "%s to %s" % (_percent(one["interval"][0]), _percent(one["interval"][1])) if one.get("interval") else MISSING, one["questions"],
            _budget(one, "reached_an_answer"), _budget(one, "ran_out_of_tokens") if one.get("reply_budget") else MISSING if one.get("cut_off") is None else one["cut_off"],
            one.get("median_tokens") or MISSING, _time(one.get("wall_seconds")),
            one.get("tokens_per_second") or MISSING,
            '<td class="words">%s</td>' % escape(row_machine(one, setup["machines"])) if setup.get("machines") else "", escape(_state(one))))
    table.append("</tbody></table></div>")
    under = ["No figure for %s" % "%s: %s" % (one["name"], one["reply_budget"]["no_reached_an_answer_because"]) for one in components
             if one.get("reply_budget") and one["reply_budget"].get("no_reached_an_answer_because")]
    if setup.get("machines"):
        under.append(SEVERAL_MACHINES)
    if summary.get("projected_hours"):
        lacks = {name: names for name, names in (summary.get("projection_lacks") or {}).items() if name in summary["projected_hours"]}
        under.append("At this speed a whole tier takes about: %s" % ", ".join("%s %.1f h" % (TIER_NAMES.get(name, name), hours) for name, hours in summary["projected_hours"].items()))
        under += ["Not in those hours, because this run did not ask them: %s" % "; ".join("%s %s" % (TIER_NAMES.get(name, name), ", ".join(names)) for name, names in lacks.items())] if lacks else []
    if any(((one.get("at_once_chosen") or {}).get("memory") or {}).get("estimate_exceeded") for one in components):
        under.append("The memory estimate was exceeded when the run began. A person started it all the same, one at a time")
    for words in dict.fromkeys("%d at once: %s" % (one["at_once_chosen"]["used"], at_once_measured.when_measured(one["at_once_chosen"])) for one in components
                               if (one.get("at_once_chosen") or {}).get("because") == at_once_measured.MEASURED):
        under.append(words)
    under += dict.fromkeys(filter(None, (at_once_measured.notice(one.get("at_once_chosen") or {}) for one in components)))
    smaller = [(one["name"], one["at_once_chosen"]["capped"]) for one in components if (one.get("at_once_chosen") or {}).get("capped")]
    if smaller:
        under.append("Started with fewer at once than was chosen, because less memory was free by then: %s" % ", ".join("%s %d instead of %d" % (name, why["to"], why["from"]) for name, why in smaller))
    if setup.get("shared_machine"):
        under.append("This run shared the machine with other work on other cards. Its scores stand, its times and speeds are no timing evidence")
    out.append(closed("All figures", "".join(table) + notes(under), "every number, with its decimal"))
    out.append(closed("Setup", _setup(summary), "model file, sampler, seed, versions"))
    out += _times(summary)
    floors = ["%s: %s" % (one["name"], one.get("floor_is") or definition.GUESSING) for one in components if one.get("floor")]
    out.append(how_to_read([
        "The index is the mean of its measured categories. A category is the mean of its counted benchmarks",
        "Bars run from 0 to 100%. The line across a bar's end is its 95% interval",
        *(["The dashed tick is the floor, the score without the skill. %s" % "; ".join(floors)] if floors else []),
        "An interval covers the choice of questions and the luck of this one run",
        *(["Reached an answer: the reply ended on its own with text outside its thinking. Ran out: the reply limit cut it off"] if any(one.get("reply_budget") for one in components) else []),
        "Scores belong to this model file, sampler, reply limits and machine. They are not comparable with published numbers",
        *(["A note that ends in … goes on in index-report.json and in the text report"] if any(line.endswith(" …") for _, lines in told for line in lines) else []),
        STAYS_HERE]))
    out.append(TAIL)
    return "\n".join(out)


def _spent(summary: Mapping[str, Any]) -> Tuple[Optional[int], Optional[float], List[str], List[str]]:
    """(output tokens, seconds, benchmarks without a token count, benchmarks without a time) of one run: the sums over the benchmarks it asked, as
    its report records them for each. With escalating limits a benchmark's tokens are every token generated, on every limit. Nothing is filled in:
    a benchmark whose report has no figure is named, and the sum is of the others."""
    ran = [one for one in summary["components"] if one.get("state") not in (None, "not_run")]
    tokens = [(one, (one.get("escalation") or {}).get("output_tokens") or one.get("output_tokens")) for one in ran]
    seconds = [(one, one.get("wall_seconds")) for one in ran]
    return (sum(value for _, value in tokens if value) if any(value for _, value in tokens) else None,
            sum(value for _, value in seconds if value) if any(value for _, value in seconds) else None,
            [one["name"] for one, value in tokens if not value], [one["name"] for one, value in seconds if not value])


def comparison_page(tier: str, summaries: List[Mapping[str, Any]], pairs: List[Mapping[str, Any]], used: List[str], widened: Optional[str] = None,
                    about_index: str = "", verified_note: Optional[str] = None, said: Sequence[str] = (), told: Sequence[str] = (), extension: Sequence[str] = (),
                    sides: Optional[Sequence[Tuple[int, int]]] = None, marks: Sequence[str] = (), names: Optional[Sequence[str]] = None) -> str:
    """Several runs on the same panels: what is established between them first, then their index and each component as rows on one scale.
    The runs keep the order they were given in: sorted by score they would read as a ranking, which overlapping intervals do not carry.
    `widened` says by how much the intervals of the differences were widened for the number of pairs, when there are several.
    `used` are the components that some pair is compared on, and `sides` the places of each pair's two runs. Where a benchmark does not match
    between all runs, or none does, each run's own index is drawn and `about_index` says that it describes that run alone.
    `verified_note` is the one sentence about which runs are verified; runs that are not are drawn and compared as any others.
    `said` are the sentences about what the runs differ in beyond their model, and what the comparison did about each.
    `told` are the caveats beside the scores that are compared: what counts as not right without a grade that says so, and what grades are not protected against.
    `marks` name the runs with many empty replies, a line for each, and stand open under the indexes: such a number may be no measure of its model.
    `names` is what each run is called, as in the printed comparison (`capability_index.run_names`). Without it that is its model's label.
    Open on the page are the verdicts, the bars, those marks and at most two short lines a card. What the runs differ in, the caveats and how to read the page are closed sections."""
    labels = [one["setup"]["model"]["label"] for one in summaries]
    names = list(names or labels)
    one_model = len(set(labels)) == 1 and len(labels) > 1
    colours = list(SERIES) if len(summaries) <= len(SERIES) else ["var(--series)"] * len(summaries)  # more than three colours would not stay apart
    parts = [(one["component"], one["name"], one.get("floor") or 0.0) for one in summaries[0]["components"]]
    between = [(names[a], names[b]) for a, b in sides] if sides else [(pair["first"], pair["second"]) for pair in pairs]
    title = "Capability index: %d runs of %s" % (len(summaries), labels[0]) if one_model else "Capability index: %d models" % len(summaries)
    out: List[str] = [head(title, "InferGrade %s · %s · comparison" % (NAME, STATE), title, "%s tier · %s · in the order given, not ranked" % (
        tier, "the same mode for every run" if said else "the same questions, limits and mode for every run"))]
    out.append('<section class="card"><h2>Index</h2>')
    estimated = any(one["index"].get("estimated") for one in summaries)
    for pair, (first, second) in zip(pairs, between):  # what is established, before any bar is looked at
        verdict = "%s is higher" % (first if pair["higher"] == "first" else second) if pair.get("higher") in ("first", "second") else "No clear difference"
        out.append('<p class="result">%s: %s <span class="note">%s − %s, index points</span></p>' % (
            escape(verdict), minus("%+.1f (%+.1f to %+.1f)" % (pair["index_difference"], pair["interval"][0], pair["interval"][1])), escape(first), escape(second)))
    if about_index:
        out.append('<p class="note said">%s</p>' % escape(about_index.rstrip(".") + "."))
    out.append('<div class="rows">')
    for one, name, colour in zip(summaries, names, colours):
        index, maker = one["index"], maker_words(one["setup"]["model"])
        value, interval = (index["value"] / 100, [index["interval"][0] / 100, index["interval"][1] / 100]) if index["value"] is not None else (None, None)
        out.append(_row(name, ("its own index" if about_index else "over the components every run counts" if index.get("shared_only") else "all components" if index.get("complete") else "partial")
                        + (" · quant by %s" % maker if maker else ""),
                        _bar({"name": name, "score": value, "interval": interval}, colour), MISSING if value is None else "%.1f%s" % (index["value"], "*" if index.get("estimated") else ""),
                        "%.1f to %.1f" % tuple(index["interval"]) if value is not None else "no score", title=one["setup"]["model"]["label"], swatch=colour))
    out.append(AXIS_ROW + "</div>")
    spent = [_spent(one) for one in summaries]
    lacking = ["%s: %s" % (name, "; ".join(part for part in ("no token count for %s" % ", ".join(found[2]) if found[2] else "", "no time for %s" % ", ".join(found[3]) if found[3] else "") if part))
               for name, found in zip(names, spent) if found[2] or found[3]]
    out.append('<div class="scroll"><table><thead><tr><th>Run</th><th>Output tokens</th><th>Time of its benchmarks</th></tr></thead><tbody>%s</tbody></table></div>%s' % (
        "".join("<tr><td>%s</td><td>%s</td><td>%s</td></tr>" % (escape(name), MISSING if found[0] is None else format(found[0], ","), _time(found[1])) for name, found in zip(names, spent)),
        '<p class="note">Not recorded, and not in a sum: %s. A benchmark\'s own report.json in the run folder holds it.</p>' % escape(". ".join(lacking)) if lacking else ""))
    lines = [*(_stop(line) for line in marks), other_providers([one["setup"]["model"] for one in summaries]), "* Estimated: not everything the index counts was measured." if estimated else ""]
    out += ['<p class="note said">%s</p>' % escape(line) for line in lines if line]
    out.append("</section>")
    out.append('<section class="card"><h2>By benchmark</h2><div class="rows">')
    for component, name, floor in parts:
        asked = {next(item for item in one["components"] if item["component"] == component).get("questions") or 0 for one in summaries}
        out.append('<div class="ci-group"><span>%s</span><span class="meta">%s</span></div>' % (escape(name), _questions(max(asked), _unit({"component": component})) if len(asked - {0}) == 1 else ""))
        for one, run, colour in zip(summaries, names, colours):
            part = next(item for item in one["components"] if item["component"] == component)
            drawn = _bar({"name": run, "score": part["score"], "interval": part.get("interval"), "floor": part.get("floor") or floor}, colour)
            out.append(_row(run, "", drawn, _percent(part["score"]) if part["score"] is not None else "No score",
                            _state(part) if part["score"] is None or not part["counted"] else "%s to %s" % (_percent(part["interval"][0]), _percent(part["interval"][1])),
                            _beside(part), title=one["setup"]["model"]["label"], swatch=colour))
    out.append(AXIS_ROW + "</div></section>")
    drawn = _radar(list(CATEGORIES.items()), [(name, {category: found["value"] / 100 for category, found in (one["index"].get("categories") or {}).items()})
                                              for one, name in zip(summaries, names)]) if used else ""
    if drawn:  # closed, and under the bars: an outline shows no interval, and a gap between two outlines is no finding
        out.append(closed("Shape by category", '<div class="legend" style="justify-content:center">%s</div>%s' % ("".join(
            '<span><i class="ci-swatch" style="background:%s"></i>%s</span>' % (colour, escape(name)) for colour, name in zip(colours, names)), drawn),
            "the same numbers as outlines, without intervals"))
    if pairs:
        out.append('<section class="card"><h2>Differences on the same questions</h2><div class="scroll"><table><thead><tr><th>First minus second</th><th>Index</th>'
                   '<th>Interval</th><th class="words">Verdict</th>%s</tr></thead><tbody>' % "".join("<th>%s</th>" % escape(name) for component, name, _ in parts if component in used))
        for pair, (first, second) in zip(pairs, between):
            cells = "".join("<td>%s<br><span class=\"meta\">%s</span></td>" % (
                minus("%+.1f" % pair["components"][component]["difference"]), minus("%+.1f to %+.1f" % tuple(pair["components"][component]["interval"])))
                if component in pair["components"] else "<td>not compared</td>" for component, _, _ in parts if component in used)
            out.append('<tr><td>%s − %s</td><td>%s</td><td>%s</td><td class="words">%s</td>%s</tr>' % (
                escape(first), escape(second), minus("%+.1f" % pair["index_difference"]), minus("%+.1f to %+.1f" % tuple(pair["interval"])), escape(pair["sentence"]), cells))
        out.append('</tbody></table></div><p class="note">In points. %s</p>' % (escape(widened[0].upper() + widened[1:] + ".") if widened else "The intervals are at 95%."))
        out += ['<p class="note flag">%s − %s: %s.</p>' % (escape(first), escape(second), escape(pair["caution"])) for pair, (first, second) in zip(pairs, between) if pair.get("caution")]
        out.append("</section>")
    if extension:  # apart from the index: each run's tasks passed, and each pair on the tasks that both asked
        out.append(closed("The extension", notes([minus(line).replace(" -> ", ": ") for line in extension], capital=False), "its own numbers, not part of an index or of its difference"))
    before = [*([verified_note.rstrip(".")] if verified_note and used else []), *said, *[clip(line) for line in told]]
    if before:  # what the runs differ in beyond their model, and the caveats beside the scores that are compared
        out.append(closed("Read before comparing", notes(before, capital=False), _questions(len(before), "note")))
    out.append(how_to_read([
        *(["Two runs are compared on the benchmarks that both have a counted score for, asked and graded under the same conditions. Here: %s" % ", ".join(name for component, name, _ in parts if component in used)] if used else []),
        "A pair differs only when the interval of its difference, paired by question, excludes zero. Two overlapping bars decide nothing",
        "The line across a bar's end is its 95% interval. The dashed tick is the floor, the score without the skill",
        *(["* " + ESTIMATED.rstrip(".")] if estimated else []),
        "An interval covers the choice of questions and the luck of these runs",
        "Scores belong to each model file, its sampler and its reply limits. They are not comparable with published numbers",
        COMPARISON_STAYS_HERE]))
    out.append(TAIL)
    return "\n".join(out)
