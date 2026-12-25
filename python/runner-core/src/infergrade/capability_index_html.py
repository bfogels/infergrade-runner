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
import itertools
import math
import re
import time
from typing import Any, List, Mapping, Optional, Sequence, Tuple

from . import capability_index_definition as definition
from .paths import runner_root

# The same names and reasons as the text report. The index run puts its own definition's here when it works with another one.
_, _, _, _, CATEGORIES, NO_COUNTED = definition.tables(definition.load())
ESTIMATED = "An estimated index: not everything that the index counts was measured, and the mean of what was measured stands in for the whole."
# A score is measured when the harness graded it. Verified is more, and is said where it holds. A number that is not verified is shown
# as any other, with one line of what lacks it and why: it carries no mark, because nothing about the number is less than it says.
VERIFIED = "Verified: an offline regrade of the saved answers gave the same grades for every counted score, and no answer holds thinking text."
ALL_VERIFIED = "Every run here is verified: an offline regrade of the saved answers gave the same grades for each score that is compared, and no answer holds thinking text."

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
MOST_OPEN = 4  # more notes than this under a comparison's index are one closed section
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
    if budget.get(which) is None:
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
    return "%d of %d hit the %sreply limit" % (count, whole, "last " if climbed.get("rungs") else ""), count > MUCH_RAN_OUT * whole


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
    asked = _questions(one["questions"])
    role = "" if one["counted"] or one["score"] is None else " · diagnostic, not counted" if one.get("diagnostic") else " · not counted"
    return _row(name or one["name"], asked + role if meta is None else meta, _bar(one), _percent(one["score"]) if one["score"] is not None else "No score",
                "%s to %s" % (_percent(one["interval"][0]), _percent(one["interval"][1])) if one.get("interval") else _state(one) if one["score"] is None else "", _ran_out(one))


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


STAYS_HERE = ("This report is experimental. The run uploads nothing: only a worker that took the run as a job from a Hub sends "
              "the report there.")  # the same words as the text report
COMPARISON_STAYS_HERE = "This comparison is experimental and stays on this machine: nothing uploads it."
# Blue, orange, and the text colour for a third: the Hub's three, which stay apart pair by pair, also for colour-blind readers.
SERIES = ("var(--series)", "var(--series-2)", "var(--series-3)")
RADAR_NOTE = ("Each spoke is one category of the index, from 0 at the centre to 100 at the rim. A gap means that a run has no counted score there. "
              "Intervals are not drawn here, and a gap between two outlines is no finding: the differences above say what is established.")


def _radar(axes: Sequence[Tuple[str, str]], series: Sequence[Tuple[str, Mapping[str, Optional[float]]]]) -> str:
    """Every category as a spoke, every run as an outline: the picture of a comparison, small and under the bars, never of one run alone.
    `axes` are (category, its name); `series` are (label, {category: its value as a share, or none}). At most three outlines: more would not stay apart."""
    count = len(axes)
    if count < 3 or not 2 <= len(series) <= len(SERIES) or any(sum(values.get(name) is not None for name, _ in axes) < 3 for _, values in series):
        return ""  # an outline needs three corners: with fewer categories measured it is a stroke that says nothing
    width, height, cx, cy, radius = 400.0, 330.0, 200.0, 166.0, 92.0

    def angle(index: float) -> float:
        return -math.pi / 2 + 2 * math.pi * index / count

    def at(index: float, share: float) -> Tuple[float, float]:
        return cx + radius * share * math.cos(angle(index)), cy + radius * share * math.sin(angle(index))

    def points(shares: Sequence[Tuple[int, float]]) -> str:
        return " ".join("%.1f,%.1f" % at(index, share) for index, share in shares)

    parts = ['<svg viewBox="0 0 %d %d" role="img" aria-label="%d runs on the %d categories of the index, each from 0 to 100. The same figures are in the rows above.">' % (
        width, height, len(series), count)]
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
            parts.append('<polygon points="%s" fill="%s" fill-opacity="0.07" stroke="%s" stroke-width="2" stroke-linejoin="round"/>' % (points(have), colour, colour))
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
        return ('<div class="ci-hero"><p class="ci-label">%s</p><p class="ci-value">%s</p><p class="note">None: no component is counted. %s.</p></div>' % (
            label, MISSING, escape("; ".join("%s: %s" % (one["name"], one.get("why_not_counted") or "not counted") for one in components))))
    star = "*" if index.get("estimated") else ""
    return ('<div class="ci-hero"><p class="ci-label">%s</p><p class="ci-value" title="%.1f%s, 95%% interval %.1f to %.1f">%d%s</p>'
            '<p class="ci-of">likely %d to %d%s</p></div>' % (
                label, index["value"], star, index["interval"][0], index["interval"][1], _whole(index["value"]), star, _whole(index["interval"][0]), _whole(index["interval"][1]),
                " · %s" % _questions(index["questions"]) if index.get("questions") else ""))


def _categories(index: Mapping[str, Any], components: Sequence[Mapping[str, Any]]) -> str:
    """The index's categories as rows on one scale. A category that is one counted benchmark is one row, with the benchmark under its name;
    a category of several has a line of its own with its value, and a row for each benchmark."""
    out = ['<div class="rows">']
    for name, label in CATEGORIES.items():
        found, here = index["categories"].get(name), [one for one in components if one["category"] == name]
        if found and len(here) == 1 and here[0]["counted"]:
            out.append(_component_row(here[0], label, "%s · %s" % (here[0]["name"], _questions(here[0]["questions"]))))
            continue
        beside = ["%s %s" % (one["name"], _percent(one["score"])) for one in here if one.get("diagnostic") and one["score"] is not None]
        asked = [one["name"] for one in here if not one.get("diagnostic")]
        without = ("no counted score: %s" % ", ".join(asked) if asked else "not measured" + "".join(": " + why for why in NO_COUNTED.get(name, []))) + (
            ". Diagnostic, not counted: " + ", ".join(beside) if beside else "")
        out.append('<div class="ci-group"><span>%s</span><span%s>%s</span></div>' % (
            escape(label), "" if found else ' class="meta"', "%.1f" % found["value"] if found else escape(without)))
        out += [_component_row(one) for one in here]
    out.append(AXIS_ROW + "</div>")
    return "".join(out)


def _setup(summary: Mapping[str, Any]) -> str:
    """How the run was set up, as a table: what a reader needs to repeat it, and nothing that the first line has to carry."""
    setup, index, components = summary["setup"], summary["index"], summary["components"]
    model, sampler = setup["model"], setup["model"].get("sampler") or {}
    rows = [("Model file", "%s%s" % (escape(model["label"]), " (%s)" % escape(model["file"]) if model.get("file") else "")),
            ("Its sha256", '<span class="mono">%s</span>' % escape(model["sha256"])),
            ("Machine", escape(machine_of(setup["machine"]) + (" · %s" % setup["machine"]["os"] if setup["machine"].get("os") else ""))),
            ("Tier", escape(str(setup["tier"]))),
            ("How it was asked", "Thinking on, the makers' sampler%s" % (escape(": " + ", ".join("%s %s" % (key.replace("_", " "), value) for key, value in sampler["settings"].items()))
                                                                      if sampler.get("settings") else "")),
            ("Seed", escape(str(setup["seed"]))), ("Questions asked at once", escape(str(setup["slots"])))]
    if sampler.get("source"):
        rows.insert(5, ("The sampler is from", '<span class="mono">%s</span>' % escape(sampler["source"])))
    if setup.get("customer"):
        rows.append(("Customer model", escape("%s plays the customer in the tool-use conversations" % setup["customer"]["label"])))
    rows += [("Question sets", escape("; ".join("%s: %s" % (one["name"], one["panel"]) for one in components) or MISSING)),
             ("Server build", escape(setup["runtime"])),
             ("Runner version", '<span class="mono">%s</span>%s' % (escape(setup["commit"] or "unknown"), escape("".join(" · " + line for line in summary.get("other_versions") or []))))]
    if index.get("index"):
        rows.append(("Index definition", escape(index["index"])))
    return '<table class="setup"><tbody>%s</tbody></table>' % "".join("<tr><th>%s</th><td>%s</td></tr>" % pair for pair in rows)


def page(summary: Mapping[str, Any]) -> str:
    index, setup, components = summary["index"], summary["setup"], summary["components"]
    label = setup["model"]["label"]
    out: List[str] = [head("Capability index: %s" % label, "InferGrade capability index · experimental candidate", label,
                           "Measured on this model file, on this machine: %s · %s · %s tier" % (machine_of(setup["machine"]), day(summary["written"]), setup["tier"]))]
    # One block: the headline number, and beside it the categories it is the mean of, each with its interval and its number of questions.
    out.append('<section class="card"><div class="block">%s%s</div>' % (_headline(index, components), _categories(index, components)))
    # With the number: at most two caveats, the ones a reader needs before the number is used. Everything else that is true of the
    # index is under "Read before using a score", in full, as in the text report.
    if index["value"] is not None:
        out += ['<p class="note said">%s.</p>' % escape(one["words"].rstrip(".")) for one in index.get("says_first") or []]
    floors = ["%s, %s" % (one["name"], one.get("floor_is") or definition.GUESSING) for one in components if one.get("floor")]
    out.append('<p class="note">The index is the mean of the measured categories, each the mean of its components.%s The line across the end of each bar is the 95%% interval.%s</p></section>' % (
                   ("" if index.get("complete") or index["value"] is None else " Without a counted score here: %s." % escape(
                       ", ".join(one["name"] for one in components if not one["counted"] and not one.get("diagnostic"))))
                   + (" It holds %s." % escape(index["holds"].rstrip(".")) if index.get("holds") and index.get("complete") and index["value"] is not None else ""),
                   escape(" A dashed tick marks the floor where it is not zero, which is what scores: %s." % "; ".join(floors) if floors else "")))
    # The extension: apart from the index, each benchmark with its own number of tasks passed.
    beyond = summary.get("extension") or {}
    if beyond.get("components") or beyond.get("left_out"):
        out.append('<section class="card"><h2>%s</h2><p class="note" style="margin:0 0 12px">%s Its own numbers, never part of the index and not averaged with each other.</p><div class="rows">' % (
            escape(beyond.get("name") or "The extension"), escape(beyond.get("question") or "")))
        for one in beyond.get("components") or []:
            out.append(_row(one["name"], _questions(one["tasks"], "task"), _bar(one), "%d of %d tasks" % (one["passed"], one["tasks"]) if one["score"] is not None else "No result",
                            "%s to %s" % (_percent(one["interval"][0]), _percent(one["interval"][1])) if one.get("interval") else _state(one)))
        out.append("%s</div>%s</section>" % (AXIS_ROW if beyond.get("components") else "", "".join(
            '<p class="note">%s was not asked: %s.</p>' % (escape(name), escape(why)) for name, why in (beyond.get("left_out") or {}).items())))
    # What a reader must know first: the index's own lines, then one line for each benchmark.
    about = [sentence(line) for line in index.get("read_before") or []]
    told: List[Tuple[str, List[str]]] = []
    for one in [*components, *(beyond.get("components") or [])]:
        lines = [sentence(line) for line in one.get("remarks", [])] + ([_state(one)] if one["score"] is None and one in components else [])
        if lines:
            told.append((one["name"], lines))
    if about or told:
        out.append(closed("Read before using a score", "".join('<div class="flag"><strong>The index.</strong> %s</div>' % escape(line) for line in about) + "".join(
            '<div class="flag"><strong>%s.</strong> %s</div>' % (escape(name), escape(lines[0] if len(lines) == 1 else ". ".join(line.rstrip(".") for line in lines) + ".")) for name, lines in told),
            _questions(len(about) + len(told), "note")))
    # Reply limits.
    curved = [one for one in components if one.get("passed_within") and one["score"] is not None]
    if curved:
        out.append(closed("Would a smaller reply limit have changed the score?", '<div class="multiples">%s</div><p class="note">Each point is the score if only replies that ended '
                          "within that many tokens had counted. A line that is still rising at its last point means the limit used may be too small; a line that went flat early "
                          "means a smaller one would do.</p>" % "".join("<div><h3>%s</h3>%s</div>" % (escape(one["name"]), _curve(one)) for one in curved)))
    # Every figure again, as a table, with the decimals that the headline leaves out.
    table = ['<div class="scroll"><table><thead><tr><th>Component</th><th>Score</th><th>95% interval</th><th>Questions</th>'
             '<th>Reached an answer</th><th>Ran out of tokens</th><th>Median tokens</th><th>Time</th><th>Tokens/s</th><th class="words">State</th></tr></thead><tbody>']
    if index["value"] is not None:
        table.append('<tr class="total"><td>Capability index</td><td>%.1f%s</td><td>%.1f to %.1f</td><td>%s</td>%s<td class="words">%s</td></tr>' % (
            index["value"], "*" if index.get("estimated") else "", index["interval"][0], index["interval"][1], index.get("questions") or MISSING, "<td></td>" * 5,
            "Estimated" if index.get("estimated") else "All counted components" if index.get("complete") else "Partial"))
    for one in components:
        table.append('<tr><td>%s</td><td>%s</td><td>%s</td><td>%d</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td class="words">%s</td></tr>' % (
            escape(one["name"]), _percent(one["score"]),
            "%s to %s" % (_percent(one["interval"][0]), _percent(one["interval"][1])) if one.get("interval") else MISSING, one["questions"],
            _budget(one, "reached_an_answer"), _budget(one, "ran_out_of_tokens") if one.get("reply_budget") else MISSING if one.get("cut_off") is None else one["cut_off"],
            one.get("median_tokens") or MISSING, _time(one.get("wall_seconds")),
            one.get("tokens_per_second") or MISSING, escape(_state(one))))
    table.append("</tbody></table></div>")
    if any(one.get("reply_budget") for one in components):
        without = ["%s: %s" % (one["name"], one["reply_budget"]["no_reached_an_answer_because"]) for one in components
                   if one.get("reply_budget") and one["reply_budget"].get("no_reached_an_answer_because")]
        table.append('<p class="note">Reached an answer: the reply ended on its own with text outside its thinking, or for programs the harness found one. Ran out of tokens: '
                     "the reply limit cut the reply off, or for conversations a reply of it. A reply cut off in its thinking has no answer at all.%s</p>" % escape(
                         " No figure for %s." % "; ".join(without) if without else ""))
    if summary.get("projected_hours"):
        lacks = {name: names for name, names in (summary.get("projection_lacks") or {}).items() if name in summary["projected_hours"]}
        table.append('<p class="note">At the speed and reply lengths seen here, the components of this run would need about: %s.%s</p>' % (escape(
            ", ".join("%s %.1f h" % pair for pair in summary["projected_hours"].items())), escape(
            " Not in those figures, because this run did not ask them: %s." % "; ".join("%s %s" % (name, ", ".join(names)) for name, names in lacks.items())) if lacks else ""))
    if setup.get("shared_machine"):  # the same words as the text report
        table.append('<p class="note said">This run shared the machine with other work on other cards. Its scores stand, its times and speeds are no timing evidence.</p>')
    out.append(closed("All figures", "".join(table), "every number, with its decimal"))
    out.append(closed("Setup", _setup(summary), "model file, sampler, seed, versions"))
    out.append('<p class="note">An interval treats each question as one draw, so it covers the choice of questions and the luck of this one run together. '
               "Scores belong to this model file, this sampler, these reply limits and this machine's setup, and are not comparable with published numbers.</p>"
               '<p class="note">%s</p>%s' % (STAYS_HERE, TAIL))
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


def _names(summaries: Sequence[Mapping[str, Any]]) -> List[str]:
    """What each run is called on a comparison: its model's name, or "Run 1" and "Run 2" where several runs are of one model."""
    labels = [one["setup"]["model"]["label"] for one in summaries]
    return labels if len(set(labels)) == len(labels) else ["Run %d" % (place + 1) if labels.count(label) > 1 else label for place, label in enumerate(labels)]


def comparison_page(tier: str, summaries: List[Mapping[str, Any]], pairs: List[Mapping[str, Any]], used: List[str], widened: Optional[str] = None,
                    no_shared: str = "", verified_note: Optional[str] = None, said: Sequence[str] = (), told: Sequence[str] = (), extension: Sequence[str] = ()) -> str:
    """Several runs on the same panels: what is established between them first, then their index and each component as rows on one scale.
    The runs keep the order they were given in: sorted by score they would read as a ranking, which overlapping intervals do not carry.
    `widened` says by how much the intervals of the differences were widened for the number of pairs, when there are several.
    Without a component that every run counts (`used` is empty) there is no index to set side by side: `no_shared` says so.
    `verified_note` is the one sentence about which runs are verified; runs that are not are drawn and compared as any others.
    `said` are the sentences about what the runs differ in beyond their model, and what the comparison did about each.
    `told` are the caveats beside the scores that are compared: what counts as not right without a grade that says so, and what grades are not protected against."""
    labels, names = [one["setup"]["model"]["label"] for one in summaries], _names(summaries)
    one_model = len(set(labels)) == 1 and len(labels) > 1
    colours = list(SERIES) if len(summaries) <= len(SERIES) else ["var(--series)"] * len(summaries)  # more than three colours would not stay apart
    parts = [(one["component"], one["name"], one.get("floor") or 0.0) for one in summaries[0]["components"]]
    # The pairs come in the order of the runs: first and second, first and third, second and third.
    sides = list(itertools.combinations(range(len(summaries)), 2)) if len(pairs) == len(summaries) * (len(summaries) - 1) // 2 else []
    between = [(names[sides[place][0]], names[sides[place][1]]) if sides else (pair["first"], pair["second"]) for place, pair in enumerate(pairs)]
    title = "Capability index: %d runs of %s" % (len(summaries), labels[0]) if one_model else "Capability index: %d models" % len(summaries)
    out: List[str] = [head(title, "InferGrade capability index · experimental candidate · comparison", title, "%s tier · %s" % (
        tier, "the same mode for every run; what else differs is said with the index" if said else "the same questions, limits and mode for every run"))]
    out.append('<section class="card"><h2>Index</h2>')
    if not used:
        out.append('<p class="note said">%s</p>%s' % (escape(no_shared), "".join('<p class="note flag">%s.</p>' % escape(line) for line in said)))
    else:
        for pair, (first, second) in zip(pairs, between):  # what is established, before any bar is looked at
            verdict = "%s is higher" % (first if pair["higher"] == "first" else second) if pair.get("higher") in ("first", "second") else "No clear difference"
            out.append('<p class="result">%s: %s</p><p class="note" style="margin:0 0 12px">%s − %s on the same questions, in index points, with its interval.</p>' % (
                escape(verdict), minus("%+.1f (%+.1f to %+.1f)" % (pair["index_difference"], pair["interval"][0], pair["interval"][1])), escape(first), escape(second)))
        out.append('<div class="rows">')
        for one, name, colour in zip(summaries, names, colours):
            index = one["index"]
            value, interval = (index["value"] / 100, [index["interval"][0] / 100, index["interval"][1] / 100]) if index["value"] is not None else (None, None)
            out.append(_row(name, "over the components every run counts" if index.get("shared_only") else "all components" if index.get("complete") else "partial",
                            _bar({"name": name, "score": value, "interval": interval}, colour), MISSING if value is None else "%.1f%s" % (index["value"], "*" if index.get("estimated") else ""),
                            "%.1f to %.1f" % tuple(index["interval"]) if value is not None else "no score", title=one["setup"]["model"]["label"], swatch=colour))
        out.append(AXIS_ROW + "</div>")
        spent = [_spent(one) for one in summaries]
        lacking = ["%s: %s" % (name, "; ".join(part for part in ("no token count for %s" % ", ".join(found[2]) if found[2] else "", "no time for %s" % ", ".join(found[3]) if found[3] else "") if part))
                   for name, found in zip(names, spent) if found[2] or found[3]]
        out.append('<div class="scroll"><table><thead><tr><th>Run</th><th>Output tokens</th><th>Time</th></tr></thead><tbody>%s</tbody></table></div>'
                   '<p class="note">What each run cost: the tokens the model wrote and the time its benchmarks took, summed over the benchmarks it asked, as each run\'s report records '
                   "them. Fetching files and installing tools are not in the time.%s</p>" % ("".join("<tr><td>%s</td><td>%s</td><td>%s</td></tr>" % (
                       escape(name), MISSING if found[0] is None else format(found[0], ","), _time(found[1])) for name, found in zip(names, spent)), escape(
                       " Not recorded in a run's report, and so not in its sum (the benchmark's own report.json in the run folder would hold it: summary.output_tokens, "
                       "and wall_seconds of its attempts): %s." % ". ".join(lacking) if lacking else "")))
        out.append('<p class="note">The line across the end of each bar is the 95%% interval.%s%s%s</p>%s' % (
            " Two overlapping intervals decide nothing: the differences, paired by question, do." if pairs else "",
            " * " + ESTIMATED if any(one["index"].get("estimated") for one in summaries) else "",
            escape(" The runs are in the order they were given in, not ranked. Each is of %s." % labels[0]) if one_model else " The runs are in the order they were given in, not ranked.",
            ('<p class="note">%s.</p>' % escape(verified_note.rstrip(".")) if verified_note else "")
            + ("".join('<p class="note flag">%s.</p>' % escape(line) for line in (*said, *told)) if len(said) + len(told) <= MOST_OPEN else "")))
    out.append("</section>")
    if used and len(said) + len(told) > MOST_OPEN:  # many lines of the same kind: one closed section, so that the bars are not a screen further down
        out.append(closed("Read before comparing", "".join('<p class="note flag">%s.</p>' % escape(line) for line in (*said, *told)), _questions(len(said) + len(told), "note")))
    out.append('<section class="card"><h2>By benchmark</h2><div class="rows">')
    for component, name, floor in parts:
        asked = {next(item for item in one["components"] if item["component"] == component).get("questions") or 0 for one in summaries}
        out.append('<div class="ci-group"><span>%s</span><span class="meta">%s</span></div>' % (escape(name), _questions(max(asked)) if len(asked - {0}) == 1 else ""))
        for one, run, colour in zip(summaries, names, colours):
            part = next(item for item in one["components"] if item["component"] == component)
            drawn = _bar({"name": run, "score": part["score"], "interval": part.get("interval"), "floor": part.get("floor") or floor}, colour)
            out.append(_row(run, "", drawn, _percent(part["score"]) if part["score"] is not None else "No score",
                            _state(part) if part["score"] is None or not part["counted"] else "%s to %s" % (_percent(part["interval"][0]), _percent(part["interval"][1])),
                            _ran_out(part), title=one["setup"]["model"]["label"], swatch=colour))
    out.append(AXIS_ROW + "</div>")
    drawn = _radar(list(CATEGORIES.items()), [(name, {category: found["value"] / 100 for category, found in (one["index"].get("categories") or {}).items()})
                                              for one, name in zip(summaries, names)]) if used else ""
    if drawn:
        out.append('<h3>The same, by category</h3><div class="legend" style="justify-content:center">%s</div>%s<p class="note">%s</p>' % ("".join(
            '<span><i class="ci-swatch" style="background:%s"></i>%s</span>' % (colour, escape(name)) for colour, name in zip(colours, names)), drawn, RADAR_NOTE))
    out.append("</section>")
    if pairs:
        out.append('<section class="card"><h2>Differences on the same questions</h2><div class="scroll"><table><thead><tr><th>First minus second</th><th>Index</th>'
                   '<th>Interval</th><th class="words">Verdict</th>%s</tr></thead><tbody>' % "".join("<th>%s</th>" % escape(name) for component, name, _ in parts if component in used))
        for pair, (first, second) in zip(pairs, between):
            cells = "".join("<td>%s<br><span class=\"meta\">%s</span></td>" % (
                minus("%+.1f" % pair["components"][component]["difference"]), minus("%+.1f to %+.1f" % tuple(pair["components"][component]["interval"])))
                for component, _, _ in parts if component in used)
            out.append('<tr><td>%s − %s</td><td>%s</td><td>%s</td><td class="words">%s</td>%s</tr>' % (
                escape(first), escape(second), minus("%+.1f" % pair["index_difference"]), minus("%+.1f to %+.1f" % tuple(pair["interval"])), escape(pair["sentence"]), cells))
        out.append('</tbody></table></div><p class="note">In points. A pair counts as different only when the interval of its difference excludes zero. %s'
                   "Only components that every run has a counted score for are used: %s.</p>" % (
                       escape(widened[0].upper() + widened[1:] + ". ") if widened else "The intervals are at 95%. ",
                       escape(", ".join(name for component, name, _ in parts if component in used))))
        out += ['<p class="note flag">%s − %s: %s.</p>' % (escape(first), escape(second), escape(pair["caution"])) for pair, (first, second) in zip(pairs, between) if pair.get("caution")]
        out.append("</section>")
    if extension:  # apart from the index: each run's tasks passed, and each pair on the tasks that both asked
        out.append('<section class="card"><h2>The extension</h2><p class="note" style="margin:0 0 8px">Its own numbers, never part of an index or of its difference.</p>%s</section>' % "".join(
            '<p class="note flag">%s.</p>' % escape(minus(line).replace(" -> ", ": ")) for line in extension))
    out.append('<p class="note">Each interval treats a question as one draw for each run, so it covers the choice of questions and the luck of these runs together. '
               "Scores belong to each model file, its sampler and the reply limits used, and are not comparable with published numbers.</p>"
               '<p class="note">%s</p>%s' % (COMPARISON_STAYS_HERE, TAIL))
    return "\n".join(out)
