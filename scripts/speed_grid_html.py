"""One self-contained HTML page for a speed grid report: no script, no network, light and dark.

`page(summary)` takes what `speed_grid.write_report` saves as speed-grid-report.json. Every number on the page is
in that file; nothing is computed here but positions. The look is the capability index report's own, so the two
pages read as one system. Charts are inline SVG, each mark carries its value as a tooltip, and the tables hold
every figure again.
"""

from __future__ import annotations

from html import escape
from typing import Any, List, Mapping, Optional, Sequence

from capability_index_html import SERIES, STYLE

GIB, MIB = 1024 ** 3, 1024 ** 2
EXTRA = """
.grid td, .grid th { text-align:center; vertical-align:top; white-space:normal; min-width:132px; }
.grid th:first-child, .grid td:first-child { text-align:left; white-space:nowrap; }
.grid .big { font-size:20px; font-weight:600; }
.grid .small { color:var(--ink-2); font-size:12px; }
.grid .none { color:var(--ink-2); }
"""
STATES = {"did_not_fit": "Did not fit", "did_not_load": "Did not load", "skipped": "Not tried", "failed": "No number", "stopped": "Stopped", "not_run": "Not run yet"}


def _seconds(value: Optional[float]) -> str:
    if value is None:
        return "-"
    return "%.2f s" % value if value < 10 else "%.0f s" % value if value < 600 else "%.0f min" % (value / 60)


def _number(value: Optional[float], digits: int = 1) -> str:
    return "-" if value is None else format(round(value, digits), ",.%df" % digits)


def _tokens(value: int) -> str:
    return format(value, ",")


def _estimate(said: Mapping[str, Any]) -> str:
    if said["verdict"] == "no_estimate":
        return "no estimate"
    return "%s, %.1f to %.1f GiB" % (said["verdict"].replace("_", " "), said["low_bytes"] / GIB, said["high_bytes"] / GIB)


def _short(reason: str) -> str:
    """The first sentence of a reason, without the word the cell already shows. The whole reason is in the notes below."""
    first = reason.split(". ")[0]
    for word in ("did not fit: ", "not tried: "):
        first = first[len(word):] if first.startswith(word) else first
    return first if len(first) <= 110 else first[:107] + "..."


def _cell(cell: Mapping[str, Any]) -> str:
    """One place in the grid: the speed, or in words why there is none."""
    found = cell.get("figures") or {}
    if cell["state"] == "measured":
        first = (found.get("first_token_ms") or {}).get("p50")
        return ('<td title="%s"><div class="big">%s%s</div><div class="small">tokens/s in total</div><div class="small">%s for one request</div><div class="small">first token %s</div></td>' % (
            escape("%d of %d requests answered" % (found["answered"], found["scheduled"])), _number(found.get("tokens_per_second_total")),
            " †" if cell.get("remarks") else "", _number(found.get("tokens_per_second_one")), _seconds(first / 1000 if first else None)))
    return '<td class="none" title="%s"><div>%s</div><div class="small">%s</div></td>' % (
        escape(cell.get("reason") or ""), STATES.get(cell["state"], cell["state"]), escape(_short(cell.get("reason") or "")))


def _lines(cells: Sequence[Mapping[str, Any]]) -> str:
    """Tokens per second against requests at once, for one context: all requests together, and one request alone."""
    have = [cell for cell in cells if cell["state"] == "measured" and (cell["figures"].get("tokens_per_second_total") or cell["figures"].get("tokens_per_second_one"))]
    if not have:
        return ""
    width, height, left, bottom, top, right = 260.0, 150.0, 38.0, 22.0, 12.0, 46.0
    plot_w, plot_h = width - left - right, height - bottom - top
    most = max(max(cell["figures"].get(key) or 0 for key in ("tokens_per_second_total", "tokens_per_second_one")) for cell in have) or 1.0

    def x(place: int) -> float:
        return left + (plot_w * place / (len(have) - 1) if len(have) > 1 else plot_w / 2)

    def y(value: float) -> float:
        return top + plot_h * (1 - value / most)

    parts = ['<svg viewBox="0 0 %d %d" role="img" aria-label="Tokens per second by requests at once, %s tokens of context">' % (width, height, _tokens(have[0]["context"]))]
    for share in (0.0, 0.5, 1.0):
        parts.append('<line x1="%g" y1="%g" x2="%g" y2="%g" stroke="%s"/><text x="%g" y="%g" text-anchor="end">%s</text>' % (
            left, y(share * most), left + plot_w, y(share * most), "var(--axis)" if share == 0 else "var(--grid)", left - 5, y(share * most) + 4, _number(share * most, 0)))
    for place, cell in enumerate(have):
        parts.append('<text x="%g" y="%g" text-anchor="middle">%d</text>' % (x(place), height - 6, cell["parallel"]))
    for colour, key, name in ((SERIES[0], "tokens_per_second_total", "in total"), (SERIES[1], "tokens_per_second_one", "one request")):
        points = [(x(place), y(cell["figures"][key]), cell) for place, cell in enumerate(have) if cell["figures"].get(key)]
        if len(points) > 1:
            parts.append('<polyline fill="none" stroke="%s" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="%s"/>' % (
                colour, " ".join("%.1f,%.1f" % (px, py) for px, py, _ in points)))
        for px, py, cell in points:
            parts.append('<circle cx="%.1f" cy="%.1f" r="4" fill="%s" stroke="var(--surface)" stroke-width="2"><title>%d at once, %s: %s tokens a second</title></circle>' % (
                px, py, colour, cell["parallel"], name, _number(cell["figures"][key])))
        if points:
            parts.append('<text x="%.1f" y="%.1f" style="fill:var(--ink)">%s</text>' % (points[-1][0] + 8, points[-1][1] + 4, _number(points[-1][2]["figures"][key], 0)))
    return "".join(parts) + "</svg>"


def page(summary: Mapping[str, Any]) -> str:
    setup, cells = summary["setup"], summary["cells"]
    seen = setup["machine"]
    machine = ", ".join(gpu["name"] for gpu in seen["gpus"]) or seen.get("chip") or seen["system"]
    out: List[str] = ['<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
                      "<title>Speed grid: %s</title><style>%s%s</style></head><body class=\"viz-root\"><div class=\"wrap\">" % (escape(setup["model"]["label"]), STYLE, EXTRA),
                      "<h1>%s on %s</h1>" % (escape(setup["model"]["label"]), escape(machine)),
                      '<p class="sub">InferGrade speed grid, experimental · %s%s · %s · replies of up to %d tokens%s · written %s</p>' % (
                          "the model on the processor" if setup["gpu_layers"] == 0 else escape(setup["accelerator"]), " · cards %s" % escape(setup["cards"]) if setup["cards"] else "",
                          escape(setup["runtime"]),
                          setup["reply_tokens"], " · quick" if setup["quick"] else "", escape(summary["written"]))]
    if summary["not_evidence"]:
        out.append('<section class="card"><h2>Not speed evidence for this machine</h2>')
        out += ['<div class="flag">%s</div>' % escape(line[0].upper() + line[1:]) for line in summary["not_evidence"]]
        out.append('<p class="note">The path worked from start to report. The times below say little about what this machine can do.</p></section>')
    # The grid itself: context down, requests at once across.
    contexts, parallel = setup["contexts"], setup["parallel"]
    by_name = {cell["cell"]: cell for cell in cells}
    out.append('<section class="card"><h2>What fits, and how fast</h2><div class="scroll"><table class="grid"><thead><tr><th>Context for each request</th>%s</tr></thead><tbody>' % "".join(
        "<th>%d at once</th>" % count for count in parallel))
    for context in contexts:
        out.append("<tr><td>%s tokens</td>%s</tr>" % (_tokens(context), "".join(_cell(by_name["%dx%d" % (context, count)]) for count in parallel)))
    out.append('</tbody></table></div><p class="note">Every cell is one fresh server holding that context for each of that many requests, under the same pinned load. '
               "Tokens per second in total counts every reply token over the time the whole load took, reading included. † see the notes below.</p></section>")
    # The shape: more at once gives more in total and less for each.
    drawn = [(context, _lines([by_name["%dx%d" % (context, count)] for count in parallel])) for context in contexts]
    if any(chart for _, chart in drawn):
        out.append('<section class="card"><h2>Tokens per second by requests at once</h2><div class="legend">%s</div><div class="multiples">' % "".join(
            '<span><i style="background:%s"></i>%s</span>' % pair for pair in ((SERIES[0], "all requests together"), (SERIES[1], "one request while it writes"))))
        out += ["<div><h3>%s tokens of context</h3>%s</div>" % (_tokens(context), chart) for context, chart in drawn if chart]
        out.append('</div><p class="note">Across: requests at once. Up: reply tokens per second, from zero. Each panel has its own scale.</p></section>')
    # Notes on single cells.
    noted = [(cell, line) for cell in cells for line in ([cell["reason"]] if cell.get("reason") else []) + list(cell.get("remarks") or [])]
    if noted:
        out.append('<section class="card"><h2>Cells without a number, and what to know about the others</h2>')
        out += ['<div class="flag"><strong>%s × %d.</strong> %s</div>' % (_tokens(cell["context"]), cell["parallel"], escape(line)) for cell, line in noted]
        out.append("</section>")
    # Reading.
    read = [cell for cell in cells if (cell.get("figures") or {}).get("reading")]
    if read:
        out.append('<section class="card"><h2>How long reading takes</h2><div class="scroll"><table><thead><tr><th>Context × at once</th><th>Requests never read before</th>'
                   "<th>Their length</th><th>Time to the first token</th><th>Tokens read per second</th><th>The whole context at that rate</th></tr></thead><tbody>")
        for cell in read:
            reading = cell["figures"]["reading"]
            out.append("<tr><td>%s × %d</td><td>%d</td><td>%s tokens</td><td>%s</td><td>%s</td><td>%s</td></tr>" % (
                _tokens(cell["context"]), cell["parallel"], reading["requests"], _tokens(round(reading["prompt_tokens"])), _seconds(reading["seconds"]),
                _number(reading["tokens_per_second"], 0), _seconds(reading["full_context_seconds"])))
        out.append('</tbody></table></div><p class="note">Medians over the requests of a cell that the server could not have read before. The last column is the context '
                   "divided by the measured rate: a projection from requests that fill most of the window, not a measurement of its last token.</p></section>")
    # The estimate against what happened.
    out.append('<section class="card"><h2>The memory estimate against what happened</h2>')
    if summary["estimate"]["status"] != "estimated":
        out.append('<p class="note" style="color:var(--ink)">No estimate for this file: %s. Nothing was ruled out beforehand, and whether a cell fits is only what loading it showed.</p>' % escape(
            "; ".join("%s (%s)" % (reason["code"], reason["detail"]) for reason in summary["estimate"]["refusal_reasons"] or [])))
    out.append('<div class="scroll"><table><thead><tr><th>Context × at once</th><th>Estimate</th><th>Loaded</th><th>Context cache, server</th><th>Context cache, estimated</th>'
               '<th>All buffers, server</th><th>On the cards, peak</th><th class="words">Check</th></tr></thead><tbody>')
    for cell in cells:
        said, server, memory = cell["predicted"], cell.get("server_said") or {}, cell.get("memory") or {}
        out.append('<tr><td>%s × %d</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td class="words">%s</td></tr>' % (
            _tokens(cell["context"]), cell["parallel"], escape(_estimate(said)), {True: "yes", False: "no", None: "-"}[cell.get("fit")],
            "%s MiB" % _number(server["kv_cache_mib"], 0) if server.get("kv_cache_mib") is not None else "-",
            "%s MiB" % _number(said["kv_cache_bytes"] / MIB, 0) if said.get("kv_cache_bytes") else "-",
            "%s MiB" % _number(server["buffers_total_mib"], 0) if server.get("buffers_total_mib") is not None else "-",
            "%.1f GiB" % (memory["ours_peak_mib"] / 1024) if memory.get("ours_peak_mib") is not None else "-", escape(cell.get("estimate_check") or "-")))
    out.append('</tbody></table></div><p class="note">Memory to fit into: %.1f GiB, %s. The estimate is context_capacity\'s, from the file\'s header: a range, not a bound. '
               "The server's figures are its own log lines. Memory on the cards is read by nvidia-smi, where there is one.</p></section>" % (
                   setup["memory_budget_bytes"] / GIB, escape(setup["memory_budget_is"])))
    # Every figure again.
    out.append('<section class="card"><h2>All figures</h2><div class="scroll"><table><thead><tr><th>Context × at once</th><th>Workload</th><th>Answered</th><th>First token, median</th>'
               '<th>95th percentile</th><th>First visible answer, median</th><th>Tokens/s, one request</th><th>Tokens/s in total</th><th>Seconds</th><th class="words">State</th></tr></thead><tbody>')
    for cell in cells:
        found = cell.get("figures") or {}
        first, visible = found.get("first_token_ms") or {}, (found.get("first_answer_ms") or {}).get("p50")
        out.append('<tr><td>%s × %d</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td class="words">%s</td></tr>' % (
            _tokens(cell["context"]), cell["parallel"], escape(cell["workload"]), "%d of %d" % (found["answered"], found["scheduled"]) if found else "-",
            _seconds(first["p50"] / 1000 if first.get("p50") else None), _seconds(first["p95"] / 1000 if first.get("p95") else None),
            "withheld" if found.get("first_answer_withheld") else _seconds(visible / 1000 if visible else None),
            _number(found.get("tokens_per_second_one")), _number(found.get("tokens_per_second_total")), _number(found.get("seconds"), 0),
            escape("Measured" if cell["state"] == "measured" else "%s: %s" % (STATES.get(cell["state"], cell["state"]), cell.get("reason") or ""))))
    out.append("</tbody></table></div>")
    out.append('<p class="note">Model file sha256 %s · %s · trained for %s tokens of context · Runner %s</p></section>' % (
        escape(setup["model"]["sha256"]), "%.1f GiB" % (setup["model"]["bytes"] / GIB),
        _tokens(setup["model"]["trained_context"]) if setup["model"]["trained_context"] else "an unknown number of", escape(setup["commit"] or "unknown")))
    out.append('<p class="note">These numbers belong to this machine, this server build, this model file and this load: unmodified AIPerf sending the lane\'s own workloads, '
               "plain greedy sampling, thinking off. They say nothing about how capable the model is. One run of each cell names no winner between two close setups.</p></div></body></html>")
    return "\n".join(out)
