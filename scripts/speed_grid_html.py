"""One self-contained HTML page for a speed grid report: no script, no network, light and dark.

`page(summary)` takes what `speed_grid.write_report` saves as speed-grid-report.json. Every number on the page is
in that file; nothing is computed here but positions, and how full a context was: the length of the prompts over
the context they were sent into (`filled`). The look is the capability index report's own stylesheet, so the pages
read as one system. Charts are inline SVG, each mark carries its value as a tooltip, and the tables hold every figure again.

A context whose prompts filled less than half of it (`MEMORY_ONLY`) is shown as a memory result: it fits, with what it
took, and its speed is labelled with the prompt length it was measured with. The lane's longest pinned load fills a
window of 32,768 tokens, so every longer context is such a row until a longer load exists.
"""

from __future__ import annotations

from html import escape
from typing import Any, List, Mapping, Optional, Sequence

from capability_index_html import MISSING, SERIES, TAIL, closed, day, head, machine_of, sentence

GIB, MIB = 1024 ** 3, 1024 ** 2
MEMORY_ONLY = 0.5  # of a context: with prompts shorter than this share of it, a cell says what fits and not how fast that context is
STATES = {"did_not_fit": "Did not fit", "did_not_load": "Did not load", "skipped": "Not tried", "failed": "No number", "stopped": "Stopped", "not_run": "Not run yet"}
HOW = {"cuda": "the model on the graphics card (CUDA)", "metal": "the model on the graphics processor (Metal)"}


def _seconds(value: Optional[float]) -> str:
    if value is None:
        return MISSING
    return "%.2f s" % value if value < 10 else "%.0f s" % value if value < 600 else "%.0f min" % (value / 60)


def _number(value: Optional[float], digits: int = 1) -> str:
    return MISSING if value is None else format(round(value, digits), ",.%df" % digits)


def _tokens(value: float) -> str:
    return format(round(value), ",")


def _thousands(value: float) -> str:
    """A prompt length as a reader says it: 24k."""
    return "%dk" % round(value / 1000) if value >= 1000 else "%d" % value


def prompt_tokens(cell: Mapping[str, Any]) -> Optional[float]:
    """How long the prompts of a cell were, in tokens: the median of the requests the server had not read before, or the mean of all answered ones."""
    found = cell.get("figures") or {}
    if (found.get("reading") or {}).get("prompt_tokens"):
        return found["reading"]["prompt_tokens"]
    return found["prompt_tokens"] / found["answered"] if found.get("prompt_tokens") and found.get("answered") else None


def filled(cell: Mapping[str, Any]) -> Optional[float]:
    """The share of its context that a cell's prompts filled. None where no request was answered."""
    length = prompt_tokens(cell)
    return length / cell["context"] if length and cell.get("context") else None


def memory_only(cell: Mapping[str, Any]) -> bool:
    """Whether a measured cell says what fits and not how fast its context is: its prompts filled less than half of it."""
    share = filled(cell)
    return cell.get("state") == "measured" and share is not None and share < MEMORY_ONLY


def _memory(cell: Mapping[str, Any]) -> str:
    """What a loaded cell took: on the cards where they can be read, else the server's own buffers."""
    cards, buffers = (cell.get("memory") or {}).get("ours_peak_mib"), (cell.get("server_said") or {}).get("buffers_total_mib")
    return "%.1f GiB on the cards at the peak" % (cards / 1024) if cards is not None else "%.1f GiB in the server's buffers" % (buffers / 1024) if buffers is not None else ""


def _estimate(said: Mapping[str, Any]) -> str:
    if said["verdict"] == "no_estimate":
        return "no estimate"
    return "%s, %.1f to %.1f GiB" % (said["verdict"].replace("_", " "), said["low_bytes"] / GIB, said["high_bytes"] / GIB)


def _cell(cell: Mapping[str, Any]) -> str:
    """One place in the grid: the speed, or what fits, or in two words why there is no number. The reason in full is in the notes."""
    found = cell.get("figures") or {}
    if cell["state"] != "measured":
        return '<td class="none"><div>%s</div></td>' % STATES.get(cell["state"], cell["state"])
    answered = escape("%d of %d requests answered" % (found["answered"], found["scheduled"]))
    dagger = " †" if cell.get("remarks") else ""
    if memory_only(cell):
        return ('<td title="%s"><div class="big">Fits%s</div><div class="small">%s</div><div class="small">with %s-token prompts: %s tokens/s over the whole load</div></td>' % (
            answered, dagger, escape(_memory(cell)), _thousands(prompt_tokens(cell) or 0), _number(found.get("tokens_per_second_total"), 0)))
    first = (found.get("first_token_ms") or {}).get("p50")
    return ('<td title="%s"><div class="big">%s%s</div><div class="small">tokens/s over the whole load</div><div class="small">each request writes at %s</div>'
            '<div class="small">first token %s</div></td>' % (answered, _number(found.get("tokens_per_second_total")), dagger, _number(found.get("tokens_per_second_one")),
                                                              _seconds(first / 1000 if first else None)))


def _lines(cells: Sequence[Mapping[str, Any]], most: float) -> str:
    """Tokens per second against requests at once, for one context: all requests together, and one request alone. `most` is the top of the scale, the same for every context."""
    have = [cell for cell in cells if cell["state"] == "measured" and (cell["figures"].get("tokens_per_second_total") or cell["figures"].get("tokens_per_second_one"))]
    if not have:
        return ""
    width, height, left, bottom, top, right = 260.0, 150.0, 38.0, 22.0, 12.0, 46.0
    plot_w, plot_h = width - left - right, height - bottom - top

    def x(place: int) -> float:
        return left + (plot_w * place / (len(have) - 1) if len(have) > 1 else plot_w / 2)

    def y(value: float) -> float:
        return top + plot_h * (1 - value / most)

    parts = ['<svg viewBox="0 0 %d %d" role="img" aria-label="Tokens per second by requests at once, %s tokens of context">' % (width, height, _tokens(have[0]["context"]))]
    for share in (0.0, 0.5, 1.0):
        parts.append('<line x1="%g" y1="%g" x2="%g" y2="%g" stroke="%s"/><text x="%g" y="%g" text-anchor="end">%s</text>' % (
            left, y(share * most), left + plot_w, y(share * most), "var(--line2)" if share == 0 else "var(--line)", left - 5, y(share * most) + 4, _number(share * most, 0)))
    for place, cell in enumerate(have):
        parts.append('<text x="%g" y="%g" text-anchor="middle">%d</text>' % (x(place), height - 6, cell["parallel"]))
    for colour, key, name in ((SERIES[0], "tokens_per_second_total", "over the whole load"), (SERIES[1], "tokens_per_second_one", "one request while it writes")):
        points = [(x(place), y(cell["figures"][key]), cell) for place, cell in enumerate(have) if cell["figures"].get(key)]
        if len(points) > 1:
            parts.append('<polyline fill="none" stroke="%s" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="%s"/>' % (
                colour, " ".join("%.1f,%.1f" % (px, py) for px, py, _ in points)))
        for px, py, cell in points:
            parts.append('<circle cx="%.1f" cy="%.1f" r="4" fill="%s" stroke="var(--surface)" stroke-width="2"><title>%d at once, %s: %s tokens a second</title></circle>' % (
                px, py, colour, cell["parallel"], name, _number(cell["figures"][key])))
        if points:
            parts.append('<text x="%.1f" y="%.1f" style="fill:var(--text)">%s</text>' % (points[-1][0] + 8, points[-1][1] + 4, _number(points[-1][2]["figures"][key], 0)))
    return "".join(parts) + "</svg>"


def _context(context: int, cells: Sequence[Mapping[str, Any]]) -> str:
    """What a row or a chart of one context is called: the context, and for a memory result the prompts its speeds were measured with."""
    lengths = [prompt_tokens(cell) for cell in cells if memory_only(cell)]
    return "%s tokens" % _tokens(context) if not lengths else "%s-token window, prompts of about %s tokens" % (_tokens(context), _tokens(max(lengths)))


def page(summary: Mapping[str, Any]) -> str:
    setup, cells = summary["setup"], summary["cells"]
    machine = machine_of(setup["machine"])
    label = setup["model"]["label"]
    out: List[str] = [head("Speed grid: %s" % label, "InferGrade speed grid · experimental", "%s on %s" % (label, machine), "%s · replies of up to %d tokens%s · %s" % (
        "The model on the processor" if setup["gpu_layers"] == 0 else sentence(HOW.get(setup["accelerator"], setup["accelerator"])), setup["reply_tokens"],
        " · quick grid" if setup["quick"] else "", day(summary["written"])))]
    if summary["not_evidence"]:
        out.append('<section class="card"><h2>Not speed evidence for this machine</h2>')
        out += ['<div class="flag">%s</div>' % escape(sentence(line)) for line in summary["not_evidence"]]
        out.append('<p class="note">The path worked from start to report. The times below say little about what this machine can do.</p></section>')
    contexts, parallel = setup["contexts"], setup["parallel"]
    by_name = {cell["cell"]: cell for cell in cells}
    rows = {context: [by_name["%dx%d" % (context, count)] for count in parallel] for context in contexts}
    # First what most readers look for: how fast one request is read and written.
    alone = [(context, next((cell for cell in rows[context] if cell["state"] == "measured"), None)) for context in contexts]
    alone = [(context, cell) for context, cell in alone if cell is not None and cell["parallel"] == min(parallel)]
    if alone:
        out.append('<section class="card"><h2>One request at a time</h2><div class="scroll"><table class="grid"><thead><tr><th>Context</th><th>Prompt</th><th>Reads the prompt at</th>'
                   "<th>Writes the reply at</th><th>First token after</th></tr></thead><tbody>")
        for context, cell in alone:
            found, length = cell["figures"], prompt_tokens(cell)
            reading, first = found.get("reading") or {}, (found.get("first_token_ms") or {}).get("p50")
            out.append('<tr><td>%s tokens</td><td>%s</td><td><div class="big">%s</div><div class="small">tokens/s</div></td><td><div class="big">%s</div><div class="small">tokens/s</div></td>'
                       '<td><div class="big">%s</div></td></tr>' % (
                           _tokens(context), "%s tokens<div class=\"small\">%.0f%% of the context</div>" % (_tokens(length), 100 * length / context) if length else MISSING,
                           _number(reading.get("tokens_per_second"), 0), _number(found.get("tokens_per_second_one")), _seconds(first / 1000 if first else None)))
        out.append('</tbody></table></div><p class="note">%s at once. Reading is prompt processing: the tokens of a prompt the server had not seen, over the time to its first token. '
                   "Writing is generation: reply tokens per second from the first token to the last.%s</p></section>" % (
                       "One request" if min(parallel) == 1 else "%d requests" % min(parallel),
                       " A speed stands for the prompt length beside it, not for the whole context where the prompt fills little of it." if any(memory_only(cell) for _, cell in alone) else ""))
    # The grid itself: context down, requests at once across.
    out.append('<section class="card"><h2>What fits, and how fast together</h2><div class="scroll"><table class="grid"><thead><tr><th>Context for each request</th>%s</tr></thead><tbody>' % "".join(
        "<th>%d at once</th>" % count for count in parallel))
    for context in contexts:
        partly = [filled(cell) for cell in rows[context] if memory_only(cell)]
        out.append("<tr><td>%s tokens%s</td>%s</tr>" % (_tokens(context), '<div class="small">memory result: the prompts filled %.0f%% of it</div>' % (100 * max(partly)) if partly else "",
                                                       "".join(_cell(cell) for cell in rows[context])))
    out.append('</tbody></table></div><p class="note">Every cell is one fresh server holding that context for each of that many requests, under the same pinned load. '
               "Tokens per second over the whole load counts every reply token over the time the load took, reading included, so with one request it is lower than the speed "
               "that request writes at.%s%s</p></section>" % (
                   " A memory result says that the context fits and what it took; its prompts were far shorter than the context, so its speed is that of those prompts. "
                   "No load here fills a context longer than 32,768 tokens." if any(memory_only(cell) for cell in cells) else "",
                   " † see the notes below." if any(cell.get("remarks") for cell in cells if cell["state"] == "measured") else ""))
    # The shape: more at once gives more in total and less for each.
    speeds = [cell["figures"].get(key) or 0 for cell in cells if cell["state"] == "measured" for key in ("tokens_per_second_total", "tokens_per_second_one")]
    drawn = [(context, _lines(rows[context], max(speeds) or 1.0)) for context in contexts] if speeds else []
    if any(chart for _, chart in drawn):
        out.append('<section class="card"><h2>Tokens per second by requests at once</h2><div class="legend">%s</div><div class="multiples">' % "".join(
            '<span><i class="ci-swatch" style="background:%s"></i>%s</span>' % pair for pair in ((SERIES[0], "all requests, over the whole load"), (SERIES[1], "one request while it writes"))))
        out += ["<div><h3>%s</h3>%s</div>" % (_context(context, rows[context]), chart) for context, chart in drawn if chart]
        out.append('</div><p class="note">Across: requests at once. Up: reply tokens per second, from zero, on the same scale in every panel.</p></section>')
    # Notes on single cells.
    if summary["notes"]:
        out.append('<section class="card"><h2>Cells without a number, and what to know about the others</h2>')
        out += ['<div class="flag"><strong>%s.</strong> %s</div>' % (escape(sentence(note["cells"]).replace(" x ", " × ")), escape(sentence(note["note"]))) for note in summary["notes"]]
        out.append("</section>")
    # Reading.
    read = [cell for cell in cells if (cell.get("figures") or {}).get("reading")]
    if read:
        table = ['<div class="scroll"><table><thead><tr><th>Context × at once</th><th>Requests never read before</th><th>Their length</th><th>Share of the context</th>'
                 "<th>Time to the first token</th><th>Tokens read per second</th><th>The whole context at that rate</th></tr></thead><tbody>"]
        for cell in read:
            reading = cell["figures"]["reading"]
            table.append("<tr><td>%s × %d</td><td>%d</td><td>%s tokens</td><td>%.0f%%</td><td>%s</td><td>%s</td><td>%s</td></tr>" % (
                _tokens(cell["context"]), cell["parallel"], reading["requests"], _tokens(reading["prompt_tokens"]), 100 * reading["prompt_tokens"] / cell["context"],
                _seconds(reading["seconds"]), _number(reading["tokens_per_second"], 0), _seconds(reading["full_context_seconds"])))
        table.append('</tbody></table></div><p class="note">Medians over the requests of a cell that the server could not have read before. What was measured is the time to read prompts of '
                     "the length shown, which is the share of the context beside it. The last column divides the whole context by that rate: a projection, and where the prompts "
                     "filled a small share of the context, one that reaches far beyond what was measured.</p>")
        out.append(closed("How long reading takes", "".join(table), "prompt processing, cell by cell"))
    # The estimate against what happened.
    table = []
    if summary["estimate"]["status"] != "estimated":
        table.append('<p class="note said">No estimate for this file: %s. Nothing was ruled out beforehand, and whether a cell fits is only what loading it showed.</p>' % escape(
            "; ".join(reason.get("detail") or str(reason.get("code", "")).replace("_", " ") for reason in summary["estimate"]["refusal_reasons"] or [])))
    table.append('<div class="scroll"><table><thead><tr><th>Context × at once</th><th>Estimate</th><th>Loaded</th><th>Context cache, server</th><th>Context cache, estimated</th>'
                 '<th>All buffers, server</th><th>On the cards, peak</th><th class="words">Check</th></tr></thead><tbody>')
    for cell in cells:
        said, server, memory = cell["predicted"], cell.get("server_said") or {}, cell.get("memory") or {}
        table.append('<tr><td>%s × %d</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td class="words">%s</td></tr>' % (
            _tokens(cell["context"]), cell["parallel"], escape(_estimate(said)), {True: "yes", False: "no", None: MISSING}[cell.get("fit")],
            "%s MiB" % _number(server["kv_cache_mib"], 0) if server.get("kv_cache_mib") is not None else MISSING,
            "%s MiB" % _number(said["kv_cache_bytes"] / MIB, 0) if said.get("kv_cache_bytes") else MISSING,
            "%s MiB" % _number(server["buffers_total_mib"], 0) if server.get("buffers_total_mib") is not None else MISSING,
            "%.1f GiB" % (memory["ours_peak_mib"] / 1024) if memory.get("ours_peak_mib") is not None else MISSING, escape(sentence(cell.get("estimate_check") or MISSING))))
    table.append('</tbody></table></div><p class="note">Memory to fit into: %.1f GiB, %s. The estimate is worked out beforehand from the model file\'s header: a range, not a bound. '
                 "The server's figures are its own log lines. Memory on the cards is read by nvidia-smi, where there is one.</p>" % (
                     setup["memory_budget_bytes"] / GIB, escape(setup["memory_budget_is"])))
    out.append(closed("The memory estimate against what happened", "".join(table), "what was expected to fit, and what did"))
    # Every figure again. Why a cell has no number is in the notes above, once, and not in a column here.
    table = ['<div class="scroll"><table><thead><tr><th>Context × at once</th><th>Prompt length</th><th>Answered</th><th>First token, median</th>'
             "<th>95th percentile</th><th>First visible answer, median</th><th>Tokens/s, one request</th><th>Tokens/s over the whole load</th><th>Seconds</th><th>State</th></tr></thead><tbody>"]
    for cell in cells:
        found, length = cell.get("figures") or {}, prompt_tokens(cell)
        first, visible = found.get("first_token_ms") or {}, (found.get("first_answer_ms") or {}).get("p50")
        table.append("<tr><td>%s × %d</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>" % (
            _tokens(cell["context"]), cell["parallel"], _tokens(length) if length else MISSING, "%d of %d" % (found["answered"], found["scheduled"]) if found else MISSING,
            _seconds(first["p50"] / 1000 if first.get("p50") else None), _seconds(first["p95"] / 1000 if first.get("p95") else None),
            "withheld" if found.get("first_answer_withheld") else _seconds(visible / 1000 if visible else None),
            _number(found.get("tokens_per_second_one")), _number(found.get("tokens_per_second_total")), _number(found.get("seconds"), 0),
            "Fits, memory result" if memory_only(cell) else "Measured" if cell["state"] == "measured" else STATES.get(cell["state"], cell["state"])))
    table.append("</tbody></table></div>")
    out.append(closed("All figures", "".join(table), "every cell"))
    loads = list(dict.fromkeys(cell["workload"] for cell in cells if cell.get("workload")))
    about = [("Model file", escape(label)), ("Its sha256", '<span class="mono">%s</span>' % escape(setup["model"]["sha256"])),
             ("Its size", "%.1f GiB" % (setup["model"]["bytes"] / GIB)),
             ("Trained for", "%s tokens of context" % (_tokens(setup["model"]["trained_context"]) if setup["model"]["trained_context"] else "an unknown number of")),
             ("Machine", escape(machine + (" · graphics card %s" % setup["cards"] if setup["cards"] else ""))), ("Server build", escape(setup["runtime"])),
             ("Load", escape("unmodified AIPerf, plain greedy sampling, thinking off%s" % (": " + ", ".join(loads) if loads else ""))),
             ("Runner version", '<span class="mono">%s</span>' % escape(setup["commit"] or "unknown"))]
    out.append(closed("Setup", '<table class="setup"><tbody>%s</tbody></table>' % "".join("<tr><th>%s</th><td>%s</td></tr>" % pair for pair in about), "model file, server, load, versions"))
    out.append('<p class="note">These numbers belong to this machine, this server build, this model file and this load: unmodified AIPerf sending pinned prompts, '
               "plain greedy sampling, thinking off. They say nothing about how capable the model is. One run of each cell names no winner between two close setups.</p>" + TAIL)
    return "\n".join(out)
