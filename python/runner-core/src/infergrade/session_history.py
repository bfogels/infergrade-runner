"""Read a closed, local pilot using the original lane readers. No regrading or fresh evidence."""

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence, Set, Tuple

from infergrade import endpoint_compare, endpoint_evidence
from infergrade import endpoint_performance as perf
from infergrade import public_harness as lane
from infergrade import public_harness_compare as compare


@dataclass(frozen=True)
class Reproduction:
    """A diagnostic, never a report. Do not copy text or any saved scores into it."""

    lane_name: str
    rows_checked: int
    groups_checked: int
    unavailable: Tuple[str, ...]
    evidence_class: str = field(default="replayed", init=False)
    publishable: bool = field(default=False, init=False)


_COMMON = ("exact HTTP bytes and headers", "server lifecycle and resource timeline",
           "transport failures, cancellations and retries as wire events")


def _same(actual: Any, expected: Any, field: str) -> None:
    if lane._digest(actual) != lane._digest(expected):
        raise lane.HarnessError("could not reproduce " + field)


def _check_panel_summary(computed: Mapping[str, Any], saved: Any) -> None:
    # NormalDist.inv_cdf(0.975) differs in its last bit across Python versions.
    # Compare only those interval endpoints at machine precision. Never change
    # the saved report, whose exact digest is checked against the regrade.
    if isinstance(saved, dict) and isinstance(saved.get("scores"), dict):
        scores = saved["scores"].copy()
        for name, score in (computed["scores"] or {}).items():
            bounds = score.get("wilson_95")
            entry = scores.get(name)
            recorded = entry.get("wilson_95") if isinstance(entry, dict) else None
            if bounds and isinstance(recorded, list) and len(recorded) == len(bounds) and all(
                    type(x) is float and 0 <= x <= 1 and abs(x - y) <= sys.float_info.epsilon
                    for x, y in zip(recorded, bounds)):
                scores[name] = dict(entry, wilson_95=bounds)
        saved = dict(saved, scores=scores)
    _same(computed, saved, "summary")


def _local(path: Path) -> Path:
    if path.resolve() != path:
        raise lane.HarnessError("refusing a linked history file")
    return path


def _benchmark(folder: Path, report: Mapping[str, Any]) -> Reproduction:
    private, identity, label = folder / "private", report["identity"], report["model_label"]
    if not lane._LABEL.fullmatch(label) or not lane._LABEL.fullmatch(identity["panel_id"]):
        raise lane.HarnessError("invalid history label")
    _same(identity["server"]["mode"], "managed", "server mode")
    _same(lane._digest(identity), report["identity_sha256"], "identity")
    # The attempts and final observation can all agree on the wrong settings.
    compare._check_server_counts(identity, report.get("reported_server"))
    # Older logs can retain only the label used to locate the native files.
    if "model" in identity or report.get("requested_server") is not None:
        compare._check_managed_launch(report)
    panel = lane.load_panel(identity["panel_id"])
    _same(lane._digest(panel), identity["panel_sha256"], "panel pin")
    benchmark = panel["benchmark"]
    if benchmark not in ("ifbench", "mmlu_pro", "bbeh_mini"):
        raise lane.HarnessError("unsupported historical benchmark")
    logs = _local(private / "harness")
    files = lane.native_logs(logs, label, panel)
    if not files:
        raise lane.HarnessError("no saved native logs")
    _same({str(p.relative_to(private)): lane._sha256_file(_local(p)) for p in files}, report["native_logs"], "native log digests")
    data = []
    if panel["harness"] == "evalscope":
        # Only the selected rows were staged. panel_rows checks their IDs and pinned canonical digest.
        data = lane.panel_rows(panel, _local(private / "dataset/default_train.jsonl").read_bytes(), panel["dataset"]["rows"])
    items = lane.ingest(logs, label, panel, data, identity["limits"]["output_tokens_per_item"])
    _same(items, report["items"], "items")
    summary = lane.summarize(items, lane.METRICS[benchmark])
    _check_panel_summary(summary, report["summary"])
    attempts = report.get("attempts")
    if not isinstance(attempts, list) or not attempts:
        raise lane.HarnessError("missing historical attempts")
    # Older pilots did not keep every clock. Check what survives without
    # treating an omitted time as zero or requiring a modern regrade.
    compare._check_managed_attempts(report)
    compare._attempt_times(report, allow_missing=True)
    dated = [attempt for attempt in attempts if "started_unix" in attempt]
    if dated:
        compare._attempt_starts({"attempts": dated})
    log = _local(private / "server.log")
    if not log.is_file():
        raise lane.HarnessError("missing server log")
    server = lane._server_evidence(log)
    # The server log is appended in attempt order. The panel reader can
    # reorder the same replies by question ID, so compare lengths as a multiset.
    lengths = server["lengths"]
    start = 0
    for attempt in attempts:
        logged = attempt.get("server_logged") if isinstance(attempt, dict) else None
        count = logged.get("generations") if isinstance(logged, dict) else None
        if type(count) is not int or not 0 <= count <= len(lengths) - start:
            raise lane.HarnessError("could not reproduce attempt generations")
        _same(sum(lengths[start:start + count]), logged.get("output_tokens"), "attempt output tokens")
        start += count
    _same(start, server["generations"], "attempt generations")
    _same(server["generations"], len(items), "server generation count")
    _same(server["output_tokens"], summary["output_tokens"], "server token total")
    _same(sorted(lengths), sorted(item["output_tokens"] for item in items), "server reply lengths")
    missing = _COMMON + ("response chunk boundaries and arrival times",)
    regrade = lane._load(_local(folder / "rescore.json"))
    _same(regrade["identity_sha256"], report["identity_sha256"], "regrade identity")
    if "report_sha256" in regrade:
        _same(regrade["report_sha256"], lane._digest(report), "regrade report binding")
    else:
        missing += ("report digest in legacy regrade",)
    return Reproduction(panel["harness"], len(items), len(attempts), missing)


def _check_profile(folder: Path, concurrency: int, sessions: int) -> None:
    """Check the profiling load when the client retained its phase settings."""
    config = lane._load(folder / "profile_export_aiperf.json").get("input_config", {})
    if not isinstance(config, dict):
        raise lane.HarnessError("invalid historical profiling config")
    if "phases" not in config:
        return
    phases = config["phases"]
    if not isinstance(phases, list) or any(not isinstance(phase, dict) for phase in phases):
        raise lane.HarnessError("invalid historical profiling phases")
    matches = [p for p in phases if "profiling" in (p.get("kind"), p.get("name"))]
    if len(matches) != 1:
        raise lane.HarnessError("expected one historical profiling phase")
    phase = matches[0]
    expected = {"kind": "profiling", "name": "profiling", "concurrency": concurrency, "sessions": sessions}
    for key, value in expected.items():
        if key in phase:
            _same(phase[key], value, "profiling " + key)


def _check_payloads(folder: Path, request: Mapping[str, Any], planned: Sequence[Mapping[str, Any]],
                    seen: Set[str]) -> Sequence[Mapping[str, Any]]:
    """Match by conversation and turn, since the two AIPerf exports can arrive in different orders."""
    fixed = {"model": perf.model_name(request), "stream": True, "stream_options": {"include_usage": True}, **request["body"]}
    records = perf._by_request(folder / "profile_export.jsonl", len(planned), len(perf.KINDS))
    raw = perf._by_request(folder / "profile_export_raw.jsonl", len(planned), len(perf.KINDS))
    for index, payload in enumerate(planned):
        if index not in records or index not in raw:
            raise lane.HarnessError("missing historical client export for a planned request")
        conversation = "chat-%d" % (index // len(perf.KINDS))
        for source in (records, raw):
            _same(source[index]["metadata"].get("conversation_id"), conversation, "conversation ID")
        measured, exported = records[index]["metadata"], raw[index]["metadata"]
        request_id = exported.get("x_request_id")
        if not isinstance(request_id, str) or not request_id.strip() or request_id in seen \
                or measured.get("x_request_id") != request_id:
            raise lane.HarnessError("missing, repeated or inconsistent request ID")
        seen.add(request_id)
        for key in ("request_start_ns", "request_end_ns"):
            if measured.get(key) is not None and exported.get(key) is not None:
                _same(measured[key], exported[key], key)
        if not isinstance(payload, dict) or not isinstance(payload.get("messages"), list) or not payload["messages"]:
            raise lane.HarnessError("missing messages in planned payload")
        _same(payload, {**fixed, "messages": payload["messages"]}, "planned payload")
        _same(raw[index].get("payload"), payload, "exported payload")
    return [raw[i]["metadata"] for i in range(len(planned))]


def _check_raw_clocks(level: Mapping[str, Any], metadata: Sequence[Mapping[str, Any]], limit: int) -> Mapping[str, Any]:
    """Use raw-only timestamps as constraints, never as input to the reproduced figures."""
    rows = [dict(row) for row in level["requests"]]
    for row, raw in zip(rows, metadata):
        for clock, key in (("started_ns", "request_start_ns"), ("ended_ns", "request_end_ns")):
            if row.get(clock) is None and raw.get(key) is not None:
                row[clock] = raw[key]
    if rows == level["requests"]:
        return level
    if any(not endpoint_evidence._valid_row(row, limit, require_clocks=False) for row in rows) \
            or not endpoint_evidence._in_turn(rows) or perf.peak_in_flight(rows) > level["concurrency"]:
        raise lane.HarnessError("inconsistent request clocks in the raw export")
    return {**level, "requests": rows}


def _documents(private: Path, report: Mapping[str, Any]) -> Reproduction:
    request = report["request"]
    if request["workload"] != perf.DOCUMENTS or request["server"]["mode"] != "managed":
        raise lane.HarnessError("unsupported historical workload")
    if report.get("stopped_by") is not None or report.get("server_failure") is not None or report.get("client_errors") not in (None, []):
        raise lane.HarnessError("expected a closed document run without server or client errors")
    _same(request["body"], perf.request_body(request), "request settings")
    # Closed pilots used a single round of at most 30 conversations. The retained
    # request has no local model or server paths, so validate its load on its own.
    load = lane._exact(request["load"], "load", {"concurrency": list, "requests_per_level": int})
    asked, count = load["concurrency"], load["requests_per_level"]
    if not 1 <= len(asked) <= 8 or any(type(n) is not int or not 1 <= n <= 64 for n in asked) or sorted(set(asked)) != asked:
        raise lane.HarnessError("invalid historical load levels")
    if count % len(perf.KINDS) or not max(asked) * len(perf.KINDS) <= count <= 90:
        raise lane.HarnessError("invalid historical load size")
    levels = report["levels"]
    if not isinstance(levels, list) or any(not isinstance(level, dict) for level in levels):
        raise lane.HarnessError("invalid historical load records")
    _same([level.get("concurrency") for level in levels], asked, "load levels")
    seen: Set[str] = set()
    timed_levels = []
    client_elapsed = 0.0
    total = 0
    for level in levels:
        n = level["concurrency"]
        sessions = lane._load(_local(private / ("conversations-%d.json" % n)))["data"]
        for i, session in enumerate(sessions):
            _same(session["session_id"], "chat-%d" % i, "conversation order")
            _same(len(session["payloads"]), len(perf.KINDS), "conversation length")
        planned = [payload for session in sessions for payload in session["payloads"]]
        _same(len(planned), count, "planned requests")
        folder = _local(private / ("load-%d" % n))
        for name in ("profile_export.jsonl", "profile_export_raw.jsonl", "profile_export_aiperf.json"):
            if not _local(folder / name).is_file():
                raise lane.HarnessError("missing client export")
        seconds = perf.client_seconds(folder)
        if seconds <= 0:
            raise lane.HarnessError("missing client duration")
        _check_profile(folder, n, len(sessions))
        metadata = _check_payloads(folder, request, planned, seen)
        rows = perf.account(folder, request, [payload["messages"] for payload in planned])
        target, thinking = request["first_answer_target_ms"], request["reply"]["thinking"]
        _same(rows, level["requests"], "requests")
        _same(perf.summarize(rows, target, thinking, seconds), level["summary"], "level summary")
        _same(perf.by_kind(rows, target, thinking), level["by_kind"], "conversation breakdown")
        _same(perf.unexpected_reuse(rows), level["unexpected_reuse"], "prompt reuse")
        # Older pilots predate both fields. A supplied null also carries information.
        if "shortened_prompts" in level:
            _same(perf.shortened_prompts(rows, request["workload"]), level["shortened_prompts"], "prompt length check")
        if "by_round" in level:
            _same(perf.by_round(rows, target, thinking), level["by_round"], "round breakdown")
        # Identical totals can still describe overlapping turns or a context
        # failure that would have stopped the run. Apply the comparison rules.
        endpoint_evidence.check_level(request, level, require_clocks=False, stopped_here=False)
        # summarize() leaves the drain unknown when every start or end is
        # missing. The independent client clock still bounds the run from below.
        client_elapsed += level["summary"]["seconds_to_drain"] or seconds
        timed_levels.append(_check_raw_clocks(level, metadata, request["reply"]["max_tokens"]))
        total += len(rows)
    if not total:
        raise lane.HarnessError("no requests to reconstruct")
    endpoint_compare._check_duration(report)
    if timed_levels != levels:
        endpoint_compare._check_duration({**report, "levels": timed_levels})
    if "wall_seconds" in report and client_elapsed > report["wall_seconds"] + perf.CLOCK_TOLERANCE_MS / 1000:
        raise lane.HarnessError("the recorded client time exceeds the run duration")
    return Reproduction("aiperf", total, len(levels), _COMMON + ("network reads before client packet parsing",))


def reproduce(folder: Path) -> Reproduction:
    """Check retained fields in one operator-selected private folder. Never searches other runs."""
    root = folder.resolve()
    report = lane._load(_local(root / "report.json"))
    if report["state"] != "complete" or report["evidence_tier"] != "managed_local_run" or report["publishable"] is not False:
        raise lane.HarnessError("expected a closed private pilot")
    if report["report_version"] == lane.REPORT_VERSION:
        return _benchmark(root, report)
    if report["report_version"] == perf.REPORT_VERSION:
        return _documents(root / "private", report)
    raise lane.HarnessError("unsupported historical report")
