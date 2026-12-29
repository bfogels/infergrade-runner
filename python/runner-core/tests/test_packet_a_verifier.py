"""The packaged reader of Packet A archives accepts only complete, consistent evidence.

Packet A was one bounded run on a two-GPU Linux machine. Its script is no longer in this repository, but its archive still
binds the frozen IFBench plan (`public-benchmark plan --packet-a`), so the reader ships. `write_packet` below seals reports
as the script did. Commit 36c9adb8 (tag preview-4090-20261222.1) has the script that made the bound archive.
"""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

from infergrade import packet_a_verifier as packet
from infergrade.packet_a_machine import unpack_server
from test_public_harness import FAKE_HARNESS, make_request

ROOT = Path(__file__).resolve().parents[3]

GPU = {"name": "NVIDIA GeForce RTX 4090", "memory.free": "24000"}
COMMIT, SERVER = "c" * 40, "5" * 64
perf, lane, evidence = packet.perf, packet.lane, packet.evidence


def shared(fields, version, accelerator, context, slots, **values):
    layers = 25 if accelerator == "cuda" else None
    seen = {"build": "b13368-7b923e60", "chat_template_sha256": "t", "context_tokens_per_slot": context, "slots": slots, "thinking_switch": True,
            "gpu_layers_offloaded": layers, "gpu_layers_total": layers}
    return {**dict.fromkeys(fields), "report_version": version, "state": "complete", "evidence_tier": "managed_local_run",
            "experimental": True, "publishable": False, "reported_server": seen, **values}


def card_section(name, accelerator):
    """What card_readings writes for a stage: the server on the stage's cards, or no nvidia-smi at all."""
    nothing = {"source": "nvidia-smi", "state": "not_measured", "because": "nvidia_smi_missing", "every_seconds": 1.0, "samples": 0, "samples_without_answer": 0, "cards": []}
    if accelerator != "cuda":
        return nothing
    used = {"gpu1": (1,), "split": (0, 1)}.get(name, (0,))
    return {**nothing, "state": "measured", "because": None, "samples": 9, "cards": [
        {"card": n, "name": GPU["name"], "memory_total_mib": 24564, "used_before_load_mib": 10, "used_after_load_mib": 1510 if n in used else 10, "used_peak_mib": 1520 if n in used else 10,
         "used_after_stop_mib": 10, "lowest_free_mib": 22500, "ours_after_load_mib": 1500 if n in used else 0, "ours_peak_mib": 1510 if n in used else 0, "not_ours_peak_mib": 10,
         "used_by_this_run": n in used, "memory_attributable": True, "activity_attributable": True, "not_attributable_because": [], "busy_percent": {"mean": 60.0, "peak": 99.0},
         "power_watts": {"mean": 200.0, "peak": 300.0}, "temperature_c": None, "by_minute": [], "samples": 9, "largest_gap_seconds": 1.2} for n in (0, 1)]}


def speed_result(name="gpu0", devices=None, added=None, accelerator="cuda", change=lambda report: None, **report):
    load, start = packet.check_load(accelerator, name), 10**18 + packet.STAGES.index(name) * 10**12
    reply = {"max_tokens": load["tokens"], "thinking": False}
    levels = []
    for i, level in enumerate(load["levels"]):
        base = start + i * 45 * 10**9
        rows = [{"request": n, "outcome": "answered", "first_answer_ms": 50.0 + n, "first_token_ms": 50.0 + n, "total_ms": 400.0, "tokens": load["tokens"],
                 "finish_reason": "length", "started_ns": base + (n // level) * 10**9, "ended_ns": base + (n // level) * 10**9 + 4 * 10**8} for n in range(load["requests"])]
        levels.append({"concurrency": level, "requests": rows, "summary": perf.summarize(rows, 2000, False, 40.0)})
    made = shared(packet.SPEED_FIELDS, perf.REPORT_VERSION, accelerator, 4096, max(load["levels"]), client_errors=[], engine="llama.cpp",
                  hardware={"system": "Linux", "architecture": "x86_64", "cpus": 32, "chip": "x", "gpus": ["NVIDIA GeForce RTX 4090, 595.71.05"] * 2 if accelerator == "cuda" else [],
                            "visible_gpus": {"gpu1": "1", "split": "0,1"}.get(name, "0") if accelerator == "cuda" else None}, sampler_confirmed_by_server_log=True,
                  workload_sha256=lane.load_panel("ifbench-30-v1")["rows_sha256"], wall_seconds=90.0, levels=levels, card_readings=card_section(name, accelerator),
                  client={"lock_sha256": lane.load_pins()["harnesses"]["aiperf"]["lock_sha256"]},
                  runner={"performance_sha256": lane._sha256_file(Path(perf.__file__)), "card_readings_sha256": lane._sha256_file(Path(packet.card_readings.__file__))},
                  request={"workload": "short-chat-30-v1", "load": {"concurrency": load["levels"], "requests_per_level": load["requests"]}, "first_answer_target_ms": 2000,
                           "reply": reply, "limits": {"wall_seconds": load["wall"], "request_timeout_seconds": 60},
                           "model": {"label": packet.MODEL["label"], "sha256": packet.MODEL["sha256"]}, "slots": max(load["levels"]),
                           "body": perf.request_body({"reply": reply}), "server": packet._asked_server(accelerator, SERVER, 4096)})
    default = {"gpu1": ({"CUDA0": 900.0}, {"0": 5, "1": 1500}), "split": ({"CUDA0": 450.0, "CUDA1": 450.0}, {"0": 900, "1": 900})}.get(
        name, ({"CUDA0": 900.0}, {"0": 1500, "1": 5}))
    made.update(report)
    change(made)
    return {"report": made, "devices": default[0] if devices is None else devices, "gpu_memory_added_mb": default[1] if added is None else added}


def panel_result(accelerator="cuda", regrade=None, change=lambda report: None, **report):
    pinned, limits, metrics = lane.load_panel("ifbench-30-v1"), packet.panel_limits(accelerator), lane.METRICS["ifbench"]
    identity = {"request_version": lane.REQUEST_VERSION, "protocol": "paired_v1", "sampler": None, "limits": limits, "panel_id": "ifbench-30-v1",
                "panel_sha256": lane._digest(pinned), "model": {"label": packet.MODEL["label"], "sha256": packet.MODEL["sha256"]}, "port": 5000,
                "generation": lane.generation_config({"protocol": "paired_v1", "limits": limits}),
                "server": dict(packet._asked_server(accelerator, SERVER, 8192), beside_binary_sha256=lane._digest([])),
                "harness": {"lock_sha256": lane.load_pins()["harnesses"]["evalscope"]["lock_sha256"]},
                "runner": {"lane_sha256": lane._digest([lane._sha256_file(Path(m.__file__)) for m in (lane, lane.inspect_log)])}}
    identity.update(report.pop("identity", {}))
    items = [dict(lane._item(item, "reply", "stop", 100, 60, 1.5, None, dict.fromkeys(metrics, float(n < 12)), metrics, 10**6)) for n, item in enumerate(pinned["item_ids"])]
    made = shared(packet.PANEL_FIELDS, lane.REPORT_VERSION, accelerator, 8192, 1, identity=identity, identity_sha256=lane._digest(identity), items=items,
                  attempts=[{"outcome": "finished", "wall_seconds": 60.0,
                             "server_logged": {"generations": len(items), "output_tokens": sum(item["output_tokens"] for item in items)}}],
                  summary=lane.summarize(items, metrics),
                  observed=evidence.observed(items, metrics, (), limits["output_tokens_per_item"]))
    made["thinking"] = {"requested": "off", "verdict": lane.reasoning_verdict(made["reported_server"], made["summary"])}
    made.update(report)
    change(made)
    again = panel_regrade(made)
    return dict(speed_result(accelerator=accelerator), report=made, regrade=dict(again, **(regrade or {})))


def panel_regrade(report):
    return {"rescore_version": lane.RESCORE_VERSION, "model_server_used": False, "report_sha256": lane._digest(report),
            "identity_sha256": report["identity_sha256"], "items": len(report["items"]), "harness_regrade_identical": True,
            "authors_scorer_commit": lane.load_pins()["scorers"]["ifbench"]["commit"], "authors_scorer_identical": True,
            "metrics": {name: {"run": score["passed"], "authors_scorer": score["passed"], "harness_regrade_mismatches": [], "authors_scorer_mismatches": []}
                        for name, score in report["summary"]["scores"].items()}}


def change_second_gpu(report):
    # Keep the report internally consistent when the card sampler is present.
    report["hardware"]["gpus"][1] = "other GPU, 595.71.05"
    if "card_readings" in report:
        report["card_readings"]["cards"][1]["name"] = "other GPU"


def good_results(accelerator="cuda"):
    return {"inventory": {"accelerator": accelerator, "gpus": [GPU, GPU] if accelerator == "cuda" else []},
            "assets": {"model_sha256": packet.MODEL["sha256"], "runtime_id": packet.RUNTIMES[accelerator], "server_sha256": SERVER},
            "panel": panel_result(accelerator), **{name: speed_result(name, accelerator=accelerator) for name in ("gpu0", "gpu1", "split", "speed")}}


def seen(accelerator, context):
    """What a server says of itself."""
    layers = 42 if accelerator == "cuda" else None
    return {"build": "b13368-7b923e60", "chat_template_sha256": "t", "context_tokens_per_slot": context, "slots": 1, "thinking_switch": True,
            "served_model_sha256": "m", "gpu_layers_offloaded": layers, "gpu_layers_total": layers}


def speed_request(found, accelerator, levels, requests, tokens, wall):
    """A speed stage of the packet, as a request to the lane."""
    return {"request_version": perf.REQUEST_VERSION, "workload": "short-chat-30-v1", "first_answer_target_ms": 2000,
            "model": {"label": packet.MODEL["label"], "path": found["model"], "sha256": packet.MODEL["sha256"]},
            "server": packet.server_request(found, accelerator, 4096), "load": {"concurrency": levels, "requests_per_level": requests},
            "reply": {"max_tokens": tokens, "thinking": False}, "limits": {"wall_seconds": wall, "request_timeout_seconds": 60}}


def write_archive(output):
    """Seal the files that are there now, whatever they say."""
    files = {name: (output / name).read_bytes() for name in packet.ARCHIVED if (output / name).is_file()}
    files["SHA256SUMS"] = "".join("%s  %s\n" % (hashlib.sha256(data).hexdigest(), name) for name, data in sorted(files.items())).encode()
    target = output / "packet-a.tar.gz"
    with tarfile.open(target, "w:gz") as bundle:
        for name, data in sorted(files.items()):
            info = tarfile.TarInfo("packet-a/" + name)
            info.size = len(data)
            bundle.addfile(info, io.BytesIO(data))
    return target


def write_packet(output, results, accelerator="cuda", commit=COMMIT, stop_at=None):
    """A whole packet from finished stage results. Its verdict comes from the reader's own rules, as the script's did."""
    output.mkdir(parents=True, exist_ok=True)
    done = {"packet_version": packet.PACKET_VERSION, "accelerator": accelerator, "rehearsal": accelerator != "cuda", "commit": commit,
            "limits": packet.LIMITS, "files_ready": True, "stages": {}, "running": None, "active_seconds": 0.0, "passed": False,
            "failed_stage": None, "problem": None, "asset_bytes": 0, "server_libraries_sha256": lane._libraries_digest(output / "server")}
    for name in packet.STAGES:
        result, seconds = results[name], 0.0
        problem = "failure forced for a test" if name == stop_at else packet.stage_problem(name, result, accelerator, SERVER)
        if name in packet.ACTIVE and name != stop_at:
            seconds = 60.0 if name == "panel" else 90.0
            (output / name).mkdir(exist_ok=True)
            for key, filename in (("report", "report.json"), ("regrade", "rescore.json")):
                if key in result:
                    (output / name / filename).write_text(json.dumps(result[key]))
        done["active_seconds"] += seconds
        done["stages"][name] = {"seconds": seconds, "problem": problem, "result": {} if name == stop_at else result}
        if not problem and accelerator == "cuda":
            problem = done["stages"][name]["problem"] = packet._gpu_problem(done["stages"])
        if problem:
            done.update(failed_stage=name, problem=problem)
            break
    else:
        done["problem"] = packet._time_problem(done)
        done["passed"] = done["problem"] is None
    (output / "packet.json").write_text(json.dumps(done))
    write_archive(output)
    return done


@unittest.skipIf(os.name == "nt", "Linux packet, tested on POSIX")
class PacketTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.out = Path(temporary.name) / "packet"

    def run_packet(self, results, accelerator="cuda", **options):
        return write_packet(self.out, results, accelerator, **options)

    def test_each_speed_report_must_agree_with_inventory_even_when_resealed(self):
        self.assertTrue(self.run_packet(good_results())["passed"])
        summary = self.out / "packet.json"
        original = summary.read_bytes()
        for name in ("gpu0", "gpu1", "split", "speed", "inventory"):
            with self.subTest(name=name):
                state = json.loads(original)
                result = state["stages"][name]["result"]
                if name == "inventory":
                    result["gpus"][1]["name"] = "other GPU"
                else:
                    report = result["report"]
                    change_second_gpu(report)
                    (self.out / name / "report.json").write_text(json.dumps(report))
                summary.write_text(json.dumps(state))
                archive = write_archive(self.out)
                if name != "inventory":
                    saved = json.loads(original)["stages"][name]["result"]["report"]
                    (self.out / name / "report.json").write_text(json.dumps(saved))
                with self.assertRaisesRegex(packet.PacketError, "GPUs in"):
                    packet.verify(archive)
        summary.write_bytes(original)
        self.assertTrue(packet.verify(write_archive(self.out))["passed"])

    def test_a_good_packet_passes_and_verifies_offline(self):
        self.assertTrue(self.run_packet(good_results())["passed"])
        archive = self.out / "packet-a.tar.gz"
        self.assertEqual(packet.verify(archive, COMMIT), {"digests_match": True, "commit": COMMIT, "accelerator": "cuda", "passed": True,
                                                          "consistent_with_two_gpu_cuda": True, "problems": {}})
        with self.assertRaisesRegex(packet.PacketError, "expected commit"):
            packet.verify(archive, "d" * 40)

    def test_a_cpu_rehearsal_never_counts_as_cuda_evidence(self):
        self.assertTrue(self.run_packet(good_results("cpu"), "cpu")["rehearsal"])
        outcome = packet.verify(self.out / "packet-a.tar.gz")
        self.assertEqual((outcome["passed"], outcome["consistent_with_two_gpu_cuda"]), (True, False))

    def test_panel_limits_remain_whole_numbers_even_with_fresh_digests(self):
        for accelerator in ("cpu", "cuda"):
            valid = panel_result(accelerator)
            self.assertIsNone(packet.stage_problem("panel", valid, accelerator, SERVER))
            for key in lane.LIMITS:
                with self.subTest(accelerator=accelerator, key=key):
                    result = panel_result(accelerator)
                    report = result["report"]
                    limits = report["identity"]["limits"]
                    limits[key] = float(limits[key])
                    report["identity_sha256"] = lane._digest(report["identity"])
                    result["regrade"] = panel_regrade(report)
                    self.assertIn("limits", packet.stage_problem("panel", result, accelerator, SERVER) or "")

    def test_panel_requires_an_offline_regrade_bound_to_this_report(self):
        for key, value in (("authors_scorer_commit", "0" * 40), ("report_sha256", "0" * 64), ("rescore_version", "other"),
                           ("model_server_used", True), ("authors_scorer_identical", "false"), ("evidence_class", "replayed")):
            with self.subTest(key=key):
                self.assertIn("regrade", packet.stage_problem("panel", panel_result(regrade={key: value}), "cuda", SERVER) or "")
        result = panel_result()
        result["regrade"]["metrics"]["prompt_level_strict"]["authors_scorer_mismatches"] = [1]
        self.assertIn("regrade", packet.stage_problem("panel", result, "cuda", SERVER) or "")
        cached = panel_result(change=lambda r: r["items"][0].update(cached=True))
        self.assertIn("regrade", packet.stage_problem("panel", cached, "cuda", SERVER) or "")

    def test_reported_counts_must_be_integers_even_when_numerically_equal(self):
        for accelerator in ("cpu", "cuda"):
            for field, value in (("context_tokens_per_slot", 8192.0), ("slots", 1.0), ("slots", True)):
                with self.subTest(accelerator=accelerator, field=field, value=value):
                    result = panel_result(accelerator, change=lambda r: r["reported_server"].update({field: value}))
                    self.assertIn("own report", packet.stage_problem("panel", result, accelerator, SERVER) or "accepted")

        for total, offloaded in ((True, True), (1, True), (True, 1), (0, 0), (-1, -1), ("0", "0"),
                                 (2.5, 2.5), (25, 25.0), (25.0, 25), (None, None)):
            with self.subTest(total=total, offloaded=offloaded):
                result = speed_result()
                result["report"]["reported_server"].update(gpu_layers_total=total, gpu_layers_offloaded=offloaded)
                self.assertIn("every layer", packet.stage_problem("gpu0", result, "cuda", SERVER) or "accepted")

    def test_speed_requires_the_pinned_json_types_and_explicit_sampler_confirmation(self):
        for accelerator in ("cpu", "cuda"):
            def problem(change):
                result = speed_result("speed", accelerator=accelerator, change=change)
                return packet.stage_problem("speed", result, accelerator, SERVER)

            self.assertIsNone(problem(lambda report: None))
            for value in ("false", 1, 1.0):
                with self.subTest(accelerator=accelerator, sampler=value):
                    self.assertIn("sampler", problem(lambda report: report.update(sampler_confirmed_by_server_log=value)) or "accepted")
            for path, convert in ((("server", "context_tokens"), float), (("server", "gpu_layers"), float),
                                  (("reply", "thinking"), int), (("body", "chat_template_kwargs", "enable_thinking"), int),
                                  (("load", "requests_per_level"), float), (("body", "max_tokens"), float), (("slots",), float)):
                def change(report):
                    field = report["request"]
                    for key in path[:-1]:
                        field = field[key]
                    field[path[-1]] = convert(field[path[-1]])

                with self.subTest(accelerator=accelerator, path=path):
                    self.assertIn("not the run", problem(change) or "accepted")
            self.assertIn("load level", problem(lambda r: r["levels"][0].update(concurrency=True)) or "accepted")
            self.assertIn("not every request", problem(lambda r: r["levels"][0]["requests"][0].update(request=False)) or "accepted")

    def test_cpu_rehearsals_allow_absent_layer_counts_but_no_gpu_offload(self):
        def check(total, offloaded):
            result = speed_result("speed", accelerator="cpu")
            result["report"]["reported_server"].update(gpu_layers_total=total, gpu_layers_offloaded=offloaded)
            return packet.stage_problem("speed", result, "cpu", SERVER)

        for pair in ((None, None), (0, 0), (25, 0)):
            self.assertIsNone(check(*pair), pair)
        for pair in ((1, 2), (1, 1), (25, 1), (True, 0), (25, False), ("0", 0),
                     (25, 0.0), (25.0, 0), (-1, 0), (25, -1), (None, 0), (25, None)):
            with self.subTest(pair=pair):
                self.assertIn("CPU", check(*pair) or "accepted")

    def test_each_weak_result_is_refused(self):
        def edit(*path, to):
            def change(report):
                for key in path[:-1]:
                    report = report[key]
                report[path[-1]] = to
            return change

        def speed(*path, to):
            return speed_result("speed", change=edit(*path, to=to))

        def asked(*path, to):
            return panel_result(change=edit(*path, to=to))

        metrics, row = lane.METRICS["ifbench"], ("levels", 1, "requests", 3)
        for name, result, message in (
                ("gpu0", speed_result(devices={"CPU": 900.0}), "no GPU"), ("gpu0", speed_result(added={"0": 5, "1": 5}), "memory use on GPU 0"),
                ("gpu1", speed_result(), "memory use on GPU 1"), ("split", speed_result(), "expected"),
                ("split", speed_result("split", added={"0": 900, "1": 5}), "memory use on GPU 1"),
                ("speed", speed(*row, "outcome", to="failed"), "not every request"), ("speed", speed_result("gpu0"), "not the run"),
                ("speed", speed_result("speed", levels=[]), "load level is missing"), ("gpu0", speed_result(report_version="older"), "not the run"),
                ("gpu0", speed_result(simulated=True), "expected fields"), ("gpu0", speed_result(workload_sha256="x"), "workload or the sampler"),
                ("gpu0", speed_result(sampler_confirmed_by_server_log=False), "workload or the sampler"),
                ("speed", speed_result("speed", state="incomplete", stopped_by="x", client_errors=["ProxyError"]), "(x); client errors: ProxyError"),
                ("speed", speed_result("speed", evidence_tier="community_observation"), "not managed"),
                ("speed", speed_result("speed", stopped_by="interrupted"), "completion"),
                ("gpu0", speed_result(client_errors=["ProxyError"]), "completion"),
                ("gpu0", speed_result(publishable=True), "private"),
                ("gpu0", speed_result(experimental=False), "private"),
                ("speed", speed("runner", "managed_vllm_sha256", to=None), "another engine"),
                ("speed", speed("reported_server", "engine", to="vllm"), "own report"),
                ("panel", asked("reported_server", "engine", to=None), "own report"),
                ("panel", panel_result(experimental=False), "private"),
                ("speed", speed("client", to=None), "another version"), ("speed", speed("runner", "performance_sha256", to="x"), "another version"),
                ("speed", speed("reported_server", to=None), "own report"), ("speed", speed("reported_server", "slots", to=1), "own report"),
                ("speed", speed("reported_server", "gpu_layers_offloaded", to=24), "every layer"),
                ("gpu0", speed_result(engine="vllm"), "another engine"), ("gpu0", speed_result(engine_image=None), "expected fields"), ("speed", speed("hardware", to=None), "hardware is not described"),
                ("speed", speed("hardware", "host", to="alice"), "hardware is not described"), ("speed", speed("hardware", "system", to="Darwin"), "hardware is not described"),
                ("speed", speed("hardware", "cpus", to=None), "hardware is not described"), ("speed", speed("hardware", "gpus", to=["one"]), "cards of this stage"),
                ("gpu1", speed_result("gpu1", change=edit("hardware", "visible_gpus", to="0")), "cards of this stage"), ("speed", speed("hardware", "visible_gpus", to=None), "cards of this stage"),
                ("gpu1", speed_result("gpu1", card_readings=card_section("gpu0", "cuda")), "on cards [0], expected [1]"), ("split", speed_result("split", card_readings=card_section("gpu0", "cuda")), "expected [0, 1]"),
                ("speed", speed("card_readings", "cards", 0, "uuid", to="GPU-aaaa"), "card readings do not have the expected fields"), ("speed", speed("card_readings", "cards", 0, "used_peak_mib", to=10), "contradict each other"),
                ("speed", speed_result("speed", card_readings=card_section("speed", "cpu")), "do not cover"), ("speed", speed("runner", "card_readings_sha256", to="0"), "another version"),
                ("speed", speed_result("speed", change=lambda made: made["card_readings"]["cards"].__setitem__(1, packet.card_readings.unreadable_entry(1, None, 2.0))), "do not cover"),
                ("speed", speed(*row, "tokens", to=None), "no valid measurements"), ("speed", speed(*row, "tokens", to=999), "no valid measurements"),
                ("speed", speed(*row, "first_answer_ms", to=1.0), "no valid measurements"), ("speed", speed("wall_seconds", to=None), "does not match its requests"),
                ("speed", speed("levels", 0, "summary", "failed", to=5), "does not match its requests"),
                ("speed", speed("levels", 0, "summary", "first_answer_ms", to={"p50": 1.0, "p95": 1.0}), "does not match its requests"),
                ("panel", panel_result(items=[]), "not fully answered"), ("panel", panel_result(items=panel_result()["report"]["items"][:29]), "not fully answered"),
                ("panel", panel_result(items=panel_result()["report"]["items"][::-1]), "not fully answered"), ("panel", panel_result(simulated=True), "expected fields"),
                ("panel", panel_result(identity={"protocol": "reference_v1"}), "not the run"), ("panel", panel_result(identity={"protocol": "default_v1"}), "not the run"),
                ("panel", panel_result(identity={"generation": {"temperature": 1.0}}), "not the run"),
                ("panel", panel_result(identity_sha256="x"), "not the run"), ("panel", panel_result(identity={"runner": {"lane_sha256": "x"}}), "another version"),
                ("panel", panel_result("cpu"), "not the run"), ("panel", asked("reported_server", "build", to="b1-x"), "own report"),
                ("speed", speed(*row, "finish_reason", to="error"), "no valid measurements"), ("panel", asked("items", 2, "finish_reason", to="error"), "no valid measurements"),
                ("panel", asked("items", 2, "output_tokens", to=0), "no valid measurements"),
                ("panel", asked("summary", "graded", to=0), "does not match its items"), ("panel", asked("items", 2, "output_tokens", to=10**6), "no valid measurements"), ("panel", asked("items", 2, "scores", metrics[0], to=0.0), "does not match its items"),
                ("panel", asked("summary", "output_tokens", to=1), "does not match its items"), ("panel", asked("thinking", "verdict", to="unknown"), "does not match its items"),
                ("panel", asked("attempts", 0, "outcome", to="killed"), "did not finish"), ("panel", dict(panel_result(), regrade=None), "regrade is missing"),
                ("panel", panel_result(publishable=None), "regrade is missing or disagrees"),
                ("panel", panel_result(regrade={"compare_version": None}), "regrade is missing or disagrees"),
                ("panel", panel_result(regrade={"authors_scorer_identical": False}), "regrade is missing or disagrees"),
                ("panel", panel_result(regrade={"metrics": dict.fromkeys(metrics, {"run": 12, "authors_scorer": 11})}), "regrade is missing or disagrees"),
                ("panel", panel_result(regrade={"identity_sha256": "x"}), "regrade is missing or disagrees"),
                ("assets", {"model_sha256": "other", "runtime_id": "x"}, "other files"),
                ("inventory", {"accelerator": "cuda", "gpus": [GPU]}, "does not match")):
            with self.subTest(name=name, message=message):
                self.assertIn(message, packet.stage_problem(name, result, "cuda", SERVER) or "accepted")
        for name, result in good_results().items():
            self.assertIsNone(packet.stage_problem(name, result, "cuda", SERVER))
            if name in packet.ACTIVE:
                self.assertIn("not the run", packet.stage_problem(name, result, "cuda", "6" * 64))
        self.assertIsNone(packet.stage_problem("speed", speed("reported_server", "engine", to="llama.cpp"), "cuda", SERVER))

    def _changed_speed(self, **change):
        result = speed_result("speed")
        level = result["report"]["levels"][0]
        level["requests"][0].update(change)
        level["summary"] = perf.summarize(level["requests"], 2000, False, level["summary"]["seconds_to_drain"])
        return result

    def test_each_load_must_be_reached_in_its_own_time_window(self):
        for case in ("control", "serial", "excess", "overlap", "gap", "drains", "over_limit"):
            result = speed_result("speed")
            report = result["report"]
            for i, level in enumerate(report["levels"]):
                concurrency = {"serial": 1, "excess": 6}.get(case, level["concurrency"])
                offset = {"overlap": 0, "gap": 100}.get(case, 45)
                for n, row in enumerate(level["requests"]):
                    start = 10**18 + (offset * i + n // concurrency) * 10**9
                    row.update(started_ns=start, ended_ns=start + 400_000_000)
                level["summary"] = perf.summarize(level["requests"], 2000, False, 40.0)
            report["wall_seconds"] = {"drains": 70.0, "over_limit": 600.0}.get(case, 90.0)
            with self.subTest(case=case):
                problem = packet.stage_problem("speed", result, "cuda", SERVER)
                self.assertEqual(problem is None, case == "control", problem)

    def test_clock_tolerance_does_not_accumulate_across_events(self):
        for change, valid in (({"first_token_ms": 405, "first_answer_ms": 405, "total_ms": 405}, True),
                              ({"first_token_ms": 355, "first_answer_ms": 350, "total_ms": 350}, True),
                              ({"first_token_ms": 406, "first_answer_ms": 402}, False),
                              ({"first_token_ms": 355.1, "first_answer_ms": 353, "total_ms": 350}, False),
                              ({"total_ms": 405, "first_answer_ms": 408}, False)):
            with self.subTest(change=change):
                problem = packet.stage_problem("speed", self._changed_speed(**change), "cuda", SERVER)
                self.assertEqual(problem is None, valid, problem)

    def test_supplied_usage_and_thinking_must_agree_with_a_real_reply(self):
        for change in ({"thinking_tokens": None, "prompt_tokens": None, "reused_prompt_tokens": None},
                       {"separate_thinking": True, "inline_thinking": False, "thinking_tokens": 1,
                        "prompt_tokens": 5, "reused_prompt_tokens": 0}):
            self.assertIsNone(packet.stage_problem("speed", self._changed_speed(**change), "cuda", SERVER))
        for change in ({"inline_thinking": []}, {"separate_thinking": "false"}, {"thinking_tokens": -1},
                       {"thinking_tokens": False}, {"prompt_tokens": 0}, {"prompt_tokens": True}, {"prompt_tokens": 2.0},
                       {"reused_prompt_tokens": -1}, {"reused_prompt_tokens": 2, "prompt_tokens": 1}):
            with self.subTest(change=change):
                self.assertIn("no valid measurements", packet.stage_problem("speed", self._changed_speed(**change), "cuda", SERVER) or "")

    def test_answered_requests_cannot_also_have_failed_for_context(self):
        for flag in (False, True, 0, "false", None):
            with self.subTest(flag=flag):
                result = self._changed_speed(context_too_small=flag)
                problem = packet.stage_problem("speed", result, "cuda", SERVER)
                self.assertEqual(problem is None, flag is False, problem)

        # The same inconsistency must invalidate a previously accepted archive.
        results = good_results()
        results["gpu0"]["report"]["levels"][-1]["requests"][-1]["context_too_small"] = True
        with mock.patch("infergrade.packet_a_verifier._speed_problem", return_value=None):
            self.assertTrue(self.run_packet(results)["passed"])
        with self.assertRaisesRegex(packet.PacketError, "verdict"):
            packet.verify(self.out / "packet-a.tar.gz", COMMIT)

    def test_thinking_usage_is_part_of_completion_usage(self):
        for count in (None, 0, 1, 2, 3):
            with self.subTest(count=count):
                result = self._changed_speed(tokens=2, finish_reason="stop", thinking_tokens=count)
                problem = packet.stage_problem("speed", result, "cuda", SERVER)
                self.assertEqual(problem is None, count != 3, problem)

    def test_complete_speed_accepts_only_null_or_empty_error_lists(self):
        for errors in (None, [], False, 0, "", {}, ["TimeoutError"]):
            with self.subTest(errors=errors):
                problem = packet.stage_problem("gpu0", speed_result(client_errors=errors), "cuda", SERVER)
                self.assertEqual(problem is None, errors in (None, []), problem)

    def test_latency_cannot_exceed_the_request_span_beyond_clock_tolerance(self):
        start = speed_result("speed")["report"]["levels"][0]["requests"][0]["started_ns"]
        for change, valid in (({"total_ms": 350.0}, True), ({"total_ms": 405.0}, True),
                              ({"total_ms": 405.001}, False), ({"total_ms": 30000.0}, False),
                              ({"ended_ns": start + 1}, False), ({"started_ns": True}, False),
                              ({"started_ns": float(start)}, False), ({"ended_ns": float(start + 400_000_000)}, False)):
            with self.subTest(change=change):
                problem = packet.stage_problem("speed", self._changed_speed(**change), "cuda", SERVER)
                if valid:
                    self.assertIsNone(problem)
                else:
                    self.assertIn("no valid measurements", problem or "")

    def test_answered_requests_cannot_be_early_cutoffs_even_with_rebuilt_totals(self):
        for change in ({}, {"finish_reason": "stop", "tokens": 1}):
            self.assertIsNone(packet.stage_problem("speed", self._changed_speed(**change), "cuda", SERVER))
        for change in ({"tokens": 1}, {"tokens": 1.5, "finish_reason": "stop"}, {"tokens": True}, {"cut_off_early": True}):
            with self.subTest(change=change):
                self.assertIn("no valid measurements", packet.stage_problem("speed", self._changed_speed(**change), "cuda", SERVER) or "")

        # A prior writer could accept an early length ending as a fast success.
        results = {**good_results(), "speed": self._changed_speed(tokens=1)}
        with mock.patch("infergrade.packet_a_verifier._speed_problem", return_value=None):
            self.assertTrue(self.run_packet(results)["passed"])
        with self.assertRaisesRegex(packet.PacketError, "verdict"):
            packet.verify(self.out / "packet-a.tar.gz", COMMIT)

    def test_a_forced_failure_keeps_the_partial_evidence(self):
        outcome = self.run_packet(good_results(), stop_at="panel")
        self.assertEqual((outcome["passed"], outcome["failed_stage"], list(outcome["stages"])),
                         (False, "panel", ["inventory", "assets", "gpu0", "gpu1", "split", "panel"]))
        checked = packet.verify(self.out / "packet-a.tar.gz")
        self.assertEqual((checked["passed"], checked["problems"]["panel"], checked["problems"]["speed"]),
                         (False, "failure forced for a test", "did not run"))

    def test_resealed_stage_times_must_cover_measured_work(self):
        packet_path = self.out / "packet.json"
        self.run_packet(good_results())
        original = packet_path.read_text()

        def verify(change):
            saved = json.loads(original)
            change(saved)
            packet_path.write_text(json.dumps(saved))
            return packet.verify(write_archive(self.out), COMMIT)

        for value in (0, 1, -100, True, float("inf"), float("nan")):
            def shrink(saved):
                for name in packet.ACTIVE:
                    saved["stages"][name]["seconds"] = value
                saved["active_seconds"] = value * len(packet.ACTIVE)

            with self.subTest(seconds=value), self.assertRaisesRegex(packet.PacketError, "verdict"):
                verify(shrink)
        for name in packet.ACTIVE:
            with self.subTest(stage=name), self.assertRaisesRegex(packet.PacketError, "verdict"):
                verify(lambda saved: saved["stages"][name].update(seconds=1.0))
        with self.assertRaisesRegex(packet.PacketError, "verdict"):
            verify(lambda saved: saved.update(active_seconds=saved["active_seconds"] - 0.1))

    def test_panel_libraries_must_agree_with_the_packet(self):
        passed = self.run_packet(good_results())
        self.assertTrue(passed["passed"])
        checkpoint = self.out / "packet.json"
        for digest in ("8" * 64, None, "?", False):
            with self.subTest(digest=digest):
                checkpoint.write_text(json.dumps(dict(passed, server_libraries_sha256=digest)))
                with self.assertRaisesRegex(packet.PacketError, "librar"):
                    packet.verify(write_archive(self.out))
        del passed["server_libraries_sha256"]
        checkpoint.write_text(json.dumps(passed))
        self.assertTrue(packet.verify(write_archive(self.out))["passed"])

    def test_verification_rejects_wrong_flag_types_and_malformed_packet_data(self):
        done = self.run_packet(good_results())
        for data in (json.dumps({**done, "passed": 1}), json.dumps({**done, "rehearsal": 0}),
                     json.dumps({**done, "failed_stage": "speed"}), "[]", "{", "{}"):
            with self.subTest(data=data[:30]):
                (self.out / "packet.json").write_text(data)
                with self.assertRaises(packet.PacketError):
                    packet.verify(write_archive(self.out))
        with self.assertRaises(packet.PacketError):
            packet.verify(self.edited(lambda files: files.update({"packet-a/SHA256SUMS": b"bad row"})))

    def test_a_report_the_lane_really_wrote_meets_the_contract(self):
        """Not a fixture made from the field list: only the lane's own code can show that the two have drifted apart (WD-032)."""
        pinned, work = lane.load_panel("ifbench-30-v1"), self.out
        work.mkdir()
        python, request = work / "home/venv/bin/python", make_request(work, build="b13368-7b923e60")
        python.parent.mkdir(parents=True)
        python.write_text(FAKE_HARNESS % sys.executable)
        python.chmod(0o755)
        model, server = request["model"], request["server"]
        ready = {"name": "evalscope", "lock_sha256": lane.load_pins()["harnesses"]["evalscope"]["lock_sha256"]}

        def authors(_home, private, *_args):  # the stand-in harness comes without the authors' script
            rows = [json.loads(line) for line in (private / "harness/reviews" / packet.MODEL["label"] / "ifbench_default.jsonl").read_text().splitlines()]
            return {metric: [row["sample_score"]["score"]["value"][metric] for row in rows] for metric in lane.METRICS["ifbench"]}

        with contextlib.ExitStack() as stack, contextlib.redirect_stdout(io.StringIO()):
            for patch in (mock.patch.dict(packet.MODEL, sha256=model["sha256"]), mock.patch.dict(os.environ, INFERGRADE_HARNESS_CACHE_DIR=str(work / "cache")),
                          mock.patch.object(lane, "harness_home", return_value=work / "home"), mock.patch.object(lane, "verify_prepared", return_value=ready),
                          mock.patch.object(lane, "read_rows", return_value=[{"key": item, "prompt": "ask %s" % item} for item in pinned["item_ids"]]),
                          mock.patch.object(lane, "readiness_problem", return_value=None), mock.patch.object(lane, "competing_benchmark", return_value=False),
                          mock.patch.object(lane, "_authors_grades", side_effect=authors)):
                stack.enter_context(patch)
            found = {"server": server["binary"], "server_sha256": server["binary_sha256"], "model": model["path"]}
            asked = {"request_version": lane.REQUEST_VERSION, "panel": "ifbench-30-v1", "protocol": "paired_v1",
                     "model": {"label": packet.MODEL["label"], "path": model["path"], "sha256": model["sha256"]},
                     "server": packet.server_request(found, "cpu", 8192), "limits": packet.panel_limits("cpu")}
            report = lane.run(asked, work / "panel", work / "cache")
            result = {"report": report, "regrade": lane.rescore(work / "panel", work / "cache")}

            def judged(**change):
                return packet.stage_problem("panel", {**result, "report": {**result["report"], **change}}, "cpu", server["binary_sha256"])

            self.assertIsNone(judged())
            saved = json.loads((work / "panel/report.json").read_text())
            self.assertEqual((set(saved), saved), (packet.PANEL_FIELDS, result["report"]))
            self.assertIsNone(packet.stage_problem("panel", {**result, "report": saved}, "cpu", server["binary_sha256"]), "as read back from an archive")
            observed = saved["observed"]
            for label, change, message in (("a new field", {"extra": 1}, "expected fields"), ("no lengths and times", {"observed": None}, "another Runner version"),
                                           ("another version", {"observed": {**observed, "observed_version": "v9"}}, "another Runner version"),
                                           ("faster than it was", {"observed": {**observed, "seconds": {**observed["seconds"], "median": 0.01}}}, "do not match its items"),
                                           ("more finished replies", {"observed": {**observed, "finished": 31}}, "do not match its items")):
                with self.subTest(label):
                    self.assertIn(message, judged(**change))
            result["report"].pop("observed")
            self.assertIn("expected fields", judged(), "a report from before this field was added")

    def edited(self, change):
        files = {}
        with tarfile.open(self.out / "packet-a.tar.gz") as bundle:
            for member in bundle.getmembers():
                files[member.name] = bundle.extractfile(member).read()
        change(files)
        target = self.out / "edited.tar.gz"
        with tarfile.open(target, "w:gz") as bundle:
            for name, data in files.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                bundle.addfile(info, io.BytesIO(data))
        return target

    def test_edited_archives_are_refused(self):
        self.run_packet(good_results(), stop_at="speed")

        def claim_success(files, resum):
            data = json.loads(files["packet-a/packet.json"])
            data["passed"] = True
            files["packet-a/packet.json"] = json.dumps(data).encode()
            if resum:
                write_sums(files)

        def write_sums(files):
            digests = {name[9:]: packet.hashlib.sha256(body).hexdigest() for name, body in files.items() if not name.endswith("SHA256SUMS")}
            files["packet-a/SHA256SUMS"] = "".join("%s  %s\n" % (digest, name) for name, digest in digests.items()).encode()

        def drop_regrade(files):
            del files["packet-a/panel/rescore.json"]
            write_sums(files)

        for change, message in ((drop_regrade, "regrade differs"),
                                (lambda files: claim_success(files, False), "does not match its digests"),
                                (lambda files: claim_success(files, True), "does not follow"),
                                (lambda files: files.update({"packet-a/../x": b""}), "unexpected entry"),
                                (lambda files: files.update({"packet-a/notes.txt": b""}), "unexpected entry")):
            with self.subTest(message), self.assertRaisesRegex(packet.PacketError, message):
                packet.verify(self.edited(change))

    def test_a_damaged_archive_is_an_error_not_a_crash(self):
        self.run_packet(good_results())
        whole = (self.out / "packet-a.tar.gz").read_bytes()
        for broken in (whole[:len(whole) // 2], b"not an archive", b""):
            (self.out / "broken.tar.gz").write_bytes(broken)
            with self.assertRaisesRegex(packet.PacketError, "damaged"):
                packet.verify(self.out / "broken.tar.gz")

    def test_the_runtime_archive_cannot_write_outside_its_folder(self):
        for name, link in (("../evil", None), ("lib/a.so", "../../evil"), ("lib/b.so", "/etc/passwd")):
            path = self.out.parent / "r.tar.gz"
            with tarfile.open(path, "w:gz") as bundle:
                info = tarfile.TarInfo(name)
                if link:
                    info.type, info.linkname = tarfile.SYMTYPE, link
                bundle.addfile(info, None if link else io.BytesIO(b""))
            with self.subTest(name), self.assertRaisesRegex(packet.PacketError, "unsafe"):
                unpack_server(path, self.out.parent / "unpacked")

    def test_pins_match_the_managed_runtime_manifest(self):
        releases = {entry["runtime_id"]: entry for entry in json.loads((ROOT / "runtime/llama_cpp_native_releases.json").read_text())["runtimes"]}
        for runtime_id in packet.RUNTIMES.values():
            self.assertLess(releases[runtime_id]["archive"]["size_bytes"] + packet.MODEL["size_bytes"], packet.LIMITS["download_bytes"])
        self.assertRegex(packet.MODEL["url"], r"/resolve/[0-9a-f]{40}/")


if __name__ == "__main__":
    unittest.main()
