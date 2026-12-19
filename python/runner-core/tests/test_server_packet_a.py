"""Acceptance rules and the archive of server packet A. No download, GPU or model."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("server_packet_a", ROOT / "scripts/server_packet_a.py")
packet = importlib.util.module_from_spec(SPEC)
with mock.patch.object(sys, "path", list(sys.path)):
    SPEC.loader.exec_module(packet)

GPU = {"name": "NVIDIA GeForce RTX 4090", "memory.free": "24000"}
COMMIT, SERVER = "c" * 40, "5" * 64
perf, lane = packet.perf, packet.lane


def shared(fields, version, **values):
    return {**dict.fromkeys(fields), "report_version": version, "state": "complete", "evidence_tier": "managed_local_run", **values}


def speed_result(name="gpu0", devices=None, added=None, accelerator="cuda", answered=None, **report):
    load = packet.check_load(accelerator, name)
    rows = [{"request": n, "outcome": "answered" if answered is None or n < answered else "failed"} for n in range(load["requests"])]
    made = shared(packet.SPEED_FIELDS, perf.REPORT_VERSION, client_errors=[], sampler_confirmed_by_server_log=True,
                  workload_sha256=lane.load_panel("ifbench-30-v1")["rows_sha256"],
                  request={"workload": "short-chat-30-v1", "load": {"concurrency": load["levels"], "requests_per_level": load["requests"]},
                           "reply": {"max_tokens": load["tokens"], "thinking": False}, "limits": {"wall_seconds": load["wall"], "request_timeout_seconds": 60},
                           "model": {"label": packet.MODEL["label"], "sha256": packet.MODEL["sha256"]}, "slots": max(load["levels"]),
                           "body": perf.request_body({"reply": {"max_tokens": load["tokens"], "thinking": False}}),
                           "server": packet._asked_server(accelerator, SERVER, 4096)},
                  levels=[{"concurrency": level, "requests": [dict(row) for row in rows],
                           "summary": {"scheduled": len(rows), "answered": sum(row["outcome"] == "answered" for row in rows)}} for level in load["levels"]])
    default = {"gpu1": ({"CUDA0": 900.0}, {"0": 5, "1": 1500}), "split": ({"CUDA0": 450.0, "CUDA1": 450.0}, {"0": 900, "1": 900})}.get(
        name, ({"CUDA0": 900.0}, {"0": 1500, "1": 5}))
    return {"report": dict(made, **report), "devices": default[0] if devices is None else devices, "gpu_memory_added_mb": default[1] if added is None else added}


def panel_result(accelerator="cuda", regrade=None, **report):
    pinned = lane.load_panel("ifbench-30-v1")
    identity = {"protocol": "paired_v1", "limits": packet.panel_limits(accelerator), "panel_sha256": lane._digest(pinned),
                "model": {"sha256": packet.MODEL["sha256"]}, "server": dict(packet._asked_server(accelerator, SERVER, 8192), beside_binary_sha256="b")}
    identity.update(report.pop("identity", {}))
    metrics = lane.METRICS["ifbench"]
    items = [{"item_id": item, "status": "graded", "model_reply": True, "scores": dict.fromkeys(metrics, float(n < 12))} for n, item in enumerate(pinned["item_ids"])]
    made = shared(packet.PANEL_FIELDS, lane.REPORT_VERSION, identity=identity, identity_sha256=lane._digest(identity), items=items,
                  attempts=[{"outcome": "finished"}], summary={"scores": {name: {"passed": 12} for name in metrics}})
    again = {"identity_sha256": made["identity_sha256"], "harness_regrade_identical": True, "authors_scorer_identical": True,
             "metrics": {name: {"run": 12, "authors_scorer": 12} for name in metrics}}
    return dict(speed_result(accelerator=accelerator), report=dict(made, **report), regrade=dict(again, **(regrade or {})))


def good_results(accelerator="cuda"):
    return {"inventory": {"accelerator": accelerator, "gpus": [GPU, GPU] if accelerator == "cuda" else []},
            "assets": {"model_sha256": packet.MODEL["sha256"], "runtime_id": packet.RUNTIMES[accelerator], "server_sha256": SERVER},
            "panel": panel_result(accelerator), **{name: speed_result(name, accelerator=accelerator) for name in ("gpu0", "gpu1", "split", "speed")}}


@unittest.skipIf(os.name == "nt", "Linux packet, tested on POSIX")
class PacketTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.out = Path(temporary.name) / "packet"
        self.ran = []

    def run_packet(self, results, accelerator="cuda", during=lambda name: None, commit=COMMIT, **options):
        def stage(output, name):
            self.ran.append(name)
            during(name)
            (output / name).mkdir(exist_ok=True)
            (output / name / "report.json").write_text(json.dumps(results[name]["report"]))
            if "regrade" in results[name]:
                (output / name / "rescore.json").write_text(json.dumps(results[name]["regrade"]))
            return results[name]

        patches = [mock.patch.object(packet, "command_output", side_effect=lambda *command: commit if "rev-parse" in command else ""),
                   mock.patch.object(packet, "inventory", return_value=results["inventory"]),
                   mock.patch.object(packet, "inventory_problem", return_value=None),
                   mock.patch.object(packet, "assets", return_value={"server": "s", "server_sha256": SERVER, "model": "m"}),
                   mock.patch.object(packet, "short_check", side_effect=lambda output, found, acc, name, devices: stage(output, name)),
                   mock.patch.object(packet, "panel", side_effect=lambda output, *_args: stage(output, "panel"))]
        with contextlib.ExitStack() as stack, contextlib.redirect_stdout(io.StringIO()):
            for patch in patches:
                stack.enter_context(patch)
            return packet.run(self.out, accelerator, **options)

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

    def test_each_weak_result_is_refused(self):
        other = {"run": 12, "authors_scorer": 11}
        metrics = lane.METRICS["ifbench"]
        items = panel_result()["report"]["items"]
        for name, result, message in (
                ("gpu0", speed_result(devices={"CPU": 900.0}), "no GPU"), ("gpu0", speed_result(added={"0": 5, "1": 5}), "memory use on GPU 0"),
                ("gpu1", speed_result(), "memory use on GPU 1"), ("split", speed_result(), "expected"),
                ("split", speed_result("split", added={"0": 900, "1": 5}), "memory use on GPU 1"),
                ("gpu0", speed_result(answered=3), "not every request"), ("speed", speed_result("gpu0"), "not the run"),
                ("speed", speed_result("speed", levels=[]), "load level is missing"), ("gpu0", speed_result(report_version="older"), "not the run"),
                ("gpu0", speed_result(simulated=True), "expected fields"), ("gpu0", speed_result(workload_sha256="x"), "workload or the sampler"),
                ("gpu0", speed_result(sampler_confirmed_by_server_log=False), "workload or the sampler"),
                ("speed", speed_result("speed", state="incomplete", stopped_by="x", client_errors=["ProxyError"]), "(x); client errors: ProxyError"),
                ("speed", speed_result("speed", evidence_tier="community_observation"), "not managed"),
                ("panel", panel_result(items=[]), "not fully answered"), ("panel", panel_result(items=items[:29]), "not fully answered"),
                ("panel", panel_result(items=items[::-1]), "not fully answered"), ("panel", panel_result(simulated=True), "expected fields"),
                ("panel", panel_result(identity={"protocol": "reference_v1"}), "not the run"), ("panel", panel_result("cpu"), "not the run"),
                ("panel", panel_result(identity_sha256="x"), "not the run"),
                ("panel", panel_result(summary={"scores": {name: {"passed": 13} for name in metrics}}), "does not match its items"),
                ("panel", dict(panel_result(), regrade=None), "regrade is missing"),
                ("panel", panel_result(regrade={"authors_scorer_identical": False}), "regrade is missing or disagrees"),
                ("panel", panel_result(regrade={"metrics": dict.fromkeys(metrics, other)}), "regrade is missing or disagrees"),
                ("panel", panel_result(regrade={"identity_sha256": "x"}), "regrade is missing or disagrees"),
                ("assets", {"model_sha256": "other", "runtime_id": "x"}, "other files"),
                ("inventory", {"accelerator": "cuda", "gpus": [GPU]}, "does not match")):
            with self.subTest(name=name, message=message):
                self.assertIn(message, packet.stage_problem(name, result, "cuda", SERVER))
        for name, result in good_results().items():
            self.assertIsNone(packet.stage_problem(name, result, "cuda", SERVER))
            if name in packet.ACTIVE:
                self.assertIn("not the run", packet.stage_problem(name, result, "cuda", "6" * 64))

    def test_a_forced_failure_keeps_the_partial_evidence(self):
        outcome = self.run_packet(good_results(), force_failure="panel")
        self.assertEqual((outcome["passed"], outcome["failed_stage"], list(outcome["stages"])),
                         (False, "panel", ["inventory", "assets", "gpu0", "gpu1", "split", "panel"]))
        checked = packet.verify(self.out / "packet-a.tar.gz")
        self.assertEqual((checked["passed"], checked["problems"]["panel"], checked["problems"]["speed"]),
                         (False, "failure forced for a test", "did not run"))

    def test_a_killed_packet_continues_without_repeating_finished_stages(self):
        def kill(name):
            if name == "panel":
                raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.run_packet(good_results(), during=kill)
        saved = json.loads((self.out / "packet.json").read_text())
        self.assertEqual((saved["running"]["name"], saved["passed"]), ("panel", False))
        saved["running"]["started_unix"] -= 600  # killed ten minutes in; that time was used
        (self.out / "packet.json").write_text(json.dumps(saved))
        with self.assertRaisesRegex(packet.PacketError, "another version"):
            self.run_packet(good_results(), commit="d" * 40)
        self.ran.clear()
        outcome = self.run_packet(good_results())
        self.assertEqual((outcome["passed"], self.ran), (True, ["panel", "speed"]))
        self.assertGreaterEqual(outcome["active_seconds"], 600)
        self.assertTrue(packet.verify(self.out / "packet-a.tar.gz")["passed"])
        with self.assertRaisesRegex(packet.PacketError, "already passed"):
            self.run_packet(good_results())

    def test_a_failed_timed_stage_is_set_aside_and_run_again(self):
        results = good_results()
        results["split"] = speed_result("split", answered=2)
        self.assertEqual(self.run_packet(results)["failed_stage"], "split")
        self.ran.clear()
        self.assertTrue(self.run_packet(good_results())["passed"])
        self.assertEqual(self.ran, ["split", "panel", "speed"])
        self.assertTrue((self.out / "split.unfinished-1/report.json").is_file())

    def test_time_limits_cover_one_stage_and_the_whole_packet(self):
        with mock.patch.dict(packet.CAPS, gpu0=1):
            outcome = self.run_packet(good_results(), during=lambda name: packet.time.sleep(20))
        self.assertIn("longer than its 1 seconds", outcome["problem"])
        self.assertLess(outcome["active_seconds"], 5)
        saved = dict(outcome, active_seconds=packet.LIMITS["active_seconds"] - 100)
        (self.out / "packet.json").write_text(json.dumps(saved))
        self.ran.clear()
        self.assertIn("not enough active testing time", self.run_packet(good_results())["problem"])
        self.assertEqual(self.ran, [])
        self.assertLess(sum(packet.CAPS.values()), packet.LIMITS["active_seconds"])

    def test_an_unexpected_fault_still_leaves_an_archive(self):
        def fault(name):
            raise KeyError("secret")
        self.assertEqual(self.run_packet(good_results(), during=fault)["problem"], "unexpected KeyError")
        self.assertEqual(packet.verify(self.out / "packet-a.tar.gz")["problems"]["gpu0"], "unexpected KeyError")

    def test_an_answered_panel_is_regraded_without_asking_the_model_again(self):
        folder, good = self.out / "panel", panel_result()
        (folder / "private").mkdir(parents=True)
        (folder / "run.json").write_text(json.dumps({"state": "complete"}))
        (folder / "report.json").write_text(json.dumps(good["report"]))
        (self.out / "panel-gpu.json").write_text(json.dumps({"0": 1500}))
        found = {"server": "s", "server_sha256": SERVER, "model": "m"}
        with mock.patch.object(lane, "run", return_value=good["report"]) as asked, mock.patch.object(lane, "rescore", return_value=good["regrade"]):
            result = packet.panel(self.out, found, "cuda")
            self.assertEqual((asked.called, result["gpu_memory_added_mb"], result["regrade"]), (False, {"0": 1500}, good["regrade"]))
            for state, resume in (("incomplete", True), ("complete", False)):  # complete, but its GPU use was never saved
                (self.out / "panel-gpu.json").unlink(missing_ok=True)
                folder.mkdir(exist_ok=True)
                (folder / "run.json").write_text(json.dumps({"state": state}))
                with contextlib.redirect_stdout(io.StringIO()):
                    packet.panel(self.out, found, "cuda")
                self.assertEqual(asked.call_args.kwargs["resume"], resume)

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
        self.run_packet(good_results(), force_failure="speed")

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
                                (lambda files: files.update({"packet-a/../x": b""}), "unexpected entry")):
            with self.subTest(message), self.assertRaisesRegex(packet.PacketError, message):
                packet.verify(self.edited(change))

    def test_the_archive_is_not_written_if_it_would_reveal_a_path(self):
        results = good_results()
        results["speed"]["report"]["note"] = str(self.out.resolve())
        with self.assertRaisesRegex(packet.PacketError, "would reveal"):
            self.run_packet(results)
        self.assertFalse((self.out / "packet-a.tar.gz").exists())

    def test_the_runtime_archive_cannot_write_outside_its_folder(self):
        for name, link in (("../evil", None), ("lib/a.so", "../../evil"), ("lib/b.so", "/etc/passwd")):
            path = self.out.parent / "r.tar.gz"
            with tarfile.open(path, "w:gz") as bundle:
                info = tarfile.TarInfo(name)
                if link:
                    info.type, info.linkname = tarfile.SYMTYPE, link
                bundle.addfile(info, None if link else io.BytesIO(b""))
            with self.subTest(name), self.assertRaisesRegex(packet.PacketError, "unsafe"):
                packet.unpack_server(path, self.out.parent / "unpacked")

    def test_device_names_come_from_the_servers_own_lines(self):
        log = self.out.parent / "server.log"
        log.write_text("x: CPU_Mapped model buffer size =   205.08 MiB\nx:        CUDA0 model buffer size =   520.40 MiB\n"
                       "x:        CUDA1 model buffer size =   520.42 MiB\n")
        self.assertEqual(packet.devices_used(log), {"CPU": 205.08, "CUDA0": 520.40, "CUDA1": 520.42})

    def test_pins_match_the_managed_runtime_manifest(self):
        releases = {entry["runtime_id"]: entry for entry in json.loads((ROOT / "runtime/llama_cpp_native_releases.json").read_text())["runtimes"]}
        for runtime_id in packet.RUNTIMES.values():
            self.assertLess(releases[runtime_id]["archive"]["size_bytes"] + packet.MODEL["size_bytes"], packet.LIMITS["download_bytes"])
        self.assertRegex(packet.MODEL["url"], r"/resolve/[0-9a-f]{40}/")


if __name__ == "__main__":
    unittest.main()
