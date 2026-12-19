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
MANAGED = {"state": "complete", "evidence_tier": "managed_local_run"}


def speed_result(devices=None, added=None, answered=4, **report):
    return {"report": dict(MANAGED, levels=[{"summary": {"answered": answered, "scheduled": 4}}], **report),
            "devices": {"CUDA0": 900.0} if devices is None else devices, "gpu_memory_added_mb": {"0": 1500, "1": 5} if added is None else added}


def panel_result(**regrade):
    return dict(speed_result(), report=dict(MANAGED, summary={"graded": 30}),
                regrade=dict({"harness_regrade_identical": True, "authors_scorer_identical": True}, **regrade))


def good_results(accelerator="cuda"):
    return {"inventory": {"accelerator": accelerator, "gpus": [GPU, GPU] if accelerator == "cuda" else []},
            "assets": {"model_sha256": packet.MODEL["sha256"], "runtime_id": packet.RUNTIMES[accelerator], "server_sha256": "x"},
            "gpu0": speed_result(), "gpu1": speed_result(added={"0": 5, "1": 1500}),
            "split": speed_result({"CUDA0": 450.0, "CUDA1": 450.0}, {"0": 900, "1": 900}), "panel": panel_result(), "speed": speed_result()}


@unittest.skipIf(os.name == "nt", "Linux packet, tested on POSIX")
class PacketTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.out = Path(temporary.name) / "packet"

    def run_packet(self, results, accelerator="cuda", **options):
        def stage(name):
            def action(output, *_args):
                (output / name).mkdir(exist_ok=True)
                (output / name / "report.json").write_text(json.dumps(results[name]["report"]))
                return results[name]
            return action

        patches = [mock.patch.object(packet, "inventory", return_value=results["inventory"]),
                   mock.patch.object(packet, "inventory_problem", return_value=None),
                   mock.patch.object(packet, "assets", return_value={"server": "s", "server_sha256": "x", "model": "m"}),
                   mock.patch.object(packet, "short_check", side_effect=lambda output, found, acc, name, devices: stage(name)(output)),
                   mock.patch.object(packet, "panel", side_effect=stage("panel")), mock.patch.object(packet, "speed", side_effect=stage("speed"))]
        with contextlib.ExitStack() as stack, contextlib.redirect_stdout(io.StringIO()):
            for patch in patches:
                stack.enter_context(patch)
            return packet.run(self.out, accelerator, **options)

    def test_a_good_packet_passes_and_verifies_offline(self):
        self.assertTrue(self.run_packet(good_results())["passed"])
        self.assertEqual({k: v for k, v in packet.verify(self.out / "packet-a.tar.gz").items() if k != "commit"},
                         {"digests_match": True, "accelerator": "cuda", "passed": True, "is_cuda_evidence": True, "problems": {}})

    def test_a_cpu_rehearsal_never_counts_as_cuda_evidence(self):
        self.assertTrue(self.run_packet(good_results("cpu"), "cpu")["rehearsal"])
        outcome = packet.verify(self.out / "packet-a.tar.gz")
        self.assertEqual((outcome["passed"], outcome["is_cuda_evidence"]), (True, False))

    def test_each_weak_result_is_refused(self):
        for name, result, message in (
                ("gpu0", speed_result({"CPU": 900.0}), "no GPU"), ("gpu0", speed_result(added={"0": 5, "1": 5}), "memory use on GPU 0"),
                ("gpu1", speed_result(), "memory use on GPU 1"), ("split", speed_result(), "expected"),
                ("split", speed_result({"CUDA0": 450.0, "CUDA1": 450.0}, {"0": 900, "1": 5}), "memory use on GPU 1"),
                ("speed", speed_result(answered=3), "not every request"), ("speed", speed_result(state="incomplete", stopped_by="x", client_errors=["ProxyError"]), "(x); client errors: ProxyError"),
                ("speed", speed_result(evidence_tier="community_observation"), "not managed"),
                ("panel", panel_result(authors_scorer_identical=False), "regrade disagreed"),
                ("assets", {"model_sha256": "other", "runtime_id": "x"}, "other files"),
                ("inventory", {"accelerator": "cuda", "gpus": [GPU]}, "does not match")):
            with self.subTest(name=name, message=message):
                self.assertIn(message, packet.stage_problem(name, result, "cuda"))
        for name, result in good_results().items():
            self.assertIsNone(packet.stage_problem(name, result, "cuda"))

    def test_a_forced_failure_keeps_the_partial_evidence(self):
        outcome = self.run_packet(good_results(), force_failure="panel")
        self.assertEqual((outcome["passed"], outcome["failed_stage"], list(outcome["stages"])),
                         (False, "panel", ["inventory", "assets", "gpu0", "gpu1", "split", "panel"]))
        checked = packet.verify(self.out / "packet-a.tar.gz")
        self.assertEqual((checked["passed"], checked["problems"]["panel"], checked["problems"]["speed"]),
                         (False, "failure forced for a test", "did not run"))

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
                digests = {name[9:]: packet.hashlib.sha256(body).hexdigest() for name, body in files.items() if not name.endswith("SHA256SUMS")}
                files["packet-a/SHA256SUMS"] = "".join("%s  %s\n" % (digest, name) for name, digest in digests.items()).encode()

        for change, message in ((lambda files: claim_success(files, False), "does not match its digests"),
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
