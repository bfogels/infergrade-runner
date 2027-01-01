import own_folders  # noqa: F401  first, see there

import json
import ntpath
import os
import tempfile
import unittest
from unittest import mock

from infergrade import doctor, images
from infergrade.local_paths import folders_of, report_without_local_folders
from infergrade.models import RunRequest
from infergrade.paths import runner_root
from infergrade.worker.job import execute_run_job
from infergrade.worker.status import RunnerStatus

ACCOUNT = "Made-Up-Account"


class ReportedJobTests(unittest.TestCase):
    """What a claimed job sends to the Hub, taken where it leaves this machine."""

    def run_job(self, model, error=None, report=None):
        """Run one job that ends with `error` or a failed readiness `report`. `{root}` and `{output}` stand for its folders."""
        sent, local = [], []
        with tempfile.TemporaryDirectory(prefix=ACCOUNT + "-") as root:
            model = model.format(root=root)
            config = {"run_config_id": "cfg", "request": {
                "run": {"model": "org/model", "backend": "llama.cpp", "execution_mode": "local_native"},
                "artifacts": {"quantized_weights": {"uri": model}}, "runtime": {"artifact_cache_dir": os.path.join(root, "the cache")}}}

            def hub(api_url, path, method="GET", payload=None, **rest):
                sent.append((path, payload))
                return 200, config if path.startswith("/run-configs/") else {"runner": {"runner_id": "w"}, "run": {"worker_id": "w"}}

            def engine(request, emit_progress):
                emit_progress("Capability failed: cannot read %s" % model)
                raise RuntimeError(error.format(root=root, output=request.output_dir))

            report = json.loads(json.dumps(report or {"ok": True}).replace("{root}", root))
            with mock.patch.dict(os.environ, {"INFERGRADE_RUNNER_OUTPUT_ROOT": os.path.join(root, "my runs")}), \
                    mock.patch("infergrade.transport._json_request", side_effect=hub), \
                    mock.patch("infergrade.worker.job.run_doctor", return_value=report), \
                    mock.patch("infergrade.worker.job.run_infergrade", side_effect=engine):
                result = execute_run_job("http://localhost", {"run_id": "run_1", "run_config_id": "cfg"}, "w", api_token="made-up-token",
                                         emit_progress=local.append)
        self.assertFalse(result["completed"])
        self.assertNotIn(ACCOUNT, json.dumps(sent))
        failures = [payload for path, payload in sent if path.endswith("/fail")]
        self.assertEqual(len(failures), 1)
        return failures[0], sent, local

    def test_an_error_names_files_without_their_folders(self):
        failure, sent, local = self.run_job(
            "{root}/my models/Tiny-Q4_K_M.gguf",
            "llama.cpp server exited. load: failed to open {root}/my models/Tiny-Q4_K_M.gguf, log {output}/server.log")
        self.assertEqual(failure["message"], "llama.cpp server exited. load: failed to open Tiny-Q4_K_M.gguf, log withheld/server.log")
        self.assertEqual(failure["details"]["raw_error"], failure["message"])
        self.assertEqual([payload["message"] for path, payload in sent if path == "/v1/runs/run_1/heartbeat"][-1],
                         "Capability failed: cannot read Tiny-Q4_K_M.gguf")
        self.assertIn(ACCOUNT, "".join(local))  # the owner still sees the whole path here

    def test_a_relative_model_path_is_found_in_an_error(self):
        failure, sent, _local = self.run_job("Ann Team/Tiny.gguf", "Quant artifact does not exist: Ann Team/Tiny.gguf")
        self.assertNotIn("Ann Team", json.dumps(sent))
        self.assertEqual((failure["error_code"], failure["details"]["raw_error"]),
                         ("artifact_download_failed", "Quant artifact does not exist: Tiny.gguf"))

    def test_a_failed_readiness_check_names_no_folder(self):
        check = {"id": "artifact_cache_dir", "status": "error", "message": "Path is not writable.",
                 "details": {"path": "{root}/the cache", "error": "[Errno 13] Permission denied: '{root}/the cache/x'"}}
        failure, _sent, _local = self.run_job("hf://org/model/Tiny.gguf", report={"ok": False, "checks": [check]})
        self.assertEqual(failure["error_code"], "insufficient_disk")
        self.assertEqual(failure["details"]["failed_check"]["details"],
                         {"path": "withheld", "error": "[Errno 13] Permission denied: 'withheld/x'"})

    def checked(self, check, uri="hf://org/model/Tiny.gguf", above="", team="Zeta Team", **environment):
        """Run one job that the real readiness `check` stops, with its results under the folder `team`. Returns the failed check as sent."""
        sent, config = [], {"run_config_id": "cfg", "request": {
            "run": {"model": "org/model", "backend": "llama.cpp", "execution_mode": "local_native"},
            "artifacts": {"quantized_weights": {"uri": uri}}}}

        def hub(api_url, path, method="GET", payload=None, **rest):
            sent.append((path, payload))
            return 200, config if path.startswith("/run-configs/") else {"runner": {"runner_id": "w"}, "run": {"worker_id": "w"}}

        with tempfile.TemporaryDirectory() as root:
            team = os.path.join(root, team)
            if not environment:
                open(team, "w").close()  # a file where the folder should be
            with mock.patch.dict(os.environ, {"INFERGRADE_RUNNER_OUTPUT_ROOT": os.path.join(team, above), **environment}), \
                    mock.patch("infergrade.transport._json_request", side_effect=hub), \
                    mock.patch("infergrade.worker.job.run_doctor", side_effect=lambda request, api_url: {"ok": False, "checks": [check(request)]}):
                execute_run_job("http://localhost", {"run_id": "run_1", "run_config_id": "cfg"}, "w", api_token="made-up-token")
        self.assertNotIn("Zeta", json.dumps(sent))
        failure, = [payload for path, payload in sent if path.endswith("/fail")]
        return failure["error_code"], failure["details"]["failed_check"]["details"]

    def test_the_folder_above_the_results_is_not_named(self):
        code, details = self.checked(doctor._output_dir_check, INFERGRADE_MIN_OUTPUT_FREE_GB="100000000")
        self.assertEqual((code, details["path"], details["output_dir"]), ("insufficient_disk", "withheld", "withheld"))
        for above in ("", "deeper/runs"):  # the folder that cannot be made is the checked one, or one above it
            with self.subTest(above=above):
                code, details = self.checked(doctor._output_dir_check, above=above)
                self.assertEqual((code, details["path"]), ("insufficient_disk", "withheld"))
                self.assertRegex(details["error"], r"^\[\w+ \d+\] [\w ]+: '(withheld|deeper)'$")

    @unittest.skipIf(os.name == "nt", "a tab cannot be in a name there")
    def test_a_folder_that_python_spells_with_a_backslash_is_not_named(self):
        for above in ("", "deeper/runs"):  # the folder that cannot be made is the checked one, or one above it
            with self.subTest(above=above):
                code, details = self.checked(doctor._output_dir_check, above=above, team="Top\tZeta Team")
                self.assertEqual((code, details["path"]), ("insufficient_disk", "withheld"))
                self.assertRegex(details["error"], r"^\[\w+ \d+\] [\w ]+: '(withheld|deeper)'$")

    def test_a_windows_folder_in_an_error_of_python_is_not_named(self):
        own = runner_root()  # found before the swap: it changes `os.path` for pathlib as well, which Python 3.11 does not take
        for field in ("output_dir", "quant_artifact_cache_dir"):
            request = RunRequest(model="org/Tiny", backend="llama.cpp", tier="canary", **{field: r"C:\Users\Ann\Zeta Team\runs"})
            with mock.patch("infergrade.local_paths.runner_root", return_value=own), \
                    mock.patch("infergrade.local_paths.os.path", ntpath):
                known = folders_of(request)
            for folder in (r"C:\Users\Ann\Zeta Team\runs", r"C:\Users\Ann\Zeta Team"):
                with self.subTest(field=field, folder=folder):
                    error = str(FileExistsError(17, "File exists", folder))
                    self.assertIn(r"\\Zeta Team", error)  # doubled, as Python writes it
                    self.assertEqual(report_without_local_folders(error, known), "[Errno 17] File exists: 'withheld'")

    def test_a_local_file_that_looks_like_a_repository_is_named_without_its_folder(self):
        for uri, name in (("ZetaTeam/Tiny", "Tiny"), ("ZetaTeam/Tiny.gguf.part", "Tiny.gguf.part"), ("ZetaTeam/Tiny.gguf", "Tiny.gguf")):
            with self.subTest(uri):
                self.assertEqual(self.checked(doctor._local_artifact_check, uri), ("artifact_download_failed", {"artifact": name}))

    def test_a_repository_and_an_address_stay(self):
        request = RunRequest(model="org/Tiny", backend="llama.cpp", tier="canary", quant_artifact="hf://org/Tiny-GGUF/Tiny.gguf")
        said = {"model": "org/Tiny", "quant_artifact": "hf://org/Tiny-GGUF/Tiny.gguf", "message": "org/Tiny from org/Tiny-GGUF"}
        self.assertEqual(report_without_local_folders(said, folders_of(request)), said)
        request.quant_artifact = "org/Tiny"  # the model's own name, which is sent anyway
        self.assertEqual(report_without_local_folders(said, folders_of(request)), said)

    def test_the_usual_cache_folder_is_not_named_either(self):
        request = RunRequest(model="org/Tiny", backend="llama.cpp", tier="canary")
        with mock.patch.dict(os.environ, {"HOME": "/srv/Zeta Team", "USERPROFILE": "/srv/Zeta Team"}):
            known = folders_of(request)
            for given in ("/srv/Zeta Team", "/srv/Zeta Team/.cache/infergrade/artifacts"):
                self.assertEqual(report_without_local_folders({"path": given, "error": "no '%s'" % given}, known),
                                 {"path": "withheld", "error": "no 'withheld'"})

    def test_folders_above_the_results_leave_other_names_and_runners_own_commands(self):
        request = RunRequest(model="org/Tiny", backend="llama.cpp", tier="canary", output_dir="/srv/Zeta Team/runs/run_1")
        with mock.patch("infergrade.local_paths.runner_root", return_value="/srv/Zeta Team"):
            for given, wanted in (("no '/srv/Zeta Team/runs/tmp1'", "no 'withheld/tmp1'"), ("no /srv/Zeta Team/runs", "no withheld"),
                                  ("build -f /srv/Zeta Team/c/Dockerfile /srv/Zeta Team", "build -f c/Dockerfile ."),
                                  ("no '/srv/other/m.gguf'", "no 'm.gguf'"), ("no '/srv/Zeta'", "no 'Zeta'"), ("in '/srv'", "in 'withheld'"), ({"path": "/srv/Zeta Team"}, {"path": "withheld"})):
                with self.subTest(given):
                    self.assertEqual(report_without_local_folders(given, folders_of(request)), wanted)
        with mock.patch("infergrade.local_paths.runner_root", return_value="/srv/elsewhere"):
            self.assertEqual(report_without_local_folders("no '/srv/Zeta Team/runs/tmp1'", folders_of(request)), "no 'tmp1'")


class ReportedMachineTests(unittest.TestCase):
    def test_the_readiness_of_a_machine_names_no_folder(self):
        with tempfile.TemporaryDirectory(prefix=ACCOUNT + "-") as root:
            binary = os.path.join(root, "my tools", "llama-cli")
            chosen = {"runtime_id": "managed", "binaries": {"cli": binary, "server": binary}, "install_dir": root}
            with mock.patch.object(doctor, "selected_llama_cpp_runtime", return_value=chosen), \
                    mock.patch.object(images, "_repo_root", return_value=root), \
                    mock.patch("infergrade.local_paths.runner_root", return_value=root), \
                    mock.patch.object(doctor, "docker_image_exists", return_value=False):
                snapshot = doctor.collect_runner_diagnostics(["local_native"])
                fields = RunnerStatus("http://localhost", "w", None, "host", None, None, snapshot).fields("Waiting for %s" % binary)
        self.assertIn(ACCOUNT, json.dumps(snapshot))
        self.assertNotIn(ACCOUNT, json.dumps(fields))
        sent = {check["id"]: check["details"] for check in fields["diagnostics"]["checks"]}
        self.assertEqual(sent["llama_cli_native"]["managed_runtime"],
                         {"runtime_id": "managed", "binaries": {"cli": "llama-cli", "server": "llama-cli"}, "install_dir": "withheld"})
        self.assertEqual([check["id"] for check in fields["diagnostics"]["checks"]], [check["id"] for check in snapshot["diagnostics"]["checks"]])


class ReportedTextTests(unittest.TestCase):
    def test_what_the_hub_reads_from_a_message_stays(self):
        for kept in ("http 404 for /v1/runs/run_1/complete", "Bundle upload failed (HTTP 502): busy", "No space left on device",
                     "hf://users/Repo/file and https://example.com/home/ann/x", "12 tok/s and/or 3/4", "ghcr.io/bfogels/infergrade-ifeval:0.4.5",
                     "root:xnu-13432.41.4~25/RELEASE_ARM64_T6000", "version: 9960 (a935fbffe)", "a / b"):
            with self.subTest(kept):
                self.assertEqual(report_without_local_folders({"message": kept}), {"message": kept})

    def test_a_path_in_a_sentence_becomes_its_last_name(self):
        for given, wanted in (
                ("cannot open /Volumes/Ann/models/m.gguf: no such file", "cannot open m.gguf: no such file"),
                ("cannot open /Volumes/Ann Drive/models/m.gguf", "cannot open m.gguf"),
                ("cannot open /Volumes/Ann Big Drive/models/m.gguf", "cannot open m.gguf"), ("open /srv/Ann models/m.gguf", "open m.gguf"),
                ("no folder /Users/ann", "no folder ~"), ("open /Users/Ann One Two/m.gguf", "open m.gguf"),
                ("cannot open '/srv/Ann One Two/m.gguf'", "cannot open 'm.gguf'"),
                ("moved /srv/ann/a.json to /srv/ann/b.json", "moved a.json to b.json"),
                ("/srv/ann/a.json owner/name", "a.json owner/name"),
                ("open D:\\Ann\\m.gguf failed", "open m.gguf failed"), ("open C:\\Users\\Ann One\\m.gguf failed", "open m.gguf failed"),
                ("--chat-template-file=/Users/ann/x.jinja", "--chat-template-file=x.jinja"), ("file:///Users/ann/m.gguf", "file:m.gguf"),
                ("~/Ann/m.gguf is missing", "m.gguf is missing")):
            with self.subTest(given):
                self.assertEqual(report_without_local_folders(given), wanted)

    def test_a_suggested_command_works_from_runners_folder(self):
        with mock.patch("infergrade.local_paths.runner_root", return_value="/srv/ann/runner"):
            self.assertEqual(report_without_local_folders("docker build -t a/b:1 -f /srv/ann/runner/containers/x/Dockerfile /srv/ann/runner"),
                             "docker build -t a/b:1 -f containers/x/Dockerfile .")

    def test_a_name_that_cannot_be_looked_up_does_not_stop_a_report(self):
        request = RunRequest(model="org/model", backend="llama.cpp", tier="canary", quant_artifact="/srv/Ann\0/m.gguf")
        self.assertEqual(report_without_local_folders("no /srv/Ann\0/m.gguf", folders_of(request)), "no m.gguf")


if __name__ == "__main__":
    unittest.main()
