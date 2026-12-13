"""install-runtime reports native runtime command failures cleanly (all external calls mocked)."""
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest import mock

from infergrade import runtimes
from infergrade.cli import main

PRIVATE = "token=abc123 /Users/someone/private/runtime-cache stack frame"
NATIVE = "/opt/example/bin/infergrade-runner"
# Success shape of `infergrade-runner runtime install` (runner-engine lib.rs, managed install), trimmed.
RECEIPT = {"status": "selected", "path": PRIVATE, "selection": {
    "runtime_id": "llama-cpp-managed-test", "backend": "llama.cpp",
    "runtime_build": {"runtime_build_id": "a" * 64, "identity_version": "infergrade_runtime_build_v1"}}}
STATUS_ADVICE = "read-only `infergrade-runner runtime status`"


def _completed(returncode=0, stdout="", stderr=""):
    return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)


class InstallRuntimeErrorTests(unittest.TestCase):
    def run_cli(self, argv, which=NATIVE, completed=None, error=None):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(runtimes.shutil, "which", return_value=which), \
                mock.patch.object(runtimes.subprocess, "run", return_value=completed, side_effect=error) as run, \
                mock.patch("infergrade.cli.selected_llama_cpp_runtime", return_value=None), \
                redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue(), run

    def assert_clean_failure(self, code, out, err, *expected):
        self.assertEqual(code, 1)
        self.assertEqual(out, "")  # never anything that could be read as success
        self.assertTrue(err.startswith("infergrade install-runtime: "))
        self.assertNotIn("Traceback", err)
        self.assertNotIn(PRIVATE, err)
        self.assertNotIn("token=", err)
        for text in expected:
            self.assertIn(text, err)

    def test_missing_native_cli(self):
        for argv in (["install-runtime", "--execute"], ["install-runtime", "--execute", "--json"]):
            with self.subTest(argv=argv):
                code, out, err, run = self.run_cli(argv, which=None)
                self.assert_clean_failure(code, out, err, "infergrade-runner", "Make runtime ready")
                run.assert_not_called()

    def test_native_operation_failure_does_not_echo_its_output(self):
        failed = _completed(returncode=3, stdout=PRIVATE, stderr=PRIVATE)
        for argv, operation in ((["install-runtime", "--execute"], "install"), (["install-runtime"], "plan"),
                                (["install-runtime", "--json"], "plan"), (["install-runtime", "--list"], "list"),
                                (["install-runtime", "--list", "--json"], "list")):
            with self.subTest(argv=argv):
                code, out, err, run = self.run_cli(argv, completed=failed)
                expected = (STATUS_ADVICE,) if operation == "install" else ("infergrade-runner runtime %s" % operation,)
                self.assert_clean_failure(code, out, err, "exit 3", *expected)
                self.assertEqual(run.call_args.args[0][:3], [NATIVE, "runtime", operation])

    def test_launch_and_decoding_failures_keep_output_private_and_do_not_retry(self):
        for error in (OSError(8, "Exec format error", PRIVATE),
                      UnicodeDecodeError("utf8", bytes([255]), 0, 1, PRIVATE)):
            for options in (["--execute"], ["--execute", "--json"], [], ["--list"]):
                with self.subTest(kind=type(error).__name__, options=options):
                    code, out, err, run = self.run_cli(["install-runtime", *options], error=error)
                    self.assert_clean_failure(code, out, err, "could not run")
                    run.assert_called_once()
                    if "--execute" in options:
                        self.assertIn(STATUS_ADVICE, err)
                        self.assertNotIn("runtime install", err)
                    else:
                        self.assertNotIn("installation is unconfirmed", err)

    def test_invalid_receipt(self):
        for stdout in ("not json " + PRIVATE, "[1, 2]", '"text"', "null", ""):
            for argv in (["install-runtime", "--execute"], ["install-runtime", "--execute", "--json"]):
                with self.subTest(stdout=stdout[:12], argv=argv):
                    code, out, err, _ = self.run_cli(argv, completed=_completed(stdout=stdout))
                    self.assert_clean_failure(code, out, err, "not a runtime receipt", "unconfirmed", STATUS_ADVICE)

    def test_successful_install_output_is_unchanged(self):
        receipt = RECEIPT
        code, out, err, run = self.run_cli(["install-runtime", "--execute", "--json"],
                                           completed=_completed(stdout=json.dumps(receipt)))
        self.assertEqual((code, err), (0, ""))
        payload = json.loads(out)
        self.assertEqual((payload["action"], payload["receipt"], payload["current_selection"]),
                         ("installed", receipt, None))
        run.assert_called_once()
        code, out, err, _ = self.run_cli(["install-runtime", "--execute"], completed=_completed(stdout=json.dumps(receipt)))
        self.assertEqual((code, err), (0, ""))
        self.assertIn("Installed and selected llama.cpp", out)

    def test_malformed_success_mappings_are_unconfirmed(self):
        selection = RECEIPT["selection"]
        build = selection["runtime_build"]
        malformed = [
            {}, {"status": "selected"}, dict(RECEIPT, status="not_selected"), dict(RECEIPT, status=None),
            dict(RECEIPT, selection=None), dict(RECEIPT, selection={}), dict(RECEIPT, selection="selected"),
            dict(RECEIPT, selection=[selection]),
            dict(RECEIPT, selection=dict(selection, runtime_id="")), dict(RECEIPT, selection=dict(selection, runtime_id=7)),
            dict(RECEIPT, selection={k: v for k, v in selection.items() if k != "runtime_id"}),
            dict(RECEIPT, selection=dict(selection, runtime_build=None)),
            dict(RECEIPT, selection=dict(selection, runtime_build=dict(build, runtime_build_id="exact"))),
            dict(RECEIPT, selection=dict(selection, runtime_build=dict(build, runtime_build_id="A" * 64))),
            dict(RECEIPT, selection=dict(selection, runtime_build=dict(build, runtime_build_id=1))),
        ]
        for receipt in malformed:
            for argv in (["install-runtime", "--execute"], ["install-runtime", "--execute", "--json"]):
                with self.subTest(receipt=json.dumps(receipt)[:70], argv=argv):
                    code, out, err, _ = self.run_cli(argv, completed=_completed(stdout=json.dumps(receipt)))
                    self.assert_clean_failure(code, out, err, "did not confirm", "unconfirmed", STATUS_ADVICE)
                    self.assertNotIn("Installed", err)

    def test_explicit_runtime_id_must_be_the_one_selected(self):
        argv = ["install-runtime", "--execute", "--runtime-id", "llama-cpp-managed-test"]
        code, out, err, run = self.run_cli(argv + ["--json"], completed=_completed(stdout=json.dumps(RECEIPT)))
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(run.call_args.args[0], [NATIVE, "runtime", "install", "--runtime-id", "llama-cpp-managed-test"])
        other = dict(RECEIPT, selection=dict(RECEIPT["selection"], runtime_id="llama-cpp-managed-other"))
        code, out, err, _ = self.run_cli(argv, completed=_completed(stdout=json.dumps(other)))
        self.assert_clean_failure(code, out, err, "did not confirm the requested runtime selection", STATUS_ADVICE)

    def test_failed_install_never_advises_a_mutating_retry(self):
        for argv in (["install-runtime", "--execute"],
                     ["install-runtime", "--execute", "--runtime-id", "llama-cpp-managed-test"]):
            for completed in (_completed(returncode=4, stderr=PRIVATE), _completed(stdout="[]"),
                              _completed(stdout=json.dumps({"status": "selected"}))):
                with self.subTest(argv=argv, completed=completed):
                    code, out, err, _ = self.run_cli(argv, completed=completed)
                    self.assert_clean_failure(code, out, err, STATUS_ADVICE)
                    for advice in ("infergrade-runner runtime install", "run that", "Re-run", "--execute"):
                        self.assertNotIn(advice, err)

    def test_listener_first_start_path_keeps_its_own_checks(self):
        # Only the CLI asks for confirmation; prepare_native_listener_runtime verifies binaries afterwards.
        legacy_shape = {"selection": {"runtime_id": "test"}}
        with mock.patch.object(runtimes, "_native_runtime_command", return_value=legacy_shape):
            self.assertEqual(runtimes.install_llama_cpp_runtime(execute=True)["selected"], {"runtime_id": "test"})
            with self.assertRaises(runtimes.NativeRuntimeCommandError) as caught:
                runtimes.install_llama_cpp_runtime(execute=True, confirm_selection=True)
        self.assertEqual(caught.exception.kind, "unconfirmed")

    def test_plans_without_native_cli_are_unchanged(self):
        code, out, err, run = self.run_cli(["install-runtime", "--json"], which=None)
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(json.loads(out)["action"], "plan")
        code, out, err, _ = self.run_cli(["install-runtime", "--list", "--json"], which=None)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("runtimes", json.loads(out))
        run.assert_not_called()

    def test_error_keeps_runtime_error_contract_for_other_callers(self):
        with mock.patch.object(runtimes.shutil, "which", return_value=NATIVE), \
                mock.patch.object(runtimes.subprocess, "run", return_value=_completed(returncode=2, stderr=PRIVATE)):
            with self.assertRaises(RuntimeError) as caught:
                runtimes._native_runtime_command(["install"])
        error = caught.exception
        self.assertIsInstance(error, runtimes.NativeRuntimeCommandError)
        self.assertEqual((error.kind, error.operation, error.returncode, str(error)),
                         ("operation_failed", "install", 2, PRIVATE))  # message unchanged for existing callers

    def test_other_runtime_errors_are_not_caught(self):
        with mock.patch.object(runtimes, "platform_supported", return_value=False), \
                redirect_stdout(io.StringIO()) as out:
            with self.assertRaisesRegex(RuntimeError, "not supported on this platform"):
                main(["install-runtime", "--runtime-id", runtimes.LLAMA_CPP_RUNTIME_ID, "--execute"])
        self.assertEqual(out.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
