"""A published run config holds no private value of the backend options and no folder of this machine."""
import own_folders  # noqa: F401  (first: this module's tests get folders of their own)

import contextlib
import io
import unittest
from unittest import mock

from infergrade import cli, transport

MARK = "zetaquill"
PRIVATE = [
    ["--hf-token", MARK], ["--api-key=" + MARK], ["--lora", "/srv/%s/a.gguf" % MARK], ["--model-url", "https://%s.test/a.gguf" % MARK],
    ["--ctx-size 8192 --api-key " + MARK], ["--new-option", MARK], ["--" + MARK],
    ["--lora", "[redacted]"],  # copied from an uploaded result: a run would take it for a file
]
HARMLESS = ["--ctx-size=2048", "--hf-repo", "Example/Tiny-GGUF:Q4_K_M", "--jinja"]


class PublishPrivateOptionsTests(unittest.TestCase):
    def setUp(self):
        patch = mock.patch.object(transport, "_json_request", return_value=(201, {"stored": True}))
        self.request = patch.start()
        self.addCleanup(patch.stop)

    def command(self, flags, *more):
        said = io.StringIO()
        given = ["--backend-flags=" + flag for flag in flags]
        with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
            try:
                cli.main(["publish-run-config", "--api-url", "https://hub.example.com", "--name", "n", "--model", "org/model",
                          "--backend", "llama.cpp", "--tier", "canary", *given, *more])
            except SystemExit as stop:
                return said.getvalue() + str(stop.code)
        return said.getvalue()

    def publish(self, flags, **more):
        return transport.publish_run_config("https://hub.example.com", {"overrides": {"backend_flags": flags}, **more}, "n")

    def refused(self, *given, **more):
        with self.assertRaises(transport.PrivateRunConfigError) as raised:
            self.publish(*given, **more)
        self.assertNotIn(MARK, str(raised.exception))
        self.request.assert_not_called()
        return str(raised.exception)

    def test_the_command_sends_nothing_and_does_not_repeat_the_value(self):
        for flags in PRIVATE:
            with self.subTest(flags=flags):
                said = self.command(HARMLESS + flags)
                self.assertIn("was not sent", said)
                self.assertIn("--ctx-size=2048", said)
                self.assertNotIn(MARK, said)
                self.request.assert_not_called()

    def test_a_direct_call_sends_nothing(self):
        for flags in PRIVATE + ["--api-key " + MARK]:
            with self.subTest(flags=flags):
                self.refused(flags)

    def test_options_that_are_no_list_of_texts_are_not_sent(self):
        for flags in ({"--hf-token": MARK}, {"--api-key": MARK}, {"--jinja": MARK}, {}, "--jinja", [["--jinja", MARK]], [{"--jinja": MARK}], ["--ctx-size", 2048]):
            with self.subTest(flags=flags):
                self.refused(flags)

    def test_the_command_sends_no_folder_of_this_machine(self):
        for option in ("--artifact-cache-dir", "--llama-cpp-cli-path", "--llama-cpp-server-path", "--llama-cpp-perplexity-path"):
            with self.subTest(option=option):
                said = self.command(HARMLESS, option, "/srv/%s/x" % MARK)
                self.assertIn("runtime." + option[2:].replace("-", "_"), said)
                self.assertNotIn(MARK, said)
                self.request.assert_not_called()

    def test_a_direct_call_sends_no_folder_of_this_machine(self):
        place = "/srv/%s/x" % MARK
        for name in ("artifact_cache_dir", "llama_cpp_cli_path", "llama_cpp_cli", "llama_cpp_server_path", "llama_cpp_server", "llama_cpp_perplexity_path", "llama_cpp_perplexity"):
            with self.subTest(name=name):
                self.assertIn("runtime." + name, self.refused(HARMLESS, runtime={name: place}))
        self.assertIn("binary.path", self.refused(HARMLESS, runtime={"runtime_selector": {"binary": {"path": place}}}))
        self.refused(HARMLESS, runtime=[place])
        with self.assertRaises(transport.PrivateRunConfigError):
            transport.publish_run_config("https://hub.example.com", {"overrides": [MARK]}, "n")
        self.request.assert_not_called()

    def test_an_image_and_a_runtime_without_a_path_are_sent(self):
        runtime = {"backend_image": "ubuntu:latest", "artifact_cache_dir": None, "runtime_selector": {"accelerator": "metal"}}
        self.publish(HARMLESS, runtime=runtime)
        self.assertEqual(self.request.call_args.kwargs["payload"]["request"]["runtime"], runtime)

    def test_harmless_options_are_sent_as_typed(self):
        self.assertIn("stored", self.command(HARMLESS))
        self.publish(HARMLESS)
        for call in self.request.call_args_list:
            self.assertEqual(call.kwargs["payload"]["request"]["overrides"]["backend_flags"], HARMLESS)
        self.assertEqual(self.request.call_count, 2)


if __name__ == "__main__":
    unittest.main()
