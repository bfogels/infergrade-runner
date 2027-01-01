"""A published run config holds no private value of the backend options."""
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

    def command(self, flags):
        said = io.StringIO()
        given = ["--backend-flags=" + flag for flag in flags]
        with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
            try:
                cli.main(["publish-run-config", "--api-url", "https://hub.example.com", "--name", "n", "--model", "org/model",
                          "--backend", "llama.cpp", "--tier", "canary", *given])
            except SystemExit as stop:
                return said.getvalue() + str(stop.code)
        return said.getvalue()

    def publish(self, flags):
        return transport.publish_run_config("https://hub.example.com", {"overrides": {"backend_flags": flags}}, "n")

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
                with self.assertRaises(transport.PrivateBackendOptionError) as raised:
                    self.publish(flags)
                self.assertNotIn(MARK, str(raised.exception))
                self.request.assert_not_called()

    def test_harmless_options_are_sent_as_typed(self):
        self.assertIn("stored", self.command(HARMLESS))
        self.publish(HARMLESS)
        for call in self.request.call_args_list:
            self.assertEqual(call.kwargs["payload"]["request"]["overrides"]["backend_flags"], HARMLESS)
        self.assertEqual(self.request.call_count, 2)


if __name__ == "__main__":
    unittest.main()
