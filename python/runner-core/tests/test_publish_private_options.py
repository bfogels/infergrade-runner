"""A published run config holds no private value of the backend options, and no folder or model file of this machine."""
import own_folders  # noqa: F401  (first: this module's tests get folders of their own)

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from infergrade import cli, transport

MARK = "zetaquill"
PRIVATE = [
    ["--hf-token", MARK], ["--api-key=" + MARK], ["--lora", "/srv/%s/a.gguf" % MARK], ["--model-url", "https://%s.test/a.gguf" % MARK],
    ["--ctx-size 8192 --api-key " + MARK], ["--new-option", MARK], ["--" + MARK],
    ["--lora", "[redacted]"],  # copied from an uploaded result: a run would take it for a file
]
LOCAL_FILES = [  # on either system, whatever system runs this
    "/srv/%s/a.gguf", "~/%s/a.gguf", "./%s/a.gguf", "../%s/a.gguf", "%s/a.gguf", "my models/%s/a", "file:///srv/%s/a.gguf", "FILE:///srv/%s/a",
    "C:\\Users\\%s\\a.gguf", "C:/Users/%s/a.gguf", "models\\%s\\a.gguf", "..\\%s/a.gguf", "\\\\server\\%s\\a.gguf", "//server/%s/a.gguf",
    "https://user:%s@files.test/a.gguf", "https://files.test/a.gguf?key=%s",
]
LOCAL_FILES = [form % MARK for form in LOCAL_FILES]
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
        for folder in (place, "C:\\Users\\%s\\runs" % MARK, MARK, [MARK], {"path": MARK}):
            with self.subTest(output_dir=folder):
                self.assertIn("run.output_dir", self.refused(HARMLESS, run={"model": "org/model", "output_dir": folder}))
        self.refused(HARMLESS, runtime=[place])
        with self.assertRaises(transport.PrivateRunConfigError):
            transport.publish_run_config("https://hub.example.com", {"overrides": [MARK]}, "n")
        self.request.assert_not_called()

    def test_the_command_sends_no_path_of_a_model_or_its_file(self):
        for place in LOCAL_FILES:
            cases = {"artifacts.quantized_weights.filename": ["--quant-artifact", "hf://org/model/a.gguf", "--quant-artifact-filename", place]}
            if not place.startswith("https:"):  # the command cuts a key out of an address itself
                cases.update({"run.model": ["--model", place], "run.quant_artifact": ["--quant-artifact", place]})
            for field, given in cases.items():
                with self.subTest(field=field, place=place):
                    said = self.command(HARMLESS, *given)
                    self.assertIn("was not sent", said)
                    self.assertIn(field, said)
                    self.assertNotIn(MARK, said)
                    self.request.assert_not_called()

    def test_a_request_file_sends_no_path_of_a_model_or_its_file(self):
        run = {"model": "org/model", "backend": "llama.cpp", "tier": "canary"}
        for place in ("/srv/%s/a.gguf" % MARK, "C:\\Users\\%s\\a.gguf" % MARK):
            for request in ({"run": {**run, "model": place}}, {"run": {**run, "quant_artifact": place}},
                            {"run": run, "artifacts": {"quantized_weights": {"uri": place}}},
                            {"run": run, "artifacts": {"quantized_weights": {"uri": "hf://org/model/a.gguf", "filename": place}}}):
                with self.subTest(request=request), tempfile.TemporaryDirectory() as folder:
                    path = os.path.join(folder, "request.json")
                    with open(path, "w", encoding="utf-8") as handle:
                        json.dump(request, handle)
                    said = self.command([], "--request-file", path)
                    self.assertIn("was not sent", said)
                    self.assertNotIn(MARK, said)
                    self.request.assert_not_called()

    def test_a_direct_call_sends_no_path_of_a_model_or_its_file(self):
        for place in LOCAL_FILES + [{"path": MARK}, [MARK]]:
            for field in ("model", "quant_artifact"):
                with self.subTest(field=field, place=place):
                    self.assertIn("run." + field, self.refused(HARMLESS, run={"model": "org/model", field: place}))
            for field in ("uri", "filename"):
                with self.subTest(field=field, place=place):
                    self.assertIn("quantized_weights." + field, self.refused(HARMLESS, artifacts={"quantized_weights": {field: place}}))
        self.refused(HARMLESS, run={"model": "org/model"}, artifacts={"quantized_weights": {"filename": "org/model"}})
        for place in ("%s/a" % MARK, "a/%s" % MARK):  # Runner opens this as a file in a folder, unless it is the model's own name
            self.assertIn("run.quant_artifact", self.refused(HARMLESS, run={"model": "org/model", "quant_artifact": place}))
        for more in ({"run": [MARK]}, {"artifacts": [MARK]}, {"artifacts": {"quantized_weights": MARK}}):
            with self.subTest(more=more):
                self.refused(HARMLESS, **more)

    def test_a_repository_an_address_and_a_plain_name_are_sent(self):
        for model, artifact, filename in (
            ("org/model", None, None), ("model", "a.gguf", "a.gguf"), ("org/model", "org/model", None),
            ("org/model.v1-GGUF:Q4_K_M", "hf://org/model/sub/a.gguf", "a.gguf"),
            ("hf://org/model", "https://files.test/org/a.gguf", "a b.gguf"), ("https://files.test/org/model", "hf://org/model@main/a.gguf", None),
        ):
            with self.subTest(model=model, artifact=artifact):
                run, weights = {"model": model, "quant_artifact": artifact}, {"uri": artifact, "filename": filename}
                self.publish(HARMLESS, run=run, artifacts={"quantized_weights": weights})
                sent = self.request.call_args.kwargs["payload"]["request"]
                self.assertEqual((sent["run"], sent["artifacts"]["quantized_weights"]), (run, weights))

    def test_the_command_leaves_its_own_output_folder_out(self):
        self.command(HARMLESS, "--output", "/srv/%s/runs" % MARK)
        self.request.assert_called_once()
        self.assertNotIn(MARK, json.dumps(self.request.call_args.kwargs["payload"]))

    def test_a_request_without_an_output_folder_is_sent(self):
        for run in ({"model": "org/model"}, {"model": "org/model", "output_dir": None}, {"model": "org/model", "output_dir": ""}):
            with self.subTest(run=run):
                self.publish(HARMLESS, run=run)
                self.assertEqual(self.request.call_args.kwargs["payload"]["request"]["run"], run)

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
