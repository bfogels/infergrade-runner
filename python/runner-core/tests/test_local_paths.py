import own_folders  # noqa: F401  first, see there

import json
import os
import re
import shutil
import tempfile
import unittest
from unittest import mock

from infergrade import runner, transport
from infergrade.local_paths import without_local_folders
from infergrade.request import request_from_dict


class UploadedRunTests(unittest.TestCase):
    """A whole simulated run of a model file on this machine, and what would be sent of it."""

    def setUp(self):
        held = tempfile.TemporaryDirectory(prefix="Made-Up-Account-")
        self.addCleanup(held.cleanup)
        self.root = os.path.realpath(held.name)
        self.run_folder = os.path.join(self.root, "run")
        model = os.path.join(self.root, "my models", "Tiny-Q4_K_M.gguf")
        os.makedirs(os.path.dirname(model))
        with open(model, "wb") as handle:
            handle.write(b"GGUF made up")
        runner.run_infergrade(request_from_dict({
            "run": {"model": "org/model", "backend": "llama.cpp", "execution_mode": "local_container", "capability": "none",
                    "deployment_profiles": ["interactive_chat_v1"], "output_dir": self.run_folder},
            "artifacts": {"quantized_weights": {"uri": model}},
            "runtime": {"artifact_cache_dir": os.path.join(self.root, "cache"), "backend_image": "example/image:1"}}, simulate=True))
        # A simulated run asks no questions. These are the places that a real one records (capabilities.run_capability_suite).
        self.record = os.path.join(self.run_folder, "results", "interactive_chat_v1.json")
        with open(self.record, encoding="utf-8") as handle:
            record = json.load(handle)
        check = os.path.join(self.run_folder, "artifacts", "capability", "ifeval")
        record["capability"]["capability_artifacts"] = {
            "ifeval": {"benchmark_dir": check, "summary_path": os.path.join(check, "summary.json"), "capability_run_path": os.path.join(check, "capability_run.json")},
            "_summary": {"capability_summary_path": os.path.join(self.run_folder, "artifacts", "capability", "capability_summary.json")}}
        with open(self.record, "w", encoding="utf-8") as handle:
            json.dump(record, handle)

    def on_disk(self):
        with open(self.record, encoding="utf-8") as handle:
            return handle.read()

    def check(self, run_folder):
        sent = transport.bundle_payload(run_folder)
        self.assertNotIn("Made-Up-Account", json.dumps(sent))
        result = sent["results"][0]
        self.assertEqual((result["ontology"]["artifact"]["artifact_uri"], sent["summary"]["artifact_uri"]), ("Tiny-Q4_K_M.gguf",) * 2)
        self.assertEqual(result["execution"]["artifact_cache_dir"], "withheld")
        self.assertEqual(result["capability"]["capability_artifacts"], {
            "ifeval": {"benchmark_dir": "artifacts/capability/ifeval", "summary_path": "artifacts/capability/ifeval/summary.json",
                       "capability_run_path": "artifacts/capability/ifeval/capability_run.json"},
            "_summary": {"capability_summary_path": "artifacts/capability/capability_summary.json"}})

    def test_no_folder_of_this_machine_is_sent_and_the_files_on_disk_stay(self):
        before = self.on_disk()
        self.assertIn(self.root, before)
        self.check(self.run_folder)
        self.assertEqual(self.on_disk(), before)

    def test_a_run_folder_that_was_moved_is_sent_the_same_way(self):
        moved = os.path.join(self.root, "moved")
        shutil.move(self.run_folder, moved)
        self.check(moved)


class SimulatedUploadTests(unittest.TestCase):
    """The whole way from a request to what is sent, with invented folders and nothing edited by hand."""

    def setUp(self):
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(held.name)
        self.root = os.getcwd()
        self.home = os.path.join(self.root, "Made-Up Account")
        home = mock.patch.dict(os.environ, {"HOME": self.home})
        home.start()
        self.addCleanup(home.stop)
        self.model = self.file("Made-Up Account/Made-Up Team/Tiny-Q4_K_M.gguf")

    def file(self, name):
        os.makedirs(os.path.dirname(name), exist_ok=True)
        with open(name, "wb") as handle:
            handle.write(b"GGUF made up")
        return name

    def sent(self, weights, cache="cache", model="org/model", output="run", source=None, flags=()):
        runner.run_infergrade(request_from_dict({
            "run": {"model": model, "backend": "llama.cpp", "execution_mode": "local_container", "capability": "none",
                    "deployment_profiles": ["interactive_chat_v1"], "output_dir": output},
            "artifacts": {"quantized_weights": {"uri": weights}} if weights else {},
            "runtime": {"artifact_cache_dir": cache, "backend_image": "example/image:1"}, "overrides": {"backend_flags": list(flags)}},
            simulate=True, run_config_source=source))
        sent = transport.bundle_payload(output)
        self.assertNotIn("madeup", re.sub("[^a-z0-9]", "", json.dumps(sent).lower()))  # also not in small letters or inside an id
        return sent

    def addresses(self, sent):
        return sent["summary"]["artifact_uri"], sent["results"][0]["ontology"]["artifact"]["artifact_uri"]

    def test_a_model_on_this_machine_is_sent_by_its_file_name(self):
        looks_like_a_run = self.file("Made-Up Account/artifacts/capability/Made-Up Team/Tiny-Q4_K_M.gguf")
        for number, weights in enumerate((self.model, os.path.abspath(self.model), looks_like_a_run, os.path.abspath(looks_like_a_run))):
            with self.subTest(weights):
                self.assertEqual(self.addresses(self.sent(weights, output="run%d" % number)), ("Tiny-Q4_K_M.gguf",) * 2)

    def test_the_folder_of_the_model_cache_is_not_named(self):
        team = os.path.dirname(self.model)
        for number, cache in enumerate(("Made-Up", team, os.path.abspath(team), self.home)):
            with self.subTest(cache):
                sent = self.sent(self.model, cache=cache, output="run%d" % number)
                self.assertEqual(sent["results"][0]["execution"]["artifact_cache_dir"], "withheld")

    def test_a_remote_model_keeps_its_address(self):
        for number, address in enumerate(("hf://home/Repo/Tiny-Q4_K_M.gguf", "hf://users/Repo/Tiny-Q4_K_M.gguf", "https://example.com/home/ann/Tiny-Q4_K_M.gguf")):
            with self.subTest(address):
                self.assertEqual(self.addresses(self.sent(address, output="run%d" % number)), (address,) * 2)

    def test_a_repository_without_a_file_of_its_own_keeps_its_name(self):
        sent = self.sent(None)
        self.assertEqual(sent["results"][0]["ontology"]["artifact"]["artifact_uri"], "org/model")
        self.assertEqual(sent["results"][0]["ontology"]["model_family"]["publisher"], "org")

    def test_a_model_and_a_run_configuration_named_by_path_are_sent_without_folders(self):
        for number, model in enumerate((self.model, os.path.abspath(self.model))):
            with self.subTest(model):
                sent = self.sent(self.model, model=model, output="Made-Up Account/run%d" % number, source="Made-Up Account/config.json")
                result = sent["results"][0]
                self.assertEqual(result["ontology"]["checkpoint"]["upstream_model_ref"], "Tiny-Q4_K_M.gguf")
                self.assertEqual(result["configuration"]["model_source_repo"], "Tiny-Q4_K_M.gguf")
                self.assertIsNone(result["ontology"]["model_family"]["publisher"])
                self.assertEqual(result["provenance"]["run_config_source"], "config.json")

    def test_a_windows_path_is_sent_without_folders_in_every_name_made_from_it(self):
        plain = "C:\\Made-Up Team\\Plain-Q8_0.gguf"
        for number, (model, weights, name, family) in enumerate((
                ("Made-Up Team\\Tiny-Q4_K_M.gguf", "local/Plain-Q8_0.gguf", "Tiny-Q4_K_M.gguf", "Tiny-Q4_K_M.gguf"),
                ("C:\\Users\\Made-Up\\Made-Up Team\\Tiny-Q4_K_M.gguf", plain, "Tiny-Q4_K_M.gguf", "Tiny-Q4_K_M.gguf"),
                ("Made-Up-7b-x\\Tiny-3b-chat", plain, "Tiny-3b-chat", "Tiny"),  # the family's name stops before the size
                ("Made-Up\\x/Tiny-3b-chat", plain, "Tiny-3b-chat", "Tiny"),
                ("org/model", plain, "model", "model"))):
            with self.subTest(model=model, weights=weights):
                output = "run%d" % number
                sent = self.sent(weights, model=model, output=output)
                result, summary = sent["results"][0], sent["summary"]
                ontology, configuration = result["ontology"], result["configuration"]
                self.assertEqual((configuration["model_instance_name"], configuration["model_base"], ontology["checkpoint"]["checkpoint_name"],
                                  summary["checkpoint_name"]), (name, name.lower(), name, name))
                self.assertEqual((ontology["model_family"]["family_name"], summary["model_family"]), (family, family))
                self.assertEqual((configuration["quant_label"], ontology["artifact"]["artifact_filename"], ontology["quantization"]["quantization_label"]),
                                 ("Plain-Q8_0.gguf",) * 3)
                # An id keeps its digest, and what refers to it still does.
                with open(os.path.join(output, "results", "interactive_chat_v1.json"), encoding="utf-8") as handle:
                    saved = json.load(handle)["ontology"]
                subject = ontology["benchmark_subject"]
                for key, part in (("family_id", "model_family"), ("checkpoint_id", "checkpoint"), ("artifact_id", "artifact")):
                    self.assertEqual(subject[key], ontology[part][key])
                    self.assertEqual(subject[key][-11:], saved[part][key][-11:])
                self.assertEqual(summary["benchmark_subject_id"], subject["subject_id"])
                self.assertEqual(subject["subject_id"][-11:], saved["benchmark_subject"]["subject_id"][-11:])

    def test_backend_options_are_sent_without_private_values_and_other_values_are_still_told_apart(self):
        digests = set()
        for number, name in enumerate(("Made-Up One", "Made-Up Two")):
            flags = ["--ctx-size", "8192", "--api-key", name, "--lora=/srv/%s/a.gguf" % name, "--model-url", "https://%s.test/a" % name]
            output = "run%d" % number
            result = self.sent(self.model, output=output, flags=flags)["results"][0]
            self.assertEqual(result["configuration"]["backend_flags"],
                             ["--ctx-size", "8192", "--api-key", "[redacted]", "--lora=[redacted]", "--model-url", "[redacted]"])
            with open(os.path.join(output, "results", "interactive_chat_v1.json"), encoding="utf-8") as handle:
                saved = json.load(handle)
            self.assertEqual(saved["configuration"]["backend_flags"], flags)
            digest = result["ontology"]["runtime_binding"]["backend_flags_hash"]
            self.assertEqual(digest, saved["ontology"]["runtime_binding"]["backend_flags_hash"])
            digests.add(digest)
        self.assertEqual(len(digests), 2)

    def test_a_folder_with_both_separators_is_not_sent_as_the_publisher(self):
        for number, model in enumerate(("C:\\Users\\Ann\\Made-Up Team/Tiny.gguf", "C:\\Users\\Made-Up/Tiny.gguf", "C:\\Users\\Ann/Made-Up Team/Tiny.gguf",
                                        "Made-Up\\Team/Tiny.gguf", "C:\\Users\\Ann/Made-Up\\Tiny.gguf")):
            with self.subTest(model):
                family = self.sent("local/Plain-Q8_0.gguf", model=model, output="run%d" % number)["results"][0]["ontology"]["model_family"]
                self.assertEqual((family["publisher"], family["family_name"]), (None, "Tiny.gguf"))


class WithoutLocalFoldersTests(unittest.TestCase):
    def sent(self, value):
        return without_local_folders(value, "/runs/one")

    def test_what_is_no_folder_of_this_machine_stays(self):
        kept = {"artifact_uri": "hf://org/model/m.gguf", "generation_constraint_path": "llama_json_schema_v1", "capability_summary_path": None,
                "relative_path": "selected/0001", "answer": "/usr/bin/env", "source": "https://example.com/home/ann/x", "score": 0.5,
                "cases": [{"predicted": "B", "correct": True}], "note": "in /Users/Shared/models",
                "reason": "hf://users/Repo/file is not there", "model_source_repo": "local/sha256-0a"}
        self.assertEqual(self.sent(kept), kept)

    def test_a_file_is_named_without_its_folders(self):
        for given, wanted in (("/Volumes/Ann Drive/m.gguf", "m.gguf"), ("~/models/m.gguf", "m.gguf"), ("file:///Users/ann/m.gguf", "m.gguf"),
                              ("C:\\Users\\ann\\m.gguf", "m.gguf"), ("/runs/one/results/a.json", "results/a.json"),
                              ("Ann Team/notes/a.json", "a.json"), ("../ann/a.json", "a.json"),
                              ("/x/artifacts/capability/Ann/run/artifacts/capability/ifeval/a.json", "artifacts/capability/ifeval/a.json"),
                              ("D:\\old\\artifacts\\capability\\ifeval\\summary.json", "artifacts/capability/ifeval/summary.json")):
            with self.subTest(given):
                self.assertEqual(self.sent({"summary_path": given}), {"summary_path": wanted})

    def test_a_model_named_by_a_short_path_is_no_repository(self):
        for given, wanted in (("Ann/m.gguf", "m.gguf"), ("./weights", "weights"), ("C:/weights", "weights"), ("org/model", "org/model")):
            with self.subTest(given):
                self.assertEqual(self.sent({"upstream_model_ref": given, "artifact_uri": given}), {"upstream_model_ref": wanted, "artifact_uri": wanted})

    def test_a_name_that_is_not_made_from_the_windows_path_stays(self):
        kept = {"family_name": "Tiny", "family_id": "fam_tiny_0123456789", "tokenizer_id": "tiny_default", "answer": "a\\b", "verdict": "Ann"}
        for reference in ({"artifact_uri": "Tiny-7b-x\\m.gguf"}, {"upstream_model_ref": "\\"}, {"upstream_model_ref": "Ann-7b-x\\m.gguf"},
                          {"artifact_uri": "hf://org/model/Q4\\m.gguf", "artifact_filename": "m.gguf"}):
            with self.subTest(reference):
                sent = self.sent({**kept, **reference})
                self.assertEqual({key: sent[key] for key in kept}, kept)

    def test_a_publisher_that_is_no_folder_of_the_model_stays(self):
        given = {"checkpoint": {"upstream_model_ref": "C:\\Users\\Ann\\Team/Tiny.gguf"}, "model_family": {"publisher": "org"}}
        self.assertEqual(self.sent(given)["model_family"], {"publisher": "org"})

    def test_a_remote_name_with_a_backslash_stays(self):
        kept = {"upstream_model_ref": "hf://org/Q4\\m", "checkpoint_name": "Q4\\m", "checkpoint_id": "ckpt_q4_m_0123456789"}
        self.assertEqual(self.sent(kept), kept)

    def test_only_evidence_of_the_run_is_looked_for_in_a_moved_run_folder(self):
        self.assertEqual(self.sent({"log_path": "/x/artifacts/capability/Ann/a.log"}), {"log_path": "a.log"})

    def test_a_folder_outside_the_run_is_not_named(self):
        self.assertEqual(self.sent({"benchmark_dir": "/Volumes/Ann", "output_dir": "/runs/one", "log_dir": "/runs/one/logs", "work_dir": "Ann"}),
                         {"benchmark_dir": "withheld", "output_dir": "withheld", "log_dir": "logs", "work_dir": "withheld"})

    def test_an_account_in_a_sentence_or_an_option_is_left_out(self):
        for given, wanted in (("cannot open /Users/ann/x.jinja: no such file", "cannot open ~/x.jinja: no such file"),
                              ("--chat-template-file=/home/ann/x.jinja", "--chat-template-file=~/x.jinja"), ("C:\\Users\\ann\\x is missing", "~\\x is missing"),
                              ('--chat-template-file="/Users/Ann Example/t.jinja"', '--chat-template-file="~/t.jinja"'),
                              ("not found at C:\\Users\\Ann O'Example\\t.jinja", "not found at ~\\t.jinja"), ("in '/home/Ann Example'", "in '~'"),
                              ("file:///Users/ann/t.jinja and hf://home/Repo/f", "file:~/t.jinja and hf://home/Repo/f"),
                              (os.path.expanduser("~") + "/x is missing", "~/x is missing")):
            with self.subTest(given):
                self.assertEqual(self.sent({"error": given}), {"error": wanted})


if __name__ == "__main__":
    unittest.main()
