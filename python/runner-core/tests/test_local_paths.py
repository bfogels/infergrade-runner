import own_folders  # noqa: F401  first, see there

import json
import os
import shutil
import tempfile
import unittest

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
        self.assertEqual(result["execution"]["artifact_cache_dir"], "cache")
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


class WithoutLocalFoldersTests(unittest.TestCase):
    def sent(self, value):
        return without_local_folders(value, "/runs/one")

    def test_what_is_no_folder_of_this_machine_stays(self):
        kept = {"artifact_uri": "hf://org/model/m.gguf", "generation_constraint_path": "llama_json_schema_v1", "capability_summary_path": None,
                "relative_path": "selected/0001", "answer": "/usr/bin/env", "source": "https://example.com/home/ann/x", "score": 0.5,
                "cases": [{"predicted": "B", "correct": True}], "note": "in /Users/Shared/models"}
        self.assertEqual(self.sent(kept), kept)

    def test_a_file_is_named_without_its_folders(self):
        for given, wanted in (("/Volumes/Ann Drive/m.gguf", "m.gguf"), ("~/models/m.gguf", "m.gguf"), ("file:///Users/ann/m.gguf", "m.gguf"),
                              ("C:\\Users\\ann\\m.gguf", "m.gguf"), ("/runs/one/results/a.json", "results/a.json"),
                              ("D:\\old\\artifacts\\capability\\ifeval\\summary.json", "artifacts/capability/ifeval/summary.json")):
            with self.subTest(given):
                self.assertEqual(self.sent({"summary_path": given}), {"summary_path": wanted})

    def test_an_account_in_a_sentence_or_an_option_is_left_out(self):
        for given, wanted in (("cannot open /Users/ann/x.jinja: no such file", "cannot open ~/x.jinja: no such file"),
                              ("--chat-template-file=/home/ann/x.jinja", "--chat-template-file=~/x.jinja"), ("C:\\Users\\ann\\x is missing", "~\\x is missing"),
                              (os.path.expanduser("~") + "/x is missing", "~/x is missing")):
            with self.subTest(given):
                self.assertEqual(self.sent({"error": given, "backend_flags": [given]}), {"error": wanted, "backend_flags": [wanted]})


if __name__ == "__main__":
    unittest.main()
