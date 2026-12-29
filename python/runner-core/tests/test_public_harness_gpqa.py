"""GPQA Diamond in the public benchmark lane: where its questions come from, and what its panels hold.

Needs nothing but this checkout. The archive here is a stand-in with made-up contents and a password of its own.
test_public_harness_real.py runs the pinned harness on the real questions.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import base64
import hashlib
from pathlib import Path
import re
import tempfile
import unittest
from unittest import mock

from infergrade import public_harness as lane
from infergrade import public_harness_documents as documents
from infergrade import public_harness_gpqa as gpqa

PANELS = ("gpqa-diamond-50-v1", "gpqa-diamond-100-v1", "gpqa-diamond-198-v1")
# One file, dataset/gpqa_diamond.csv, in an archive with the password "not-the-real-one". Python can read such an archive and cannot write one.
ARCHIVE = base64.b64decode(
    "UEsDBBQACQAIACJvmF05SjfNPAAAADQAAAAYAAAAZGF0YXNldC9ncHFhX2RpYW1vbmQuY3N2nyMBfwt/yMT+yvZ39Z+PUAR8oPr+eNPPP21KKhP2I49lzyPgO0xgdYj0niAVaEyu5Q6hd5EjbWazsIXw"
    "UEsHCDlKN808AAAANAAAAFBLAQIeAxQACQAIACJvmF05SjfNPAAAADQAAAAYAAAAAAAAAAEAAACkgQAAAABkYXRhc2V0L2dwcWFfZGlhbW9uZC5jc3ZQSwUGAAAAAAEAAQBGAAAAggAAAAAA")
INSIDE = b"Record ID,Question\nrec-stand-in,not a real question\n"


class PinTests(unittest.TestCase):
    def test_the_questions_come_from_their_authors_archive_at_a_fixed_commit(self):
        pin, data = lane.load_pins()["scorers"]["gpqa_diamond"], lane.load_panel("gpqa-diamond-198-v1")["dataset"]
        self.assertEqual((pin["harness"], pin["repository"], pin["license"], pin["on_request"]), ("inspect", "https://github.com/idavidrein/gpqa", "CC-BY-4.0", True))
        self.assertEqual(pin["base_url"], "https://raw.githubusercontent.com/idavidrein/gpqa/%s/" % pin["commit"])
        self.assertRegex(pin["commit"], r"\A[0-9a-f]{40}\Z")
        # The panel names the same archive, so `prepare --panel` fetches it and the capability index run does so by itself.
        self.assertEqual(pin["files"], {data["file"]: {"sha256": data["sha256"], "size_bytes": data["size_bytes"]}})
        self.assertEqual((data["published_as"], data["license"], data["rows"]), ("idavidrein/gpqa@" + pin["commit"], pin["license"], 198))
        self.assertEqual(lane.data_pin(lane.load_panel("gpqa-diamond-50-v1")), data)
        # No plain copy of the questions is fetched: not the one the harness would download, and not the mirrors of the gated dataset.
        text = (lane._resources() / "harnesses.json").read_text() + "".join((lane._resources() / "panels" / (name + ".json")).read_text() for name in PANELS)
        for elsewhere in ("simple-evals", "modelscope", "huggingface.co/datasets/Idavidrein", "huggingface.co/datasets/idavidrein"):
            self.assertNotIn(elsewhere, text)

    def test_the_panels_hold_ids_and_digests_and_no_question_or_answer(self):
        whole = lane._load(lane._resources() / "panels" / "gpqa-diamond-198-v1.json")
        self.assertEqual(set(whole), {"schema_version", "panel_id", "benchmark", "harness", "task", "task_args", "dataset", "selection_rule", "stratum_key", "floor",
                                      "item_ids", "strata", "item_sha256", "sent_sha256"})
        self.assertEqual((whole["benchmark"], whole["harness"], whole["task"], whole["task_args"]),
                         ("gpqa_diamond", "inspect", "inspect_evals/gpqa_diamond", {"cot": True, "shuffle_choices": 42}))
        self.assertEqual([len(whole[key]) for key in ("item_ids", "strata", "item_sha256", "sent_sha256")], [198] * 4)
        self.assertEqual([len(set(whole[key])) for key in ("item_ids", "item_sha256", "sent_sha256")], [198] * 3)
        for item, stratum, loaded, sent in zip(whole["item_ids"], whole["strata"], whole["item_sha256"], whole["sent_sha256"]):
            self.assertRegex(item, r"\Arec[0-9A-Za-z]{14}\Z")
            self.assertIn(stratum, ("Biology", "Chemistry", "Physics"))
            self.assertRegex(loaded + sent, r"\A[0-9a-f]{128}\Z")
        self.assertEqual({name: whole["strata"].count(name) for name in sorted(set(whole["strata"]))}, {"Biology": 19, "Chemistry": 93, "Physics": 86})
        for name in PANELS[:2]:
            self.assertEqual(set(lane._load(lane._resources() / "panels" / (name + ".json"))), {"schema_version", "panel_id", "first_of", "count", "selection_rule", "floor"})

    def test_the_order_is_a_hash_of_the_ids_and_the_smaller_panels_are_its_start(self):
        whole = lane.load_panel("gpqa-diamond-198-v1")
        self.assertEqual(whole["item_ids"], sorted(whole["item_ids"], key=lambda item: hashlib.sha256(("gpqa-diamond-v1:" + item).encode()).hexdigest()))
        for name, count in zip(PANELS, (50, 100, 198)):
            panel = lane.load_panel(name)
            for key in ("item_ids", "strata", "item_sha256", "sent_sha256"):
                self.assertEqual(panel[key], whole[key][:count], (name, key))
            # Every question offers four choices, so guessing scores a quarter on any part of the set.
            self.assertEqual(panel["floor"], 0.25)
            self.assertEqual({key: panel[key] for key in ("benchmark", "harness", "task", "task_args", "dataset", "stratum_key")},
                             {key: whole[key] for key in ("benchmark", "harness", "task", "task_args", "dataset", "stratum_key")})

    def test_it_is_scored_like_the_other_panels_of_single_questions(self):
        self.assertEqual(lane.METRICS[gpqa.BENCHMARK], lane.METRICS["mmlu_pro"])
        self.assertNotIn(gpqa.BENCHMARK, lane.DIAGNOSTIC)
        self.assertNotIn(gpqa.BENCHMARK, lane._OWN)  # read by the same code as MMLU-Pro and BBEH
        self.assertIn(gpqa.BENCHMARK, documents.SEVERAL_AT_ONCE)
        self.assertEqual(lane.validate_request({
            "request_version": lane.REQUEST_VERSION, "panel": "gpqa-diamond-50-v1", "protocol": "paired_v1", "concurrency": 4,
            "model": {"label": "m", "path": "/m.gguf", "sha256": "0" * 64},
            "server": {"mode": "managed", "binary": "/s", "binary_sha256": "0" * 64, "context_tokens": 8192, "gpu_layers": 99},
            "limits": {"output_tokens_per_item": 2048, "total_output_tokens": 60000, "wall_seconds": 3600, "request_timeout_seconds": 600}})["concurrency"], 4)
        self.assertEqual(documents.with_load({"concurrency": 4}, lane.load_panel("gpqa-diamond-50-v1"))[1], None)


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.home, self.folder = Path(temporary.name) / "home", Path(temporary.name) / "run"
        self.archive = self.home / "scorers/gpqa_diamond/dataset.zip"
        self.archive.parent.mkdir(parents=True)
        self.folder.mkdir()
        self.archive.write_bytes(ARCHIVE)
        self.panel = {"panel_id": "stand-in-v1", "benchmark": "gpqa_diamond", "harness": "inspect", "dataset": {
            "file": "dataset.zip", "sha256": hashlib.sha256(ARCHIVE).hexdigest(), "size_bytes": len(ARCHIVE), "member": "dataset/gpqa_diamond.csv",
            "member_sha256": hashlib.sha256(INSIDE).hexdigest(), "password": "not-the-real-one"}}

    def test_the_file_is_put_where_the_task_looks_and_each_question_is_asked_once(self):
        self.assertEqual(gpqa.questions(self.home, self.panel), INSIDE)
        self.assertEqual(gpqa.verified(self.home, self.panel), {"epochs": 1, "questions_sha256": hashlib.sha256(INSIDE).hexdigest()})
        placed = self.folder / "inspect_evals/gpqa/gpqa_diamond.csv"
        placed.parent.mkdir(parents=True)
        placed.write_bytes(b"left by an earlier attempt")
        self.assertEqual(gpqa.environment(self.home, self.folder, self.panel),
                         {"INSPECT_EVALS_CACHE_DIR": str(self.folder / "inspect_evals"), "INSPECT_EVAL_EPOCHS": "1"})
        self.assertEqual(placed.read_bytes(), INSIDE)
        self.assertEqual(self.archive.read_bytes(), ARCHIVE, "the prepared archive is only read")

    def test_a_missing_or_damaged_archive_is_refused_with_the_way_to_fetch_it(self):
        self.archive.write_bytes(ARCHIVE + b"x")
        with self.assertRaisesRegex(lane.HarnessError, "damaged; run `infergrade public-benchmark prepare --panel stand-in-v1`"):
            gpqa.verified(self.home, self.panel)
        self.archive.unlink()
        for call in (lambda: gpqa.verified(self.home, self.panel), lambda: gpqa.environment(self.home, self.folder, self.panel)):
            with self.assertRaisesRegex(lane.HarnessError, "not here yet; run `infergrade public-benchmark prepare --panel stand-in-v1`"):
                call()
        self.assertFalse((self.folder / "inspect_evals").exists())

    def test_another_password_file_or_content_is_refused(self):
        for change in ({"password": "another"}, {"member": "dataset/gpqa_main.csv"}, {"member_sha256": "0" * 64}):
            with self.subTest(change), self.assertRaisesRegex(lane.HarnessError, "does not hold the pinned questions"):
                gpqa.questions(self.home, dict(self.panel, dataset=dict(self.panel["dataset"], **change)))
        not_an_archive = dict(self.panel, dataset=dict(self.panel["dataset"], sha256=hashlib.sha256(b"text").hexdigest()))
        self.archive.write_bytes(b"text")
        with self.assertRaisesRegex(lane.HarnessError, "does not hold the pinned questions"):
            gpqa.questions(self.home, not_an_archive)

    def test_the_lane_checks_the_questions_before_a_run_and_names_them_in_its_identity(self):
        installed = {"name": "inspect", "packages": [], "lock_sha256": "l"}
        other = {"panel_id": "other-v1", "benchmark": "mmlu_pro", "harness": "inspect"}
        with mock.patch.object(lane, "verify_prepared", return_value=installed):
            self.assertEqual(lane._verified(self.home, {}, self.panel, self.home),
                             {**installed, "epochs": 1, "questions_sha256": hashlib.sha256(INSIDE).hexdigest()})
            self.assertEqual(lane._verified(self.home, {}, other, self.home), installed)
            self.archive.unlink()
            with self.assertRaisesRegex(lane.HarnessError, "prepare --panel stand-in-v1"):
                lane._verified(self.home, {}, self.panel, self.home)
            self.assertEqual(lane._verified(self.home, {}, other, self.home), installed, "other panels do not need the archive")
        self.archive.write_bytes(ARCHIVE)
        ours, theirs = (lane._inspect_env(self.home, panel, "http://127.0.0.1:1/v1", self.folder) for panel in (self.panel, other))
        self.assertEqual({key: ours[key] for key in set(ours) - set(theirs)},
                         {"INSPECT_EVALS_CACHE_DIR": str(self.folder / "inspect_evals"), "INSPECT_EVAL_EPOCHS": "1"})
        self.assertEqual({key: ours[key] for key in theirs}, theirs)

    def test_the_code_that_places_the_questions_is_part_of_a_gpqa_runs_identity_only(self):
        request = {"protocol": "paired_v1", "server": {"mode": "attach", "url": "http://127.0.0.1:1/v1"}, "model": {"label": "m"},
                   "limits": {"output_tokens_per_item": 9, "request_timeout_seconds": 5}}
        seen = []
        with mock.patch.object(lane, "_sha256_file", side_effect=lambda path: seen.append(Path(path).name) or "0" * 64):
            for panel in (self.panel, {"panel_id": "other-v1", "benchmark": "mmlu_pro", "harness": "inspect"}):
                lane._identity(request, panel, {}, None)
        self.assertEqual(seen, ["public_harness.py", "public_harness_inspect.py", "public_harness_gpqa.py", "public_harness.py", "public_harness_inspect.py"])


class TextTests(unittest.TestCase):
    def test_the_module_holds_no_prompt_parser_or_scorer(self):
        code = Path(gpqa.__file__).read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"ANSWER|prompt_template|def (score|parse|grade)|re\.(search|match|findall)", code))


if __name__ == "__main__":
    unittest.main()
