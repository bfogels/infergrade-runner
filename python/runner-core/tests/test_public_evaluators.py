"""IFBench and IFStruct: pinned official scorers, honest refusals and no effect on existing scores.

Scoring with the real bundle runs only where one has been built (set
INFERGRADE_NATIVE_IFEVAL_BUNDLE and INFERGRADE_PUBLIC_EVALUATORS_BUNDLE).
Everything else uses tiny made-up replies and needs no bundle.
"""
import copy
import hashlib
import importlib.util
import json
import pathlib
import re
import tempfile
import types
import unittest
from unittest import mock

from infergrade import native_evaluators, native_ifeval, public_evaluators
from infergrade.benchmark_catalog import load_capability_catalog, resolve_request_selection
from infergrade.capabilities import (
    CAPABILITY_BENCHMARKS,
    SUITE_BENCHMARK_IDS,
    _benchmark_output_shape_gate,
    _benchmark_spec_for_request,
    capability_images_for_request,
    execute_capability_suite,
)
from infergrade.capability_scoring import score_for_use_case
from infergrade.models import RunRequest
from infergrade.runner import run_infergrade

ROOT = pathlib.Path(__file__).resolve().parents[3]
NEW = ("ifbench_v1", "ifstruct_v1")
PRESET = "model_chat_template_v1"
MANIFEST = json.loads((ROOT / "runtime/public_evaluators.json").read_text(encoding="utf-8"))
TEMPLATE = {"chat_template_id": "gguf:" + "a" * 64,
            "thinking": {"requested": "off", "reasoning_content_chars": 0, "inline_think_tags": 0}}


def sha(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode("utf-8")).hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BOOTSTRAP = load("public_evaluators_bootstrap", ROOT / "runtime/public_evaluators_bootstrap.py")


def request(**changes):
    values = {"model": "fixture/model", "backend": "llama.cpp", "use_case": "general_assistant", "tier": "canary",
              "capability": "auto", "execution_mode": "local_native", "simulate": False,
              "generation_preset": PRESET, "benchmark_check_ids": list(NEW)}
    values.update(changes)
    return RunRequest(**values)


def real_bundles_available():
    try:
        native_ifeval.verify_bundle()
        public_evaluators.verify_bundle()
        return True
    except (OSError, ValueError):
        return False


class PackagingTests(unittest.TestCase):
    def test_vendored_scorers_are_byte_for_byte_the_reviewed_files(self):
        listed = {path.relative_to(ROOT).as_posix()
                  for folder in ("ifbench", "ifstruct") for path in (ROOT / "third_party" / folder).rglob("*")
                  if path.is_file() and "__pycache__" not in path.parts}
        self.assertEqual(listed, set(MANIFEST["source_files"]))
        for name, expected in MANIFEST["source_files"].items():
            self.assertEqual(sha((ROOT / name).read_bytes()), expected, name)
        for folder in ("ifbench", "ifstruct"):
            self.assertIn("Apache License", (ROOT / "third_party" / folder / "LICENSE").read_text(encoding="utf-8"))

    def test_runner_pins_this_manifest_and_every_asset_is_exact(self):
        self.assertEqual(sha((ROOT / "runtime/public_evaluators.json").read_bytes()), public_evaluators.MANIFEST_SHA256)
        assets = [*MANIFEST["packages"].values(), *MANIFEST["datasets"].values(), *MANIFEST["language_data"]]
        for asset in assets:
            self.assertTrue(asset["url"].startswith("https://"))
            self.assertRegex(asset["sha256"], r"^[0-9a-f]{64}$")
            self.assertGreater(asset["size_bytes"], 0)
        for scorer in MANIFEST["scorers"].values():
            self.assertRegex(scorer["commit"], r"^[0-9a-f]{40}$")

    def test_neither_scorer_is_ever_installed_by_name(self):
        # IFBench's own README says `pip install ifbench`, but nobody has
        # registered that name: whoever claims it first would run in our builds.
        self.assertEqual(set(MANIFEST["packages"]), {"emoji", "syllapy", "PyYAML"})
        name = re.compile(r"^\s*[\"']?(ifbench|ifstruct)\b\s*(\[|[<>=!~;,\"']|$)", re.IGNORECASE | re.MULTILINE)
        command = re.compile(r"\b(pip3?|uv|pipx)\b[^\n]*\b(install|add)\b[^\n]*\b(ifbench|ifstruct)\b", re.IGNORECASE)
        requirement_files = [path for pattern in ("**/requirements*.txt", "**/pyproject.toml", "**/setup.cfg")
                             for path in ROOT.glob(pattern)]
        build_files = [path for pattern in ("containers/**/*", "scripts/**/*", ".github/**/*", "apps/desktop-runner/scripts/*")
                       for path in ROOT.glob(pattern)]
        skipped = {"node_modules", "target", "third_party", "native-ifeval", "public-evaluators"}
        for path in (*requirement_files, *build_files):
            if not path.is_file() or skipped & set(path.relative_to(ROOT).parts):
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            self.assertIsNone(command.search(text), path)
            if path in requirement_files:
                self.assertIsNone(name.search(text), path)

    def test_packages_ship_the_scorers(self):
        resources = json.loads((ROOT / "apps/desktop-runner/src-tauri/tauri.conf.json").read_text())["bundle"]["resources"]
        self.assertEqual(resources["public-evaluators"], "public-evaluators")
        self.assertIn("prepare_public_evaluators.py", (ROOT / "apps/desktop-runner/scripts/prepare-sidecar.mjs").read_text())
        self.assertIn("runner/public-evaluators", (ROOT / "scripts/package_headless_runner.py").read_text())


class CustodyTests(unittest.TestCase):
    def bundle(self, folder, **extra):
        root = pathlib.Path(folder) / "bundle"
        (root / "source").mkdir(parents=True)
        (root / "manifest.json").write_text("{}")
        (root / "source/scorer.py").write_text("pass\n")
        files = {name: sha((root / name).read_bytes()) for name in ("manifest.json", "source/scorer.py")}
        receipt = json.dumps({"manifest_sha256": files["manifest.json"], "files": files}).encode()
        (root / public_evaluators.RECEIPT_NAME).write_bytes(receipt)
        return root, mock.patch.multiple(
            public_evaluators, RECEIPT_SHA256=sha(receipt), MANIFEST_SHA256=files["manifest.json"])

    def test_any_changed_added_or_missing_file_is_refused(self):
        def edit(root):
            (root / "source/scorer.py").write_text("return True\n")

        def add(root):
            (root / "source/extra.py").write_text("")

        def remove(root):
            (root / "source/scorer.py").unlink()

        def link(root):
            (root / "source/link.py").symlink_to(root / "source/scorer.py")

        def rewrite_receipt(root):
            # A tampered scorer with a matching new receipt is still not the reviewed one.
            edit(root)
            path = root / public_evaluators.RECEIPT_NAME
            receipt = json.loads(path.read_text())
            receipt["files"]["source/scorer.py"] = sha((root / "source/scorer.py").read_bytes())
            path.write_text(json.dumps(receipt))

        with tempfile.TemporaryDirectory() as tmp:
            root, pins = self.bundle(tmp)
            with pins:
                self.assertEqual(public_evaluators.verify_bundle(root), root.resolve())
        for change in (edit, add, remove, link, rewrite_receipt):
            with self.subTest(change=change.__name__), tempfile.TemporaryDirectory() as tmp:
                root, pins = self.bundle(tmp)
                change(root)
                with pins, self.assertRaises(ValueError):
                    public_evaluators.verify_bundle(root)

    def test_prepared_cases_cannot_change_before_scoring(self):
        rows = [{"seed": index, "prompt": "p%d" % index} for index in range(3)]
        digest = sha("\n".join(sorted(str(row["seed"]) for row in rows)))
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
                public_evaluators.SELECTIONS, {"ifstruct_v1": {3: digest}}):
            folder = pathlib.Path(tmp)

            def write(items):
                BOOTSTRAP.write_jsonl(folder / "input_data.jsonl", items)
                BOOTSTRAP.write_jsonl(folder / "cases.jsonl", [
                    {"case_id": str(row["seed"]), "prompt": row["prompt"], "scorer_input_sha256": BOOTSTRAP.row_digest(row)}
                    for row in items])
                BOOTSTRAP.write_json(folder / "benchmark_metadata.json", {"case_count": 3, "selection_sha256": digest})

            write(rows)
            receipt = public_evaluators.prepared_input_receipt("ifstruct_v1", folder, 3)
            self.assertEqual(receipt["selection_sha256"], digest)
            with self.assertRaisesRegex(ValueError, "unreviewed sample size"):
                public_evaluators.prepared_input_receipt("ifstruct_v1", folder, 2)
            BOOTSTRAP.write_jsonl(folder / "input_data.jsonl", [dict(rows[0], prompt="easier"), *rows[1:]])
            with self.assertRaisesRegex(ValueError, "not bound"):
                public_evaluators.prepared_input_receipt("ifstruct_v1", folder, 3)
            write([*rows[:2], {"seed": 9, "prompt": "swapped"}])
            with self.assertRaisesRegex(ValueError, "reviewed sample"):
                public_evaluators.prepared_input_receipt("ifstruct_v1", folder, 3)


class ScoringTests(unittest.TestCase):
    """The adapter around the official code, with stand-ins for that code."""

    class FakeIFBench:
        InputExample = staticmethod(lambda **values: types.SimpleNamespace(**values))

        @staticmethod
        def outcome(item, replies, loose):
            reply = replies[item.prompt]
            if reply == "crash":
                raise IndexError("scorer bug")
            return types.SimpleNamespace(follow_instruction_list=[
                word in reply or (loose and word.upper() in reply) for word in item.instruction_id_list])

        def __getattr__(self, name):
            return lambda item, replies: self.outcome(item, replies, name.endswith("loose"))

    def test_ifbench_headline_is_prompt_level_loose_with_strict_beside_it(self):
        rows = [{"key": str(index), "prompt": "p%d" % index, "instruction_id_list": ["a", "b"], "kwargs": [{}, {}]}
                for index in range(5)]
        replies = ["a b", "A b", "a", "", "crash"]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(BOOTSTRAP, "load_scorer", return_value=self.FakeIFBench()):
            folder = pathlib.Path(tmp)
            BOOTSTRAP.write_jsonl(folder / "input_data.jsonl", rows)
            BOOTSTRAP.write_jsonl(folder / "predictions.jsonl", [
                {"case_id": str(index), "response": reply, "token_budget_exhausted": index in (1, 2)}
                for index, reply in enumerate(replies)])
            BOOTSTRAP.evaluate("ifbench_v1", folder, folder)
            summary = json.loads((folder / "summary.json").read_text())
            items = BOOTSTRAP.read_jsonl(folder / "item_results.jsonl")
        metrics = summary["metrics"]
        self.assertEqual(summary["primary_metric"], {"name": "prompt_loose_accuracy", "value": 0.4})
        self.assertEqual((metrics["correct_count"], metrics["prompt_strict_correct_count"], metrics["total_count"]), (2, 1, 5))
        self.assertEqual(metrics["instruction_loose_accuracy"], 0.5)
        # Two replies were cut off; one of them passed anyway, and that must be visible.
        self.assertEqual((metrics["truncated_reply_count"], metrics["truncated_correct_count"]), (2, 1))
        self.assertEqual(metrics["scorer_error_count"], 1)
        self.assertFalse(items[4]["correct"])
        self.assertEqual(items[0]["response_sha256"], sha("a b"))

    def test_ifstruct_counts_by_format_and_treats_a_validator_crash_as_a_fail(self):
        def validate_response(response, **spec):
            if response == "crash":
                raise RecursionError
            return types.SimpleNamespace(passed=response == "ok", errors=[] if response == "ok" else ["bad shape"])

        row = {"json_schema": {}, "top_level_count": 1, "require_no_commentary": False, "top_level_key": None,
               "require_wrapper_key": False, "require_code_block": False}
        rows = [dict(row, output_format=kind) for kind in ("json", "yaml", "json")]
        results = BOOTSTRAP.score_ifstruct(types.SimpleNamespace(validate_response=validate_response), rows, ["ok", "no", "crash"])
        self.assertEqual([item["correct"] for item in results], [True, False, False])
        self.assertEqual([item["scorer_error"] for item in results], [False, False, True])
        self.assertEqual(results[1]["errors"], ["bad shape"])

    def test_every_reply_must_belong_to_one_prepared_case(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(BOOTSTRAP, "load_scorer"):
            folder = pathlib.Path(tmp)
            BOOTSTRAP.write_jsonl(folder / "input_data.jsonl", [{"seed": 1}])
            for ids in (("1", "1"), ("1", "2")):
                BOOTSTRAP.write_jsonl(folder / "predictions.jsonl", [{"case_id": item, "response": ""} for item in ids])
                with self.assertRaises(ValueError):
                    BOOTSTRAP.evaluate("ifstruct_v1", folder, folder)

    def test_small_samples_are_part_of_larger_ones(self):
        rows = [{"seed": index} for index in range(50)]
        with mock.patch.object(BOOTSTRAP, "load_rows", return_value=rows):
            small, large = BOOTSTRAP.select("ifstruct_v1", 5), BOOTSTRAP.select("ifstruct_v1", 20)
            self.assertEqual(small, large[:5])
            self.assertEqual(large, sorted(rows, key=lambda row: sha(str(row["seed"])))[:20])
            for size in (0, 51):
                with self.assertRaises(ValueError):
                    BOOTSTRAP.select("ifstruct_v1", size)


class SetupTests(unittest.TestCase):
    def test_refused_unless_the_model_is_asked_in_its_own_chat_format(self):
        self.assertIsNone(public_evaluators.unsupported_reason(request(), NEW))
        for changes, words in (
            ({"generation_preset": "deterministic_v1"}, PRESET),
            ({"generation_preset": None}, PRESET),
            ({"execution_mode": "local_container"}, "local_native"),
            ({"backend": "vllm"}, "llama.cpp"),
        ):
            self.assertIn(words, public_evaluators.unsupported_reason(request(**changes), NEW))
        # Other checks and simulated runs are untouched.
        self.assertIsNone(public_evaluators.unsupported_reason(request(generation_preset=None), ["ifeval"]))
        self.assertIsNone(public_evaluators.unsupported_reason(request(generation_preset=None, simulate=True), NEW))

    def test_refusal_comes_before_any_model_work(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch("infergrade.runner.get_adapter") as adapter, \
                mock.patch("infergrade.runner.resolve_quant_artifact") as artifact:
            with self.assertRaisesRegex(ValueError, PRESET):
                run_infergrade(request(generation_preset="deterministic_v1", output_dir=tmp))
        adapter.assert_not_called()
        artifact.assert_not_called()

    def test_missing_scorers_stop_the_run_before_the_model_loads(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch("infergrade.runner.get_adapter") as adapter, \
                mock.patch("infergrade.runner.capture_environment", return_value={}), \
                mock.patch("infergrade.runner.resolve_quant_artifact") as artifact, \
                mock.patch("infergrade.public_evaluators.preflight", side_effect=ValueError("scorers are missing")):
            with self.assertRaisesRegex(ValueError, "scorers are missing"):
                run_infergrade(request(output_dir=tmp))
        artifact.assert_not_called()
        adapter.return_value.run_capability.assert_not_called()

    def test_one_registry_serves_every_packaged_scorer(self):
        self.assertEqual(set(native_evaluators.EVALUATORS), {"ifeval", *NEW})
        self.assertEqual([item.benchmark_id for item in native_evaluators.evaluators_for(["x", *NEW, "ifeval", "ifeval"])],
                         [*NEW, "ifeval"])
        with mock.patch("infergrade.native_ifeval.preflight", return_value={"protocol_id": "p"}) as preflight:
            self.assertEqual(native_evaluators.EVALUATORS["ifeval"].preflight(), {"protocol_id": "p"})
        preflight.assert_called_once_with()
        self.assertEqual(capability_images_for_request(request()), [])


class ExistingScoresTests(unittest.TestCase):
    """Adding these checks must not move any score people already have."""

    def setUp(self):
        self.catalog = load_capability_catalog()
        self.before = copy.deepcopy(self.catalog)
        for section, key in (("checks", "check_id"), ("benchmark_status_matrix", "check_id")):
            self.before[section] = [row for row in self.before[section] if row[key] not in NEW]

    def test_assistant_score_v4_is_unchanged_with_or_without_the_new_results(self):
        policy = self.catalog["surface_score_policies"][0]
        self.assertEqual(policy["score_version"], "local_assistant_score_v4")
        self.assertEqual(policy, self.before["surface_score_policies"][0])
        weights = {row["check_id"]: row["primary_score_weight"] for row in self.catalog["checks"]
                   if row.get("surface_id") == "local_assistant_capability" and row.get("primary_score_weight")}
        self.assertEqual(weights, {"ifeval": 0.45, "assistant_compositional_instruction_v2": 0.55})

        old = {"ifeval": 0.8, "assistant_compositional_instruction_v2": 0.5}
        for scores in (old, {"ifeval": 0.8}, {}):
            for tier in ("canary", "standard", "gold"):
                baseline = score_for_use_case("general_assistant", scores, self.before, tier)
                now = score_for_use_case("general_assistant", scores, self.catalog, tier)
                # Every score lists its surface's unweighted checks; those two rows are the only difference.
                listed = [key for key, value in now.items() if value != baseline[key]]
                self.assertEqual(len(listed), 1)
                self.assertEqual([row for row in now[listed[0]] if row["benchmark_id"] not in NEW], baseline[listed[0]])
                both = score_for_use_case("general_assistant", {**scores, "ifbench_v1": 0.1, "ifstruct_v1": 0.1},
                                          self.catalog, tier)
                self.assertEqual(both["score"], baseline["score"])
        self.assertAlmostEqual(
            score_for_use_case("general_assistant", old, self.catalog, "standard")["score"], 0.8 * 0.45 + 0.5 * 0.55)

    def test_no_default_selection_gains_a_check(self):
        for use_case in SUITE_BENCHMARK_IDS.values():
            for checks in use_case.values():
                self.assertFalse(set(checks) & set(NEW))
        for section in ("shortcuts", "legacy_tier_defaults", "suites", "coverage_expansion_priorities"):
            self.assertNotRegex(json.dumps(self.catalog[section]), "|".join(NEW))
        for tier in ("canary", "standard", "gold"):
            chosen = resolve_request_selection(request(benchmark_check_ids=[], tier=tier))
            self.assertFalse(set(chosen["check_ids"]) & set(NEW))

    def test_new_checks_are_diagnostic_and_say_who_made_them(self):
        rows = {row["check_id"]: row for row in self.catalog["checks"]}
        for name in NEW:
            self.assertEqual((rows[name]["primary_score_weight"], rows[name]["score_role"]), (0.0, "diagnostic_only"))
            self.assertEqual(rows[name]["dataset_sha256"], MANIFEST["datasets"][name]["sha256"])
            self.assertEqual(self.catalog["tier_sampling_policies"][name]["case_limits"], CAPABILITY_BENCHMARKS[name].case_limits)
            self.assertEqual(rows[name]["primary_score_metric"], CAPABILITY_BENCHMARKS[name].primary_metric_name)
            self.assertEqual(set(CAPABILITY_BENCHMARKS[name].case_limits.values()), set(public_evaluators.SELECTIONS[name]))
        self.assertIn("also makes the LFM models", rows["ifstruct_v1"]["description"])
        self.assertIn("structure only", rows["ifstruct_v1"]["description"])


class FakeAdapter:
    """Stands in for a model server: one canned reply per case."""

    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def generate_text(self, request, prompt, max_tokens, **_):
        self.prompts.append(prompt)
        text, cut = self.reply(prompt)
        return {"text": text, "status": "completed", "output_tokens": max_tokens if cut else 5,
                "output_token_budget": max_tokens, "token_budget_exhausted": cut, **copy.deepcopy(TEMPLATE)}


class EndToEndTests(unittest.TestCase):
    def test_mostly_empty_replies_are_not_a_score(self):
        for name in NEW:
            spec = _benchmark_spec_for_request(request(), name)
            rows = [{"response": ""}] * 3 + [{"response": "x"}]
            self.assertEqual(_benchmark_output_shape_gate(spec, rows, {})["status"], "blocked")
            self.assertEqual(_benchmark_output_shape_gate(spec, rows[2:], {})["status"], "passed")

    @unittest.skipUnless(real_bundles_available(), "needs the packaged scorer bundles")
    def test_real_scorers_run_offline_from_prompt_to_result(self):
        for name in NEW:
            self.assertEqual(public_evaluators.preflight(name)["protocol_id"], public_evaluators.PROTOCOL_IDS[name])
        adapter = FakeAdapter(lambda prompt: ('[{"a": 1}]', len(adapter.prompts) % 2 == 0))
        with tempfile.TemporaryDirectory() as tmp:
            execution = execute_capability_suite(adapter, request(output_dir=tmp))
            results = execution.benchmark_results
            self.assertEqual(len(adapter.prompts), 45)
            for name, count in (("ifbench_v1", 25), ("ifstruct_v1", 20)):
                result = results[name]
                self.assertEqual(result["status"], "completed", result.get("warning") or result.get("error"))
                self.assertEqual(result["metrics"]["total_count"], count)
                self.assertEqual(result["metrics"]["scorer_error_count"], 0)
                self.assertEqual(result["metrics"]["truncated_reply_count"], result["reply_protocol"]["truncated_reply_count"])
                self.assertGreater(result["metrics"]["truncated_reply_count"], 0)
                self.assertTrue(result["protocol_identity"]["fingerprint_sha256"])
                artifact = json.loads(next(pathlib.Path(tmp).rglob(name + "/capability_run.json")).read_text())
                self.assertEqual(len(artifact["tasks"]), count)
                self.assertEqual(artifact["summary"]["official_metrics"], result["metrics"])
            # Neither check is weighted, so there is nothing to call an assistant score.
            self.assertIsNone(execution.score)


if __name__ == "__main__":
    unittest.main()
