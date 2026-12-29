"""IFBench and IFStruct: pinned official scorers, honest refusals and no effect on existing scores.

Scoring with the real bundle runs only where one has been built (set
INFERGRADE_NATIVE_IFEVAL_BUNDLE and INFERGRADE_PUBLIC_EVALUATORS_BUNDLE).
Everything else uses tiny made-up replies and needs no bundle.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import copy
import hashlib
import importlib.util
import io
import json
import os
import pathlib
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import textwrap
import time
import types
import unittest
from contextlib import ExitStack
from unittest import mock

from infergrade import native_evaluators, native_ifeval, public_evaluators
from infergrade.adapters.llama_cpp import LlamaCppAdapter
from infergrade.artifacts import ResolvedArtifact
from infergrade.benchmark_catalog import load_capability_catalog, resolve_request_selection
from infergrade.capabilities import (
    CAPABILITY_BENCHMARKS,
    SUITE_BENCHMARK_IDS,
    _benchmark_output_shape_gate,
    _benchmark_spec_for_request,
    capability_images_for_request,
    execute_capability_suite,
)
from infergrade.capability_calibration import extract_calibration_observations, load_json_documents
from infergrade.capability_scoring import score_for_use_case
from infergrade.models import DeploymentExecution, FidelityExecution, RunRequest
from infergrade.paired_compare import compare_runs
from infergrade.runner import run_infergrade

ROOT = pathlib.Path(__file__).resolve().parents[3]
NEW = ("ifbench_v1", "ifstruct_v1")
PRESET = "model_chat_template_v1"
MANIFEST = json.loads((ROOT / "runtime/public_evaluators.json").read_text(encoding="utf-8"))
TEMPLATE = {"chat_template_id": "gguf:" + "a" * 64,
            "thinking": {"requested": "off", "reasoning_content_chars": 0, "inline_think_tags": 0}}


DEPLOYMENT = {
    "ttft_p50_ms": 100.0, "ttft_p95_ms": 110.0, "latency_p50_ms": 400.0, "latency_p95_ms": 450.0,
    "decode_tokens_per_second_p50": 50.0, "decode_tokens_per_second_p95": 48.0, "request_throughput_per_minute": 150.0,
    "peak_vram_mb": 0.0, "load_time_ms": 250.0, "oom_or_failure_rate": 0.0, "deployment_confidence": 0.5}


def sha(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode("utf-8")).hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reasoning_rule():
    """Make the vendored rule importable as `ifstruct.validator` without that module's YAML dependency."""
    source = (ROOT / "third_party/ifstruct/ifstruct/validator.py").read_text(encoding="utf-8")
    body = source[source.index("def remove_thinking_tags"):source.index("@dataclass\nclass FieldCheck")]
    validator = types.ModuleType("ifstruct.validator")
    validator.re = re
    exec(compile(body, "validator.py", "exec"), validator.__dict__)
    return mock.patch.dict(sys.modules, {"ifstruct": types.ModuleType("ifstruct"), "ifstruct.validator": validator})


BOOTSTRAP = load("public_evaluators_bootstrap", ROOT / "runtime/public_evaluators_bootstrap.py")


def request(**changes):
    values = {"model": "fixture/model", "backend": "llama.cpp", "use_case": "general_assistant",
              "tier": "canary", "tier_was_explicit": True, "capability": "auto", "execution_mode": "local_native", "simulate": False,
              "generation_preset": PRESET, "benchmark_check_ids": list(NEW)}
    values.update(changes)
    return RunRequest(**values)


def write_model(folder):
    """The smallest model file with a chat template; returns its path and template id."""
    key, text = b"tokenizer.chat_template", b"{{ messages[0].content }}"
    path = pathlib.Path(folder) / "model.gguf"
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", len(key)) + key
                     + struct.pack("<IQ", 8, len(text)) + text)
    return path, "gguf:" + sha(text)


def real_bundles_available():
    if os.environ.get("INFERGRADE_REQUIRE_SCORER_BUNDLES"):
        return True  # CI builds both bundles, so a missing one must fail there, not skip.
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
        def add_folder(root):
            (root / "source/.nltk_data").mkdir()

        for change in (edit, add, add_folder, remove, link, rewrite_receipt):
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
        scorer = types.SimpleNamespace(validate_response=validate_response)
        results = [BOOTSTRAP.score_ifstruct(scorer, item, reply) for item, reply in zip(rows, ["ok", "no", "crash"])]
        self.assertEqual([item["correct"] for item in results], [True, False, False])
        self.assertEqual([item["scorer_error"] for item in results], [False, False, True])
        self.assertEqual(results[1]["errors"], ["bad shape"])

    def test_tagged_reasoning_is_removed_before_ifbench_scores_the_answer(self):
        with reasoning_rule():
            for reply, answer in (
                ("<think></think>\n\ngood", "good"), ("<think>a plan</think>good", "good"),
                ("plan</think> good", "good"), ("[THINK]plan[/THINK]good", "good"), ("good <think>never closed", "good"),
                # Without a tag nothing is touched, spaces and all.
                (" good \n", " good \n"), ("I think so. [thinking]", "I think so. [thinking]"), ("", ""),
            ):
                self.assertEqual(BOOTSTRAP.without_reasoning(reply), answer, reply)
            row = {"key": "1", "prompt": "p", "instruction_id_list": ["plan"], "kwargs": [{}]}
            result = BOOTSTRAP.score_ifbench(self.FakeIFBench(), row, "<think>plan</think>good")
        self.assertEqual((result["correct"], result["reasoning_removed"]), (False, True))
        # The rule is part of what identifies a result; IFStruct's validator does this itself.
        self.assertEqual(public_evaluators.REPLY_PREPARATION,
                         {"ifbench_v1": "remove_tagged_reasoning_v1", "ifstruct_v1": "none"})
        readme = (ROOT / "third_party/ifbench/README.md").read_text(encoding="utf-8")
        self.assertIn("extract the answer without the reasoning chains", readme)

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


class StallTests(unittest.TestCase):
    """A reply that hangs the official code costs itself, not the other replies."""

    SCORER = """
        import json, pathlib, sys, time
        output = pathlib.Path(sys.argv[1]); hangs = sys.argv[2].split(",")
        progress = output / "item_progress.jsonl"
        done = [json.loads(line).get("case_id") for line in progress.read_text().splitlines()]
        with progress.open("a") as stream:
            if "start" in hangs: time.sleep(60)
            stream.write('{"ready": true}\\n'); stream.flush()
            for line in (output / "cases.jsonl").read_text().splitlines():
                case = json.loads(line)["case_id"]
                if case in done: continue
                if case in hangs: stream.write('{"case_id": "half'); stream.flush(); time.sleep(60)
                stream.write(json.dumps({"case_id": case}) + "\\n"); stream.flush()
        sys.exit(3 if "fail" in hangs else 0)
    """

    def evaluate(self, hangs, **limits):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        output = pathlib.Path(folder.name)
        (output / "scorer.py").write_text(textwrap.dedent(self.SCORER))
        BOOTSTRAP.write_jsonl(output / "cases.jsonl", [{"case_id": str(index)} for index in range(5)])
        values = {"STARTUP_SECONDS": 20.0, "REPLY_SECONDS": 0.6, "TOTAL_SECONDS": 40.0, **limits}
        with mock.patch.multiple(public_evaluators, **values), mock.patch(
                "infergrade.native_ifeval._command",
                return_value=[sys.executable, str(output / "scorer.py"), str(output), hangs]):
            public_evaluators._evaluate(output, {}, output, "ifstruct_v1", output)
        return [item for item in BOOTSTRAP.read_jsonl(output / "item_progress.jsonl") if "case_id" in item]

    def test_the_rest_are_still_scored_exactly_once(self):
        items = self.evaluate("1,3")
        self.assertEqual([item["case_id"] for item in items], ["0", "1", "2", "3", "4"])
        self.assertEqual([item["case_id"] for item in items if item.get("timed_out")], ["1", "3"])

    def test_failures_are_bounded_and_quote_no_paths_or_commands(self):
        for hangs, limits, expected in (
            ("start", {"STARTUP_SECONDS": 0.4}, "did not finish in time"),
            ("1", {"REPLY_SECONDS": 30.0, "TOTAL_SECONDS": 0.8}, "did not finish in time"),
            ("fail", {}, "failed"),
        ):
            with self.subTest(hangs=hangs, limits=limits):
                started = time.monotonic()
                with self.assertRaises(RuntimeError) as caught:
                    self.evaluate(hangs, **limits)
                self.assertLess(time.monotonic() - started, 15)
                self.assertEqual(str(caught.exception), "packaged IFStruct validator %s; no score was accepted" % expected)

    def test_other_evaluator_timeouts_also_quote_no_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = pathlib.Path(tmp)
            (folder / "bootstrap.py").write_text("import time; time.sleep(60)")
            with self.assertRaises(RuntimeError) as caught:
                native_ifeval._execute(folder, {"executable": sys.executable}, [], timeout=0.4)
        self.assertEqual(str(caught.exception), "packaged native IFEval evaluator did not finish in time; no score was accepted")
        self.assertIsNone(caught.exception.__cause__)

    def test_a_stalled_reply_is_reported_as_one_when_scoring_resumes(self):
        rows = [{"key": str(index), "prompt": "p%d" % index, "instruction_id_list": ["good"], "kwargs": [{}]}
                for index in range(3)]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
                BOOTSTRAP, "load_scorer", return_value=ScoringTests.FakeIFBench()):
            folder = pathlib.Path(tmp)
            BOOTSTRAP.write_jsonl(folder / "input_data.jsonl", rows)
            BOOTSTRAP.write_jsonl(folder / "predictions.jsonl", [
                {"case_id": str(index), "response": "good"} for index in range(3)])
            BOOTSTRAP.write_jsonl(folder / "item_progress.jsonl", [{"case_id": "1", "timed_out": True}])
            BOOTSTRAP.evaluate("ifbench_v1", folder, folder)
            metrics = json.loads((folder / "summary.json").read_text())["metrics"]
        self.assertEqual((metrics["correct_count"], metrics["scorer_error_count"], metrics["scorer_timeout_count"]), (2, 1, 1))


class ParentTests(unittest.TestCase):
    """The scorer must not outlive Runner."""

    CHILD = """
        import importlib.util, pathlib, sys, time
        spec = importlib.util.spec_from_file_location("bootstrap", sys.argv[1])
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        module.exit_with_parent(float(sys.argv[2]))
        pathlib.Path(sys.argv[3]).write_text("started")
        while True: time.sleep(0.05)
    """

    def start(self, seconds):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        started = pathlib.Path(folder.name) / "started"
        child = subprocess.Popen(
            [sys.executable, "-c", textwrap.dedent(self.CHILD), str(ROOT / "runtime/public_evaluators_bootstrap.py"),
             str(seconds), str(started)], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(lambda: (child.poll() is None and child.kill(), child.wait(), child.stdin.close()))
        deadline = time.monotonic() + 20
        while not started.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertTrue(started.exists())
        return child

    def test_scorer_ends_when_the_pipe_to_runner_closes(self):
        child = self.start(60)
        time.sleep(0.3)
        self.assertIsNone(child.poll())
        child.stdin.close()
        self.assertEqual(child.wait(timeout=10), 70)

    def test_scorer_ends_at_the_total_limit_even_while_runner_waits(self):
        self.assertNotEqual(self.start(1).wait(timeout=15), 0)

    @unittest.skipUnless(os.name == "posix", "sends a POSIX signal")
    def test_stopping_runner_mid_score_leaves_no_scorer_behind(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = pathlib.Path(tmp)
            BOOTSTRAP.write_jsonl(folder / "cases.jsonl", [{"case_id": "1"}])
            (folder / "scorer.py").write_text(textwrap.dedent(self.CHILD).replace(
                'write_text("started")', "write_text(str(__import__('os').getpid()))"))
            runner = subprocess.Popen([sys.executable, "-c", textwrap.dedent("""
                import pathlib, sys
                from unittest import mock
                from infergrade import public_evaluators as evaluators
                folder, bootstrap = pathlib.Path(sys.argv[1]), sys.argv[2]
                command = [sys.executable, str(folder / "scorer.py"), bootstrap, "60", str(folder / "pid")]
                with mock.patch("infergrade.native_ifeval._command", return_value=command):
                    evaluators._evaluate(folder, {}, folder, "ifstruct_v1", folder)
            """), str(folder), str(ROOT / "runtime/public_evaluators_bootstrap.py")],
                env={**os.environ, "PYTHONPATH": str(ROOT / "python/runner-core/src")})
            self.addCleanup(lambda: runner.poll() is None and runner.kill())
            deadline = time.monotonic() + 30
            while not (folder / "pid").exists() or not (folder / "pid").read_text():
                self.assertLess(time.monotonic(), deadline)
                time.sleep(0.02)
            scorer = int((folder / "pid").read_text())
            runner.terminate()
            runner.wait(timeout=10)
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                try:
                    os.kill(scorer, 0)
                except ProcessLookupError:
                    return
                time.sleep(0.05)
            os.kill(scorer, 9)
            self.fail("the scorer outlived Runner")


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


class FullRunTests(unittest.TestCase):
    """The whole run_infergrade path with the real adapter; only the model server and the scorers' data are made up."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = pathlib.Path(folder.name)
        self.crash_on = self.fail_on = self.only_thinking = None
        self.model, self.template_id = write_model(self.folder)
        self.rows = {
            "ifbench_v1": [{"key": str(index), "prompt": "bench %d" % index, "instruction_id_list": ["good"],
                            "kwargs": [{}]} for index in range(25)],
            "ifstruct_v1": [{"seed": index, "prompt": "struct %d" % index, "json_schema": {}, "top_level_count": 1,
                             "require_no_commentary": False, "output_format": "json", "top_level_key": None,
                             "require_wrapper_key": False, "require_code_block": False} for index in range(20)]}

    def run_evaluator(self, benchmark_id, command, output_dir, limit=None, expected_identity=None):
        output = pathlib.Path(output_dir)
        scorer = ScoringTests.FakeIFBench() if benchmark_id == "ifbench_v1" else types.SimpleNamespace(
            validate_response=lambda response, **_: types.SimpleNamespace(passed=response == "good", errors=[]))
        with mock.patch.object(BOOTSTRAP, "load_rows", side_effect=self.rows.get), \
                mock.patch.object(BOOTSTRAP, "load_scorer", return_value=scorer):
            if command == "prepare":
                BOOTSTRAP.prepare(benchmark_id, output, limit)
            else:
                BOOTSTRAP.evaluate(benchmark_id, output, output)
        return {"protocol_id": public_evaluators.PROTOCOL_IDS[benchmark_id], "bundle_receipt_sha256": "b" * 64}

    def mmlu_container(self, _image, folder, args):
        folder = pathlib.Path(folder)
        if args[0] == "prepare":
            BOOTSTRAP.write_jsonl(folder / "cases.jsonl", [
                {"case_id": "m%d" % index, "task_id": "m%d" % index, "answer": "A", "category": "math",
                 "prompt": "Answer the following multiple-choice question.\n\nQuestion %d?\nA. yes\nB. no\nFinal answer letter:" % index} for index in range(25)])
            BOOTSTRAP.write_json(folder / "benchmark_metadata.json", {"case_count": 25, "selection_sha256": "c" * 64})
            return
        BOOTSTRAP.write_json(folder / "summary.json", {
            "benchmark_id": "mmlu_pro_reference_v1", "status": "completed", "case_count": 25,
            "scoring_policy": "exact_multiple_choice_letter_accuracy_v4",
            "primary_metric": {"name": "accuracy", "value": 1.0}, "metrics": {"correct_count": 25, "total_count": 25}})

    def reply(self, http_request, *_args, **_kwargs):
        prompt = json.loads(http_request.data)["messages"][-1]["content"]
        crash = prompt == self.crash_on
        if prompt == self.fail_on:
            raise RuntimeError("server went away")
        if self.only_thinking and prompt.startswith("bench"):
            field = {"hidden": "reasoning_content", "inline": "content"}[self.only_thinking]
            return io.BytesIO(b"data: " + json.dumps({"choices": [
                {"delta": {field: "<think>going round in circles"}, "finish_reason": "length"}]}).encode() + b"\ndata: [DONE]\n")
        if prompt == "bench 3":  # All of the budget goes to thinking the server keeps out of the answer.
            events = [{"delta": {"reasoning_content": "hmm " * 50}}, {"delta": {}, "finish_reason": "length"}]
        else:
            events = [{"delta": {"content": "A" if "answer letter" in prompt else "crash" if crash else "good"}},
                      {"delta": {}, "finish_reason": "length" if prompt == "struct 4" else "stop"}]
        return io.BytesIO(b"".join(b"data: " + json.dumps({"choices": [event]}).encode() + b"\n" for event in events)
                          + b"data: [DONE]\n")

    def run_checks(self, *checks):
        adapter = LlamaCppAdapter()
        output = self.folder / ("run-%d" % len(list(self.folder.iterdir())))
        selections = {name: {len(rows): sha("\n".join(sorted(str(row["key" if name == "ifbench_v1" else "seed"])
                                                              for row in rows)))} for name, rows in self.rows.items()}
        patches = [
            mock.patch("infergrade.runner.get_adapter", return_value=adapter),
            mock.patch("infergrade.runner.capture_environment", return_value={"accelerator_type": "metal"}),
            mock.patch("infergrade.runner.resolve_quant_artifact", return_value=ResolvedArtifact(
                original_uri="local", resolved_path=str(self.model), sha256="0" * 64, filename="model.gguf", cache_hit=True,
                source_kind="local", cache_dir=None, download_url=None, size_bytes=self.model.stat().st_size)),
            mock.patch("infergrade.runner.resolve_runtime_lock", return_value=None),
            mock.patch.object(adapter, "resolve_version", return_value="version: 1"),
            mock.patch.object(adapter, "runtime_metadata", return_value={}),
            mock.patch.object(adapter, "preflight_model"),
            mock.patch.object(adapter, "run_fidelity", return_value=FidelityExecution(state="not_yet_measured")),
            mock.patch.object(adapter, "run_deployment_profile", return_value=DeploymentExecution(
                profile_id="interactive_chat_v1", metrics=DEPLOYMENT, status="completed")),
            mock.patch.object(adapter, "_ensure_capability_server_session", return_value={"base_url": "http://127.0.0.1:1"}),
            mock.patch("infergrade.adapters.llama_cpp._open_server_request", side_effect=self.reply),
            mock.patch("infergrade.capabilities._run_capability_container", side_effect=self.mmlu_container),
            mock.patch("infergrade.capabilities.container_image_identity", return_value={"container_image_id": "sha256:" + "d" * 64}),
            mock.patch("infergrade.public_evaluators.preflight", return_value={"protocol_id": "p"}),
            mock.patch("infergrade.public_evaluators.run_evaluator", side_effect=self.run_evaluator),
            mock.patch.dict(public_evaluators.SELECTIONS, selections),
            reasoning_rule(),
        ]
        with ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            run_infergrade(request(output_dir=str(output), benchmark_check_ids=list(checks), quant_artifact=str(self.model)),
                           emit_progress=lambda _message: None)
        return output, {path.parent.name: json.loads(path.read_text()) for path in output.rglob("capability/*/summary.json")}

    def test_a_reply_with_only_hidden_thinking_is_a_miss_and_the_run_survives(self):
        output, summaries = self.run_checks(*NEW)
        bench, struct_summary = summaries["ifbench_v1"], summaries["ifstruct_v1"]
        self.assertEqual((bench["metrics"]["correct_count"], bench["metrics"]["total_count"]), (24, 25))
        self.assertEqual(bench["primary_metric"]["value"], 0.96)
        self.assertEqual((bench["metrics"]["truncated_reply_count"], bench["metrics"]["truncated_correct_count"]), (1, 0))
        self.assertEqual(bench["reply_protocol"]["replies_with_hidden_thinking"], 1)
        self.assertEqual(bench["reply_protocol"]["chat_template_ids"], [self.template_id])
        # A cut-off reply that still passes stays a pass, and is counted where the score is shown.
        self.assertEqual((struct_summary["metrics"]["correct_count"], struct_summary["metrics"]["truncated_correct_count"]), (20, 1))
        manifest = json.loads((output / "manifest.json").read_text())
        self.assertTrue(manifest["files"])
        for name in NEW:
            artifact = json.loads((output / "artifacts/capability" / name / "capability_run.json").read_text())
            self.assertEqual({task["state"] for task in artifact["tasks"]}, {"scored"})
            missed = [task for task in artifact["tasks"] if task["score"] == 0.0]
            self.assertEqual([(task["task_id"], task["error_class"]) for task in missed],
                             [("3", "model_output")] if name == "ifbench_v1" else [])
            self.assertEqual(artifact["summary"]["reply_protocol"], summaries[name]["reply_protocol"])

    def test_a_scorer_fault_gives_no_score_instead_of_a_low_one(self):
        self.crash_on = "bench 7"
        output, summaries = self.run_checks(*NEW)
        bench = summaries["ifbench_v1"]
        self.assertEqual((bench["status"], bench["primary_metric"]["value"]), ("not_comparable", None))
        self.assertIn("could not judge 1 of 25", bench["warning"])
        self.assertEqual(bench["metrics"]["correct_count"], 23)
        self.assertNotIn("primary_metric_uncertainty", bench)
        artifact = json.loads((output / "artifacts/capability/ifbench_v1/capability_run.json").read_text())
        self.assertEqual((artifact["summary"]["state"], artifact["summary"]["score"]), ("not_comparable", None))
        self.assertFalse([task for task in artifact["tasks"] if task["state"] == "scored"])
        self.assertIn("official_scorer_error", {task["error_class"] for task in artifact["tasks"]})
        # The other check is unaffected.
        self.assertEqual(summaries["ifstruct_v1"]["status"], "completed")

    def test_a_model_that_only_thinks_is_not_scored_zero(self):
        # The same behaviour reaches Runner in two forms, depending on whether the server splits it out.
        for form in ("hidden", "inline"):
            with self.subTest(form=form):
                self.only_thinking = form
                _, summaries = self.run_checks(*NEW)
                bench = summaries["ifbench_v1"]
                self.assertEqual((bench["status"], bench["primary_metric"]["value"]), ("not_comparable", None))
                self.assertEqual(bench["output_shape_gate"]["reason_codes"][0], "dominant_empty_visible_response")
                self.assertEqual(bench["output_shape_gate"]["empty_visible_response_count"], 25)
                self.assertEqual(summaries["ifstruct_v1"]["status"], "completed")

    def test_a_runtime_failure_beside_a_scorer_fault_leaves_both_records_agreeing(self):
        self.crash_on, self.fail_on = "bench 7", "bench 9"
        output, summaries = self.run_checks(*NEW)
        path = output / "artifacts/capability/ifbench_v1/capability_run.json"
        artifact = json.loads(path.read_text())
        self.assertEqual(summaries["ifbench_v1"]["status"], "not_comparable")
        self.assertEqual((artifact["summary"]["state"], artifact["summary"]["score"]), ("not_comparable", None))
        # Calibration sets such a run aside with a reason; it is not a damaged record.
        withheld = [item.get("withheld_reason") for item in extract_calibration_observations(load_json_documents([str(path)]))]
        self.assertEqual(withheld, ["bundle_summary_not_comparable"])

    def test_results_are_accepted_by_calibration_and_paired_compare(self):
        first, _ = self.run_checks(*NEW)
        second, _ = self.run_checks(*NEW)
        documents = load_json_documents([str(first)])
        observations = {item["benchmark_id"]: item for item in extract_calibration_observations(documents)
                        if item.get("benchmark_id") in NEW}
        self.assertEqual(set(observations), set(NEW))
        for name, item in observations.items():
            self.assertFalse(item.get("withheld_reason") or item.get("rejection_reason") or item.get("errors"), (name, item))
        report = compare_runs(str(first), str(second))
        compared = {item["benchmark_id"]: item for item in report["benchmarks"]}
        self.assertEqual(set(compared), set(NEW))
        for name, pairs in (("ifbench_v1", 25), ("ifstruct_v1", 20)):
            self.assertNotIn("refused", json.dumps(compared[name]).lower().replace('"refused": []', ""), compared[name])
            self.assertIn(pairs, compared[name].get("counts", compared[name]).values())

    def test_runs_beside_mmlu_pro(self):
        output, summaries = self.run_checks(*NEW, "mmlu_pro_reference_v1")
        self.assertEqual(set(summaries), {*NEW, "mmlu_pro_reference_v1"})
        self.assertEqual(summaries["mmlu_pro_reference_v1"]["metrics"]["correct_count"], 25)
        self.assertEqual(summaries["ifbench_v1"]["metrics"]["correct_count"], 24)
        rows = BOOTSTRAP.read_jsonl(output / "artifacts/capability/mmlu_pro_reference_v1/predictions.jsonl")
        self.assertEqual({row["chat_template_id"] for row in rows}, {self.template_id})
        self.assertTrue(all(row["generation_constraint_receipt"] or row["generation_prompt_transform"] for row in rows))


class EndToEndTests(unittest.TestCase):
    def test_mostly_empty_replies_are_not_a_score(self):
        for name in NEW:
            spec = _benchmark_spec_for_request(request(), name)
            rows = [{"response": ""}] * 3 + [{"response": "x"}]
            self.assertEqual(_benchmark_output_shape_gate(spec, rows, {})["status"], "blocked")
            self.assertEqual(_benchmark_output_shape_gate(spec, rows[2:], {})["status"], "passed")

    @unittest.skipUnless(real_bundles_available() and os.name == "posix", "needs the packaged scorer bundles")
    def test_scorers_run_from_a_read_only_install_and_leave_it_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "public-evaluators"
            shutil.copytree(public_evaluators.bundle_root(), root)
            everything = [root, *root.rglob("*")]
            for path in everything:
                path.chmod(stat.S_IMODE(path.stat().st_mode) & ~0o222)
            try:
                with mock.patch.dict(os.environ, {"INFERGRADE_PUBLIC_EVALUATORS_BUNDLE": str(root)}):
                    for name in NEW:
                        public_evaluators.preflight(name)
                    public_evaluators.verify_bundle()
                self.assertEqual(set(everything), {root, *root.rglob("*")})
            finally:
                for path in everything:
                    path.chmod(stat.S_IMODE(path.stat().st_mode) | 0o200)

    @unittest.skipUnless(real_bundles_available(), "needs the packaged scorer bundles")
    def test_a_reply_that_hangs_the_real_validator_is_stopped(self):
        # Nested aliases: tiny to parse, but the validator walks every one of 10^9 paths.
        bomb = "a0: &a0 [x, x, x, x, x, x, x, x, x, x]\n" + "".join(
            "a%d: &a%d [%s]\n" % (level, level, ", ".join(["*a%d" % (level - 1)] * 10)) for level in range(1, 9))
        with tempfile.TemporaryDirectory() as tmp, mock.patch.multiple(public_evaluators, REPLY_SECONDS=2.0):
            identity = public_evaluators.run_evaluator("ifstruct_v1", "prepare", tmp, 20)
            folder = pathlib.Path(tmp)
            nested = {"type": "array", "items": {"type": "array"}}
            for _ in range(9):
                nested = {"type": "array", "items": nested}
            rows = BOOTSTRAP.read_jsonl(folder / "input_data.jsonl")
            rows[0].update(output_format="yaml", require_wrapper_key=True, top_level_key="a8", json_schema=nested,
                           require_code_block=False)
            BOOTSTRAP.write_jsonl(folder / "input_data.jsonl", rows)
            BOOTSTRAP.write_jsonl(folder / "predictions.jsonl", [
                {"case_id": str(row["seed"]), "response": bomb if index == 0 else "no"} for index, row in enumerate(rows)])
            public_evaluators.run_evaluator("ifstruct_v1", "evaluate", tmp, expected_identity=identity)
            metrics = json.loads((folder / "summary.json").read_text())["metrics"]
        self.assertEqual((metrics["total_count"], metrics["scorer_timeout_count"]), (20, 1))

    @unittest.skipUnless(real_bundles_available(), "needs the packaged scorer bundles")
    def test_real_scorers_run_offline_from_prompt_to_result(self):
        for name in NEW:
            self.assertEqual(public_evaluators.preflight(name)["protocol_id"], public_evaluators.PROTOCOL_IDS[name])
        adapter = FakeAdapter(lambda prompt: ('[{"a": 1}]', len(adapter.prompts) % 2 == 0))
        with tempfile.TemporaryDirectory() as tmp:
            execution = execute_capability_suite(
                adapter, request(output_dir=tmp, quant_artifact=str(write_model(tmp)[0])))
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
