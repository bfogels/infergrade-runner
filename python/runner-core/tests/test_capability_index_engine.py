"""The capability index on a second engine: what the two engines ask for, and a whole run on a stand-in for vLLM.

No card, image, model or real vLLM is involved. The stand-in server prints lines that were written from the format strings in vLLM's
source (fixtures/vllm/ says so in each file), not recorded ones. So nothing here is evidence that the real server behaves this way.
"""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).resolve().parent)]
import capability_index as index  # noqa: E402
from infergrade import capability_index_batches as batches  # noqa: E402
from infergrade import capability_index_engine as engines  # noqa: E402
from infergrade import managed_vllm as vllm  # noqa: E402
from infergrade import public_harness as lane  # noqa: E402
import test_public_harness_vllm as container  # noqa: E402

REVISION = "a" * 40
CARD = "https://huggingface.co/org/model/blob/%s/README.md" % REVISION
NAMED = "org/Model-4B@" + REVISION
PIN = vllm.load_pin()


def options(**more):
    return argparse.Namespace(**{"model": NAMED, "sampler": "temperature=0.6,top_p=0.95", "sampler_source": CARD, "label": None, "engine": "vllm", "reasoning_parser": None,
                                 "tier": "quick", "slots": None, "server_binary": None, "cards": None, **more})


class SeamTests(unittest.TestCase):
    """What each engine makes of the same call."""

    def test_nothing_selects_vllm_unless_it_is_named(self):
        self.assertEqual([engines.named(None).name, engines.of({}).name, engines.of_setup({}), engines.of_setup(None), engines.of_request({}).name, index.engine_of(argparse.Namespace()).name],
                         [engines.LLAMA_CPP] * 6)
        for model in index.MODELS.values():
            self.assertNotIn("engine", model)
        parser = argparse.ArgumentParser()
        index.add_arguments(parser)
        self.assertIsNone(parser.parse_args(["run", "--model", "lfm3-1.7b"]).engine)

    def test_llama_cpps_part_of_a_request_and_of_a_setup_is_what_it_was(self):
        found = {"server": "/s", "server_sha256": "1" * 64, "model": "/m.gguf", "model_sha256": "2" * 64}
        request = index.request_for("ifbench", "ifbench-30-v1", {"label": "m", "sampler": {"settings": {"temperature": 0.6}, "source": CARD}}, found, "cuda", 4, 1, 8192, 12)
        self.assertEqual(request["model"], {"label": "m", "path": "/m.gguf", "sha256": "2" * 64})
        self.assertEqual(request["server"], {"mode": "managed", "binary": "/s", "binary_sha256": "1" * 64, "context_tokens": 16384, "gpu_layers": 99})
        self.assertEqual((engines.named(None).setup(found), engines.report_lines({}, [])), ({}, []))

    def test_both_engines_are_asked_the_same_questions_in_the_same_way(self):
        model = {"label": "m", "sampler": {"settings": {"temperature": 0.6}, "source": CARD}}
        plain = {"server": "/s", "server_sha256": "1" * 64, "model": "/m.gguf", "model_sha256": "2" * 64}
        folder = {"label": "m", "repository": "org/m", "revision": REVISION, "folder": "/f", "files": {"config.json": "3" * 64, "model.safetensors": "4" * 64}}
        other = {"engine": "vllm", "vllm_model": folder, "vllm_server": {"cards": [0], "format": "awq", "memory_share": 0.9}}
        for component, panel in index.TIERS["quick"].items():
            one, two = (lane.validate_request(index.request_for(component, panel, model, found, "cuda", 16, 3, 32768, 12), vllm=True) for found in (plain, other))
            self.assertEqual(lane.generation_config(one), lane.generation_config(two), component)
            same = ("panel", "protocol", "limits", "sampler", "seed", "concurrency", "model_code")
            self.assertEqual([one.get(name) for name in same], [two.get(name) for name in same], component)
            self.assertEqual((two["server"]["context_tokens"], two["server"]["max_sessions"], two["server"]["prefix_caching"]), (one["server"]["context_tokens"], 16, False), component)
            self.assertIsNone(container.on_vllm.request_problem(two, lane.load_panel(panel)), component)

    def test_a_model_for_vllm_is_a_repository_at_a_commit(self):
        engine = engines.named("vllm")
        model = engine.load_model(index, options())
        self.assertEqual(model, {"repository": "org/Model-4B", "revision": REVISION, "sampler": {"settings": {"temperature": 0.6, "top_p": 0.95}, "source": CARD},
                                 "engine": "vllm", "label": "model-4b-vllm", "cards": "0"})
        self.assertEqual(engine.load_model(index, options(label="mine", reasoning_parser="qwen3"))["reasoning_parser"], "qwen3")
        for wrong, words in ((options(model="org/Model-4B"), "ORG/MODEL@"), (options(model="org/Model-4B@main"), "ORG/MODEL@"), (options(model="/x/m.gguf"), "not a GGUF file"),
                             (options(model="spark-x2.6-4b"), "ORG/MODEL@"), (options(sampler=None), "needs --sampler")):
            with self.subTest(words), self.assertRaisesRegex(index.IndexError_, words):
                engine.load_model(index, wrong)
        with self.assertRaisesRegex(index.IndexError_, "is for --engine vllm"):
            engines.named(None).load_model(index, options(reasoning_parser="qwen3"))

    def test_what_vllm_cannot_be_asked_is_said_before_anything_is_fetched(self):
        engine, quick = engines.named("vllm"), index.TIERS["quick"]
        ladders = {name: [8192, 32768] for name in quick}
        self.assertIsNone(engine.refuse(index, options(), "cuda", quick, ladders))
        for args, kind, panels, words in ((options(), "metal", quick, "needs Linux on x86-64 with NVIDIA cards"), (options(), "cpu", quick, "needs Linux"),
                                          (options(server_binary="/s"), "cuda", quick, "starts its own pinned container"),
                                          (options(tier="standard"), "cuda", {"gpqa_diamond": "gpqa-diamond-100-v1"}, "Use --tier quick"),
                                          (options(), "cuda", {"tau2_retail": "tau2-retail-36-v1"}, "one reply per item only"),
                                          (options(), "cuda", {"terminal_bench": index.TERMINAL_BENCH + "sample_12"}, "a llama-server of their own")):
            with self.subTest(words), self.assertRaisesRegex(index.IndexError_, words):
                engine.refuse(index, args, kind, panels, {**ladders, "gpqa_diamond": [8192, 32768, 65536]} if args.tier == "standard" else ladders)
        # One limit for each named benchmark is no ladder, so a larger panel can be asked too.
        self.assertIsNone(engine.refuse(index, options(tier="standard"), "cuda", {"gpqa_diamond": "gpqa-diamond-100-v1"}, {}))

    def test_the_number_at_once_is_a_ceiling_and_no_memory_is_measured_for_it(self):
        self.assertIsNone(index.memory_decides(options(), "cuda"))
        self.assertEqual(index.memory_decides(options(engine=None), "cuda"), 16)
        self.assertEqual(engines.named("vllm").usual_at_once(index, "quick", "cuda", {}), 16)
        self.assertEqual(engines.named(None).usual_at_once(index, "quick", "cuda", {"bytes": 20e9}), 2)

    def test_what_a_run_is_matched_with(self):
        self.assertEqual(batches.counts_as("vllm", {"top_k": 0}), "vllm_sampler")
        rows = [{"name": "A", "sampling": {"ran_on": place, "counts_as": batches.counts_as(place, {"top_k": 0})}} for place in ("vllm", "vllm", "processor", "card")]
        self.assertTrue(batches.sampled_alike(rows[0], rows[1]))
        self.assertFalse(batches.sampled_alike(rows[0], rows[2]) or batches.sampled_alike(rows[0], rows[3]))
        setups = [{"model": {"label": "m", "sampler": {"settings": {}}}, "protocol": "reference_v1", **more} for more in ({}, {"engine": {"name": "vllm"}})]
        self.assertEqual([batches.same_run_setup(setups[0], other) for other in setups], [True, False])


class ModelTests(container.machine.Host):
    def folder(self, name, **config):
        model = container.machine.make_model(self.work / name)
        (self.work / name / "config.json").write_text(json.dumps(config))
        return model

    def test_the_weight_format_comes_from_the_models_own_settings(self):
        def quantized(method, **more):
            return {"dtype": "bfloat16", "quantization_config": {"quant_method": method, **more}}
        for number, (config, form) in enumerate((({"dtype": "bfloat16"}, "bfloat16"), ({"torch_dtype": "float16"}, "float16"), ({"text_config": {"dtype": "bfloat16"}}, "bfloat16"),
                                                 (quantized("awq", bits=4), "awq"), (quantized("gptq", bits=4), "gptq"), (quantized("compressed-tensors"), "compressed-tensors"), (quantized("fp8"), "fp8"),
                                                 (quantized("bitsandbytes"), None), (quantized("mystery"), None), ({}, None), ({"dtype": "float32"}, None),
                                                 ({"dtype": "bfloat16", "text_config": {"dtype": "float16"}}, None))):
            with self.subTest(config=config):
                self.assertEqual(engines.format_of(self.folder("m%d" % number, **config), PIN), form)

    def test_one_digest_stands_for_all_files_of_a_model(self):
        files = {"config.json": "1" * 64, "model.safetensors": "2" * 64}
        whole = engines.model_sha256({"files": files})
        self.assertRegex(whole, r"\A[0-9a-f]{64}\Z")
        self.assertNotEqual(whole, engines.model_sha256({"files": {**files, "chat_template.jinja": "3" * 64}}))
        self.assertEqual((engines.model_sha256({"sha256": "4" * 64}), engines.model_sha256({})), ("4" * 64, None))


class WholeRunTests(container.Lane):
    """`run --engine vllm` from the command line to the report, through the real lane, with stand-ins for Docker, the cards, the server and the harness."""

    def setUp(self):
        super().setUp()
        self.behavior, self.fetched = {"thinks": "hidden", "contexts_that_fit": 3}, []

        def prepare(source, folder, say):
            self.fetched.append(source)
            folder.parent.mkdir(parents=True, exist_ok=True)
            made = container.machine.make_model(folder)
            (folder / "config.json").write_text(json.dumps({"dtype": "bfloat16", "behavior": self.behavior}))
            digests = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in folder.iterdir()}
            return {**made, "files": digests}

        def rescore(folder, cache, model_code_on_this_machine=None):
            """The lane's own regrade, whose second pass of the harness is the only part replaced."""
            items = lane._load(folder / "report.json")["items"]
            with mock.patch.object(lane, "_regrade_evalscope", return_value=[item["scores"] for item in items]), \
                    mock.patch.object(lane, "_authors_grades", return_value={metric: [item["scores"][metric] for item in items] for metric in lane.METRICS["ifbench"]}):
                return self.regrade_of_the_lane(folder, cache)

        self.regrade_of_the_lane = lane.rescore
        for target, name, value in ((index, "accelerator", lambda: "cuda"), (index, "commit", lambda: "abc"), (index, "prepare", lambda panels, say, cache=None, python=None: {}),
                                    (index, "harness_python_problem", lambda harnesses, requested, cache: None), (index, "cache_for", lambda cards, shared: self.cache),
                                    (index, "machine", lambda kind: {"gpus": [{"name": "RTX 4090"}], "chip": None, "system": "Linux", "cpu_count": 8}),
                                    (vllm, "prepare", prepare), (lane, "rescore", rescore)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def call(self, *extra, command="run", output="index"):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = index.main([command, "--engine", "vllm", "--model", NAMED, "--sampler", "temperature=0.6,top_p=0.95", "--sampler-source", CARD, "--tier", "quick",
                               "--components", "ifbench", "--output", str(self.work / output), *(["--files", str(self.work / "files")] if command == "run" else []), *extra])
        return code, out.getvalue()

    def report(self, output="index"):
        return json.loads((self.work / output / "index-report.json").read_text())

    def served(self):
        """vLLM's own command line, from the stand-in for Docker."""
        return [call[call.index("/model"):] for call in self.calls() if call[0] == "run"]

    def test_a_run_from_the_command_to_the_report(self):
        code, said = self.call("--reasoning-parser", "qwen3")
        summary = self.report()
        row, setup = summary["components"][0], summary["setup"]
        self.assertEqual((code, row["state"], row["counted"], row["verified"], row["not_verified"]), (0, "complete", True, True, []), said)
        served, = self.served()
        self.assertEqual({name: served[served.index(name) + 1] for name in ("--max-model-len", "--max-num-seqs", "--gpu-memory-utilization", "--dtype", "--reasoning-parser")},
                         {"--max-model-len": "40960", "--max-num-seqs": "16", "--gpu-memory-utilization": "0.9", "--dtype": "bfloat16", "--reasoning-parser": "qwen3"})
        self.assertIn("--disable-prefix-caching", served)
        self.assertEqual((row["reply_limits_asked"], row["slots"]), ([32768], 16))  # once, with the tier's last limit
        self.assertEqual(setup["engine"], {"name": "vllm", "version": PIN["engine_version"], "image": vllm.image_reference(PIN), "cuda": PIN["cuda"], "weight_format": "bfloat16",
                                           "weights": None, "memory_share": 0.9, "reasoning_parser": "qwen3"})
        self.assertEqual((setup["server_sha256"], setup["model"]["source"]), (PIN["digest"].split(":")[1], {"repository": "org/Model-4B", "revision": REVISION}))
        self.assertEqual((row["model_sha256"], row["sampling"]["ran_on"], row["sampling"]["counts_as"]), (setup["model"]["sha256"], "vllm", "vllm_sampler"))
        self.assertEqual((row["engine_seen"]["preemptions"], row["engine_seen"]["failure"], row["machine"]["cards"][0]["memory_mib"]), (0, None, None))
        text, page = ((self.work / "index" / name).read_text() for name in ("index-report.txt", "index-report.html"))
        for words in ("Engine: vLLM %s in its pinned container, with the files of org/Model-4B at aaaaaaaaaaaa" % PIN["engine_version"], "vLLM's parser qwen3", "Sampling ran in vLLM, by its own sampler",
                      "measured on this model's files on vLLM", "no question had to give way", "The two are never pooled"):
            self.assertIn(words, text)
        self.assertIn("vLLM itself decides", page)
        self.assertNotIn(str(self.work), json.dumps(summary["components"]) + json.dumps(setup))
        self.assertEqual(self.left(), [])
        # The same command again asks nothing and fetches nothing.
        self.assertEqual((self.call("--reasoning-parser", "qwen3")[0], len(self.served()), self.fetched), (0, 1, [NAMED]))
        # Another way to start the engine is another setup.
        code, said = self.call()
        self.assertEqual((code, "another setup (engine)" in said), (2, True), said)

    def test_a_run_that_vllm_did_not_answer_under_the_requested_sampler_has_no_score(self):
        self.behavior["sampler"] = {"top_k": 50}
        code, said = self.call()
        row = self.report()["components"][0]
        self.assertEqual((code, row["score"], row["outcome"]), (2, None, "server_used_another_sampler"), said)

    def test_cards_without_room_for_one_context_end_with_vllms_reason_and_begin_again(self):
        self.behavior.update(fails="fail_context_does_not_fit.txt")
        code, said = self.call()
        self.assertEqual((code, len(self.served())), (2, 1), said)
        self.assertIn("the memory left beside the weights cannot hold one full context", self.report()["components"][0]["problem"])
        code, said = self.call()  # nothing was asked, so the same command tries again and does not say that something is lost
        self.assertEqual((code, len(self.served())), (2, 2), said)

    def test_a_benchmark_that_broke_off_keeps_its_replies_and_is_not_continued(self):
        self.behavior.update(dies_after=2)
        code, said = self.call()
        row = self.report()["components"][0]
        self.assertEqual((code, row["outcome"], row["score"], len(self.served())), (2, "server_exited", None, 1), said)
        self.assertIn("vLLM stopped: the cards ran out of memory during the run", row["outcome_in_words"])
        held = (self.work / "index/runs/ifbench/run.json").read_bytes()
        code, said = self.call()
        self.assertEqual((code, len(self.served()), (self.work / "index/runs/ifbench/run.json").read_bytes()), (2, 1, held), said)
        self.assertIn("cannot be continued", said)

    def test_it_is_never_taken_for_a_run_on_llama_cpp(self):
        self.call()
        with self.assertRaisesRegex(index.IndexError_, "the Hub only knows runs on llama.cpp"):
            from infergrade import capability_index_deliver
            capability_index_deliver.finished(self.work / "index", index)
        # The same run as llama.cpp would have left it, of the same model by name.
        other = self.work / "llama"
        for name in ("index-run.json", "runs/ifbench/report.json", "runs/ifbench/run.json"):
            data = json.loads((self.work / "index" / name).read_text())
            for part in (data, data.get("setup") or {}):
                part.pop("engine", None)
            if "identity" in data:
                data["identity"]["server"] = {"mode": "managed", "binary_sha256": "1" * 64, "context_tokens": 40960, "gpu_layers": 99}
                data["identity"]["model"] = {"label": "model-4b", "sha256": "5" * 64}
            if "setup" in data:
                data["setup"]["model"].update(sha256="5" * 64, label="model-4b")
                data["setup"].update(runtime="llama-cpp-b13368-linux-x86_64-cuda", server_sha256="1" * 64)
            (other / name).parent.mkdir(parents=True, exist_ok=True)
            (other / name).write_text(json.dumps(data))
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            index.main(["compare", str(self.work / "index"), str(other), "--json", str(self.work / "pairs.json")])
            pooled = index.main(["pool", str(self.work / "index"), str(other)])
        pairs = json.loads((self.work / "pairs.json").read_text())
        note = next(note for note in pairs["notes"] if note["what"] == "sampling")
        self.assertEqual(note["done"], "left_out")
        self.assertIn("sampled in other ways (by vLLM's own sampler; on the processor), which can change a score", out.getvalue())
        self.assertEqual((pooled, "are runs of another model file" in out.getvalue()), (2, True), out.getvalue())
        # Also where both named one file, the engine would keep them apart.
        setups = [json.loads((folder / "index-run.json").read_text())["setup"] for folder in (self.work / "index", other)]
        keys = [batches.setup_of({}, {**setup, "model": setups[0]["model"]}, {}, None) for setup in setups]
        self.assertEqual([words.split(" (")[0] for words in batches.differs_in(*keys)], ["engine", "server build"])

    def test_the_plan_says_what_is_not_known_yet(self):
        code, said = self.call(command="plan")
        self.assertEqual(code, 0, said)
        for words in ("16 questions at once", "asked once with the last limit and nothing again", "vLLM's pinned container", "No InferGrade machine has run this container yet"):
            self.assertIn(words, said)
        self.assertNotIn("re-ask", said)


if __name__ == "__main__":
    unittest.main()
