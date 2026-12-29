"""The vLLM container path against stand-ins for Docker, nvidia-smi and the server.

No card, image or model is involved, so nothing here is evidence about CUDA. The logs under
fixtures/vllm/ say where their wording comes from. Tests with real AIPerf or real Docker are opt-in.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock

from infergrade import endpoint_compare, endpoint_performance as perf, managed_vllm as vllm, public_harness as lane
import own_python

HERE = Path(__file__).resolve().parent
LOGS = HERE / "fixtures/vllm"
BASE = "http://127.0.0.1:%d/v1"


def make_model(folder, **behavior):
    folder.mkdir(mode=0o755)
    (folder / "config.json").write_text(json.dumps({"behavior": behavior}))
    (folder / "model.safetensors").write_bytes(b"weights")
    (folder / "tokenizer.json").write_text("{}")
    return {"label": "stand-in", "repository": "org/stand-in", "revision": "a" * 40, "folder": str(folder),
            "files": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in folder.iterdir()}}


def vllm_request(folder, levels=(1, 2), requests=6, target=2000, workload=perf.DOCUMENTS, server=None, **behavior):
    return {"request_version": perf.REQUEST_VERSION, "workload": workload, "model": make_model(folder, **behavior),
            "server": {"mode": vllm.MODE, "cards": [0], "format": "bfloat16", "context_tokens": 16384, "max_sessions": 4, "memory_share": 0.9, "prefix_caching": True, **(server or {})},
            "load": {"concurrency": list(levels), "requests_per_level": requests}, "reply": {"max_tokens": 64, "thinking": False}, "first_answer_target_ms": target,
            "limits": {"wall_seconds": 90, "request_timeout_seconds": 20}}


def with_config(request, **settings):
    """The same request for a model whose config.json says more."""
    path = Path(request["model"]["folder"]) / "config.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **settings}))
    request["model"]["files"]["config.json"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return request


class Host(unittest.TestCase):
    """A machine with a stand-in for Docker and nvidia-smi on its PATH."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name).resolve()
        self.state = self.work / "bin/state"
        self.state.mkdir(parents=True)
        for name in ("docker", "nvidia-smi"):
            (self.work / "bin" / name).write_text("#!%s\n" % own_python.LINE + (HERE / "fake_docker.py").read_text())
            (self.work / "bin" / name).chmod(0o755)
        self.world()
        for patch in (mock.patch.dict(os.environ, PATH="%s:%s" % (self.work / "bin", os.environ["PATH"])),
                      # For this module only: the check of a prepared harness must still see the real machine.
                      mock.patch.object(vllm, "platform", SimpleNamespace(system=lambda: "Linux", machine=lambda: "x86_64", node=platform.node))):
            patch.start()
            self.addCleanup(patch.stop)

    def world(self, **facts):
        (self.state / "world.json").write_text(json.dumps({"logs": str(LOGS), "server": str(HERE / "fake_vllm_server.py"), "image_id": vllm.load_pin()["config_digest"], **facts}))

    def calls(self):
        return [json.loads(line) for line in (self.state / "calls.jsonl").read_text().splitlines()]

    def left(self):
        return sorted(path.name for path in self.state.iterdir() if path.name.startswith(("container-", "network-")))

    @contextlib.contextmanager
    def server(self, request, stop=None):
        """Everything endpoint_performance does with a server, except the load."""
        port, log = lane._free_port(), self.work / "server.log"
        log.write_bytes(b"")
        cards = vllm.check_machine(request, "owner")
        with vllm.container(request, cards, port, log, "owner") as server:
            server.base = BASE % port
            vllm.wait_ready(server.base, server, stop or SimpleNamespace(reason=None), time.monotonic() + 20, log)
            yield server, vllm.observe(server.base, request, server, log)

    def code(self, request):
        """The name of the failure with which a server is refused, and proof that nothing stays behind."""
        with self.assertRaises(vllm.ServerFailure) as caught, self.server(request) as (_server, seen):
            vllm.check_settings(request, seen)
        self.assertEqual(self.left(), [])
        self.assertNotIn(str(self.work), str(caught.exception))
        return caught.exception.code


class RequestTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.request = vllm_request(Path(temporary.name) / "model")

    def refused(self, path, value, message="", base=None):
        request = copy.deepcopy(base or self.request)
        node = request
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
        with self.subTest(path=path, value=value), self.assertRaisesRegex(lane.HarnessError, message):
            perf.validate_request(request)

    def test_every_option_is_typed_and_bounded(self):
        perf.validate_request(self.request)
        digests = self.request["model"]["files"]
        for path, value in ((("server", "extra_args"), "--trust-remote-code"), (("server", "image"), "other"), (("server", "cards"), []), (("server", "cards"), [0, 0]), (("server", "cards"), [1, 0]),
                            (("server", "cards"), [0, 1, 2]), (("server", "cards"), ["0"]), (("server", "cards"), [True]), (("server", "cards"), "all"), (("server", "format"), "nvfp4"), (("server", "format"), "awq --x"),
                            (("server", "context_tokens"), 100), (("server", "max_sessions"), 0), (("server", "memory_share"), 1.0), (("server", "memory_share"), 1), (("server", "memory_share"), 0.905),
                            (("server", "prefix_caching"), "yes"), (("server", "reasoning_parser"), "/plugins/mine.py"), (("server", "reasoning_parser"), "qwen3 --x"), (("server", "reasoning_parser"), ""), (("model", "repository"), "stand-in"), (("model", "revision"), "main"),
                            (("model", "folder"), "models/x"), (("model", "folder"), "/models,target=/etc"), (("model", "label"), "a b"), (("model", "files"), {}),
                            (("model", "files"), {**digests, "modeling_x.py": "0" * 64}), (("model", "files"), {**digests, "../secret.json": "0" * 64}), (("model", "files"), {**digests, "pytorch_model.bin": "0" * 64}),
                            (("model", "files"), {**digests, "config.json": "0"}), (("model", "files"), {"config.json": "0" * 64})):
            self.refused(path, value)

    def test_the_server_has_to_suit_the_load(self):
        self.refused(("load", "concurrency"), [1, 8], "max_sessions", dict(self.request, load={"concurrency": [1], "requests_per_level": 24}))
        self.refused(("server", "context_tokens"), perf.DOCUMENT_ROOM + 63, "6144 plus")
        self.refused(("reply", "thinking"), True, "reasoning_parser")
        perf.validate_request(dict(self.request, reply={"max_tokens": 64, "thinking": True}, server={**self.request["server"], "reasoning_parser": "qwen3"}))
        short = dict(self.request, workload="short-chat-30-v1")
        self.refused(("server", "prefix_caching"), True, "repeats its prompts", short)
        self.refused(("server",), {**self.request["server"], "prefix_caching": False, "context_tokens": vllm.PROMPT_ROOM + 63}, "2048 plus", short)

    def test_the_command_gives_the_container_nothing_else(self):
        cards = [{"uuid": "GPU-a"}, {"uuid": "GPU-b"}]
        with mock.patch.dict(os.environ, HF_TOKEN="hf_secret", HTTPS_PROXY="http://user:secret@proxy"):
            request = dict(self.request, server={**self.request["server"], "cards": [0, 1], "format": "awq"})
            command = vllm.run_command(request, cards, 5000, "name", ["--label", "x=y"])
        text = " ".join(command)
        pin = vllm.load_pin()
        for wanted in ("--publish 127.0.0.1:5000:8000", "--network name", "--pull never", "--cap-drop ALL", "--security-opt no-new-privileges", "--user 2000:0", "--pids-limit 8192", "--memory %s --memory-swap %s" % ((command[command.index("--memory") + 1],) * 2), '--gpus "device=GPU-a,GPU-b"',
                       "source=%s,target=/model,readonly" % request["model"]["folder"], "--env HF_HUB_OFFLINE=1", "--env VLLM_LOG_STATS_INTERVAL=1 ", "--env HTTPS_PROXY= ", "--tensor-parallel-size 2", "--dtype auto",
                       "--model-impl vllm", "--generation-config vllm", "--enable-prompt-tokens-details", "%s@%s /model" % (pin["image"], pin["digest"])):
            self.assertIn(wanted, text)
        for unwanted in ("secret", "docker.sock", "--privileged", "--network host", "--ipc", "--volume", "-v ", "trust-remote-code", "--quantization"):
            self.assertNotIn(unwanted, text)
        self.assertEqual((command.count("--mount"), command.count("--publish")), (1, 1))
        self.assertIn("--disable-prefix-caching", vllm.serve_options(dict(request, server={**request["server"], "prefix_caching": False})))

    def test_the_pin_is_complete(self):
        pin = vllm.load_pin()
        for key in ("digest", "index_digest", "config_digest"):
            self.assertRegex(pin[key], "^sha256:[0-9a-f]{64}$")
        self.assertEqual((pin["image"], pin["tag"], pin["platform"]), ("vllm/vllm-openai", "v" + pin["engine_version"], "linux/amd64"))


class MachineTests(Host):
    def setUp(self):
        super().setUp()
        self.request = vllm_request(self.work / "model")

    def refused(self, message, **world):
        self.world(**world)
        with self.subTest(**world), self.assertRaisesRegex(lane.HarnessError, message):
            vllm.check_machine(self.request, "owner")
        self.assertFalse(any(call[0] == "run" for call in self.calls()) if (self.state / "calls.jsonl").exists() else False)

    def test_what_the_machine_lacks_is_named_before_anything_starts(self):
        self.refused("driver_too_old", cuda="13.1", driver="590.48.01")
        self.refused("driver_too_old", cuda="13.2", driver="595.45.04")  # offers CUDA 13.2, but not its update 1
        self.refused("driver_too_old", cuda="?")
        self.refused("image_missing", no_image=True)
        self.refused("docker_unavailable", no_daemon=True)
        self.refused("another image under that name", image_id="sha256:" + "0" * 64)
        self.refused("does not list card 0", cards=0)
        self.refused("another program is computing", other_programs=[["GPU-aaaa", "999999", "300"]])
        self.world(cuda_label="CUDA UMD Version", cuda="13.5", driver="620.10", other_programs=[["GPU-bbbb", "999999", "300"]])
        self.assertEqual([card["index"] for card in vllm.check_machine(self.request, "owner")], ["0"], "the other card may be busy")
        with mock.patch.object(vllm.platform, "system", return_value="Darwin"), self.assertRaisesRegex(lane.HarnessError, "Linux"):
            vllm.check_machine(self.request, "owner")
        with mock.patch.dict(os.environ, PATH=str(self.work)), self.assertRaisesRegex(lane.HarnessError, "docker_unavailable"):
            vllm.check_machine(self.request, "owner")

    def test_a_driver_that_might_work_is_refused_as_our_choice_not_as_a_fact(self):
        self.refused("limit is Runner's own and cautious", cuda="13.0", driver="580.95.05")
        self.assertIn("580 or newer", vllm.load_pin()["driver_note"])

    NVFP4 = {"num_bits": 4, "type": "float", "strategy": "tensor_group", "group_size": 16}

    def test_every_declared_four_bit_float_is_refused_and_nothing_else(self):
        for method, refused in (("nvfp4", True), ("mxfp4", True), ("fp4", True), ("modelopt_fp4", True), ("MXFP4", True), ("fp8", False), ("awq", False), ("mxfp8", False)):
            model = with_config(self.request, quantization_config={"quant_method": method, "bits": 4})["model"]
            with self.subTest(method=method):
                self.assertEqual(vllm.weight_format(model)["four_bit_floats"], refused)
        for bits, kind, refused in ((4, "float", True), ("4", "FLOAT", True), (8, "float", False), (4, "int", False)):
            nested = {"quant_method": "x", "schemes": [{"layers": {"weights": {"num_bits": bits, "type": kind}}}]}
            with self.subTest(bits=bits, kind=kind):
                self.assertEqual(vllm.weight_format(with_config(self.request, quantization_config=nested)["model"])["four_bit_floats"], refused)

    def test_nvfp4_is_refused_however_the_model_says_it(self):
        """vLLM loads it through compressed-tensors, which is offered."""
        for settings in ({"quantization_config": {"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized", "config_groups": {"group_0": {"weights": self.NVFP4}}}},
                         {"quantization_config": {"quant_method": "compressed-tensors", "format": "mixed-precision", "config_groups": {"group_0": {"format": "nvfp4-pack-quantized", "weights": {"num_bits": 8}}}}},
                         {"quantization_config": {"quant_method": "compressed-tensors", "format": "unnamed", "config_groups": {"group_0": {"weights": {"num_bits": 8, "type": "int"}}, "group_1": {"weights": self.NVFP4}}}},
                         {"compression_config": {"quant_method": "compressed-tensors", "config_groups": {"group_0": {"weights": self.NVFP4}}}},
                         {"text_config": {"quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}}},
                         {"quantization_config": {"quant_method": "awq", "bits": 4}, "text_config": {"quantization_config": {"quant_method": "compressed-tensors", "config_groups": {"group_0": {"weights": self.NVFP4}}}}},
                         {"thinker_config": {"text_config": {"compression_config": {"format": "nvfp4-pack-quantized"}}}}):
            self.request["server"]["format"] = "compressed-tensors"
            with self.subTest(settings=settings), self.assertRaises(vllm.ServerFailure) as caught:
                vllm.check_machine(with_config(copy.deepcopy(self.request), **{"quantization_config": None, "compression_config": None, "text_config": None, **settings}), "owner")
            self.assertEqual(caught.exception.code, "format_not_offered")

    def test_the_real_format_of_the_weights_is_read_from_the_verified_settings(self):
        def read(**settings):
            return vllm.weight_format(with_config(self.request, **settings)["model"])
        self.assertIsNone(read())
        self.assertEqual(read(quantization_config={"quant_method": "compressed-tensors", "format": "pack-quantized", "config_groups": {"group_0": {"weights": {"num_bits": 4, "type": "int"}}}}),
                         {"methods": ["compressed-tensors"], "formats": ["pack-quantized"], "weight_types": ["int4"], "four_bit_floats": False})
        self.assertEqual(read(quantization_config={"quant_method": "compressed-tensors", "format": "float-quantized", "config_groups": {"group_0": {"weights": {"num_bits": 8, "type": "float"}}}})["weight_types"], ["float8"])
        self.assertEqual(read(quantization_config={"quant_method": "awq", "bits": 4})["weight_types"], ["int4"])
        self.assertEqual(read(quantization_config={"quant_method": "/srv/alice/x", "format": ["y"]}), {"methods": ["other"], "formats": ["other"], "weight_types": [], "four_bit_floats": False})

    def test_two_runners_with_the_same_path_do_not_share_a_label(self):
        one, two = self.work / "one", self.work / "two"
        one.mkdir()
        two.mkdir()
        self.assertEqual(vllm.owner_of(one), vllm.owner_of(one))
        self.assertNotEqual(vllm.owner_of(one), vllm.owner_of(two))
        (two / "vllm-owner").write_text("")
        self.assertNotEqual(vllm.owner_of(two), lane._digest(["", vllm.platform.node()])[:16], "a write that was cut short is not a name")
        before = vllm.owner_of(one)
        with mock.patch.object(vllm.platform, "node", return_value="another-container"):
            self.assertNotEqual(vllm.owner_of(one), before, "a copied folder is another Runner too")

    def test_the_folder_must_hold_exactly_the_named_files(self):
        folder, model = self.work / "model", self.request["model"]
        vllm.check_files(model)
        (folder / "tokenizer.json").write_text("{ }")
        with self.assertRaisesRegex(lane.HarnessError, "not the requested ones: tokenizer.json"):
            vllm.check_files(model)
        (folder / "tokenizer.json").unlink()
        with self.assertRaisesRegex(lane.HarnessError, "exactly the files"):
            vllm.check_files(model)
        (folder / "tokenizer.json").symlink_to(self.work / "elsewhere.json")
        (self.work / "elsewhere.json").write_text("{}")
        with self.assertRaisesRegex(lane.HarnessError, "exactly the files"):
            vllm.check_files(model)
        (folder / "tokenizer.json").unlink()
        (folder / "tokenizer.json").write_text("{}")
        (folder / "modeling_x.py").write_text("")
        with self.assertRaisesRegex(lane.HarnessError, "exactly the files"):
            vllm.check_files(model)
        (folder / "modeling_x.py").unlink()
        (folder / "tokenizer.json").chmod(0o600)
        with self.assertRaisesRegex(lane.HarnessError, "readable by everyone"):
            vllm.check_files(model)


class ServerTests(Host):
    def test_settings_are_read_back_with_their_source(self):
        request = vllm_request(self.work / "model")
        with self.server(request) as (server, seen):
            vllm.check_settings(request, seen)
            self.assertEqual(self.left(), ["container-" + server.name, "network-" + server.name])
        self.assertTrue(server.stopped)
        self.assertEqual(self.left(), [])
        self.assertEqual((seen["build"], seen["context_tokens_per_slot"], seen["slots"], seen["thinking_switch"], seen["architecture"]), ("0.35.0", 16384, 4, True, "Qwen3ForCausalLM"))
        self.assertEqual((seen["kv_cache_tokens"], seen["full_contexts_that_fit"], seen["weights_gib_per_worker"], seen["cards_reach_each_other"]), (89632, 5.47, [7.64], None))
        self.assertEqual(seen["full_context_tokens_per_request"], 16384)
        self.assertEqual(seen["placement"], [{"card": 0, "name": "NVIDIA GeForce RTX 4090", "memory_mib": 21800}])
        self.assertEqual(seen["tokens_per_batch"], 2048)
        with mock.patch.object(vllm, "_text", return_value="Chunked prefill is enabled with max_num_batched_tokens=2048.\nChunked prefill is enabled with max_num_batched_tokens=512.\n"):
            self.assertIsNone(vllm.observe("http://127.0.0.1:1/v1", request, server, self.work / "none")["tokens_per_batch"], "two answers are no answer")
        self.assertEqual(seen["settings"]["memory_share"], {"requested": 0.9, "effective": 0.9, "source": "/metrics"})
        self.assertEqual(seen["chat_template_sha256"], hashlib.sha256(b"{{ messages }}").hexdigest())
        self.assertNotIn("GPU-aaaa", json.dumps(seen), "card serial numbers stay here")
        self.assertEqual((seen["weight_format"], seen["settings"]["image"]["effective"]), (None, vllm.load_pin()["digest"]))

    def test_the_capacity_counts_only_for_the_requested_context(self):
        """The log says how often a request of some length fits. For another length it answers another question."""
        line = "GPU KV cache size: 89,632 tokens, Maximum concurrency for %s tokens per request: %sx\n"
        for text, expected in ((line % ("16,384", "5.47"), (89632, 5.47)), (line % ("16384", "5"), (89632, 5.0)), (2 * (line % ("16,384", "5.47")), (89632, 5.47)),
                               ("GPU KV cache size: 89,632 tokens\n", (89632, None)), ("", (None, None)),
                               (line % ("8,192", "10.94"), (None, None)), (line % ("32,768", "2.74"), (None, None)), (line % ("0", "5.47"), (None, None)),
                               (line % ("16,384", "0.00"), (None, None)), ((line % ("16,384", "5.47")).replace("89,632", "0"), (None, None)),
                               (line % ("16,384", "5.47") + line % ("16,384", "2.74"), (None, None)), (line % ("8,192", "10.94") + line % ("16,384", "5.47"), (None, None))):
            with self.subTest(text):
                self.assertEqual(vllm._capacity(text, 16384), expected)

    def test_a_garbled_capacity_line_counts_as_unknown(self):
        good = "INFO 12-09 [x.py:1] GPU KV cache size: 89,632 tokens, Maximum concurrency for 16,384 tokens per request: 5.47x"
        self.assertEqual(vllm._capacity(good + "\r\nnext line\n", 16384), (89632, 5.47))
        for old, new in (("5.47", "9" * 320), ("5.47", "5.4.7"), ("5.47", "-5.47"), ("5.47", "nan"), ("5.47", "inf"), ("5.47", "\u0665.47"), ("5.47", "."), ("5.47x", "5.47"), ("5.47x", "5.47x and more"),
                         ("89,632", "9" * 320), ("89,632", ","), ("89,632", "89,63"), ("89,632", "89632,"), ("89,632", "-89,632"), ("89,632", "\u0668\u0669"),
                         ("16,384", "1,,638,4"), ("16,384", ",16384"), ("16,384", "163,84"), ("16,384", ""), ("tokens, Maximum", "tokens, GPU KV cache size: 89,632 tokens, Maximum"), (", Maximum", ", Max")):
            with self.subTest(old=old, new=new[:20]):
                bad = good.replace(old, new)
                self.assertNotEqual(bad, good)
                self.assertEqual(vllm._capacity(bad, 16384), (None, None))
                self.assertEqual(vllm._capacity(good + "\n" + bad, 16384), (None, None), "a good line beside it does not settle it")

    def test_a_server_that_states_its_capacity_for_another_context(self):
        real = vllm._text
        with mock.patch.object(vllm, "_text", lambda path: real(path).replace("for 16,384 tokens per request: 5.47x", "for 8,192 tokens per request: 10.94x")):
            with self.server(vllm_request(self.work / "model")) as (_server, seen):
                self.assertEqual((seen["settings"]["context_tokens"]["effective"], seen["kv_cache_tokens"], seen["full_contexts_that_fit"], seen["full_context_tokens_per_request"]), (16384, None, None, None))

    def test_the_running_image_must_be_the_pinned_one(self):
        self.world(running_image="sha256:" + "0" * 64)
        self.assertEqual(self.code(vllm_request(self.work / "model")), "setting_not_as_requested")
        self.world(running_image=vllm.load_pin()["digest"])  # how Docker's newer image store names it
        with self.server(vllm_request(self.work / "next")) as (_server, seen):
            self.assertTrue(vllm.still_as_requested(vllm_request(self.work / "same"), seen))

    def test_two_cards_and_a_quantized_model(self):
        request = vllm_request(self.work / "model", server={"cards": [0, 1], "format": "awq"})
        with self.server(request) as (_server, seen):
            vllm.check_settings(request, seen)
        self.assertEqual((seen["quantization_method"], seen["settings"]["format"]["effective"], [card["card"] for card in seen["placement"]]), ("auto_awq", "awq", [0, 1]))
        self.assertEqual((seen["settings"]["cards"]["effective"], seen["cards_reach_each_other"], seen["weights_gib_per_worker"]), (2, False, [9.02, 9.02]))

    def test_every_worker_needs_a_card_that_fits(self):
        request = vllm_request(self.work / "model", server={"cards": [0, 1], "format": "awq"})
        seen = {"settings": {}, "chat_template_sha256": "a" * 64,
                "placement": [{"card": 0, "memory_mib": 10240}, {"card": 1, "memory_mib": 8192}]}
        for weights in ([7.5, 9.0], [9.0, 7.5]):
            seen["weights_gib_per_worker"] = weights
            vllm.check_settings(request, seen)
        seen["placement"][0]["memory_mib"] = 8192
        for weights in ([7.5, 9.0], [1.0, 100.0], [0.0, 7.5]):
            seen["weights_gib_per_worker"] = weights
            with self.subTest(weights=weights), self.assertRaises(vllm.ServerFailure):
                vllm.check_settings(request, seen)

    def test_any_other_effective_setting_is_refused(self):
        """One good server. Then the same log or the same answers with one value changed or missing."""
        request, log, other = vllm_request(self.work / "model"), self.work / "server.log", self.work / "other.log"
        with self.server(request) as (server, _seen):
            good, ask, count = log.read_text(), lane._http_json, vllm.metrics

            def refused(text=good, answers={}, cache=("", "")):  # noqa: B006 - never changed
                other.write_text(text)
                with mock.patch.object(lane, "_http_json", side_effect=lambda url, *rest, **more: answers[url.rsplit("/", 1)[1]] if url.rsplit("/", 1)[1] in answers else ask(url, *rest, **more)), \
                        mock.patch.object(vllm, "metrics", side_effect=lambda root: count(root).replace(*cache)), self.assertRaises(vllm.ServerFailure) as caught:
                    vllm.check_settings(request, vllm.observe(server.base, request, server, other))
                self.assertEqual(caught.exception.code, "setting_not_as_requested")
            for old, new in (("max_seq_len=16384", "max_seq_len=8192"), ("dtype=torch.bfloat16", "dtype=torch.float16"), (" quantization=None", " quantization=fp8"), ("quantization_config=None", "quantization_config=Online()"),
                             ("enable_prefix_caching=True", "enable_prefix_caching=False"), ("device_config=cuda", "device_config=cpu"), ("tensor_parallel_size=1", "tensor_parallel_size=2"), ("world size 1", "world size 2"),
                             ("data_parallel_size=1", "data_parallel_size=2"), ("trust_remote_code=False", "trust_remote_code=True"), ("speculative_config=None", "speculative_config=SpeculativeConfig()"),
                             ("config: model='/model'", "config: model='other'"), ("engine (v0.35.0)", "engine (v0.34.0)"), ("'max_num_seqs': 4", "'max_num_seqs': 2"), ("'max_num_seqs': 4, ", ""),
                             ("'generation_config': 'vllm'", "'generation_config': 'auto'"), ("'model_impl': 'vllm'", "'model_impl': 'auto'"), ("architecture: Qwen3ForCausalLM", "architecture: TransformersForCausalLM"),
                             ("'enable_prompt_tokens_details': True", "'enable_prompt_tokens_details': False"), ("Initializing a V1", "Initializing a V2")):
                with self.subTest(old=old, new=new):
                    self.assertIn(old, good)
                    refused(good.replace(old, new))
            refused(good + good)  # two engines in one log
            for answers in ({"version": {"version": "0.34.0"}}, {"tokenizer_info": {}}, {"models": {"data": [{"id": "stand-in", "root": "/model", "max_model_len": 8192}]}}, {"models": {"data": [{"id": "other"}]}}):
                with self.subTest(answers=answers):
                    refused(answers=answers)
            for cache in (('gpu_memory_utilization="0.9"', 'gpu_memory_utilization="0.92"'), ('gpu_memory_utilization="0.9"', 'gpu_memory_utilization="None"'), ('enable_prefix_caching="True"', 'enable_prefix_caching="False"'),
                          ("vllm:cache_config_info", "other")):
                with self.subTest(cache=cache):
                    refused(cache=cache)

    def test_without_proof_of_the_cards_there_is_no_measurement(self):
        one, two = vllm_request(self.work / "one"), vllm_request(self.work / "two", server={"cards": [0, 1], "format": "awq"})
        for request, world in ((one, {"really_on": []}), (one, {"really_on": ["GPU-bbbb"]}), (one, {"really_on": ["GPU-aaaa", "GPU-bbbb"]}), (two, {"really_on": ["GPU-aaaa"]}),
                               (one, {"memory_mib": "[N/A]"}), (one, {"memory_mib": "400"})):
            self.world(**world)
            with self.subTest(**world):
                self.assertEqual(self.code(request), "cards_not_shown")

    def test_failures_at_load_have_names(self):
        for name, code in (("fail_out_of_memory", "out_of_memory_at_load"), ("fail_no_room_for_cache", "out_of_memory_at_load"), ("fail_context_does_not_fit", "context_does_not_fit"),
                           ("fail_context_longer_than_model", "context_longer_than_the_model_allows"), ("fail_unsupported_architecture", "unsupported_architecture"),
                           ("fail_unsupported_option", "unsupported_option"), ("fail_unknown_reasoning_parser", "unsupported_option"), ("fail_quantization_mismatch", "unsupported_option")):
            with self.subTest(name=name):
                self.assertEqual(self.code(vllm_request(self.work / name, fails=name + ".txt")), code)
        for name, code in (("fail_driver_too_old", "driver_too_old"), ("fail_no_container_toolkit", "gpu_container_support_missing"), ("fail_image_missing", "image_missing")):
            self.world(run_fails=(LOGS / (name + ".txt")).read_text())
            with self.subTest(name=name):
                self.assertEqual(self.code(vllm_request(self.work / name)), code)
        self.world(host_out_of_memory=True)
        self.assertEqual(self.code(vllm_request(self.work / "killed", fails="startup_one_card.txt", exit=137)), "out_of_system_memory")
        self.world()
        self.assertEqual(self.code(vllm_request(self.work / "unknown", fails="startup_one_card.txt")), "exited_while_loading")

    def test_failures_during_a_run_have_names(self):
        self.assertEqual(vllm.diagnose((LOGS / "died_out_of_memory.txt").read_text(), loading=False), "out_of_memory_while_running")
        self.assertEqual(vllm.diagnose("", loading=False), "container_died")
        self.assertTrue(all(code in vllm.FAILURES or code == "out_of_memory" for code, _sign in vllm._SIGNS))

    def test_every_recorded_log_says_where_it_comes_from(self):
        logs = sorted(LOGS.iterdir())
        self.assertGreater(len(logs), 10)
        for path in logs:
            self.assertTrue(path.read_text().startswith("# Not from InferGrade hardware."), path.name)


class StopTests(Host):
    def test_ctrl_c_while_loading_removes_the_container(self):
        request, stop = vllm_request(self.work / "model", load_seconds=30), SimpleNamespace(reason=None)

        def press(*_):
            stop.reason = "interrupted" if any(name.startswith("container-") for name in self.left()) else None
        with mock.patch.object(vllm.time, "sleep", side_effect=press), self.assertRaisesRegex(lane.HarnessError, "interrupted"), self.server(request, stop):
            pass
        self.assertEqual(self.left(), [])

    def test_a_container_that_is_still_being_created_does_not_escape(self):
        self.world(create_seconds=2)
        with self.assertRaisesRegex(lane.HarnessError, "interrupted"), self.server(vllm_request(self.work / "model"), SimpleNamespace(reason="interrupted")):
            pass
        time.sleep(1)
        self.assertEqual(self.left(), [])

    def test_a_server_that_ignores_the_request_to_stop_is_removed(self):
        with self.server(vllm_request(self.work / "model", ignores_sigterm=True)) as (server, _seen):
            pass
        self.assertEqual((server.stopped, self.left()), (True, []))

    def test_a_container_that_stays_is_reported(self):
        with contextlib.redirect_stderr(io.StringIO()) as said, self.server(vllm_request(self.work / "model")) as (server, _seen):
            self.world(keeps_containers=True)
        self.assertFalse(server.stopped)
        self.assertIn("docker rm -f " + server.name, said.getvalue(), "also when no report is written")
        with self.assertRaisesRegex(lane.HarnessError, "earlier run could not be removed"):
            vllm.check_machine(vllm_request(self.work / "next"), "owner")
        self.world()
        self.assertTrue(vllm.clean_up(vllm.LOCK_LABEL, "owner"))

    def orphan(self, also_kill_the_keeper, first=""):
        """A Runner that dies without a word, as with kill -9."""
        (self.work / "request.json").write_text(json.dumps(vllm_request(self.work / "model")))
        code = ("import json,os,signal,sys,time\nfrom pathlib import Path\nfrom infergrade import managed_vllm as v\n%s\nr=json.load(open(sys.argv[1]))\n"
                "c=v.container(r,[{'index':'0','uuid':'GPU-aaaa','name':'x'}],%d,Path(sys.argv[2]),'owner')\ns=c.__enter__()\n"
                "print(s.poll.__self__.pid,flush=True)\ntime.sleep(60)\n" % (first, lane._free_port()))
        runner = subprocess.Popen([sys.executable, "-c", code, str(self.work / "request.json"), str(self.work / "log")], stdout=subprocess.PIPE, text=True,
                                  env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
        keeper = int(runner.stdout.readline())
        self.wait(lambda: any(name.startswith("container-infergrade") for name in self.left()))
        if also_kill_the_keeper:
            os.kill(keeper, signal.SIGKILL)
        runner.kill()
        runner.wait()
        runner.stdout.close()

    def wait(self, wanted, seconds=20):
        deadline = time.monotonic() + seconds
        while not wanted():
            self.assertLess(time.monotonic(), deadline, self.left())
            time.sleep(0.1)

    def test_a_killed_runner_leaves_nothing(self):
        self.orphan(also_kill_the_keeper=False)
        self.wait(lambda: self.left() == [])

    def test_the_next_run_removes_what_two_kills_left_and_nothing_else(self):
        (self.state / "container-mine").write_text(json.dumps({"labels": ["infergrade.vllm-lock=another"], "pid": 2 ** 22 - 1, "cards": []}))
        self.orphan(also_kill_the_keeper=True)
        self.assertEqual(len(self.left()), 3)
        vllm.check_machine(vllm_request(self.work / "next"), "owner")
        self.assertEqual(self.left(), ["container-mine"])


class EvidenceTests(unittest.TestCase):
    REQUEST = {"reply": {"max_tokens": 64}}
    GOOD = ("n=1, presence_penalty=0.0, frequency_penalty=0.0, repetition_penalty=1.0, temperature=0.0, watermarking=None, top_p=1.0, top_k=0, min_p=0.0, seed=1, stop=[], stop_token_ids=[], "
            "bad_words=[], thinking_token_budget=None, include_stop_str_in_output=False, ignore_eos=False, max_tokens=64, min_tokens=0, logprobs=None, "
            "prompt_logprobs=None, skip_special_tokens=True, spaces_between_special_tokens=True, structured_outputs=None, extra_args=None")
    TOKENIZE = "INFO [request_logger.py:66] Received request tokenize-ab12: params: None, lora_request: None.\n"  # Runner's own look at the chat template

    def problem(self, *lines, tokens=(5, 5), counted=(100, 110), state='vllm:generation_tokens_total{engine="0"} %s\n'):
        text = "".join("INFO [request_logger.py:66] Received request chatcmpl-1: params: SamplingParams(%s), lora_request: None.\n" % line for line in lines)
        return vllm.evidence_problem(self.REQUEST, text, *(state % count for count in counted), [{"tokens": number} for number in tokens])

    def test_every_reply_needs_a_plain_greedy_request_in_the_log(self):
        self.assertIsNone(self.problem(self.GOOD, self.GOOD))
        self.assertEqual(self.problem(self.GOOD), "server_log_does_not_account_for_every_reply")
        self.assertEqual(self.problem(self.GOOD, self.GOOD, counted=(100, 109)), "server_log_does_not_account_for_every_reply")
        self.assertEqual(self.problem(self.GOOD, self.GOOD, state="other %s\n"), "server_log_does_not_account_for_every_reply")
        for old, new in (("temperature=0.0", "temperature=0.7"), ("repetition_penalty=1.0", "repetition_penalty=1.1"), ("top_p=1.0", "top_p=0.95"), ("top_k=0", "top_k=50"), ("seed=1", "seed=None"),
                         ("stop=[]", "stop=['x']"), ("ignore_eos=False", "ignore_eos=True"), ("min_tokens=0", "min_tokens=9"), ("max_tokens=64", "max_tokens=65"), ("temperature=0.0, ", "")):
            with self.subTest(new=new):
                self.assertEqual(self.problem(self.GOOD, self.GOOD.replace(old, new)), "server_used_another_sampler")
        self.assertEqual(self.problem(self.GOOD, self.GOOD.replace("max_tokens=64", "max_tokens=12")), "context_too_small")

    def test_every_printed_field_must_be_the_expected_one(self):
        """Against the whole expected line, so that nobody has to think of the bad fields in advance."""
        fields = [(name, 64 if name == "max_tokens" else value) for name, value in vllm._GREEDY.items()]

        def line_of(pairs):
            return ", ".join("%s=%s" % pair for pair in pairs)
        self.assertEqual(line_of(fields), self.GOOD, "the fixture shows every field, in vLLM's order")
        for place, (name, value) in enumerate(fields):
            for other in ("7", "'x'", "[7]", "Thing(a=1)", str(value is not True)):
                with self.subTest(field=name, value=other):
                    self.assertEqual(self.problem(self.GOOD, line_of([*fields[:place], (name, other), *fields[place + 1:]])), "context_too_small" if (name, other) == ("max_tokens", "7") else "server_used_another_sampler")
            for changed in (fields[:place] + fields[place + 1:], fields[:place + 1] + fields[place:]):
                with self.subTest(field=name, fields=len(changed)):
                    self.assertEqual(self.problem(self.GOOD, line_of(changed)), "server_used_another_sampler")
        for line in (self.GOOD + ", new_field=None", self.GOOD + ", new_field=5", "new_field=0, " + self.GOOD, "", "n=1", self.GOOD + ")(n=1", "**{}"):
            with self.subTest(line=line):
                self.assertEqual(self.problem(self.GOOD, line), "server_used_another_sampler")
        words = self.GOOD.replace("bad_words=[]", "bad_words=['A', 'x), lora_request: None.', ', n=1']")
        self.assertEqual(self.problem(self.GOOD, words), "server_used_another_sampler")
        self.assertIsNone(self.problem(self.GOOD, self.GOOD.replace("top_k=0", "top_k=0.0").replace("temperature=0.0", "temperature=0")), "the same number written otherwise")

    def test_requests_and_tokens_are_those_of_the_replies(self):
        more, fewer = "server_logged_more_than_this_run", "server_log_does_not_account_for_every_reply"
        for lines, counted, wanted in ((2, 110, None), (2, 111, more), (2, 109, fewer), (3, 110, more), (3, 115, more), (1, 110, fewer), (4, 130, more), (2, 90, fewer)):
            with self.subTest(lines=lines, counted=counted):
                self.assertEqual(self.problem(*[self.GOOD] * lines, counted=(100, counted)), wanted)

    def test_a_question_without_a_usable_reply_explains_one_request_and_one_reply_of_tokens(self):
        def problem(lines, made, unanswered):
            text = "".join("Received request chatcmpl-1: params: SamplingParams(%s), lora_request: None.\n" % self.GOOD for _ in range(lines))
            state = 'vllm:generation_tokens_total{engine="0"} %d\n'
            return vllm.evidence_problem(self.REQUEST, text, state % 0, state % made, [{"tokens": 5}, {"tokens": 5}], unanswered)
        self.assertEqual([problem(2, 10, 1), problem(3, 10, 1), problem(3, 74, 1), problem(4, 138, 2)], [None] * 4)
        self.assertEqual([problem(4, 10, 1), problem(3, 75, 1), problem(3, 11, 0)], ["server_logged_more_than_this_run"] * 3)

    def test_only_chats_and_runners_own_probe_may_be_in_the_log(self):
        state, good = 'vllm:generation_tokens_total{engine="0"} %d\n', "Received request chatcmpl-1: params: SamplingParams(%s), lora_request: None.\n" % self.GOOD

        def problem(extra):
            return vllm.evidence_problem(self.REQUEST, self.TOKENIZE + good + extra + self.TOKENIZE, state % 0, state % 5, [{"tokens": 5}])
        self.assertIsNone(problem(""))
        for extra in (good.replace("chatcmpl-1", "cmpl-1"), good.replace("chatcmpl-1", "chatcmpl-1 x"), good.replace("lora_request: None", "lora_request: LoRARequest(1)"), "Received request chatcmpl-1: params: BeamSearchParams(beam_width=2), lora_request: None.\n",
                      "Received request embd-1: params: PoolingParams(task='embed'), lora_request: None.\n", "Received request chatcmpl-1: params: None, lora_request: None.\n", "Received request chatcmpl-1: par"):
            with self.subTest(extra=extra):
                self.assertEqual(problem(extra), "server_logged_more_than_this_run")

    def test_the_early_look_judges_the_sampler_and_does_not_count(self):
        good = "Received request chatcmpl-1: params: SamplingParams(%s), lora_request: None.\n"
        self.assertIsNone(vllm.sampler_problem(self.REQUEST, good % self.GOOD * 9))
        self.assertEqual(vllm.sampler_problem(self.REQUEST, self.TOKENIZE), "server_log_does_not_account_for_every_reply")
        self.assertEqual(vllm.sampler_problem(self.REQUEST, good % self.GOOD + good % self.GOOD.replace("n=1", "n=2")), "server_used_another_sampler")

    def test_what_runner_sends_means_the_same_to_vllm(self):
        """Names vLLM knows carry the neutral value. Every other name is listed as unused, so none is lost in silence."""
        body = perf.request_body({"workload": perf.DOCUMENTS, "reply": {"max_tokens": 64, "thinking": False}})
        known = {"temperature", "repetition_penalty", "frequency_penalty", "presence_penalty", "seed"}
        self.assertEqual({name: float(body[name]) for name in known}, {name: vllm._GREEDY[name] for name in known})
        self.assertEqual(set(body) - known - {"max_tokens", "chat_template_kwargs"}, set(vllm.NOT_USED_BY_VLLM))

    def test_counters_are_totals_or_unknown(self):
        text = 'vllm:num_preemptions_total{engine="0"} 2.0\nvllm:num_preemptions_total{engine="1"} 1.0\nvllm:num_preemptions_created{engine="0"} 1.7e9\n'
        self.assertEqual((vllm.counter(text, "num_preemptions"), vllm.counter("", "num_preemptions"), vllm.preemptions(text, text), vllm.preemptions("", text)), (3.0, None, 0, None))


class PrepareTests(Host):
    def listing(self, files):
        return [{"type": "file", "path": name, "size": len(data), "oid": hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest(),
                 **({"lfs": {"oid": hashlib.sha256(data).hexdigest(), "size": len(data)}} if name.endswith(".safetensors") else {})} for name, data in files.items()]

    def prepare(self, files, served=None, folder="fetched"):
        served = served or files

        def opened(request, context=None, timeout=None):
            url = request if isinstance(request, str) else request.full_url
            self.urls.append(url)
            return io.BytesIO(json.dumps(self.listing(files)).encode() if "/api/models/" in url else served[url.rsplit("/", 1)[1]])
        self.urls = []
        with mock.patch.object(vllm.artifacts, "open_artifact_request", side_effect=opened):
            return vllm.prepare("org/stand-in@" + "a" * 40, self.work / folder, lambda line: None)

    FILES = {"config.json": b"{}", "model-00001-of-00001.safetensors": b"w", "consolidated.safetensors": b"again", "tokenizer.json": b"[]", "modeling_x.py": b"evil", "pytorch_model.bin": b"x", "README.md": b"#"}

    def test_only_needed_files_at_one_commit_are_fetched_and_verified(self):
        model = self.prepare(self.FILES)
        self.assertEqual(sorted(model["files"]), ["config.json", "model-00001-of-00001.safetensors", "tokenizer.json"])
        self.assertTrue(all("a" * 40 in url for url in self.urls))
        vllm.check_files(model)
        perf.validate_request(dict(vllm_request(self.work / "other"), model=model))
        self.assertIn(["pull", "--quiet", "--platform", "linux/amd64", vllm.image_reference(vllm.load_pin())], self.calls())
        with self.assertRaisesRegex(lane.HarnessError, "not empty"):
            self.prepare(self.FILES)

    def test_changed_bytes_and_moving_names_are_refused(self):
        for name in ("model-00001-of-00001.safetensors", "config.json"):
            with self.subTest(name=name), self.assertRaisesRegex(lane.HarnessError, "does not match"):
                self.prepare(self.FILES, {**self.FILES, name: bytes(len(self.FILES[name]))}, "bad-" + name)
        for source in ("org/stand-in", "org/stand-in@main", "stand-in@" + "a" * 40):
            with self.assertRaisesRegex(lane.HarnessError, "full commit"):
                vllm.prepare(source, self.work / "x", lambda line: None)


@unittest.skipUnless(os.environ.get("INFERGRADE_TEST_VLLM_DOCKER") == "1", "needs Docker on Linux and builds a small stand-in image")
class RealDockerTests(StopTests):
    """Real Docker, a small image with the stand-in server instead of vLLM, and a pretended card. Also repeats every test of StopTests that does not need a fault in Docker."""
    IMAGE = "infergrade-fake-vllm:test"

    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as context:
            shutil.copytree(HERE / "fixtures/vllm", Path(context) / "fixtures/vllm")
            shutil.copy(HERE / "fake_vllm_server.py", context)
            (Path(context) / "Dockerfile").write_text('FROM %s\nCOPY . /srv/\nENTRYPOINT ["python3", "/srv/fake_vllm_server.py"]\n' % os.environ["INFERGRADE_TEST_PYTHON_IMAGE"])
            subprocess.run(["docker", "build", "-q", "-t", cls.IMAGE, context], check=True, stdout=subprocess.DEVNULL)

    def setUp(self):
        super().setUp()
        (self.work / "bin/docker").unlink()
        self.world()
        local = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", self.IMAGE], capture_output=True, text=True, check=True).stdout.strip()
        for name, value in (("image_reference", self.IMAGE), ("image_ids", [local]), ("gpu_option", [])):
            patch = mock.patch.object(vllm, name, return_value=value)
            patch.start()
            self.addCleanup(patch.stop)

    def world(self, **facts):
        super().world(**{"real_docker": True, **facts})

    def left(self):
        return sorted(kind + name for kind, command in (("container-", ("ps", "-a", "--format", "{{.Names}}")), ("network-", ("network", "ls", "--format", "{{.Name}}")))
                      for name in subprocess.run(["docker", *command, "--filter", "label=" + vllm.RUN_LABEL], capture_output=True, text=True, check=True).stdout.split())

    test_a_container_that_is_still_being_created_does_not_escape = test_a_container_that_stays_is_reported = None  # need a slow or failing Docker

    def orphan(self, also_kill_the_keeper, first=""):
        super().orphan(also_kill_the_keeper, "v.image_reference=lambda pin:%r; v.gpu_option=lambda cards:[]" % self.IMAGE)

    def test_the_next_run_removes_what_two_kills_left_and_nothing_else(self):
        other = subprocess.run(["docker", "run", "-d", "--entrypoint", "sleep", self.IMAGE, "300"], capture_output=True, text=True, check=True).stdout.strip()
        self.addCleanup(subprocess.run, ["docker", "rm", "-f", other], stdout=subprocess.DEVNULL)
        self.orphan(also_kill_the_keeper=True)
        self.assertEqual(len(self.left()), 2)
        vllm.check_machine(vllm_request(self.work / "next"), "owner")
        self.assertEqual(self.left(), [])
        self.assertIn(other, subprocess.run(["docker", "ps", "-q", "--no-trunc"], capture_output=True, text=True, check=True).stdout)

    def test_the_container_reaches_nothing_and_changes_nothing(self):
        inside = ("import os,socket,json\nfound={}\n"
                  "def blocked(name,do):\n  try: do(); found[name]=False\n  except OSError: found[name]=True\n"
                  "blocked('internet',lambda:socket.create_connection(('1.1.1.1',443),5))\nblocked('names',lambda:socket.getaddrinfo('pypi.org',443))\n"
                  "blocked('model',lambda:open('/model/new','w'))\nblocked('socket',lambda:os.stat('/var/run/docker.sock'))\n"
                  "found['user']=os.getuid()\nfound['proxies']=sorted(v for k,v in os.environ.items() if k.lower().endswith('_proxy') and v)\n"
                  "found['capabilities']=[l.split()[1] for l in open('/proc/self/status') if l.startswith('CapEff')]\nprint(json.dumps(found))")
        with self.server(vllm_request(self.work / "model")) as (server, seen):
            vllm.check_settings(vllm_request(self.work / "same"), seen)
            found = json.loads(subprocess.run(["docker", "exec", server.name, "python3", "-c", inside], capture_output=True, text=True, check=True).stdout)
            ports = json.loads(subprocess.run(["docker", "inspect", "--format", "{{json .NetworkSettings.Ports}}", server.name], capture_output=True, text=True, check=True).stdout)
        self.assertEqual(found, {"internet": True, "names": True, "model": True, "socket": True, "user": 2000, "proxies": [], "capabilities": ["0000000000000000"]})
        self.assertEqual([[place["HostIp"] for place in places or []] for places in ports.values()], [["127.0.0.1"]])
        self.assertTrue(server.stopped)

    @unittest.skipUnless(os.environ.get("INFERGRADE_TEST_PUBLIC_HARNESS") == "1", "needs the prepared public harness")
    def test_a_whole_run_with_real_aiperf(self):
        with mock.patch.object(lane, "competing_benchmark", return_value=False):
            report = perf.run(vllm_request(self.work / "model", levels=(1, 4), requests=12), self.work / "out", lane.default_cache())
        self.assertEqual((report["state"], report["stopped_by"], report["server_removed"], report["sampler_confirmed_by_server_log"]), ("complete", None, True, True))
        self.assertEqual([(level["summary"]["answered"], level["unexpected_reuse"]) for level in report["levels"]], [(12, 0), (12, 0)])
        self.assertGreater(report["levels"][0]["by_kind"]["follow_up"]["reused_prompt_tokens"], 0)
        self.assertEqual(self.left(), [])


@unittest.skipUnless(os.environ.get("INFERGRADE_TEST_PUBLIC_HARNESS") == "1", "needs the prepared public harness")
class RealClientTests(Host):
    def setUp(self):
        super().setUp()
        for name, value in (("readiness_problem", None), ("competing_benchmark", False)):
            patcher = mock.patch.object(lane, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_perf(self, request, name="out"):
        report = perf.run(request, self.work / name, lane.default_cache())
        self.assertEqual(self.left(), [])
        self.assertTrue(report["server_removed"])
        return report

    def test_document_chat_with_reuse_counted(self):
        report = self.run_perf(vllm_request(self.work / "model"))
        self.assertEqual((report["state"], report["stopped_by"], report["engine"], report["sampler_confirmed_by_server_log"]), ("complete", None, "vllm", True),
                         (self.work / "out/private/client.log").read_text()[-3000:])
        for level in report["levels"]:
            kinds = level["by_kind"]
            self.assertEqual((level["summary"]["answered"], level["unexpected_reuse"], level["preemptions"], kinds["first"]["reused_prompt_tokens"]), (6, 0, 0, 0))
            self.assertGreater(kinds["follow_up"]["reused_prompt_tokens"], 0.8 * kinds["follow_up"]["prompt_tokens"])
        text = (self.work / "out/report.json").read_text()
        for private in (str(self.work), "GPU-aaaa", "Blue"):
            self.assertNotIn(private, text)
        self.assertEqual(report["engine_image"]["digest"], vllm.load_pin()["digest"])
        off = self.run_perf(vllm_request(self.work / "plain", levels=(1,), requests=3, server={"prefix_caching": False}), "off")
        self.assertEqual(off["levels"][0]["summary"]["reused_prompt_tokens"], 0)
        beside = endpoint_compare.compare(report, self.run_perf(vllm_request(self.work / "again"), "repeat"))
        self.assertEqual((beside["label"], beside["winner"], beside["notes"], beside["levels"][0]["read_alike"]), ("controlled", None, [], True))

    def test_a_server_that_breaks_during_the_run_is_named_and_not_complete(self):
        for name, behavior, stopped, failure in (("dies", {"dies_after": 2}, "server_exited", "out_of_memory_while_running"), ("engine", {"engine_dies_after": 2}, "server_exited", "container_died"),
                                                 ("changes", {"later": {"gpu_memory_utilization": "0.5"}}, "server_changed_during_the_run", None), ("long", {"too_long": True}, "context_too_small", None), ("sampler", {"sampler": {"repetition_penalty": 1.1}}, "server_used_another_sampler", None),
                                                 ("silent", {"silent": True}, "server_log_does_not_account_for_every_reply", None), ("uncounted", {"uncounted": True}, "server_log_does_not_account_for_every_reply", None)):
            with self.subTest(name=name):
                report = self.run_perf(vllm_request(self.work / ("model-" + name), levels=(1,), **behavior), name)
                self.assertEqual((report["state"], report["stopped_by"], report["server_failure"], report["sampler_confirmed_by_server_log"]), ("incomplete", stopped, failure, False))


if __name__ == "__main__":
    unittest.main()
