"""Experimental offline context planner (infergrade.context_capacity).

Every GGUF here is SYNTHETIC: a hand-built metadata header with no tensors. No model, runtime, server or network.
"""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
import re
import struct
import tempfile
import unittest

from infergrade import context_capacity as cc
from infergrade.memory_fit import GIB, estimate_memory_fit

U32, I32, F32, STRING, ARRAY, U64 = 4, 5, 6, 8, 9, 10
STEP = cc.CONTEXT_STEP_TOKENS
# 32 layers * 2 * 8 KV heads * (4096 / 32) * 2 bytes = 131072 bytes of KV per context token.
LLAMA = {"general.architecture": "llama", "llama.block_count": 32, "llama.embedding_length": 4096,
         "llama.attention.head_count": 32, "llama.attention.head_count_kv": 8, "llama.context_length": 32768}
ARCHITECTURE = {"layer_count": 32, "embedding_length": 4096, "attention_head_count": 32,
                "attention_head_count_kv": 8, "kv_element_bytes": 2}
SIZE = 4 * GIB


def _string(value):
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _value(value):
    if isinstance(value, str):
        return struct.pack("<I", STRING) + _string(value)
    if isinstance(value, float):
        return struct.pack("<If", F32, value)
    if isinstance(value, list):
        return struct.pack("<IIQ", ARRAY, U32, len(value)) + b"".join(struct.pack("<I", item) for item in value)
    return struct.pack("<II", U32, value)


def write_gguf(directory, entries, name="model.gguf"):
    """Write a GGUF v3 header holding only the given metadata entries."""
    path = os.path.join(directory, name)
    with open(path, "wb") as handle:
        handle.write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(entries)))
        for key, value in entries.items():
            handle.write(_string(key) + _value(value))
    return path


def changed(**updates):
    entries = dict(LLAMA)
    for key, value in updates.items():
        key = key.replace("__", ".")
        if value is None:
            entries.pop(key)
        else:
            entries[key] = value
    return entries


class ContextCapacityCase(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)

    def read(self, entries):
        return cc.read_gguf_context_metadata(write_gguf(self.tempdir.name, entries))

    def plan(self, budget_gib, sequences=cc.DEFAULT_SEQUENCES, entries=LLAMA, size=SIZE):
        return cc.plan_context_capacity(self.read(entries), size, int(budget_gib * GIB), sequences)

    def codes(self, entries):
        return [item["code"] for item in self.read(entries)["refusal_reasons"]]

    def cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                code = cc.main(list(argv))
            except SystemExit as exc:  # argparse usage errors
                code = exc.code
        return code, out.getvalue(), err.getvalue()


class ReaderTests(ContextCapacityCase):
    def test_reads_the_estimator_fields(self):
        entries = dict(LLAMA)
        entries["tokenizer.ggml.token_type"] = [1, 2, 3]  # arrays outside the architecture are skipped
        entries["general.name"] = "synthetic"
        result = self.read(entries)
        self.assertEqual(result["refusal_reasons"], [])
        self.assertEqual(result["architecture"], "llama")
        self.assertEqual(result["metadata"], {"layer_count": 32, "embedding_length": 4096,
                                              "attention_head_count": 32, "attention_head_count_kv": 8,
                                              "attention_head_dimension": 128,
                                              "head_dimension_source": "embedding_length_over_head_count",
                                              "trained_context_length": 32768})

    def test_missing_keys_are_named_and_no_metadata_is_returned(self):
        result = self.read(changed(llama__attention__head_count_kv=None, llama__context_length=None))
        self.assertIsNone(result["metadata"])
        self.assertEqual([item["code"] for item in result["refusal_reasons"]], ["missing_key", "missing_key"])
        self.assertIn("llama.attention.head_count_kv", result["refusal_reasons"][0]["detail"])

    def test_missing_architecture(self):
        self.assertEqual(self.codes(changed(general__architecture=None)), ["architecture_missing"])

    def test_per_layer_array_is_refused(self):
        self.assertEqual(self.codes(changed(llama__attention__head_count_kv=[8] * 32)), ["per_layer_array"])

    def test_non_integer_value_is_refused(self):
        self.assertEqual(self.codes(changed(llama__block_count=1.5)), ["invalid_value"])

    def test_excluded_architectures_and_cache_layouts(self):
        rwkv = {key.replace("llama", "rwkv7"): value for key, value in LLAMA.items()}
        rwkv["general.architecture"] = "rwkv7"
        self.assertEqual(self.codes(rwkv), ["excluded_architecture"])
        self.assertEqual(self.codes(changed(llama__attention__sliding_window=1024)), ["sliding_window_attention"])
        self.assertEqual(self.codes(changed(llama__ssm__conv_kernel=4)), ["recurrent_or_hybrid_state"])
        # One declared length that differs from the default the other one takes: no single head dimension.
        self.assertEqual(self.codes(changed(llama__attention__key_length=256)),
                         ["head_dimension_differs_from_formula"])
        self.assertEqual(self.codes(changed(llama__attention__key_length=256, llama__attention__value_length=192)),
                         ["head_dimension_differs_from_formula"])
        self.assertEqual(self.codes(changed(llama__attention__key_length=[128] * 32)), ["per_layer_array"])
        self.assertEqual(self.codes(changed(llama__attention__value_length=1.5)), ["invalid_value"])
        self.assertEqual(self.codes(changed(llama__attention__value_length=256)),
                         ["head_dimension_differs_from_formula"])
        self.assertEqual(self.codes(changed(llama__attention__key_length=0)), ["invalid_value"])
        # One length declared and equal to the quotient is not a declared head dimension.
        alone = self.read(changed(llama__attention__key_length=128))
        self.assertEqual(alone["metadata"]["head_dimension_source"], "embedding_length_over_head_count")
        self.assertEqual(self.codes(changed(split__count=3)), ["split_gguf_file"])
        self.assertEqual(self.codes(changed(llama__attention__key_length=128)), [])

    def test_zero_sliding_window_is_accepted_only_for_phi3(self):
        phi = {key.replace("llama", "phi3"): value for key, value in LLAMA.items()}
        phi["general.architecture"] = "phi3"
        accepted = self.read(dict(phi, **{"phi3.attention.sliding_window": 0}))
        self.assertEqual(accepted["refusal_reasons"], [])
        self.assertEqual(accepted["metadata"], self.read(phi)["metadata"])
        refused = ["sliding_window_attention"]
        for value in (1, 2047, 262144, 0.0, [0], [0, 0], "0"):
            with self.subTest(value=value):
                self.assertEqual(self.codes(dict(phi, **{"phi3.attention.sliding_window": value})), refused)
        self.assertEqual(self.codes(dict(phi, **{"phi3.attention.sliding_window": 0,
                                                 "phi3.attention.sliding_window_pattern": 2})), refused)
        for name in ("llama", "phimoe", "Phi3", "phi-3"):
            with self.subTest(architecture=name):
                other = {key.replace("llama", name): value for key, value in LLAMA.items()}
                other.update({"general.architecture": name, name + ".attention.sliding_window": 0})
                self.assertEqual(self.codes(other), refused)
        self.assertEqual(self.codes(dict(phi, **{"phi3.attention.kv_lora_rank": 0})), ["mla_attention"])

    def test_unreadable_files_are_invalid_input(self):
        for payload in (b"", b"GGML", b"GGUF" + struct.pack("<IQQ", 3, 0, 5)):
            path = os.path.join(self.tempdir.name, "bad.gguf")
            with open(path, "wb") as handle:
                handle.write(payload)
            with self.assertRaises(cc.InputError):
                cc.read_gguf_context_metadata(path)
        with self.assertRaises(cc.InputError):
            cc.read_gguf_context_metadata(os.path.join(self.tempdir.name, "absent.gguf"))


# The attention geometry of a real Qwen3-4B file: 2560 / 32 is 80, but the file declares 128 for key and value.
QWEN3_4B = {"general.architecture": "qwen3", "qwen3.block_count": 36, "qwen3.embedding_length": 2560,
            "qwen3.attention.head_count": 32, "qwen3.attention.head_count_kv": 8, "qwen3.context_length": 40960,
            "qwen3.attention.key_length": 128, "qwen3.attention.value_length": 128}


class DeclaredHeadDimensionTests(ContextCapacityCase):
    def test_declared_key_and_value_length_is_read_and_named(self):
        result = self.read(QWEN3_4B)
        self.assertEqual(result["refusal_reasons"], [])
        self.assertEqual(result["metadata"]["attention_head_dimension"], 128)
        self.assertEqual(result["metadata"]["embedding_length"], 2560)
        self.assertEqual(result["metadata"]["head_dimension_source"], "declared_key_and_value_length")

    def test_estimate_uses_the_declared_dimension_not_the_quotient(self):
        # 36 layers * 2 * 8 KV heads * 128 * 2 bytes = 147456 bytes per token; with 80 it would be 92160.
        size = 2 * GIB
        result = self.plan(4, [1], entries=QWEN3_4B, size=size)
        self.assertEqual(result["status"], "estimated")
        self.assertEqual(result["model_metadata"]["head_dimension_source"], "declared_key_and_value_length")
        self.assertEqual(result["model_metadata"]["embedding_length"], 2560)
        entry = result["rows"][0]["conservative"]
        # High overhead is 1 GiB, leaving 1 GiB of KV: 7281 tokens at 147456 bytes, 7168 on the 256-token step.
        self.assertEqual(entry["max_context_per_sequence_tokens"], 7168)
        self.assertEqual(entry["estimated_allocation_bytes"], size + GIB + 7168 * 147456)
        # The quotient would have allowed 11651 tokens (11520 on the step) for the same budget.
        self.assertLess(entry["max_context_per_sequence_tokens"], 11520)

    def test_policy_still_checks_the_real_embedding_length(self):
        # 2561 is not divisible by 32 heads. Declared lengths must not hide that from the policy's own check.
        entries = dict(QWEN3_4B, **{"qwen3.embedding_length": 2561})
        result = self.plan(4, [1], entries=entries, size=2 * GIB)
        self.assertEqual(result["status"], "refused")
        self.assertEqual([item["code"] for item in result["refusal_reasons"]], ["architecture_rejected_by_policy"])

    def test_planner_refuses_a_head_dimension_that_does_not_match_its_source(self):
        gguf = self.read(QWEN3_4B)
        for patch in ({"head_dimension_source": "embedding_length_over_head_count"},  # 128 is not the quotient
                      {"attention_head_dimension": 0}, {"attention_head_dimension": True},
                      {"attention_head_dimension": 1.5}, {"head_dimension_source": "guessed"}):
            broken = dict(gguf, metadata=dict(gguf["metadata"], **patch))
            result = cc.plan_context_capacity(broken, 2 * GIB, 4 * GIB, [1])
            self.assertEqual(result["status"], "refused", patch)
            self.assertEqual([item["code"] for item in result["refusal_reasons"]], ["invalid_value"], patch)
        missing = dict(gguf["metadata"])
        del missing["attention_head_dimension"]
        result = cc.plan_context_capacity(dict(gguf, metadata=missing), 2 * GIB, 4 * GIB, [1])
        self.assertEqual(result["status"], "refused")

    def test_json_output_names_the_declared_dimension(self):
        path = write_gguf(self.tempdir.name, QWEN3_4B, name="qwen.gguf")
        with open(path, "ab") as handle:
            handle.truncate(2 * GIB)
        code, out, _ = self.cli(path, "--memory-gb", "4", "--json")
        self.assertEqual(code, 0)
        meta = json.loads(out)["model_metadata"]
        self.assertEqual((meta["embedding_length"], meta["attention_head_dimension"], meta["head_dimension_source"]),
                         (2560, 128, "declared_key_and_value_length"))

    def test_text_output_says_where_the_head_dimension_came_from(self):
        path = write_gguf(self.tempdir.name, QWEN3_4B, name="qwen.gguf")
        with open(path, "ab") as handle:
            handle.truncate(2 * GIB)
        code, out, _ = self.cli(path, "--memory-gb", "4")
        self.assertEqual(code, 0)
        self.assertIn("Head dimension 128, from the key and value length the file declares", out)
        self.assertIn("embedding / heads is 80", out)


class PlannerTests(ContextCapacityCase):
    def test_known_boundary(self):
        # High overhead is max(1 GiB, 20% of 4 GiB) = 1 GiB, so 6 GiB leaves 1 GiB of KV = 8192 tokens.
        result = self.plan(6, [1, 2])
        self.assertEqual(result["status"], "estimated")
        self.assertEqual(result["format"], "infergrade.experimental.context_capacity.v0")
        self.assertEqual(result["estimator_version"], "memory_fit_v1")
        self.assertEqual(result["policy_id"], "gguf_artifact_memory_fit_v1")
        self.assertEqual(result["fit_verdict"], "not_evaluated")
        self.assertFalse(result["support_proof"])
        one, two = result["rows"]
        self.assertEqual(one["conservative"]["max_context_per_sequence_tokens"], 8192)
        self.assertEqual(one["conservative"]["binding_limit"], "memory_budget")
        self.assertEqual(one["conservative"]["estimated_allocation_bytes"], 6 * GIB)
        self.assertEqual(two["conservative"]["max_context_per_sequence_tokens"], 4096)
        self.assertEqual(two["conservative"]["total_context_tokens"], 8192)
        # Low overhead is 256 MiB, so the optimistic reading has 768 MiB more for KV.
        self.assertEqual(one["optimistic"]["max_context_per_sequence_tokens"], 8192 + 6144)
        # 80% of 6 GiB leaves no room above weights plus high overhead.
        self.assertIsNone(one["conservative_with_policy_headroom"]["max_context_per_sequence_tokens"])
        self.assertEqual(one["conservative_with_policy_headroom"]["binding_limit"], "no_context_within_budget")

    def test_boundary_agrees_with_the_estimator(self):
        budget = int(7.3 * GIB)
        result = self.plan(7.3, [1, 3, 4])
        for row in result["rows"]:
            for name, key, ratio in (("conservative", "estimate_range_high_bytes", 1.0),
                                     ("optimistic", "estimate_range_low_bytes", 1.0),
                                     ("conservative_with_policy_headroom", "estimate_range_high_bytes", 0.8)):
                tokens = row[name]["max_context_per_sequence_tokens"]
                self.assertEqual(row[name]["binding_limit"], "memory_budget")
                self.assertEqual(tokens % STEP, 0)

                def needed(per_sequence):
                    return estimate_memory_fit(context_tokens=row["sequences"] * per_sequence,
                                               model_weights_bytes=SIZE,
                                               architecture=ARCHITECTURE)["required_memory"][key]
                self.assertLessEqual(needed(tokens), ratio * budget)
                self.assertGreater(needed(tokens + STEP), ratio * budget)
                self.assertEqual(row[name]["estimated_allocation_bytes"], needed(tokens))

    def test_more_sequences_never_allow_more_context_per_sequence(self):
        rows = self.plan(7.3, [8, 1, 4, 2])["rows"]
        self.assertEqual([row["sequences"] for row in rows], [1, 2, 4, 8])
        for name in ("conservative", "optimistic", "conservative_with_policy_headroom"):
            contexts = [row[name]["max_context_per_sequence_tokens"] for row in rows]
            self.assertEqual(contexts, sorted(contexts, reverse=True))
            self.assertGreater(contexts[0], contexts[-1])
        for row in rows:
            self.assertLessEqual(row["conservative_with_policy_headroom"]["max_context_per_sequence_tokens"],
                                 row["conservative"]["max_context_per_sequence_tokens"])
            self.assertLessEqual(row["conservative"]["max_context_per_sequence_tokens"],
                                 row["optimistic"]["max_context_per_sequence_tokens"])

    def test_larger_budget_allows_more_context(self):
        contexts = [self.plan(budget, [2])["rows"][0]["conservative"]["max_context_per_sequence_tokens"]
                    for budget in (6, 7, 8)]
        self.assertEqual(contexts, sorted(contexts))
        self.assertLess(contexts[0], contexts[2])

    def test_trained_context_caps_each_sequence(self):
        entries = changed(llama__context_length=5000)  # not a multiple of the step
        rows = self.plan(64, [1, 2], entries)["rows"]
        for row in rows:
            self.assertEqual(row["conservative"]["max_context_per_sequence_tokens"], 5000)
            self.assertEqual(row["conservative"]["binding_limit"], "trained_context_length")
        tight = self.plan(6, [1, 4], entries)["rows"]
        self.assertEqual(tight[0]["conservative"]["binding_limit"], "trained_context_length")
        self.assertEqual(tight[1]["conservative"]["binding_limit"], "memory_budget")
        self.assertEqual(tight[1]["conservative"]["max_context_per_sequence_tokens"], 2048)

    def test_budget_too_small_for_the_weights(self):
        result = self.plan(3)
        self.assertEqual(result["status"], "refused")
        self.assertEqual(result["rows"], [])
        self.assertEqual([item["code"] for item in result["refusal_reasons"]],
                         ["artifact_size_exceeds_memory_budget"])

    def test_budget_above_the_weights_but_below_any_context(self):
        result = self.plan(4.1, [1])
        self.assertEqual(result["status"], "estimated")
        for name in ("conservative", "optimistic", "conservative_with_policy_headroom"):
            self.assertIsNone(result["rows"][0][name]["max_context_per_sequence_tokens"])
            self.assertEqual(result["rows"][0][name]["binding_limit"], "no_context_within_budget")

    def test_reader_refusals_carry_through_without_rows(self):
        result = self.plan(64, entries=changed(llama__attention__head_count=None))
        self.assertEqual(result["status"], "refused")
        self.assertEqual(result["rows"], [])
        self.assertEqual(result["refusal_reasons"][0]["code"], "missing_key")
        self.assertEqual(result["model_metadata"], {"architecture": "llama", "source": "gguf_metadata"})

    def test_geometry_the_policy_rejects_is_refused(self):
        for entries in (changed(llama__attention__head_count=30),       # 4096 not divisible by 30
                        changed(llama__attention__head_count_kv=64)):  # more KV heads than heads
            result = self.plan(64, entries=entries)
            self.assertEqual([item["code"] for item in result["refusal_reasons"]],
                             ["architecture_rejected_by_policy"])
            self.assertEqual(result["rows"], [])

    def test_invalid_planner_inputs(self):
        gguf = self.read(LLAMA)
        for size, budget, sequences in ((0, GIB, [1]), (SIZE, -1, [1]), (SIZE, True, [1]), (SIZE, 8 * GIB, []),
                                        (SIZE, 8 * GIB, [0]), (SIZE, 8 * GIB, [1, 1]), (SIZE, 8 * GIB, [1.5]),
                                        (SIZE, 8 * GIB, [257]), (SIZE, 8 * GIB, list(range(1, 18)))):
            with self.assertRaises(cc.InputError):
                cc.plan_context_capacity(gguf, size, budget, sequences)


class CliTests(ContextCapacityCase):
    def test_json_shape(self):
        path = write_gguf(self.tempdir.name, LLAMA)
        code, out, err = self.cli(path, "--memory-gb", "2", "--json")
        self.assertEqual((code, err), (0, ""))
        result = json.loads(out)
        self.assertEqual(set(result), {
            "format", "estimator_version", "policy_id", "status", "evidence_tier", "fit_verdict", "support_proof",
            "model_loaded", "inputs", "model_metadata", "budget_ratios", "assumptions", "rows", "refusal_reasons",
            "confirm_with", "cannot_claim"})
        self.assertEqual(result["inputs"], {
            "artifact_size_bytes": os.path.getsize(path), "artifact_size_source": "local_file_stat",
            "memory_budget_bytes": 2 * GIB, "sequences": [1, 2, 4, 8], "context_step_tokens": STEP})
        self.assertFalse(result["model_loaded"])
        self.assertEqual(result["budget_ratios"]["policy_headroom_max_inclusive"], 0.8)
        self.assertIn("total_context_is_sequences_times_per_sequence_context",
                      [item["id"] for item in result["assumptions"]])
        self.assertEqual([row["sequences"] for row in result["rows"]], [1, 2, 4, 8])
        # A tiny synthetic file: 2 GiB minus 1 GiB of high overhead leaves just under 8192 tokens of KV.
        self.assertEqual(result["rows"][0]["conservative"]["max_context_per_sequence_tokens"], 8192 - STEP)
        self.assertEqual(set(result["rows"][0]["conservative"]), {
            "estimate_range", "max_context_per_sequence_tokens", "total_context_tokens",
            "estimated_allocation_bytes", "binding_limit"})
        self.assertNotIn(self.tempdir.name, out)

    def test_text_output_is_worded_as_an_estimate(self):
        path = write_gguf(self.tempdir.name, LLAMA)
        code, out, _ = self.cli(path, "--memory-gb", "64", "--sequences", "1,16")
        self.assertEqual(code, 0)
        self.assertIn("ESTIMATE", out)
        self.assertIn("The model was not loaded.", out)
        self.assertIn("32768*", out)
        self.assertIn("Only a real load confirms this", out)
        self.assertIsNone(re.search(r"\b(fits|fit|supported|supports|will run|tok/s)\b", out))
        self.assertTrue(out.isascii())

    def test_refusal_is_a_printed_result(self):
        path = write_gguf(self.tempdir.name, changed(llama__attention__sliding_window=512))
        code, out, err = self.cli(path, "--memory-gb", "16")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("No estimate", out)
        self.assertIn("sliding_window_attention", out)
        code, out, _ = self.cli(path, "--memory-gb", "16", "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["status"], "refused")

    def test_invalid_input_exits_2(self):
        path = write_gguf(self.tempdir.name, LLAMA)
        not_gguf = os.path.join(self.tempdir.name, "notes.txt")
        with open(not_gguf, "w") as handle:
            handle.write("not a model")
        for argv in ((path,), (path, "--memory-gb", "0"), (path, "--memory-gb", "nan"),
                     (path, "--memory-gb", "-4"), (path, "--memory-gb", "8", "--sequences", "1,,2"),
                     (path, "--memory-gb", "8", "--sequences", "0"),
                     (path, "--memory-gb", "8", "--sequences", "2,2"),
                     (path, "--memory-gb", "8", "--sequences", "1.5"),
                     (not_gguf, "--memory-gb", "8"),
                     (os.path.join(self.tempdir.name, "absent.gguf"), "--memory-gb", "8")):
            code, out, err = self.cli(*argv)
            self.assertEqual(code, 2, argv)
            self.assertEqual(out, "")
            self.assertNotIn("Traceback", err)


if __name__ == "__main__":
    unittest.main()
