import hashlib
import io
import json
import os
import struct
import tempfile
import unittest
from unittest import mock

from infergrade import model_chat_template as template
from infergrade.adapters.llama_cpp import (
    LlamaCppAdapter, _prepare_llama_server_chat, _uses_native_chat_template_server)
from infergrade.answer_constraints import MMLU
from infergrade.capabilities import (
    CAPABILITY_BENCHMARKS, CapabilityCheckpointError, _benchmark_spec_for_request, _case_benchmark_protocol_identity,
    _generate_predictions, _generate_stateful_tool_loop_prediction)
from infergrade.models import RunRequest
from infergrade.profiles import DIRECT_ANSWER_GENERATION_PRESET
from infergrade.runner import run_infergrade

TEMPLATE = b"{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}"
TEMPLATE_ID = "gguf:" + hashlib.sha256(TEMPLATE).hexdigest()
SEND = "infergrade.adapters.llama_cpp._open_server_request"


def text(value):
    raw = value if isinstance(value, bytes) else value.encode()
    return struct.pack("<Q", len(raw)) + raw


def entry(key, value):
    return text(key) + struct.pack("<I", 8) + text(value)


def vocabulary(count):
    return (text("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, count)
            + b"".join(text("t%d" % index) for index in range(count)))


def gguf(entries, count=None):
    return b"GGUF" + struct.pack("<IQQ", 3, 0, len(entries) if count is None else count) + b"".join(entries)


def stream(*events):
    return io.BytesIO(b"".join(b"data: " + json.dumps(event).encode() + b"\n" for event in events) + b"data: [DONE]\n")


def delta(finish=None, **fields):
    return {"choices": [{"delta": fields, "finish_reason": finish}]}


class ModelChatTemplateTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        # An architecture no family list knows, with a real-sized vocabulary before the template.
        self.model = self.write("model.gguf", gguf([
            entry("general.architecture", "brandnew_moe"), vocabulary(120000),
            entry(template.CHAT_TEMPLATE_KEY, TEMPLATE)]))

    def write(self, name, payload):
        path = os.path.join(self.folder.name, name)
        with open(path, "wb") as handle:
            handle.write(payload)
        return path

    def request(self, **changes):
        values = dict(model="local/test", quant_artifact=self.model, backend="llama.cpp", tier="canary",
                      execution_mode="local_native", simulate=False, output_dir=self.folder.name,
                      generation_preset=template.MODEL_CHAT_TEMPLATE_PRESET)
        return RunRequest(**{**values, **changes})

    # Reading the file -------------------------------------------------------

    def test_reads_exact_template_bytes_past_a_large_vocabulary(self):
        self.assertEqual(template.read_gguf_chat_template(self.model), TEMPLATE)
        self.assertEqual(template.require_chat_template_id(self.request()), TEMPLATE_ID)

    def test_missing_empty_and_builtin_names_are_not_templates(self):
        # llama-server would answer all of these with its own ChatML template.
        for entries in ([], [entry(template.CHAT_TEMPLATE_KEY, "")], [entry(template.CHAT_TEMPLATE_KEY, " \n")],
                        [entry(template.CHAT_TEMPLATE_KEY, "chatml")],
                        [entry(template.CHAT_TEMPLATE_KEY + ".tool_use", TEMPLATE)]):
            path = self.write("base.gguf", gguf(entries))
            self.assertIsNone(template.read_gguf_chat_template(path))
            with self.assertRaisesRegex(template.ModelChatTemplateError, "has none"):
                template.require_chat_template_id(self.request(quant_artifact=path))

    def test_unreadable_header_is_an_error_not_a_missing_template(self):
        key = text(template.CHAT_TEMPLATE_KEY)
        for payload in (b"NOPE", b"GGUF\x03", gguf([entry("a", "b")], count=2), gguf([], count=10**9),
                        gguf([key + struct.pack("<I", 4) + b"\0\0\0\0"]),
                        gguf([key + struct.pack("<IQ", 8, template.MAX_TEMPLATE_BYTES + 1)]),
                        gguf([key + struct.pack("<IQ", 8, 50) + b"short"])):
            path = self.write("bad.gguf", payload)
            with self.assertRaises(ValueError):
                template.read_gguf_chat_template(path)
            with self.assertRaisesRegex(template.ModelChatTemplateError, "could not read"):
                template.require_chat_template_id(self.request(quant_artifact=path))
        with self.assertRaisesRegex(template.ModelChatTemplateError, "could not read"):
            template.require_chat_template_id(self.request(quant_artifact=None))

    # Refusing ---------------------------------------------------------------

    def test_refuses_setups_that_could_not_use_the_files_template(self):
        for changes, expected in (
            ({"execution_mode": "local_container"}, "local_native"),
            ({"execution_mode": "cloud_container"}, "local_native"),
            ({"backend": "vllm"}, "llama.cpp backend"),
            ({"backend_flags": ["--chat-template", "chatml"]}, "--chat-template"),
            ({"backend_flags": ["-ngl 99 --chat-template-file=x"]}, "--chat-template-file"),
            ({"backend_flags": ["--reasoning-format", "none"]}, "--reasoning-format"),
        ):
            with self.subTest(changes=changes):
                with self.assertRaisesRegex(template.ModelChatTemplateError, expected):
                    template.refuse_unsupported_run(self.request(**changes))
                # The same setup is fine under an older preset.
                template.refuse_unsupported_run(self.request(**changes, generation_preset="deterministic_v1"))
        with mock.patch.dict(os.environ, {"LLAMA_ARG_CHAT_TEMPLATE": "chatml"}):
            with self.assertRaisesRegex(template.ModelChatTemplateError, "LLAMA_ARG_CHAT_TEMPLATE"):
                template.refuse_unsupported_run(self.request())
        template.refuse_unsupported_run(self.request(backend_flags=["-ngl", "99"]))

    @mock.patch("infergrade.runner.get_adapter")
    def test_run_stops_before_choosing_a_backend(self, get_adapter):
        with self.assertRaises(template.ModelChatTemplateError):
            run_infergrade(self.request(execution_mode="local_container"))
        get_adapter.assert_not_called()

    @mock.patch("infergrade.adapters.llama_cpp.subprocess.run")
    def test_generation_never_falls_back_to_raw_text(self, run):
        base = self.write("base.gguf", gguf([]))
        for changes in ({"quant_artifact": base}, {"execution_mode": "local_container"}):
            with self.assertRaises(template.ModelChatTemplateError):
                LlamaCppAdapter().generate_text(self.request(**changes), "Question?", 16)
        run.assert_not_called()

    # Choosing the path ------------------------------------------------------

    def test_only_this_preset_templates_an_unknown_architecture(self):
        self.assertTrue(_uses_native_chat_template_server(self.request()))
        for preset in ("deterministic_v1", DIRECT_ANSWER_GENERATION_PRESET):
            request = self.request(generation_preset=preset)
            self.assertFalse(_uses_native_chat_template_server(request))
            self.assertEqual(_prepare_llama_server_chat(request, "Question?"), (None, None))

    def test_known_family_keeps_its_existing_transform_under_older_presets(self):
        request = self.request(generation_preset=DIRECT_ANSWER_GENERATION_PRESET,
                               ontology_hints={"architecture": "qwen35"})
        _, transform = _prepare_llama_server_chat(request, "Question?")
        self.assertEqual(transform, {
            "id": "qwen_chat_template_disable_thinking_v2", "policy_id": DIRECT_ANSWER_GENERATION_PRESET,
            "state": "chat_template_disable_thinking_with_zero_budget_single_user_prompt",
            "placement": "structured_messages"})

    def test_messages_keep_the_question_whole(self):
        quoted = "Fix this chat:\nUser: hi\nAssistant: hello\nUse two sentences.\n"
        self.assertEqual(template.chat_messages(quoted),
                         ([{"role": "user", "content": quoted}], "single_user_message"))
        self.assertEqual(template.chat_messages("Be brief.\n\nUser: Why?\nAssistant:"), (
            [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Why?"}], "structured_messages"))
        self.assertEqual(template.chat_messages("\nUser: Why?\nAssistant: ")[0], [{"role": "user", "content": "Why?"}])
        with self.assertRaises(template.ModelChatTemplateError):
            template.chat_messages(" \n")

    def test_server_command_turns_templates_on_only_for_this_preset(self):
        adapter = LlamaCppAdapter()
        command = lambda preset: adapter._build_llama_server_command("m.gguf", 4096, self.request(  # noqa: E731
            generation_preset=preset, backend_flags=["-ngl", "99"]))
        self.assertEqual(command(template.MODEL_CHAT_TEMPLATE_PRESET).count("--jinja"), 1)
        self.assertNotIn("--jinja", command("deterministic_v1"))

    # Replies ----------------------------------------------------------------

    def generate(self, *events, benchmark="ifeval", cases=None, request=None):
        request = request or self.request()
        spec = _benchmark_spec_for_request(request, benchmark)
        cases = cases or [{"case_id": "one", "prompt": "Write a poem."}]
        with mock.patch.object(LlamaCppAdapter, "_ensure_capability_server_session",
                               return_value={"base_url": "http://127.0.0.1:1"}), \
                mock.patch(SEND, side_effect=lambda *_a, **_k: stream(*events)) as send:
            adapter = LlamaCppAdapter()
            with adapter.capability_server_session():
                rows = _generate_predictions(adapter, request, spec, cases)
        return spec, cases, rows, [json.loads(call.args[0].data) for call in send.call_args_list]

    def test_reply_records_template_request_and_observed_thinking(self):
        _, _, [row], [sent] = self.generate(
            delta(reasoning_content="hmm, "), delta(reasoning_content="rhyme"),
            delta(content="<think>oops</think> Roses"), delta(finish="stop"))
        self.assertEqual(sent["messages"], [{"role": "user", "content": "Write a poem."}])
        self.assertEqual(sent["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual((sent["thinking_budget_tokens"], sent["max_tokens"]), (0, 2048))
        self.assertEqual(row["chat_template_id"], TEMPLATE_ID)
        self.assertEqual(row["generation_prompt_transform"]["chat_template_id"], TEMPLATE_ID)
        self.assertEqual(row["thinking"], {"requested": "off", "reasoning_content_chars": 10, "inline_think_tags": 2})
        # Observed, never cleaned up: the scorer sees what the model wrote.
        self.assertEqual(row["response"], "<think>oops</think> Roses")
        self.assertIs(row["token_budget_exhausted"], False)

    def test_budget_spent_on_hidden_thinking_is_the_models_result_not_a_runtime_failure(self):
        _, _, [row], _ = self.generate(delta(reasoning_content="x" * 40), delta(finish="length"))
        self.assertEqual((row["generation_status"], row["generation_failure_kind"]), ("failed", "model_output"))
        self.assertEqual(row["thinking"]["reasoning_content_chars"], 40)
        self.assertIs(row["token_budget_exhausted"], True)
        self.assertEqual(template.summarize_replies([row]), {
            "generation_preset_id": template.MODEL_CHAT_TEMPLATE_PRESET, "chat_template_ids": [TEMPLATE_ID],
            "thinking_requested": "off", "reply_count": 1, "truncated_reply_count": 1,
            "replies_with_hidden_thinking": 1, "replies_with_inline_think_tags": 0})

    def test_constrained_choice_keeps_its_grammar(self):
        constraint = MMLU
        messages, transform = _prepare_llama_server_chat(
            self.request(), "Pick one.\nUser: a\nAssistant:", answer_constraint=constraint)
        self.assertEqual(messages, [{"role": "user", "content": "Pick one.\nUser: a\nAssistant:"}])
        self.assertEqual(transform["generation_constraint"], constraint[0])

    def test_tool_loop_totals_its_turns(self):
        adapter = mock.Mock()
        adapter.generate_text.return_value = {
            "text": "not a call", "status": "completed", "chat_template_id": TEMPLATE_ID,
            "thinking": {"requested": "off", "reasoning_content_chars": 3, "inline_think_tags": 1}}
        case = {"case_id": "one", "steps": [{"expected_call": {"name": "finish"}}]}
        with mock.patch("infergrade.capabilities.build_stateful_tool_loop_prompt", return_value="go"):
            row = _generate_stateful_tool_loop_prediction(
                adapter, self.request(), CAPABILITY_BENCHMARKS["stateful_tool_loop_diagnostic_v1"], case)
        self.assertEqual(row["chat_template_id"], TEMPLATE_ID)
        self.assertEqual(row["thinking"], {"requested": "off", "reasoning_content_chars": 3, "inline_think_tags": 1})

    # Caps and identity ------------------------------------------------------

    def test_only_free_form_instruction_tasks_get_the_longer_cap(self):
        for name, spec in CAPABILITY_BENCHMARKS.items():
            used = _benchmark_spec_for_request(self.request(), name).generation_max_tokens
            expected = 2048 if spec.benchmark_kind == "instruction_following" else spec.generation_max_tokens
            self.assertEqual(used, expected, name)
            for preset in ("deterministic_v1", DIRECT_ANSWER_GENERATION_PRESET, None):
                older = _benchmark_spec_for_request(self.request(generation_preset=preset), name)
                self.assertEqual(older.generation_max_tokens, spec.generation_max_tokens)

    def test_identity_names_the_template_and_moves_with_it(self):
        spec, cases, rows, _ = self.generate(delta(content="Roses"), delta(finish="stop"))
        identity = lambda predictions: _case_benchmark_protocol_identity(  # noqa: E731
            spec, cases, predictions,
            {"scoring_policy": "p", "native_evaluator": {"bundle_receipt_sha256": "a" * 64}},
            {"score_policy_id": "s", "execution_pattern": "e"})
        changed = [{**row, "chat_template_id": "gguf:" + "0" * 64} for row in rows]
        plain = [{key: value for key, value in row.items() if key not in ("chat_template_id", "thinking")} for row in rows]
        self.assertEqual(identity(rows), identity(list(rows)))
        self.assertNotEqual(identity(rows), identity(changed))
        self.assertNotEqual(identity(rows), identity(plain))

    def test_resume_refuses_replies_from_a_different_template(self):
        self.generate(delta(content="Roses"), delta(finish="stop"))
        self.write("model.gguf", gguf([entry(template.CHAT_TEMPLATE_KEY, b"different")]))
        with self.assertRaises(CapabilityCheckpointError):
            self.generate(delta(content="Roses"), delta(finish="stop"), request=self.request(resume=True))

    def test_result_record_names_the_template_only_for_real_runs_of_this_preset(self):
        self.assertEqual(template.result_chat_template_id(self.request()), TEMPLATE_ID)
        self.assertIsNone(template.result_chat_template_id(self.request(generation_preset="deterministic_v1")))
        self.assertIsNone(template.result_chat_template_id(self.request(simulate=True, quant_artifact=None)))


if __name__ == "__main__":
    unittest.main()
