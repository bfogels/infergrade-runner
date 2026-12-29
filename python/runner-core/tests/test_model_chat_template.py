import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import hashlib
import io
import json
import os
import pathlib
import struct
import tempfile
import unittest
from unittest import mock

from infergrade import model_chat_template as template
from infergrade.adapters.llama_cpp import (
    LlamaCppAdapter, _prepare_llama_server_chat, _uses_native_chat_template_server)
from infergrade.answer_constraints import MMLU
from infergrade.benchmark_catalog import DIRECT_ANSWER_PROTOCOL_CHECK_IDS, normalize_request_selection
from infergrade.capabilities import (
    CAPABILITY_BENCHMARKS, CapabilityCheckpointError, _benchmark_spec_for_request, _case_benchmark_protocol_identity,
    _case_checkpoint_fingerprint,
    _generate_predictions, _generate_stateful_tool_loop_prediction, _multiturn_chat_memory_cases)
from infergrade.models import RunRequest
from infergrade.profiles import DIRECT_ANSWER_GENERATION_PRESET
from infergrade.runner import run_infergrade
import own_python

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


class ModelFile(unittest.TestCase):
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


class ModelChatTemplateTests(ModelFile):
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
                        gguf([key + struct.pack("<IQ", 8, 50) + b"short"]),
                        # Damage after a good template still condemns the file.
                        gguf([entry(template.CHAT_TEMPLATE_KEY, TEMPLATE), entry("a", "b")[:-1]]),
                        gguf([entry(template.CHAT_TEMPLATE_KEY, TEMPLATE), text("v") + struct.pack("<IIQ", 9, 6, 99)]),
                        gguf([entry(template.CHAT_TEMPLATE_KEY, TEMPLATE)], count=2),
                        gguf([entry(template.CHAT_TEMPLATE_KEY, TEMPLATE)] * 2),
                        gguf([text("deep") + struct.pack("<I", 9) + struct.pack("<IQ", 9, 1) * 5000])):
            path = self.write("bad.gguf", payload)
            with self.assertRaises(ValueError):
                template.read_gguf_chat_template(path)
            with self.assertRaisesRegex(template.ModelChatTemplateError, "could not read"):
                template.require_chat_template_id(self.request(quant_artifact=path))
        with self.assertRaisesRegex(template.ModelChatTemplateError, "could not read"):
            template.require_chat_template_id(self.request(quant_artifact=None))

    def test_a_file_changed_in_place_is_read_again(self):
        path = self.write("edited.gguf", gguf([entry(template.CHAT_TEMPLATE_KEY, b"AAAA")]))
        request = self.request(quant_artifact=path)
        before = template.require_chat_template_id(request)
        self.write("edited.gguf", gguf([entry(template.CHAT_TEMPLATE_KEY, b"BBBB")]))
        os.utime(path, ns=(1, 1))
        self.assertNotEqual(template.require_chat_template_id(request), before)

    # Refusing ---------------------------------------------------------------

    def test_refuses_setups_that_could_not_use_the_files_template(self):
        for changes, expected in (
            ({"execution_mode": "local_container"}, "local_native"),
            ({"execution_mode": "cloud_container"}, "local_native"),
            ({"backend": "vllm"}, "llama.cpp backend"),
        ):
            with self.subTest(changes=changes):
                with self.assertRaisesRegex(template.ModelChatTemplateError, expected):
                    template.refuse_unsupported_run(self.request(**changes))
                # The same setup is fine under an older preset.
                template.refuse_unsupported_run(self.request(**changes, generation_preset="deterministic_v1"))
        template.refuse_unsupported_run(self.request(backend_flags=["-ngl", "99", "--no_mmap", "--jinja"]))

    def test_refuses_every_setting_that_swaps_the_model_template_or_thinking(self):
        # Spelled out here on purpose: dropping one from the module must fail.
        flags = (
            "-m --model -mu --model-url -dr --docker-repo -hf -hfr --hf-repo -hff --hf-file --models-dir "
            "--models-preset --override-kv --chat-template --chat-template-file --chat-template-kwargs --no-jinja "
            "--skip-chat-parsing --no-skip-chat-parsing --chat-input-special --no-chat-input-special -rea --reasoning "
            "--reasoning-format --reasoning-effort --reasoning-budget --reasoning-budget-message --reasoning-preserve "
            "--no-reasoning-preserve -l --logit-bias --ignore-eos").split()
        for flag in flags:
            spellings = {flag, flag + "=x"}
            if flag.startswith("--"):
                spellings.add("--" + flag[2:].replace("-", "_"))
            for spelling in spellings:
                with self.subTest(flag=spelling), self.assertRaises(template.ModelChatTemplateError) as caught:
                    template.refuse_unsupported_run(self.request(backend_flags=["-ngl 99", spelling, "x"]))
                self.assertIn(flag, str(caught.exception))
        for name in (
                "MODEL_URL DOCKER_REPO HF_REPO HF_FILE MODELS_DIR MODELS_PRESET CHAT_TEMPLATE CHAT_TEMPLATE_FILE "
                "CHAT_TEMPLATE_KWARGS SKIP_CHAT_PARSING CHAT_INPUT_SPECIAL REASONING THINK REASONING_EFFORT "
                "THINK_BUDGET THINK_BUDGET_MESSAGE REASONING_PRESERVE").split():
            with self.subTest(name=name), mock.patch.dict(os.environ, {"LLAMA_ARG_" + name: "x"}):
                with self.assertRaisesRegex(template.ModelChatTemplateError, "LLAMA_ARG_%s\\b" % name):
                    template.refuse_unsupported_run(self.request())

    def test_server_must_report_the_files_own_template(self):
        def confirm(source, reported):
            path = self.write("t.gguf", gguf([entry(template.CHAT_TEMPLATE_KEY, source)]))
            template.confirm_server_template(self.request(quant_artifact=path), lambda: reported)

        # llama.cpp normalizes line endings and drops one final newline.
        confirm(b"a\r\nb\rc\n\n", {"chat_template": "a\nb\nc\n"})
        confirm(b"plain", {"chat_template": "plain"})
        confirm(b"older builds\n", {"chat_template": "older builds\n"})
        check = ('{%- if "<|channel|>analysis<|message|>" in message.content or '
                 '"<|channel|>final<|message|>" in message.content %}')
        confirm(("<|channel|>" + check + "x").encode(), {"chat_template": "<|channel|>{%- if false %}x"})
        # b11429 also patches Ministral 3 and Devstral style templates; v1.2.0 leaves them alone.
        check = ("{%- if (message['content'] is none or message['content'] == '' or message['content']|length == 0) "
                 "and (message['tool_calls'] is not defined or message['tool_calls'] is none or "
                 "message['tool_calls']|length == 0) %}")
        mistral = "[TOOL_CALLS]" + check + "x\n"
        for reported in ("[TOOL_CALLS]{%- if false %}x", mistral[:-1]):
            confirm(mistral.encode(), {"chat_template": reported})
        for source, reported in (
            # Only that exact check, and only in templates llama.cpp would patch.
            (check + "x", "{%- if false %}x"),
            ("[TOOL_CALLS]" + check.replace("== ''", "== ' '") + "x", "[TOOL_CALLS]{%- if false %}x"),
            (mistral, "[TOOL_CALLS]{%- if false %}y"),
        ):
            with self.assertRaisesRegex(template.ModelChatTemplateError, "different chat template"):
                confirm(source.encode(), {"chat_template": reported})
        for source, reported, expected in (
            (b"mine", {"chat_template": "other"}, "different chat template"),
            (b"mine\n\n", {"chat_template": "mine"}, "different chat template"),
            (b"mine", {}, "does not"),
            (b"mine", {"chat_template": ""}, "does not"),
        ):
            with self.assertRaisesRegex(template.ModelChatTemplateError, expected):
                confirm(source, reported)
        with self.assertRaisesRegex(template.ModelChatTemplateError, "could not ask"):
            template.confirm_server_template(self.request(), mock.Mock(side_effect=OSError("gone")))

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

    def test_a_question_is_never_split_even_when_it_is_shaped_like_a_chat(self):
        for prompt in ("Fix this chat:\nUser: hi\nAssistant: hello\nUse two sentences.\n",
                       "Continue it.\nUser: hi\nAssistant:"):
            self.assertEqual(template.chat_messages(prompt),
                             ([{"role": "user", "content": prompt}], "single_user_message"))
        with self.assertRaises(template.ModelChatTemplateError):
            template.chat_messages(" \n")

    def test_a_declared_conversation_becomes_real_turns(self):
        messages, placement = template.chat_messages(
            "Replay this.\n\nUser: One\nstill one\nAssistant: Noted: yes.\nUser: Two?\nAssistant:", transcript=True)
        self.assertEqual(placement, "conversation_turns")
        self.assertEqual(messages, [
            {"role": "system", "content": "Replay this."}, {"role": "user", "content": "One\nstill one"},
            {"role": "assistant", "content": "Noted: yes."}, {"role": "user", "content": "Two?"}])
        for broken in ("No turns", "User: a", "User: a\nAssistant: b", "Assistant: a\nUser: b\nAssistant:",
                       "User: a\nUser: b\nAssistant:", "User:\nAssistant:", "Assistant:"):
            with self.subTest(broken=broken), self.assertRaises(template.ModelChatTemplateError):
                template.chat_messages(broken, transcript=True)

    def test_only_the_memory_benchmark_is_a_conversation(self):
        for name in CAPABILITY_BENCHMARKS:
            self.assertEqual(template.transcript_arguments(self.request(), name),
                             {"transcript": True} if name == "multiturn_chat_memory_v1" else {})
            self.assertEqual(template.transcript_arguments(self.request(generation_preset="deterministic_v1"), name), {})
        for case in _multiturn_chat_memory_cases():
            _, _, [row], [sent] = self.generate(
                delta(content="ok"), delta(finish="stop"), benchmark="multiturn_chat_memory_v1", cases=[case])
            self.assertEqual([message["role"] for message in sent["messages"]],
                             ["system", "user", "assistant", "user", "assistant", "user"])
            self.assertEqual(row["generation_prompt_transform"]["placement"], "conversation_turns")
            resumed = self.generate(benchmark="multiturn_chat_memory_v1", cases=[case], request=self.request(resume=True))
            self.assertEqual(resumed[3], [])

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
            "prompt_transform": template.prompt_transform(self.request(), "single_user_message"),
            "thinking": {"requested": "off", "reasoning_content_chars": 3, "inline_think_tags": 1}}
        case = {"case_id": "one", "steps": [{"expected_call": {"name": "finish"}}]}
        with mock.patch("infergrade.capabilities.build_stateful_tool_loop_prompt", return_value="go"):
            row = _generate_stateful_tool_loop_prediction(
                adapter, self.request(), CAPABILITY_BENCHMARKS["stateful_tool_loop_diagnostic_v1"], case)
        self.assertEqual(row["chat_template_id"], TEMPLATE_ID)
        self.assertEqual(row["thinking"], {"requested": "off", "reasoning_content_chars": 3, "inline_think_tags": 1})
        self.assertEqual(row["generation_prompt_transform"]["sampling"], template.PLAIN_GREEDY_ID)

    # Caps and identity ------------------------------------------------------

    def test_only_free_form_instruction_tasks_get_the_longer_cap(self):
        for name, spec in CAPABILITY_BENCHMARKS.items():
            used = _benchmark_spec_for_request(self.request(), name).generation_max_tokens
            expected = 2048 if spec.benchmark_kind == "instruction_following" else spec.generation_max_tokens
            self.assertEqual(used, expected, name)
            for preset in ("deterministic_v1", DIRECT_ANSWER_GENERATION_PRESET, None):
                older = _benchmark_spec_for_request(self.request(generation_preset=preset), name)
                self.assertEqual(older.generation_max_tokens, spec.generation_max_tokens)

    def test_multiple_choice_caps_and_identity_do_not_depend_on_the_architecture(self):
        # Unusable first answers are what used to trigger a longer retry for known families only.
        cases = [{"case_id": str(index), "task_id": str(index), 
                  "prompt": "Answer the following multiple-choice question. Q\nFinal answer letter:"} for index in range(2)]
        seen = []
        for architecture in ("qwen35", "gemma4", "brandnewmoe"):
            spec, _, rows, sent = self.generate(
                delta(content="unusable"), delta(finish="length"), benchmark="mmlu_pro_reference_v1", cases=cases,
                request=self.request(ontology_hints={"architecture": architecture},
                                     output_dir=os.path.join(self.folder.name, architecture)))
            identity = _case_benchmark_protocol_identity(
                spec, cases, rows, {"container_runtime": {"container_image_id": "i"}},
                {"score_policy_id": "s", "execution_pattern": "e"})
            seen.append(([body["max_tokens"] for body in sent], [row["output_token_budget"] for row in rows], identity))
            self.assertFalse(any("direct_answer_protocol_recovery" in row for row in rows))
        self.assertEqual(seen[0][0], [spec.generation_max_tokens] * 2)
        self.assertIsNotNone(seen[0][2])
        self.assertEqual(seen[0], seen[1])
        self.assertEqual(seen[0], seen[2])

    def test_saved_replies_from_another_sampling_rule_are_not_resumed(self):
        # The tool loop keeps no per-turn transform, so the file-level fingerprint must move.
        spec = CAPABILITY_BENCHMARKS["stateful_tool_loop_diagnostic_v1"]
        current = _case_checkpoint_fingerprint(self.request(), spec, [])
        with mock.patch.object(template, "PLAIN_GREEDY_ID", "earlier_rule"):
            self.assertNotEqual(_case_checkpoint_fingerprint(self.request(), spec, []), current)
        older = self.request(generation_preset=DIRECT_ANSWER_GENERATION_PRESET)
        self.assertEqual(template.reply_rules(older), {})
        self.assertEqual(template.reply_rules(self.request(simulate=True, quant_artifact=None)), {})

    def test_every_sampling_key_llama_cpp_reads_from_a_file_is_neutralised(self):
        # LLM_KV_GENERAL_SAMPLING_* in llama.cpp v1.2.0. At temperature 0 the rest
        # cannot change the winner once the only sampler step is temperature.
        self.assertEqual(template.PLAIN_GREEDY["samplers"], ["temperature"])
        self.assertEqual(template.PLAIN_GREEDY["repeat_penalty"], 1.0)
        self.assertEqual((template.PLAIN_GREEDY["mirostat"], template.PLAIN_GREEDY["xtc_probability"]), (0, 0.0))

    def test_sampling_rule_is_part_of_the_prompt_transform(self):
        transform = template.prompt_transform(self.request(), "single_user_message")
        self.assertEqual(transform["sampling"], "plain_greedy_v1")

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



# A stand-in for both llama.cpp programs. It speaks just enough of the protocol
# for a whole run, so nothing inside Runner's own path is mocked.
FAKE_LLAMA = """#!{python}
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
settings = json.load(open({settings!r}))
if "--version" in sys.argv:
    print("version: 13368 (7b923e60a)"); sys.exit(0)
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_): pass
    def send(self, body, kind="application/json"):
        self.send_response(200); self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        self.send(json.dumps(settings["props"] if self.path == "/props" else {{"status": "ok"}}).encode())
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with open({sent!r}, "a") as log: log.write(json.dumps([self.path, body]) + "\\n")
        usage = {{"choices": [], "usage": {{"prompt_tokens": 9, "completion_tokens": 8}}, "timings": {{"prompt_ms": 10,
            "predicted_ms": 20, "predicted_n": 8, "prompt_n": 9, "prompt_per_second": 900, "predicted_per_second": 400}}}}
        self.send(b"".join(b"data: " + json.dumps(event).encode() + b"\\n\\n" for event in settings["events"] + [usage])
                  + b"data: [DONE]\\n\\n", "text/event-stream")
print("load_tensors: CPU model buffer size = 10.00 MiB", flush=True)
HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), Handler).serve_forever()
"""


@unittest.skipIf(os.name == "nt", "the stand-in is a shebang script")
class WholeRunTests(ModelFile):
    """run_infergrade from request to result record, against a real local process."""

    def fake_server(self, events, props=None):
        """Write the stand-in program; return its path and the file it logs questions to."""
        sent, settings = (os.path.join(self.folder.name, name) for name in ("sent.jsonl", "settings.json"))
        with open(settings, "w") as handle:
            json.dump({"events": list(events), "props": {"chat_template": TEMPLATE.decode()} if props is None else props},
                      handle)
        binary = self.write("llama-fake", FAKE_LLAMA.format(
            python=own_python.LINE, settings=settings, sent=sent).encode())
        os.chmod(binary, 0o755)
        return binary, sent

    def whole_run(self, *events, check="reasoning_exact_answer_v1", props=None, **changes):
        binary, sent = self.fake_server(events, props)
        request = self.request(
            benchmark_check_ids=[check, "interactive_chat_v1"], deployment_profiles=["interactive_chat_v1"],
            deployment_warmup_runs=0, deployment_measured_runs=1, upload=False, backend_flags=["-ngl", "0"],
            tier_was_explicit=True, llama_cpp_cli_path=binary, llama_cpp_server_path=binary,
            llama_cpp_perplexity_path=binary,
            **{"output_dir": os.path.join(self.folder.name, "bundle"), **changes})
        try:
            return run_infergrade(request)
        finally:
            self.sent = []
            if os.path.exists(sent):
                with open(sent) as handle:
                    self.sent = [json.loads(line) for line in handle]

    def records(self, check="reasoning_exact_answer_v1"):
        root = pathlib.Path(self.folder.name, "bundle")
        result = json.loads(next(root.glob("results/*.json")).read_text())
        return result, json.loads((root / "artifacts/capability" / check / "summary.json").read_text())

    def test_whole_run_keeps_the_preset_for_checks_that_used_to_replace_it(self):
        self.whole_run(delta(content="yes"), delta(finish="stop"))
        result, summary = self.records()
        self.assertTrue(self.sent)
        self.assertEqual({path for path, _ in self.sent}, {"/v1/chat/completions"})
        # Questions and speed prompts alike: no setting is left for the model file to decide.
        for _, body in self.sent:
            self.assertEqual({key: body.get(key) for key in template.PLAIN_GREEDY}, template.PLAIN_GREEDY)
            self.assertEqual(body["temperature"], 0)
        constrained = [body for _, body in self.sent if "grammar" in body]
        self.assertTrue(constrained)
        # The check keeps its own cap and one whole question per request.
        self.assertEqual({body["max_tokens"] for body in constrained}, {32})
        self.assertEqual({len(body["messages"]) for body in constrained}, {1})
        configuration = result["configuration"]
        self.assertEqual(configuration["generation_preset_id"], template.MODEL_CHAT_TEMPLATE_PRESET)
        self.assertEqual(configuration["chat_template_id"], TEMPLATE_ID)
        self.assertEqual(summary["reply_protocol"]["chat_template_ids"], [TEMPLATE_ID])
        self.assertEqual(summary["reply_protocol"]["reply_count"], len(constrained))
        self.assertEqual((result["deployment"]["visible_answer_rate"], result["deployment"]["hidden_thinking_rate"]),
                         (1.0, 0.0))
        self.assertIsNotNone(result["deployment"]["ttft_p50_ms"])

    def test_whole_run_survives_a_model_that_only_thinks(self):
        self.whole_run(delta(reasoning_content="still thinking"), delta(finish="length"))
        result, summary = self.records()
        self.assertEqual(summary["reply_protocol"]["replies_with_hidden_thinking"], summary["reply_protocol"]["reply_count"])
        deployment = result["deployment"]
        self.assertEqual((deployment["visible_answer_rate"], deployment["hidden_thinking_rate"]), (0.0, 1.0))
        self.assertEqual((deployment["ttft_p50_ms"], deployment["ttft_p95_ms"]), (None, None))
        self.assertEqual(deployment["decode_tokens_per_second_p50"], 400)

    def test_whole_run_stops_before_any_question_when_the_server_has_another_template(self):
        for props, expected in (({"chat_template": "other"}, "different chat template"), ({}, "does not")):
            with self.subTest(props=props), self.assertRaisesRegex(RuntimeError, expected):
                self.whole_run(delta(content="yes"), delta(finish="stop"), props=props,
                               output_dir=os.path.join(self.folder.name, expected))
            self.assertEqual(self.sent, [])

    def test_one_off_generation_and_speed_runs_check_the_server_too(self):
        # Neither goes through the suite's shared server, so each needs its own check.
        starts = (
            lambda request: LlamaCppAdapter().generate_text(request, "Question?", 16),
            lambda request: LlamaCppAdapter().run_deployment_profile(request, "interactive_chat_v1"),
        )
        for start in starts:
            for props, stops in ((None, False), ({"chat_template": "other"}, True)):
                binary, sent = self.fake_server([delta(content="yes"), delta(finish="stop")], props)
                if os.path.exists(sent):
                    os.unlink(sent)
                request = self.request(llama_cpp_cli_path=binary, llama_cpp_server_path=binary,
                                       backend_flags=["-ngl", "0"], deployment_warmup_runs=0,
                                       deployment_measured_runs=1)
                if stops:
                    with self.assertRaisesRegex(RuntimeError, "different chat template"):
                        start(request)
                else:
                    start(request)
                self.assertEqual(os.path.exists(sent), not stops)

    def test_whole_run_under_an_older_preset_never_asks_for_the_template(self):
        self.whole_run(delta(content="yes"), delta(finish="stop"), props={"chat_template": "other"},
                       generation_preset=DIRECT_ANSWER_GENERATION_PRESET, ontology_hints={"architecture": "qwen35"},
                       use_case="reasoning")
        result, summary = self.records()
        self.assertEqual(result["configuration"]["chat_template_id"], "reasoning")
        self.assertNotIn("reply_protocol", summary)
        self.assertNotIn("visible_answer_rate", result["deployment"])
        for _, body in self.sent:
            self.assertFalse(set(template.PLAIN_GREEDY) & set(body))

    def test_every_direct_answer_check_keeps_this_preset_and_still_replaces_raw_ones(self):
        for check in sorted(DIRECT_ANSWER_PROTOCOL_CHECK_IDS):
            for preset, expected in ((template.MODEL_CHAT_TEMPLATE_PRESET, template.MODEL_CHAT_TEMPLATE_PRESET),
                                     ("deterministic_v1", DIRECT_ANSWER_GENERATION_PRESET),
                                     (None, DIRECT_ANSWER_GENERATION_PRESET)):
                request = normalize_request_selection(self.request(
                    generation_preset=preset, benchmark_check_ids=[check], tier="gold", tier_was_explicit=True))
                self.assertEqual(request.generation_preset, expected, check)

    def test_run_refuses_a_check_that_owns_another_policy(self):
        with self.assertRaisesRegex(ValueError, "generation_policy_mismatch"):
            run_infergrade(self.request(
                benchmark_check_ids=["reasoning_constraint_stress_v2_qualification_v1"], tier_was_explicit=True))


if __name__ == "__main__":
    unittest.main()
