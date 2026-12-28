#!/usr/bin/env python3
"""Stand-in for `vllm serve` in managed_vllm tests. Generates nothing and touches no card.

It prints the start-up fixture with the values of its own command line, then answers the few
paths Runner uses. "behavior" in the model folder's config.json switches faults on.
"""
import ast
import hashlib
import http.server
import json
import os
from pathlib import Path
import re
import signal
import sys
import threading
import time
import uuid

MODEL = Path(os.environ.get("FAKE_MODEL_DIR", "/model"))
LOGS = Path(os.environ.get("FAKE_LOGS", str(Path(__file__).resolve().parent / "fixtures/vllm")))
BEHAVIOR = json.loads((MODEL / "config.json").read_text()).get("behavior", {})
TEMPLATE = "{{ messages }}"
LOCK = threading.Lock()
SEEN, COUNT = [], {"generation_tokens": 0, "num_preemptions": 0, "requests": 0, "in_flight": 0, "finished": 0}
DEAD = threading.Event()


def option(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


LABEL, CONTEXT = option("--served-model-name"), int(option("--max-model-len"))
CARDS, CACHING = int(option("--tensor-parallel-size", "1")), "--enable-prefix-caching" in sys.argv
CONFIG = {"max_seq_len": str(CONTEXT), "tensor_parallel_size": str(CARDS), "enable_prefix_caching": str(CACHING), "served_model_name": LABEL,
          **({"dtype": "torch." + option("--dtype")} if option("--dtype") != "auto" else {}), **BEHAVIOR.get("config", {}), **json.loads(os.environ.get("FAKE_LOGGED", "{}"))}
ARGUMENTS = {"max_model_len": CONTEXT, "served_model_name": [LABEL], "max_num_seqs": int(option("--max-num-seqs")), "gpu_memory_utilization": float(option("--gpu-memory-utilization")),
             "generation_config": option("--generation-config"), "model_impl": option("--model-impl"), "enable_prefix_caching": CACHING,
             "enable_prompt_tokens_details": "--enable-prompt-tokens-details" in sys.argv, "enable_log_requests": "--enable-log-requests" in sys.argv,
             **({"reasoning_parser": option("--reasoning-parser")} if option("--reasoning-parser") else {}), **BEHAVIOR.get("arguments", {})}
CACHE = {"gpu_memory_utilization": option("--gpu-memory-utilization"), "enable_prefix_caching": str(CACHING), "block_size": "16", **BEHAVIOR.get("cache", {})}


def log(name):
    return [line for line in (LOGS / name).read_text().splitlines() if not line.startswith("#")]


def startup():
    for line in log("startup_two_cards.txt" if CARDS > 1 else "startup_one_card.txt"):
        if "non-default args: " in line:
            front, given = line.split("non-default args: ")
            line = front + "non-default args: " + repr({**ast.literal_eval(given), **ARGUMENTS})
        if "Initializing a V1" in line:
            for key, value in CONFIG.items():
                line = re.sub(r"((?:, |config: )%s=)[^,]*" % key, lambda found, value=value: found.group(1) + value, line, count=1)
        yield line.replace("16,384", format(CONTEXT, ","))


PLACES = min(int(option("--max-num-seqs")), BEHAVIOR.get("contexts_that_fit", 999))  # the rest waits, as when the KV cache is full
FREE = threading.Semaphore(PLACES)


def statistics():
    """vLLM's line about its load, in the words of loggers.py. The real one is silent while idle."""
    while True:
        time.sleep(BEHAVIOR.get("statistics_seconds", 0.05))
        with LOCK:
            there, finished = COUNT["in_flight"], COUNT["finished"]
        if there:
            print("(APIServer pid=7) INFO 12-09 09:14:00 [loggers.py:347] Engine 000: Avg prompt throughput: 512.0 tokens/s, Avg generation throughput: 40.0 tokens/s, "
                  "Running: %d reqs, Waiting: %d reqs, Finished: %d reqs, GPU KV cache usage: 3.1%%, Prefix cache hit rate: 0.0%%" % (min(there, PLACES), max(there - PLACES, 0), finished), flush=True)


def reply_to(prompt):
    """Right, wrong and unreadable answers to a multiple-choice question, always the same for one prompt."""
    letter = "ABCDE"[int(hashlib.sha256(prompt.encode()).hexdigest(), 16) % 5]
    return "I cannot tell." if letter == "E" else "ANSWER: %s" % letter


class Handler(http.server.BaseHTTPRequestHandler):
    def answer(self, payload, code=200):
        data = payload.encode() if isinstance(payload, str) else json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "text/plain" if isinstance(payload, str) else "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/v1/models":
            self.answer({"object": "list", "data": [{"id": LABEL, "object": "model", "created": int(time.time()), "owned_by": "vllm", "root": "/model", "parent": None,
                                                     "max_model_len": BEHAVIOR.get("listed_context", CONTEXT)}]})
        elif self.path == "/version":
            self.answer({"version": BEHAVIOR.get("version", "0.35.0")})
        elif self.path == "/tokenizer_info":
            self.answer({"tokenizer_class": "Fake", "chat_template": BEHAVIOR.get("template", TEMPLATE)})
        elif self.path == "/health":  # vLLM answers with an empty body
            self.answer("", 503 if DEAD.is_set() else 200)
        elif self.path == "/metrics":
            labels = 'engine="0",model_name="%s"' % LABEL
            self.answer("# HELP vllm:generation_tokens_total Number of generation tokens processed.\n# TYPE vllm:generation_tokens_total counter\n"
                        + "".join('vllm:%s_total{%s} %s\n' % (name, labels, float(COUNT[name])) for name in ("generation_tokens", "num_preemptions"))
                        + "vllm:cache_config_info{%s} 1.0\n" % ",".join('%s="%s"' % pair for pair in {**CACHE, "engine": "0", **(BEHAVIOR.get("later", {}) if COUNT["requests"] else {})}.items()))
        else:
            self.answer({}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            print("(APIServer pid=7) INFO 12-09 09:13:32 [request_logger.py:66] Received request tokenize-1: params: None, lora_request: None.", flush=True)
            on = body["chat_template_kwargs"]["enable_thinking"] and BEHAVIOR.get("switch", True)
            return self.answer({"count": 1, "max_model_len": CONTEXT, "tokens": [1, 2] if on else [1]})
        with LOCK:
            COUNT["requests"] += 1
            number = COUNT["requests"]
        if number > BEHAVIOR.get("dies_after", number):
            print("\n".join(log("died_out_of_memory.txt")), flush=True)
            os._exit(1)
        if number > BEHAVIOR.get("engine_dies_after", number):
            DEAD.set()
            return self.answer({"error": {"message": "EngineCore encountered an issue.", "type": "InternalServerError", "code": 500}}, 500)
        words = " ".join(message["content"] for message in body["messages"]).split()
        unprinted = [name for name in ("logit_bias", "allowed_token_ids", "repetition_detection", "trace_decode_token_ids", "use_beam_search") if body.get(name)]
        if unprinted:  # vLLM would take these without showing them in its log, so no client of a run may send them
            return self.answer({"error": {"message": "stand-in: not allowed: %s" % unprinted, "type": "BadRequestError", "code": 400}}, 400)
        if BEHAVIOR.get("too_long"):
            return self.answer({"error": {"message": "Input length (20000) exceeds model's maximum context length (16384).", "type": "BadRequestError", "param": "input_tokens", "code": 400}}, 400)
        script = BEHAVIOR.get("stream", [[0.02, "content", "Blue "], [0.04, "content", "sky."]])
        with LOCK:
            COUNT["in_flight"] += 1
        try:
            with FREE:
                same = self.record(body, words, len(script))
                return (self.stream if body.get("stream") else self.whole)(body, words, script, same)
        finally:
            with LOCK:
                COUNT["in_flight"] -= 1
                COUNT["finished"] += 1

    def record(self, body, words, tokens):
        """Log the request and count its tokens. Returns how many words of it an earlier prompt began with."""
        if COUNT["requests"] == BEHAVIOR.get("starts_again_at"):  # what the log shows when a container was started a second time
            print("\n".join(startup()), flush=True)
        # As vLLM does, from the request where it names the field. Temperature 0 makes vLLM set top_p, top_k and min_p itself.
        neutral = {"n": 1, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "temperature": 1.0, "watermarking": None, "top_p": 1.0, "top_k": 0, "min_p": 0.0,
                   "seed": None, "stop": [], "stop_token_ids": [], "bad_words": [], "thinking_token_budget": None, "include_stop_str_in_output": False, "ignore_eos": False,
                   "max_tokens": None, "min_tokens": 0, "logprobs": None, "prompt_logprobs": None, "skip_special_tokens": True, "spaces_between_special_tokens": True}
        used = {name: value if body.get(name) is None else body[name] for name, value in neutral.items()}
        used.update({"top_p": 1.0, "top_k": 0, "min_p": 0.0} if used["temperature"] == 0 else {})
        used.update(logprobs=body.get("top_logprobs") if body.get("logprobs") else None, structured_outputs=body.get("structured_outputs") or body.get("response_format"),
                    extra_args=body.get("vllm_xargs") or None)
        used.update(BEHAVIOR.get("sampler", {}))
        used = {name: value for name, value in used.items() if name != BEHAVIOR.get("sampler_without")}
        for line in BEHAVIOR.get("also_logs", []) if COUNT["requests"] == 1 else []:  # someone else's requests
            print("(APIServer pid=7) INFO 12-09 09:14:00 [request_logger.py:66] " + line % ", ".join("%s=%s" % pair for pair in used.items()) if "%s" in line else line, flush=True)
        # vLLM logs the ID that it returns: the client's own, or a new one.
        self.reply_id = "chatcmpl-" + (self.headers.get("X-Request-Id") or uuid.uuid4().hex)
        logged = "chatcmpl-1" if BEHAVIOR.get("logs_one_id") else self.reply_id
        self.reply_id = {"foreign": "chatcmpl-" + uuid.uuid4().hex, "same": "chatcmpl-1", "none": None}.get(BEHAVIOR.get("reply_ids"), self.reply_id)
        if not BEHAVIOR.get("silent"):
            print("(APIServer pid=7) INFO 12-09 09:14:00 [request_logger.py:66] Received request %s: params: SamplingParams(%s), lora_request: None."
                  % (logged, ", ".join("%s=%s" % pair for pair in used.items())), flush=True)
        with LOCK:
            same = max((next((n for n, (a, b) in enumerate(zip(words, old)) if a != b), min(len(words), len(old))) for old in SEEN), default=0) if CACHING else 0
            SEEN.append(words)
            COUNT["generation_tokens"] += 0 if BEHAVIOR.get("uncounted") else tokens
            COUNT["generation_tokens"] += BEHAVIOR.get("also_generates", 0) if COUNT["requests"] == 1 else 0
            COUNT["num_preemptions"] += BEHAVIOR.get("preempts", 0)
        return same

    def usage(self, words, read, tokens, same):
        used = {"prompt_tokens": read, "completion_tokens": tokens, "total_tokens": read + tokens}
        if "--enable-prompt-tokens-details" in sys.argv:
            used["prompt_tokens_details"] = {"cached_tokens": min(same // 16 * 16, len(words) - 1)}
        return used

    def whole(self, body, words, script, same):
        """A reply that is not streamed, as the benchmark harnesses ask for it."""
        prompt = body["messages"][-1]["content"]
        prompt = prompt if isinstance(prompt, str) else prompt[0]["text"]
        time.sleep(BEHAVIOR.get("delay", 0))
        read = len(prompt) // BEHAVIOR["characters_per_token"] if BEHAVIOR.get("characters_per_token") else len(words)
        text = reply_to(prompt) if BEHAVIOR.get("letters") else "".join(part for _, field, part in script if field == "content")
        payload = json.dumps({"id": self.reply_id, "object": "chat.completion", "created": 1, "model": BEHAVIOR.get("names_model", LABEL), "choices": [
            {"index": 0, "message": {"role": "assistant", "content": text, "reasoning": BEHAVIOR.get("thinks") if "--reasoning-parser" in sys.argv else None, "tool_calls": []}, "logprobs": None, "finish_reason": BEHAVIOR.get("finish", "stop"), "stop_reason": None}],
            "usage": self.usage(words, read, len(script), same)}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload[:len(payload) // 2] if BEHAVIOR.get("cuts_replies") else payload)
        self.close_connection = True

    def stream(self, body, words, script, same):
        started = time.perf_counter()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def send(choices, **extra):
            self.wfile.write(("data: %s\n\n" % json.dumps({"id": self.reply_id, "object": "chat.completion.chunk", "created": 1, "model": LABEL, "choices": choices, **extra})).encode())
            self.wfile.flush()

        send([{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}])
        for seconds, field, text in script:
            time.sleep(max(0, seconds - (time.perf_counter() - started)))
            send([{"index": 0, "delta": {field: text}, "finish_reason": None}])
        send([{"index": 0, "delta": {}, "finish_reason": "stop"}])
        send([], usage=self.usage(words, len(words), len(script), same))
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *_args):
        pass


signal.signal(signal.SIGTERM, signal.SIG_IGN if BEHAVIOR.get("ignores_sigterm") else lambda *_: os._exit(0))
if BEHAVIOR.get("fails"):
    print("\n".join(log(BEHAVIOR["fails"])), flush=True)
    sys.exit(BEHAVIOR.get("exit", 1))
print("\n".join(startup()), flush=True)
time.sleep(BEHAVIOR.get("load_seconds", 0))
if not BEHAVIOR.get("no_statistics"):
    threading.Thread(target=statistics, daemon=True).start()
http.server.ThreadingHTTPServer.request_queue_size = 128
http.server.ThreadingHTTPServer((os.environ.get("FAKE_HOST", option("--host")), int(os.environ.get("FAKE_PORT", option("--port")))), Handler).serve_forever()
