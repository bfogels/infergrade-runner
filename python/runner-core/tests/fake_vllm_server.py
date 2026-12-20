#!/usr/bin/env python3
"""Stand-in for `vllm serve` in managed_vllm tests. Generates nothing and touches no card.

It prints the start-up fixture with the values of its own command line, then answers the few
paths Runner uses. "behavior" in the model folder's config.json switches faults on.
"""
import ast
import http.server
import json
import os
from pathlib import Path
import re
import signal
import sys
import threading
import time

MODEL = Path(os.environ.get("FAKE_MODEL_DIR", "/model"))
LOGS = Path(os.environ.get("FAKE_LOGS", str(Path(__file__).resolve().parent / "fixtures/vllm")))
BEHAVIOR = json.loads((MODEL / "config.json").read_text()).get("behavior", {})
TEMPLATE = "{{ messages }}"
LOCK = threading.Lock()
SEEN, COUNT = [], {"generation_tokens": 0, "num_preemptions": 0, "requests": 0}
DEAD = threading.Event()


def option(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


LABEL, CONTEXT = option("--served-model-name"), int(option("--max-model-len"))
CARDS, CACHING = int(option("--tensor-parallel-size", "1")), "--enable-prefix-caching" in sys.argv
CONFIG = {"max_seq_len": str(CONTEXT), "tensor_parallel_size": str(CARDS), "enable_prefix_caching": str(CACHING), "served_model_name": LABEL,
          **({"dtype": "torch." + option("--dtype")} if option("--dtype") != "auto" else {}), **BEHAVIOR.get("config", {})}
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
            print("(APIServer pid=7) INFO 12-09 09:13:32 [request_logger.py:66] Received request tokn-1: params: None, lora_request: None.", flush=True)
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
        if BEHAVIOR.get("too_long"):
            return self.answer({"error": {"message": "Input length (20000) exceeds model's maximum context length (16384).", "type": "BadRequestError", "param": "input_tokens", "code": 400}}, 400)
        return self.stream(body, words)

    def stream(self, body, words):
        script = BEHAVIOR.get("stream", [[0.02, "content", "Blue "], [0.04, "content", "sky."]])
        used = {"n": 1, "presence_penalty": body.get("presence_penalty", 0.0), "frequency_penalty": body.get("frequency_penalty", 0.0),
                "repetition_penalty": body.get("repetition_penalty", 1.0), "temperature": body.get("temperature", 1.0), "watermarking": None, "top_p": 1.0, "top_k": 0, "min_p": 0.0,
                "seed": body.get("seed"), "stop": [], "stop_token_ids": [], "bad_words": [], "thinking_token_budget": None, "include_stop_str_in_output": False, "ignore_eos": False,
                "max_tokens": body["max_tokens"], "min_tokens": 0, "logprobs": None, **BEHAVIOR.get("sampler", {})}
        if not BEHAVIOR.get("silent"):
            print("(APIServer pid=7) INFO 12-09 09:14:00 [request_logger.py:66] Received request chatcmpl-%d: params: SamplingParams(%s), lora_request: None."
                  % (id(body), ", ".join("%s=%s" % pair for pair in used.items())), flush=True)
        with LOCK:
            same = max((next((n for n, (a, b) in enumerate(zip(words, old)) if a != b), min(len(words), len(old))) for old in SEEN), default=0) if CACHING else 0
            SEEN.append(words)
            COUNT["generation_tokens"] += 0 if BEHAVIOR.get("uncounted") else len(script)
            COUNT["num_preemptions"] += BEHAVIOR.get("preempts", 0)
        started = time.perf_counter()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def send(choices, **extra):
            self.wfile.write(("data: %s\n\n" % json.dumps({"id": "x", "object": "chat.completion.chunk", "created": 1, "model": LABEL, "choices": choices, **extra})).encode())
            self.wfile.flush()

        send([{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}])
        for seconds, field, text in script:
            time.sleep(max(0, seconds - (time.perf_counter() - started)))
            send([{"index": 0, "delta": {field: text}, "finish_reason": None}])
        send([{"index": 0, "delta": {}, "finish_reason": "stop"}])
        usage = {"prompt_tokens": len(words), "completion_tokens": len(script), "total_tokens": len(words) + len(script)}
        if "--enable-prompt-tokens-details" in sys.argv:
            usage["prompt_tokens_details"] = {"cached_tokens": min(same // 16 * 16, len(words) - 1)}
        send([], usage=usage)
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *_args):
        pass


signal.signal(signal.SIGTERM, signal.SIG_IGN if BEHAVIOR.get("ignores_sigterm") else lambda *_: os._exit(0))
if BEHAVIOR.get("fails"):
    print("\n".join(log(BEHAVIOR["fails"])), flush=True)
    sys.exit(BEHAVIOR.get("exit", 1))
print("\n".join(startup()), flush=True)
time.sleep(BEHAVIOR.get("load_seconds", 0))
http.server.ThreadingHTTPServer.request_queue_size = 128
http.server.ThreadingHTTPServer((os.environ.get("FAKE_HOST", option("--host")), int(os.environ.get("FAKE_PORT", option("--port")))), Handler).serve_forever()
