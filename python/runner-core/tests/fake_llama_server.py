#!/usr/bin/env python3
"""Stand-in for llama-server in public_harness tests. Generates nothing.

Its "model" is a JSON file of behavior switches. Every chat request body is
appended to <model>.requests so a test can compare what the harness really sent.
"""
import hashlib
import http.server
import json
import os
import sys
import time


def option(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


MODEL = option("-m")
BEHAVIOR = json.loads(open(MODEL, encoding="utf-8").read())
CONTEXT = BEHAVIOR.get("context", int(option("-c", "4096")))
LAYERS = int(option("-ngl", "0"))


def reply_to(prompt):
    words = prompt.split()
    start = int(hashlib.sha256(prompt.encode()).hexdigest(), 16) % max(len(words), 1)
    return " ".join((words[start:] + words[:start])[:60]) + "."


class Handler(http.server.BaseHTTPRequestHandler):
    def answer(self, payload, code=200):
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        print("done request: %s %s 127.0.0.1 %d" % (self.command, self.path, code), flush=True)

    def do_GET(self):
        if self.path == "/props":
            self.answer({"build_info": BEHAVIOR.get("build", "fake"), "total_slots": 1, "chat_template": "{{ messages }}",
                         "default_generation_settings": {"n_ctx": CONTEXT}} if BEHAVIOR.get("identifies", True) else {})
        elif self.path == "/v1/models":
            self.answer({"data": [{"id": "fake", "created": time.time(), "meta": {"size": BEHAVIOR.get("size", 1)}}]})
        else:
            self.answer({"status": "ok"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/apply-template" and not BEHAVIOR.get("identifies", True):
            return self.answer({}, 404)
        if self.path == "/apply-template":
            on = body["chat_template_kwargs"]["enable_thinking"] and BEHAVIOR.get("switch", True)
            return self.answer({"prompt": "<think>" if on else ""})
        with open(MODEL + ".requests", "a", encoding="utf-8") as log:
            log.write(json.dumps(body, sort_keys=True) + "\n")
        time.sleep(BEHAVIOR.get("delay", 0))
        if BEHAVIOR.get("rejects"):
            return self.answer({"error": {"code": 400, "type": "invalid_request_error", "message": BEHAVIOR["rejects"]}}, 400)
        prompt = body["messages"][-1]["content"]
        message = {"role": "assistant", "content": BEHAVIOR.get("prefix", "") + reply_to(prompt if isinstance(prompt, str) else prompt[0]["text"])}
        tokens = BEHAVIOR.get("tokens", 60)
        if BEHAVIOR.get("thinks"):
            message["reasoning_content"] = "hidden"
        self.answer({"id": "x", "object": "chat.completion", "created": 1, "model": "fake", "choices": [
            {"index": 0, "finish_reason": BEHAVIOR.get("finish", "stop"), "message": message}],
            **({"usage": {"prompt_tokens": 5, "completion_tokens": tokens, "total_tokens": 5 + tokens}} if tokens else {})})

    def log_message(self, *_args):
        pass


if os.environ.get("CUDA_VISIBLE_DEVICES", "0"):  # llama.cpp prints no such line without a device
    print("load_tensors: offloaded %d/10 layers to GPU" % BEHAVIOR.get("offloaded", min(LAYERS, 10)), flush=True)
time.sleep(BEHAVIOR.get("load_seconds", 0))
if BEHAVIOR.get("crash"):
    sys.exit("could not load model")
http.server.ThreadingHTTPServer(("127.0.0.1", int(option("--port"))), Handler).serve_forever()
