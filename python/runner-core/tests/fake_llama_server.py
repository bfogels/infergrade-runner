#!/usr/bin/env python3
"""Stand-in for llama-server in public_harness tests. Generates nothing.

Its "model" is a JSON file of behavior switches. Every chat request body is
appended to <model>.requests so a test can compare what the harness really sent.
"""
import hashlib
import http.server
import json
import os
import queue
import sys
import time


def option(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


MODEL = option("-m")
BEHAVIOR = json.loads(open(MODEL, encoding="utf-8").read())
SLOTS = int(option("-np", "1"))
CONTEXT = BEHAVIOR.get("context", int(option("-c", "4096")) // SLOTS)
LAYERS = int(option("-ngl", "0"))
STARTED = time.monotonic()
FREE_SLOTS = queue.Queue()
for number in range(SLOTS):
    FREE_SLOTS.put(number)


SAMPLER = """{clock} I slot launch_slot_: id {slot:2d} | task -1 | sampler chain: {chain}
{clock} I slot launch_slot_: id {slot:2d} | task -1 | sampler params:\x20
\trepeat_last_n = {repeat_last_n}, repeat_penalty = {repeat_penalty:.3f}, frequency_penalty = {frequency_penalty:.3f}, presence_penalty = {presence_penalty:.3f}
\tdry_multiplier = {dry_multiplier:.3f}, dry_base = 1.750, dry_allowed_length = 2, dry_penalty_last_n = 64
\ttop_k = {top_k}, top_p = {top_p:.3f}, min_p = {min_p:.3f}, xtc_probability = {xtc_probability:.3f}, xtc_threshold = 0.100, typical_p = 1.000, temp = {temperature:.3f}
\tmirostat = {mirostat}, mirostat_lr = 0.100, mirostat_ent = 5.000, adaptive_target = -1.000, adaptive_decay = 0.900
{clock} I slot launch_slot_: id {slot:2d} | task 0 | processing task, is_child = 0"""


def clock():
    """The time since the start as llama-server writes it: minutes, seconds, thousandths, millionths."""
    now = int((time.monotonic() - STARTED) * 1e6)
    return "%d.%02d.%03d.%03d" % (now // 60_000_000, now // 1_000_000 % 60, now // 1000 % 1000, now % 1000)


def reply_to(prompt):
    """Shuffled prompt words, the start of a right MRCR answer, or with "answers" a mix of letters, an unreadable reply and an empty one."""
    if BEHAVIOR.get("answers") == "mrcr":
        return prompt.split("Prepend ")[1].split()[0] + "The morning light"
    if BEHAVIOR.get("answers"):
        kind = int(hashlib.sha256(prompt.encode()).hexdigest(), 16) % 6
        return (["ANSWER: A", "ANSWER: B", "ANSWER: C", "ANSWER: D", "I think it is the first one.", ""]
                if BEHAVIOR["answers"] == "letters" else
                ["The answer is: (A)", "The answer is: (B)", "The answer is: no", "The answer is: 2", "Probably the first.", ""])[kind]
    words = prompt.split()
    start = int(hashlib.sha256(prompt.encode()).hexdigest(), 16) % max(len(words), 1)
    return " ".join((words[start:] + words[:start])[:60]) + "."


class Handler(http.server.BaseHTTPRequestHandler):
    def log_generation(self, body, tokens, slot=0):
        # Lines copied from llama-server b13368 at --verbosity 4, which logs no HTTP request lines.
        sampler = dict({"repeat_penalty": 1.1, "frequency_penalty": 0, "presence_penalty": 0, "dry_multiplier": 0,
                        "xtc_probability": 0, "mirostat": 0, "repeat_last_n": 64, "top_k": 50, "top_p": 0.95, "min_p": 0.05}, **{k: v for k, v in body.items() if not BEHAVIOR.get("own_sampler")})
        chain = "logits -> temp-ext -> greedy" if body.get("temperature") == 0 else \
            "logits -> penalties -> ?dry -> top-k -> top-p -> min-p -> temp-ext -> dist"
        print(SAMPLER.format(clock=clock(), slot=slot, chain=BEHAVIOR.get("chain", chain), temperature=body.get("temperature", 1), **{k: sampler[k] for k in (
            "repeat_penalty", "frequency_penalty", "presence_penalty", "dry_multiplier", "xtc_probability", "mirostat",
            "top_k", "top_p", "min_p", "repeat_last_n")}))
        print("0.01.070.919 I slot print_timing: id  0 | task 0 | prompt eval time =      68.03 ms /    15 tokens (    4.54 ms per token)")
        if not BEHAVIOR.get("silent"):
            print("0.01.070.921 I slot print_timing: id  0 | task 0 |        eval time =     121.52 ms / %5d tokens (   11.05 ms per token)" % tokens)
        print("%s I slot      release: id %2d | task 0 | stop processing: n_tokens = 26, truncated = 0" % (clock(), slot), flush=True)

    def stream(self, body):
        """Server-sent events on a fixed schedule: [seconds, field, text], then usage."""
        if BEHAVIOR.get("dies_after") is not None:
            BEHAVIOR["dies_after"] -= 1
            if BEHAVIOR["dies_after"] < 0:
                os._exit(1)
        started, script = time.perf_counter(), BEHAVIOR.get("stream", [[0.02, "content", "Blue "], [0.04, "content", "sky."]])
        self.log_generation(body, len(script))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def send(choices, **extra):
            self.wfile.write(("data: %s\n\n" % json.dumps({"id": "x", "object": "chat.completion.chunk", "created": 1,
                                                          "model": "fake", "choices": choices, **extra})).encode())
            self.wfile.flush()

        send([{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}])
        for seconds, field, text in script:
            time.sleep(max(0, seconds - (time.perf_counter() - started)))
            send([{"index": 0, "delta": {field: text}, "finish_reason": None}])
        if BEHAVIOR.get("cut"):  # ends cleanly, but without saying it finished
            return
        if BEHAVIOR.get("stalls"):
            time.sleep(BEHAVIOR["stalls"])
        send([{"index": 0, "delta": {}, "finish_reason": "stop"}])
        thinking = sum(field != "content" for _, field, _ in script)
        send([], usage={"prompt_tokens": 5, "completion_tokens": len(script), "total_tokens": 5 + len(script),
                        "completion_tokens_details": {"reasoning_tokens": thinking}})
        self.wfile.write(b"data: [DONE]\n\n")

    def answer(self, payload, code=200):
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/props":
            self.answer({"build_info": BEHAVIOR.get("build", "fake"), "total_slots": SLOTS, "chat_template": "{{ messages }}",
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
        if body.get("stream"):
            time.sleep(BEHAVIOR.get("delay", 0))
            return self.stream(body)
        slot = FREE_SLOTS.get()  # a request waits for a free slot, as in llama-server
        try:
            print("%s I slot launch_slot_: id %2d | task 0 | processing task, is_child = 0" % (clock(), slot), flush=True)
            time.sleep(BEHAVIOR.get("delay", 0))
            self.reply(body, slot)
        finally:
            FREE_SLOTS.put(slot)

    def reply(self, body, slot):
        prompt = body["messages"][-1]["content"]
        read = len(prompt) // BEHAVIOR["characters_per_token"] if BEHAVIOR.get("characters_per_token") else 5
        if BEHAVIOR.get("rejects"):
            return self.answer({"error": {"code": 400, "type": "invalid_request_error", "message": BEHAVIOR["rejects"]}}, 400)
        if read >= CONTEXT:  # the words of llama-server b13368
            return self.answer({"error": {"code": 400, "type": "exceed_context_size_error", "n_prompt_tokens": read, "n_ctx": CONTEXT, "message":
                                "request (%d tokens) exceeds the available context size (%d tokens), try increasing it" % (read, CONTEXT)}}, 400)
        message = {"role": "assistant", "content": BEHAVIOR.get("prefix", "") + reply_to(prompt if isinstance(prompt, str) else prompt[0]["text"])}
        tokens = BEHAVIOR.get("tokens", 60)
        if BEHAVIOR.get("thinks"):
            message["reasoning_content"] = "hidden"
        self.log_generation(body, tokens or 60, slot)
        self.answer({"id": "x", "object": "chat.completion", "created": 1, "model": "fake", "choices": [
            {"index": 0, "finish_reason": BEHAVIOR.get("finish", "stop"), "message": message}],
            **({"usage": {"prompt_tokens": read, "completion_tokens": tokens, "total_tokens": read + tokens,
                          **({} if BEHAVIOR.get("hides_reuse") else {"prompt_tokens_details": {"cached_tokens": BEHAVIOR.get("reused", 0)}})}} if tokens else {})})

    def log_message(self, *_args):
        pass


if os.environ.get("CUDA_VISIBLE_DEVICES", "0"):  # llama.cpp prints no such line without a device
    if not BEHAVIOR.get("no_gpu"):
        print("load_tensors: offloaded %d/10 layers to GPU" % BEHAVIOR.get("offloaded", min(LAYERS, 10)), flush=True)
time.sleep(BEHAVIOR.get("load_seconds", 0))
if BEHAVIOR.get("crash"):
    sys.exit("could not load model")
http.server.ThreadingHTTPServer.request_queue_size = 128
http.server.ThreadingHTTPServer(("127.0.0.1", int(option("--port"))), Handler).serve_forever()
