#!/usr/bin/env python3
"""Stand-in for llama-server in public_harness tests. Generates nothing.

Its "model" is a JSON file of behavior switches. Every chat request body is
appended to <model>.requests so a test can compare what the harness really sent.
"""
import hashlib
import http.server
import itertools
import json
import math
import os
import queue
import sys
import time


def option(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


MODEL = option("-m")
BEHAVIOR = json.loads(open(MODEL, encoding="utf-8").read())
BUILD = os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), "build.json")  # switches of this build, whatever the model
if os.path.exists(BUILD):
    BEHAVIOR.update(json.loads(open(BUILD, encoding="utf-8").read()))
SLOTS = int(option("-np", "1"))
CONTEXT = BEHAVIOR.get("context", int(option("-c", "4096")) // SLOTS)
LAYERS = int(option("-ngl", "0"))
# What a request gets that names no value of its own, as Pi's requests do.
LAUNCHED = {name: json.loads(option(flag)) for name, flag in (
    ("temperature", "--temp"), ("top_k", "--top-k"), ("top_p", "--top-p"), ("min_p", "--min-p"), ("repeat_penalty", "--repeat-penalty"), ("repeat_last_n", "--repeat-last-n"),
    ("presence_penalty", "--presence-penalty"), ("frequency_penalty", "--frequency-penalty"), ("dry_multiplier", "--dry-multiplier"),
    ("xtc_probability", "--xtc-probability"), ("mirostat", "--mirostat")) if flag in sys.argv}
STARTED = time.monotonic()
FREE_SLOTS, TASKS = queue.Queue(), itertools.count()
for number in range(SLOTS):
    FREE_SLOTS.put(number)


SAMPLER = """{clock} I slot launch_slot_: id {slot:2d} | task -1 | sampler chain: {chain}
{clock} I slot launch_slot_: id {slot:2d} | task -1 | sampler params:\x20
\trepeat_last_n = {repeat_last_n}, repeat_penalty = {repeat_penalty:.3f}, frequency_penalty = {frequency_penalty:.3f}, presence_penalty = {presence_penalty:.3f}
\tdry_multiplier = {dry_multiplier:.3f}, dry_base = 1.750, dry_allowed_length = 2, dry_penalty_last_n = 64
\ttop_k = {top_k}, top_p = {top_p:.3f}, min_p = {min_p:.3f}, xtc_probability = {xtc_probability:.3f}, xtc_threshold = 0.100, typical_p = 1.000, temp = {temperature:.3f}
\tmirostat = {mirostat}, mirostat_lr = 0.100, mirostat_ent = 5.000, adaptive_target = -1.000, adaptive_decay = 0.900
{clock} I slot launch_slot_: id {slot:2d} | task {task} | processing task, is_child = 0"""


def clock():
    """The time since the start as llama-server writes it: minutes, seconds, thousandths, millionths."""
    now = int((time.monotonic() - STARTED) * 1e6)
    return "%d.%02d.%03d.%03d" % (now // 60_000_000, now // 1_000_000 % 60, now // 1000 % 1000, now % 1000)


ASKED_BEFORE = set()
BURST = []  # the places that are writing for the setup measurement now


def names(text, prompt):
    """Whether an entry of "replies" or "needs" means this question: by a text in it, or by the SHA-256 of all of it, for a question that is not to be written down."""
    return text in prompt or text == hashlib.sha256(prompt.encode()).hexdigest()


def reply_to(prompt):
    """Shuffled prompt words, the start of a right MRCR answer, or with "answers" a mix of letters, an unreadable reply and an empty one."""
    if BEHAVIOR.get("again"):  # what it says when this process hears the same question once more
        if prompt in ASKED_BEFORE:
            return BEHAVIOR["again"]
        ASKED_BEFORE.add(prompt)
    if BEHAVIOR.get("replies"):  # [text to find in the question, reply], first match
        return next((reply for text, reply, *_ in BEHAVIOR["replies"] if names(text, prompt)), "")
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


def named(messages):
    """The message by which a script knows a conversation: its first one, or with "plays_by": "first_user" its first user message."""
    first = (next((message for message in messages if message["role"] == "user"), messages[0]) if BEHAVIOR.get("plays_by") == "first_user" else messages[0])["content"]
    return first if isinstance(first, str) else "".join(part.get("text") or "" for part in first)  # a harness may send a text in parts


HELD = []  # the conversations that were begun so far, for scripts that go by their order


def played_in_order(messages):
    """For tau2 telecom, where the customer has tools and many tasks share one scenario: "plays_in_order" lists one script for each
    conversation, in the order in which they are held. A script is like one of "plays": the turns of this side, each its calls and then its words.

    A request without an earlier reply of this side in it begins the next conversation.
    """
    if not any(message["role"] == "assistant" for message in messages):
        HELD.append(len(HELD))
    scripts = BEHAVIOR["plays_in_order"]
    return played(messages, scripts[len(HELD) - 1] if len(HELD) <= len(scripts) else [])


def needed(prompt, body):
    """With "needs": [text to find in the question, tokens that its reply needs, or null for a reply that never ends], first match.

    The reply then depends on the request's limit as a model's does: it ends once it has room, and until then it is cut off in its
    thinking with the limit's tokens. The thinking under a larger limit begins with the thinking under a smaller one, as a
    reply that is continued does. With "draws_again" it does not: each limit gets thinking of its own.
    """
    spread = BEHAVIOR.get("needs_spread")  # or a list of such needs, one of which each question gets by its own digest
    found = next((entry for entry in BEHAVIOR.get("needs") or () if names(entry[0], prompt)), None)
    if found is None and not spread:
        return None
    limit = body.get("max_tokens") or body.get("max_completion_tokens") or 0
    wanted = found[1] if found else spread[int(hashlib.sha256(prompt.encode()).hexdigest(), 16) % len(spread)]
    count = limit if wanted is None or wanted > limit else wanted
    opening = "under %d: " % limit if BEHAVIOR.get("draws_again") else ""
    thinking = opening + "about %s: " % hashlib.sha256(prompt.encode()).hexdigest()[:8] + " ".join("step%d" % number for number in range(count))
    return {"tokens": count, "reasoning": thinking, **({"finish": "length"} if count != wanted else {})}


def own_ending(prompt):
    """A third part of a "replies" entry: how that one reply ends, {"finish": "length", "tokens": 256, "reasoning": "..."}."""
    return next((entry[2] for entry in BEHAVIOR.get("replies") or () if len(entry) > 2 and names(entry[0], prompt)), {})


def played(messages, calls=None):
    """For tool conversations: the next scripted reply. "plays" maps a first question to the calls of each user turn.

    A call is [name, arguments], with arguments as an object or as raw text. [null, text] is a reply without a call.
    With "plays_by": "first_user" the first user message names the conversation, for a harness that begins with a system message of its own.
    """
    calls = BEHAVIOR["plays"].get(named(messages)) if calls is None else calls
    roles = [message["role"] for message in messages]
    turn = sum(role == "user" and before != "user" for before, role in zip(["", *roles], roles)) - 1
    step = roles[len(roles) - roles[::-1].index("user"):].count("assistant")
    due = calls[turn] if calls and turn < len(calls) else []
    due = due[step:step + 1] if not BEHAVIOR.get("at_once") else [] if step else due
    if not due or due[0][0] is None:
        return {"role": "assistant", "content": due[0][1] if due else "Turn %d is done." % (turn + 1)}
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": "call-%d-%d-%d" % (turn, step, n), "type": "function", "function": {"name": name, "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments)}}
        for n, (name, arguments) in enumerate(due)]}


def customer(messages):
    """For tau2, where a second server plays the customer. "customer" lists [texts of a scenario, replies in turn]; the last reply is said again.

    A scenario is known by its texts, all of which its system message must hold. White space is ignored, as the harness indents the scenario.
    """
    scenario, said = "".join(messages[0]["content"].split()), sum(message["role"] == "assistant" for message in messages)
    replies = next((replies for texts, replies in BEHAVIOR["customer"] if all("".join(text.split()) in scenario for text in texts)), ["###OUT-OF-SCOPE###"])
    return {"role": "assistant", "content": replies[min(said, len(replies) - 1)]}


def opening(body):
    """How the prompt ends. A request without the thinking switch gets this stand-in's own default: "unswitched" is "off", "on" or "other"."""
    given = body.get("chat_template_kwargs", {})
    asked = given.get("enable_thinking", BEHAVIOR.get("unswitched", "off"))
    if "off_is" in BEHAVIOR and asked is False:  # a template without an off: it asks at this level instead
        return "<effort=%s><think>" % BEHAVIOR["off_is"]
    if "levels" in BEHAVIOR and asked is True:  # a template with levels of reasoning, the last its default. The server's own option stands where a request names none
        started = sys.argv[sys.argv.index("--reasoning-effort") + 1] if "--reasoning-effort" in sys.argv and not BEHAVIOR.get("ignores_the_option") else BEHAVIOR["levels"][-1]
        return "<effort=%s><think>" % given.get("reasoning_effort", started)
    if not BEHAVIOR.get("switch", True):
        return ""
    return {True: "<think>", "on": "<think>", False: "", "off": ""}.get(asked, "<maybe>")


def rendered(body):
    """A whole prompt: every message, the offered tools and the thinking switch. Each way of breaking it drops one part."""
    how, tools = BEHAVIOR["renders"], body.get("tools", [])
    kept = [m for m in (body["messages"][1:] if how == "broken" and len(body["messages"]) > 1 else body["messages"]) if how != "no_calls" or not m.get("tool_calls")]
    if how == "no_parameters":
        tools = [{"function": {key: tool["function"][key] for key in ("name", "description")}} for tool in tools]
    return "".join("<|%s|>%s" % (m["role"], m.get("content") or json.dumps(m.get("tool_calls"))) for m in kept) \
        + json.dumps(tools) + BEHAVIOR.get("ending", "<|assistant|>") + opening(body)


def tool_reply(body):
    """A call of the first offered tool, or one of the ways builds get it wrong."""
    function = body["tools"][0]["function"]
    given = json.dumps({name: BEHAVIOR.get("argument", "Istanbul") for name in function["parameters"]["required"]})
    how = BEHAVIOR.get("calls", "right")
    if how in ("text", "words"):
        return {"content": "<tool_call>%s(%s)" % (function["name"], given) if how == "text" else "It is sunny."}
    return {"content": None, "tool_calls": [{"id": "1", "type": "function", "function": {"name": function["name"], "arguments": given[:-2] if how == "cut" else given}}]}


FAILED_ONCE = set()


def token_probabilities(text, drift):
    """The reply's words as tokens. The second and the seventh are nearly a tie with another word. "flips" takes that one, "early" or late."""
    def number(word):
        return int(hashlib.sha256(word.encode()).hexdigest()[:6], 16)
    rows, flips = [], {"early": 1, "late": 6}.get(BEHAVIOR.get("flips"), math.inf)
    for place, word in enumerate(text.split()):
        odds = [(word, -0.1), ("other", -4.0)]
        if place in (1, 6) and place <= flips:
            odds = [("either", -0.70), (word, -0.71)] if place == flips else [(word, -0.69), ("either", -0.72)]
        elif place > flips:
            odds[0] = (word + "!", -0.1)
        top = [{"id": number(name), "token": name, "bytes": [], "logprob": odd - drift} for name, odd in odds]
        rows.append({**top[0], "top_logprobs": top})
    return rows


class Handler(http.server.BaseHTTPRequestHandler):
    # Lines copied from llama-server b13368 at --verbosity 4, which logs no HTTP request lines.
    def log_start(self, body, slot=0, task=0):
        """The sampler and the start of a request, before its first token. A request that is refused later has them too."""
        sampler = dict({"repeat_penalty": 1.1, "frequency_penalty": 0, "presence_penalty": 0, "dry_multiplier": 0,
                        "xtc_probability": 0, "mirostat": 0, "repeat_last_n": 64, "top_k": 50, "top_p": 0.95, "min_p": 0.05, "temperature": 1, **LAUNCHED}, **{k: v for k, v in body.items() if not BEHAVIOR.get("own_sampler")})
        chain = "logits -> temp-ext -> greedy" if sampler["temperature"] == 0 else \
            "logits -> penalties -> ?dry -> top-k -> top-p -> min-p -> temp-ext -> dist"
        if ON_CARD:  # as the real server marks each sampler that runs on the card
            chain = " -> ".join(name if name[0] == "?" or name == "logits" else "+" + name for name in chain.split(" -> "))
        print(SAMPLER.format(clock=clock(), slot=slot, task=task, chain=BEHAVIOR.get("chain", chain), temperature=sampler["temperature"], **{k: sampler[k] for k in (
            "repeat_penalty", "frequency_penalty", "presence_penalty", "dry_multiplier", "xtc_probability", "mirostat",
            "top_k", "top_p", "min_p", "repeat_last_n")}), flush=True)

    def log_end(self, tokens, slot=0, task=0, milliseconds=121.52):
        print("0.01.070.919 I slot print_timing: id  0 | task %d | prompt eval time =      68.03 ms /    15 tokens (    4.54 ms per token)" % task)
        if not BEHAVIOR.get("silent"):
            print("0.01.070.921 I slot print_timing: id  0 | task %d |        eval time = %10.2f ms / %5d tokens (   11.05 ms per token)" % (task, milliseconds, tokens))
        print("%s I slot      release: id %2d | task %d | stop processing: n_tokens = 26, truncated = 0" % (clock(), slot, task), flush=True)

    def stream(self, body):
        """Server-sent events on a fixed schedule: [seconds, field, text], then usage.

        "conversation" gives one reply after another instead, by the number of replies that the request already holds:
        [tool, arguments] for a call in two parts, or [null, text]. The first "breaks_off" replies end in the middle.
        """
        if BEHAVIOR.get("dies_after") is not None:
            BEHAVIOR["dies_after"] -= 1
            if BEHAVIOR["dies_after"] < 0:
                os._exit(1)
        started, script = time.perf_counter(), BEHAVIOR.get("stream", [[0.02, "content", "Blue "], [0.04, "content", "sky."]])
        if "conversation" in BEHAVIOR:
            step = sum(message["role"] == "assistant" for message in body["messages"])
            tool, given = BEHAVIOR["conversation"][min(step, len(BEHAVIOR["conversation"]) - 1)]
            text = given if tool is None else json.dumps(given)
            script = [[0, "content", text]] if tool is None else [
                [0, "tool_calls", [{"index": 0, "id": "call-%d" % step, "type": "function", "function": {"name": tool, "arguments": text[:9]}}]],
                [0, "tool_calls", [{"index": 0, "function": {"arguments": text[9:]}}]]]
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
        self.log_end(len(script))  # so a client that went away leaves a start without an end
        if BEHAVIOR.get("cut"):  # ends cleanly, but without saying it finished
            return
        if BEHAVIOR.get("breaks_off"):
            BEHAVIOR["breaks_off"] -= 1
            return
        if BEHAVIOR.get("stalls"):
            time.sleep(BEHAVIOR["stalls"])
        send([{"index": 0, "delta": {}, "finish_reason": "tool_calls" if script and script[-1][1] == "tool_calls" else "stop"}])
        thinking = sum(field not in ("content", "tool_calls") for _, field, _ in script)
        send([], usage={"prompt_tokens": 5, "completion_tokens": len(script), "total_tokens": 5 + len(script),
                        "completion_tokens_details": {"reasoning_tokens": thinking}})
        self.wfile.write(b"data: [DONE]\n\n")

    def answer(self, payload, code=200):
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        pause = BEHAVIOR.pop("first_reply_in_pieces", None) if "choices" in payload else None  # seconds of silence before each next piece
        for piece in (data[:5], data[5:10]) if pause else ():
            self.wfile.write(piece)
            self.wfile.flush()
            time.sleep(pause)
        self.wfile.write(data[10:] if pause else data)
        if pause:
            open(MODEL + ".in_pieces", "w", encoding="utf-8").close()

    def do_GET(self):
        if self.path == "/props":
            self.answer({"build_info": BEHAVIOR.get("build", "fake"), "total_slots": SLOTS, "chat_template": "{{ messages }}",
                         "default_generation_settings": {"n_ctx": CONTEXT}, **({"chat_template_caps": BEHAVIOR["caps"]} if "caps" in BEHAVIOR else {})} if BEHAVIOR.get("identifies", True) else {})
        elif self.path == "/v1/models":
            self.answer({"data": [{"id": "fake", "created": time.time(), "meta": {"size": BEHAVIOR.get("size", 1)}}]})
        else:
            self.answer({"status": "ok"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/apply-template" and not BEHAVIOR.get("identifies", True):
            return self.answer({}, 404)
        if self.path == "/apply-template" and BEHAVIOR.get("needs_switch") and "chat_template_kwargs" not in body:
            return self.answer({"error": {"code": 400, "message": "no thinking switch"}}, 400)
        roles = [message["role"] for message in body.get("messages", ())]
        if BEHAVIOR.get("insists_on_turns") and any(before == after for before, after in zip(roles, roles[1:])):
            return self.answer({"error": {"code": 500, "message": "Conversation roles must alternate user/assistant/user/assistant/..."}}, 500)
        if self.path == "/apply-template" and BEHAVIOR.get("renders"):
            return self.answer({"prompt": rendered(body)})
        if self.path == "/apply-template":
            return self.answer({"prompt": "<|user|>x" + opening(body)})  # a real one is never empty
        if self.path == "/tokenize" and BEHAVIOR.get("counts"):  # how long a prompt is that ends with thinking on, and one with it off
            return self.answer({"tokens": [0] * BEHAVIOR["counts"][0 if body["content"].endswith("<think>") else 1]})
        if self.path == "/tokenize":
            return self.answer({"tokens": [0] * (len(body["content"]) // BEHAVIOR.get("characters_per_token", 4))})
        if self.path == "/completion":  # a burst of the setup measurement: "speeds" has the tokens a second for so many at once
            with open(MODEL + ".bursts", "a", encoding="utf-8") as log:
                log.write(json.dumps(body, sort_keys=True) + "\n")
            BURST.append(body["id_slot"])
            time.sleep(0.15)  # until all of them are here
            count = len(BURST)
            time.sleep(0.05)
            BURST.remove(body["id_slot"])
            return self.answer({"content": "x", "timings": {"predicted_n": body["n_predict"], "predicted_ms": 1000 * body["n_predict"] * count / BEHAVIOR["speeds"][str(count)]}})
        BEHAVIOR["asked"] = BEHAVIOR.get("asked", 0) + 1
        if "fails_every" in BEHAVIOR and BEHAVIOR["asked"] % BEHAVIOR["fails_every"] == 0:  # once; the retry works
            return self.answer({"error": {"code": 500, "message": "busy"}}, 500)
        # A reply that cannot be parsed: llama-server answers 500, also when asked again and after a restart. With a "message" of its
        # own it is any other failure of the server on one request, which lasts for "times" tries and is then over.
        broken = BEHAVIOR.get("breaks")
        if broken and named(body["messages"]) == broken["question"] and len(body["messages"]) >= broken["messages"]:
            with open(MODEL + ".broken", "a+", encoding="utf-8") as count:
                count.seek(0)
                if len(count.read()) < broken["times"]:
                    count.write("x")
                    return self.answer({"error": {"code": 500, "message": broken.get("message", "Failed to parse input at pos 12"), "type": "server_error"}}, 500)
        with open(MODEL + ".requests", "a", encoding="utf-8") as log:
            log.write(json.dumps(body, sort_keys=True) + "\n")
        size = len(json.dumps(body["messages"]))
        if size > BEHAVIOR.get("fits", size):  # llama-server's own words
            return self.answer({"error": {"code": 400, "message": "request (%d tokens) exceeds the available context size (%d tokens), try increasing it" % (size, BEHAVIOR["fits"]),
                                          "type": "exceed_context_size_error", "n_prompt_tokens": size, "n_ctx": BEHAVIOR["fits"]}}, 400)
        if BEHAVIOR.get("rejects"):
            return self.answer({"error": {"code": 400, "type": "invalid_request_error", "message": BEHAVIOR["rejects"]}}, 400)
        if body.get("stream"):
            self.log_start(body)
            time.sleep(BEHAVIOR.get("delay", 0))
            return self.stream(body)
        once = json.dumps(body, sort_keys=True)
        if BEHAVIOR.get("fails_first") and once not in FAILED_ONCE:
            FAILED_ONCE.add(once)
            return self.answer({"error": {"message": "busy"}}, 500)
        slot = FREE_SLOTS.get()  # a request waits for a free slot, as in llama-server
        try:
            # With "tasks" each question has a number of its own in the log and the answer says how long it took, as in the real server.
            # "took" [text to find in the question, milliseconds] names that time for a question, in place of the clock's.
            task, began = next(TASKS) if BEHAVIOR.get("tasks") else 0, time.monotonic()
            self.log_start(body, slot, task)
            time.sleep(BEHAVIOR.get("delay", 0) + next((seconds for text, seconds in BEHAVIOR.get("delays", ()) if text in str(body["messages"])), 0))
            while any(text in str(body["messages"]) and not os.path.exists(path) for text, path in BEHAVIOR.get("holds", ())):
                time.sleep(0.01)  # "holds" [text to find in the question, file]: no answer to it before that file exists
            took = next((named for text, named in BEHAVIOR.get("took", ()) if text in str(body["messages"])), (time.monotonic() - began) * 1000)
            self.reply(body, slot, task, took if BEHAVIOR.get("tasks") else None)
        finally:
            FREE_SLOTS.put(slot)

    def reply(self, body, slot, task=0, took=None):
        prompt = body["messages"][-1]["content"]
        read = len(prompt) // BEHAVIOR["characters_per_token"] if BEHAVIOR.get("characters_per_token") else 5
        if BEHAVIOR.get("reads") == "all":  # every message counts, not only the last. "reads_up_to" drops the rest without a word
            read = min(len(rendered(body)) // BEHAVIOR["characters_per_token"], BEHAVIOR.get("reads_up_to", CONTEXT))
        if BEHAVIOR.get("dies_on_answer") or (ON_CARD and BEHAVIOR.get("card_sampling") == "dies"):
            os._exit(1)
        if read >= CONTEXT:  # the words of llama-server b13368
            return self.answer({"error": {"code": 400, "type": "exceed_context_size_error", "n_prompt_tokens": read, "n_ctx": CONTEXT, "message":
                                "request (%d tokens) exceeds the available context size (%d tokens), try increasing it" % (read, CONTEXT)}}, 400)
        message = played(body["messages"]) if "plays" in BEHAVIOR else customer(body["messages"]) if "customer" in BEHAVIOR else \
            played_in_order(body["messages"]) if "plays_in_order" in BEHAVIOR else \
            {"role": "assistant", "content": BEHAVIOR.get("prefix", "") + reply_to(prompt if isinstance(prompt, str) else prompt[0]["text"])}
        ending = own_ending(prompt) if isinstance(prompt, str) else {}
        tokens = ending.get("tokens", BEHAVIOR.get("tokens", 60))
        need = needed(prompt, body) if isinstance(prompt, str) else None
        if need:
            ending, tokens = need, need["tokens"]
            if need.get("finish"):  # cut off while it was still thinking: no answer text at all
                message["content"] = ""
        asked, long = body.get("chat_template_kwargs", {}).get("enable_thinking", BEHAVIOR.get("unswitched") == "on"), len(body["messages"]) > 2
        wrong = BEHAVIOR.get("wrong")  # True, or only for "long" conversations, with "thinking" on, or for "short" questions with neither
        if wrong is True or wrong == ("thinking" if asked else "long" if long else "short"):
            message["content"] = "####"
        if body.get("tools") and not {"plays", "customer", "plays_in_order"} & set(BEHAVIOR):
            message.update(tool_reply(body))
        if BEHAVIOR.get("leaks") and (asked or BEHAVIOR["leaks"] == "always"):
            message["content"] = "<think>hidden</think>" + (message["content"] or "")
        elif BEHAVIOR.get("thinks") and (asked or BEHAVIOR["thinks"] != "if_asked"):
            message["reasoning_content"] = "hidden"
        if ending.get("reasoning"):
            message["reasoning_content"] = ending["reasoning"]
        self.log_end(tokens or 60, slot, task, 121.52 if took is None else took)
        self.answer({"id": "x", "object": "chat.completion", "created": 1, "model": "fake", "choices": [
            {"index": 0, "finish_reason": ending.get("finish", BEHAVIOR.get("finish", "tool_calls" if message.get("tool_calls") else "stop")), "message": message,
             **({"logprobs": {"content": token_probabilities(message["content"] or "", BEHAVIOR.get("drift", 0) + (BEHAVIOR.get("long_drift", 0) if long else 0))}} if body.get("logprobs") and not BEHAVIOR.get("no_logprobs") else {})}],
            **({} if took is None else {"timings": {"prompt_n": read, "prompt_ms": 68.031, "predicted_n": tokens or 60, "predicted_ms": round(took, 3)}}),
            **({"usage": {"prompt_tokens": read, "completion_tokens": tokens, "total_tokens": read + tokens,
                          **({} if BEHAVIOR.get("hides_reuse") else {"prompt_tokens_details": {"cached_tokens": BEHAVIOR.get("reused", 0)}})}} if tokens else {})})

    def log_message(self, *_args):
        pass


if BEHAVIOR.get("gpu"):  # such as "MTL0 (Test GPU)"
    print("0.00.081.826 I llama_prepare_model_devices: using device %s (unknown id) - 12123 MiB free" % BEHAVIOR["gpu"], flush=True)
if os.environ.get("CUDA_VISIBLE_DEVICES", "0"):  # llama.cpp prints no such line without a device
    if not BEHAVIOR.get("no_gpu"):
        print("load_tensors: offloaded %d/10 layers to GPU" % BEHAVIOR.get("offloaded", min(LAYERS, 10)), flush=True)
for buffer in BEHAVIOR.get("buffers", []):  # such as "MTL0 model 1000"
    print("0.00.121.904 I load_tensors: %12s %s buffer size = %8.2f MiB" % (*buffer.split()[:2], float(buffer.split()[2])), flush=True)


def log_cache():
    """What llama-server b13368 writes about its KV cache while it loads: copied from a real log, with this start's types and sizes.

    The real server writes these lines at every start. The stand-in does so only when it is given cache types, so the logs of
    all other tests stay as they were. As that build does, it switches flash attention on for a quantized V cache, or stops if flash attention was switched off.
    Switches for builds that do otherwise: "kv_types" [K, V] logs those whatever was asked, "kv_swapped" exchanges them,
    "kv_silent" logs no cache line, "kv_second" [K, V] gives the second cache other types, "flash" is "disabled", "unsupported" or "silent".
    "logs_cache" writes the lines for a start without cache types too, as the real server does, and "never_loaded" leaves out its last word.
    """
    bits, quantized = {"f32": 32, "f16": 16, "q8_0": 8.5, "q4_0": 4.5}, ("q8_0", "q4_0")
    k, v = BEHAVIOR.get("kv_types") or [option("-ctk", "f16"), option("-ctv", "f16")]
    if BEHAVIOR.get("kv_swapped"):
        k, v = v, k
    flash = {"on": "enabled", "off": "disabled"}.get(option("-fa", "auto"), "auto")
    if option("-ctv", "f16") in quantized and flash == "disabled":
        sys.exit("0.00.286.300 E llama_init_from_model: quantized V cache requires flash_attn to be enabled")
    if option("-ctv", "f16") in quantized and flash == "auto":
        print("0.00.286.300 I llama_init_from_model: enabling flash_attn since it is required for quantized V cache")
        flash = "enabled"
    how = BEHAVIOR.get("flash")
    if how != "silent":
        print("0.00.286.390 I llama_context: flash_attn            = %s" % ("disabled" if how == "disabled" else flash))
    caches = [(CONTEXT, 6, k, v), (768, 5, *(BEHAVIOR.get("kv_second") or [k, v]))]  # a model with a second cache for layers that look at a short window
    for cells, layers, one, two in caches if not BEHAVIOR.get("kv_silent") else []:
        sizes = [cells * SLOTS * layers * 512 * bits[kind] / 8 / 2 ** 20 for kind in (one, two)]
        print("0.00.294.197 I llama_kv_cache: size = %7.2f MiB (%6u cells, %3d layers, %2u/%u seqs), K (%s): %7.2f MiB, V (%s): %7.2f MiB"
              % (sum(sizes), cells, layers, SLOTS, SLOTS, one, sizes[0], two, sizes[1]))
        print("0.00.294.199 I llama_kv_cache: n_rot_k = %u, n_embd_head_k_all = 128" % (128 if one in quantized else 0))
        print("0.00.294.199 I llama_kv_cache: n_rot_v = %u, n_embd_head_k_all = 128" % (64 if two in quantized else 0))
    if flash == "auto" or how == "unsupported":
        print("0.00.296.090 I resolve_fused_ops: Flash Attention %s" % ("not supported, set to disabled" if how == "unsupported" else "enabled"))
    print("0.00.303.220 I sched_reserve: graph: nodes = 1038, splits = %s, input objects = 4, input tensors = 13" % BEHAVIOR.get("splits", 2), flush=True)
    if not BEHAVIOR.get("never_loaded"):  # the real server's last word about loading. It answers /health just before it writes this
        print("0.00.366.075 I srv  server_run_i: model loaded", flush=True)


# Sampling on the card, "card_sampling": left out for a build that can, "unknown" for one that does not know the option (its words are those of
# llama.cpp's option parser), "crash" for one that ends while it loads with it, "ignored" for one that samples on the processor all the same,
# "dies" for one that ends at the first question.
ON_CARD = "--backend-sampling" in sys.argv
if ON_CARD:
    if BEHAVIOR.get("card_sampling") == "unknown":
        sys.exit("error: invalid argument: --backend-sampling")
    if BEHAVIOR.get("card_sampling") == "crash":
        sys.exit("GGML_ASSERT(sampler) failed")
    ON_CARD = BEHAVIOR.get("card_sampling") != "ignored"
    for number in range(SLOTS if ON_CARD else 0):
        print("0.01.851.482 I llama_context: setting backend sampler for seq_id %d (n = 10)" % number, flush=True)
if "-ctk" in sys.argv or BEHAVIOR.get("logs_cache"):
    log_cache()
time.sleep(BEHAVIOR.get("load_seconds", 0))
if BEHAVIOR.get("crash"):
    sys.exit("could not load model")
for slot in range(SLOTS):  # the real server says so at every start, and a reader can tell from it that requests will be named too
    print("0.00.362.968 I slot   load_model: id %2d | task -1 | new slot, n_ctx = %d" % (slot, CONTEXT), flush=True)
http.server.ThreadingHTTPServer.request_queue_size = 128
http.server.ThreadingHTTPServer(("127.0.0.1", int(option("--port"))), Handler).serve_forever()
