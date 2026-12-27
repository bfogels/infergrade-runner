"""Stands in for HELMET's `eval.py` where the pinned one is not installed. Standard library only.

It copies the behaviour Runner has to cope with, not HELMET's grading: 32 threads, silent retries, items left out
when a request fails, exit code 0 whatever happens. The real-harness tests run the same cases on the real file.
"""
import argparse
import concurrent.futures
import json
import re
import string
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def normalize(text):
    text = "".join(c for c in text.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def ask(url, body):
    tries = 0
    while tries < 18:
        try:
            request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=600) as answer:
                return json.loads(answer.read())
        except urllib.error.HTTPError as error:
            text = error.read().decode()
            if "429" in text:  # waited for without end, and not counted
                time.sleep(0.05)
                continue
            tries += 3 if error.code == 400 else 1
        except (OSError, ValueError):
            tries += 1
    return None


def main():
    parser = argparse.ArgumentParser()
    for name in ("config", "endpoint_url", "api_key", "model_name_or_path", "use_chat_template", "datasets", "test_files", "demo_files",
                 "output_dir", "stop_new_line"):
        parser.add_argument("--" + name)
    for name in ("input_max_length", "generation_max_length", "max_test_samples", "shots", "seed", "num_workers"):
        parser.add_argument("--" + name, type=int)
    for name in ("use_vllm_serving", "no_cuda", "thinking"):
        parser.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    target = Path(args.output_dir) / "result.json"
    if target.exists():
        return
    rows = [json.loads(line) for line in open(args.test_files, encoding="utf-8")]
    kept = sorted({row["question"] for row in rows})[:args.max_test_samples]
    rows = [row for row in rows if row["question"] in kept]
    prompts = [[{"role": "user", "content": "\n\n".join(context["text"] for context in row["ctxs"]) + "\n\nQuestion: " + row["question"]}] for row in rows]
    stop = None if args.stop_new_line == "False" else ["\n", "\n\n"]
    bodies = [json.dumps({"model": args.model_name_or_path, "messages": prompt, "max_tokens": args.generation_max_length + (32768 if args.thinking else 0),
                          "temperature": 0.0, "top_p": 1.0, "seed": args.seed, "stop": stop}).encode() for prompt in prompts]
    with concurrent.futures.ThreadPoolExecutor(32) as pool:
        replies = list(pool.map(lambda body: ask(args.endpoint_url + "chat/completions", body), bodies))
    data = []
    for row, prompt, reply in zip(rows, prompts, replies):
        content = reply["choices"][0]["message"]["content"] if reply else None
        if content is None:
            continue
        reply["usage"]["prompt_tokens"]  # HELMET reads this unguarded
        right = [normalize(gold) in normalize(content) for gold in row["answers"]]
        data.append({**row, "demos": "", "answer": row["answers"], "input_text": prompt, "output": content, "substring_exact_match": any(right),
                     "exact_match": False, "f1": 0.0})
    if not data:
        return
    averages = {name: 100 * sum(row[name] for row in data) / len(data) for name in ("substring_exact_match", "exact_match", "f1")}
    target.write_text(json.dumps({"data": data, "averaged_metrics": averages}))
    Path(str(target) + ".score").write_text(json.dumps(averages))


try:
    main()
except (KeyError, TypeError, IndexError) as error:
    print("Error, continuing: %r" % error, file=sys.stderr)
