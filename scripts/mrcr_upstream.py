#!/usr/bin/env python3
"""OpenAI MRCR against its upstream: where the pinned panels come from, and a second grading by OpenAI's own function.

    python3 scripts/mrcr_upstream.py panels --data DATA              # compare the pinned panels, change nothing
    python3 scripts/mrcr_upstream.py panels --data DATA --write      # write them again
    python3 scripts/mrcr_upstream.py regrade --card CARD --output RUN

DATA holds the six files 2needle/2needle_0.parquet to 8needle/8needle_1.parquet (1.4 GB) and CARD is README.md, all from
https://huggingface.co/datasets/openai/mrcr at the revision below. Uses no network and asks no model. It needs
`infergrade public-benchmark prepare --harness evalscope`. Token counts and bins come from EvalScope's code and the second
grade from the dataset card. Nothing here words a question or scores a reply.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any, Callable, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python/runner-core/src"))

from infergrade import public_harness as lane  # noqa: E402

REVISION = "f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d"
CARD = "88c53574f0bb4baf877df69ac2523e8991460a516866bda21698a02d8f7d6986"
FILES = {  # as published at that revision: SHA-256, bytes
    "2needle/2needle_0.parquet": ("1c297b254bf64a31856b74918cd7db889a214503e0b67daa834e84f20df6aa93", 190822058),
    "2needle/2needle_1.parquet": ("a5a1dc9ccc945623253d04d33c03d89aee2d676c88955ce368da2ab16a0ce94d", 266519980),
    "4needle/4needle_0.parquet": ("4d4fa3d11ce064749de3cd039eef1a621e30a81c2c9b3e64f1df37f8afeaf312", 195679287),
    "4needle/4needle_1.parquet": ("8dfdb94a208cf3eee73c4e7ac6ee8a5ccb7236c6934c13c6c5f67c0a9928cdf3", 271975546),
    "8needle/8needle_0.parquet": ("65df601a2e0ae4a3cfb56920a6ef99f26c0de37c6b1018695e8aed684e6a94c1", 192087758),
    "8needle/8needle_1.parquet": ("c80b19573bff1d38e1c157d6a0bdf9cfd1a8ab6372296174c9a7015e164189e3", 269372117)}
# The dataset card's bins up to 131,072 tokens: name, fewest and most tokens, and which file holds the bin.
BINS = (("8k", 4096, 8192, 1), ("16k", 8193, 16384, 1), ("32k", 16385, 32768, 0), ("64k", 32769, 65536, 0), ("128k", 65537, 131072, 1))
FIRST = {"mrcr-8needle-32k-v1": 24}  # shorter panels: the first items of a whole bin
# Runs in the harness's environment. The order comes from the ids alone, so the first items of a bin are a fixed random draw.
_READ = """
import hashlib, json, re, sys
import pyarrow.parquet as pq, tiktoken
from evalscope.benchmarks.openai_mrcr.utils import bin_index_for, get_chatml_tok_cnt, get_token_count
def sound(row):
    # The question names the i-th of some requests. Are there as many as n_needles says, and is the published answer the reply to that one, and to no other?
    *chat, last = json.loads(row["prompt"])
    code = row["random_string_to_prepend"]
    asked = re.match("Prepend " + code + r" to the (\\d+)(?:st|nd|rd|th) \\(1 indexed\\) (.+?)\\. Do not include", last["content"], re.S)
    if not asked or [message["role"] for message in chat] != ["user", "user", *["assistant", "user"] * len(chat)][:len(chat)]:
        return False
    replies = [after["content"] for before, after in zip(chat, chat[1:]) if before["role"] == "user" and asked[2].lower() in before["content"].lower()]
    return len(replies) == row["n_needles"] and code + replies[int(asked[1]) - 1] == row["answer"] and sum(code + message["content"] == row["answer"] for message in chat) == 1
encoding, found, rows = tiktoken.get_encoding("o200k_base"), {}, pq.read_table(sys.argv[1]).to_pylist()
for row in rows:
    if row["n_chars"] > 10 * 131072:  # no English text is that short in tokens
        continue
    tokens = get_chatml_tok_cnt(row["prompt"], encoding)
    found.setdefault(bin_index_for(tokens + get_token_count(row["answer"], encoding)), []).append((row, tokens))
rank = lambda pair: hashlib.sha256(("mrcr-v1:" + pair[0]["random_string_to_prepend"]).encode()).hexdigest()
digest = lambda pairs: hashlib.sha256("".join(json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\\n" for row, _ in pairs).encode()).hexdigest()
result = {}
for number, pairs in found.items():
    pairs.sort(key=rank)
    result[str(number)] = dict(needles=sorted({row["n_needles"] for row, _ in pairs}), ids=[row["random_string_to_prepend"] for row, _ in pairs],
                               unsound=[row["random_string_to_prepend"] for row, _ in pairs if not sound(row)], tokens=[tokens for _, tokens in pairs], digests=[digest(pairs[:count]) for count in [len(pairs), *json.loads(sys.argv[2])]])
print(json.dumps(dict(rows=len(rows), bins=result)))
"""


def _home() -> Path:
    spec = lane.harness_pins(lane.load_pins(), "evalscope")
    home = lane.harness_home(spec, lane.default_cache())
    lane.verify_prepared(home, spec)
    return home


def _read(home: Path, data: Path, name: str) -> Dict[str, Any]:
    if lane._sha256_file(data / name) != FILES[name][0]:
        raise SystemExit("%s is not the pinned file" % name)
    with tempfile.TemporaryDirectory() as scratch:
        done = subprocess.run([str(home / "venv/bin/python"), "-I", "-c", _READ, str(data / name), json.dumps(sorted(set(FIRST.values())))],
                              env=lane.harness_env(home, Path(scratch)), stdin=subprocess.DEVNULL, capture_output=True, text=True)
    if done.returncode:
        raise SystemExit("could not read %s: %s" % (name, done.stderr[-600:]))
    return json.loads(done.stdout.splitlines()[-1])


def build(home: Path, data: Path) -> Dict[str, Dict[str, Any]]:
    """Every pinned panel: each bin of the dataset card with 2, 4 and 8 needles, and the shorter ones."""
    with ThreadPoolExecutor(3) as pool:  # each reader holds a file in memory
        read = dict(zip(FILES, pool.map(lambda name: _read(home, data, name), FILES)))
    head = {"schema_version": "infergrade.public_panel.experimental_v1"}
    panels: Dict[str, Dict[str, Any]] = {}
    for needles in (2, 4, 8):
        for number, (name, low, high, part) in enumerate(BINS):
            file, other = ("%dneedle/%dneedle_%d.parquet" % (needles, needles, which) for which in (part, 1 - part))
            found, stray = read[file]["bins"][str(number)], len(read[other]["bins"].get(str(number), {"ids": []})["ids"])
            if found["needles"] != [needles]:
                raise SystemExit("%s holds other needle counts" % file)
            if found["unsound"]:
                raise SystemExit("%s: the question, the needle count and the answer do not fit together in %s" % (file, ", ".join(found["unsound"])))
            panel_id = "mrcr-%dneedle-%s-v1" % (needles, name)
            panels[panel_id] = {
                **head, "panel_id": panel_id, "benchmark": "openai_mrcr", "harness": "evalscope",
                "dataset": {"file": file, "sha256": FILES[file][0], "size_bytes": FILES[file][1], "license": "MIT", "rows": read[file]["rows"],
                            "published_as": "openai/mrcr@" + REVISION},
                "selection_rule": "Every item of this file with %d needles and %s to %s tokens (conversation and answer, o200k_base), which is one bin of the dataset card.%s "
                                  "Ordered by the sha256 of 'mrcr-v1:<random_string_to_prepend>'." % (
                                      needles, format(low, ","), format(high, ","), " %d more of this bin are in %s and left out." % (stray, file.replace("_%d." % part, "_%d." % (1 - part))) if stray else ""),
                "needles": needles, "tokens": [low, high], "bin_items": len(found["ids"]) + stray, "rows_sha256": found["digests"][0],
                "item_ids": found["ids"], "prompt_tokens": found["tokens"]}
            if panel_id in FIRST:
                count = FIRST[panel_id]
                short = panel_id.replace("-v1", "-%d-v1" % count)
                panels[short] = {**head, "panel_id": short, "first_of": panel_id, "count": count, "selection_rule": "The first %d items of %s." % (count, panel_id),
                                 "rows_sha256": found["digests"][1 + sorted(set(FIRST.values())).index(count)]}
    return panels


def text_of(panel: Dict[str, Any]) -> str:
    """One field per line, so a panel stays short and a change is easy to see."""
    return "{\n" + ",\n".join("  %s: %s" % (json.dumps(key), json.dumps(value)) for key, value in panel.items()) + "\n}\n"


def panels(args: argparse.Namespace) -> int:
    folder, built = lane._resources() / "panels", build(_home(), args.data.resolve())
    if args.write:
        for name, panel in built.items():
            (folder / (name + ".json")).write_text(text_of(panel), encoding="utf-8")
    differ = [name for name, panel in built.items() if not (folder / (name + ".json")).is_file() or (folder / (name + ".json")).read_text(encoding="utf-8") != text_of(panel)]
    print(json.dumps({"panels": {name: len(lane.load_panel(name)["item_ids"]) for name in built if name not in differ}, "differ": differ}, indent=2))
    return 1 if differ else 0


def upstream_grade(card: Path) -> Callable[[str, str, str], float]:
    """OpenAI's own function, cut out of the pinned dataset card and not rewritten."""
    if lane._sha256_file(card) != CARD:
        raise SystemExit("this is not the pinned dataset card")
    code = re.search(r"```python\n(.*?)```", card.read_text(encoding="utf-8"), re.DOTALL).group(1)
    found = [node for node in ast.parse(code).body if isinstance(node, ast.FunctionDef) and node.name == "grade"]
    scope: Dict[str, Any] = {"SequenceMatcher": SequenceMatcher}
    exec(compile(ast.Module(body=found, type_ignores=[]), "openai/mrcr README.md", "exec"), scope)  # noqa: S102 - checked by digest above
    return scope["grade"]


def second_grading(grade: Callable[[str, str, str], float], output: Path) -> Dict[str, Any]:
    """Grade a finished run's saved replies again with OpenAI's function, and say where it disagrees with the harness."""
    report = lane._load(output / "report.json")
    panel = lane.load_panel(report["identity"]["panel_id"])
    if panel["benchmark"] != "openai_mrcr" or report["state"] != "complete":
        raise SystemExit("only a complete MRCR run can be graded again")
    answers = {row["random_string_to_prepend"]: row["answer"] for row in lane.read_rows(_home(), panel)}
    replies: Dict[str, str] = {}
    for path in lane._native_files(output / "private/harness", "predictions", report["model_label"], panel["benchmark"]):
        for entry in lane._jsonl(path):
            replies[entry["metadata"]["random_string_to_prepend"]] = lane._reply(entry)[0]
    ours = {item["item_id"]: item["scores"]["mrcr_score"] for item in report["items"]}
    theirs = {name: float(grade(replies[name], answers[name], name)) for name in ours}
    # EvalScope drops blank space in front of the reply, which OpenAI's function gives 0, and around the published answer,
    # where one in five ends with some. That moves a grade by less than 0.01.
    blank: List[str] = [name for name in ours if ours[name] != theirs[name] and ours[name] == grade(replies[name].lstrip("\r\n "), answers[name].strip(), name)]
    return {"items": len(ours), "mean_of_the_run": sum(ours.values()) / len(ours), "mean_by_openai": sum(theirs.values()) / len(theirs),
            "differ_only_by_blank_space": blank, "differ_otherwise": [name for name in ours if ours[name] != theirs[name] and name not in blank]}


def regrade(args: argparse.Namespace) -> int:
    result = second_grading(upstream_grade(args.card), args.output.resolve())
    print(json.dumps(result, indent=2))
    return 1 if result["differ_otherwise"] else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    actions = parser.add_subparsers(dest="action", required=True)
    one = actions.add_parser("panels", help="Compare the pinned panels with the published files.")
    one.add_argument("--data", type=Path, required=True)
    one.add_argument("--write", action="store_true")
    two = actions.add_parser("regrade", help="Grade a finished run again with OpenAI's own function.")
    two.add_argument("--card", type=Path, required=True)
    two.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    return panels(args) if args.action == "panels" else regrade(args)


if __name__ == "__main__":
    raise SystemExit(main())
