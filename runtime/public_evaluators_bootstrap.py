"""Isolated entry point for the official IFBench and IFStruct scorers.

Runs under the interpreter of the verified native IFEval bundle and borrows its
dependencies. The official scorer files are used unmodified. Model replies are
data: nothing here executes them, opens a socket or starts a process.
"""
import argparse
import faulthandler
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import threading

ROOT = Path(__file__).resolve().parent
DATA = {"ifbench_v1": "data/IFBench_test.jsonl", "ifstruct_v1": "data/ifstruct_test.jsonl"}
CASE_KEY = {"ifbench_v1": "key", "ifstruct_v1": "seed"}
DISPLAY = {"ifbench_v1": "IFBench", "ifstruct_v1": "IFStruct"}


def offline_audit(event, args):
    if event in ("socket.connect", "socket.getaddrinfo", "subprocess.Popen", "os.system", "os.exec", "os.posix_spawn"):
        raise RuntimeError("public benchmark scorers are offline and cannot spawn commands")


def exit_with_parent(seconds):
    """Stop scoring when Runner goes away, however it went away.

    Runner holds the other end of stdin, so the pipe closes when Runner ends, on every platform. A stuck
    regular expression can keep that thread from running, so a timer outside Python's control ends the
    process after the total limit as well.
    """
    def watch():
        try:
            while os.read(0, 1):
                pass
        except OSError:
            pass
        os._exit(70)

    faulthandler.dump_traceback_later(seconds, exit=True)
    threading.Thread(target=watch, daemon=True).start()


def reject_download(*args, **kwargs):
    raise RuntimeError("public benchmark scorers use packaged language data; downloads are disabled")


def load_scorer(benchmark_id, base):
    """Import one official scorer with only packaged code and language data in reach."""
    sys.dont_write_bytecode = True
    folder = "ifbench" if benchmark_id == "ifbench_v1" else "ifstruct"
    for path in (base / "dependencies", ROOT / "dependencies", ROOT / "source" / folder):
        sys.path.insert(0, str(path))
    sys.addaudithook(offline_audit)
    if benchmark_id == "ifstruct_v1":
        from ifstruct import validator
        return validator
    os.environ["NLTK_DATA"] = os.pathsep.join((str(ROOT / "nltk_data"), str(base / "nltk_data")))
    import nltk
    nltk.data.path[:] = [str(ROOT / "nltk_data"), str(base / "nltk_data")]
    nltk.download = reject_download
    import langdetect
    langdetect.DetectorFactory.seed = 0
    import evaluation_lib
    return evaluation_lib


def rank(key):
    return hashlib.sha256(str(key).encode("utf-8")).hexdigest()


def load_rows(benchmark_id):
    lines = (ROOT / DATA[benchmark_id]).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def select(benchmark_id, limit):
    """The rows with the lowest SHA-256 of their id, so a small tier is a fixed part of a large one."""
    rows = load_rows(benchmark_id)
    if not 0 < limit <= len(rows):
        raise ValueError("unsupported sample size")
    return sorted(rows, key=lambda row: rank(row[CASE_KEY[benchmark_id]]))[:limit]


def selection_digest(benchmark_id, rows):
    ids = sorted(str(row[CASE_KEY[benchmark_id]]) for row in rows)
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def row_digest(row):
    return hashlib.sha256(json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def prepare(benchmark_id, output, limit):
    rows = select(benchmark_id, limit)
    key = CASE_KEY[benchmark_id]
    write_jsonl(output / "input_data.jsonl", rows)
    write_jsonl(output / "cases.jsonl", [
        {"case_id": str(row[key]), "prompt": row["prompt"], "scorer_input_sha256": row_digest(row)} for row in rows])
    write_json(output / "benchmark_metadata.json", {
        "benchmark_id": benchmark_id, "display_name": DISPLAY[benchmark_id], "case_count": len(rows),
        "source_case_count": len(load_rows(benchmark_id)), "sample_policy": "lowest_sha256_of_case_id_v1",
        "selection_digest_algorithm": "sorted_utf8_newline_sha256_v1",
        "selection_sha256": selection_digest(benchmark_id, rows)})


REASONING_TAG = re.compile(r"</?think>|\[/?THINK\]", re.IGNORECASE)


def without_reasoning(reply):
    """The answer without its reasoning, as IFBench's README asks (section "How to run the evaluation").

    Only a reply that contains a reasoning tag is touched, with the rule in IFStruct's official validator.
    """
    if not REASONING_TAG.search(reply):
        return reply
    path = str(ROOT / "source" / "ifstruct")
    if path not in sys.path:
        sys.path.append(path)
    from ifstruct.validator import remove_thinking_tags
    return remove_thinking_tags(reply)


def score_ifbench(scorer, row, reply):
    """Strict first, then loose, as run_eval.py does: the strict pass also drops null arguments."""
    item = scorer.InputExample(key=row["key"], instruction_id_list=row["instruction_id_list"],
                               prompt=row["prompt"], kwargs=row["kwargs"])
    answer = without_reasoning(reply)
    flags, failed = {}, False
    for name, check in (("strict", scorer.test_instruction_following_strict),
                        ("loose", scorer.test_instruction_following_loose)):
        # The official code draws a random value for any argument an item leaves out.
        random.seed(0)
        try:
            flags[name] = [bool(flag) for flag in check(item, {item.prompt: answer}).follow_instruction_list]
        except Exception:
            flags[name], failed = [False] * len(item.instruction_id_list), True
    return {
        "correct": all(flags["loose"]), "strict_correct": all(flags["strict"]),
        "strict_instruction_results": flags["strict"], "loose_instruction_results": flags["loose"],
        "instruction_id_list": item.instruction_id_list, "reasoning_removed": answer != reply,
        "answer_empty": not answer.strip(), "scorer_error": failed}


def score_ifstruct(scorer, row, reply):
    try:
        outcome = scorer.validate_response(
            response=reply, json_schema=row["json_schema"], top_level_count=row["top_level_count"],
            require_no_commentary=row["require_no_commentary"], output_format=row["output_format"],
            top_level_key=row["top_level_key"], require_wrapper_key=row["require_wrapper_key"],
            require_code_block=row["require_code_block"])
        # The validator lists errors in no fixed order, so they are sorted to keep output reproducible.
        passed, errors, failed = bool(outcome.passed), sorted(str(item)[:300] for item in outcome.errors)[:20], False
    except Exception as exc:
        passed, errors, failed = False, ["validator raised " + type(exc).__name__], True
    return {"correct": passed, "errors": errors, "scorer_error": failed}


def timed_out(benchmark_id, row):
    """The outcome for a reply the official code never finished judging."""
    result = {"correct": False, "scorer_error": True, "timed_out": True}
    if benchmark_id == "ifbench_v1":
        flags = [False] * len(row["instruction_id_list"])
        result.update(strict_correct=False, strict_instruction_results=flags, loose_instruction_results=flags,
                      instruction_id_list=row["instruction_id_list"], reasoning_removed=False, answer_empty=False)
    else:
        result["errors"] = ["validator did not finish"]
    return result


def fraction(part, whole):
    return round(part / float(whole or 1), 6)


def evaluate(benchmark_id, base, output):
    rows = read_jsonl(output / "input_data.jsonl")
    key = CASE_KEY[benchmark_id]
    predictions = {}
    for item in read_jsonl(output / "predictions.jsonl"):
        case_id = str(item["case_id"])
        if case_id in predictions:
            raise ValueError("a case has more than one reply")
        predictions[case_id] = item
    if set(predictions) - {str(row[key]) for row in rows}:
        raise ValueError("replies do not match the prepared cases")
    # Runner watches this file. A restarted scorer continues after the last finished reply.
    progress = output / "item_progress.jsonl"
    finished = {item["case_id"]: item for item in (read_jsonl(progress) if progress.is_file() else []) if "case_id" in item}
    scorer = load_scorer(benchmark_id, base)
    score = score_ifbench if benchmark_id == "ifbench_v1" else score_ifstruct
    results = []
    with progress.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"ready": True}) + "\n")
        stream.flush()
        for row in rows:
            case_id = str(row[key])
            item = predictions.get(case_id, {})
            reply = str(item.get("response") or "")
            result = finished.get(case_id)
            if result is None:
                result = score(scorer, row, reply)
                stream.write(json.dumps({**result, "case_id": case_id}) + "\n")
                stream.flush()
            elif result.get("timed_out"):
                result = timed_out(benchmark_id, row)
            if benchmark_id == "ifstruct_v1":
                result.update(output_format=row["output_format"], require_wrapper_key=row["require_wrapper_key"])
            result.update(case_id=case_id, response_sha256=hashlib.sha256(reply.encode("utf-8")).hexdigest(),
                          truncated=item.get("token_budget_exhausted") is True)
            results.append(result)
    total, correct = len(results), sum(item["correct"] for item in results)
    metrics = {
        "total_count": total, "correct_count": correct,
        # A reply cut off by the token cap can still pass, so report both numbers beside the score.
        "truncated_reply_count": sum(item["truncated"] for item in results),
        "truncated_correct_count": sum(item["truncated"] and item["correct"] for item in results),
        # Runner gives no score when the official code could not judge every reply.
        "scorer_error_count": sum(item["scorer_error"] for item in results),
        "scorer_timeout_count": sum(item.get("timed_out") is True for item in results),
    }
    if benchmark_id == "ifbench_v1":
        flags = {name: [flag for item in results for flag in item[name + "_instruction_results"]]
                 for name in ("strict", "loose")}
        strict = sum(item["strict_correct"] for item in results)
        metrics.update(prompt_loose_accuracy=fraction(correct, total), prompt_strict_correct_count=strict,
                       prompt_strict_accuracy=fraction(strict, total), instruction_count=len(flags["loose"]),
                       instruction_loose_accuracy=fraction(sum(flags["loose"]), len(flags["loose"])),
                       instruction_strict_accuracy=fraction(sum(flags["strict"]), len(flags["strict"])),
                       reasoning_removed_count=sum(item["reasoning_removed"] for item in results),
                       empty_answer_count=sum(item["answer_empty"] for item in results))
        primary = "prompt_loose_accuracy"
    else:
        metrics["pass_rate"] = fraction(correct, total)
        for label, field, value in (("json", "output_format", "json"), ("yaml", "output_format", "yaml"),
                                    ("wrapper_key", "require_wrapper_key", True),
                                    ("bare_list", "require_wrapper_key", False)):
            chosen_rows = [item for item in results if item[field] == value]
            metrics[label + "_total_count"] = len(chosen_rows)
            metrics[label + "_correct_count"] = sum(item["correct"] for item in chosen_rows)
        primary = "pass_rate"
    write_jsonl(output / "item_results.jsonl", results)
    write_json(output / "summary.json", {
        "benchmark_id": benchmark_id, "display_name": DISPLAY[benchmark_id], "status": "completed", "case_count": total,
        "primary_metric": {"name": primary, "value": fraction(correct, total)}, "metrics": metrics,
        "artifacts": {"item_results_path": "item_results.jsonl"}})


def probe(benchmark_id, base):
    """Prove the packaged scorer works here: a passing and a failing reply, with no network."""
    manifest_bytes = (ROOT / "manifest.json").read_bytes()
    scorer = load_scorer(benchmark_id, base)
    if benchmark_id == "ifbench_v1":
        import emoji
        import importlib.metadata
        import nltk
        import syllapy
        manifest = json.loads(manifest_bytes)
        versions = {name: importlib.metadata.version(name) for name in ("emoji", "syllapy")}
        ready = (versions == {name: manifest["packages"][name]["version"] for name in versions}
                 and nltk.pos_tag(["Run"]) and nltk.corpus.stopwords.words("english") and syllapy.count("benchmark")
                 and emoji.is_emoji("\U0001F600"))
        row = {"key": "probe", "prompt": "probe", "instruction_id_list": ["count:numbers"], "kwargs": [{"N": 2}]}
        good = score_ifbench(scorer, row, "<think>3</think>1 and 2")
        bad = score_ifbench(scorer, dict(row, kwargs=[{"N": 2}]), "none")
    else:
        ready = True
        row = {"json_schema": {"type": "array", "items": {"type": "object", "properties": {"a": {"type": "integer"}},
               "required": ["a"]}}, "top_level_count": 1, "require_no_commentary": True, "output_format": "json",
               "top_level_key": None, "require_wrapper_key": False, "require_code_block": False}
        good, bad = score_ifstruct(scorer, row, '[{"a": 1}]'), score_ifstruct(scorer, row, "no")
    if not ready or not good["correct"] or bad["correct"] or good["scorer_error"] or bad["scorer_error"]:
        raise RuntimeError("packaged scorer probe failed")
    print(json.dumps({"python_version": sys.version.split()[0], "case_count": len(load_rows(benchmark_id)),
                      "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest()}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("probe", "prepare", "evaluate"))
    parser.add_argument("--benchmark", required=True, choices=sorted(DATA))
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--parent-seconds", type=float, help="exit when stdin closes, and after this long in any case")
    args = parser.parse_args()
    if args.parent_seconds:
        exit_with_parent(args.parent_seconds)
    if args.command == "probe":
        probe(args.benchmark, args.base)
    elif args.command == "prepare":
        prepare(args.benchmark, args.output_dir, args.limit)
    else:
        evaluate(args.benchmark, args.base, args.output_dir)


if __name__ == "__main__":
    main()
