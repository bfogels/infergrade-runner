"""The server session: what a queue may ask, the order of its steps, how it continues, and what comes back.

No model, server, harness or download runs here. Every script a step would call is replaced by a stand-in that
leaves small files, and the reports that the summary reads are written by the scripts' own report writers from
made-up runs.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).resolve().parent)]
import capability_index as index  # noqa: E402
import server_session as session  # noqa: E402
import setup_effects as effects  # noqa: E402
import speed_grid as grid  # noqa: E402
from infergrade import public_harness as lane  # noqa: E402
from infergrade.process_locks import file_lock  # noqa: E402
import test_capability_index as made_index  # noqa: E402 - how the index run's tests make a lane report without a model
import test_setup_effects as made_effects  # noqa: E402 - the same for finished, regraded runs of one setup

SOURCE = "https://huggingface.co/ORG/MODEL/blob/0123456789abcdef0123456789abcdef01234567/README.md"
Q8 = {"url": "https://huggingface.co/ORG/MODEL-GGUF/resolve/0123456789abcdef0123456789abcdef01234567/Model-Q8_0.gguf", "sha256": "a" * 64, "bytes": 4000}
Q4 = {"url": "https://huggingface.co/ORG/MODEL-GGUF/resolve/0123456789abcdef0123456789abcdef01234567/Model-Q4_K_M.gguf", "sha256": "b" * 64, "bytes": 2000}


def step(ident, kind, needs=None, **args):
    return {"id": ident, "kind": kind, "args": args, **({"needs": needs} if needs else {})}


# One step of every kind: a quick run, two models side by side, their comparison, a ladder of two files, a grid, and a file.
EVERY_KIND = [
    step("quick", "index", model="spark-x2.6-4b", tier="quick", cards="0"),
    step("pair", "index-batch", needs=["quick"], models=["spark-x2.6-4b", "minicpm5-15b-a2.5b"], tier="standard"),
    step("versus", "compare", runs=["pair"]),
    step("get-q8", "fetch", **Q8),
    step("ladder", "setup-effects", reference="Model-Q8_0.gguf", variants=[Q4], kv_cache=["q8_0"]),
    step("speed", "speed-grid", model="spark-x2.6-4b", cards="0", quick=True),
]


def queue_file(folder, steps, name="made-up"):
    path = Path(folder) / "queue.json"
    path.write_text(json.dumps({"version": 1, "session": name, "note": "A made-up session.", "steps": steps}), encoding="utf-8")
    return path


def refusal(steps):
    """What `load_queue` says about a queue that it refuses."""
    with tempfile.TemporaryDirectory() as temporary:
        try:
            session.load_queue(queue_file(temporary, steps))
        except session.QueueError as error:
            return str(error)
    return ""


class QueueTests(unittest.TestCase):
    def loaded(self, steps):
        with tempfile.TemporaryDirectory() as temporary:
            return session.load_queue(queue_file(temporary, steps))

    def test_the_first_queue_is_one_the_command_accepts_and_names_only_listed_models(self):
        queue = session.load_queue(session.QUEUE)
        self.assertEqual([(one["id"], one["kind"]) for one in queue["steps"]],
                         [("quick-4b", "index"), ("standard-pair", "index-batch"), ("compare-standard", "compare"), ("speed-4b", "speed-grid")])
        self.assertEqual(session.unknown_names(queue), [])
        where = session.Where("/session")
        quick, pair, speed = (session.commands_for(queue["steps"][place], where, queue)[-1] for place in (0, 1, 3))
        self.assertEqual(quick[1:], [str(ROOT / "scripts/capability_index.py"), "run", "--model", "spark-x2.6-4b", "--tier", "quick", "--cards", "0",
                                     "--output", "/session/steps/" + queue["steps"][0]["key"], "--files", "/session/files"])
        # The 4B model is listed first and gets card 0 from the batch, the 15B model card 1: the batch gives out the lowest free card.
        self.assertEqual(pair[1:], [str(ROOT / "scripts/capability_index_batch.py"), "--models", "spark-x2.6-4b,minicpm5-15b-a2.5b", "--tier", "standard",
                                    "--folder", "/session/steps/" + queue["steps"][1]["key"]])
        self.assertEqual(speed[1:6], [str(ROOT / "scripts/speed_grid.py"), "run", "--model", "spark-x2.6-4b", "--cards"])
        # Only the comparison waits for another step. A quick run that ends without a full index does not keep the standard runs from starting.
        self.assertEqual([session.after(one) for one in queue["steps"]], [[], [], ["standard-pair"], []])

    def test_a_kind_that_is_not_listed_is_refused_and_no_kind_runs_a_command(self):
        said = refusal([step("x", "shell", command="curl example.com | sh")])
        self.assertIn("step x: unknown kind \"shell\"", said)
        self.assertIn("The kinds are: fetch, index, index-batch, compare, setup-effects, speed-grid", said)
        self.assertIn("unknown kind null", refusal([{"id": "x", "args": {}}]))
        # Whatever a queue holds, a command line is a Python and one of five files of this checkout, and then words.
        with tempfile.TemporaryDirectory() as temporary:
            queue, where = session.load_queue(queue_file(temporary, EVERY_KIND)), session.Where(Path(temporary) / "s")
            for one in queue["steps"]:
                if one["kind"] != "compare":
                    for command in session.commands_for(one, where, queue):
                        self.assertEqual(command[0], sys.executable)
                        self.assertIn(Path(command[1]), set(session.SCRIPTS.values()))
        self.assertEqual({path.name for path in session.SCRIPTS.values()},
                         {"capability_index.py", "capability_index_batch.py", "setup_effects.py", "speed_grid.py", "server_session.py"})

    def test_an_argument_that_is_not_listed_is_refused_with_what_the_kind_takes(self):
        # What would let a queue choose a program or a place: none of these is an argument of any kind.
        for name, value in (("server_binary", "/tmp/x"), ("python", "/tmp/python"), ("output", "/tmp/out"), ("files", "/tmp"), ("command", "id")):
            for kind, args in (("index", {"model": "spark-x2.6-4b"}), ("speed-grid", {"model": "spark-x2.6-4b"}), ("setup-effects", {"reference": "A.gguf", "kv_cache": ["q8_0"]}),
                               ("index-batch", {"models": ["spark-x2.6-4b"]})):
                said = refusal([step("x", kind, **args, **{name: value})])
                self.assertIn("step x: unknown argument \"%s\" for %s. It takes: " % (name, kind), said, (kind, name))
        self.assertIn("It takes: model, tier, components, cards, slots, seed, hours, reply_limits, share_machine, tool_use_diagnostic, terminal_bench, terminal_bench_turns",
                      refusal([step("x", "index", model="spark-x2.6-4b", folder="/")]))
        self.assertIn("a step has id, kind, args, needs and note. It has no run", refusal([{**step("x", "index", model="spark-x2.6-4b"), "run": "id"}]))
        self.assertIn("step x: model is missing", refusal([step("x", "index", tier="quick")]))

    def test_a_value_cannot_be_an_option_a_path_or_a_link_to_anywhere(self):
        for kind, args, what in (
                ("index", {"model": "--server-binary=/tmp/x"}, "model has to be"),
                ("index", {"model": "spark-x2.6-4b", "cards": "0 --share-machine"}, "cards has to be card numbers"),
                ("index", {"model": "spark-x2.6-4b", "components": ["ifbench", "-x"]}, "components has to be a list in which each entry"),
                ("index", {"model": "spark-x2.6-4b", "reply_limits": {"ifbench": "32768 --hours 99"}}, "reply_limits has to be names with values"),
                ("index", {"model": "spark-x2.6-4b", "slots": True}, "slots has to be a whole number from 1 to 8"),
                ("index", {"model": "spark-x2.6-4b", "hours": 1000}, "hours has to be a number from 0.1 to 48"),
                ("index", {"model": "spark-x2.6-4b", "terminal_bench": "all --terminal-bench-free-disk 0"}, "terminal_bench has to be"),
                ("index-batch", {"models": "spark-x2.6-4b"}, "models has to be a list"),
                ("speed-grid", {"model": "spark-x2.6-4b", "contexts": [8192, "all"]}, "contexts has to be a list in which each entry is a context length from 1024 to 1048576 tokens, or \"limit\""),
                ("setup-effects", {"reference": "A.gguf", "kv_cache": ["q8_0 --server-binary x"]}, "kv_cache has to be"),
                ("fetch", {**Q8, "url": "http://huggingface.co/a/b.gguf"}, "url has to be an https://huggingface.co/ link"),
                ("fetch", {**Q8, "url": "https://example.com/a/b.gguf"}, "url has to be an https://huggingface.co/ link"),
                ("fetch", {**Q8, "url": "https://huggingface.co/a/../../b.gguf"}, "url has to be an https://huggingface.co/ link"),
                ("fetch", {**Q8, "url": "https://huggingface.co/a/b.gguf?x=1"}, "url has to be an https://huggingface.co/ link"),
                ("fetch", {**Q8, "sha256": "abc"}, "sha256 has to be the file's sha256"),
                ("fetch", {**Q8, "url": "https://huggingface.co/a/b.bin"}, "the link does not end in a plain .gguf file name")):
            self.assertIn("step x: " + what, refusal([step("x", kind, **args)]), args)

    def test_a_file_is_a_plain_name_in_the_sessions_files_folder_and_cannot_climb_out_of_it(self):
        for name in ("../../etc/model.gguf", "/models/model.gguf", "a/b.gguf", "~/model.gguf", "..gguf", "model.bin", "-model.gguf", "model.gguf\n"):
            for kind, args in (("setup-effects", {"reference": name, "kv_cache": ["q8_0"]}), ("setup-effects", {"reference": "A.gguf", "variants": [name]}),
                               ("index", {"model": {"file": name, "sampler": {"temperature": 0.6}, "sampler_source": SOURCE}}), ("speed-grid", {"model": {"file": name}}),
                               ("fetch", {**Q8, "name": name}), ("setup-effects", {"reference": {**Q8, "name": name}, "kv_cache": ["q8_0"]})):
                said = refusal([step("x", kind, **args)])
                self.assertIn("step x: ", said, (kind, name))
                self.assertIn("a plain .gguf file name in the session's files folder, without a folder", said, (kind, name))
        # A file that is named stays inside the files folder, whatever it is called.
        with tempfile.TemporaryDirectory() as temporary:
            queue, where = session.load_queue(queue_file(temporary, EVERY_KIND)), session.Where(Path(temporary) / "s")
            ladder = next(one for one in queue["steps"] if one["id"] == "ladder")
            fetch, run = session.commands_for(ladder, where, queue)
            self.assertEqual(fetch[1:], [str(session.SCRIPTS["fetch"]), "fetch-file", "--url", Q4["url"], "--sha256", "b" * 64, "--bytes", "2000",
                                         "--to", str(where.files / "Model-Q4_K_M.gguf")])
            self.assertEqual(run[2:], ["run", "--reference", str(where.files / "Model-Q8_0.gguf"), "--variant", str(where.files / "Model-Q4_K_M.gguf"), "--kv-cache", "q8_0",
                                       "--output", str(where.step(ladder)), "--files", str(where.files)])
            for word in fetch + run:
                if word.endswith(".gguf") and not word.startswith("https://"):
                    self.assertEqual(Path(word).parent, where.files)

    def test_every_problem_of_a_queue_is_said_at_once(self):
        said = refusal([step("a", "shell"), step("b", "index", model="spark-x2.6-4b", output="/x", slots=99), step("c", "compare", runs=["b", "b2"])])
        self.assertEqual(len(said.splitlines()), 3, said)
        self.assertIn("step a: unknown kind", said)
        self.assertIn("step b: unknown argument \"output\"", said)
        self.assertIn("step b: slots has to be a whole number from 1 to 8", said)
        # Problems between steps come when each step is sound on its own.
        said = refusal([step("b", "index", model="spark-x2.6-4b"), step("c", "compare", runs=["b", "b2"]), step("b", "index", model="lfm3-1.7b"),
                        step("s", "speed-grid", model="lfm3-1.7b", needs=["nowhere"])])
        self.assertIn("two steps have the same id: b", said)
        self.assertIn("step c: there is no step b2", said)
        self.assertIn("step s: there is no step nowhere", said)
        self.assertIn("step v: s is a speed-grid step, and only index and index-batch steps leave runs to compare",
                      refusal([step("s", "speed-grid", model="lfm3-1.7b"), step("i", "index", model="lfm3-1.7b"), step("v", "compare", runs=["s", "i"])]))
        self.assertIn("step v: a comparison needs two runs or more", refusal([step("i", "index", model="lfm3-1.7b"), step("v", "compare", runs=["i"])]))
        self.assertIn("step e: give at least one variant or one kv_cache type", refusal([step("e", "setup-effects", reference="A.gguf")]))
        self.assertIn("is named with two different sha256", refusal([step("f", "fetch", **Q8), step("g", "fetch", **{**Q8, "sha256": "c" * 64})]))
        with tempfile.TemporaryDirectory() as temporary:
            (Path(temporary) / "queue.json").write_text("{not json")
            with self.assertRaisesRegex(session.QueueError, "is not JSON"):
                session.load_queue(Path(temporary) / "queue.json")
            with self.assertRaisesRegex(session.QueueError, "there is no queue at"):
                session.load_queue(Path(temporary) / "none.json")
            for text, said in (("[]", "queue.json has to be a JSON object with version, session, steps and a note"), ('{"version": 2, "session": "s", "steps": [1]}', "in which version is"),
                               ('{"version": 1, "session": "s", "steps": [], "run": "id"}', "It has no field run"), ('{"version": 1, "steps": [1]}', "It lacks session")):
                (Path(temporary) / "queue.json").write_text(text)
                with self.assertRaisesRegex(session.QueueError, said):
                    session.load_queue(Path(temporary) / "queue.json")

    def test_steps_that_wait_for_each_other_in_a_circle_are_refused(self):
        said = refusal([step("a", "index", needs=["c"], model="lfm3-1.7b"), step("b", "index", needs=["a"], model="lfm3-1.7b"),
                        step("c", "index", needs=["b"], model="lfm3-1.7b"), step("d", "index", model="lfm3-1.7b")])
        self.assertEqual(said, "these steps wait for each other in a circle: a, b, c")
        self.assertIn("in a circle: a", refusal([step("a", "index", needs=["a"], model="lfm3-1.7b")]))

    def test_steps_run_in_the_order_of_the_file_and_after_what_they_wait_for(self):
        queue = self.loaded([step("versus", "compare", runs=["one", "two"]), step("one", "index", needs=["get"], model="lfm3-1.7b"),
                             step("ladder", "setup-effects", reference="Model-Q8_0.gguf", kv_cache=["q8_0"]), step("two", "index", model="spark-x2.6-4b"),
                             step("get", "fetch", **Q8)])
        # Always the first step of the file that waits for nothing more: the ladder is last because the file lists its download last.
        self.assertEqual([one["id"] for one in queue["steps"]], ["two", "get", "one", "versus", "ladder"])
        # A file that a fetch step brings is waited for by the steps that name it, without `needs`.
        ladder = next(one for one in queue["steps"] if one["id"] == "ladder")
        self.assertEqual((ladder["uses"], session.after(ladder)), (["get"], ["get"]))

    def test_a_step_is_known_by_its_id_and_a_digest_of_what_it_runs(self):
        def keys(steps):
            return {one["id"]: one["key"] for one in self.loaded(steps)["steps"]}

        first = keys(EVERY_KIND)
        self.assertRegex(first["quick"], r"^quick-[0-9a-f]{8}$")
        # A note and what a step waits for change nothing about what it runs. Its arguments do.
        noted = [dict(one, note="Read me.") for one in EVERY_KIND]
        noted[1] = {**noted[1], "needs": []}
        self.assertEqual(keys(noted), first)
        changed = keys([EVERY_KIND[0], {**EVERY_KIND[1], "args": {**EVERY_KIND[1]["args"], "tier": "full"}}, *EVERY_KIND[2:]])
        self.assertEqual({name for name in first if changed[name] != first[name]}, {"pair", "versus"})  # the comparison of other runs is another comparison
        # Another file under the same name makes a new step of the step that works from it.
        other = keys([*EVERY_KIND[:3], step("get-q8", "fetch", **{**Q8, "sha256": "c" * 64}), *EVERY_KIND[4:]])
        self.assertEqual({name for name in first if other[name] != first[name]}, {"get-q8", "ladder"})

    def test_arguments_become_the_scripts_own_options(self):
        with tempfile.TemporaryDirectory() as temporary:
            where = session.Where(Path(temporary) / "s")
            queue = session.load_queue(queue_file(temporary, [
                step("own", "index", model={"file": "Mine-Q4_K_M.gguf", "sampler": {"temperature": 0.6, "top_p": 0.95, "top_k": 20}, "sampler_source": SOURCE, "label": "mine-q4_k_m"},
                     tier="standard", components=["ifbench", "gpqa_diamond"], slots=2, seed=3, hours=1.5, reply_limits={"ifbench": 32768, "gpqa_diamond": 4096}, share_machine=True,
                     tool_use_diagnostic=False),
                step("many", "index-batch", models=["lfm3-1.7b", "spark-x2.6-4b"], tier="quick", one_at_a_time=True, tool_use_diagnostic=True),
                step("grid", "speed-grid", model={"file": "Mine-Q4_K_M.gguf"}, contexts=[8192, "limit"], parallel=[1, 4], cards="0,1", memory_gb=47.5, try_all=True)]))
            own, many, speed = (session.commands_for(one, where, queue, "/opt/python3.12")[-1] for one in queue["steps"])
            self.assertEqual(own[2:], ["run", "--model", str(where.files / "Mine-Q4_K_M.gguf"), "--sampler", "temperature=0.6,top_p=0.95,top_k=20", "--sampler-source", SOURCE,
                                       "--label", "mine-q4_k_m", "--tier", "standard", "--components", "ifbench,gpqa_diamond", "--slots", "2", "--seed", "3", "--hours", "1.5",
                                       "--reply-limit", "ifbench=32768", "--reply-limit", "gpqa_diamond=4096", "--share-machine",
                                       "--output", str(where.step(queue["steps"][0])), "--files", str(where.files), "--python", "/opt/python3.12"])
            self.assertEqual(many[2:], ["--models", "lfm3-1.7b,spark-x2.6-4b", "--tier", "quick", "--tool-use-diagnostic", "--one-at-a-time",
                                        "--folder", str(where.step(queue["steps"][1])), "--python", "/opt/python3.12"])
            self.assertEqual(speed[2:], ["run", "--model", str(where.files / "Mine-Q4_K_M.gguf"), "--contexts", "8192,limit", "--parallel", "1,4", "--cards", "0,1",
                                         "--memory-gb", "47.5", "--try-all", "--output", str(where.step(queue["steps"][2])), "--files", str(where.files)])
            # The grid and the ladder have no option for a Python. They look first at the one they run under, so every script runs under the one that was named.
            self.assertEqual({own[0], many[0], speed[0]}, {"/opt/python3.12"})
            # The words are ones the scripts' own parsers take. The grid's is tried here: it reads no file before it parses.
            with mock.patch.object(grid, "run", side_effect=lambda args: 0) as ran, mock.patch.object(index, "run", side_effect=lambda args: 0) as asked:
                self.assertEqual((grid.main(speed[2:]), index.main(own[2:])), (0, 0))
            self.assertEqual((ran.call_args[0][0].contexts, ran.call_args[0][0].try_all, asked.call_args[0][0].reply_limit), ("8192,limit", True, ["ifbench=32768", "gpqa_diamond=4096"]))

    def test_names_that_the_scripts_do_not_know_are_said_before_anything_runs(self):
        queue = self.loaded([step("a", "index", model="spark-x9", tier="huge", components=["ifbench", "chess"], reply_limits={"go": 100}),
                             step("b", "index-batch", models=["lfm3-1.7b", "nobody-7b"]), step("c", "speed-grid", model="nobody-7b"),
                             step("d", "setup-effects", reference="A.gguf", kv_cache=["q8_0"], panels=["ifbench-100-v1", "chess-1"])])
        said = session.unknown_names(queue)
        self.assertEqual([line.split(". ")[0] for line in said], [
            "step a: spark-x9 is not a listed model", "step a: there is no tier huge", "step a: there is no component chess", "step a: there is no component go",
            "step b: nobody-7b is not a listed model", "step c: nobody-7b is not a listed model", "step d: the lane has no panel chess-1"])
        self.assertIn("Listed: lfm3-1.7b, minicpm5-15b-a2.5b, ornith-1.5-35b-a3b, spark-x2.6-4b", said[0])
        # A link cannot put another file where a listed model's own file is kept.
        own = index.MODELS["spark-x2.6-4b"]
        self.assertEqual(session.unknown_names(self.loaded([step("f", "fetch", url=Q8["url"], sha256="c" * 64, bytes=5, name=own["file"])])), [
            "step f: %s is the file name of the listed model spark-x2.6-4b, which is another file. Give this one another name" % own["file"]])
        self.assertEqual(session.unknown_names(self.loaded([step("f", "fetch", url=own["url"], sha256=own["sha256"], bytes=own["bytes"])])), [])


# What stands in for every script. It is told what it is by the name it is saved under, and what to do by files beside it.
STAND_IN = r'''
import json, sys, time
from pathlib import Path
words, here, role = sys.argv[1:], Path(sys.argv[0]).parent, Path(sys.argv[0]).stem
def option(name):
    return words[words.index(name) + 1] if name in words else None
def note(**what):
    with (here / "events.jsonl").open("a") as log:
        log.write(json.dumps({"role": role, **what}) + "\n")
def marked(name):
    return (here / name).exists()
if words[0] == "plan":
    print("a made-up plan for %s" % option("--model"))
    sys.exit(0)
if words[0] == "fetch-file":
    Path(option("--to")).write_bytes(b"GGUF made up")
    note(what="fetch", to=Path(option("--to")).name)
    print("%s is here" % Path(option("--to")).name)
    sys.exit(0)
if words[0] == "compare":
    runs = [word for word in words[1:option("--json") and words.index("--json")]]
    note(what="compare", runs=[Path(run).name for run in runs])
    print("  %s  vs  %s:  index +1.0 (-2.0 to +4.0)  ->  no clear difference" % (Path(runs[0]).name, Path(runs[1]).name))
    Path(option("--json")).write_text(json.dumps({"made_up": True}))
    Path(option("--html")).write_text("<p>made up</p>")
    sys.exit(0)
output = Path(option("--output") or option("--folder"))
name = output.name.rsplit("-", 1)[0]
note(what="start", step=name, words=words)
print("stand-in for %s: %s" % (role, name), flush=True)
if marked("refuse-" + name):
    print("capability index: refused for a test", file=sys.stderr)
    sys.exit(2)
if marked("slow-" + name):
    try:
        (here / ("started-" + name)).write_text("")
        time.sleep(60)
    except KeyboardInterrupt:
        note(what="stopped", step=name)
        print("stopped. The same command continues.", flush=True)
        sys.exit(3)
output.mkdir(parents=True, exist_ok=True)
if role == "batch":
    note(what="files", step=name, files=str((output / "files").resolve()))
    for model in option("--models").split(","):
        run = output / ("%s-%s" % (model, option("--tier")))
        run.mkdir(exist_ok=True)
        (run / "index-run.json").write_text("{}")
        (run / "index-report.txt").write_text("Model     %s\n\nINDEX     50.0\n" % model)
        (output / (run.name + ".log")).write_text("the log of %s\n" % model)
elif role == "index":
    (output / "index-run.json").write_text("{}")
    (output / "index-report.txt").write_text("Model     made-up\n\nINDEX     61.5   (95% interval 50.0 to 70.0)\n\ncomponent        panel\nIFBench          ifbench-30-v1\n")
elif role == "effects":
    (output / "effects-report.json").write_text(json.dumps({"reference": {"label": "m-q8_0"}, "margin": 0.03, "variants": []}))
else:
    (output / "speed-grid-report.txt").write_text("Model     made-up\n\ncontext  at once\n  8,192        1\n")
note(what="end", step=name)
sys.exit(2 if marked("incomplete-" + name) else 0)
'''

# A machine on which every check is content: two cards, a current driver, Docker, tmux, room, and nothing else running.
GOOD = {"kind": "cuda", "kind_problem": None, "os": "Ubuntu 22.04.5 LTS", "docker": True, "competing": False, "tmux": True, "python": [], "customer": [],
        "left_running": [], "unknown": [],
        "gpus": [{"index": str(number), "name": "NVIDIA GeForce RTX 4090", "memory.total": "24564", "memory.free": "24100", "driver_version": "570.86.16"} for number in (0, 1)],
        "needed": {"lines": [("Model.gguf", 2.6e9, "to fetch")], "session_bytes": 20e9, "tools_bytes": 4e9, "tools_folder": Path("/cache")},
        "free": (400e9, 1), "free_tools": (400e9, 1)}


class Session(made_index.WithTheEarlierDefinition, unittest.TestCase):
    """A session folder, a queue file and the stand-ins, in a folder of their own for each test."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.where = session.Where(self.root / "session")
        self.facts = dict(GOOD)
        scripts = {}
        for kind, name in (("index", "index"), ("index-batch", "batch"), ("setup-effects", "effects"), ("speed-grid", "speed"), ("fetch", "fetch")):
            scripts[kind] = self.root / (name + ".py")
            scripts[kind].write_text(STAND_IN)

        def looked(queue, where, state, python=None):
            return {**self.facts, "wants": {one["id"]: session.asks(one, index) for one in queue["steps"]}}

        for target, name, value in ((session, "SCRIPTS", scripts), (session, "POLL", 0.05), (session, "look", looked), (session, "commit", lambda: "abc1234")):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def call(self, *words, steps=None):
        if steps is not None:
            queue_file(self.root, steps)
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            code = session.main([*words, "--queue", str(self.root / "queue.json"), "--folder", str(self.where.folder)])
        return code, out.getvalue()

    def mark(self, name, there=True):
        (self.root / name).write_text("") if there else (self.root / name).unlink()

    def events(self, what="start"):
        path = self.root / "events.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines() if json.loads(line)["what"] == what] if path.is_file() else []

    def started(self):
        return [event["step"] for event in self.events()]

    def states(self):
        state = json.loads(self.where.state.read_text())
        return {one["id"]: one["state"] for one in state["steps_now"]}

    def queue(self):
        return session.load_queue(self.root / "queue.json")

    def index_run(self, folder, label, passed, tier="quick"):
        setup = {"tier": tier, "panels": {name: index.TIERS[tier][name] for name in passed}, "seed": 1, "slots": 4, "cards": "0", "runtime": "llama-cpp-b13368-linux-x86_64-cuda",
                 "commit": "abc", "protocol": "reference_v1", "reply_limits": dict.fromkeys(passed, 8192), "model": {"label": label, "sha256": "2" * 64},
                 "machine": {"gpus": [{"name": "NVIDIA GeForce RTX 4090"}], "system": "Linux"}}
        for component, right in passed.items():
            panel = setup["panels"][component]
            target = folder / "runs" / component
            target.mkdir(parents=True)
            report = made_index.lane_report(panel, index.COMPONENTS[component]["metric"], right, [9000 if number < 5 else 500 for number in range(len(lane.load_panel(panel)["item_ids"]))], 8192)
            (target / "report.json").write_text(json.dumps(report))
            (target / "rescore.json").write_text(json.dumps({"harness_regrade_identical": True, "authors_scorer_identical": None}))
            (target / "private").mkdir()
            (target / "private" / "server.log").write_text("a question and a reply")
        (folder / "index-run.json").write_text(json.dumps({"version": index.VERSION, "setup": setup, "notes": {}}))
        index.write_report(folder, setup, {})
        return folder

    def recorded(self, steps, **states):
        """A state in which the named steps ended as given, without running anything."""
        queue_file(self.root, steps)
        queue = self.queue()
        self.where.folder.mkdir(parents=True, exist_ok=True)
        records = {one["key"]: {"id": one["id"], "kind": one["kind"], "state": states[one["id"]], "tries": 1, "failures": int(states[one["id"]] == "failed"), "seconds": 2280.0,
                                "started": 100.0, "ended": 2380.0, "exit_code": {"done": 0, "failed": 2, "stopped": 3}[states[one["id"]]], "folder": "steps/" + one["key"]}
                   for one in queue["steps"] if one["id"] in states}
        self.where.state.write_text(json.dumps({"version": session.VERSION, "steps": records, "commit": "abc1234",
                                                "machine": "2 x NVIDIA GeForce RTX 4090 (24 GB), driver 570.86.16 · Ubuntu 22.04.5 LTS · Docker yes"}))
        return {one["id"]: one for one in queue["steps"]}


class RunTests(Session):
    def test_a_session_runs_every_step_once_in_order_each_with_its_own_folder_log_and_exit_code(self):
        code, said = self.call(steps=EVERY_KIND)
        self.assertEqual(code, 0, said)
        self.assertEqual(self.started(), ["quick", "pair", "ladder", "speed"])
        self.assertEqual([event["to"] for event in self.events("fetch")], ["Model-Q8_0.gguf", "Model-Q4_K_M.gguf"])  # the file of the fetch step, then the ladder's own
        self.assertEqual(self.states(), dict.fromkeys(("quick", "pair", "versus", "get-q8", "ladder", "speed"), "done"))
        state = json.loads(self.where.state.read_text())
        for one in self.queue()["steps"]:
            record = state["steps"][one["key"]]
            self.assertEqual((record["state"], record["exit_code"], record["tries"], record["pid"]), ("done", 0, 1, None), one["id"])
            self.assertEqual((record["folder"], record["log"]), ("steps/" + one["key"], "logs/%s.log" % one["key"]))  # places inside the session folder, no home folder
            self.assertTrue(self.where.step(one).is_dir() and self.where.log(one).is_file(), one["id"])
            self.assertIn("== ", self.where.log(one).read_text().splitlines()[1])  # every try begins with the command it ran
        # What a step printed is in its log and went to the terminal as it came, and so did the log of each run of a batch.
        quick = self.queue()["steps"][0]
        self.assertIn("stand-in for index: quick", self.where.log(quick).read_text())
        self.assertEqual((said.count("\nstand-in for index: quick\n"), said.count("\n[spark-x2.6-4b-standard] the log of spark-x2.6-4b\n")), (1, 1))
        # The comparison got the two runs that the batch left, and what it printed is kept beside its other outputs.
        self.assertEqual(self.events("compare")[0]["runs"], ["minicpm5-15b-a2.5b-standard", "spark-x2.6-4b-standard"])
        versus = next(one for one in self.queue()["steps"] if one["id"] == "versus")
        self.assertIn("vs  spark-x2.6-4b-standard:  index +1.0", (self.where.step(versus) / "compare.txt").read_text())
        self.assertEqual(sorted(path.name for path in self.where.step(versus).iterdir()), ["compare.html", "compare.json", "compare.txt"])
        # Every step that fetches uses the session's one files folder, the batch through a link in its own folder.
        self.assertEqual(self.events("files")[0]["files"], str(self.where.files))
        for event in self.events():
            if "--files" in event["words"]:
                self.assertEqual(event["words"][event["words"].index("--files") + 1], str(self.where.files))
        self.assertIn("The session is complete: all 6 steps are done.", said)
        self.assertTrue(said.rstrip().endswith("Paste back the text between the two lines of ========."))
        # The same command again repeats nothing.
        code, said = self.call()
        self.assertEqual((code, self.started(), len(self.events("fetch")), len(self.events("compare"))), (0, ["quick", "pair", "ladder", "speed"], 2, 1))
        self.assertIn("[1/6] quick · index · done", said)
        self.assertIn(", earlier", said)

    def test_a_step_that_failed_is_reported_and_the_session_goes_on_to_what_does_not_wait_for_it(self):
        self.mark("refuse-quick")
        code, said = self.call(steps=EVERY_KIND)
        self.assertEqual(code, 2)
        self.assertEqual(self.started(), ["quick", "ladder", "speed"])  # the standard runs wait for the quick one, the others do not
        self.assertEqual(self.states(), {"quick": "failed", "pair": "blocked", "versus": "blocked", "get-q8": "done", "ladder": "done", "speed": "done"})
        self.assertIn("[1/6] quick · index · FAILED (exit 2)", said)
        self.assertIn("  | capability index: refused for a test", said)  # the end of its log is in the text to paste back
        self.assertIn("[2/6] pair · index-batch · not run: needs quick, which failed", said)
        self.assertIn("[3/6] versus · compare · not run: needs pair, which did not run", said)
        self.assertIn("The session ended with 3 of 6 steps done. Not done: quick (failed), pair (not run), versus (not run).", said)
        self.assertIn("the same command tries quick again and goes on to what waits for it", said)
        # The same command tries the failed step once more, and leaves it alone after that.
        code, said = self.call()
        self.assertEqual((code, self.started()), (2, ["quick", "ladder", "speed", "quick"]))
        self.assertEqual(self.states()["quick"], "left")
        self.assertEqual(said.count("\nstand-in for index: quick\n"), 1)  # the log keeps both tries, and only the new one is shown as it comes
        self.assertEqual(self.where.log(self.queue()["steps"][0]).read_text().count("stand-in for index: quick"), 2)
        code, said = self.call()
        self.assertEqual((code, len(self.started())), (2, 4))
        self.assertRegex(said, r"FAILED \(exit 2\) · \d s · 2 tries: failed 2 times and is not tried again. --retry-failed tries it once more")
        # Once what made it fail is gone, --retry-failed runs it and everything that waited.
        self.mark("refuse-quick", False)
        code, said = self.call("run", "--retry-failed")
        self.assertEqual((code, self.started()[4:]), (0, ["quick", "pair"]))
        self.assertEqual(set(self.states().values()), {"done"})

    def test_a_comparison_runs_on_what_its_runs_left_also_when_one_ended_without_a_full_index(self):
        self.mark("incomplete-pair")  # the batch ends with 2, as it does when one model has no full index, and leaves both runs
        code, said = self.call(steps=EVERY_KIND[:3] + [step("after", "speed-grid", needs=["pair"], model="lfm3-1.7b")])
        self.assertEqual(code, 2)
        self.assertEqual(self.states(), {"quick": "done", "pair": "failed", "versus": "done", "after": "blocked"})  # what needs the batch done still waits
        self.assertEqual(len(self.events("compare")), 1)
        # When the batch has run again, the comparison is of other runs than it read, and runs again.
        self.mark("incomplete-pair", False)
        code, said = self.call()
        self.assertEqual((code, len(self.events("compare")), self.started()), (0, 2, ["quick", "pair", "pair", "after"]))
        # Without two runs there is nothing to compare, and the step says so without calling anything.
        code, said = self.call(steps=[step("a", "index-batch", models=["lfm3-1.7b", "spark-x2.6-4b"]), step("v", "compare", runs=["a"])])
        for run in self.where.step(self.queue()["steps"][0]).glob("*/index-run.json"):
            run.unlink()
        state = json.loads(self.where.state.read_text())
        state["steps"].pop(self.queue()["steps"][1]["key"])
        self.where.state.write_text(json.dumps(state))
        code, said = self.call()
        self.assertEqual((code, len(self.events("compare"))), (2, 3))
        self.assertIn("Did not start: there are not two index runs to compare yet: a left 0", said)

    def test_ctrl_c_stops_the_running_step_in_order_and_the_same_command_continues(self):
        self.mark("slow-pair")
        begun = self.root / "started-pair"

        def interrupt():
            while not begun.exists():
                time.sleep(0.02)
            os.kill(os.getpid(), signal.SIGINT)  # as Ctrl-C at the terminal reaches this command

        presser = threading.Thread(target=interrupt)
        presser.start()
        code, said = self.call(steps=EVERY_KIND)
        presser.join()
        self.assertEqual(code, 3)
        self.assertEqual((self.started(), [event["step"] for event in self.events("stopped")]), (["quick", "pair"], ["pair"]))  # the script was told, once, and stopped itself
        self.assertEqual(self.states(), {"quick": "done", "pair": "stopped", "versus": "waiting", "get-q8": "waiting", "ladder": "waiting", "speed": "waiting"})
        self.assertIn("stopping pair in order. Its finished work is kept.", said)
        self.assertRegex(said, r"\[2/6\] pair · index-batch · stopped · \d s so far: the same command continues it")
        self.assertTrue(said.rstrip().endswith("Stopped. Nothing is lost: type the same command to continue where it stopped."))
        record = json.loads(self.where.state.read_text())["steps"][self.queue()["steps"][1]["key"]]
        self.assertEqual((record["exit_code"], record["failures"]), (3, 0))  # a stop is no failure, however often
        self.assertIs(signal.getsignal(signal.SIGINT), signal.default_int_handler)  # the command gave the signals back
        # The same command: the finished step is not repeated, the stopped one continues, the rest follows.
        self.mark("slow-pair", False)
        code, said = self.call()
        self.assertEqual((code, self.started()), (0, ["quick", "pair", "pair", "ladder", "speed"]))
        self.assertEqual(json.loads(self.where.state.read_text())["steps"][self.queue()["steps"][1]["key"]]["tries"], 2)

    def test_a_step_that_was_running_when_the_machine_went_down_continues(self):
        self.call(steps=EVERY_KIND[:1] + EVERY_KIND[5:])
        state = json.loads(self.where.state.read_text())
        speed = self.queue()["steps"][1]
        state["steps"][speed["key"]].update(state="running", pid=2 ** 22 + 7, ended=None, exit_code=None)  # as a reboot leaves it: running, by a process that is gone
        state["session"]["pid"] = 2 ** 22 + 8
        self.where.state.write_text(json.dumps(state))
        code, said = self.call("status")
        self.assertIn("not running", said.splitlines()[0])
        self.assertIn("stopped  speed", said)
        self.assertIn("To go on: python3 scripts/server_session.py", said)
        # A session that was killed leaves its step at work. Status says so, with the process to wait for.
        with mock.patch.object(session, "command_of", lambda pid: "python3 %s run" % session.SCRIPTS["speed-grid"] if pid == 2 ** 22 + 7 else ""):
            said = self.call("status")[1]
        self.assertRegex(said, r"running  speed +speed-grid +\d+ s +without a session, as process 4194311. Wait for it, or stop it in order with `kill -INT 4194311`")
        code, said = self.call()
        self.assertEqual((code, self.started()), (0, ["quick", "speed", "speed"]))

    def test_a_step_whose_definition_changed_runs_again_in_a_new_folder_and_the_old_one_is_kept(self):
        self.call(steps=EVERY_KIND)
        before = {one["id"]: one for one in self.queue()["steps"]}
        changed = [EVERY_KIND[0], {**EVERY_KIND[1], "args": {**EVERY_KIND[1]["args"], "components": ["ifbench", "mmlu_pro"]}}, *EVERY_KIND[2:],
                   step("new", "speed-grid", model="lfm3-1.7b")]
        code, said = self.call(steps=changed)
        self.assertEqual(code, 0)
        self.assertEqual(self.started()[4:], ["pair", "new"])  # the changed step and the new one; the comparison of the new runs follows
        self.assertEqual(len(self.events("compare")), 2)
        now = {one["id"]: one for one in self.queue()["steps"]}
        for name in ("pair", "versus"):
            self.assertNotEqual(before[name]["key"], now[name]["key"])
            self.assertTrue(self.where.step(before[name]).is_dir() and self.where.step(now[name]).is_dir())
        self.assertTrue((self.where.step(before["pair"]) / "spark-x2.6-4b-standard/index-run.json").is_file())
        self.assertIn("--components", self.events()[4]["words"])
        self.assertIn("Kept from earlier definitions of steps, untouched: steps/%s, steps/%s" % (before["pair"]["key"], before["versus"]["key"]), said)
        state = json.loads(self.where.state.read_text())
        self.assertEqual(state["steps"][before["pair"]["key"]]["state"], "done")
        # The old queue again finds its finished steps again: nothing runs.
        code, said = self.call(steps=EVERY_KIND)
        self.assertEqual((code, len(self.started())), (0, 6))

    def test_only_one_session_works_in_a_folder(self):
        self.where.folder.mkdir(parents=True)
        with file_lock(self.where.lock, blocking=False):
            code, said = self.call(steps=EVERY_KIND)
        self.assertEqual((code, self.started()), (2, []))
        self.assertIn("A session is already running in", said)
        self.assertIn("python3 scripts/server_session.py status", said)
        # A session that the state names and that is alive is found before any check is made.
        with mock.patch.object(session, "session_running", lambda state: 4242), mock.patch.object(session, "look", side_effect=AssertionError):
            code, said = self.call()
        self.assertEqual((code, self.started()), (2, []))
        self.assertIn("A session is already running in", said)

    def test_a_check_that_says_stop_keeps_the_session_from_starting_and_changes_nothing(self):
        self.facts.update(competing=True, tmux=False, python=["the benchmark tools (EvalScope) need Python 3.11 to 3.13 to be installed, and there is none"])
        code, said = self.call(steps=EVERY_KIND)
        self.assertEqual((code, self.started(), self.where.folder.exists()), (2, [], False))
        self.assertIn("Not started: deal with the checks marked STOP and type the command again. Nothing was changed.", said)
        for line in ("STOP  Another model server or benchmark is running", "STOP  The benchmark tools (EvalScope) need Python 3.11 to 3.13", "note  This is not inside tmux"):
            self.assertIn(line, said)  # all of it at once
        code, said = self.call("run", "--anyway")
        self.assertEqual((code, len(self.started())), (0, 4))

    def test_a_queue_that_is_refused_runs_nothing_and_says_what_to_paste_back(self):
        code, said = self.call(steps=[EVERY_KIND[0], step("x", "shell", command="id")])
        self.assertEqual((code, self.started(), self.where.folder.exists()), (2, [], False))
        self.assertIn("The queue file cannot be used, so nothing was run:\n  step x: unknown kind \"shell\"", said)
        self.assertIn("Paste these lines back.", said)
        for command in ("plan", "status", "summary"):
            self.assertEqual(self.call(command)[0], 2)

    def test_status_says_what_is_done_running_failed_and_left_while_a_session_runs(self):
        code, said = self.call("status", steps=EVERY_KIND)
        self.assertEqual(code, 0)
        self.assertIn("not started yet", said.splitlines()[0])
        self.mark("slow-pair")
        self.mark("refuse-speed")
        begun, seen = self.root / "started-pair", {}

        def look_in():
            while not begun.exists():
                time.sleep(0.02)
            lines = []  # the test is itself the session's process, so it says what another terminal would be told
            with mock.patch.object(session, "session_running", lambda state: 4242), mock.patch.object(session, "say", lambda text="": lines.append(text)):
                session.status(argparse.Namespace(queue=str(self.root / "queue.json"), folder=str(self.where.folder)))
            seen["status"] = "\n".join(lines)
            os.kill(os.getpid(), signal.SIGTERM)  # `kill` stops it as Ctrl-C does

        other = threading.Thread(target=look_in)
        other.start()
        code, _ = self.call()
        other.join()
        self.assertEqual(code, 3)
        lines = seen["status"].splitlines()
        self.assertIn("running, process 4242", lines[0])
        self.assertRegex(lines[1], r"^  done     quick +index +\d+ s")
        self.assertRegex(lines[2], r"^  running  pair +index-batch +\d+ s so far")
        self.assertIn("stand-in for batch: pair", lines[3])  # the last line of its log
        self.assertIn("Follow it: tail -f ", lines[4])
        self.assertRegex(lines[5], r"^  waits    versus +compare +after pair")
        self.mark("slow-pair", False)
        self.call()
        said = self.call("status")[1]
        self.assertRegex(said, r"FAILED   speed +speed-grid +\d+ s +the same command tries it again")
        self.assertIn("The text to paste back: ", said)

    def test_plan_prints_what_would_run_with_each_scripts_own_plan_and_changes_nothing(self):
        code, said = self.call("plan", steps=EVERY_KIND)
        self.assertEqual((code, self.started(), self.where.folder.exists()), (0, [], False))
        self.assertIn("Session   made-up: A made-up session.", said)
        self.assertIn("1. quick · index · runs\n   $ ", said)
        self.assertIn("2. pair · index-batch · runs after quick", said)
        self.assertIn("3. versus · compare · runs after pair\n   $ python3 scripts/capability_index.py compare <the runs of pair> ...\n   Reads finished runs and asks no model: seconds.", said)
        self.assertIn("5. ladder · setup-effects · runs after get-q8", said)
        for name in ("spark-x2.6-4b", "minicpm5-15b-a2.5b"):  # the batch's models, each with the index run's own plan; and the grid's
            self.assertIn("     | a made-up plan for %s" % name, said)
        self.assertEqual(said.count("What its script plans:"), 4)
        self.assertRegex(said, r"Downloads and disk \(rough\)\n  Model\.gguf +2\.6 GB   to fetch")
        self.assertIn("ok    Disk: about 24.0 GB needed, 400.0 GB free in", said)
        self.assertIn("Nothing was changed. To start: python3 scripts/server_session.py", said)
        # After a session, the plan says what is left.
        self.mark("refuse-speed")
        self.call()
        code, said = self.call("plan")
        self.assertIn("1. quick · index · done earlier, not run again", said)
        self.assertIn("6. speed · speed-grid · failed before, runs again", said)
        self.assertEqual(said.count("What its script plans:"), 1)


class CheckTests(made_index.WithTheEarlierDefinition, unittest.TestCase):
    def found(self, steps=EVERY_KIND, **facts):
        with tempfile.TemporaryDirectory() as temporary:
            queue = session.load_queue(queue_file(temporary, steps))
            facts = {**GOOD, "wants": {one["id"]: session.asks(one, index) for one in queue["steps"]}, **facts}
            return session.checks(queue, session.Where("/data/session"), facts)

    def lines(self, level, **facts):
        return [(text, fix) for kind, text, fix in self.found(**facts) if kind == level]

    def test_a_machine_that_is_ready_gets_no_stop_and_no_note(self):
        found = self.found()
        self.assertEqual({kind for kind, _, _ in found}, {"ok"})
        self.assertEqual([text for _, text, _ in found], [
            "Cards: 2 x NVIDIA GeForce RTX 4090 (24 GB), driver 570.86.16.", "A Python for the benchmark tools is here, or the tools are installed already.",
            "Docker is running.", "Disk: about 24.0 GB needed, 400.0 GB free in /data/session.", "No other model server or benchmark is running.",
            "Inside tmux: the session goes on when the connection drops."])

    def test_every_problem_is_said_with_its_fix(self):
        python = "the benchmark tools (Inspect) need Python 3.11 to 3.13 to be installed, and the Python that runs this command is 3.10 and there is no python3.11, " \
                 "python3.12 or python3.13 on the PATH. Any Python 3.11 to 3.13 will do, and it need not be the system's python3. Install one and run this again, " \
                 "or give the path of one that is there: --python /path/to/python3.13"
        second = EVERY_KIND + [step("second", "index", model="lfm3-1.7b", cards="1")]
        stops = {text: fix for kind, text, fix in self.found(second, python=[python], competing=True, free=(10e9, 1), left_running=[("pair", 4242)],
                                                             unknown=["step a: nobody-7b is not a listed model"], gpus=[{**GOOD["gpus"][0], "driver_version": "515.65.01"}]) if kind == "stop"}
        self.assertEqual(len(stops), 7)
        self.assertEqual(stops[python[0].upper() + python[1:] + "."], "As it says. This command takes the same --python and hands it to every step.")
        self.assertIn("Stop it first.", stops["Another model server or benchmark is running on this machine. Every step would wait 30 minutes for it and then give up."])
        self.assertIn("--folder", stops["Disk: about 24.0 GB are needed in /data/session and 10.0 GB are free."])
        # With one card the batch runs its models one after the other. A step that names a card that is not there cannot run.
        self.assertEqual([text for text, _ in self.lines("stop", gpus=GOOD["gpus"][:1])], [])
        self.assertIn("kill -INT 4242", stops["Step pair of an earlier call is still running as process 4242: the session around it ended and it did not."])
        self.assertIn("whoever wrote it", stops["step a: nobody-7b is not a listed model"])
        self.assertIn("Install a newer driver", stops["The NVIDIA driver is 515.65.01, and the pinned server needs R525 or newer."])
        self.assertIn("If a card is really gone", stops["The queue uses card 1, and nvidia-smi lists only 0."])
        # The tools on another disk than the session are checked there.
        self.assertEqual([text for text, _ in self.lines("stop", free_tools=(1e9, 2))], ["Disk: the benchmark tools need about 4.0 GB in /cache and 1.0 GB are free there."])
        self.assertEqual(self.lines("stop", free=(21e9, 1), free_tools=(5e9, 2)), [])
        # No card at all, and a machine that is not the server.
        self.assertIn("nvidia-smi lists no card, so every step would run on the processor.", [text for text, _ in self.lines("stop", kind="cpu", gpus=[])])
        self.assertIn("this command runs on Linux x86_64 and on Apple Silicon Macs", [text for text, _ in self.lines("stop", kind=None, kind_problem="this command runs on Linux x86_64 and on Apple Silicon Macs", gpus=[])])

    def test_what_does_not_stop_a_session_is_a_note_with_what_it_costs(self):
        notes = dict(self.lines("note", docker=False, tmux=False, competing=None, customer=["quick: this machine has 8 GB of memory"],
                                gpus=[{**gpu, "driver_version": "535.183.01", "memory.free": "9000" if gpu["index"] == "0" else "24100"} for gpu in GOOD["gpus"]]))
        self.assertEqual(len(notes), 6)
        self.assertIn("docker info", notes["Docker is not running. SciCode is left out of step quick, step pair, coding is not measured there, and the index is an estimate without it."])
        self.assertIn("tmux new -s infergrade", notes["This is not inside tmux. If this terminal closes or the connection drops, the running step is stopped. Nothing is lost, "
                                                      "but nothing runs until the command is typed again."])
        self.assertIn("The NVIDIA driver is 535.183.01. It works; R570 or newer is recommended.", notes)
        self.assertIn("Card 0 already has memory in use by another program. A model may not fit, and times are no evidence.", notes)
        self.assertIn("tau2 retail is left out and tool use is not measured in step quick: this machine has 8 GB of memory.", notes)
        self.assertEqual(self.lines("stop", docker=False, tmux=False, competing=None), [])
        # A component that needs Docker and was asked for by name is refused by its script, so that stops the session.
        named = [step("a", "index", model="lfm3-1.7b", components=["scicode", "ifbench"]), step("b", "index", model="lfm3-1.7b", components=["ifbench"]),
                 step("c", "index", model="lfm3-1.7b", terminal_bench="sample_12")]
        self.assertEqual([text for kind, text, _ in self.found(named, docker=False) if kind == "stop"],
                         ["Docker is not running, and SciCode and Terminal-Bench are asked for by name in step a, step c. The script refuses that without Docker."])

    def test_a_step_is_asked_what_it_needs_from_the_machine(self):
        with tempfile.TemporaryDirectory() as temporary:
            steps = {one["id"]: one for one in session.load_queue(queue_file(temporary, EVERY_KIND + [
                step("both", "index", model="ornith-1.5-35b-a3b", components=["ifbench"]), step("shared", "index", model="lfm3-1.7b", cards="1", share_machine=True),
                step("three", "index-batch", models=["lfm3-1.7b", "ornith-1.5-35b-a3b", "spark-x2.6-4b"])]))["steps"]}
        wants = {name: session.asks(one, index) for name, one in steps.items()}
        self.assertEqual((wants["quick"]["harnesses"], wants["quick"]["docker"], wants["quick"]["cards"], wants["quick"]["customer"]),
                         ({"evalscope", "inspect"}, ("left out", ["SciCode"]), ["0"], True))
        self.assertEqual((wants["both"]["cards"], wants["both"]["docker"], wants["both"]["customer"], wants["pair"]["cards"]), (["0", "1"], None, False, ["0"]))
        self.assertEqual((wants["speed"]["harnesses"], wants["ladder"]["harnesses"], wants["versus"]["harnesses"]), ({"aiperf", "evalscope"}, {"evalscope", "inspect"}, set()))
        # Two runs that share the machine each keep their tools in a folder of their own, as the index run does.
        cache = lane.default_cache()
        shared = [cache.with_name(cache.name + "-cards-%s" % card) for card in "01"]
        self.assertEqual(session.tool_folders(steps["quick"], index, ["0", "1"]), [cache])
        self.assertEqual(session.tool_folders(steps["pair"], index, ["0", "1"]), shared)
        self.assertEqual(session.tool_folders(steps["pair"], index, ["0"]), [cache])
        self.assertEqual(session.tool_folders(steps["three"], index, ["0", "1"]), shared + [cache])  # the model that needs both cards runs alone
        self.assertEqual(session.tool_folders(steps["shared"], index, ["0", "1"]), shared[1:])
        self.assertEqual((session.tool_folders(steps["versus"], index, ["0", "1"]), session.tool_folders(steps["get-q8"], index, ["0", "1"])), ([], []))

    def test_the_downloads_are_counted_once_for_the_whole_session(self):
        with tempfile.TemporaryDirectory() as temporary:
            queue, where = session.load_queue(queue_file(temporary, EVERY_KIND)), session.Where(Path(temporary) / "s")
            with mock.patch.object(lane, "default_cache", lambda: Path(temporary) / "no-tools-yet"):
                found = session.needed(queue, where, "cuda", ["0", "1"], True)
                small, large = index.MODELS["spark-x2.6-4b"], index.MODELS["minicpm5-15b-a2.5b"]
                server = index.runtime_pin("cuda")["size_bytes"]
                self.assertEqual([line[:2] for line in found["lines"][:5]], [(small["file"], small["bytes"]), (large["file"], large["bytes"]), ("Model-Q8_0.gguf", 4000),
                                                                             ("Model-Q4_K_M.gguf", 2000), ("the pinned llama-server", server)])
                self.assertEqual((found["lines"][5][0], round(found["lines"][5][1] / 1e9, 6), found["lines"][5][2]), (
                    "benchmark tools", 7.2, "to install: 3 tool folders of about 2.4 GB with MRCR's conversations and SciCode's test data. Runs that share the machine each keep their own"))
                self.assertEqual(found["session_bytes"], small["bytes"] + large["bytes"] + 6000 + 2 * server + 6e9)  # the model that is also the customer counts once
                # A file that is there with the right size is not fetched again.
                where.files.mkdir(parents=True)
                (where.files / "Model-Q8_0.gguf").write_bytes(b"x" * 4000)
                again = session.needed(queue, where, "cuda", ["0", "1"], False)
                self.assertEqual((again["lines"][2], again["session_bytes"]), (("Model-Q8_0.gguf", 4000, "already here"), found["session_bytes"] - 4000))
                self.assertIn("3 tool folders of about 1.4 GB.", again["lines"][5][2])  # without Docker there is no SciCode to prepare

    def test_the_checks_look_at_this_machine_without_changing_it(self):
        with tempfile.TemporaryDirectory() as temporary:
            queue, where = session.load_queue(queue_file(temporary, EVERY_KIND[:1])), session.Where(Path(temporary) / "s")
            state = {"steps": {"gone": {"state": "running", "pid": 2 ** 22 + 9}, "here": {"id": "pair", "state": "running", "pid": 77}}}
            with mock.patch.object(index, "accelerator", lambda: "cuda"), mock.patch.object(index.packet, "inventory", lambda kind: {"gpus": GOOD["gpus"], "os": "Ubuntu", "docker": False}), \
                    mock.patch.object(lane, "competing_benchmark", lambda: True), mock.patch.object(index, "customer_problem", lambda kind, model, shared=False: "too little memory"), \
                    mock.patch.object(index, "harness_python_problem", lambda harnesses, requested, cache: "no Python for %s with %s" % (", ".join(sorted(harnesses)), requested)), \
                    mock.patch.object(session, "command_of", lambda pid: "python3 /x/scripts/capability_index_batch.py --models a" if pid == 77 else ""), \
                    mock.patch.dict(os.environ, {"TMUX": "/tmp/tmux-1000/default,1,0"}):
                facts = session.look(queue, where, state, "/opt/python3.12")
            self.assertEqual((facts["kind"], facts["docker"], facts["competing"], facts["tmux"], facts["left_running"]), ("cuda", False, True, True, [("pair", 77)]))
            # While a session is at work in the folder, its own step and its own model server are not problems of the machine.
            with mock.patch.object(session, "session_running", lambda state: 4242), mock.patch.object(lane, "competing_benchmark", lambda: True), \
                    mock.patch.object(session, "command_of", lambda pid: "python3 /x/scripts/capability_index_batch.py --models a"):
                during = session.look(queue, where, state)
            self.assertEqual((during["competing"], during["left_running"]), (False, []))
            self.assertIn(("note", "A session is at work in this folder now (process 4242), so its own model server is not counted as another one.", ""),
                          session.checks(queue, where, during))
            self.assertEqual((facts["python"], facts["customer"]), ([
                "--python /opt/python3.12 is not a Python that runs. Give the path of a Python 3.11 to 3.13, or leave --python out",
                "no Python for evalscope, inspect with /opt/python3.12"], ["quick: too little memory"]))
            self.assertEqual(session.machine_line(facts), "2 x NVIDIA GeForce RTX 4090 (24 GB), driver 570.86.16 · Ubuntu · Docker no")
            self.assertFalse(where.folder.exists())
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertTrue(session.print_checks(session.checks(queue, where, facts)))
            self.assertLess(out.getvalue().index("STOP"), out.getvalue().index("note"))  # what stops the session comes first


class SummaryTests(Session):
    """The text to paste back, from reports that the scripts' own writers made of made-up runs."""

    def test_an_index_run_shows_its_headline_and_its_component_table_as_the_script_printed_them(self):
        steps = self.recorded(EVERY_KIND, quick="done")
        folder = self.index_run(self.where.step(steps["quick"]), "spark-x2.6-4b-q4_k_m", {"ifbench": 15, "mmlu_pro": 21, "bbeh_mini": 12})
        code, said = self.call("summary")
        self.assertEqual(code, 0)
        report = (folder / "index-report.txt").read_text().splitlines()
        lines = said.splitlines()
        self.assertEqual(lines[0], "======== InferGrade server session: paste from here ========")
        self.assertRegex(lines[1], r"^Session   made-up · queue [0-9a-f]{10} at commit abc1234 · written \d{4}-\d\d-\d\d \d\d:\d\d UTC$")
        self.assertEqual(lines[2:4], ["Machine   2 x NVIDIA GeForce RTX 4090 (24 GB), driver 570.86.16 · Ubuntu 22.04.5 LTS · Docker yes", "Steps     1 done · 5 not run · 38 min of step time"])
        self.assertEqual(lines[6], "[1/6] quick · index · done · 38 min")
        block = lines[7:lines.index("[2/6] pair · index-batch · not run yet") - 1]
        self.assertIn("[3/6] versus · compare · not run yet: after pair", lines)
        # The model, the setup, the whole INDEX block and the whole table, each line as it stands in the report.
        start, table = next(n for n, line in enumerate(report) if line.startswith("INDEX")), next(n for n, line in enumerate(report) if line.startswith("component "))
        wanted = [report[2], report[4], *report[start:report.index("", start)], *report[table:report.index("", table)]]
        self.assertEqual(block[:len(wanted)], ["    " + line for line in wanted])
        self.assertTrue(block[0].startswith("    Model     spark-x2.6-4b-q4_k_m"))
        self.assertTrue(any(line.split()[:3] == ["IFBench", "ifbench-30-v1", "50.0%"] for line in block))
        self.assertTrue(block[-2].startswith("    At the speed and reply lengths seen here, the components of this run would need about: quick "))  # what decides the next tier
        self.assertEqual(block[-1], "    3 lines under \"Read before using a score\" are in the full report. Full report: steps/%s/index-report.txt" % steps["quick"]["key"])
        self.assertLessEqual(len(block), session.MOST_LINES)
        self.assertNotIn("Read this as a candidate", said)  # the report's standing text stays in the report
        self.assertNotIn(str(Path.home()), said.replace(str(self.root), ""))
        self.assertEqual(said.splitlines()[-2], "======== end. The bundle with every report: %s ========" % session.tilde(self.where.bundle()))
        self.assertRegex(said.splitlines()[-1], r"^Bundle    .*session-bundle.tar.gz \(\d+(\.\d)? [KM]B\)$")
        self.assertEqual(self.where.summary.read_text(), "\n".join(lines[:-1]) + "\n")  # kept as a file, without the bundle's size

    def test_a_batch_shows_each_model_and_a_comparison_its_verdict_lines(self):
        steps = self.recorded(EVERY_KIND, quick="done", pair="done", versus="done")
        runs = [self.index_run(self.where.step(steps["pair"]) / name, name[:-9], passed, "quick") for name, passed in (
            ("minicpm5-15b-a2.5b-q4_k_m-standard", {"ifbench": 27, "mmlu_pro": 24}), ("spark-x2.6-4b-q4_k_m-standard", {"ifbench": 12, "mmlu_pro": 13}))]
        versus = self.where.step(steps["versus"])
        versus.mkdir(parents=True)
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(index.main(["compare", *map(str, runs), "--json", str(versus / "compare.json"), "--html", str(versus / "compare.html")]), 0)
        (versus / "compare.txt").write_text(out.getvalue())
        said = self.call("summary")[1]
        block = said[said.index("[2/6] pair · index-batch · done · 38 min"):said.index("[3/6]")].splitlines()
        self.assertEqual([line.split()[1] for line in block if line.startswith("    Model ")], ["minicpm5-15b-a2.5b-q4_k_m", "spark-x2.6-4b-q4_k_m"])
        self.assertEqual(sum(line.startswith("    INDEX ") for line in block), 2)
        self.assertEqual(block[block.index(next(line for line in block if "Full report" in line)) + 1], "")  # an empty line between the two models
        self.assertEqual([line for line in block if "Full report" in line][0].split("Full report: ")[1], "steps/%s/minicpm5-15b-a2.5b-q4_k_m-standard/index-report.txt" % steps["pair"]["key"])
        verdict = next(line for line in out.getvalue().splitlines() if "  vs  " in line)
        self.assertIn("is higher", verdict)
        block = said[said.index("[3/6] versus · compare · done"):said.index("[4/6]")].splitlines()
        self.assertEqual(block[1:], ["    " + verdict.strip(), "    Full comparison: steps/%s/compare.txt and compare.html beside it" % steps["versus"]["key"], ""])
        # A comparison that wrote no differences says in its own words why.
        (versus / "compare.json").unlink()
        (versus / "compare.txt").write_text("model  index\n\n%s\n" % index.NO_SHARED)
        self.assertIn("    These runs share no counted component, so their indexes cannot be set side by side.", self.call("summary")[1])

    def test_setup_effects_show_one_result_line_for_each_variant(self):
        steps = self.recorded(EVERY_KIND, ladder="done", **{"get-q8": "done"})
        folder = self.where.step(steps["ladder"])
        for tag, label, sha, wrong in (("q8", "m-q8_0", "a" * 64, range(80)), ("q4", "m-q4_k_m", "b" * 64, range(40, 140)), ("q2", "m-q2_k", "c" * 64, range(150))):
            made_effects.finished(folder / "runs" / tag / effects.PANELS[0], effects.PANELS[0], label, sha, wrong)
        effects.write_report(folder, effects.build_report([folder / "runs/q8"], [[folder / "runs/q4"], [folder / "runs/q2"]]))
        report = (folder / "effects-report.txt").read_text()
        said = self.call("summary")[1]
        block = said[said.index("[5/6] ladder · setup-effects · done"):said.index("[6/6]")].splitlines()
        self.assertEqual(block[1], "    Reference   m-q8_0, tolerated loss 3 points")
        results = [line.strip().replace("RESULT   ", "") for line in report.splitlines() if "RESULT" in line]
        self.assertEqual(len(results), 2)
        self.assertEqual(block[2:4], ["    m-q4_k_m: " + results[0], "    m-q2_k: " + results[1]])
        self.assertIn("loses", block[3])
        self.assertEqual(block[4], "    Full report: steps/%s/effects-report.txt" % steps["ladder"]["key"])

    def test_a_speed_grid_shows_its_table_and_what_makes_it_no_evidence(self):
        steps = self.recorded(EVERY_KIND, speed="failed")
        folder = self.where.step(steps["speed"])
        folder.mkdir(parents=True)
        fits = {"verdict": "fits", "low_bytes": 4 * 2**30, "high_bytes": 5 * 2**30}
        cells = [{"cell": "c8192-p1", "context": 8192, "parallel": 1, "fit": True, "predicted": fits, "state": "measured",
                  "figures": {"first_token_ms": {"p50": 410.0, "p95": 900.0}, "tokens_per_second_one": 151.2, "tokens_per_second_total": 140.9, "reading": None, "answered": 30, "scheduled": 30}},
                 {"cell": "c32768-p4", "context": 32768, "parallel": 4, "fit": False, "predicted": {**fits, "verdict": "may_fit"}, "state": "did_not_fit", "figures": None}]
        summary = {"version": grid.VERSION, "not_evidence": ["another program used card 0 while this ran"], "estimate": {"status": "estimated"}, "cells": cells,
                   "notes": [{"cells": "32,768 x 4", "note": "did not fit: cudaMalloc failed: out of memory"}],
                   "setup": {"model": {"label": "spark-x2.6-4b-q4_k_m", "sha256": "2" * 64, "bytes": 2600225280, "trained_context": 131072}, "gpu_layers": 99, "accelerator": "cuda",
                             "cards": "0", "runtime": "llama-cpp-b13368-linux-x86_64-cuda", "reply_tokens": 256, "quick": True, "memory_budget_is": "the memory of card 0",
                             "memory_budget_bytes": 24 * 2**30, "commit": "abc", "machine": {"gpus": [{"name": "NVIDIA GeForce RTX 4090"}], "system": "Linux"}}}
        (folder / "speed-grid-report.txt").write_text(grid.text_report(summary))
        (self.where.logs).mkdir()
        self.where.log(steps["speed"]).write_text("== 2026-01-01, try 1: python3 scripts/speed_grid.py run\n" + "".join("line %d\n" % number for number in range(40)))
        report = (folder / "speed-grid-report.txt").read_text().splitlines()
        said = self.call("summary")[1]
        block = [line[4:] for line in said[said.index("[6/6] speed · speed-grid · FAILED (exit 2) · 38 min: the same command tries it again"):said.index("======== end")].splitlines()[1:]]
        table = next(n for n, line in enumerate(report) if line.lstrip().startswith("context"))
        self.assertEqual(block[:2], [report[2], report[3]])
        self.assertEqual(block[2:4], ["NOT SPEED EVIDENCE for this machine. The path worked; the times say little:", "  - another program used card 0 while this ran"])
        self.assertEqual(block[4:7], report[table:table + 3])
        self.assertIn("8,192        1   yes", block[5])
        self.assertEqual(block[7:10], ["Cells without a number, and what to know about the others:", "  32,768 x 4: did not fit: cudaMalloc failed: out of memory",
                                       "Full report: steps/%s/speed-grid-report.txt" % steps["speed"]["key"]])
        # It failed, so the end of its log follows, without the line that names the command.
        self.assertEqual(block[10:19], ["The end of logs/%s.log:" % steps["speed"]["key"]] + ["  | line %d" % number for number in range(32, 40)])

    def test_a_step_without_a_report_shows_the_end_of_its_log_and_never_more_than_a_few_dozen_lines(self):
        steps = self.recorded(EVERY_KIND, quick="done", pair="stopped", speed="failed")
        self.where.logs.mkdir()
        self.where.log(steps["speed"]).write_text("".join("line %d\n" % number for number in range(500)))
        pair = self.where.step(steps["pair"])
        pair.mkdir(parents=True)
        self.where.log(steps["pair"]).write_text("started two models\n")
        for name in ("a-standard", "b-standard"):
            (pair / (name + ".log")).write_text("".join("%s %d\n" % (name, number) for number in range(30)))
        said = self.call("summary")[1]
        self.assertIn("[1/6] quick · index · done · 38 min\n\n", said)  # a step that left no report has nothing to show
        speed = said[said.index("[6/6]"):said.index("======== end")].splitlines()
        self.assertEqual(speed[1:], ["    The end of logs/%s.log:" % steps["speed"]["key"]] + ["      | line %d" % number for number in range(486, 500)] + [""])
        pair_lines = said[said.index("[2/6] pair · index-batch · stopped · 38 min so far: the same command continues it"):said.index("[3/6]")].splitlines()
        self.assertEqual(len(pair_lines), 1 + 2 + 2 * 7 + 1)  # its own log, then the log of each model
        self.assertIn("      | b-standard 29", pair_lines)
        self.assertIn("[3/6] versus · compare · not run yet: after pair", said)
        with mock.patch.object(session, "MOST_LINES", 10):
            said = self.call("summary")[1]
        speed = said[said.index("[6/6]"):said.index("======== end")].splitlines()
        self.assertEqual((len(speed), speed[-2]), (12, "    ... 6 more lines, in the reports under steps/%s" % steps["speed"]["key"]))

    def test_summary_without_a_session_says_how_to_start_one(self):
        code, said = self.call("summary", steps=EVERY_KIND)
        self.assertEqual(code, 2)
        self.assertIn("No session has run in", said)


class BundleTests(Session):
    def names(self, private=False):
        with tarfile.open(self.where.bundle(private)) as bundle:
            return sorted(member.name for member in bundle.getmembers())

    def test_the_bundle_holds_every_report_and_no_model_server_tool_folder_or_private_log(self):
        code, said = self.call(steps=EVERY_KIND)
        self.assertEqual(code, 0)
        steps = {one["id"]: one for one in self.queue()["steps"]}
        quick = self.index_run(self.where.step(steps["quick"]) / "made", "spark-x2.6-4b-q4_k_m", {"ifbench": 15, "mmlu_pro": 21})
        for path in quick.iterdir():  # a real run's files, in the step's own folder
            path.rename(quick.parent / path.name)
        quick.rmdir()
        ladder, speed = self.where.step(steps["ladder"]), self.where.step(steps["speed"])
        for path, text in ((ladder / "runs/m-q8_0/ifbench-100-v1/report.json", "{}"), (ladder / "runs/m-q8_0/ifbench-100-v1/rescore.json", "{}"),
                           (ladder / "runs/m-q8_0/ifbench-100-v1/private/items.jsonl", "replies"), (ladder / "effects-run.json", "{}"), (ladder / "effects-report.html", "<p>"),
                           (speed / "cells/c8192-p1/report.json", "{}"), (speed / "cells/c8192-p1/private/server.log", "log"), (speed / "speed-grid-run.json", "{}"),
                           (speed / "cells/c8192-p1/harness.log", "another program's words"), (speed / "stray-model.gguf", "GGUF"), (speed / "llama-server", "ELF"),
                           (speed / "env/bin/python", "ELF"), (speed / "notes.txt", "not a report"),
                           # Whatever a file in a private folder or in a files folder is called, it stays.
                           (speed / "cells/c8192-p1/private/report.json", "{}"), (speed / "private/speed-grid-report.txt", "x"), (speed / "files/report.json", "{}")):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        (speed / "report.json").symlink_to(self.where.files / "Model-Q8_0.gguf")  # a link is never followed
        said = self.call("summary")[1]
        self.assertRegex(said, r"Bundle    .*/session/session-bundle\.tar\.gz \(\d+(\.\d)? [KM]B\)\n$")
        names = self.names()
        top = "session-made-up/"
        self.assertTrue(all(name.startswith(top) for name in names))
        inside = {name[len(top):] for name in names}
        key = {name: "steps/%s/" % one["key"] for name, one in steps.items()}
        for name in ("queue.json", "state.json", "summary.txt", "SHA256SUMS",
                     key["quick"] + "index-report.json", key["quick"] + "index-report.txt", key["quick"] + "index-report.html", key["quick"] + "index-run.json",
                     key["quick"] + "runs/ifbench/report.json", key["quick"] + "runs/ifbench/rescore.json", key["quick"] + "runs/mmlu_pro/report.json",
                     key["pair"] + "spark-x2.6-4b-standard/index-report.txt", key["pair"] + "spark-x2.6-4b-standard.log",
                     key["versus"] + "compare.json", key["versus"] + "compare.html", key["versus"] + "compare.txt",
                     key["ladder"] + "effects-report.json", key["ladder"] + "effects-report.html", key["ladder"] + "effects-run.json",
                     key["ladder"] + "runs/m-q8_0/ifbench-100-v1/report.json", key["ladder"] + "runs/m-q8_0/ifbench-100-v1/rescore.json",
                     key["speed"] + "speed-grid-report.txt", key["speed"] + "speed-grid-run.json", key["speed"] + "cells/c8192-p1/report.json",
                     *("logs/%s.log" % one["key"] for one in steps.values())):
            self.assertIn(name, inside)
        for name in inside:
            self.assertNotIn("private", name)
            self.assertFalse(name.endswith((".gguf", "llama-server", "python", "notes.txt", "harness.log")) or name.startswith("files/") or "/files/" in name, name)
        self.assertEqual(len(inside), 35)  # the 30 above and five more of their kinds: the batch's other run, and each run's saved setup
        self.assertNotIn(key["speed"] + "report.json", inside)
        self.assertTrue((self.where.files / "Model-Q8_0.gguf").is_file())  # the model files are there, and stay there
        with tarfile.open(self.where.bundle()) as bundle:
            self.assertTrue(all(member.isfile() for member in bundle.getmembers()))
            sums = dict(reversed(line.split("  ")) for line in bundle.extractfile(top + "SHA256SUMS").read().decode().splitlines())
            self.assertEqual(set(sums), inside - {"SHA256SUMS"})
            self.assertEqual(json.loads(bundle.extractfile(top + "queue.json").read())["session"], "made-up")
            self.assertEqual(sums["summary.txt"], hashlib.sha256(self.where.summary.read_bytes()).hexdigest())
        # The reports in the bundle are enough to make the report again elsewhere: the index run reads nothing else.
        with tempfile.TemporaryDirectory() as elsewhere, tarfile.open(self.where.bundle()) as bundle:
            bundle.extractall(elsewhere, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(index.main(["report", "--output", str(Path(elsewhere) / top / key["quick"])]), 0)
            self.assertIn("INDEX", out.getvalue())

    def test_the_private_logs_come_only_when_asked_for_and_models_never(self):
        self.call(steps=EVERY_KIND)
        speed = self.where.step(next(one for one in self.queue()["steps"] if one["id"] == "speed"))
        for path, text in ((speed / "cells/c1/private/server.log", "log"), (speed / "cells/c1/private/replies/items.jsonl", "replies"), (speed / "cells/c1/private/model.gguf", "GGUF")):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        said = self.call("summary", "--with-private")[1]
        self.assertIn("session-bundle-with-private.tar.gz", said)
        self.assertIn("with the private logs: questions and replies are in it", said)
        names = self.names(private=True)
        self.assertTrue(any(name.endswith("cells/c1/private/server.log") for name in names) and any(name.endswith("private/replies/items.jsonl") for name in names))
        self.assertFalse(any(name.endswith(".gguf") for name in names))
        self.assertFalse(any("private" in name for name in self.names()))  # the plain bundle of the same session
        # A file that is too large for a bundle is named, not taken.
        (speed / "speed-grid-report.html").write_text("x" * 5000)
        with mock.patch.object(session, "MOST_BYTES", 4000):
            said = self.call("summary")[1]
        self.assertIn("Left out for their size: steps/%s/speed-grid-report.html" % speed.name, said)
        self.assertFalse(any(name.endswith("speed-grid-report.html") for name in self.names()))


class FetchTests(unittest.TestCase):
    def fetch(self, **change):
        words = {"--url": Q8["url"], "--sha256": Q8["sha256"], "--bytes": "4000", "--to": "/session/files/Model-Q8_0.gguf", **change}
        out = io.StringIO()
        with redirect_stdout(out), mock.patch.object(index, "fetch") as fetched:
            code = session.main(["fetch-file", *(word for pair in words.items() for word in pair)])
        return code, out.getvalue(), fetched

    def test_a_file_is_fetched_by_the_index_runs_own_checked_download(self):
        code, said, fetched = self.fetch()
        self.assertEqual(code, 0)
        self.assertEqual(fetched.call_args[0][:4], (Q8["url"], Path("/session/files/Model-Q8_0.gguf").resolve(), "a" * 64, 4000))
        self.assertIn("Model-Q8_0.gguf is here and is the file its sha256 names", said)
        with mock.patch.object(index, "fetch", side_effect=index.IndexError_("Model-Q8_0.gguf is not the pinned file; it was removed, run the command again")):
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(session.main(["fetch-file", "--url", Q8["url"], "--sha256", "a" * 64, "--bytes", "4000", "--to", "/s/Model-Q8_0.gguf"]), 2)
            self.assertIn("fetch: Model-Q8_0.gguf is not the pinned file", out.getvalue())
        with mock.patch.object(index, "fetch", side_effect=KeyboardInterrupt):
            with redirect_stdout(io.StringIO()):
                self.assertEqual(session.main(["fetch-file", "--url", Q8["url"], "--sha256", "a" * 64, "--bytes", "4000", "--to", "/s/Model-Q8_0.gguf"]), 3)

    def test_it_fetches_nothing_from_elsewhere_and_writes_nothing_but_a_model_file(self):
        for change in ({"--url": "https://example.com/Model-Q8_0.gguf"}, {"--url": "http://huggingface.co/a/Model-Q8_0.gguf"}, {"--sha256": "abc"},
                       {"--to": "/session/files/authorized_keys"}, {"--bytes": "0"}):
            code, said, fetched = self.fetch(**change)
            self.assertEqual((code, fetched.called), (2, False), change)
            self.assertIn("fetch: this takes", said)


class CommandTests(unittest.TestCase):
    def test_the_command_without_a_word_is_run(self):
        seen = []
        with mock.patch.object(session, "run", lambda args: seen.append(args) or 0), mock.patch.object(session, "plan", lambda args: seen.append(args) or 0):
            self.assertEqual((session.main([]), session.main(["--python", "/opt/python3.12"]), session.main(["plan"])), (0, 0, 0))
        self.assertEqual([args.command for args in seen], ["run", "run", "plan"])
        self.assertEqual((seen[0].queue, seen[0].folder, seen[1].python), (str(ROOT / "runtime/server_session/queue.json"), "~/infergrade-4090/session", "/opt/python3.12"))
        self.assertIsInstance(seen[0], argparse.Namespace)

    def test_times_and_sizes_are_written_for_a_reader(self):
        self.assertEqual([session.lasted(seconds) for seconds in (None, 42, 2280, 14760)], ["-", "42 s", "38 min", "4.1 h"])
        self.assertEqual([session.size_words(count) for count in (300, 212_000, 2_600_225_280)], ["1 KB", "0.2 MB", "2.6 GB"])
        self.assertEqual(session.tilde(Path.home() / "infergrade-4090/session"), "~/infergrade-4090/session")


class CandidateFiveChecks(made_index.WithCandidateFive, unittest.TestCase):
    """What the checks say of the index of candidate.5: a quick tier of four, programs that need a sandbox, and SciCode that is only shown.

    Each class that makes index runs names the definition it means, which is never edited (see test_capability_index.py).
    """

    def wants(self, **args):
        return session.asks(step("s", "index", model="spark-x2.6-4b", **args), index)

    def found(self, steps, **facts):
        with tempfile.TemporaryDirectory() as temporary:
            queue = session.load_queue(queue_file(temporary, steps))
            facts = {**GOOD, "wants": {one["id"]: session.asks(one, index) for one in queue["steps"]}, **facts}
            return session.checks(queue, session.Where("/data/session"), facts)

    def test_a_step_needs_a_sandbox_where_programs_are_tested_and_docker_only_for_what_is_shown(self):
        quick, full = self.wants(tier="quick"), self.wants(tier="full")
        self.assertEqual((quick["harnesses"], quick["docker"], quick["customer"], quick["programs"]),
                         ({"evalscope", "inspect"}, None, True, ("left out", "LiveCodeBench v6 is left out and coding is not measured")))
        self.assertEqual((full["docker"], full["docker_for_shown_only"]), (("left out", ["SciCode"]), True))
        self.assertEqual(self.wants(tier="quick", components=["ifbench", "livecodebench"])["programs"][0], "refused")  # asked for by name
        self.assertIsNone(self.wants(tier="quick", components=["ifbench"])["programs"])
        # Without Docker the full tier loses only what is shown beside the index, and the note says so.
        notes = [text for kind, text, _ in self.found([step("full", "index", model="spark-x2.6-4b", tier="full")], docker=False) if kind == "note"]
        self.assertEqual(notes, ["Docker is not running. SciCode is left out of step full. It is only shown beside the index, which does not need it."])
        self.assertEqual([text for kind, text, _ in self.found([step("quick", "index", model="spark-x2.6-4b")], docker=False) if kind != "ok"], [])

    def test_a_machine_without_a_sandbox_is_a_note_for_a_tier_and_a_stop_for_a_named_benchmark(self):
        why = "LiveCodeBench's sandbox is a container here, and it is not prepared"
        steps = [step("quick", "index", model="spark-x2.6-4b"), step("named", "index", model="spark-x2.6-4b", components=["livecodebench"]),
                 step("none", "index", model="spark-x2.6-4b", components=["ifbench"])]
        with tempfile.TemporaryDirectory() as temporary:
            queue, where = session.load_queue(queue_file(temporary, steps)), session.Where(Path(temporary) / "s")
            looked = []
            with mock.patch.object(index, "accelerator", lambda: "cuda"), mock.patch.object(index.packet, "inventory", lambda kind: {"gpus": GOOD["gpus"], "os": "Ubuntu", "docker": False}), \
                    mock.patch.object(lane, "competing_benchmark", lambda: False), mock.patch.object(index, "customer_problem", lambda kind, model, shared=False: None), \
                    mock.patch.object(index, "harness_python_problem", lambda harnesses, requested, cache: None), \
                    mock.patch.object(index, "sandbox_problem", lambda cache: looked.append(cache) or why):
                facts = session.look(queue, where, {"steps": {}})
            self.assertEqual(looked, [lane.default_cache()] * 2)  # the step that tests no programs does not look for a sandbox
            said = "LiveCodeBench v6 is left out and coding is not measured in step %s: no sandbox for the programs that the model writes. " + why
            self.assertEqual(facts["sandbox"], [("left out", said % "quick"), ("refused", said % "named")])
            found = session.checks(queue, where, facts)
            self.assertIn(("note", said % "quick" + ".", "As it says. Nothing to do if an index without that benchmark is fine."), found)
            self.assertEqual([text for kind, text, _ in found if kind == "stop" and "sandbox" in text], [said % "named" + "."])
            self.assertFalse(where.folder.exists())

    def test_a_queue_that_names_a_benchmark_its_tier_does_not_ask_is_told_before_anything_runs(self):
        with tempfile.TemporaryDirectory() as temporary:
            queue = session.load_queue(queue_file(temporary, [
                step("a", "index", model="spark-x2.6-4b", components=["ifbench", "mrcr"]), step("b", "index", model="spark-x2.6-4b", tier="standard", components=["ifbench", "mrcr"]),
                step("c", "index-batch", models=["lfm3-1.7b", "spark-x2.6-4b"], tier="standard", components=["mmlu_pro"]),
                step("d", "index", model="spark-x2.6-4b", components=["bfcl"], tool_use_diagnostic=True, reply_limits={"mrcr": 4096})]))
        self.assertEqual(session.unknown_names(queue), ["step a: the quick tier does not ask mrcr. It asks: gpqa_diamond, ifbench, livecodebench, tau2_retail",
                                                        "step c: the standard tier does not ask mmlu_pro. It asks: gpqa_diamond, ifbench, mrcr, livecodebench, tau2_retail"])

    def test_the_first_queues_tools_are_counted_with_the_data_of_what_it_asks(self):
        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(lane, "default_cache", lambda: Path(temporary) / "no-tools-yet"):
            found = session.needed(session.load_queue(session.QUEUE), session.Where(Path(temporary) / "s"), "cuda", ["0", "1"], True)
        # Three tool folders: the quick run's, and one for each of the two runs side by side. MRCR's conversations and LiveCodeBench's problems, and no SciCode.
        tools = next(line for line in found["lines"] if line[0] == "benchmark tools")
        self.assertEqual((round(tools[1] / 1e9, 6), tools[2]), (4.5, "to install: 3 tool folders of about 1.5 GB. Runs that share the machine each keep their own"))


if __name__ == "__main__":
    unittest.main()
