"""The agent-task list and its samples follow their written rule and nothing else."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import hashlib
import json
from pathlib import Path
import unittest

PINS = json.loads((Path(__file__).resolve().parents[3] / "runtime/public_harness/agent_tasks/terminal-bench-2.1.json").read_text())


class AgentTaskPinTests(unittest.TestCase):
    def test_samples_can_be_rebuilt_from_the_written_rule(self):
        def rank(name):
            return hashlib.sha256(("terminal-bench-2.1-reference-v1:" + name).encode()).hexdigest()

        def even_steps(names, count):
            return [names[int((i + 0.5) * len(names) / count)] for i in range(count)]

        names = [task["name"] for task in sorted(PINS["tasks"], key=lambda task: (task["difficulty"], task["category"], rank(task["name"])))]
        thirty = even_steps(names, 30)
        self.assertEqual(PINS["sample_30"], sorted(thirty, key=rank))
        self.assertEqual(PINS["sample_12"], sorted(even_steps(thirty, 12), key=rank))

    def test_every_task_is_pinned_by_content(self):
        self.assertEqual((len(PINS["tasks"]), len({task["name"] for task in PINS["tasks"]})), (89, 89))
        self.assertRegex(PINS["source"]["commit"], r"^[0-9a-f]{40}$")
        for task in PINS["tasks"]:
            self.assertRegex(task["digest"], r"^sha256:[0-9a-f]{64}$")
            self.assertGreater(task["agent_seconds"], 0)


FOUR = json.loads((Path(__file__).resolve().parents[3] / "runtime/public_harness/agent_tasks/terminal-bench-4.1.json").read_text())


class TerminalBenchFourPinTests(unittest.TestCase):
    def test_samples_can_be_rebuilt_from_the_written_rule(self):
        def rank(name):
            return hashlib.sha256(("terminal-bench-4.1-cpu-reference-v1:" + name).encode()).hexdigest()

        def even_steps(names, count):
            return [names[int((i + 0.5) * len(names) / count)] for i in range(count)]

        self.assertIn("sha256('%s:' + name)" % FOUR["set_id"], FOUR["rule"])
        names = [task["name"] for task in sorted(FOUR["tasks"], key=lambda task: (task["category"], rank(task["name"])))]
        twelve = even_steps(names, 12)
        self.assertEqual(FOUR["sample_12"], sorted(twelve, key=rank))
        self.assertEqual(FOUR["sample_6"], sorted(even_steps(twelve, 6), key=rank))
        by_name = {task["name"]: task for task in FOUR["tasks"]}
        self.assertEqual(len({by_name[name]["category"] for name in FOUR["sample_12"]}), 7, "twelve tasks reach every category")

    def test_every_task_and_every_image_is_pinned_by_content(self):
        names = [task["name"] for task in FOUR["tasks"]]
        self.assertEqual((len(names), len(set(names)), FOUR["benchmark"], FOUR["agent_seconds_per_task"]), (52, 52, "terminal-bench-4.1", 3600))
        self.assertRegex(FOUR["source"]["commit"], r"^[0-9a-f]{40}$")
        self.assertRegex(FOUR["source"]["bundle"]["sha256"], r"^[0-9a-f]{64}$")
        self.assertTrue(FOUR["source"]["bundle"]["url"].startswith("https://github.com/harbor-framework/terminal-bench/releases/download/v4.1.0/"))
        for task in FOUR["tasks"]:
            self.assertRegex(task["digest"], r"^sha256:[0-9a-f]{64}$")
            self.assertRegex(task["image"], r"^harborframework/terminal-bench:%s-environment-[0-9a-f]{16}$" % task["name"])
            self.assertRegex(task["image_digest"], r"^sha256:[0-9a-f]{64}$")
            self.assertEqual(len(task["more_images"]), 1)
            self.assertRegex(task["more_images"][0], r"^harborframework/terminal-bench@sha256:[0-9a-f]{64}$")
            # Upstream gives every task eight hours and tests in a container of their own.
            self.assertEqual((task["agent_seconds"], task["verifier_mode"]), (28800, "separate"))
            self.assertGreater(task["verifier_seconds"], 0)
        self.assertEqual(len({task["digest"] for task in FOUR["tasks"]}), 52)
        self.assertEqual(len({image for task in FOUR["tasks"] for image in (task["image_digest"], task["more_images"][0])}), 104)

    def test_what_is_left_out_is_named_with_its_reason_and_cannot_be_chosen(self):
        left_out = {task["name"]: task["why"] for task in FOUR["left_out"]}
        self.assertEqual(sorted(name for name, why in left_out.items() if why == "needs_a_gpu"), ["fp8-rmsnorm-gemm", "jax-speedrun-gpu", "math-eval-grader"])
        self.assertEqual(sum(why == "starts_other_containers" for why in left_out.values()), 11)
        self.assertEqual(len(left_out), 14)
        self.assertFalse(set(left_out) & {task["name"] for task in FOUR["tasks"]})
        self.assertEqual(len(left_out) + len(FOUR["tasks"]), 66, "the 66 tasks of the release")
        # What a machine must have for each choice of tasks, the tests' own container included.
        by_name = {task["name"]: task for task in FOUR["tasks"]}
        need = lambda tasks: (max(max(task["cpus"], task["verifier_cpus"]) for task in tasks), max(max(task["memory_mb"], task["verifier_memory_mb"]) for task in tasks))  # noqa: E731
        self.assertEqual([need([by_name[name] for name in FOUR[sample]]) for sample in ("sample_6", "sample_12")] + [need(FOUR["tasks"])], [(8, 8192), (8, 16384), (8, 16384)])


if __name__ == "__main__":
    unittest.main()
