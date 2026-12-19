"""The agent-task list and its samples follow their written rule and nothing else."""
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


if __name__ == "__main__":
    unittest.main()
