"""TEMPORARY evidence run, not for merging: which steps can be passed at all, here and in the harness's own container."""
import json
import os
import re
import sys
import unittest
from unittest import mock

from infergrade import public_harness_scicode as scicode
import test_public_harness_scicode_real as real


@unittest.skipUnless(os.environ.get("INFERGRADE_TEST_SCICODE_ALL"), "evidence")
class Evidence(real.RealScicodeTests):
    def report(self, label, samples):
        grades = self.grades(samples)
        out = {"steps": len(grades), "passed": sum(grades.values()), "failed": {}}
        for sample in samples.values():
            text = sample["scores"]["verify"]["explanation"]
            for part in text.split("The following code was executed:")[1:]:
                step = re.search(r"process_hdf5_to_tuple\('([\d.]+)'", part)
                if step and grades[step[1]] != 1:
                    errors = [line for line in part.split("\n") if re.match(r"[\w.]*(Error|Exception|Interrupt)\b", line)]
                    out["failed"][step[1]] = (errors or ["?"])[-1][:160]
        times = {}
        for sample in samples.values():
            for event in sample["events"]:
                if event.get("event") == "sandbox" and event.get("completed"):
                    from datetime import datetime
                    took = (datetime.fromisoformat(event["completed"]) - datetime.fromisoformat(event["timestamp"])).total_seconds()
                    times.setdefault(event["action"], []).append(round(took, 1))
        out["seconds"] = {name: [min(v), sorted(v)[len(v) // 2], max(v), round(sum(v))] for name, v in times.items()}
        print(scicode._docker("image", "ls"), file=sys.stderr)
        print("EVIDENCE", label, json.dumps(out), file=sys.stderr, flush=True)

    def skip_all_here(self):
        self.report("pinned container", self.ask({item: [real.echo(step) for step in steps] for item, steps in self.steps.items()}))

    def test_affected_in_the_harness_own_container(self):
        affected = [item for item, steps in self.steps.items() if item in ("2", "80", "28") or any("scicode.compare" in t for s in steps for t in s["test_cases"])]
        command = scicode.command

        def stock(*arguments):
            words = command(*arguments)
            at = words.index("--sandbox")
            return words[:at] + words[at + 2:]

        sealed = scicode.lane.harness_env

        def online(*arguments):  # this container is built by the harness itself, from whatever is newest today
            return {key: value for key, value in sealed(*arguments).items() if "proxy" not in key.lower()}

        with mock.patch.object(scicode, "command", side_effect=stock), mock.patch.object(scicode.lane, "harness_env", side_effect=online):
            self.report("harness's own container, %d problems" % len(affected), self.ask({item: [real.echo(step) for step in self.steps[item]] for item in affected}))


for name in dir(real.RealScicodeTests):
    if name.startswith("test_"):
        setattr(Evidence, name, None)
del real.RealScicodeTests
