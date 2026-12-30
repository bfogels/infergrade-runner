"""What leaves this machine of a run of a split model, on the index that is current: the report of a worker's job, and the one that a person delivers.

The privacy filter takes whatever holds the account's name out of a report. An account can be called like a word of the split manifest's format, which has to stay.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import copy
import io
import json
import os
import unittest
from unittest import mock

import test_split_model as split_tests  # and not its classes, whose tests would run here again
from infergrade import capability_index_job as index_job, cli, public_harness as lane, split_model, transport
from test_experimental_jobs import FakeHub
from with_linux_servers import setUpModule, tearDownModule  # noqa: F401

index = split_tests.index
FORMAT = "infergrade.split_manifest.v1"  # written out: what a Hub looks for
COLLIDING, PLAIN = ("infergrade", "split", "manifest", "v1", "split_manifest", FORMAT), "somebody-here"
HUB = "https://hub.example"


class BothWaysOut(split_tests.SplitRunHere):
    def setUp(self):
        super().setUp()
        config = self.work / "config"
        config.mkdir()
        (config / "runner_profile.json").write_text(json.dumps({"api_url": HUB, "access_token": "a-token"}))
        for patch in (mock.patch.dict(os.environ, {"INFERGRADE_CONFIG_DIR": str(config), "HOME": str(self.work / "home-of-nobody")}), mock.patch.object(transport, "_json_request", self.answer),
                      mock.patch.object(index_job.socket, "gethostname", lambda: "a-box")):
            patch.start()
            self.addCleanup(patch.stop)
        for name in ("INFERGRADE_RUN_TOKEN", "INFERGRADE_HUB_TOKEN", "INFERGRADE_API_TOKEN"):
            os.environ.pop(name, None)
        self.delivered = []

    def answer(self, _url, _path, payload=None, **_more):
        self.delivered.append(json.loads(json.dumps(payload)))
        return 200, {"job_id": "xjob-00000001", "status": "completed", "report_sha256": payload["report_sha256"]}

    def posted(self):
        """What the worker posts for the job: the report and its digest."""
        index_job.shutil.rmtree(self.work / "state", ignore_errors=True)
        hub, bodies = FakeHub(self.by_model(self.model, index.INDEX)), []
        act = hub.act

        def keep(action, claim, payload):
            bodies.extend([json.loads(json.dumps(payload))] if action == "result" else [])
            return act(action, claim, payload)
        hub.act = keep
        outcome = self.once(hub, machine=index_job.Machine(self.place, True))
        self.assertEqual((outcome["status"], len(bodies)), ("completed", 1), outcome)
        return bodies[0]

    def by_hand(self):
        """What `capability-index deliver` posts for the same folder: how the command ended, what it said, and the bodies."""
        self.delivered.clear()
        with contextlib.redirect_stdout(io.StringIO()) as said, contextlib.redirect_stderr(said):
            code = cli.main(["capability-index", "deliver", "--output", str(self.folder / "index"), "--yes"])
        return code, said.getvalue(), self.delivered

    def as_user(self, name):
        return mock.patch.dict(os.environ, {"USER": name, "LOGNAME": name})

    def test_the_index_is_the_current_one(self):
        self.assertEqual(index.INDEX, "capability-index-v0.2")

    def test_the_format_stays_whatever_the_account_is_called_and_a_private_reason_still_goes(self):
        wanted = split_model.without_links(self.manifest)
        self.assertEqual(wanted["format"], FORMAT)
        for name in (PLAIN, *COLLIDING):
            for private in ("%s may not do that" % name, "no room in /Volumes/Model Drive/private/x.gguf", "see /Users/%s/files/a.log" % name):
                self.no_sandbox = private  # why a benchmark is left out, in another program's words
                with self.subTest(name=name, private=private), self.as_user(name):
                    worker = self.posted()
                    code, said, bodies = self.by_hand()
                    self.assertEqual((code, len(bodies)), (0, 1), said)
                    self.assertEqual(bodies[0]["run"]["model"], {"label": self.model["label"], "split_manifest": wanted})
                    for body in (worker, bodies[0]):
                        report = body["report"]
                        self.assertEqual(report["setup"]["model"]["split_manifest"], wanted)
                        self.assertEqual(body["report_sha256"], lane._digest(report))
                        self.assertEqual(report["index"]["index"], "capability-index-v0.2")
                        self.assertIn(index_job.LEFT_OUT, report["setup"]["left_out"]["livecodebench"])
                        text = json.dumps(report)
                        for gone in (private, "/Volumes", "Model Drive", "a.log", "may not do that"):
                            self.assertNotIn(gone, text)

    def test_a_manifest_that_runner_does_not_write_is_not_sent(self):
        """A folder's own record that somebody changed: another format, or any text where a digest or a number belongs. It is refused, and the refusal does not repeat it."""
        self.posted()
        place = self.folder / "index" / "index-run.json"
        whole = json.loads(place.read_text())
        self.assertEqual(self.by_hand()[0], 0)
        note = "a private note"
        for change in (lambda held: held.update(format=note), lambda held: held.update(format=FORMAT + " " + note), lambda held: held.update(format="infergrade.split_manifest.v2"), lambda held: held.update(format=[FORMAT, note]),
                       lambda held: held.update(sha256=note), lambda held: held.update(size_bytes=note), lambda held: held.update(note=note), lambda held: held["parts"][0].update(sha256=note),
                       lambda held: held["parts"][0].update(size_bytes=note), lambda held: held["parts"][0].update(url=note), lambda held: held.update(parts=note)):
            saved = copy.deepcopy(whole)
            change(saved["setup"]["model"]["split_manifest"])
            place.write_text(json.dumps(saved))
            for name in (PLAIN, "split"):
                with self.subTest(saved["setup"]["model"]["split_manifest"], name=name), self.as_user(name):
                    code, said, bodies = self.by_hand()
                    self.assertEqual((code, bodies), (2, []), said)
                    self.assertNotIn(note, said)
                    # The worker's way out goes through the same function.
                    with self.assertRaisesRegex(lane.HarnessError, "split manifest is not one that Runner writes"):
                        index_job.without_local_folders({"setup": saved["setup"]}, [], (name,))


class FilterTests(unittest.TestCase):
    def test_only_the_one_word_at_the_one_place_is_kept(self):
        def sent(value, name="split"):
            return index_job.without_local_folders(value, [], (name,))
        gone = index_job.LEFT_OUT
        self.assertEqual(sent({"split_manifest": {"format": FORMAT}}), {"split_manifest": {"format": FORMAT}})
        for other in (FORMAT + "x", "x " + FORMAT, "split", "infergrade.split_manifest.v2", FORMAT + "\n"):  # any other text there is what every unknown text is
            self.assertEqual(sent({"split_manifest": {"format": other}}), {"split_manifest": {"format": gone}})
        for elsewhere in ({"format": FORMAT}, {"model": {"format": FORMAT}}, {"split_manifest": {"note": FORMAT}}, {"split_manifest": {"parts": [{"format": FORMAT}]}}, {"problem": FORMAT}):
            self.assertNotIn(FORMAT, json.dumps(sent(elsewhere)))
        self.assertFalse(index_job.is_a_field("format"))


if __name__ == "__main__":
    unittest.main()
