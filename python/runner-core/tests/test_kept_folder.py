"""A folder for models that a person chose is lost or replaced while a job is running: nothing more is written, nothing is made, and the job goes back.

The worker and the index run are the real ones, with the lane, the machine and the network replaced as in test_capability_index_job.py.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import io
import os
from pathlib import Path
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from infergrade import capability_index_job as index_job, kept_folder
from candidate_16_is_current import setUpModule, tearDownModule  # noqa: F401 - as the module that the stand-ins are from
from test_capability_index_job import FakeHub, REAL_FETCH, RealRunHere, index

CONTENT = b"GGUF, a file that a job names " * 100
WAYS = ("it is gone", "a link to another folder", "a new folder of its name")


def tree(folder):
    return {str(path.relative_to(folder)): path.stat().st_size if path.is_file() else None for path in sorted(folder.rglob("*"))} if folder.is_dir() else None


class LostDuringAJob(RealRunHere):
    def setUp(self):
        super().setUp()
        self.files, self.away, self.other = (self.work / name for name in ("files", "taken-out", "another"))
        self.other.mkdir()
        self.asked_for, self.way, self.moment, self.moved = [], None, None, False
        self.claimed = True  # `job_with` says when it is not
        server, put, words = index.server_files, index._put_in_place, index_job.arguments

        def server_files(files, *given):
            self.assertTrue((files / ".fetch.lock").is_file())
            self.now("in the server step")
            return server(files, *given)

        def put_in_place(*given):
            self.now("before the file gets its name")
            return put(*given)

        def arguments(*given):
            made = words(*given)
            self.now("right after the line is made")
            return made

        def urlopen(request, timeout=None):
            self.asked_for.append(request.full_url)
            self.now("when the download is asked for")
            answer, read = io.BytesIO(CONTENT), []

            def block(size):
                if read:
                    self.now("between two blocks")
                read.append(size)
                return answer.read(min(size, 1000))
            return contextlib.nullcontext(SimpleNamespace(status=200, headers={}, read=block))
        for target, name, value in ((index, "server_files", server_files), (index, "_put_in_place", put_in_place), (index, "fetch", REAL_FETCH), (index.urllib.request, "urlopen", urlopen),
                                    (index, "prepare", lambda panels, say, cache=None, python=None: self.now("during the preparation") or {}), (index_job, "_free_bytes", lambda _place: self.now("at the free-space reading") or 10 ** 12),
                                    (index, "accelerator", lambda: self.now("when the accelerator is looked for") or "metal"), (index_job, "arguments", arguments)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def now(self, moment):
        """The drive goes, if this is the moment for it. The offer looks at the machine too, so a look counts only once the job is claimed."""
        if moment != self.moment or self.moved or not self.claimed:
            return
        self.moved = True
        self.files.rename(self.away)
        if self.way == WAYS[1]:
            self.files.symlink_to(self.other)
        elif self.way == WAYS[2]:
            self.files.mkdir()
        self.then = tree(self.away)

    def job_with(self, machine=None, **more):
        self.claimed = False
        hub = FakeHub(self.by_model(self.linked(CONTENT), index.INDEX, **more))
        act = hub.act

        def acts(action, claim, payload):
            answer = act(action, claim, payload)
            if action == "claim":
                self.claimed = True
                self.now("right after the claim")
            return answer
        hub.act = acts
        return self.once(hub, machine=machine or index_job.Machine(self.files, True)), hub

    def test_whenever_it_goes_and_whatever_is_there_instead_nothing_more_is_written(self):
        for moment, asked_for in (("right after the claim", 0), ("at the free-space reading", 0), ("right after the line is made", 0), ("when the accelerator is looked for", 0), ("during the preparation", 0), ("in the server step", 0), ("when the download is asked for", 1), ("between two blocks", 1),
                                  ("before the file gets its name", 1)):
            for way in WAYS:
                with self.subTest(moment=moment, way=way), tempfile.TemporaryDirectory() as folder:
                    self.work, self.moment, self.way, self.moved = Path(folder).resolve(), moment, way, False
                    self.files, self.away, self.other = (self.work / name for name in ("files", "taken-out", "another"))
                    self.files.mkdir()
                    self.other.mkdir()
                    del self.asked_for[:], self.said[:]
                    outcome, hub = self.job_with()
                    self.assertTrue(self.moved)
                    self.assertEqual((outcome["status"], outcome["reason"], hub.status), ("released", index.FOLDER_GONE, "queued"), self.said[-5:])
                    self.assertEqual((len(self.asked_for), self.asked), (asked_for, []))
                    self.assertEqual(tree(self.other), {})  # what is there instead stays empty
                    self.assertEqual(tree(self.files), {} if way != WAYS[0] else None)
                    self.assertEqual(os.path.lexists(self.files), way != WAYS[0])
                    if moment == "between two blocks":  # the block before it was written already, and reaches the file as that is closed
                        self.then = {name: 1000 if name.endswith(".partial") else size for name, size in self.then.items()}
                    self.assertEqual(tree(self.away), self.then)  # and the folder itself is as it was when it went
                    self.assertTrue([line for line in self.said if str(self.files) in line and "folder for models" in line])  # here, and not to the Hub
                    self.assertNotIn(str(self.work), outcome["reason"])

    def test_a_folder_that_stays_gets_the_model_and_the_job_completes(self):
        outcome, hub = self.job_with()
        self.assertEqual((outcome["status"], hub.status, len(self.asked_for), self.moved), ("completed", "completed", 1, False), self.said[-5:])
        self.assertEqual([path.read_bytes() for path in self.files.glob("*.gguf")], [CONTENT])

    def test_less_room_in_the_replacement_is_no_reason_to_fail_the_job(self):
        self.moment, self.way = "at the free-space reading", WAYS[1]
        with mock.patch.object(index_job, "_free_bytes", lambda _place: self.now(self.moment) or 0):
            outcome, hub = self.job_with()
        self.assertEqual((outcome["status"], outcome["reason"], hub.status), ("released", index.FOLDER_GONE, "queued"))
        self.assertEqual(tree(self.other), {})

    def test_a_link_that_took_the_folders_place_before_the_claim_is_not_followed(self):
        self.moment, self.way = "before", WAYS[1]
        self.now("before")
        outcome, hub = self.job_with()
        self.assertEqual((outcome["status"], hub.status, tree(self.other), self.asked_for), ("released", "queued", {}, []))

    def test_a_job_has_no_other_folder_than_the_one_it_was_claimed_with(self):
        with kept_folder.KeptFolder(self.files) as kept, index.keeping(kept):
            self.assertIs(index._files_of(SimpleNamespace(files=str(self.files)), Path("unused")), kept)
            for named in (str(self.other), None):
                with self.assertRaisesRegex(index.IndexError_, "folder for models is gone"):
                    index._files_of(SimpleNamespace(files=named), self.other)
            with self.assertRaisesRegex(index.IndexError_, "folder for models is gone"):
                index.fetch("https://example.invalid/m", self.other / "m.gguf", "0" * 64, 1, print)
        self.assertEqual((tree(self.other), self.asked_for), ({}, []))
        with index._files_of(SimpleNamespace(files=str(self.other)), Path("unused")) as alone:  # without a job a line names its own
            self.assertEqual(alone.path, self.other)

    def test_the_second_model_is_not_fetched_into_another_folder(self):
        fetched, moved = index.model_file, []

        def then_gone(model, files, say):
            found = fetched(model, files, say)
            if not moved:
                moved.append(model["label"])
                self.moment, self.way = "after the first model", WAYS[1]
                self.now(self.moment)
            return found
        with mock.patch.object(index, "model_file", then_gone), mock.patch.object(index, "with_room_for_the_customer", lambda panels, *_: panels):
            outcome, hub = self.job_with(tier="standard")
        self.assertEqual((outcome["status"], outcome["reason"], hub.status), ("released", index.FOLDER_GONE, "queued"), self.said[-5:])
        self.assertEqual((len(self.asked_for), len(moved), tree(self.other)), (1, 1, {}))

    def test_the_same_folder_put_back_goes_on(self):
        self.moment, self.way = "between two blocks", WAYS[0]
        outcome, hub = self.job_with()
        self.assertEqual(outcome["status"], "released")
        self.away.rename(self.files)
        outcome = self.once(hub, machine=index_job.Machine(self.files, True))
        self.assertEqual((outcome["status"], hub.status), ("completed", "completed"), self.said[-5:])
        self.assertEqual([path.read_bytes() for path in self.files.glob("*.gguf")], [CONTENT])

    def test_runners_own_folder_is_made_and_one_that_a_person_named_is_not(self):
        self.files.rmdir()
        self.assertEqual(self.job_with()[0]["status"], "released")
        self.assertFalse(self.files.exists())
        for machine, place in ((index_job.Machine(None, True), self.work / "state" / index_job.FILES), (index_job.Machine(self.work / "deep/own", True, own_files=True), self.work / "deep/own")):
            with self.subTest(place=place.name):
                self.assertEqual(self.job_with(machine)[0]["status"], "completed", self.said[-5:])
                self.assertEqual(len(list(place.glob("*.gguf"))), 1)
                index.shutil.rmtree(self.folder)

    def test_a_server_that_is_being_unpacked_stops_too(self):
        archive = self.work / "server.tar.gz"
        with tarfile.open(archive, "w:gz") as bundle:
            for name in ("build/llama-server", "build/libone.so", "build/libtwo.so"):
                entry = tarfile.TarInfo(name)
                entry.size = 4
                bundle.addfile(entry, io.BytesIO(b"text"))
        real = tarfile.TarFile.extract
        for way in WAYS:
            with self.subTest(way):
                self.moment, self.way, self.moved = "after the first file", way, False

                def extract(bundle, member, *given, **named):
                    real(bundle, member, *given, **named)
                    self.now("after the first file")
                with kept_folder.KeptFolder(self.files) as kept, index.keeping(kept), mock.patch.object(tarfile.TarFile, "extract", extract), self.assertRaisesRegex(index.IndexError_, "folder for models is gone"):
                    index.unpacked_server(archive, self.files / "server", "0" * 64, ("a", "b"))
                self.assertEqual((tree(self.other), tree(self.away)), ({}, self.then))
                if self.files.is_symlink():
                    self.files.unlink()
                elif self.files.exists():
                    self.files.rmdir()
                index.shutil.rmtree(self.away)
                self.files.mkdir()

    def test_by_hand_a_folder_that_is_named_has_to_be_there(self):
        self.files.rmdir()
        for words in (("run", "--output", str(self.work / "run")), ("measure-at-once",)):
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as said:
                self.assertEqual(index.main([*words, "--model", str(self.model), "--sampler", "temperature=0.6", "--sampler-source", "https://huggingface.co/ORG/M/blob/%s/README.md" % ("a" * 40),
                                             "--files", str(self.files)]), 2)
            self.assertIn("there is no folder at %s. Make it" % self.files, said.getvalue())
            self.assertFalse(self.files.exists())


class WhatItIsKnownBy(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name).resolve() / "models"
        self.path.mkdir()

    def test_another_device_with_the_same_number_is_another_folder(self):
        with kept_folder.KeptFolder(self.path) as kept:
            kept.check()
            real = os.lstat(self.path)
            other = SimpleNamespace(st_mode=real.st_mode, st_ino=real.st_ino, st_dev=real.st_dev + 1)
            with mock.patch.object(kept_folder.os, "lstat", return_value=other), self.assertRaises(kept_folder.Gone):
                kept.check()
            kept.check()

    def test_a_link_to_the_very_folder_and_one_made_anew_are_not_it(self):
        with kept_folder.KeptFolder(self.path) as kept:
            self.path.rename(self.path.with_name("moved"))
            self.path.symlink_to(self.path.with_name("moved"))
            self.assertRaises(kept_folder.Gone, kept.check)
            self.path.unlink()
            self.path.with_name("moved").rename(self.path)
            kept.check()
            for _ in range(20):  # the open folder keeps its number, so no new one gets it
                self.path.rmdir()
                self.path.mkdir()
                self.assertRaises(kept_folder.Gone, kept.check)


if __name__ == "__main__":
    unittest.main()
