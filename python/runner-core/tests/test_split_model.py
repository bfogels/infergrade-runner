"""A model that is split into several GGUF files, as a capability index job names it: the job's rule, its split manifest digest, the fetch, what the
server is started with and what the report says. And that nothing of a model in one file changed.

No model, server or network: the files are made-up bytes, and `urlopen` is a stand-in that serves them, ranges too.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import random
import shutil
import tempfile
import unittest
from unittest import mock

import test_capability_index_job as job_tests  # and not its classes, whose tests would run here again
from candidate_16_is_current import setUpModule, tearDownModule  # noqa: F401 - these tests are of that index
from infergrade import capability_index_deliver as delivery, capability_index_html, capability_index_job as index_job, experimental_jobs as jobs, public_harness as lane, split_model
from test_experimental_jobs import EXAMPLES, FakeHub

index, JOB, LINK = job_tests.index, job_tests.JOB, job_tests.LINK
FOLDER, SAMPLER = LINK["url"].rsplit("/", 1)[0], JOB["sampler"]
REVISION = LINK["url"].split("/")[6]
BODIES = (b"GGUF, the first part of three", b"GGUF, the second one, which is longer", b"GGUF, the last")
NAMES = ["Big-Model-Q4_K_M-%05d-of-00003.gguf" % number for number in (1, 2, 3)]


def sha(content):
    return hashlib.sha256(content).hexdigest()


def split(bodies=BODIES, prefix="Big-Model-Q4_K_M", **more):
    """A job's model of these files, with their true sizes and SHA-256."""
    return whole([{"url": "%s/%s-%05d-of-%05d.gguf" % (FOLDER, prefix, number, len(bodies)), "sha256": sha(body), "size_bytes": len(body)} for number, body in enumerate(bodies, 1)], **more)


def whole(parts, manifest={}, **more):
    return {"label": "big-model-q4_k_m", "split_manifest": {"format": "infergrade.split_manifest.v1", "sha256": split_model.manifest_digest(parts), "size_bytes": split_model.total_bytes(parts), "parts": parts, **manifest}, **more}


def refusal(model):
    return index_job.model_problem(model, SAMPLER)


class ManifestTests(unittest.TestCase):
    def test_the_shared_vector(self):
        """Two parts whose contents are the ASCII bytes `a` and `bc`, in that order, give a total of 3 bytes and this manifest SHA-256."""
        parts = [{"sha256": sha(content), "size_bytes": len(content)} for content in (b"a", b"bc")]
        self.assertEqual((split_model.total_bytes(parts), split_model.manifest_digest(parts)), (3, "524019990153ea78f5fb034a8ab68ffe88d4bafb70dd0d68dc951ee1653229ad"))
        self.assertEqual(split_model.manifest_digest(parts), sha(("%s 1\n%s 2\n" % (sha(b"a"), sha(b"bc"))).encode()))
        self.assertNotEqual(split_model.manifest_digest(parts), split_model.manifest_digest(parts[::-1]))

    def test_the_shared_examples_say_it_in_the_same_words_and_with_the_vector(self):
        said = EXAMPLES["split_manifest"]
        self.assertEqual((said["format"], split_model.FORMAT), ("infergrade.split_manifest.v1",) * 2)
        self.assertEqual(said["definition"], split_model.manifest_digest.__doc__)
        self.assertEqual([(part["sha256"], part["size_bytes"]) for part in said["vector"]["parts"]], [(sha(part["content"].encode()), len(part["content"])) for part in said["vector"]["parts"]])
        self.assertEqual((said["vector"]["sha256"], said["vector"]["size_bytes"]), (split_model.manifest_digest(said["vector"]["parts"]), 3))
        self.assertEqual([len(job["model"]["split_manifest"]["parts"]) for job in EXAMPLES["valid"] if "split_manifest" in job.get("model", {})], [3, 2, 32])

    def test_a_manifest_digest_is_never_equal_to_a_files_digest(self):
        manifest = split()["split_manifest"]
        one, other = {split_model.FIELD: manifest}, {"sha256": manifest["sha256"]}
        for made in (split_model.identity_of, split_model.kept_name, split_model.digest_field):
            self.assertNotEqual(made(one), made(other))
        self.assertEqual((split_model.identity_of(other), split_model.kept_name(other)), (manifest["sha256"], manifest["sha256"][:32]))
        self.assertIsNone(split_model.identity_of({"label": "nothing is known"}))
        machine, request = {}, {"server": {"binary": "/no/server", "binary_sha256": "0", "context_tokens": 1, "gpu_layers": 0}}
        kept = [index.at_once_measured.key_of({**request, "model": model}, machine, {}) for model in (one, other)]  # what was measured of one is not taken for the other
        self.assertEqual([[name for name in key if name.startswith("model_")] for key in kept], [["model_split_manifest_sha256"], ["model_sha256"]])


class JobRuleTests(unittest.TestCase):
    def test_a_whole_set_in_order_is_a_model(self):
        many = [{"url": "%s/M-%05d-of-00032.gguf" % (FOLDER, number), "sha256": "%064x" % number, "size_bytes": number} for number in range(1, 33)]
        for model in (split(), split(BODIES[:2]), whole(many), split(sampler=SAMPLER), split(prefix="Q4_K_M/Big-Model"), split(prefix="a-00001-of-00002")):
            self.assertIsNone(refusal(model))
            job = {**{key: value for key, value in JOB.items() if key != "setup"}, "model": model}
            self.assertEqual(jobs.validate_job(copy.deepcopy(job)), job)
        self.assertLess(len(json.dumps(whole([{**part, "url": part["url"] + "x" * (400 - len(part["url"]))} for part in many]))), 18_000)  # the most that the cap lets a model take of a job

    def test_each_wrong_set_is_refused_in_a_sentence_that_says_which(self):
        one, two, three = split()["split_manifest"]["parts"]
        not_whole = "model.split_manifest.parts must be all the parts of one model, in order and from one folder at one revision: NAME-00001-of-%05d.gguf"
        url, shape, each = "the url of each of model.split_manifest.parts must be a Hugging Face link to one GGUF file at a fixed revision", "model must have builtin", "each of model.split_manifest.parts must have exactly url, sha256 and size_bytes"
        count, digest, size = "model.split_manifest.parts must list the 2 to 32 files of the model", "model.split_manifest.sha256 is not the split manifest digest of its parts", "model.split_manifest.size_bytes is not the sum of its parts"
        fields = "model.split_manifest must have exactly format, sha256, size_bytes and parts"

        def moved(old, new):
            return whole([one, {**two, "url": two["url"].replace(old, new)}, three])

        def raw(parts):
            return {**split(), "split_manifest": {**split()["split_manifest"], "parts": parts}}
        for name, model, why in (
                ("order", whole([two, one, three]), not_whole % 3), ("gap", whole([one, three]), "model.split_manifest.parts is an incomplete split set: 2 of its 3 files"), ("twice", whole([one, two, two]), not_whole % 3), ("the last is missing", whole([one, two]), "model.split_manifest.parts is an incomplete split set: 2 of its 3 files"),
                ("repository", moved("example-org/", "other-org/"), not_whole % 3), ("revision", moved(REVISION, "f" * 40), not_whole % 3), ("prefix", moved("Q4_K_M", "Q5_K_M"), not_whole % 3),
                ("a similar stem", moved("/Big-Model-Q4_K_M", "/big-model-Q4_K_M"), not_whole % 3), ("folder", moved("/Big", "/x/Big"), not_whole % 3), ("no part's name", moved("-00002-of-00003", ""), not_whole % 3),
                ("only the folder differs, with one stem", moved("/Big-Model", "/Big-Model/Big-Model"), not_whole % 3), ("a stem that only the folder has", split(prefix="Big-Model/"), "each file of model.split_manifest.parts needs a name before its number"),
                ("no stem", split(prefix=""), "each file of model.split_manifest.parts needs a name before its number: NAME-00001-of-00003.gguf"), ("no stem in one part", moved("/Big-Model-Q4_K_M-", "/-"), "each file of model.split_manifest.parts needs a name"),
                ("four digits", moved("-00002-", "-0002-"), not_whole % 3), ("another total", moved("of-00003", "of-00004"), not_whole % 3),
                ("a branch", moved(REVISION, "main"), url), ("another host", moved("huggingface.co", "example.com"), url), ("no text", whole([one, {**two, "url": 5}, three]), url), ("two links", raw([{**one, "url": [one["url"], one["url"]]}, two, three]), url),
                ("one part", split(BODIES[:1]), count), ("none", raw([]), count), ("no list", raw({"1": one}), count), ("over the cap", split([b"%d" % number for number in range(33)]), count),
                ("another field", whole([{**one, "label": "x"}, two, three]), each), ("a field less", raw([{"url": one["url"]}, two, three]), each), ("no object", raw([one["url"], two, three]), each),
                ("capitals", whole([{**one, "sha256": one["sha256"].upper()}, two, three]), "the sha256 of each of"), ("true is no size", whole([{**one, "size_bytes": True}, two, three]), "the size_bytes of each of"),
                ("empty", whole([{**one, "size_bytes": 0}, two, three]), "the size_bytes of each of"), ("a name that no disk takes", split(prefix="x" * 200), "the file names of model.split_manifest.parts may have at most 200 characters"),
                ("another digest", whole([one, two, three], {"sha256": "0" * 64}), digest), ("the first part's digest", whole([one, two, three], {"sha256": one["sha256"]}), digest), ("no digest", whole([one, two, three], {"sha256": None}), digest),
                ("size", whole([one, two, three], {"size_bytes": 1}), size), ("a size with a point", whole([one, two, three], {"size_bytes": float(split_model.total_bytes([one, two, three]))}), size),
                ("too large", whole([{**one, "size_bytes": 10**12}, two, three]), "the files of model.split_manifest.parts may have at most 1000000000000 bytes together"),
                *(("another format", whole([one, two, three], {"format": wrong}), "model.split_manifest.format must be infergrade.split_manifest.v1") for wrong in ("infergrade.split_manifest.v2", "", 1, None, ["infergrade.split_manifest.v1"])),
                ("more in the manifest", whole([one, two, three], {"url": one["url"]}), fields), ("no manifest", {**split(), "split_manifest": [one, two, three]}, fields),
                ("a url beside it", split(url=one["url"]), shape), ("a sha256 beside it", split(sha256=split()["split_manifest"]["sha256"]), shape), ("a size beside it", split(size_bytes=1), shape), ("a built-in name beside it", split(builtin="x"), shape),
                ("no label", {"split_manifest": split()["split_manifest"]}, shape), ("a url alone", {**LINK, "url": one["url"]}, "model.url names one part of a model that is split into several files"),
                ("the sampler", split(sampler={**SAMPLER, "settings": {"temperature": 0.7}}), "model.sampler is not the job's own sampler")):
            with self.subTest(name):
                self.assertTrue(str(refusal(model)).startswith(why), refusal(model))
                with self.assertRaises(jobs.JobError):
                    jobs.validate_job({**{key: value for key, value in JOB.items() if key != "setup"}, "model": model})


class RuleAndPlaceTests(unittest.TestCase):
    """Whatever the rule takes has a place, and every function between the job and the server's command line takes it too."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.place = Path(temporary.name)

    def staged(self, model):
        """The names of the set's files, by every way there is to them: a job, a model file by hand, and the request that the lane gets."""
        parts = model["split_manifest"]["parts"]
        made = index_job.fetched_setup({"model": model}, index, self.place)["model"]
        path = self.place / "model.json"
        path.write_text(json.dumps({**made, "sampler": SAMPLER}))
        loaded = index.load_model(str(path))
        self.assertEqual(loaded["file"], made["file"])
        first = self.place / made["file"]
        self.assertEqual(first.parent.parent, self.place)  # one folder below, whatever the name is
        self.assertEqual([one.name for one in split_model.beside(first, len(parts))], [part["url"].rsplit("/", 1)[1] for part in parts])
        self.assertIsNone(split_model.request_problem(index._asked_model(loaded, {"model": str(first)})))
        return made["file"]

    def test_a_stem_is_what_the_file_name_has_and_nothing_of_the_folder(self):
        for prefix, stem in (("A", "A"), ("folder/A", "A"), ("-", "-"), ("a.b-c.d", "a.b-c.d"), ("Model-v1.5.gguf", "Model-v1.5.gguf"), ("a-00001-of-00002", "a-00001-of-00002"), ("x--", "x--"), ("9", "9"), ("s" * 179, "s" * 150)):
            with self.subTest(prefix):
                model = split(prefix=prefix)
                self.assertIsNone(refusal(model))
                self.assertEqual(self.staged(model).split("/")[0], "%s-%s" % (stem, model["split_manifest"]["sha256"][:12]))
        for name in ("-00001-of-00002.gguf", "A.gguf", "", "A-0001-of-0002.gguf"):
            self.assertIsNone(split_model.part_name(name))

    def test_every_example_that_the_rule_takes_can_be_staged(self):
        taken = [job["model"] for job in EXAMPLES["valid"] if "split_manifest" in job.get("model", {})]
        self.assertEqual(len(taken), 3)
        for model in taken:
            self.staged(model)

    def test_a_few_hundred_made_up_names_are_refused_in_words_or_can_be_staged(self):
        draw, seen = random.Random(20261230), {True: 0, False: 0}
        pieces = ("", "", "A", "b", "7", "-", "--", ".", "..", "_", "+", "/", "gguf", ".gguf", "Q4_K_M", "-00001-of-00002", "-00002-of-00003", "x" * 90, "%20", " ", "\u00e9", "?", "#")
        for number in range(600):
            prefix = "".join(draw.choice(pieces) for _ in range(draw.randint(0, 4)))
            model = split([b"%d %d" % (number, part) for part in range(draw.randint(2, 4))], prefix=prefix)
            with self.subTest(prefix=prefix):
                why = refusal(model)
                seen[why is None] += 1
                if why is None:
                    self.staged(model)
                else:
                    self.assertTrue(why.startswith(("the url of each of", "each file of", "the file names of", "model.split_manifest.parts")), why)
        self.assertTrue(min(seen.values()) > 100, seen)  # both were tried


class LaneTests(unittest.TestCase):
    """The benchmark lane, which starts the server: it checks every part, by the names that llama.cpp will look for."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.server = self.folder / "llama-server"
        self.server.write_bytes(b"server")
        for name, body in zip(NAMES, BODIES):
            (self.folder / name).write_bytes(body)
        self.model = {"label": "m", "path": str(self.folder / NAMES[0]), "split_manifest": split_model.without_links(split()["split_manifest"])}

    def request(self, model):
        return {"request_version": lane.REQUEST_VERSION, "panel": "ifbench-30-v1", "protocol": "paired_v1", "model": model,
                "server": {"mode": "managed", "binary": str(self.server), "binary_sha256": sha(b"server"), "context_tokens": 8192, "gpu_layers": 0},
                "limits": {"output_tokens_per_item": 1, "total_output_tokens": 1, "wall_seconds": 10, "request_timeout_seconds": 5}}

    def test_the_server_gets_the_first_part_and_every_part_is_checked_before(self):
        request = lane.validate_request(self.request(self.model))
        words = lane.server_command(request, 1234)
        self.assertEqual((words[words.index("-m") + 1], [word for word in words if ".gguf" in word]), (str(self.folder / NAMES[0]), [str(self.folder / NAMES[0])]))
        lane.check_files(request)
        for name in NAMES:
            path = self.folder / name
            body = path.read_bytes()
            for wrong in (body[:-1] + b"?", body + b"?", None):
                path.unlink()
                if wrong is not None:
                    path.write_bytes(wrong)
                with self.subTest(name=name, wrong=wrong), self.assertRaisesRegex(lane.HarnessError, "a part of the split model is missing or is not the file that its split manifest names: %s" % name):
                    lane.check_files(request)
                path.write_bytes(body)
        lane.check_files(request)

    def test_no_server_starts_where_a_part_is_missing_changed_or_a_link(self):
        """Right before each start, also of a server that only measures. What was read before counts only as long as the very file stands there unchanged."""
        request, started = lane.validate_request(self.request(self.model)), []
        path, body = self.folder / NAMES[1], BODIES[1]
        (self.folder / "copy").write_bytes(body)

        def start():
            return lane.serving(request, 1, 1, {}, self.folder / "log", self.folder, go=None)
        with mock.patch.object(lane, "leashed", lambda command, *_: started.append(command)), mock.patch.object(lane, "_sha256_file", wraps=lane._sha256_file) as read:
            start()
            start()
            self.assertEqual((len(started), read.call_count), (2, 3))  # each part was read once for the two
            for wrong in ("missing", "changed", "a link to a true copy"):
                path.unlink()
                if wrong == "changed":
                    path.write_bytes(body[:-1] + b"?")
                elif wrong != "missing":
                    path.symlink_to(self.folder / "copy")
                with self.subTest(wrong), self.assertRaisesRegex(lane.HarnessError, NAMES[1]):
                    start()
                path.unlink(missing_ok=True)
                path.write_bytes(body)
            self.assertEqual(len(started), 2)
            start()
            self.assertEqual(len(started), 3)

    def test_a_request_names_the_first_of_as_many_parts_as_it_lists(self):
        manifest = self.model["split_manifest"]
        parts = manifest["parts"]

        def other(**more):
            return {**self.model, "split_manifest": {**manifest, **more}}
        two = {"parts": parts[:2], "sha256": split_model.manifest_digest(parts[:2]), "size_bytes": split_model.total_bytes(parts[:2])}
        for wrong, why in (({**self.model, "path": str(self.folder / NAMES[1])}, "the first of as many"), ({**self.model, "path": str(self.folder / "m.gguf")}, "the first of as many"), (other(**two), "the first of as many"),
                           (other(parts=[]), "2 to 32 files"), (other(parts=[{**parts[0], "path": "/x"}, *parts[1:]]), "exactly sha256 and size_bytes"), (other(sha256=parts[0]["sha256"]), "not the split manifest digest"), (other(format="v2"), "format must be infergrade.split_manifest.v1"),
                           ({**self.model, "sha256": parts[0]["sha256"]}, "unknown fields: 'sha256'"), ({**self.model, "sha256": manifest["sha256"]}, "unknown fields: 'sha256'"),
                           # A bare first part cannot stand in for the set, by its own digest or by the set's.
                           *(({"label": "m", "path": self.model["path"], "sha256": digest}, "split GGUF files are not supported yet: only the named part could be verified") for digest in (parts[0]["sha256"], manifest["sha256"]))):
            with self.subTest(why), self.assertRaisesRegex(lane.HarnessError, why):
                lane.validate_request(self.request(wrong))

    def test_a_setup_of_this_machine_still_names_one_file(self):
        with self.assertRaisesRegex(jobs.JobError, "a setup names a model in one file"):
            jobs.check_setup("mine", {"model": self.model, "server": self.request(self.model)["server"]})


class SplitRunHere(job_tests.RealRunHere):
    """The real index run, asked by a job, on a machine whose downloads come from a stand-in."""

    def setUp(self):
        super().setUp()
        self.place, self.requests, self.breaks = self.work / "models here", [], None
        self.place.mkdir()
        self.served = {"%s/%s" % (FOLDER, name): body for name, body in zip(NAMES, BODIES)}
        for target, name, value in ((index, "fetch", job_tests.REAL_FETCH), (index.urllib.request, "urlopen", self.urlopen), (index.time, "sleep", lambda seconds: None)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.model = split()
        self.manifest = self.model["split_manifest"]
        self.folder_of_parts = self.place / ("Big-Model-Q4_K_M-%s" % self.manifest["sha256"][:12])

    def urlopen(self, request, timeout=None):
        """The file, or what is behind the byte that was asked for. `breaks` ends this program in the middle of one."""
        url, begin = request.full_url, request.headers.get("Range")
        self.requests.append((url.rsplit("/", 1)[1], begin))
        body, start = self.served[url], int(begin[len("bytes="):-1]) if begin else 0
        answer = io.BytesIO(body[start:])
        answer.status, answer.headers = (206, {"Content-Range": "bytes %d-%d/%d" % (start, len(body) - 1, len(body))}) if begin else (200, {})
        if self.breaks == url:
            read, given = answer.read, []

            def broken(_count):
                if given:
                    raise KeyboardInterrupt
                given.append(True)
                return read(5)
            answer.read = broken
        return answer

    def work_on(self, model, again=False):
        """What the worker says of a job for this model, and the report that it sent, if it sent one."""
        if not again:
            shutil.rmtree(self.work / "state", ignore_errors=True)
        hub, sent = FakeHub(self.by_model(model, index.INDEX)), []
        act = hub.act

        def keep(action, claim, payload):
            sent.extend([payload["report"]] if action == "result" else [])
            return act(action, claim, payload)
        hub.act = keep
        return self.once(hub, machine=index_job.Machine(self.place, True)), hub, sent

    def by_hand(self, *words):
        """The index's own command line: how it ended, and what it said."""
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(out):
            code = index.main(list(words))
        return code, out.getvalue()

    def files(self, folder=None):
        return sorted(path.name for path in (folder or self.folder_of_parts).iterdir() if not path.name.startswith("."))


class SplitRun(SplitRunHere):
    def test_all_parts_are_fetched_checked_and_used_again_and_the_report_names_them(self):
        heard = []

        class Heard(index_job.Progress):
            def __setattr__(self, name, value):
                super().__setattr__(name, value)
                if name == "now" and value and value.get("stage") == "fetching_model":
                    heard.append((value["bytes"], value["of_bytes"]))
        with mock.patch.object(index_job, "Progress", Heard):
            outcome, hub, sent = self.work_on(self.model)
        self.assertEqual((outcome["status"], hub.status, self.requests), ("completed", "completed", [(name, None) for name in NAMES]))
        self.assertEqual(sorted(path.name for path in self.folder_of_parts.iterdir()), NAMES)  # under their very names, and nothing else, hidden or not
        self.assertEqual([(self.folder_of_parts / name).read_bytes() for name in NAMES], list(BODIES))
        self.assertEqual(self.files(self.place), [self.folder_of_parts.name])
        # The lane is given the first part, and enough to check the others beside it.
        asked = [request["model"] for _, _, request in self.asked]
        self.assertTrue(asked)
        self.assertEqual(asked, [{"label": self.model["label"], "path": str(self.folder_of_parts / NAMES[0]), "split_manifest": {
            "format": "infergrade.split_manifest.v1", "sha256": self.manifest["sha256"], "size_bytes": sum(map(len, BODIES)), "parts": [{"sha256": sha(body), "size_bytes": len(body)} for body in BODIES]}}] * len(asked))
        for _, _, request in self.asked:
            self.assertIsNone(split_model.request_problem(request["model"]))
        # How far it was is said of the whole model, and never goes back.
        size = sum(map(len, BODIES))
        self.assertEqual((heard[0], heard[-1], heard), ((0, size), (size, size), sorted(heard)))
        # The report: the manifest in the place of a file's sha256, and no link. The links stay in the job's own folder.
        named = sent[0]["setup"]["model"]
        self.assertEqual(set(named), {"label", "file", "size_bytes", "sampler", "sampler_sent", "source", "split_manifest"})
        self.assertEqual((named["label"], named["file"], named["size_bytes"], named["split_manifest"]), (self.model["label"], NAMES[0], size, asked[0]["split_manifest"]))
        self.assertEqual(named["source"], {"repository": "example-org/example-model-GGUF", "revision": REVISION, "provider": "example-org", "known_from": "fetched"})
        self.assertEqual((sent[0]["measured_on"]["model_split_manifest_sha256"], sent[0]["measured_on"]["model_file"]), (self.manifest["sha256"], NAMES[0]))
        text = json.dumps(sent[0])
        for absent in ("resolve/", '"model_sha256"', str(self.place), self.folder_of_parts.name):
            self.assertNotIn(absent, text)
        self.assertEqual(json.loads((self.folder / "index-model.json").read_text())["split_manifest"], self.manifest)
        self.assertIn("split manifest %s..." % self.manifest["sha256"][:16], (self.folder / "index" / "index-report.txt").read_text())
        page = (self.folder / "index" / "index-report.html").read_text()
        self.assertIn("%s, the first of 3 files" % NAMES[0], page)
        self.assertIn("Its split manifest digest", page)
        # The same job again fetches nothing.
        self.requests.clear()
        self.assertEqual((self.work_on(self.model)[0]["status"], self.requests), ("completed", []))
        self.assertIn("using the 3 files of the model already in %s" % self.folder_of_parts, self.said)

    def test_a_changed_part_refuses_the_model_and_no_partial_set_reaches_the_server(self):
        for wrong in range(3):
            with self.subTest(part=wrong + 1):
                shutil.rmtree(self.place)
                self.place.mkdir()
                self.asked.clear()
                url = "%s/%s" % (FOLDER, NAMES[wrong])
                right = self.served[url]
                self.served[url] = right[:-1] + b"?"
                outcome, hub, sent = self.work_on(self.model)
                self.assertEqual((outcome["status"], outcome["reason"], hub.status, sent, self.asked), ("failed", "the fetched model file is not the one its sha256 names", "failed", [], []))
                self.assertEqual(self.files(), NAMES[:wrong])  # nothing of the wrong part, also under no other name
                self.served[url] = right
                self.requests.clear()
                self.assertEqual((self.work_on(self.model)[0]["status"], self.requests), ("completed", [(name, None) for name in NAMES[wrong:]]))  # what was right is not fetched again

    def test_interrupted_download_and_same_folder_resume(self):
        self.breaks = "%s/%s" % (FOLDER, NAMES[1])
        outcome, hub, sent = self.work_on(self.model)
        self.assertEqual((hub.status, sent, self.asked), ("queued", [], []), outcome)
        partial = "Big-Model-Q4_K_M-00002-of-00003-%s.gguf.partial" % sha(BODIES[1])[:12]
        self.assertEqual((self.files(), (self.folder_of_parts / partial).read_bytes()), (sorted([NAMES[0], partial]), BODIES[1][:5]))
        # What is there counts for the free disk that the rest needs.
        rest = self.manifest["size_bytes"] - len(BODIES[0]) - 5
        for free, enough in ((rest, True), (rest - 1, False)):
            with mock.patch.object(index_job, "_free_bytes", return_value=free):
                if enough:
                    index_job.fetched_setup({"model": self.model}, index, self.place)
                else:
                    with self.assertRaisesRegex(lane.HarnessError, "not enough free disk"):
                        index_job.fetched_setup({"model": self.model}, index, self.place)
        self.breaks = None
        self.requests.clear()
        outcome, hub, sent = self.work_on(self.model, again=True)
        self.assertEqual((outcome["status"], self.requests), ("completed", [(NAMES[1], "bytes=5-"), (NAMES[2], None)]))
        self.assertEqual((self.files(), sent[0]["setup"]["model"]["source"]["known_from"]), (NAMES, "fetched"))

    def test_interruption_before_the_final_part(self):
        self.breaks = "%s/%s" % (FOLDER, NAMES[2])
        _outcome, hub, sent = self.work_on(self.model)
        self.assertEqual((hub.status, sent, self.asked, self.files()[:2]), ("queued", [], [], NAMES[:2]))
        self.assertFalse((self.folder_of_parts / NAMES[2]).exists())
        self.breaks = None
        self.requests.clear()
        self.assertEqual((self.work_on(self.model, again=True)[0]["status"], self.requests, self.files()), ("completed", [(NAMES[2], "bytes=5-")], NAMES))

    def test_occupied_second_path_and_stale_sibling_are_refused_and_left_as_they_are(self):
        """Somebody's own data at the second part's name, or a part of an earlier upload that has the very size: neither is used, replaced or passed by with another name."""
        for held in (b"somebody's own", BODIES[1][:-1] + b"!"):
            with self.subTest(held):
                self.folder_of_parts.mkdir()
                (self.folder_of_parts / NAMES[1]).write_bytes(held)
                (self.folder_of_parts / "notes.txt").write_bytes(b"a bystander")
                outcome, _hub, sent = self.work_on(self.model)
                self.assertEqual((outcome["status"], outcome["reason"], self.asked, sent), ("failed", "other files have the names that the parts of the model need", [], []))
                self.assertEqual({path.name: path.read_bytes() for path in self.folder_of_parts.iterdir()}, {NAMES[0]: BODIES[0], NAMES[1]: held, "notes.txt": b"a bystander"})
                shutil.rmtree(self.folder_of_parts)
        (self.work / "elsewhere").mkdir()
        self.folder_of_parts.symlink_to(self.work / "elsewhere")
        self.assertEqual((self.work_on(self.model)[0]["status"], list((self.work / "elsewhere").iterdir())), ("failed", []))

    def test_renamed_cache_hit_is_not_taken(self):
        """A true copy of a part under any other name, beside the set or in it, is no part. Before, it was found by its content and its name was given to the server."""
        self.folder_of_parts.mkdir()
        copies = [self.place / "renamed.gguf", self.place / NAMES[1], self.folder_of_parts / "renamed.gguf", self.folder_of_parts / ("Big-Model-Q4_K_M-00002-of-00003-%s.gguf" % sha(BODIES[1])[:12])]
        for copied in copies:
            copied.write_bytes(BODIES[1])
        outcome, _hub, _sent = self.work_on(self.model)
        self.assertEqual((outcome["status"], self.requests), ("completed", [(name, None) for name in NAMES]))
        self.assertEqual([(self.folder_of_parts / name).read_bytes() for name in NAMES], list(BODIES))
        self.assertEqual({request["model"]["path"] for _, _, request in self.asked}, {str(self.folder_of_parts / NAMES[0])})
        self.assertEqual([copied.read_bytes() for copied in copies], [BODIES[1]] * len(copies))
        # Occupied and copied at once, as it was found: still refused.
        (self.folder_of_parts / NAMES[1]).write_bytes(b"unrelated")
        self.assertEqual((self.work_on(self.model)[0]["status"], (self.folder_of_parts / NAMES[1]).read_bytes()), ("failed", b"unrelated"))

    def test_lost_drive_in_the_middle_of_a_part_gives_the_job_back_and_writes_nothing_elsewhere(self):
        away, whole_answer = self.work / "taken out", self.urlopen

        def lost(request, timeout=None):
            answer = whole_answer(request, timeout)
            if request.full_url.endswith(NAMES[1]) and not away.exists():
                read, given = answer.read, []

                def some(_count):
                    if given:
                        self.place.rename(away)
                        self.place.mkdir()
                    given.append(True)
                    return read(5)
                answer.read = some
            return answer
        with mock.patch.object(index.urllib.request, "urlopen", lost):
            outcome, hub, sent = self.work_on(self.model)
        self.assertEqual((outcome["status"], outcome["reason"], hub.status, sent, self.asked), ("released", index.FOLDER_GONE, "queued", [], []))
        self.assertEqual((list(self.place.iterdir()), (away / self.folder_of_parts.name / NAMES[0]).read_bytes()), ([], BODIES[0]))
        self.place.rmdir()
        away.rename(self.place)  # the drive is back, and the same job goes on with what was there
        self.requests.clear()
        self.assertEqual((self.work_on(self.model, again=True)[0]["status"], self.requests), ("completed", [(NAMES[1], "bytes=5-"), (NAMES[2], None)]))

    def test_a_run_goes_on_only_with_the_very_same_manifest_and_parts(self):
        self.assertEqual(self.work_on(self.model)[0]["status"], "completed")
        described, words = json.loads((self.folder / "index-model.json").read_text()), index_job.arguments(self.by_model(self.model, index.INDEX), {"model": {}}, self.folder, None, index_job.Machine(self.place, True))[0]
        other = split([BODIES[0], BODIES[1], b"GGUF, another end"])
        self.served["%s/%s" % (FOLDER, NAMES[2])] = b"GGUF, another end"
        told = index_job.fetched_setup({"model": other}, index, self.place)["model"]
        (self.folder / "index-model.json").write_text(json.dumps({**told, "sampler": SAMPLER}))
        code, said = self.by_hand(*words)
        self.assertEqual((code, "holds a run with another setup (split_manifest)" in said), (2, True), said)
        (self.folder / "index-model.json").write_text(json.dumps(described))
        self.assertNotIn("another setup", self.by_hand(*words)[1])
        saved = json.loads((self.folder / "index" / "index-run.json").read_text())["setup"]["model"]["split_manifest"]
        self.assertEqual(saved, split_model.without_links(self.manifest))
        # A part that changed since is seen before anything is asked again.
        self.asked.clear()
        (self.folder_of_parts / NAMES[2]).write_bytes(BODIES[2][:-1] + b"?")
        code, said = self.by_hand(*words)
        self.assertEqual((code, "It was left as it is" in said, self.asked), (2, True, []), said)

    def test_what_reads_a_finished_run_names_the_manifest_and_tells_two_apart(self):
        self.assertEqual(self.work_on(self.model)[0]["status"], "completed")
        one, two, three = (self.work / name / "index" for name in ("one", "two", "three"))
        for copied in (one, two, three):
            shutil.copytree(self.folder / "index", copied)
        for path in (three / "index-run.json", *three.glob("runs/*/report.json"), *three.glob("runs/*/run.json")):  # the same digits as a file's sha256: another model
            held = json.loads(path.read_text())
            for model in (held.get("setup", {}).get("model"), held.get("identity", {}).get("model")):
                if model and "split_manifest" in model:
                    model["sha256"] = model.pop("split_manifest")["sha256"]
            path.write_text(json.dumps(held))
        code, said = self.by_hand("compare", str(one), str(two), "--json", str(self.work / "compared.json"))
        self.assertEqual(code, 0, said)
        self.assertEqual([run["model_split_manifest_sha256"] for run in json.loads((self.work / "compared.json").read_text())["runs"]], [self.manifest["sha256"]] * 2)
        code, said = self.by_hand("pool", str(one), str(three))
        self.assertEqual((code, "are runs of another model file (split manifest %s and" % self.manifest["sha256"][:16] in said), (2, True), said)
        for path in two.glob("runs/*/report.json"):  # other bytes, as of a run that was asked again: a copy is not pooled
            path.write_text(path.read_text() + "\n")
        code, said = self.by_hand("pool", str(one), str(two), "--json", str(self.work / "pooled.json"))
        self.assertIn("(split manifest %s...)" % self.manifest["sha256"][:16], said)
        self.assertEqual(json.loads((self.work / "pooled.json").read_text())["model"], {"label": self.model["label"], "split_manifest_sha256": self.manifest["sha256"]})
        told = delivery.described(index.read_run(one), index)["model"]
        self.assertEqual(told, {"label": self.model["label"], "split_manifest": split_model.without_links(self.manifest)})

    def test_a_manifest_digest_as_a_files_digest_and_the_reverse(self):
        """Neither finds the other's files, with the set lying there whole."""
        self.assertEqual(self.work_on(self.model)[0]["status"], "completed")
        self.requests.clear()
        self.asked.clear()
        whole_file = b"".join(BODIES)
        single = {**LINK, "sha256": self.manifest["sha256"], "size_bytes": len(whole_file)}
        self.served[single["url"]] = whole_file
        outcome, _hub, sent = self.work_on(single)
        self.assertEqual((outcome["reason"], sent, self.asked), ("the fetched model file is not the one its sha256 names", [], []))
        self.assertEqual([name for name, _ in self.requests], ["Example-Model-Q4_K_M.gguf"])  # it was asked for, so nothing here was taken for it
        first = self.manifest["parts"][0]
        for wrong in (whole(self.manifest["parts"], {"sha256": first["sha256"]}), whole(self.manifest["parts"], {"sha256": sha(whole_file)}), {**LINK, **first, "url": first["url"]}):
            with self.assertRaises(jobs.JobError):
                jobs.validate_job(self.by_model(wrong, index.INDEX))
        listed = next(iter(index.MODELS.values()))
        self.assertEqual(index.listed_as({"split_manifest": {**self.manifest, "sha256": listed["sha256"]}}), {})

    def test_files_that_were_there_already_are_used_and_not_called_fetched(self):
        self.folder_of_parts.mkdir()
        (self.folder_of_parts / NAMES[2]).write_bytes(BODIES[2])
        outcome, _hub, sent = self.work_on(self.model)
        self.assertEqual((outcome["status"], self.requests), ("completed", [(NAMES[0], None), (NAMES[1], None)]))
        self.assertNotIn("known_from", sent[0]["setup"]["model"]["source"])

    def test_a_split_model_is_called_fetched_only_where_the_receipt_of_every_part_matches(self):
        self.assertEqual(self.work_on(self.model)[0]["status"], "completed")
        first, parts = self.folder_of_parts / NAMES[0], self.manifest["parts"]
        named = {"repository": "example-org/example-model-GGUF", "revision": REVISION, "provider": "example-org"}

        def source():
            found = index.source_of(self.model, first, None)
            self.assertEqual({key: value for key, value in found.items() if key != "known_from"}, named)  # and no link, path or anything else
            return found.get("known_from")
        self.assertEqual(source(), "fetched")
        for name, part in zip(NAMES, parts):
            receipt, path = self.place / index.RECEIPTS / (part["sha256"] + ".json"), self.folder_of_parts / name
            kept = receipt.read_text()
            for why, change in (("none", None), ("only begun", {"state": "begun"}), ("another link", {"url": part["url"].replace("example-org", "other-org")}), ("another file", {"inode": 0})):
                receipt.unlink()
                if change:
                    receipt.write_text(json.dumps({**json.loads(kept), **change}))
                    self.assertNotEqual(json.loads(receipt.read_text()), json.loads(kept))
                with self.subTest(part=name, receipt=why):
                    self.assertIsNone(source())
                receipt.write_text(kept)
                self.assertEqual(source(), "fetched")
            content = path.read_bytes()  # the same bytes, put there by other means
            path.rename(path.with_name("away"))
            path.write_bytes(content)
            self.assertIsNone(source())
            path.unlink()
            path.with_name("away").rename(path)
            self.assertEqual(source(), "fetched")

    def test_a_part_that_cannot_be_fetched_has_the_words_of_a_file_that_cannot(self):
        with mock.patch.object(index.urllib.request, "urlopen", side_effect=OSError("no network")):
            self.assertEqual(self.work_on(self.model)[0]["reason"], "the model file could not be fetched")

    def test_the_runs_own_model_file_is_held_to_the_same_rule_and_counts_all_parts(self):
        described = {**index_job.fetched_setup({"model": self.model}, index, self.place)["model"], "sampler": SAMPLER}
        path = self.work / "model.json"
        path.write_text(json.dumps(described))
        model = index.load_model(str(path))
        self.assertEqual(model, {**described, "cards": "0"})
        self.assertEqual((index.bytes_of(model), index.several_slots(model), index.several_slots({**model, "bytes": 16 * 10**9})), (self.manifest["size_bytes"], 4, 2))  # what memory and the number at once go by
        panels = {"ifbench": index.TIERS["quick"]["ifbench"]}
        self.assertTrue(any("the model" in one for one in index.to_download(panels, model, None, "metal", self.place, self.work / "cache")[0]))
        self.folder_of_parts.mkdir()
        for name, body in zip(NAMES, BODIES):
            self.assertTrue(any("the model" in one for one in index.to_download(panels, model, None, "metal", self.place, self.work / "cache")[0]))
            (self.folder_of_parts / name).write_bytes(body)
        self.assertFalse(any("the model" in one for one in index.to_download(panels, model, None, "metal", self.place, self.work / "cache")[0]))
        for wrong in ({**described, "url": LINK["url"]}, {**described, "path": "/x.gguf"}, {**described, "bytes": 1}, {**described, "sha256": self.manifest["sha256"]},
                      {**described, "split_manifest": {**self.manifest, "sha256": "0" * 64}}, {**described, "split_manifest": {**self.manifest, "parts": self.manifest["parts"][:2]}}):
            path.write_text(json.dumps(wrong))
            with self.assertRaises(index.IndexError_):
                index.load_model(str(path))

    def test_a_model_in_one_file_is_what_it_was(self):
        """Its file for the run, the run's command line, the request, the server's command line, the download, the names on the disk and the report's fields, each written out."""
        content = b"GGUF, a file that a job names"
        model = self.linked(content)
        self.served[model["url"]] = content
        outcome, _hub, sent = self.work_on(model)
        name = "Example-Model-Q4_K_M-%s.gguf" % sha(content)[:12]
        self.assertEqual((outcome["status"], self.requests, self.files(self.place)), ("completed", [("Example-Model-Q4_K_M.gguf", None)], [name]))
        described = {"label": model["label"], "url": model["url"], "sha256": sha(content), "bytes": len(content), "file": name, "sampler": SAMPLER}
        self.assertEqual((self.folder / "index-model.json").read_text(), json.dumps(described, indent=2, sort_keys=True) + "\n")
        self.assertEqual(index_job.arguments(self.by_model(model, index.INDEX), {"model": described}, self.folder, None, index_job.Machine(self.place, True))[0],
                         ["run", "--model", str(self.folder / "index-model.json"), "--tier", "quick", "--hours", "12.0", "--unattended", "--output", str(self.folder / "index"), "--files", str(self.place)])
        self.assertEqual([list(request["model"].items()) for _, _, request in self.asked], [[("label", model["label"]), ("path", str(self.place / name)), ("sha256", sha(content))]] * len(self.asked))
        request = self.asked[0][2]
        self.assertEqual(lane.server_command(request, 1)[:5], [request["server"]["binary"], "-m", str(self.place / name), "--alias", model["label"]])
        named = sent[0]["setup"]["model"]
        self.assertEqual(named, {"label": model["label"], "sha256": sha(content), "file": name, "sampler": SAMPLER, "sampler_sent": lane.sampler({"protocol": "reference_v1", "sampler": SAMPLER}), "size_bytes": len(content),
                                 "source": {"repository": "example-org/example-model-GGUF", "revision": REVISION, "provider": "example-org", "known_from": "fetched"}})
        self.assertNotIn("split_manifest", json.dumps(sent[0]))
        self.assertEqual({row["model_sha256"] for row in sent[0]["components"] if "model_sha256" in row} | {sent[0]["measured_on"]["model_sha256"]}, {sha(content)})
        self.assertNotIn("files)", capability_index_html._setup(sent[0]))


class OfferTests(unittest.TestCase):
    def test_a_claim_says_that_a_job_may_name_a_split_model(self):
        with mock.patch.object(index_job, "hardware", return_value={}), mock.patch.object(index_job, "model_memory_bytes", return_value=None):
            for machine in (index_job.Machine(), index_job.Machine(model_fetch=True)):
                self.assertIs(index_job.options(index, machine, True)["split_models"], True)


if __name__ == "__main__":
    unittest.main()
