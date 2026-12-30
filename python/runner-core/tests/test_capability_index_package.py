"""The capability index run as part of the package: its command, the files it needs, and a run and a job without a checkout.

No model, GPU, server or Hub. The installed Runner here is a copy of what the desktop app's bundle list names, in a
temporary folder, run by a Python that sees nothing else: no scripts/, no repository and no site-packages. The lane, the
downloads and the machine are replaced there as `test_capability_index_job` replaces them for the real run.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from infergrade import __version__, capability_index_files as files, capability_index_job as index_job, cli
from infergrade import llama_cpp_builds, public_harness as lane
from test_experimental_jobs import EXAMPLES

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "scripts")]
import capability_index as index  # noqa: E402 - the script's name, which is the package's module
from test_capability_index import report_of  # noqa: E402 - a report as the lane writes it, for any component of the index

TAURI = ROOT / "apps/desktop-runner/src-tauri/tauri.conf.json"
JOB = dict(next(job for job in EXAMPLES["valid"] if job["type"] == index_job.JOB_TYPE), index=index.INDEX)
# What runs in the copy. It names nothing of the repository: its only way to the package is the folder it is given.
PROBE = r'''
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
work, given = Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text())
from infergrade import capability_index_files as files, capability_index_job as index_job, cli, experimental_jobs as jobs, public_harness as lane
from infergrade.paths import runner_root

said = {"root": str(runner_root()), "missing": files.missing(), "not_carried": index_job.not_carried(), "why_not_offered": index_job.offer_problem(given["setups"]), "types": jobs.offer_now(given["setups"])[0],
        "offer": index_job.offer(jobs.offer_now(given["setups"])[0], given["setups"])}
if given["what"] == "refusal":
    said["describe"] = cli.main(["capability-index", "describe"])
    said["other_commands"] = cli.build_parser(True).parse_args(["experimental-setup", "--check", "--setups", "s.json"]).command
    try:
        index_job.run(given["job"], work / "state" / "job-00000001", given["setups"], print)
    except lane.HarnessError as error:
        said["job"] = str(error)
elif given["what"] == "run":
    index, asked = index_job.index_run(), []

    def run(request, folder, cache, resume=False, say=None, beside_others=False, go=None, by_this_macs_memory=False):
        asked.append(request["panel"])
        folder.mkdir(parents=True, exist_ok=True)
        report = given["reports"][request["panel"]]
        report["identity"]["model"] = {"sha256": request["model"]["sha256"]}
        (folder / "run.json").write_text(json.dumps({"state": report["state"], "identity": {}, "attempts": [{"asked": True}]}))
        (folder / "report.json").write_text(json.dumps(report))
        return report

    def rescore(folder, cache, model_code_on_this_machine=False):
        (folder / "rescore.json").write_text(json.dumps({"harness_regrade_identical": True, "authors_scorer_identical": None}))
        return {"harness_regrade_identical": True, "authors_scorer_identical": None}

    def fetch(*_):
        raise AssertionError("a test fetches nothing")

    for name, value in (("accelerator", lambda: "metal"), ("docker_ready", lambda: False), ("memory_gb", lambda: 4.0), ("sandbox_problem", lambda cache: None),
                        ("prepare", lambda panels, say, cache=None, python=None: {}), ("harness_python_problem", lambda harnesses, requested, cache: None),
                        ("server_files", lambda files, kind, binary, say: {"server": "/s", "server_sha256": "1" * 64, "runtime": "the pinned server"}),
                        ("fetch", fetch), ("machine", lambda kind: {"gpus": [], "chip": "test", "system": "Darwin"}), ("wait_until_free", lambda say, shared=False: None)):
        setattr(index, name, value)
    # A machine with room: a job starts nothing where it cannot be known whether there is any.
    index.escalate.memory_of = lambda request, cache, say, go=None: {"cache_mib_per_token": 0.0, "other_mib": 100.0, "working_set_mib": 27648.0, "processor_mib": 0.0}
    index.escalate.mac_memory, index.escalate.MAC_SETTLES_SECONDS, index.MEASURED_ON = lambda enough=None: {"mib": 24000.0, "stands": False}, 0, ()
    lane.run, lane.rescore, lane.readiness_problem = run, rescore, lambda *_: None
    jobs._saved_cuda_mask, index_job.cards = lambda: None, lambda: None  # the cards of this machine are not the test's
    model = work / "model.json"
    model.write_text(json.dumps({"label": "some-model-q4", "path": given["setups"]["small-q4"]["model"]["path"], "sha256": given["setups"]["small-q4"]["model"]["sha256"],
                                 "sampler": given["job"]["sampler"]}))
    said["describe"] = cli.main(["capability-index", "describe"])
    said["plan"] = cli.main(["capability-index", "plan", "--model", str(model), "--tier", "quick"])
    said["run"] = cli.main(["capability-index", "run", "--model", str(model), "--tier", "quick", "--output", str(work / "by-hand"), "--files", str(work / "files")])
    said["report"] = cli.main(["capability-index", "report", "--output", str(work / "by-hand")])
    said["by_hand"], asked[:] = list(asked), []

    class Hub:
        offer = report = None

        def call(self, path, payload):
            action = path.rsplit("/", 1)[1]
            if action == "claim":
                self.offer = payload
                return 200, {"job": {"job_id": "job-00000001", "job": given["job"]}}
            if action == "result":
                self.report = payload["report"]
                return 200, {"job_id": "job-00000001", "status": "completed", "report_sha256": payload["report_sha256"]}
            return 200, {}

    hub, queue = Hub(), jobs.Queue("http://127.0.0.1:1")
    queue.call = hub.call
    said["job"] = jobs.work_once(queue, given["setups"], work / "state", work / "cache", print)
    said.update(as_a_job=list(asked), claim=hub.offer, sent=hub.report, version=index.VERSION, tiers=index.TIERS, components=index.COMPONENTS, order=index.RUN_ORDER)
said["modules"] = sorted({str(Path(module.__file__).resolve().parent) for name, module in sys.modules.items() if name.split(".")[0] == "infergrade" and getattr(module, "__file__", None)})
said["path"] = [entry for entry in sys.path if entry]
(work / "said.json").write_text(json.dumps(said))
'''


def bundled() -> dict:
    return json.loads(TAURI.read_text(encoding="utf-8"))["bundle"]["resources"]


def install(target: Path) -> Path:
    """Copy what the desktop app's bundle list names of the package and of Runner's files, laid out as the app lays it out. Returns the package's folder."""
    for source, name in bundled().items():
        if not name.startswith(("runner-core/", "schemas", "runtime/")):
            continue
        origin, copy = (TAURI.parent / source).resolve(), target / name
        if origin.is_dir():
            shutil.copytree(origin, copy, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        else:
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(origin, copy)
    return target / "runner-core/src"


class Command(unittest.TestCase):
    """`infergrade capability-index`, from this checkout."""

    def said(self, *words):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            try:
                code = cli.main(list(words))
            except SystemExit as stopped:
                code = stopped.code
        return code, out.getvalue()

    def test_it_is_an_experimental_command_that_only_the_full_list_shows(self):
        code, text = self.said("--all", "--help")
        self.assertEqual(code, 0)
        self.assertIn("capability-index    Experimental: run the capability index for one model", text)
        self.assertNotIn("capability-index", self.said("--help")[1])
        code, text = self.said("capability-index", "--help")
        # `pool` is a prototype (capability_index_batches); with it the usage line no longer fits one line of a terminal.
        self.assertEqual((code, " ".join(text.split()[:5])), (0, "usage: infergrade capability-index [-h] {plan,run,measure-at-once,report,deliver,compare,pool,describe,migrate}"))

    def test_it_has_the_scripts_commands_and_options(self):
        def options(parser):
            commands = next(action for action in parser._actions if isinstance(action.choices, dict)).choices
            return {name: sorted((tuple(action.option_strings), action.dest, action.default, action.required, str(action.choices), action.help)
                                 for action in sub._actions if action.option_strings != ["-h", "--help"]) for name, sub in commands.items()}

        script = cli.argparse.ArgumentParser()
        index.add_arguments(script)
        ours = next(action for action in cli.build_parser(True)._actions if isinstance(action.choices, dict)).choices["capability-index"]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(ours.parse_args(["describe"]).index_command, "describe")  # its options are read when it is used
        self.assertEqual(options(ours), options(script))
        self.assertEqual(sorted(options(script)), ["compare", "deliver", "describe", "measure-at-once", "migrate", "plan", "pool", "report", "run"])
        self.assertIn("--hours", {flag for row in options(ours)["run"] for flag in row[0]})

    def test_describe_and_plan_say_what_the_script_says(self):
        with mock.patch.object(index, "accelerator", return_value="metal"), mock.patch.object(index, "docker_ready", return_value=True), \
                mock.patch.object(index, "memory_gb", return_value=64.0), mock.patch.object(index, "sandbox_problem", return_value=None), \
                mock.patch.object(index.escalate, "mac_look", return_value=None), \
                mock.patch.dict("os.environ", {"INFERGRADE_HARNESS_CACHE_DIR": tempfile.gettempdir() + "/no-such-harness-cache"}):
            for words in (("describe",), ("plan", "--model", "lfm3-1.7b", "--tier-name", "complete"), ("plan", "--model", "spark-x2.6-4b", "--index", files.definition.LAST_CANDIDATE, "--tier", "full", "--tool-use-diagnostic")):
                with self.subTest(words=words):
                    out = io.StringIO()
                    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                        code = index.main(list(words))
                    self.assertEqual(self.said("capability-index", *words), (code, out.getvalue()))
                    self.assertEqual(code, 0)
        self.assertEqual(self.said("capability-index", "plan", "--model", "no-such-model")[0], 2)  # a refusal is the script's too

    def test_no_other_command_loads_the_run(self):
        with mock.patch.object(index_job, "index_run", side_effect=AssertionError("loaded")) as loaded:
            parser = cli.build_parser(show_advanced=True)
            self.assertEqual(parser.parse_args(["experimental-setup", "--check", "--setups", "s.json"]).command, "experimental-setup")
            self.assertEqual(self.said("--all", "--help")[0], 0)
            self.assertFalse(loaded.called)

    def test_a_copy_of_runner_without_the_files_of_the_run_says_so(self):
        with tempfile.TemporaryDirectory() as empty, mock.patch.object(index_job, "runner_root", return_value=Path(empty)):
            for words in (("describe",), ("run", "--model", "lfm3-1.7b", "--tier", "quick"), ()):
                self.assertEqual(self.said("capability-index", *words), (2, "capability index: %s\n" % index_job.NOT_CARRIED))

    def test_a_checkout_reports_its_commit_and_an_installed_runner_its_version(self):
        self.assertRegex(index.commit(), r"^[0-9a-f]{40}(\+changes)?$")
        with tempfile.TemporaryDirectory() as elsewhere, mock.patch.object(index, "ROOT", Path(elsewhere)):
            self.assertEqual(index.commit(), "v" + __version__)
            (Path(elsewhere) / ".git").mkdir()  # a folder that is somebody's repository, and not this package's checkout
            self.assertEqual(index.commit(), "v" + __version__)


OLDER = files.definition.load(files.definition.LAST_CANDIDATE)  # which every worker offers beside the current index


class Files(unittest.TestCase):
    """What the run reads beside the package, and that every way of installing Runner carries it."""

    def test_the_list_is_what_the_current_definition_asks(self):
        needed, tiers = files.needed(), files.needed(on_request=False)
        self.assertEqual(needed[:3], ["runtime/capability_index/%s.json" % index.INDEX, "runtime/llama_cpp_index_builds.json", "runtime/public_harness/harnesses.json"])
        self.assertEqual(len(needed), len(set(needed)))
        panels = lambda found: {name[len(files.LANE + "panels/"):-len(".json")] for name in found if name.startswith(files.LANE + "panels/")}  # noqa: E731
        # An agent's benchmark names tasks of the task list, which is one of the listed files, and no panel file.
        in_tiers = {panel for tier in index.TIERS.values() for name, panel in tier.items() if not index.COMPONENTS[name].get("agent")}
        self.assertFalse(any(index.COMPONENTS[name].get("agent") for tier in index.TIERS.values() for name in tier))  # the extension is in no tier
        on_request = {panel for one in index.DEFINITION["on_request"].values() for panel in ([one["panel"]] if "panel" in one else one.get("panels", {}).values())}
        self.assertLessEqual(in_tiers, panels(tiers))
        self.assertLessEqual(in_tiers | on_request, panels(needed))
        self.assertTrue(on_request and not on_request & panels(tiers))
        for panel in panels(needed):  # every panel can be loaded from the listed files alone: a part of a larger panel names that panel
            self.assertIn(lane._load(ROOT / files.LANE / "panels" / (panel + ".json")).get("first_of", panel), panels(needed))
        pins = lane.load_pins()["harnesses"]
        locks = {files.LANE + pins[spec["harness"]]["lock_file"] for name, spec in index.DEFINITION["components"].items()}
        self.assertLessEqual(locks, set(needed))
        # Where the model's programs are tested, and what an agent works on: every file of those folders, named one by one,
        # but the README, which no run reads.
        for folder, names in (*files.FOLDERS.values(), files.AGENT_TASKS):
            self.assertEqual(sorted(names), sorted(path.name for path in (ROOT / files.LANE / folder).iterdir() if path.is_file() and path.name != "README.md"), folder)
            self.assertEqual({name for name in needed if name.startswith(files.LANE + folder + "/")}, {files.LANE + "%s/%s" % (folder, name) for name in names})
        self.assertTrue({name for name in tiers if "/livecodebench/" in name} and {name for name in needed if "/scicode/" in name})
        # The task lists of the extension are carried for a run by hand and not for a job, which asks a tier, and so are the batch panels that only `run --batch` asks.
        self.assertEqual(any("/agent_tasks/" in name for name in needed), any(spec.get("agent") for spec in index.DEFINITION["components"].values()))
        self.assertEqual(any("/agent_tasks/" in name for name in tiers), any(index.COMPONENTS[name].get("agent") for tier in index.TIERS.values() for name in tier))
        self.assertTrue({"gpqa-diamond-batch-2-v1", "ifbench-batch-10-v1", "tau2-retail-batch-10-v1", "mrcr-8needle-32k-batch-4-v1"} <= panels(needed) - panels(tiers))
        self.assertEqual((files.missing(), files.missing(on_request=False), index_job.not_carried()), ([], [], None))

    def test_a_missing_file_is_named_and_a_missing_definition_ends_the_list(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.assertEqual(files.needed(root=root), [files.current(), files.SERVERS, files.PINS, files.STYLE])
            self.assertEqual(files.missing(root=root), [files.current(), files.SERVERS, files.PINS, files.STYLE])
            install(root)
            self.assertEqual(files.missing(root=root), [])
            beside = files.of(files.definition.LAST_CANDIDATE)  # a person can still name it, and a worker offers it where it is there
            self.assertIn(beside, files.needed(root=root))
            self.assertNotIn(beside, files.needed(on_request=False, root=root))
            panel = sorted(index.TIERS["quick"].values())[0]
            (root / files.LANE / "panels" / (panel + ".json")).unlink()
            self.assertEqual(files.missing(on_request=False, root=root), [files.LANE + "panels/%s.json" % panel])
            (root / files.LANE / "livecodebench" / "macos.sb").unlink()
            self.assertIn(files.LANE + "livecodebench/macos.sb", files.missing(on_request=False, root=root))
            with mock.patch.object(index_job, "runner_root", return_value=root):
                self.assertEqual((index_job.not_carried(), index_job.offer_problem({"a": {index_job.SETUP_KEY: {}}})), (index_job.NOT_CARRIED, index_job.NOT_CARRIED))

    def test_one_stylesheet_is_what_every_page_inlines_and_what_every_copy_of_runner_carries(self):
        """The report pages share one look, from one file. Its digest is what a page inlines, what the file list names and what the app bundles."""
        import hashlib
        from infergrade import capability_index_html as page
        import reply_budget_html
        import setup_effects_html
        import speed_grid_html
        text = (ROOT / files.STYLE).read_bytes()
        digest = hashlib.sha256(text).hexdigest()
        self.assertEqual((files.STYLE, page.STYLE_FILE), ("runtime/capability_index/report.css",) * 2)
        self.assertEqual((page.STYLE_SHA256, hashlib.sha256(page.STYLE.encode("utf-8")).hexdigest()), (digest, digest))  # read and inlined as it is, byte for byte
        self.assertIn(files.STYLE, files.needed())
        self.assertIn(files.STYLE, files.needed(on_request=False))  # a job of the worker writes the page too
        self.assertEqual(bundled().get("../../../" + files.STYLE), files.STYLE)
        # Every page begins with the same head, which holds the file whole. The other three writers take it from the index page's module and have no style of their own.
        head = page.head("A title", "What it is", "Whose", "One line")
        self.assertEqual(head.count("<style>%s</style>" % page.STYLE), 1)
        self.assertIn('<body class="ig-report">', head)
        for module in (reply_budget_html, setup_effects_html, speed_grid_html):
            source = Path(module.__file__).read_text(encoding="utf-8")
            self.assertIn("from capability_index_html import ", source)
            self.assertIn("head(", source)
            self.assertNotIn("<style", source)
            self.assertNotIn("STYLE =", source)
        # It needs nothing from a network and names no font service: the stacks fall back to the system's typeface.
        style = text.decode("utf-8")
        for word in ("http://", "https://", "@import", "url(", "@font-face"):
            self.assertNotIn(word, style)
        self.assertLess(len(text), 12 * 1024)  # a few KB: tokens and a handful of classes, not an app's stylesheet
        # The tokens answer the system's setting and a data-theme attribute, on the root element or on the report itself.
        for rule in ("@media (prefers-color-scheme:dark){:root:not([data-theme=light]) .ig-report:not([data-theme=light]){", ":root[data-theme=dark] .ig-report:not([data-theme=light]),.ig-report[data-theme=dark]{"):
            self.assertIn(rule, style)
        light, dark = style.split("@media (prefers-color-scheme:dark)")[0], style.split(".ig-report[data-theme=dark]{")[1].split("}")[0]
        for token, (day, night) in {"--bg": ("#fffaf1", "#141626"), "--surface": ("#fffcf7", "#1a1b30"), "--text": ("#1c1c34", "#eef0f8"), "--muted": ("#525368", "#b4bad2"),
                                    "--line": ("#e3ded5", "#2a2d48"), "--accent": ("#253fbc", "#99afff"), "--hot": ("#ef5b25", "#ff8657")}.items():
            self.assertIn("%s:%s;" % (token, day), light)
            self.assertIn("%s:%s;" % (token, night), dark)
            self.assertEqual(style.count("%s:%s;" % (token, night)), 2)  # once for the system's setting, once for the attribute
        self.assertIn("--r:6px; --rc:4px;", light)  # cards 6, controls and tiles 4
        self.assertNotIn("#00b894", style)  # no green: a third series takes the text colour
        self.assertIn("--series-3:var(--text)", light)
        self.assertIn('--display:"Bricolage Grotesque","Inter Tight",', light)
        self.assertIn('--ui:"Inter Tight",', light)
        self.assertIn("--mono:ui-monospace,", light)
        # A phone: at 640 px and below the bar leaves its column and takes the whole width under the name and the figures, as on the Hub.
        phone = style.split("@media (max-width:640px){")[1].split("\n}")[0]
        self.assertIn(".ig-report .ci-row,.ig-report .rows.wide .ci-row{grid-template-columns:minmax(0,1fr) auto;", phone)
        self.assertIn(".ig-report .ci-plot{grid-column:1/-1;grid-row:2}", phone)
        self.assertIn(".ig-report .block{grid-template-columns:minmax(0,1fr)}", phone)
        # A long digest breaks anywhere and never makes a page scroll sideways.
        self.assertIn(".ig-report .mono{font-family:var(--mono);font-size:.92em;overflow-wrap:anywhere}", style)
        # Without the file a report is still written, and can be read.
        with mock.patch.object(page, "runner_root", return_value=Path("/nowhere")):
            self.assertEqual(page._style(), page._PLAIN)

    def test_the_desktop_app_carries_the_package_and_every_file_of_the_run(self):
        resources = bundled()
        self.assertEqual(resources["../../../python/runner-core/src"], "runner-core/src")  # the run itself is in the package
        for name in files.needed():
            with self.subTest(name=name):
                self.assertTrue((ROOT / name).is_file())
                self.assertEqual(resources.get("../../../" + name), name)
        # Runner's files are carried one by one and no folder of them whole: what a Hub can ask of the app stays what somebody
        # listed, and a sandbox's folder holds in the app exactly the files that decide its identity in a checkout.
        self.assertFalse([name for source, name in resources.items() if name.startswith("runtime/") and not (TAURI.parent / source).is_file()])

    def test_an_install_from_the_release_archive_carries_them_too(self):
        # scripts/package_headless_runner.py packs `git archive HEAD`: every tracked file, and so these if they are tracked.
        packer = (ROOT / "scripts/package_headless_runner.py").read_text(encoding="utf-8")
        self.assertIn("['git', 'archive', 'HEAD']", packer)
        if not (ROOT / ".git").exists() or shutil.which("git") is None:
            self.skipTest("not a checkout with git")
        tracked = set(subprocess.run(["git", "-C", str(ROOT), "ls-files", "runtime", "python/runner-core/src/infergrade"], capture_output=True, text=True, check=True).stdout.split("\n"))
        for name in files.needed():
            self.assertIn(name, tracked)
        for module in ("capability_index", "capability_index_definition", "capability_index_html", "capability_index_files", "capability_index_job", "packet_a_machine"):
            self.assertIn("python/runner-core/src/infergrade/%s.py" % module, tracked)


class Installed(unittest.TestCase):
    """A copy of what the desktop app carries, with no checkout anywhere: the command, a run by hand and a run as a job."""

    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.resources = Path(cls.temporary.name).resolve() / "An App" / "Resources"
        cls.source = install(cls.resources)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name).resolve()
        model, server = self.work / "models" / "Some-Model.Q4.gguf", self.work / "llama-server"
        model.parent.mkdir()
        model.write_bytes(b"GGUF" + b"weights" * 100)
        server.write_bytes(b"#!/bin/sh\n")
        server.chmod(0o755)
        digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()  # noqa: E731
        self.setups = {"small-q4": {"model": {"label": "some-model-q4", "path": str(model), "sha256": digest(model)},
                                    "server": {"mode": "managed", "binary": str(server), "binary_sha256": digest(server), "context_tokens": 8192, "gpu_layers": 99},
                                    index_job.SETUP_KEY: {}}}

    def probe(self, what, source=None, **more):
        quick = index.TIERS["quick"]
        reports = {panel: report_of(name, panel, 0.5, where="runs_in_a_sandbox" if index.COMPONENTS[name].get("model_code") else None) for name, panel in quick.items()}
        (self.work / "given.json").write_text(json.dumps({"what": what, "setups": self.setups, "job": JOB, "reports": reports}))
        (self.work / "home").mkdir(exist_ok=True)
        done = subprocess.run([sys.executable, "-I", "-B", "-S", "-c", PROBE, str(source or self.source), str(self.work), str(self.work / "given.json")],
                              capture_output=True, text=True, cwd=self.work, timeout=300,
                              env={"HOME": str(self.work / "home"), "INFERGRADE_HARNESS_CACHE_DIR": str(self.work / "cache"), "PATH": "/usr/bin:/bin", **more})
        self.assertEqual(done.returncode, 0, done.stderr[-3000:])
        return json.loads((self.work / "said.json").read_text()), done

    def test_the_copy_has_no_checkout_and_runs_the_index_by_hand_and_as_a_job(self):
        self.assertFalse((self.resources / "scripts").exists() or (self.resources / ".git").exists() or (self.resources / "python").exists())
        said, done = self.probe("run")
        # Everything came from the copy: Runner's root is the app's resources, and no module of the package was read from the repository.
        self.assertEqual((said["root"], said["path"][0]), (str(self.resources), str(self.source)))
        self.assertIn(str(self.source / "infergrade"), said["modules"])
        self.assertFalse([folder for folder in said["modules"] if not folder.startswith(str(self.source / "infergrade"))])
        self.assertFalse([entry for entry in said["path"] if str(ROOT) in entry])
        self.assertEqual((said["missing"], said["not_carried"]), ([], None))
        # The command: describe, plan, run and report, with the tier's benchmarks asked in the index's order.
        self.assertEqual((said["describe"], said["plan"], said["run"], said["report"]), (0, 0, 0, 0))
        self.assertIn("%s (released)" % index.INDEX, done.stdout)
        left = [name for name in said["tiers"]["quick"] if said["components"][name].get("needs_customer")]  # the stand-in machine has no room for a second model
        expected = [said["tiers"]["quick"][name] for name in said["order"] if name in said["tiers"]["quick"] and name not in left]
        self.assertEqual((said["by_hand"], said["as_a_job"]), (expected, expected))
        by_hand = json.loads((self.work / "by-hand" / "index-report.json").read_text())
        self.assertEqual((by_hand["version"], by_hand["index"]["index"], by_hand["setup"]["tier"], by_hand["index"]["value"] is None), (said["version"], index.INDEX, "quick", False))
        self.assertEqual(by_hand["setup"]["commit"], "v" + __version__)  # what an installed Runner is, where a checkout says its commit
        self.assertEqual({one["commit"] for one in by_hand["components"] if one.get("answered")}, {"v" + __version__})
        for name in ("index-report.txt", "index-report.html", "index-run.json"):
            self.assertTrue((self.work / "by-hand" / name).is_file(), name)
        self.assertIn("Runner    v" + __version__, (self.work / "by-hand" / "index-report.txt").read_text())
        # The job: claimed with the offer, run in its own folder, and its report sent as the run wrote it.
        self.assertEqual(said["job"], {"claimed": True, "job_id": "job-00000001", "status": "completed", "stop": False})
        self.assertEqual(said["sent"], {**json.loads((self.work / "state" / "job-00000001" / "index" / "index-report.json").read_text()), "publishable": False})
        self.assertEqual((said["sent"]["setup"]["commit"], said["sent"]["setup"]["model"]["sampler"], said["sent"]["index"]["index"]), ("v" + __version__, JOB["sampler"], JOB["index"]))
        # This kind of machine has a server in the pinned build, so the copy offers the index. One without is in the test after this.
        self.assertIsNone(said["why_not_offered"])
        self.assertIn(index_job.JOB_TYPE, said["types"])
        options = said["claim"]["capability_index"].pop("options")  # the copy carries the panel of every batch
        self.assertEqual((options["batch"], options["slots"], options["model_fetch"], sorted(options["builtin_models"])), (10, 16, False, sorted(index.MODELS)))
        machine = ("free_disk_bytes", "memory_bytes", "model_memory_bytes", "machine")  # `offer` alone was given no folder, and the probe replaced the memory after it
        self.assertEqual({key: value for key, value in said["offer"]["capability_index"].pop("options").items() if key not in machine},
                         {key: value for key, value in options.items() if key not in machine})
        self.assertEqual(said["claim"]["capability_index"], {"report_format": index.VERSION, "indexes": {index.INDEX: {"protocol": "reference_v1", "tiers": list(index.TIERS)}, OLDER["index"]: {"protocol": "reference_v1", "tiers": list(OLDER["tiers"])}},
                                                             "setups": {"small-q4": {}}, "definitions": said["claim"]["capability_index"]["definitions"]})
        self.assertEqual({name: one["sha256"] for name, one in said["claim"]["capability_index"]["definitions"].items()}, {index.INDEX: index.DEFINITION["sha256"], OLDER["index"]: OLDER["sha256"]})
        self.assertEqual(said["sent"]["version"], said["claim"]["capability_index"]["report_format"])  # the report is in the format the claim named
        self.assertEqual(said["offer"], {"capability_index": said["claim"]["capability_index"]})
        self.assertNotIn(str(self.resources), json.dumps(said["sent"]))  # no folder of the installed Runner in what is sent

    def test_a_copy_whose_pinned_build_has_no_server_for_this_machine_offers_no_index_and_says_why(self):
        without = self.work / "Without" / "Resources"
        shutil.copytree(self.resources, without)
        place = without / llama_cpp_builds.TABLE
        table = json.loads(place.read_text())
        table["builds"][table["current"]]["archives"] = {}  # the earlier builds keep theirs, and no run fetches one of those
        place.write_text(json.dumps(table))
        said, _ = self.probe("offer", without / "runner-core/src")
        self.assertEqual((said["root"], said["not_carried"]), (str(without), None))  # nothing else is missing
        self.assertEqual((said["types"], said["offer"]), (["endpoint-performance", "public-benchmark"], {}))
        self.assertIn("the pinned llama.cpp build, %s, has no server for this kind of machine yet" % table["current"], said["why_not_offered"])

    def test_a_copy_that_lacks_a_file_of_a_tier_says_so_and_offers_no_index(self):
        lacking = self.work / "Lacking" / "Resources"
        shutil.copytree(self.resources, lacking)
        (lacking / files.LANE / "panels" / (index.TIERS["standard"]["ifbench"] + ".json")).unlink()
        said, done = self.probe("refusal", lacking / "runner-core/src")
        self.assertEqual((said["root"], said["not_carried"], said["describe"]), (str(lacking), index_job.NOT_CARRIED, 2))
        self.assertEqual(said["missing"], [files.LANE + "panels/%s.json" % index.TIERS["standard"]["ifbench"]])
        self.assertEqual((said["types"], said["offer"], said["job"]), (["endpoint-performance", "public-benchmark"], {}, index_job.NOT_CARRIED))
        self.assertEqual(said["other_commands"], "experimental-setup")
        self.assertIn("capability index: %s" % index_job.NOT_CARRIED, done.stderr)

    def test_an_install_laid_out_as_the_linux_installer_lays_it_out_runs_and_is_still_no_checkout(self):
        # scripts/install.sh unpacks the repository's files into runner/, and starts the package there with INFERGRADE_RUNNER_ROOT naming that folder.
        runner = self.work / "releases" / "0.0.0-abc" / "runner"
        shutil.copytree(self.source, runner / "python/runner-core/src")
        for name in ("schemas", "runtime"):
            shutil.copytree(self.resources / name, runner / name)
        said, done = self.probe("run", runner / "python/runner-core/src", INFERGRADE_RUNNER_ROOT=str(runner))
        self.assertEqual((said["root"], said["not_carried"], said["run"], said["job"]["status"]), (str(runner), None, 0, "completed"))
        self.assertEqual(json.loads((self.work / "by-hand" / "index-report.json").read_text())["setup"]["commit"], "v" + __version__)
        # Also where the folder it is told to read is somebody's checkout: the package is not that checkout's own, so it does not say that commit.
        alone = self.work / "site-packages"
        shutil.copytree(self.source / "infergrade", alone / "infergrade")
        shutil.rmtree(self.work / "by-hand")
        shutil.rmtree(self.work / "state")
        said, done = self.probe("run", alone, INFERGRADE_RUNNER_ROOT=str(ROOT))
        self.assertEqual((said["root"], said["run"], json.loads((self.work / "by-hand" / "index-report.json").read_text())["setup"]["commit"]), (str(ROOT), 0, "v" + __version__))


if __name__ == "__main__":
    unittest.main()
