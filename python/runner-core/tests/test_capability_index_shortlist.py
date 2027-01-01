"""The files of the shortlist of 29 December 2026, and those listed a day later, as built-in models: what each entry has to be, without a network and without a model file."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import hashlib
import io
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from infergrade import capability_index as index, capability_index_batches as batches, capability_index_definition as definition, capability_index_job as index_job, experimental_jobs, public_harness as lane

LINK = re.compile(r"https://huggingface\.co/[\w.-]+/[\w.-]+/(?:blob|resolve)/[0-9a-f]{40}/[\w./-]+")
# name: bytes, sha256 as Hugging Face lists them, the levels that the maker names, and the level that a run asks at
SHORTLIST = {
    "minico-m2.1-1.7b": (1099628736, "0e6f36d8107d553932ed56c4b5f8d045e5b0981dfc3f20b07569d136f04240db", ["low", "medium", "high"], "high"),
    "sage-a1.5-27b": (17376833728, "5d013bc0a4f2776321fb82e69faea9760121b3133bb4312d6f6ca9ff5f43d92c", ["low", "medium", "xhigh"], "xhigh"),
    "llm-jp-4.2-8b-thinking": (5499921408, "4eed346a5cea7985be814051375852179cfc7f4afbb1ebf5eb30ecea2df6a6ef", ["medium", "high"], "high"),
    "cascade-3-30b-a3b": (24725747968, "03a38c83897fe361cd2f30dd0e53c86dcbe76049191f590ef5c2ab279415501a", [], batches.ON),
    "cascade-3-30b-a3b-q4_0": (18272333056, "5cbf353d79c5ce80c30d2ff8b55024e7f7f0391c7cdf233e061ec053b658c3c9", [], batches.ON),
    "muse-glimmer-1.5-30b": (17306348160, "70c3bdbb72b581b457ec7b53199b9a6411f857f9212faa4c6ae908d302cf3b32", ["low", "medium", "high", "xhigh"], "xhigh"),
    "nanbeige4.3-3b": (2793675360, "13e6af49c47760a4f05cb438ca6d0828ff351f937e9f3fd78ae87a54b23c67d8", [], batches.ON),
    "qwen4-35b-a3b": (37308182816, "e460b427a02773d2efb8f7c267460763333991ef46fb7e6db632894f7a2da3e7", ["low", "high", "xhigh"], "xhigh"),
    "qwen4-35b-a3b-q3_k_m": (29715747104, "e36621e05ecf7f35b40ed0b774fed9a0875f7862956842c3b3cb22fe2899b713", ["low", "high", "xhigh"], "xhigh"),
    "flint-1.1": (23387911136, "fc382a81e3be5b848eb2d38e90037ee334ec3f7ffcaaffef2988f858ca09c637", None, batches.TEMPLATES_OWN),
    "flint-1.1-ud-q3_k_xl": (18544260864, "33a03fc567d6eacfa94445c7f2b6cdd6f08c982e5a653b494b9f72b0647381a3", None, batches.TEMPLATES_OWN),
    "ternary-bonsai-2.5-27b": (7673194848, "84496171ca79d4d33fb45612a2afd8303ec494baf916281023b7dc9cb3b3b9fa", ["medium", "xhigh"], "xhigh"),
    "nemotron-3.5-bolt-e2b": (4094252352, "ca72b685d193c997f7a118aa00d95bf82b6ca69de7b91e540b4b602ac570c014", [], batches.ON),
    # Listed on 30 December 2026.
    "agent-venus-35b-a3b": (36129599648, "51d618c055229bc676eeb3c4f5837daa48d8acd452f167988a327bdc9dd8d3a3", ["low", "high", "xhigh"], "xhigh"),
    "nemochonk-nano-95b-a7b-ud-q2_k_xl": (38325811744, "fd09188dc98e3e33729367362be9d7287440c0c5a727de7b8f621d54efbad329", ["low", "high", "max"], "max"),
    "muse-glimmer-1.5-30b-q3_k_m": (13962543488, "470939b115ebd3f2da574d9af60a678abeea1a20ca9361d55efc34621d51d190", ["low", "medium", "high", "xhigh"], "xhigh"),
    "openfrognano-4b": (2736583328, "f7768dcff3b1ae2db82f111a6d3495a63f0b06811c902ddd1e3f2d3f52717745", [], batches.ON),
    "medgemma-2-26b-a4b": (16392451136, "b2fcdd1cb5c8f7d78b6996969840f0a189575258ebf9c7a27962391a37b722b9", [], batches.ON),
    "medgemma-2-e4b": (5648984352, "dd1faa93f7ad4c163101340870d38a33d16d1006701290d96fc515fe5341da6f", [], batches.ON),
    "apriel-agent-26b-a4b": (17724680544, "39ea0522e219a87daec8baaa0bc93fdf0ea85ec087449459cb6cde83747e0984", [], batches.ON),
    "s5-nano": (2783446688, "c7040c0770c427d06eb22643e41f061a1bc30e267f07dbcad5a9861b4564003b", [], batches.ON),
    # Listed on 1 January 2027: second files of three models above.
    "nanbeige4.3-3b-q8_0": (4434786912, "ce7e36fe9782fbe45d960d3dcca0fce46026b7cffdc7c209ddb8b10b75aad097", [], batches.ON),
    "cascade-3-30b-a3b-q8_0": (33585503488, "82900b52e767786fe6511b198df0c92202a45fbec642801479dcbc16b4f69537", [], batches.ON),
    "nemochonk-nano-95b-a7b-ud-iq2_xxs": (26760020512, "72a642e0b534291b6af359d08813d31d674d33cd0c5312ee035c0dc081b55839", ["low", "high", "max"], "max"),
}
# Each of those, with the files of its model that were listed before it.
SECOND = {"nanbeige4.3-3b-q8_0": ("nanbeige4.3-3b",), "cascade-3-30b-a3b-q8_0": ("cascade-3-30b-a3b", "cascade-3-30b-a3b-q4_0"), "nemochonk-nano-95b-a7b-ud-iq2_xxs": ("nemochonk-nano-95b-a7b-ud-q2_k_xl",)}


class Shortlist(unittest.TestCase):
    def test_each_entry_loads_and_names_its_file_and_its_sources_at_fixed_revisions(self):
        for name, (size, sha256, levels, asked) in SHORTLIST.items():
            with self.subTest(name):
                model = index.load_model(name)
                self.assertEqual((model["bytes"], model["sha256"], len(sha256)), (size, sha256, 64))
                self.assertRegex(model["sha256"], r"^[0-9a-f]{64}$")
                self.assertTrue(model["url"].endswith("/" + model["file"]) and "/resolve/" in model["url"])
                self.assertRegex(model["label"], r"^[a-z0-9][a-z0-9._-]{0,63}$")
                links = [model["url"], model["sampler"]["source"], *([model["reasoning"]["source"]] if levels is not None else [])]
                self.assertTrue(all(LINK.fullmatch(link) for link in links), links)
                self.assertEqual((model.get("reasoning") or {}).get("levels"), levels)
                thinking = index.asked_to_think(model, None)["thinking"]
                self.assertEqual((thinking["level"], thinking["server"]), (asked, ["--reasoning-effort", asked] if levels else []))
                self.assertIs(thinking["sent"]["enable_thinking"], True)
        self.assertEqual(len({one["sha256"] for one in index.MODELS.values()}), len(index.MODELS))
        self.assertEqual(len({one["label"] for one in index.MODELS.values()}), len(index.MODELS))

    def test_each_sampler_passes_the_lanes_check_with_thinking_and_where_the_maker_has_one_without(self):
        for name in SHORTLIST:
            with self.subTest(name):
                model = index.load_model(name)
                lane._check_sampler(model["sampler"])
                if "off_settings" in model.get("reasoning", {}):
                    off = index.asked_to_think(model, "off")["sampler"]
                    lane._check_sampler(off)
                    self.assertNotEqual(off["settings"], model["sampler"]["settings"])
        self.assertEqual({name for name in SHORTLIST if "off_settings" in index.MODELS[name].get("reasoning", {})}, {"qwen4-35b-a3b", "qwen4-35b-a3b-q3_k_m", "ternary-bonsai-2.5-27b", "s5-nano"})

    def test_the_proof_that_each_is_expected_to_give(self):
        """By the entry alone: two levels or more, or a switch. Flint has neither, and is not said to be a model that does not think."""
        kinds = {name: None if levels is None else "two_documented_levels" if len(levels) > 1 else "on_against_off" for name, (_, _, levels, _) in SHORTLIST.items()}
        for name, kind in kinds.items():
            reasoning = index.MODELS[name].get("reasoning")
            self.assertEqual(None if reasoning is None else "two_documented_levels" if len(reasoning["levels"]) > 1 else "on_against_off" if reasoning["switch"] else "other", kind, name)
            self.assertFalse({"marker", "fixed"} & set(reasoning or {}), name)  # neither was read from a render
        self.assertEqual([name for name, kind in kinds.items() if kind is None], ["flint-1.1", "flint-1.1-ud-q3_k_xl"])
        self.assertIn("its levels not declared", index.level_words(index.asked_to_think(index.load_model("flint-1.1"), None)["thinking"]["level"]))

    # What the templates of these make of thinking off: the level whose prompt it is. The other templates render another prompt than any level.
    NO_OFF = {"minico-m2.1-1.7b": "low", "llm-jp-4.2-8b-thinking": "medium", "muse-glimmer-1.5-30b": "xhigh", "muse-glimmer-1.5-30b-q3_k_m": "xhigh", "nemochonk-nano-95b-a7b-ud-q2_k_xl": "high",
              "nemochonk-nano-95b-a7b-ud-iq2_xxs": "high"}
    ONE_PROMPT = ("flint-1.1", "flint-1.1-ud-q3_k_xl")

    def test_a_model_without_an_off_is_refused_before_anything_is_prepared(self):
        self.assertEqual({name: one["reasoning"]["no_off"] for name, one in index.MODELS.items() if "no_off" in one.get("reasoning", {})}, self.NO_OFF)
        self.assertEqual({name for name, one in index.MODELS.items() if "one_prompt" in one}, set(self.ONE_PROMPT))
        nothing = mock.Mock(side_effect=AssertionError("nothing is prepared"))
        with tempfile.TemporaryDirectory() as folder:
            source = "https://huggingface.co/some/model/blob/%s/README.md" % ("a" * 40)
            for name, level in [*self.NO_OFF.items(), *((name, None) for name in self.ONE_PROMPT)]:
                # By its name, by its digest in a model file, and as a local copy with another name. The copy is a stand-in as long as the file, whose digest is given for it.
                copy, digest = Path(folder) / (name + "-alias.gguf"), Path(folder) / (name + "-model.json")
                with copy.open("wb") as handle:
                    handle.truncate(index.MODELS[name]["bytes"])
                digest.write_text(json.dumps({"label": "mine", "path": str(copy), "sha256": index.MODELS[name]["sha256"], "sampler": index.MODELS[name]["sampler"]}))
                does = "it asks at %s" % level if level else "its prompt is the same with thinking on and off"
                for way, words in (("name", ("--model", name)), ("digest", ("--model", str(digest))), ("alias", ("--model", str(copy), "--sampler", "temperature=0.6", "--sampler-source", source))):
                    for command in ("plan", "run"):
                        out, place = io.StringIO(), Path(folder) / "output"
                        with self.subTest((name, way, command)), mock.patch.object(index, "accelerator", lambda: "metal"), mock.patch.object(index, "prepare", nothing), mock.patch.object(index, "server_files", nothing), \
                                mock.patch.object(index, "model_file", nothing), mock.patch.object(index, "sha256_of", lambda path: index.MODELS[name]["sha256"]), contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):  # noqa: B023
                            self.assertEqual(index.main([command, *words, "--thinking", "off", "--output", str(place)]), 2)
                        self.assertIn("this model's template has no off: %s. --thinking takes highest" % does, out.getvalue())
                        self.assertNotIn("thinking off", out.getvalue())
                        self.assertFalse(place.exists())
                    with mock.patch.object(index, "sha256_of", lambda path: index.MODELS[name]["sha256"]):  # noqa: B023
                        model = index.load_model(words[1], *(words[3], words[5]) if way == "alias" else ())
                    self.assertEqual(index.asked_to_think(model, None)["thinking"]["level"], SHORTLIST[name][3])  # the highest is what it was
            for name, level in self.NO_OFF.items():
                takes = ", ".join(["highest", *SHORTLIST[name][2]])
                for command in ("plan", "run"):
                    for more in (("--thinking-levels", ",".join(SHORTLIST[name][2]), "--thinking-source", source),):  # naming the levels by hand gives the file no off
                        out, place = io.StringIO(), Path(folder) / name
                        with self.subTest((name, command, more)), mock.patch.object(index, "accelerator", lambda: "metal"), mock.patch.object(index, "prepare", nothing), mock.patch.object(index, "server_files", nothing), \
                                mock.patch.object(index, "model_file", nothing), contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                            self.assertEqual(index.main([command, "--model", name, "--thinking", "off", "--output", str(place), *more]), 2)
                        self.assertIn("this model's template has no off: it asks at %s. --thinking takes %s\n" % (level, takes), out.getvalue())
                        self.assertFalse(place.exists())
                with self.assertRaisesRegex(index.IndexError_, r"has no level ultra. --thinking takes %s$" % takes):
                    index.asked_to_think(index.load_model(name), "ultra")  # no listed model has this one

    def test_the_others_keep_their_off_with_the_makers_sampler_for_it(self):
        for name, one in index.MODELS.items():
            if name in self.NO_OFF or name in self.ONE_PROMPT:
                continue
            with self.subTest(name):
                asked = index.asked_to_think(index.load_model(name), "off")
                self.assertEqual((asked["thinking"]["level"], asked["thinking"]["sent"], asked["sampler"]["settings"]), ("off", {"enable_thinking": False}, one["reasoning"].get("off_settings") or one["sampler"]["settings"]))

    def test_plan_and_the_report_say_what_flint_and_llm_jp_are(self):
        def planned(name):
            out = io.StringIO()
            with mock.patch.object(index, "accelerator", lambda: "metal"), contextlib.redirect_stdout(out):
                self.assertEqual(index.main(["plan", "--model", name]), 0)
            return out.getvalue()
        for name in self.ONE_PROMPT:
            self.assertIn("NOT CONFIRMED for this file, so a run of it cannot count as a reference run. It is confirmed once the prompt that the pinned server renders from this very file is in Runner's entry\n", planned(name))
        words, model = "the maker's evaluation settings, because its card recommends no sampler", index.MODELS["llm-jp-4.2-8b-thinking"]
        self.assertIn("Sampler   %s: temperature 0.8, top p 1.0, top k 64\n" % words, planned("llm-jp-4.2-8b-thinking"))
        setup = {"model": {"sha256": model["sha256"], "sampler": model["sampler"]}, "reasoning": {"level": "high"}}
        self.assertEqual(index.evidence.way_words(setup), "thinking at high effort, " + words)
        setup["model"]["sampler"] = {"settings": {"temperature": 0.1}}
        self.assertEqual(index.evidence.way_words(setup), "thinking at high effort, the makers' sampler")
        self.assertNotIn("evaluation settings", planned("sage-a1.5-27b"))

    def test_the_entry_can_say_it_only_with_one_of_its_levels(self):
        held = index.MODELS["minico-m2.1-1.7b"]["reasoning"]
        for wrong in ("none", "max", True, None):
            self.assertIn("reasoning.no_off", index.reasoning_problem({**held, "no_off": wrong}))
        self.assertIn("reasoning.no_off", index.reasoning_problem({**held, "off_settings": {"temperature": 0.7}}))

    def test_a_job_cannot_ask_for_off_and_is_asked_at_the_highest_level(self):
        examples = json.loads((Path(__file__).parent / "experimental_jobs_v1.examples.json").read_text())
        job = next(one for one in examples["valid"] if one["type"] == index_job.JOB_TYPE and "setup" in one)
        experimental_jobs.validate_job(job)
        with self.assertRaises(experimental_jobs.JobError):
            experimental_jobs.validate_job({**job, "thinking": "off"})
        for name in (*self.NO_OFF, *self.ONE_PROMPT):
            words, model = index_job.arguments(job, {"model": index.MODELS[name]}, Path("/jobs/one"), None)
            self.assertNotIn("--thinking", words)
            self.assertEqual(index.asked_to_think(model, None)["thinking"]["level"], SHORTLIST[name][3])
            with self.assertRaisesRegex(index.IndexError_, "has no off"):  # and what the job runs would refuse it
                index.asked_to_think(model, "off")

    def test_the_run_finds_out_by_the_prompts_where_an_entry_does_not_say_it(self):
        """The templates, as far as a level goes: (what off asks at, what no level asks at)."""
        for name, (off, default) in {"minico-m2.1-1.7b": ("low", "medium"), "llm-jp-4.2-8b-thinking": ("medium", "medium"), "muse-glimmer-1.5-30b": ("xhigh", "xhigh"), "sage-a1.5-27b": (None, "xhigh")}.items():
            def http(url, payload=None, timeout=10):
                if not url.endswith("/apply-template"):
                    raise OSError("nothing else is asked here")
                given = payload.get("chat_template_kwargs", {})
                level = given.get("reasoning_effort", default) if given.get("enable_thinking", True) else off
                return {"prompt": "<effort=%s>" % level if level else "<no thinking>"}
            model = {key: value for key, value in index.MODELS[name].items() if key != "sha256"}
            model["reasoning"] = {key: value for key, value in model["reasoning"].items() if key != "no_off"}
            held = index.asked_to_think(model, "off")["thinking"]
            request = {"protocol": "reference_v1", "thinking": "off", "server": {"mode": "managed", "context_tokens": 1, "gpu_layers": 0, "reasoning_levels": held["levels"]}}
            with self.subTest(name), mock.patch.object(lane, "_http_json", http), mock.patch.object(lane.time, "sleep"):
                seen = lane.observe_server("http://127.0.0.1:1", request, None)
                said = lane.setting_problem(request, {**seen, "context_tokens_per_slot": 1, "slots": 1, "chat_template_sha256": "x"})
                self.assertEqual(said, "this model's template has no off: it asks at %s" % off if off else None)

    def test_a_file_given_by_its_path_is_known_by_its_digest_also_without_levels(self):
        for name in ("sage-a1.5-27b", "flint-1.1"):
            listed = index.MODELS[name]
            with mock.patch.object(index, "_load_model", return_value={"label": "any", "path": "/m.gguf", "sha256": listed["sha256"], "sampler": listed["sampler"]}):
                self.assertEqual(index.load_model("/m.gguf").get("reasoning"), listed.get("reasoning"))

    def test_plan_works_for_each_and_fetches_nothing(self):
        nothing = mock.Mock(side_effect=AssertionError("a plan fetches nothing"))
        for kind in ("metal", "cuda"):
            for name, (size, *_) in SHORTLIST.items():
                out = io.StringIO()
                with self.subTest((kind, name)), mock.patch.object(index, "accelerator", lambda: kind), mock.patch.object(index, "runtime_pin", lambda _kind: {"sha256": "0" * 64, "size_bytes": 1}), \
                        mock.patch.object(index, "fetch", nothing), mock.patch.object(index.urllib.request, "urlopen", nothing), mock.patch.object(index, "docker_ready", lambda: False), \
                        mock.patch.object(index.escalate, "free_gpu_mib", lambda: 24000.0), contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                    code = index.main(["plan", "--model", name])
                said = out.getvalue()
                self.assertEqual(code, 0, said)
                self.assertIn("%s, tier Standard, on %s" % (index.MODELS[name]["label"], kind), said)
                self.assertIn("the model (%.1f GB)" % (size / 1e9), said)
                self.assertIn("Reasoning ", said)

    def test_a_second_file_of_a_model_differs_in_the_file_alone(self):
        for one, other in (("muse-glimmer-1.5-30b", "muse-glimmer-1.5-30b-q3_k_m"), ("qwen4-35b-a3b", "qwen4-35b-a3b-q3_k_m"), ("cascade-3-30b-a3b", "cascade-3-30b-a3b-q4_0")):
            with self.subTest(other):
                self.assertEqual({key for key in index.MODELS[one] if index.MODELS[one][key] != index.MODELS[other][key]}, {"label", "file", "bytes", "sha256", "url"})
                self.assertEqual(*(index.MODELS[name]["url"].rpartition("/")[0] for name in (one, other)))  # of one revision of one repository

    def test_the_25_entries_from_before_the_second_files_are_what_they_were(self):
        before = {name: one for name, one in index.MODELS.items() if name not in SECOND}
        self.assertEqual(len(before), 25)
        self.assertEqual(hashlib.sha256(json.dumps(before, sort_keys=True, separators=(",", ":")).encode()).hexdigest(), "f97b64484ef616825a71d8497db3e463aab1d38530b22576e9122d9e10e372bf")
        self.assertEqual(set(index.MODELS) - set(before), set(SECOND))

    def test_a_second_file_is_asked_as_the_file_of_its_model_that_was_listed_before_it(self):
        for name, siblings in SECOND.items():
            for sibling in siblings:
                with self.subTest(name, sibling=sibling):
                    one, other = index.load_model(name), index.load_model(sibling)
                    self.assertEqual({key for key in {*one, *other} if one.get(key) != other.get(key)}, {"label", "file", "bytes", "sha256", "url"})
                    self.assertEqual(one["url"].rpartition("/")[0], other["url"].rpartition("/")[0])  # of one revision of one repository
                    self.assertEqual(index.asked_to_think(one, None), {**index.asked_to_think(other, None), **{key: value for key, value in index.asked_to_think(one, None).items() if key in ("label", "file", "bytes", "sha256", "url")}})
                    self.assertEqual(*(lane.sampler({"protocol": index.PROTOCOL, "sampler": model["sampler"]}) for model in (one, other)))

    def test_the_second_nemochonk_is_asked_at_max_and_not_at_its_templates_default(self):
        """The header of the file has its card's sampler, and its template asks at high where nobody names a level. The entry names max, as the one of the file listed before it."""
        model = index.load_model("nemochonk-nano-95b-a7b-ud-iq2_xxs")
        self.assertEqual(model["sampler"]["settings"], {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005})
        thinking = index.asked_to_think(model, None)["thinking"]
        self.assertEqual((thinking["level"], thinking["server"], model["reasoning"]["no_off"]), ("max", ["--reasoning-effort", "max"], "high"))

    def test_the_definition_is_the_frozen_one_and_knows_nothing_of_the_list(self):
        self.assertEqual(definition.load()["sha256"], "0202b2b9dcad3517eebe702f6b8a3bbc1003e7fbc35a003216b3f90ddf96fed5")
        text = (index.ROOT / "runtime/capability_index/capability-index-v0.2.json").read_bytes()
        self.assertEqual(hashlib.sha256(text).hexdigest(), definition.load()["sha256"])
        self.assertFalse([name for name in SHORTLIST if name.encode() in text])


if __name__ == "__main__":
    unittest.main()
