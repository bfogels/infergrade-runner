"""The files of the shortlist of 29 December 2026 as built-in models: what each entry has to be, without a network and without a model file."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import hashlib
import io
import re
import unittest
from unittest import mock

from infergrade import capability_index as index, capability_index_batches as batches, capability_index_definition as definition, public_harness as lane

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
}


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
        self.assertEqual({name for name in SHORTLIST if "off_settings" in index.MODELS[name].get("reasoning", {})}, {"qwen4-35b-a3b", "qwen4-35b-a3b-q3_k_m", "ternary-bonsai-2.5-27b"})

    def test_the_proof_that_each_is_expected_to_give(self):
        """By the entry alone: two levels or more, or a switch. Flint has neither, and is not said to be a model that does not think."""
        kinds = {name: None if levels is None else "two_documented_levels" if len(levels) > 1 else "on_against_off" for name, (_, _, levels, _) in SHORTLIST.items()}
        for name, kind in kinds.items():
            reasoning = index.MODELS[name].get("reasoning")
            self.assertEqual(None if reasoning is None else "two_documented_levels" if len(reasoning["levels"]) > 1 else "on_against_off" if reasoning["switch"] else "other", kind, name)
            self.assertFalse({"marker", "fixed"} & set(reasoning or {}), name)  # neither was read from a render
        self.assertEqual([name for name, kind in kinds.items() if kind is None], ["flint-1.1", "flint-1.1-ud-q3_k_xl"])
        self.assertIn("its levels not declared", index.level_words(index.asked_to_think(index.load_model("flint-1.1"), None)["thinking"]["level"]))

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

    def test_the_definition_is_the_frozen_one_and_knows_nothing_of_the_list(self):
        self.assertEqual(definition.load()["sha256"], "0202b2b9dcad3517eebe702f6b8a3bbc1003e7fbc35a003216b3f90ddf96fed5")
        text = (index.ROOT / "runtime/capability_index/capability-index-v0.2.json").read_bytes()
        self.assertEqual(hashlib.sha256(text).hexdigest(), definition.load()["sha256"])
        self.assertFalse([name for name in SHORTLIST if name.encode() in text])


if __name__ == "__main__":
    unittest.main()
