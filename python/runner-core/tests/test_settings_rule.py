"""The settings rule, v1: its vectors, that it is the same every time, that no document can make it fail, and that no run uses it.

No network, model or server. The vectors in schemas/settings_rule/v1/ carry their documents.
"""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import ast
import base64
import copy
import decimal
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from infergrade import capability_index as index, capability_index_job as index_job, public_harness as lane, settings_rule as rule
from infergrade import contracts
from infergrade.contracts import export_contract_bundle, load_contract_manifest, settings_rule_files
from infergrade.json_schema_subset import validate_json_schema

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "python/runner-core/src/infergrade"
VECTORS = ROOT / "schemas/settings_rule/v1"
SCHEMA = VECTORS / "vectors.schema.json"
DEFINITION = ROOT / "runtime/capability_index/capability-index-v0.2.json"
F, U, D = "1" * 40, "2" * 40, "d" * 64
LEVELS_TEMPLATE = "{%- if reasoning_effort not in ['low', 'high'] %}{{- raise_exception('no such effort') }}{%- endif %}{{- reasoning_effort }}{{- messages }}"


def expand(value, documents):
    """A document of a vector file as `resolve` takes it: text, bytes or None."""
    if isinstance(value, dict):
        if set(value) == {"document"}:
            return documents[value["document"]]["text"]
        if set(value) == {"base64"}:
            return base64.b64decode(value["base64"])
        if "repeat" in value:
            return value.get("before", "") + value["repeat"] * value["times"] + value.get("after", "")
    return value


def places(given):
    """Each place of an input that holds a document, as (the mapping, its key)."""
    found = []
    if isinstance(given, dict):
        if isinstance(given.get("file"), dict) and "template" in given["file"]:
            found.append((given["file"], "template"))
        upstream = given.get("upstream")
        if isinstance(upstream, dict):
            if "generation_config" in upstream:
                found.append((upstream, "generation_config"))
            if isinstance(upstream.get("templates"), list):
                found.extend((one, "text") for one in upstream["templates"] if isinstance(one, dict) and "text" in one)
    return found


def loaded(case, documents):
    given = copy.deepcopy(case["input"])
    for holder, key in places(given):
        holder[key] = expand(holder[key], documents)
    return given


def vector_files():
    return {path.name: json.loads(path.read_text(encoding="utf-8")) for path in sorted(VECTORS.glob("*.json")) if path != SCHEMA}


def cases():
    """Every case of every vector file, with the documents of its file."""
    return [(case, held["documents"]) for held in vector_files().values() for case in held["cases"]]


def written(result):
    return json.dumps(result, sort_keys=True, allow_nan=False)


def a_file(**changes):
    """An input of the right shape: another publisher's file of maker/Model, whose config, template and header say the same."""
    given = {"file": {"repository": "quantizer/Model-GGUF", "revision": F, "path": "Model-Q4_K_M.gguf", "sha256": D, "sampling": {"general.sampling.temp": 0.7}, "template": LEVELS_TEMPLATE, "template_from": "header"},
             "lineage": [{"repository": "quantizer/Model-GGUF", "base_model": ["maker/Model"], "tags": ["base_model:quantized:maker/Model"]}, {"repository": "maker/Model", "base_model": None, "tags": []}],
             "upstream": {"revision": U, "generation_config": '{"temperature": 0.7}', "templates": [{"path": "chat_template.jinja", "text": LEVELS_TEMPLATE}]}}
    for key, value in changes.items():
        top, _, inner = key.partition("__")
        if inner:
            given[top][inner] = value
        else:
            given[top] = value
    return given


class VectorTests(unittest.TestCase):
    def test_the_module_passes_every_vector(self):
        ran = 0
        for case, documents in cases():
            with self.subTest(case=case["name"]):
                given = loaded(case, documents)
                if case.get("refused"):
                    with self.assertRaises(rule.SettingsRuleError):
                        rule.resolve(given)
                else:
                    self.assertEqual(written(rule.resolve(given)), written(case["expected"]))
                ran += 1
        self.assertGreaterEqual(ran, 300)

    def test_every_vector_file_fits_the_schema_and_names_this_rule(self):
        schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
        document = {"$ref": "#/$defs/document", "$defs": schema["$defs"]}
        names = []
        for name, held in vector_files().items():
            with self.subTest(file=name):
                self.assertEqual(validate_json_schema(held, schema, SCHEMA), [])
                self.assertEqual(held["settings_rule"], rule.RULE)
                used = set()
                for case in held["cases"]:
                    names.append(case["name"])
                    for holder, key in places(case["input"]):
                        if not case.get("refused"):
                            self.assertEqual(validate_json_schema(holder[key], document, SCHEMA), [], case["name"])
                        if isinstance(holder[key], dict) and "document" in holder[key]:
                            self.assertIn(holder[key]["document"], held["documents"], case["name"])
                            used.add(holder[key]["document"])
                self.assertEqual(used, set(held["documents"]), "a document that no case uses")
        self.assertEqual(len(names), len(set(names)), "a name stands twice")

    def test_the_vector_files_are_plain_json(self):
        def refuse(text):
            raise ValueError(text)

        for path in sorted(VECTORS.glob("*.json")):
            with self.subTest(file=path.name):
                text = path.read_text(encoding="utf-8")
                json.loads(text, parse_constant=refuse)  # no NaN and no infinity
                self.assertTrue(text.isascii() and text.endswith("\n"))

    def test_every_outcome_and_every_rule_has_a_vector(self):
        expected = [case["expected"] for case, _ in cases() if "expected" in case]
        covered = {word for case, _ in cases() for word in case["covers"]}
        self.assertEqual({one["sampler"]["step"]: one["sampler"]["outcome"] for one in expected}, {**rule.SAMPLER, None: rule.INVALID})
        self.assertEqual({(one["reasoning"]["step"], one["reasoning"]["outcome"]) for one in expected}, {(step, name) for step, names in rule.REASONING.items() for name in names})
        self.assertEqual({read["outcome"] for one in expected for read in one["reasoning"]["templates"]}, {"declared_levels", "switch", *rule.TEMPLATE_DEFAULT_REASONS})
        self.assertEqual({mark for one in expected for mark in one["marks"]}, set(rule.MARKS))
        self.assertEqual({(one["kind"], one["index"]) for one in expected}, {("makers", rule.INDEX_MAKERS), ("file", rule.INDEX_OTHER), ("default", rule.INDEX_OTHER), ("invalid", None)})
        self.assertEqual({one["upstream"]["found_by"] for one in expected}, {"card", "same_owner_name", "itself"})
        self.assertEqual({one["upstream"]["maker_row"] for one in expected}, {None, "owner_of_upstream", "original_publication"})
        self.assertEqual({one["exception"] for one in expected}, {None, "digest", "mapping"})
        self.assertEqual({one["reasoning"]["file_template"] for one in expected}, {None, *rule.TEMPLATE_FROM})
        self.assertEqual({read["levels_by"] for one in expected for read in one["reasoning"]["templates"]}, {None, "list", "mapping"})
        self.assertEqual({state for one in expected for state in one["sampler"]["sources"].values()}, set(rule.SOURCE_STATES))
        self.assertEqual({one["reasoning"]["asked"] for one in expected}, {"on", "template_default", *rule.LEVELS} - {"minimal", "low"})  # the lowest two are never the highest of two
        # Each reason for which a source is not used, wherever it can arise.
        reasons = {":".join(part for part in note.split(":") if "." not in part and "/" not in part and part not in {**dict(rule.CONFIG_FIELDS), "do_sample": 0}) for one in expected for note in one["notes"]}
        values = ("null", "not_a_number", "out_of_range", "more_than_three_decimals")
        self.assertEqual(reasons, {
            *("maker_config:" + why for why in ("too_large", "not_utf8", "too_deep", "duplicate_key", "not_json", "not_an_object", "do_sample_false", "do_sample_not_boolean", "no_temperature", "not_the_makers",
                                               "not_a_whole_number", *values)),
            *("file_header:" + why for why in ("no_temperature", "differs_from_maker_config", *values)),
            *("maker_template:" + why for why in ("not_read", "too_large", "not_utf8", "empty", "too_deep", "duplicate_key", "not_json", "not_an_object", "no_chat_template", "several_one_folder_down", "not_the_makers")),
            *("file_template:" + why for why in ("too_large", "not_utf8", "empty"))})
        for word in ("conflict_config_before_header", "conflict_templates", "maker_row", "maker_template_order", "top_k_minus_one", "three_decimals", "absent_source", "invalid_source", "effective_in_full", "exact_number",
                     "guard_list", "guard_mapping", "guard_resets", "guard_governs", "selector_alias", "straight", "copy", "level_order", "switch_not_operative", "file_template_from", "exception_digest",
                     "exception_mapping", "exception_none", "probe", "control", "step0_followed", "step0_unreadable", "refused", "look_alike", "hostile_size", "hostile_depth", "hostile_json", "hostile_encoding", "hostile_control",
                     "hostile_number", "hostile_duplicate", "hostile_type", "hostile_time", "hostile_card", "listed", "listed_if_header", "listed_entry", "listed_edit"):
            self.assertIn(word, covered)

    def test_what_the_reviewers_found_wrong_in_the_first_reader_is_held_by_name(self):
        """Each counter-example and control of the two reviews is a vector of this name with this outcome. `settings_invalid` is the sampler's, the others are the reasoning's."""
        named = {case["name"]: case["expected"] for case, _ in cases() if "expected" in case}
        for name, outcome in (
                ("probe_tone_beside_a_bare_selector", "free_form"), ("probe_a_list_on_tone", "free_form"), ("probe_size_tested_after_printing_the_selector", "free_form"),
                ("probe_equality_with_low_high_and_turbo", "not_exhaustive"), ("probe_xhigh_after_a_membership_branch", "not_exhaustive"), ("r3_unknown_level", "unknown_level"),
                ("r3_not_exhaustive_words_become_another", "not_exhaustive"), ("r3_not_exhaustive_words_or_numbers", "not_exhaustive"), ("r3_unknown_level_beside_real_levels", "unknown_level"),
                ("control_reset_outside_the_set", "not_exhaustive"), ("control_later_high_to_low_rewrite", "selector_rebound"), ("control_quoted_switch_text", "no_selector"),
                ("control_forced_low_before_the_guard", "selector_rebound"), ("control_inverted_mapping_before_the_guard", "selector_rebound"), ("control_swap_by_branches_before_the_guard", "selector_rebound"),
                ("control_guard_only_in_an_elif_after_a_use", "guard_bypassed"), ("control_forced_enable_thinking_false", "switch_rebound"), ("control_same_owner_name_without_a_row", "no_maker_template"),
                ("r3_selector_rebound_through_a_mapping_into_another_name", "selector_rebound"), ("r3_selector_rebound_by_branches_into_another_name", "selector_rebound"),
                ("control_copy_set_to_another_level", "selector_rebound"), ("control_copy_swapped_by_a_mapping", "selector_rebound"), ("control_inline_mapping_get_after_the_guard", "selector_rebound"),
                ("r3_copy_set_to_off_where_thinking_may_be_on", "selector_rebound"), ("r3_copy_set_to_a_level_where_thinking_is_off", "selector_rebound"),
                ("listed_qwen4_35b_a3b_q4_k_m_if_its_header_swapped_the_levels_by_a_condition", "templates_disagree"), ("listed_qwen4_35b_a3b_q4_k_m_if_its_header_swapped_the_levels_by_a_mapping", "templates_disagree"),
                ("r3_selector_rebound_where_thinking_is_off", "selector_rebound"), ("r3_guard_bypassed", "guard_bypassed"), ("r3_file_template_not_read_levels", "file_template_not_read"),
                ("r3_file_template_not_read_switch", "file_template_not_read"), ("r3_no_maker_template_file_declares", "no_maker_template")):
            with self.subTest(case=name):
                self.assertEqual((named[name]["reasoning"]["outcome"], named[name]["reasoning"]["level"], named[name]["reasoning"]["asked"]), (outcome, None, "template_default"))
                self.assertIn("template_default_thinking", named[name]["marks"])
        for name in ("invalid_config_do_sample_false", "invalid_config_top_p_1_5", "invalid_config_top_p_1_0001", "invalid_config_top_k_minus_two", "invalid_config_top_k_minus_seven",
                     "control_top_p_1_0000001", "control_top_p_null", "control_do_sample_false_without_temperature", "control_top_k_minus_two_without_temperature",
                     "control_top_p_1_0000000000000001", "control_top_k_just_below_minus_one", "control_min_p_minus_1e_minus_500", "control_top_k_1_00000000000000001",
                     "exact_top_p_wrong_3", "exact_repetition_penalty_wrong_1", *("exact_%s_wrong_%d" % (field, place) for field in dict(rule.CONFIG_FIELDS) for place in (1, 2, 3))):
            with self.subTest(case=name):
                self.assertEqual((named[name]["sampler"]["outcome"], named[name]["sampler"]["settings"], named[name]["sampler"]["effective"], named[name]["kind"], named[name]["index"]), ("settings_invalid", None, None, "invalid", None))
                self.assertEqual(named[name]["sampler"]["sources"]["maker_config"], "invalid")
        self.assertEqual(named["s1_top_k_minus_one_is_zero"]["sampler"]["settings"]["top_k"], 0)
        # However a valid value is written, it is that value.
        self.assertEqual(named["exact_scientific_notation"]["sampler"]["settings"], {"temperature": 0.7, "top_p": 0.95, "top_k": 20, "min_p": 0.05})
        self.assertEqual(named["exact_trailing_zeros"]["sampler"]["settings"], {"temperature": 0.7, "top_p": 0.95, "top_k": 20, "repeat_penalty": 1.1})
        self.assertEqual(named["exact_top_k_minus_one_written_with_a_fraction"]["sampler"]["settings"], {"temperature": 1.0, "top_p": 1.0, "top_k": 0})
        for field in dict(rule.CONFIG_FIELDS):  # each of the five settings, written otherwise, is the same sampler
            for place in (1, 2, 3):
                self.assertEqual(named["exact_%s_right_%d" % (field, place)]["sampler"]["outcome"], "maker_config", (field, place))
        self.assertEqual((named["exact_header_holds_0_95"]["sampler"]["settings"]["top_p"], named["exact_header_holds_0_9499"]["sampler"]["outcome"]), (0.95, "settings_invalid"))
        # What must still count, so that the rule is of use: a straight name, a default for input that was not sent, and the switch with such a default.
        for name, outcome in (("control_straight_alias", "declared_levels"), ("control_default_for_absent_input", "declared_levels"), ("control_default_kept_where_sent", "declared_levels"),
                              ("control_same_owner_name_with_a_row", "declared_levels"), ("r1_levels_looked_up_in_numbers", "declared_levels"), ("control_copy_with_off_where_thinking_is_switched_off", "declared_levels"),
                              ("r1_off_under_a_test_that_thinking_is_off", "declared_levels"), ("r1_copy_guarded_and_used", "declared_levels"), ("r1_inline_mapping_to_numbers", "declared_levels"),
                              ("listed_qwen4_35b_a3b_q4_k_m_if_its_header_says_the_same", "declared_levels"), ("listed_agent_venus_35b_a3b_q4_k_m_if_its_header_says_the_same", "declared_levels"),
                              ("r1_guard_whose_every_branch_raises", "declared_levels"), ("r2_switch_with_a_default_for_absent_input", "switch")):
            with self.subTest(case=name):
                self.assertEqual((named[name]["reasoning"]["outcome"], named[name]["marks"], named[name]["kind"]), (outcome, [], "makers"))
        for name, sampler in (("s3_self_resolved_repository", "file_header"), ("s2_self_resolved_repository_with_a_maker_row", "maker_file"), ("s3_same_account_rehost_of_another_makers_model", "file_header"),
                              ("exception_renamed_alias_of_a_listed_digest", "exception"), ("exception_new_mirror_of_a_listed_digest", "exception"), ("exception_not_for_a_retune_that_claims_the_parent", "maker_config"),
                              ("beside_listed_loyal_6gb", "maker_config"), ("listed_qwen4_35b_a3b_q4_k_m_with_its_reviewed_entry", "exception"), ("listed_qwen4_35b_a3b_q3_k_m_with_its_reviewed_entry", "exception")):
            with self.subTest(case=name):
                self.assertEqual(named[name]["sampler"]["outcome"], sampler)

    def test_the_same_owners_name_locates_an_upstream_and_makes_nothing_a_makers(self):
        named = {case["name"]: case["expected"] for case, _ in cases() if "expected" in case}
        without, with_row = named["control_same_owner_name_without_a_row"], named["control_same_owner_name_with_a_row"]
        self.assertEqual((without["upstream"]["found_by"], without["sampler"]["outcome"], without["sampler"]["sources"]["maker_config"], without["kind"], without["marks"]),
                         ("same_owner_name", "file_header", "not_the_makers", "file", ["file_settings", "template_default_thinking"]))
        self.assertEqual((with_row["upstream"]["found_by"], with_row["upstream"]["maker_row"], with_row["sampler"]["outcome"], with_row["reasoning"]["level"]), ("same_owner_name", "owner_of_upstream", "maker_config", "high"))
        for case, _ in cases():  # in every vector: a maker's sampler or a selected level through such an upstream only with a reviewed row for it, or a reviewed entry
            found = case.get("expected")
            if found and found["upstream"]["found_by"] == "same_owner_name" and (found["sampler"]["step"] == "S1" or found["reasoning"]["step"] in ("R1", "R2")):
                self.assertEqual(found["upstream"]["maker_row"], "owner_of_upstream", case["name"])
        # The reviewer's own input: a file of the right shape whose card names no base, and the plain name beside it.
        given = a_file(lineage=[{"repository": "quantizer/Model-GGUF", "base_model": None, "tags": []}])
        alone = rule.resolve(dict(given, same_owner_name="quantizer/Model"))
        self.assertEqual((alone["upstream"]["found_by"], alone["sampler"]["step"], alone["reasoning"]["outcome"], alone["kind"], alone["marks"]),
                         ("same_owner_name", "S3", "no_maker_template", "file", ["file_settings", "template_default_thinking"]))
        row = rule.resolve(dict(given, same_owner_name="quantizer/Model", maker_row={"kind": "owner_of_upstream", "owner": "quantizer", "upstream": "quantizer/Model"}))
        self.assertEqual((row["sampler"]["step"], row["reasoning"]["step"], row["reasoning"]["asked"], row["kind"], row["marks"]), ("S1", "R1", "high", "makers", []))
        carded = rule.resolve(a_file())  # a card that names the upstream as the model this is a quantization of keeps its standing
        self.assertEqual((carded["upstream"]["found_by"], carded["sampler"]["step"], carded["reasoning"]["step"], carded["marks"]), ("card", "S1", "R1", []))

    def test_a_direction_that_a_servers_proof_cannot_see_is_not_declared(self):
        """Two levels swapped before the guard render two different prompts, which is all that a server can show. The reader has to refuse it."""
        swapped = "{% set reasoning_effort={'high':'low','low':'high'}[reasoning_effort] %}{% if reasoning_effort not in ['low','high'] %}{{ raise_exception('other') }}{% endif %}{{ reasoning_effort }}"
        self.assertEqual(lane._took_the_level(lambda chat_template_kwargs: {"low": "rendered_high", "high": "rendered_low"}[chat_template_kwargs["reasoning_effort"]], "rendered_low", "high", ["low", "high"])[0], True)
        found = rule.resolve(a_file(file__template=swapped, upstream__templates=[{"path": "chat_template.jinja", "text": swapped}]))
        self.assertEqual((found["reasoning"]["outcome"], found["reasoning"]["level"], found["reasoning"]["worker_must_send"], found["marks"]), ("selector_rebound", None, None, ["template_default_thinking"]))

    def test_what_is_asked_cannot_be_mistaken(self):
        """A level is named only where it has to be sent, and whatever has to be sent is named: a worker that cannot send it must be refused, not given the template's default."""
        for case, _ in cases():
            reasoning = case.get("expected", {}).get("reasoning")
            if reasoning:
                with self.subTest(case=case["name"]):
                    self.assertEqual(reasoning["worker_must_send"], rule.MUST_SEND[reasoning["asked_as"]])
                    self.assertEqual(reasoning["level"], reasoning["asked"] if reasoning["asked_as"] == "level" else None)
                    self.assertEqual(reasoning["asked_as"] == rule.TEMPLATE_DEFAULT, reasoning["asked"] == rule.TEMPLATE_DEFAULT)
                    self.assertEqual(bool(reasoning["levels"]), reasoning["asked_as"] == "level")
                    self.assertEqual(reasoning["step"] == "R3", "template_default_thinking" in case["expected"]["marks"])
                    if reasoning["step"] in ("R1", "R2"):  # by rule, a level or the switch only where the maker's template and the file's own header both say so
                        self.assertEqual((reasoning["from"], reasoning["file_template"], len(reasoning["templates"])), ("maker_template", "header", 2))

    def test_a_sampler_is_written_in_full_or_not_at_all(self):
        for case, _ in cases():
            sampler = case.get("expected", {}).get("sampler")
            if sampler:
                with self.subTest(case=case["name"]):
                    if sampler["settings"] is None:
                        self.assertEqual((sampler["effective"], sampler["origins"]), (None, {}))
                    else:
                        self.assertEqual(sampler["effective"], rule.as_sent(sampler["settings"]))
                        self.assertEqual(list(sampler["effective"]), list(rule.SAMPLER_RANGES))
                        self.assertEqual(sampler["origins"], {name: sampler["outcome"] if name in sampler["settings"] else "off" for name in rule.SAMPLER_RANGES})
                        self.assertEqual({name: value for name, value in sampler["effective"].items() if name not in sampler["settings"]}, {name: rule.OFF[name] for name in rule.OFF if name not in sampler["settings"]})

    def test_a_copied_document_is_what_it_says_and_only_under_a_licence_that_allows_it(self):
        copied = 0
        for name, held in vector_files().items():
            for key, document in held["documents"].items():
                with self.subTest(file=name, document=key):
                    if document["origin"] == "verbatim":
                        copied += 1
                        self.assertEqual((name, document["license"]), ("listed_models.json", "apache-2.0"))
                        self.assertEqual(hashlib.sha256(document["text"].encode("utf-8")).hexdigest(), document["sha256"])
                    elif document["origin"] == "changed":  # a copied document with one named line put in, and nothing else
                        of = next(one for one in held["documents"].values() if one["origin"] == "verbatim" and one["sha256"] == document["of"]["sha256"])
                        self.assertEqual(({key: of[key] for key in ("repository", "revision", "license")}, of["text"].count(document["before"])), ({key: document["of"][key] for key in ("repository", "revision", "license")}, 1))
                        self.assertEqual(document["text"], of["text"].replace(document["before"], document["inserted"] + document["before"]))
                    else:
                        self.assertIn(document["origin"], ("stand_in", "written"))
        self.assertEqual(copied, 31)

    def test_a_maker_sampler_of_any_vector_is_one_that_a_job_may_carry(self):
        for case, _ in cases():
            sampler = case.get("expected", {}).get("sampler", {})
            if sampler.get("settings") is not None and sampler["step"] != "S4":
                with self.subTest(case=case["name"]):
                    self.assertIsNone(index_job.sampler_problem({"settings": sampler["settings"], "source": sampler["source"]}))


class ListedModelTests(unittest.TestCase):
    """The 28 files that the Runner lists by hand, against the rule alone and against the rule with their entries."""

    def listed(self, cover):
        by_url = {one["url"]: one for one in index.MODELS.values()}
        found = []
        for case, documents in cases():
            if cover in case["covers"]:
                file = case["input"]["file"]
                found.append((case, documents, by_url["%s%s/resolve/%s/%s" % (index.HF, file["repository"], file["revision"], file["path"])]))
        return found

    def test_each_listed_file_has_its_vectors(self):
        for cover in ("listed", "listed_if_header"):
            found = self.listed(cover)
            self.assertEqual(len(found), len(index.MODELS))
            self.assertEqual({entry["sha256"] for _, _, entry in found}, {one["sha256"] for one in index.MODELS.values()})
            self.assertEqual({case["input"]["file"]["sha256"] for case, _, _ in found}, {one["sha256"] for one in index.MODELS.values()})
        self.assertEqual({case["input"]["file"]["template_from"] for case, _, _ in self.listed("listed")}, {"repository_copy"})  # what the repository shows: the cases beside them take it as the header's
        self.assertEqual(len({case["expected"]["upstream"]["repository"].lower() for case, _, _ in self.listed("listed")}), 21)

    def against(self, cover):
        tally = {"upstream": {}, "sampler": {}, "levels": {}, "asked": {}, "group": {}}
        for case, _, entry in self.listed(cover):
            alone, hand = case["expected"], entry.get("reasoning")
            cited = entry["sampler"]["source"].split("/blob/")[0][len(index.HF):]
            hand_asks = hand["levels"][-1] if hand and hand["levels"] else "on" if hand and hand["switch"] else "template_default"
            said = {"upstream": "same" if alone["upstream"]["repository"].lower() == cited.lower() else "differs",
                    "sampler": "nothing" if alone["sampler"]["settings"] is None else "same" if alone["sampler"]["effective"] == rule.as_sent(entry["sampler"]["settings"]) else "differs",
                    "levels": "same" if alone["reasoning"]["levels"] == ((hand or {}).get("levels") or []) and (alone["reasoning"]["outcome"] == "switch") == bool(hand and hand["switch"] and not hand["levels"]) else "differs",
                    "asked": "same" if alone["reasoning"]["asked"] == hand_asks else "differs",
                    "group": "reference" if alone["kind"] == "makers" and not alone["marks"] else {"default": "default_settings", "file": "file_settings", "invalid": "settings_invalid"}.get(alone["kind"], "template_default_thinking")}
            for key, value in said.items():
                tally[key][value] = tally[key].get(value, 0) + 1
        return tally

    def test_the_rule_alone_against_the_reviewed_entries(self):
        """The counts of the design's comparison, for the file's side as it was read and as it would be if each file's own header said the same. A change of the rule that moves one of them is a change of what it reads."""
        self.assertEqual(self.against("listed_if_header"), {"upstream": {"same": 24, "differs": 4}, "sampler": {"same": 19, "differs": 3, "nothing": 6}, "levels": {"same": 19, "differs": 9}, "asked": {"same": 20, "differs": 8},
                                                             "group": {"reference": 14, "template_default_thinking": 3, "default_settings": 6, "file_settings": 5}})
        self.assertEqual(self.against("listed"), {"upstream": {"same": 24, "differs": 4}, "sampler": {"same": 19, "differs": 3, "nothing": 6}, "levels": {"same": 2, "differs": 26}, "asked": {"same": 2, "differs": 26},
                                                   "group": {"template_default_thinking": 17, "default_settings": 6, "file_settings": 5}})
        # No listed file is reference by the rule alone through an upstream that only a name located.
        for case, _, _ in self.listed("listed_if_header"):
            if case["expected"]["upstream"]["found_by"] != "card":
                self.assertNotEqual((case["expected"]["kind"], case["expected"]["marks"]), ("makers", []), case["name"])

    def test_with_its_reviewed_entry_every_listed_file_stays_as_it_is(self):
        for case, documents, entry in self.listed("listed"):
            with self.subTest(case=case["name"]):
                found = rule.resolve({**loaded(case, documents), "exception": {"by": "digest", "sha256": entry["sha256"], "entry": entry}})
                self.assertEqual((found["sampler"]["step"], found["sampler"]["settings"], found["sampler"]["source"]), ("S0", entry["sampler"]["settings"], entry["sampler"]["source"]))
                self.assertEqual((found["kind"], found["marks"], found["index"], found["exception"], found["notes"]), ("makers", [], rule.INDEX_MAKERS, "digest", []))
                reasoning = entry.get("reasoning")
                self.assertEqual((found["reasoning"]["outcome"], found["reasoning"]["levels"], found["reasoning"]["source"]), ("reviewed", reasoning["levels"] if reasoning else [], reasoning["source"] if reasoning else None))
                model = index.asked_to_think(dict(entry), None)["thinking"]  # what a run of the listed model asks at
                self.assertEqual(found["reasoning"]["asked"], {index.TEMPLATES_OWN: rule.TEMPLATE_DEFAULT}.get(model["level"], model["level"]))

    def test_a_line_that_swaps_the_levels_in_the_files_own_template_is_seen(self):
        """The reviewer's edit: the maker's template as it is, and in the file's side one line that gives the copy of the selector another level. A server would show two different prompts and pass."""
        named = {case["name"]: (case, documents) for case, documents in cases()}
        whole = named["listed_qwen4_35b_a3b_q4_k_m_if_its_header_says_the_same"][0]["expected"]
        self.assertEqual((whole["reasoning"]["outcome"], whole["reasoning"]["level"], whole["marks"]), ("declared_levels", "xhigh", []))
        for word in ("a_condition", "a_mapping"):
            case, documents = named["listed_qwen4_35b_a3b_q4_k_m_if_its_header_swapped_the_levels_by_" + word]
            found = case["expected"]
            self.assertEqual(case["input"]["upstream"], named["listed_qwen4_35b_a3b_q4_k_m_if_its_header_says_the_same"][0]["input"]["upstream"])  # the maker's text is untouched
            self.assertEqual(([one["outcome"] for one in found["reasoning"]["templates"]], found["reasoning"]["outcome"], found["reasoning"]["level"], found["reasoning"]["worker_must_send"], found["marks"]),
                             (["declared_levels", "selector_rebound"], "templates_disagree", None, None, ["template_default_thinking"]))
            edited = loaded(case, documents)
            for side in ("file", "maker"):  # the same line in the maker's template alone, or in both, is refused as well
                both = copy.deepcopy(edited)
                maker = next(one for one in both["upstream"]["templates"] if one["text"] is not None and "<|im_start|>system" in str(one["text"]))
                if side == "maker":
                    maker["text"], both["file"]["template"] = edited["file"]["template"], loaded(named["listed_qwen4_35b_a3b_q4_k_m_if_its_header_says_the_same"][0], documents)["file"]["template"]
                else:
                    maker["text"] = edited["file"]["template"]
                again = rule.resolve(both)
                self.assertEqual((again["reasoning"]["step"], again["reasoning"]["level"], again["marks"]), ("R3", None, ["template_default_thinking"]), (word, side))
        swapped = lane._took_the_level(lambda chat_template_kwargs: {"xhigh": "shown_low", "high": "shown_xhigh", "low": "shown_high"}[chat_template_kwargs["reasoning_effort"]], "shown_low", "xhigh", ["low", "high", "xhigh"])
        self.assertTrue(swapped[0])  # which is why the reader has to see it: the proof does not

    def test_no_entry_reaches_another_file(self):
        """Not by the upstream, not by the name, not by a mapping that does not say all of it: an entry is for its own digest, or for the one other digest of a reviewed mapping row."""
        (case, documents, entry), other = self.listed("listed")[0], "e" * 64
        given = loaded(case, documents)
        row = {"reviewed_sha256": entry["sha256"], "other_sha256": other, "same_weights": True, "compatible_template": True, "reviewed_by": "a maintainer", "reviewed_at": "2026-12-30"}
        another = {**given, "file": dict(given["file"], sha256=other)}
        self.assertEqual(rule.resolve({**another, "exception": {"by": "mapping", "mapping": row, "entry": entry}})["exception"], "mapping")
        self.assertIsNone(rule.resolve(another)["exception"])
        for exception in ({"by": "digest", "sha256": entry["sha256"], "entry": entry}, {"by": "model", "entry": entry}, {"by": "upstream", "repository": case["expected"]["upstream"]["repository"], "entry": entry},
                          {"by": "mapping", "mapping": dict(row, same_weights=False), "entry": entry}, {"by": "mapping", "mapping": dict(row, compatible_template=False), "entry": entry},
                          {"by": "mapping", "mapping": dict(row, other_sha256=entry["sha256"]), "entry": entry}, {"by": "mapping", "entry": entry}):
            with self.subTest(exception=str(exception)[:60]):
                with self.assertRaises(rule.SettingsRuleError):
                    rule.resolve({**another, "exception": exception})


class SameEveryTimeTests(unittest.TestCase):
    def test_the_same_input_gives_the_same_bytes(self):
        for case, documents in cases():
            if "expected" not in case:
                continue
            with self.subTest(case=case["name"]):
                given = loaded(case, documents)
                before = copy.deepcopy(given)
                first, second = rule.resolve(given), rule.resolve(copy.deepcopy(given))
                self.assertEqual(written(first), written(second))
                self.assertEqual(given, before, "the input was changed")
                self.assertEqual(json.loads(written(first)), first, "not plain JSON")

    def test_the_order_of_keys_and_of_template_files_does_not_matter(self):
        def turned(value):
            return {key: turned(value[key]) for key in reversed(list(value))} if isinstance(value, dict) else [turned(one) for one in value] if isinstance(value, list) else value

        for case, documents in cases():
            if "expected" not in case:
                continue
            given = loaded(case, documents)
            other = turned(given)
            other["upstream"]["templates"].reverse()
            with self.subTest(case=case["name"]):
                self.assertEqual(written(rule.resolve(other)), written(case["expected"]))

    def test_text_and_its_bytes_are_the_same_document(self):
        for case, documents in cases():
            if "expected" not in case:
                continue
            given = loaded(case, documents)
            try:
                for holder, key in places(given):
                    if isinstance(holder[key], str):
                        holder[key] = bytearray(holder[key].encode("utf-8")) if len(holder[key]) % 2 else holder[key].encode("utf-8")
            except UnicodeEncodeError:
                continue  # half a surrogate pair has no bytes
            with self.subTest(case=case["name"]):
                self.assertEqual(written(rule.resolve(given)), written(case["expected"]))


class HostileTests(unittest.TestCase):
    def test_no_hostile_document_takes_long(self):
        """Every vector answers within seconds. A reader that went over a text more than once would need minutes for these."""
        for case, documents in cases():
            given = loaded(case, documents)
            started = time.monotonic()
            try:
                rule.resolve(given)
            except rule.SettingsRuleError:
                pass
            self.assertLess(time.monotonic() - started, 20, case["name"])

    def test_numbers_that_json_cannot_hold_are_no_settings(self):
        for value in (float("nan"), float("inf"), float("-inf"), 10 ** 400, -10 ** 400, True, "1", b"1", [1], {"v": 1}, object(), 1j):
            with self.subTest(value=repr(value)[:40]):
                found = rule.resolve(a_file(upstream__generation_config=None, file__sampling={"general.sampling.temp": value, "general.sampling.top_k": value}))
                self.assertEqual((found["sampler"]["outcome"], found["sampler"]["settings"], found["sampler"]["sources"]["file_header"], found["kind"]), ("settings_invalid", None, "invalid", "invalid"))
                self.assertEqual(len(found["notes"]), 2)

    def test_anything_at_all_as_a_document_is_answered(self):
        """Text made of the pieces that the reader looks for, in any order: a document never raises, whatever it holds."""
        pieces = ["{", "}", "{{", "}}", "{%", "%}", "{#", "#}", "[", "]", "(", ")", "'", '"', ":", ",", "==", " ", "\n", "in", " not in [", "reasoning_effort", "enable_thinking", "effort", "'low'", '"high"',
                  "'max'", "none", "\\", "\\\"", "\x00", "\ud800", "é", "0", "1e999", "-", ".", "NaN", "null", "true", "chat_template", "temperature", "do_sample", "top_k", "a" * 40,
                  "{% if ", "{% elif ", "{% else %}", "{% endif %}", "{% set ", "{% for ", "{% endfor %}", " = ", " | default(", "raise_exception(", " is defined and ", " not ", " if ", "|", "~"]
        chance = random.Random(20261230)
        for _ in range(1500):
            text = "".join(chance.choice(pieces) for _ in range(chance.randrange(0, 60)))
            form = chance.randrange(4)
            document = text if form < 2 else text.encode("utf-8", "surrogatepass") if form == 2 else bytes(chance.randrange(256) for _ in range(chance.randrange(0, 80)))
            given = a_file(file__template=document, upstream__generation_config=document,
                           upstream__templates=[{"path": path, "text": document} for path in ("chat_template.jinja", "tokenizer_config.json", "chat_template.json", "compat/chat_template.jinja")[chance.randrange(4):]])
            with self.subTest(text=text[:80]):
                found = rule.resolve(given)
                self.assertEqual(written(found), written(rule.resolve(given)))
                self.assertIn(found["sampler"]["outcome"], (*rule.SAMPLER.values(), rule.INVALID))
                self.assertIn(found["reasoning"]["outcome"], [name for names in rule.REASONING.values() for name in names])

    def test_an_input_of_another_shape_raises_the_one_error_and_nothing_else(self):
        whole = a_file()
        odd = [None, 7, "x", b"x", [], {}, [whole], {"file": None, "lineage": None, "upstream": None}, {7: whole}, dict(whole, exception=7), dict(whole, defaults=[]), dict(whole, lineage=7),
               a_file(file__repository=None), a_file(file__revision=7), a_file(file__path=["Model.gguf"]), a_file(upstream__templates={"path": "x"}), a_file(upstream__templates=[7]),
               a_file(upstream__templates=[{"path": 7, "text": "x"}]), a_file(lineage=[7]), a_file(lineage=[{"repository": 7, "base_model": None, "tags": []}]), a_file(lineage=[]),
               a_file(upstream__generation_config=object()), a_file(file__sampling="temp=0.7"), a_file(file__sha256=None), a_file(file__template_from="repository"), a_file(file__template=None),
               dict(whole, maker_row=True), dict(whole, maker_row={"kind": "owner_of_upstream", "owner": "quantizer"}), dict(whole, maker_row={"kind": "owner_of_upstream", "owner": "quantizer", "upstream": None}),
               dict(whole, exception={"by": "digest", "sha256": D, "entry": {"sampler": {"settings": {"temperature": float("nan")}, "source": "x"}}}),
               dict(whole, exception={"by": "digest", "sha256": D, "entry": {"sampler": {"settings": {"temperature": 10 ** 400}, "source": "x"}}}), dict(whole, defaults={"settings": {"temperature": True}, "source": "x"}),
               dict(whole, exception={"by": "digest", "sha256": D, "entry": {"sampler": {"settings": {"temperature": 0.5, "top_k": 20.0}, "source": "https://huggingface.co/a/b/blob/%s/README.md" % F}}}),
               dict(whole, exception={"by": "digest", "sha256": None, "entry": {}}), dict(whole, exception={"by": "mapping", "mapping": [], "entry": {}})]
        for given in odd:
            with self.subTest(given=repr(given)[:80]):
                with self.assertRaises(rule.SettingsRuleError) as raised:
                    rule.resolve(given)
                self.assertIs(type(raised.exception), rule.SettingsRuleError)

    def test_an_error_that_nobody_foresaw_is_still_the_one_error(self):
        with mock.patch.object(rule, "_sampler", side_effect=RecursionError("deep")):
            with self.assertRaises(rule.SettingsRuleError):
                rule.resolve(a_file())

    def test_the_module_reads_no_file_and_runs_nothing(self):
        """Standard library only, and of it nothing that opens, fetches, renders, imports or runs."""
        tree = ast.parse((SOURCE / "settings_rule.py").read_text(encoding="utf-8"))
        imported = {name.name for node in ast.walk(tree) if isinstance(node, ast.Import) for name in node.names} | {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
        self.assertEqual(imported, {"bisect", "decimal", "json", "math", "re", "struct", "typing"})
        called = {node.func.id for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
        self.assertFalse(called & {"eval", "exec", "compile", "open", "__import__", "input", "getattr", "globals", "locals", "vars"})
        self.assertFalse({node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)} & {"load", "read_text", "read_bytes", "import_module", "system", "popen", "urlopen", "render", "from_string"})


class ReaderTests(unittest.TestCase):
    """What the reader of a chat template says of single texts, beside the vectors."""

    GUARD = "{%- if reasoning_effort not in ['low', 'high'] %}{{- raise_exception('x') }}{%- endif %}"
    COPY = "{% set effort = reasoning_effort if reasoning_effort is not none else 'high' %}"

    def test_a_guard_declares_and_nothing_else_does(self):
        for text, outcome, levels in (
                (self.GUARD + "{{ reasoning_effort }}", "declared_levels", ["low", "high"]),
                ("{% if reasoning_effort in ['low', 'high'] %}{{ reasoning_effort }}{% endif %}", "not_exhaustive", []),
                ("{% if reasoning_effort == 'low' %}a{% elif reasoning_effort == 'high' %}b{% endif %}", "not_exhaustive", []),
                ("{{ reasoning_effort }}", "free_form", []),
                (self.GUARD + "{% set reasoning_effort = 'high' %}{{ reasoning_effort }}", "selector_rebound", []),
                ("{% if a %}" + self.GUARD + "{% endif %}{{ reasoning_effort }}", "guard_bypassed", []),
                ("{% if a %}" + self.GUARD + "{{ reasoning_effort }}{% endif %}", "declared_levels", ["low", "high"]),
                ("{% macro m() %}" + self.GUARD + "{% endmacro %}{{ reasoning_effort }}", "guard_bypassed", []),
                (self.GUARD + "{% macro m() %}{{ reasoning_effort }}{% endmacro %}", "declared_levels", ["low", "high"]),
                ("{% set reasoning_effort = 'low' %}" + self.GUARD + "{{ reasoning_effort }}", "selector_rebound", []),
                ("{% set reasoning_effort = {'high': 'low', 'low': 'high'}[reasoning_effort] %}" + self.GUARD + "{{ reasoning_effort }}", "selector_rebound", []),
                ("{% set e = {'high': 'low', 'low': 'high'}[reasoning_effort] %}" + self.GUARD + "{{ e }}", "selector_rebound", []),
                ("{% set m = {'high': 'low', 'low': 'high'} %}" + self.GUARD + "{{ m.get(reasoning_effort) }}", "selector_rebound", []),
                ("{% set m = {'high': 9, 'low': 1} %}" + self.GUARD + "{{ m[reasoning_effort] }}", "declared_levels", ["low", "high"]),
                ("{% with reasoning_effort = 'low' %}" + self.GUARD + "{{ reasoning_effort }}{% endwith %}", "selector_rebound", []),
                ("{% macro say(reasoning_effort) %}{{ reasoning_effort }}{% endmacro %}" + self.GUARD, "selector_rebound", []),
                ("{% set e = reasoning_effort | default('high') | trim %}{% if e not in ['low', 'high'] %}{{ raise_exception('x') }}{% endif %}{{ e }}", "declared_levels", ["low", "high"]),
                ("{% set e = reasoning_effort | upper %}{% if e not in ['low', 'high'] %}{{ raise_exception('x') }}{% endif %}{{ e }}", "free_form", []),
                ("{% if reasoning_effort is not defined %}{% set reasoning_effort = 'high' %}{% endif %}" + self.GUARD + "{{ reasoning_effort }}", "declared_levels", ["low", "high"]),
                ("{% if tools %}{% set reasoning_effort = 'high' %}{% endif %}" + self.GUARD + "{{ reasoning_effort }}", "selector_rebound", []),
                (self.GUARD + self.COPY + "{{ effort }}", "declared_levels", ["low", "high"]),
                (self.COPY + "{% if effort not in ['low', 'high'] %}{{ raise_exception('x') }}{% endif %}{{ effort }}", "declared_levels", ["low", "high"]),
                (self.GUARD + self.COPY + "{% set effort = {'high': 'low', 'low': 'high'}[effort] %}{{ effort }}", "selector_rebound", []),
                (self.GUARD + self.COPY + "{% set effort = 'low' if effort == 'high' else 'high' %}{{ effort }}", "selector_rebound", []),
                (self.GUARD + self.COPY + "{% set effort = 'low' %}{{ effort }}", "selector_rebound", []),
                (self.GUARD + self.COPY + "{% if not enable_thinking %}{% set effort = 'off' %}{% endif %}{{ effort }}", "declared_levels", ["low", "high"]),
                (self.GUARD + self.COPY + "{% if enable_thinking is false %}{% set effort = 'off' %}{% endif %}{{ effort }}", "declared_levels", ["low", "high"]),
                (self.GUARD + "{% if enable_thinking %}" + self.COPY + "{% else %}{% set effort = 'off' %}{% endif %}{{ effort }}", "declared_levels", ["low", "high"]),
                (self.GUARD + "{% if enable_thinking is none %}" + self.COPY + "{% elif enable_thinking %}" + self.COPY + "{% else %}{% set effort = 'off' %}{% endif %}{{ effort }}", "declared_levels", ["low", "high"]),
                (self.GUARD + "{% if tools %}" + self.COPY + "{% else %}{% set effort = 'off' %}{% endif %}{{ effort }}", "selector_rebound", []),
                (self.GUARD + self.COPY + "{% if not enable_thinking %}{% set effort = 'low' %}{% endif %}{{ effort }}", "selector_rebound", []),
                (self.GUARD + self.COPY + "{% if not enable_thinking or tools %}{% set effort = 'off' %}{% endif %}{{ effort }}", "selector_rebound", []),
                (self.GUARD + self.COPY + "{% if tools %}{% set effort = 'off' %}{% endif %}{{ effort }}", "selector_rebound", []),
                (self.GUARD + "{{ {'high': 'low', 'low': 'high'}.get(reasoning_effort) }}", "selector_rebound", []),
                (self.GUARD + "{{ {'high': 'low', 'low': 'high'}[reasoning_effort] }}", "selector_rebound", []),
                (self.GUARD + "{{ {'high': 9, 'low': 1}.get(reasoning_effort) }}", "declared_levels", ["low", "high"]),
                (self.GUARD + "{% set shown = 'low' if reasoning_effort == 'high' else 'high' %}{{ shown }}", "selector_rebound", []),
                (self.GUARD + "{{ 'low' if reasoning_effort == 'high' else 'high' }}", "selector_rebound", []),
                (self.GUARD + "{% set shown = reasoning_effort if reasoning_effort in ['low'] else 'low' %}{{ shown }}", "selector_rebound", []),
                (self.GUARD + "{% set shown = reasoning_effort ~ '!' %}{% set shown = 'low' %}{{ shown }}", "selector_rebound", []),
                (self.GUARD + "{% set shown = 'Effort: ' ~ reasoning_effort %}{{ shown }}", "declared_levels", ["low", "high"]),
                (self.GUARD + "{{ 'think hard' if reasoning_effort == 'high' else 'think briefly' }}", "declared_levels", ["low", "high"]),
                ("{% if tools %}{{ reasoning_effort }}{% elif reasoning_effort not in ['low', 'high'] %}{{ raise_exception('x') }}{% endif %}{{ reasoning_effort }}", "guard_bypassed", []),
                ("{% if reasoning_effort is none %}{% set reasoning_effort = 'low' %}{% elif reasoning_effort not in ['low', 'high'] %}{{ raise_exception('x') }}{% endif %}{{ reasoning_effort }}", "declared_levels", ["low", "high"]),
                ("{{ reasoning_effort }}{% if reasoning_effort not in ['low', 'high'] %}{% set reasoning_effort = 'low' %}{% endif %}", "guard_bypassed", []),
                ("{% if enable_thinking %}think{% endif %}", "switch", []),
                ("{% set enable_thinking = false %}{% if enable_thinking %}think{% endif %}", "switch_rebound", []),
                ("{% set enable_thinking = enable_thinking if enable_thinking is defined else True %}{% if enable_thinking %}think{% endif %}", "switch", []),
                ("{% set enable_thinking = enable_thinking | default(true) %}{% if enable_thinking %}think{% endif %}", "switch", []),
                ("{% if enable_thinking is not defined %}{% set enable_thinking = true %}{% endif %}{% if enable_thinking %}think{% endif %}", "switch", []),
                ("{% for enable_thinking in [false] %}{% if enable_thinking %}think{% endif %}{% endfor %}", "switch_rebound", []),
                ("{% if config.enable_thinking %}think{% endif %}", "no_selector", []),
                ("{{ 'enable_thinking' }}{{ enable_thinking }}", "no_selector", []),
                ("", "no_selector", [])):
            with self.subTest(text=text[:70]):
                read = rule.read_template(text)
                self.assertEqual((read["outcome"], read["levels"]), (outcome, levels))

    def test_a_written_number_is_judged_as_it_is_written(self):
        """A number of generation_config.json reaches the checks with every digit: no float stands between."""
        def written(name, text):
            found = json.loads('{"v": %s}' % text, parse_float=rule._fraction, parse_int=rule._whole)["v"]
            self.assertNotIsInstance(found, float)
            return rule._written_setting(name, found)

        for name, text, expected in (
                ("top_p", "1.0000000000000001", (None, "out_of_range")), ("top_p", "1.0000001", (None, "out_of_range")), ("top_p", "1", (1.0, None)), ("top_p", "1.000", (1.0, None)), ("top_p", "1e0", (1.0, None)),
                ("top_p", "0.95", (0.95, None)), ("top_p", "0.9500", (0.95, None)), ("top_p", "9.5e-1", (0.95, None)), ("top_p", "95E-2", (0.95, None)), ("top_p", "0.949999988079071", (None, "more_than_three_decimals")),
                ("top_p", "0.9501", (None, "more_than_three_decimals")), ("top_p", "0.95000000000000000000000000001", (None, "more_than_three_decimals")), ("top_p", "-0.0", (0.0, None)), ("top_p", "-0", (0.0, None)),
                ("min_p", "-1e-500", (None, "out_of_range")), ("min_p", "1e-500", (None, "more_than_three_decimals")), ("min_p", "0e-500", (0.0, None)), ("min_p", "0.001", (0.001, None)), ("min_p", "0.0001", (None, "more_than_three_decimals")),
                ("temperature", "2", (2.0, None)), ("temperature", "2.0", (2.0, None)), ("temperature", "2.000000000000000000001", (None, "out_of_range")), ("temperature", "1e999", (None, "out_of_range")),
                ("temperature", "0.7", (0.7, None)), ("temperature", "7e-1", (0.7, None)), ("temperature", "0.70000000000000001", (None, "more_than_three_decimals")), ("temperature", "1.125", (1.125, None)),
                ("repeat_penalty", "0.5", (0.5, None)), ("repeat_penalty", "0.4999999999999999999", (None, "out_of_range")), ("repeat_penalty", "1.10", (1.1, None)),
                ("top_k", "-1", (0, None)), ("top_k", "-1.0", (0, None)), ("top_k", "-1.000e0", (0, None)), ("top_k", "-1.0000000000000001", (None, "out_of_range")), ("top_k", "-2", (None, "out_of_range")),
                ("top_k", "1.00000000000000001", (None, "not_a_whole_number")), ("top_k", "-0.5", (None, "not_a_whole_number")), ("top_k", "20.5", (None, "not_a_whole_number")), ("top_k", "20.0", (20, None)),
                ("top_k", "2e1", (20, None)), ("top_k", "1e3", (1000, None)), ("top_k", "1000.0000000000001", (None, "out_of_range")), ("top_k", "0", (0, None)), ("top_k", "0e999999999", (0, None)),
                ("top_k", "1e999999999", (None, "out_of_range")), ("top_k", "999.9990", (None, "not_a_whole_number"))):
            with self.subTest(name=name, text=text):
                found = written(name, text)
                self.assertEqual(found, expected)
                self.assertIs(type(found[0]), type(expected[0]))
                if found[0] is not None and name != "top_k":  # what a job carries for that value, and nothing else: it reads back as the same three decimals
                    self.assertEqual((round(found[0], 3), decimal.Decimal(repr(found[0])) == decimal.Decimal(text)), (found[0], True))
        self.assertEqual(str(written("temperature", "-0.0")[0]), "0.0")
        for text in ("1e9999999999999999999999", "0." + "7" * 70, "7" * 65, "NaN", "Infinity", "-Infinity"):  # no number that can be held, or none at all
            with self.subTest(text=text[:30]):
                self.assertEqual(rule._json_object('{"temperature": %s}' % text, rule.MOST_CONFIG_BYTES), (None, "not_json"))

    def test_a_callers_settings_for_decimals_change_nothing(self):
        """The checks use no arithmetic that a decimal context governs: with a precision of one digit and every trap set, the answers are the same."""
        document = '{"temperature": 0.725, "top_p": 0.9500, "top_k": 2e1, "min_p": 1.25e-1, "repetition_penalty": 1.10}'
        usual = rule.resolve(a_file(upstream__generation_config=document))
        self.assertEqual(usual["sampler"]["settings"], {"temperature": 0.725, "top_p": 0.95, "top_k": 20, "min_p": 0.125, "repeat_penalty": 1.1})
        every = [decimal.Inexact, decimal.Rounded, decimal.Subnormal, decimal.Underflow, decimal.Overflow, decimal.Clamped, decimal.FloatOperation, decimal.InvalidOperation, decimal.DivisionByZero]
        for context in (decimal.Context(prec=1, traps=every), decimal.Context(prec=1, traps=[]), decimal.Context(prec=3, Emax=1, Emin=-1, traps=[])):
            with decimal.localcontext(context):
                self.assertEqual(written(rule.resolve(a_file(upstream__generation_config=document))), written(usual))
                for wrong in ('{"temperature": 0.7, "min_p": -1e-500}', '{"temperature": 0.7, "top_p": 1.0000000000000001}', '{"temperature": 0.7, "top_k": 1e9999999999999999999999}'):
                    self.assertEqual(rule.resolve(a_file(upstream__generation_config=wrong))["sampler"]["outcome"], "settings_invalid")

    def test_a_headers_number_is_judged_as_the_file_holds_it_and_the_two_kinds_never_meet(self):
        for name, value, expected in (
                ("top_p", 0.949999988079071, (0.95, None)), ("top_p", 0.95, (0.95, None)), ("top_p", 1.0000001192092896, (None, "out_of_range")), ("top_p", 0.9500001, (None, "more_than_three_decimals")),
                ("top_p", 0.9499999, (None, "more_than_three_decimals")), ("temperature", 2, (2.0, None)), ("temperature", -0.0, (0.0, None)), ("temperature", None, (None, "null")), ("temperature", "1", (None, "not_a_number")),
                ("top_k", -1, (0, None)), ("top_k", -1.0, (0, None)), ("top_k", -2, (None, "out_of_range")), ("top_k", -0.5, (None, "not_a_whole_number")), ("top_k", 1000, (1000, None)), ("top_k", 1001, (None, "out_of_range")),
                ("top_k", True, (None, "not_a_number")), ("repeat_penalty", 1.100000023841858, (1.1, None)), ("min_p", 0.05000000074505806, (0.05, None)), ("min_p", -5e-324, (None, "out_of_range"))):
            with self.subTest(name=name, value=value):
                found = rule._header_setting(name, value)
                self.assertEqual(found, expected)
                self.assertIs(type(found[0]), type(expected[0]))
        # What 32 bits hold for 0.95 is a header's 0.95 and, written out, a number of fifteen decimals. Neither reader takes the other's kind of number.
        self.assertEqual(rule._written_setting("top_p", decimal.Decimal("0.949999988079071")), (None, "more_than_three_decimals"))
        self.assertEqual(rule._written_setting("top_p", 0.95), (None, "not_a_number"))
        self.assertEqual(rule._header_setting("top_p", decimal.Decimal("0.95")), (None, "not_a_number"))
        self.assertEqual({name: tuple(float(bound) for bound in bounds) for name, bounds in rule._EXACT.items()}, {name: tuple(float(bound) for bound in bounds) for name, bounds in rule.SAMPLER_RANGES.items()})
        held = json.loads('{"temperature": 0.7, "top_k": 20}', parse_float=rule._fraction, parse_int=rule._whole)
        self.assertEqual([type(value) for value in held.values()], [decimal.Decimal, int])  # a document's numbers are exact from the reader on
        in_a_header = rule.resolve(a_file(upstream__generation_config=None, file__sampling={"general.sampling.temp": 0.699999988079071, "general.sampling.top_p": 0.949999988079071}))
        written_out = rule.resolve(a_file(upstream__generation_config='{"temperature": 0.699999988079071, "top_p": 0.949999988079071}'))
        self.assertEqual((in_a_header["sampler"]["outcome"], in_a_header["sampler"]["settings"], written_out["sampler"]["outcome"]), ("file_header", {"temperature": 0.7, "top_p": 0.95}, "settings_invalid"))

    def test_no_number_takes_long(self):
        started = time.monotonic()
        for text in ("1e999999999999999999", "-1e-999999999999999999", "0e999999999999999999", "9" * 64, "0." + "0" * 61 + "1", "1" + "0" * 60 + "e-60", "1e" + "9" * 5000, "9" * 100000):
            for name in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty"):
                rule.resolve(a_file(upstream__generation_config='{"temperature": 0.7, "%s": %s}' % (name, text)))
        self.assertLess(time.monotonic() - started, 10)


class NoRunChangesTests(unittest.TestCase):
    """The rule is used by no run. As far as a test can hold that."""

    def test_the_released_definition_is_the_same_file(self):
        self.assertEqual(hashlib.sha256(DEFINITION.read_bytes()).hexdigest(), "0202b2b9dcad3517eebe702f6b8a3bbc1003e7fbc35a003216b3f90ddf96fed5")

    def test_the_listed_models_are_the_same_28(self):
        """The reviewed entries are what the rule is measured against, and the seed of its exceptions. Who changes one changes this digest with it, and looks at the vectors of schemas/settings_rule/v1/listed_models.json."""
        self.assertEqual(len(index.MODELS), 28)
        self.assertEqual(hashlib.sha256(json.dumps(index.MODELS, sort_keys=True, separators=(",", ":")).encode()).hexdigest(), "39aa7cc6d509ec6be36e84413acb09c8e896fe9773d9ccc06d5f97bca42813e0")

    def test_no_module_of_the_package_imports_the_rule_but_the_one_for_files_without_a_makers_settings(self):
        """`capability_index_file_settings` reads the header of a file with it, for a run under capability-index-v0.2.1 and for no other: that it is not loaded otherwise is the next test."""
        for path in sorted(SOURCE.rglob("*.py")):
            if path.name in ("settings_rule.py", "capability_index_file_settings.py"):
                continue
            text = path.read_text(encoding="utf-8")
            tree = ast.parse(text)
            names = [name.name for node in ast.walk(tree) if isinstance(node, ast.Import) for name in node.names]
            names += ["%s.%s" % (node.module or "", name.name) for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) for name in node.names]
            with self.subTest(module=path.name):
                self.assertFalse([name for name in names if name.split(".")[-1] == "settings_rule" or ".settings_rule." in name], path.name)
                self.assertNotIn("infergrade.settings_rule", text)

    def test_a_run_and_a_worker_load_without_it(self):
        """Everything that asks, grades, fetches or takes a job, imported in a process of its own."""
        modules = ("cli", "runner", "worker", "transport", "public_harness", "capability_index", "capability_index_job", "capability_index_deliver", "experimental_jobs", "capabilities", "doctor", "contracts",
                   "adapters.llama_cpp")
        self.assertFalse([name for name in modules if not (SOURCE / (name.replace(".", "/") + ".py")).exists() and not (SOURCE / name / "__init__.py").exists()])
        done = subprocess.run([sys.executable, "-c", "import sys\n%s\nprint(sorted(name for name in sys.modules if 'settings_rule' in name))" % "\n".join("import infergrade.%s" % name for name in modules)],
                              env={**os.environ, "PYTHONPATH": str(SOURCE.parent), "PYTHONDONTWRITEBYTECODE": "1"}, capture_output=True, text=True, timeout=300)
        self.assertEqual((done.returncode, done.stdout.strip()), (0, "[]"), done.stderr[-2000:])

    def test_the_rule_holds_the_runs_own_values(self):
        self.assertEqual(rule.SAMPLER_RANGES, lane.SAMPLER_RANGES)
        self.assertEqual(rule.OFF, {name: {**lane.NEUTRAL, **lane.OPEN}[name] for name in lane.SAMPLER_RANGES if name != "temperature"})
        self.assertEqual(rule.LEVELS[1:], lane.USUAL_LEVELS)
        self.assertEqual(rule._SOURCE.pattern, index_job._SOURCE.pattern)
        self.assertEqual(rule._NO_LEVEL, {index.HIGHEST, index.OFF, index.ON, "none", "default"})
        self.assertEqual((rule.ON, rule.HF), (index.ON, index.HF))


class ContractTests(unittest.TestCase):
    def test_the_manifest_declares_the_rule_and_every_vector_file(self):
        manifest = load_contract_manifest()
        self.assertEqual(manifest["settings_rule"]["version"], rule.RULE)
        self.assertEqual(manifest["settings_rule"]["vector_schema"], "schemas/settings_rule/v1/vectors.schema.json")
        self.assertEqual(sorted(settings_rule_files(manifest)), sorted(str(path.relative_to(ROOT)).replace(os.sep, "/") for path in VECTORS.glob("*.json")))
        # The Hub takes a file of these lists only from fixed folders. The vectors are in none of them: they have a field of their own.
        for field in ("schema_files", "example_files", "catalog_files", "policy_files", "supporting_docs"):
            self.assertFalse([path for path in manifest[field] if "settings_rule" in path], field)

    def test_the_bundle_carries_them_unchanged_beside_all_it_held(self):
        with tempfile.TemporaryDirectory() as folder:
            bundle = export_contract_bundle(output_dir=Path(folder))
            exported = json.loads((bundle / "contract_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(exported["settings_rule"], load_contract_manifest()["settings_rule"])
            for relative in settings_rule_files(exported):
                self.assertEqual((bundle / relative).read_bytes(), (ROOT / relative).read_bytes(), relative)
            for field in ("schema_files", "example_files", "catalog_files", "policy_files", "supporting_docs"):
                for relative in exported[field]:
                    self.assertEqual((bundle / relative).read_bytes(), (ROOT / relative).read_bytes(), relative)

    def test_a_manifest_without_the_rule_exports_as_before(self):
        self.assertEqual(settings_rule_files({"contract_version": "1.2.3"}), [])
        self.assertIsNone(contracts.settings_rule_problem({"contract_version": "1.2.3"}, ROOT))

    def test_the_manifest_gives_the_module_one_fixed_place_and_every_file_its_digest(self):
        declared = load_contract_manifest()["settings_rule"]
        self.assertEqual((declared["module"], declared["module_source"]), ("schemas/settings_rule/v1/settings_rule.py", "python/runner-core/src/infergrade/settings_rule.py"))
        self.assertEqual(declared["module"], contracts.SETTINGS_RULE_MODULE % rule.RULE)
        self.assertEqual(ROOT / declared["module_source"], Path(rule.__file__).resolve())  # the copy is of the module that Runner itself uses
        self.assertFalse((ROOT / declared["module"]).exists())  # and the repository holds that module once: the copy is made by the export
        self.assertEqual(declared["sha256"], {declared["module"]: hashlib.sha256((ROOT / declared["module_source"]).read_bytes()).hexdigest(),
                                              **{relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() for relative in settings_rule_files({"settings_rule": declared})}},
                         "the settings rule or its vectors changed: the contract manifest's digests have to change with them, in the same change")
        self.assertEqual(set(declared), {"version", "module", "module_source", "vector_schema", "vector_files", "sha256"})
        self.assertIsNone(contracts.settings_rule_problem(load_contract_manifest(), ROOT))

    def test_the_bundle_carries_the_modules_bytes_and_nothing_runs_them(self):
        with tempfile.TemporaryDirectory() as folder:
            bundle = export_contract_bundle(output_dir=Path(folder))
            declared = json.loads((bundle / "contract_manifest.json").read_text(encoding="utf-8"))["settings_rule"]
            copy_of_it = bundle / declared["module"]
            self.assertEqual(copy_of_it.read_bytes(), Path(rule.__file__).read_bytes())
            self.assertFalse(os.access(str(copy_of_it), os.X_OK))
            for relative, digest in declared["sha256"].items():
                self.assertEqual(hashlib.sha256((bundle / relative).read_bytes()).hexdigest(), digest, relative)
            self.assertEqual(sorted(path.name for path in copy_of_it.parent.iterdir()), sorted(Path(relative).name for relative in declared["sha256"]))
        # Runner uses its own module, wherever a bundle lies: nothing of the package names the copy's place, but the export.
        for path in sorted(SOURCE.rglob("*.py")):
            if path.name not in ("contracts.py", "settings_rule.py"):
                self.assertNotIn("settings_rule/", path.read_text(encoding="utf-8"), path.name)
        self.assertEqual(Path(rule.__file__).resolve(), SOURCE / "settings_rule.py")

    def test_the_exported_copy_is_one_file_that_needs_the_standard_library_alone(self):
        """In an interpreter of its own, with no site packages, no working folder and nothing of Runner on its path, the copy is loaded from the bundle and gives every vector's result."""
        program = "\n".join((
            "import base64, copy, importlib.util, json, sys", "from pathlib import Path",
            inspect.getsource(expand), inspect.getsource(places), inspect.getsource(loaded),
            "folder = Path(sys.argv[1])",
            "spec = importlib.util.spec_from_file_location('settings_rule_copy', str(folder / 'settings_rule.py'))",
            "rule = importlib.util.module_from_spec(spec)", "spec.loader.exec_module(rule)",
            "ran = wrong = 0",
            "for path in sorted(folder.glob('*.json')):",
            "    held = json.loads(path.read_text(encoding='utf-8'))",
            "    for case in held.get('cases', []):",
            "        ran += 1",
            "        given = loaded(case, held['documents'])",
            "        try:",
            "            found = json.dumps(rule.resolve(given), sort_keys=True, allow_nan=False)",
            "        except rule.SettingsRuleError:",
            "            found = None",
            "        wrong += found != (None if case.get('refused') else json.dumps(case['expected'], sort_keys=True, allow_nan=False))",
            "print(json.dumps({'ran': ran, 'wrong': wrong, 'rule': rule.RULE, 'runner': sorted(name for name in sys.modules if name.split('.')[0] == 'infergrade'),",
            "                  'path': [entry for entry in sys.path if 'runner-core' in entry or 'site-packages' in entry or entry in ('', '.')]}))"))
        with tempfile.TemporaryDirectory() as folder:
            bundle = export_contract_bundle(output_dir=Path(folder) / "bundle")
            environment = {key: value for key, value in os.environ.items() if not key.startswith("PYTHON")}
            done = subprocess.run([sys.executable, "-I", "-S", "-c", program, str(bundle / "schemas/settings_rule/v1")], cwd=folder, env=environment, capture_output=True, text=True, timeout=300)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        self.assertEqual(json.loads(done.stdout), {"ran": len(cases()), "wrong": 0, "rule": rule.RULE, "runner": [], "path": []})

    def a_root(self, folder):
        """A repository of the settings rule alone: the manifest's field as it is, the module and the vector files."""
        root = Path(folder) / "root"
        declared = load_contract_manifest()["settings_rule"]
        for relative in (declared["module_source"], *settings_rule_files({"settings_rule": declared})):
            (root / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, root / relative)
        self.write(root, declared)
        return root, declared

    def write(self, root, declared):
        (root / "schemas/contract_manifest.json").write_text(json.dumps({"contract_version": "1.2.3", "settings_rule": declared}), encoding="utf-8")

    def refused(self, root):
        with self.assertRaises(ValueError) as raised:
            export_contract_bundle(output_dir=root / "out", root=root)
        self.assertFalse((root / "out").exists() and list((root / "out").iterdir()), "something was written, and stayed")
        return str(raised.exception)

    def test_the_export_refuses_what_is_not_as_the_manifest_declares(self):
        with tempfile.TemporaryDirectory() as folder:
            root, declared = self.a_root(folder)
            bundle = export_contract_bundle(output_dir=root / "out", root=root)  # as it is, it exports
            self.assertEqual((bundle / declared["module"]).read_bytes(), (ROOT / declared["module_source"]).read_bytes())
            shutil.rmtree(root / "out")
            module, vector = root / declared["module_source"], root / declared["vector_files"][0]
            # a changed module under an unchanged digest
            module.write_bytes(module.read_bytes() + b"\n# one line more\n")
            self.assertIn("SHA-256", self.refused(root))
            shutil.copyfile(ROOT / declared["module_source"], module)
            # a changed vector file, and a changed schema
            for relative in (declared["vector_files"][0], declared["vector_schema"]):
                (root / relative).write_bytes((root / relative).read_bytes() + b" ")
                self.assertIn("SHA-256", self.refused(root))
                shutil.copyfile(ROOT / relative, root / relative)
            # a vector file that is not there, and a module that is not there
            vector.unlink()
            self.assertIn("is not there", self.refused(root))
            shutil.copyfile(ROOT / declared["vector_files"][0], vector)
            module.unlink()
            self.assertIn("is not there", self.refused(root))
            shutil.copyfile(ROOT / declared["module_source"], module)
            # a manifest that leaves a digest out, names one too many, puts the copy elsewhere, takes it from elsewhere, or names another version
            for change in (dict(declared, sha256={key: value for key, value in declared["sha256"].items() if key != declared["module"]}),
                           dict(declared, sha256={key: value for key, value in declared["sha256"].items() if key != declared["vector_files"][1]}),
                           dict(declared, sha256=dict(declared["sha256"], **{"schemas/settings_rule/v1/other.json": "0" * 64})),
                           dict(declared, module="schemas/settings_rule/v1/rule.py"), dict(declared, module="settings_rule.py"), dict(declared, module_source="scripts/settings_rule.py"),
                           dict(declared, version="v2"), {key: value for key, value in declared.items() if key != "sha256"}, {key: value for key, value in declared.items() if key != "module"},
                           dict(declared, sha256="0000"), dict(declared, vector_files=declared["vector_files"] + declared["vector_files"][:1])):
                self.write(root, change)
                self.refused(root)
            self.write(root, declared)
            self.assertTrue(export_contract_bundle(output_dir=root / "out", root=root).is_dir())

    def test_vectors_of_another_version_make_no_bundle(self):
        with tempfile.TemporaryDirectory() as folder:
            root, declared = self.a_root(folder)
            vector = root / declared["vector_files"][0]
            vector.write_text(vector.read_text(encoding="utf-8").replace('"settings_rule": "v1"', '"settings_rule": "v2"', 1), encoding="utf-8")
            self.write(root, dict(declared, sha256=dict(declared["sha256"], **{declared["vector_files"][0]: hashlib.sha256(vector.read_bytes()).hexdigest()})))
            self.assertIn("vectors of settings rule v2", self.refused(root))

    def test_a_bundle_that_was_written_wrongly_is_taken_away(self):
        with tempfile.TemporaryDirectory() as folder:
            root, declared = self.a_root(folder)

            def torn(source, target, *more, **named):
                Path(target).write_bytes(Path(source).read_bytes()[:-1])

            with mock.patch.object(contracts.shutil, "copyfile", torn):
                self.assertIn("SHA-256", self.refused(root))

    def test_the_export_script_refuses_a_manifest_of_another_rule_than_the_module(self):
        spec = importlib.util.spec_from_file_location("export_contract_bundle_script", str(ROOT / "scripts/export_contract_bundle.py"))
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)
        self.assertIsNone(script.settings_rule_problem())
        with mock.patch.object(rule, "RULE", "v2"):
            self.assertIn("v2", script.settings_rule_problem())
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "schemas").mkdir()
            (Path(folder) / "schemas/contract_manifest.json").write_text(json.dumps({"contract_version": "1.2.3"}), encoding="utf-8")
            self.assertIn("None", script.settings_rule_problem(Path(folder)))


if __name__ == "__main__":
    unittest.main()
