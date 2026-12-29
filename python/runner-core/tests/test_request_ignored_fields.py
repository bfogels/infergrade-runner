"""Settings in a request file that the Runner will not act on are named, not dropped in silence."""

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
import tempfile
import unittest

from infergrade import cli, request


def document(**sections):
    return dict({"run": {"model": "m", "backend": "llama.cpp", "tier": "canary"}}, **sections)


class Recorder(dict):
    """A mapping that remembers which names were asked for."""

    def __init__(self, *args):
        super().__init__(*args)
        self.asked = set()

    def get(self, name, default=None):
        self.asked.add(name)
        return super().get(name, default)

    def __getitem__(self, name):
        self.asked.add(name)
        return super().__getitem__(name)

    def __contains__(self, name):
        self.asked.add(name)
        return super().__contains__(name)


class IgnoredRequestFieldTests(unittest.TestCase):
    def test_a_misplaced_setting_is_told_where_it_belongs(self):
        data = document()
        data["run"]["generation_preset"] = "deterministic_direct_answer_v1"
        self.assertEqual(request.ignored_request_fields(data),
                         ["run.generation_preset has no effect; it is read from overrides.generation_preset"])
        self.assertIsNone(request.request_from_dict(data).generation_preset)
        moved = document(overrides={"generation_preset": "deterministic_direct_answer_v1"})
        self.assertEqual(request.ignored_request_fields(moved), [])
        self.assertEqual(request.request_from_dict(moved).generation_preset, "deterministic_direct_answer_v1")

    def test_settings_the_schema_allows_but_nothing_reads_are_named(self):
        data = document(overrides={"chat_template_id": "x", "tokenizer_id": "y", "warmup_runs": 1, "measured_runs": 2})
        self.assertEqual(request.ignored_request_fields(data), [
            "overrides.%s has no effect in this Runner" % name
            for name in ("chat_template_id", "measured_runs", "tokenizer_id", "warmup_runs")])

    def test_nested_unknown_and_whole_unknown_sections(self):
        data = document(artifacts={"quantized_weights": {"uri": "a", "sha": "b"}}, generation={"top_k": 1})
        self.assertEqual(request.ignored_request_fields(data), [
            "artifacts.quantized_weights.sha has no effect in this Runner", "generation has no effect in this Runner"])

    def test_free_form_and_descriptive_fields_are_not_settings(self):
        data = document(spec_version="1", ontology_hints={"anything": 1}, metadata={"tags": ["a"], "notes": "n"},
                        cost={"notes": "n"}, runtime={"runtime_selector": {"accelerator": {"api": "metal"}}})
        self.assertEqual(request.ignored_request_fields(data), [])

    def test_a_run_config_wrapper_is_looked_into(self):
        data = {"run_config_id": "r", "request": document(overrides={"nope": 1})}
        self.assertEqual(request.ignored_request_fields(data), ["overrides.nope has no effect in this Runner"])

    def test_documents_of_another_shape_do_not_crash_the_check(self):
        for data in (None, [], "x", {"run": None}, {"run": []}, {"run_config_id": "r", "request": None}):
            self.assertEqual(request.ignored_request_fields(data), [], data)

    def test_the_table_is_what_the_loader_reads(self):
        weights = Recorder()
        sections = {name: Recorder() for name in request.REQUEST_FIELDS_READ if "." not in name}
        sections["run"].update(model="m", backend="llama.cpp")
        sections["artifacts"]["quantized_weights"] = weights
        outer = Recorder(sections)
        request.request_from_dict(outer)
        top_level = {name for name in request.REQUEST_FIELDS_READ if "." not in name}
        self.assertEqual(outer.asked - {"request", "run_config_id"}, top_level | {"ontology_hints"})
        sections["artifacts.quantized_weights"] = weights
        self.assertEqual({name: section.asked for name, section in sections.items()}, request.REQUEST_FIELDS_READ)

    def test_resume_is_read_and_then_overwritten_by_the_command_line(self):
        data = document()
        data["run"]["resume"] = True
        self.assertEqual(request.ignored_request_fields(data),
                         ["run.resume has no effect in a request file; pass --resume"])
        loaded, _, err = self.load(data)
        self.assertFalse(loaded.resume)
        self.assertIn("pass --resume", err)

    def test_names_cannot_drive_the_terminal_and_values_are_never_printed(self):
        data = document()
        data["run"]["\u001b[2J\u0007\nwarning: fake\u202e\u009b"] = "SECRET-VALUE"
        data["run"]["x" * 500] = 1
        lines = request.ignored_request_fields(data)
        self.assertEqual(len(lines), 2)
        for line in lines:
            self.assertTrue(line.isprintable())
            self.assertLess(len(line), 120)
            self.assertNotIn("SECRET", line)

    def test_a_setting_at_the_top_level_is_told_where_it_belongs(self):
        self.assertEqual(request.ignored_request_fields(document(generation_preset="x")),
                         ["generation_preset has no effect; it is read from overrides.generation_preset"])

    def test_a_name_with_two_homes_names_both(self):
        data = document()
        data["run"]["source"] = "x"
        self.assertEqual(request.ignored_request_fields(data), [
            "run.source has no effect; it is read from artifacts.quantized_weights.source or cost.source"])

    def test_settings_beside_a_wrapped_request_are_named(self):
        data = {"run_config_id": "r", "name": "n", "tags": [], "overrides": {"generation_preset": "x"},
                "metadata": {"evidence_source": "agent_dogfood"}, "generation_preset": "x", "overides": {},
                "request": document()}
        self.assertEqual(request.ignored_request_fields(data), [
            "generation_preset has no effect; it is read from overrides.generation_preset",
            "metadata beside request has no effect; put it inside request",
            "overides has no effect in this Runner",
            "overrides beside request has no effect; put it inside request"])

    def test_the_run_config_fields_are_the_schemas(self):
        path = os.path.join(os.path.dirname(__file__), "..", "..", "..", "schemas", "json", "run_config.schema.json")
        with open(path, encoding="utf-8") as handle:
            self.assertEqual(set(json.load(handle)["properties"]), request._RUN_CONFIG_FIELDS)

    def test_resume_gets_the_same_advice_wherever_it_is_put(self):
        self.assertEqual(request.ignored_request_fields(document(resume=True, overrides={"resume": True})), [
            "overrides.resume has no effect in a request file; pass --resume",
            "resume has no effect in a request file; pass --resume"])

    def test_shipped_examples_set_nothing_that_is_ignored(self):
        folder = os.path.join(os.path.dirname(__file__), "..", "..", "..", "schemas", "examples")
        names = [name for name in sorted(os.listdir(folder)) if name.startswith("run_config") and name.endswith(".json")]
        self.assertTrue(names)
        for name in names:
            with open(os.path.join(folder, name), encoding="utf-8") as handle:
                self.assertEqual(request.ignored_request_fields(json.load(handle)), [], name)

    def load(self, data, *command):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "request.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(data, handle)
            args = cli.build_parser().parse_args([*(command or ("run",)), "--request-file", path])
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                loaded = (cli._request_for_doctor if command else cli._request_from_args)(args)
        return loaded, out.getvalue(), err.getvalue()

    def test_the_command_line_warns_on_stderr_and_still_runs(self):
        data = document()
        data["run"]["generation_preset"] = "x"
        for command in ((), ("doctor",)):
            loaded, out, err = self.load(data, *command)
            self.assertEqual((loaded.model, out), ("m", ""))
            self.assertEqual(err, "warning: request file: run.generation_preset has no effect; it is read from "
                                  "overrides.generation_preset\n")


if __name__ == "__main__":
    unittest.main()
