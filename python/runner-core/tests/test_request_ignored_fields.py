"""Settings in a request file that the Runner will not act on are named, not dropped in silence."""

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
        request.request_from_dict(dict(sections))
        sections["artifacts.quantized_weights"] = weights
        self.assertEqual({name: section.asked for name, section in sections.items()}, request.REQUEST_FIELDS_READ)

    def test_shipped_examples_set_nothing_that_is_ignored(self):
        folder = "schemas/examples"
        names = [name for name in sorted(os.listdir(folder)) if name.startswith("run_config") and name.endswith(".json")]
        self.assertTrue(names)
        for name in names:
            with open(os.path.join(folder, name), encoding="utf-8") as handle:
                self.assertEqual(request.ignored_request_fields(json.load(handle)), [], name)

    def test_the_command_line_warns_on_stderr_and_still_runs(self):
        data = document()
        data["run"]["generation_preset"] = "x"
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "request.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(data, handle)
            args = cli.build_parser().parse_args(["run", "--request-file", path])
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                loaded = cli._request_from_args(args)
        self.assertEqual((loaded.model, out.getvalue()), ("m", ""))
        self.assertEqual(err.getvalue(), "warning: request file: run.generation_preset has no effect; it is read from "
                                         "overrides.generation_preset\n")


if __name__ == "__main__":
    unittest.main()
