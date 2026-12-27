"""Which checks are scored by a packaged offline evaluator, and how to call it.

Every evaluator offers the same steps: ``preflight`` before a model loads,
``run("prepare")`` for the cases, ``run("evaluate")`` for the replies, and
``input_receipt`` to prove the cases did not change in between. Functions are
looked up when called, so a check whose bundle is missing costs nothing until
it is selected.
"""
from infergrade import native_ifeval, public_evaluators


class IFEvalEvaluator:
    benchmark_id = "ifeval"
    protocol_id = native_ifeval.PROTOCOL_ID
    doctor_check_id = "native_ifeval_bundle"
    label = "IFEval evaluator"

    def preflight(self):
        return native_ifeval.preflight()

    def run(self, command, output_dir, limit=None, expected_identity=None):
        return native_ifeval.run_evaluator(command, output_dir, limit, expected_identity=expected_identity)

    def input_receipt(self, output_dir, expected_count):
        return native_ifeval.prepared_input_receipt(output_dir, expected_count)


class PublicEvaluator:
    doctor_check_id = "public_evaluators_bundle"

    def __init__(self, benchmark_id, label):
        self.benchmark_id, self.label = benchmark_id, label
        self.protocol_id = public_evaluators.PROTOCOL_IDS[benchmark_id]

    def preflight(self):
        return public_evaluators.preflight(self.benchmark_id)

    def run(self, command, output_dir, limit=None, expected_identity=None):
        return public_evaluators.run_evaluator(self.benchmark_id, command, output_dir, limit, expected_identity)

    def input_receipt(self, output_dir, expected_count):
        return public_evaluators.prepared_input_receipt(self.benchmark_id, output_dir, expected_count)


EVALUATORS = {
    item.benchmark_id: item for item in (
        IFEvalEvaluator(),
        PublicEvaluator(public_evaluators.IFBENCH, "IFBench scorer"),
        PublicEvaluator(public_evaluators.IFSTRUCT, "IFStruct validator"),
    )
}


def evaluators_for(benchmark_ids):
    return [EVALUATORS[item] for item in dict.fromkeys(benchmark_ids) if item in EVALUATORS]


def refuse_unsupported_checks(request, benchmark_ids):
    """Stop before any work when a selected check cannot be scored on this setup."""
    reason = public_evaluators.unsupported_reason(request, benchmark_ids)
    if reason:
        raise ValueError(reason)
