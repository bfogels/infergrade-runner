"""Command-line entrypoints for running and inspecting InferGrade bundles."""

import argparse
import contextlib
import getpass
import json
import os
import shlex
import socket
import sys
import subprocess
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from urllib.error import URLError

from infergrade import __version__, agent_tasks, capability_index_job, endpoint_performance, endpoint_tuner, engine_qualification, experimental_jobs, index_components, one_benchmark, public_harness, public_harness_helmet
from infergrade.analysis import recommend, summarize_bundle
from infergrade.autopilot import run_agent_work_loop
from infergrade.artifact_address import download_address
from infergrade.artifacts import artifact_cache_status, default_artifact_cache_dir, prune_partial_artifacts
from infergrade.benchmark_catalog import load_capability_catalog
from infergrade.doctor import run_doctor
from infergrade.environment import capture_environment
from infergrade import experimental_setup
from infergrade.images import install_known_images
from infergrade.adapters.openai_compatible import OpenAICompatibleAdapter
from infergrade.observed_runtime import (
    ObservedRuntimeError,
    discover_local_runtimes,
    provider_profiles,
)
from infergrade.observed_quick_suite import run_observed_quick_suite
from infergrade.pairing import (
    TokenIdentity,
    clear_rejected_pairing,
    clear_runner_profile,
    load_runner_profile,
    preferred_local_execution_mode,
    resolve_runner_api_token,
    resolve_runner_api_url,
    resolve_runner_execution_mode,
    resolve_runner_id,
    runner_api_credential_source,
    runner_profile_path,
    save_runner_profile,
)
from infergrade.profiles import DEPLOYMENT_PROFILES
from infergrade.request import request_from_cli, request_from_file
from infergrade.run_configs import request_from_run_config_document
from infergrade.measurement_readiness import EXIT_DEFERRED, MeasurementDeferred
from infergrade.runner import run_infergrade
from infergrade.runtimes import NativeRuntimeCommandError, install_llama_cpp_runtime, prepare_native_listener_runtime, runtime_manifest, select_llama_cpp_runtime, selected_llama_cpp_runtime
from infergrade.support import build_support_export, write_support_export
from infergrade.templates import render_run_config_template, render_run_request_template
from infergrade.transport import (
    InsecureApiUrlError,
    PrivateRunConfigError,
    RunnerConnectionError,
    RunnerTokenInvalidError,
    TokenOriginError,
    api_origin,
    fetch_run_config,
    list_run_configs,
    publish_run_config,
    redeem_runner_pairing,
    authorize_runner_device,
    DeviceAuthorizationUnavailable,
    require_secure_api_url,
    require_token_for,
    upload_bundle,
)
from infergrade.stop_latch import LATCH
from infergrade.utils import write_text
from infergrade.validators import validate_bundle
from infergrade.worker import run_worker_loop, run_worker_once


ADVANCED_COMMANDS = {
    "agent-tasks",
    "capability-index",
    "experimental-setup",
    "experimental-worker",
    "endpoint-performance",
    "engine-qualification",
    "index-components",
    "endpoint-tune",
    "public-benchmark",
    "helmet-rag",
    "run",
    "private-history",
    "run-job",
    "worker",
    "init-request",
    "init-run-config",
    "list-run-configs",
    "fetch-run-config",
    "publish-run-config",
    "run-config",
    "validate-bundle",
    "inspect-bundle",
    "recommend",
    "upload-bundle",
    "export-support",
    "install-images",
    "show-profiles",
    "show-capabilities",
    "observe-runtime",
    "bench",
}
DEFAULT_COMMANDS = ("benchmark-local", "doctor", "discover-runtimes", "models", "cache", "install-runtime", "pair", "unpair", "start")


class _InferGradeHelpFormatter(argparse.HelpFormatter):
    """Hide advanced command rows cleanly in the default command list."""

    def _format_action(self, action):  # pragma: no cover - exercised through CLI help tests
        if isinstance(action, argparse._SubParsersAction):
            action._choices_actions = [choice for choice in action._choices_actions if choice.help != argparse.SUPPRESS]
        return super()._format_action(action)


def _command_help(command: str, help_text: str, show_advanced: bool) -> str:
    """Hide non-canonical commands from default help while keeping them callable."""
    if command in ADVANCED_COMMANDS and not show_advanced:
        return argparse.SUPPRESS
    return help_text


def _add_api_token_argument(parser: argparse.ArgumentParser) -> argparse.Action:
    """Add the shared hosted-API token flag to a parser."""
    return parser.add_argument(
        "--api-token",
        help="Optional Hub/API token. Falls back to INFERGRADE_HUB_TOKEN, then INFERGRADE_API_TOKEN, then a paired local runner profile if unset.",
    )


def _add_run_token_argument(parser: argparse.ArgumentParser) -> None:
    """Add the optional run-scoped execution token flag to a parser."""
    parser.add_argument(
        "--run-token",
        help="Optional short-lived run execution token. Falls back to INFERGRADE_RUN_TOKEN if unset.",
    )


def _add_run_request_arguments(parser: argparse.ArgumentParser) -> None:
    """Attach the common run-request arguments used by multiple commands."""
    parser.add_argument("--request-file")
    parser.add_argument("--model")
    parser.add_argument("--backend")
    parser.add_argument("--tier")
    parser.add_argument("--quant-artifact")
    parser.add_argument("--quant-artifact-sha256")
    parser.add_argument("--quant-artifact-filename")
    parser.add_argument("--quant-artifact-revision")
    parser.add_argument("--use-case")
    parser.add_argument("--deployment-profile", dest="deployment_profiles", action="append")
    parser.add_argument("--execution-mode", choices=("local_native", "local_container", "cloud_container", "manual_external"))
    parser.add_argument("--output")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--backend-flags", action="append")
    parser.add_argument("--cuda-device", dest="cuda_device_uuids", action="append", help="Select a physical NVIDIA GPU UUID for native execution; repeat for a split selection.")
    parser.add_argument("--generation-preset")
    parser.add_argument("--cloud-provider")
    parser.add_argument("--cloud-instance-type")
    parser.add_argument("--backend-image")
    parser.add_argument("--artifact-cache-dir")
    parser.add_argument("--llama-cpp-cli-path", help="Explicit llama.cpp CLI binary for local_native runs.")
    parser.add_argument("--llama-cpp-server-path", help="Explicit llama.cpp server binary for local_native runs.")
    parser.add_argument("--llama-cpp-perplexity-path", help="Explicit llama.cpp perplexity binary for local_native fidelity runs.")
    parser.add_argument("--cost-source")
    parser.add_argument("--hourly-rate-usd", type=float)
    parser.add_argument("--capability", default="auto")
    parser.add_argument("--submitter")
    parser.add_argument("--notes")
    parser.add_argument(
        "--real-run",
        action="store_true",
        help="Attempt real backend execution. Initial implementation still focuses on simulated mode.",
    )


READINESS_HELP = (
    "On macOS with native llama.cpp, this command checks the kernel memory pressure level before resolving and "
    "loading the model and before each speed profile. If the host is not ready it launches nothing more, scores "
    "nothing and exits 75; rerun with --resume and the same --output to continue. Listener jobs (start, worker, "
    "run-job) and benchmark-local do not take these readings."
)


def _when_used(parser: argparse.ArgumentParser, add_arguments) -> None:
    """Give a command its options only when it is the command that runs.

    For a command whose options come from a module that reads files when it is imported: no other command waits for
    that, or fails with it.
    """
    parse = parser.parse_known_args

    def parse_known_args(args=None, namespace=None):
        parser.parse_known_args = parse
        add_arguments(parser, args)
        return parse(args, namespace)

    parser.parse_known_args = parse_known_args


def _capability_index_arguments(parser: argparse.ArgumentParser, words=None) -> None:
    """The index run's own commands and options. A copy of Runner without the files of the run gets a command that says so."""
    try:
        index = capability_index_job.index_run()
        named = index.named_index(words)
        with index.working_by(named):  # its tiers and options are those of the index that the line names
            index.add_arguments(parser, bool(named))
    except public_harness.HarnessError as error:
        parser.add_argument("words", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
        parser.set_defaults(index_refusal=str(error))


def _capability_index(args: argparse.Namespace) -> int:
    if getattr(args, "index_refusal", None):
        print("capability index: %s" % args.index_refusal, file=sys.stderr)
        return 2
    return capability_index_job.index_run().command(args)


def build_parser(show_advanced: bool = False) -> argparse.ArgumentParser:
    """Build the top-level InferGrade CLI parser."""
    parser = argparse.ArgumentParser(
        prog="infergrade",
        formatter_class=_InferGradeHelpFormatter,
        epilog="Run `infergrade --all --help` to list advanced and compatibility commands.",
    )
    parser.add_argument("--version", action="version", version="%(prog)s " + __version__)
    parser.add_argument("--all", action="store_true", help=argparse.SUPPRESS)
    metavar = None if show_advanced else "{%s}" % ",".join(DEFAULT_COMMANDS)
    subparsers = parser.add_subparsers(dest="command", required=True, metavar=metavar)

    run_parser = subparsers.add_parser("run", help=_command_help("run", "Run or simulate an InferGrade bundle.", show_advanced), epilog=READINESS_HELP)
    _add_run_request_arguments(run_parser)

    history_parser = subparsers.add_parser("private-history", help=_command_help("private-history", "Read local private benchmark metadata.", show_advanced))
    history_parser.add_argument("--json", action="store_true")

    local_parser = subparsers.add_parser("benchmark-local", help="Score a local GGUF privately; keep the report on this machine.")
    local_parser.add_argument("--model-file", required=True)
    local_parser.add_argument("--use-case", choices=("general_assistant", "agentic_coding", "reasoning"), default="general_assistant")
    local_parser.add_argument("--tier", choices=("canary", "standard"), default="canary")
    local_parser.add_argument("--llama-cpp-cli-path", required=True)
    local_parser.add_argument("--llama-cpp-server-path", required=True)
    local_parser.add_argument("--cuda-device", dest="cuda_device_uuids", action="append", help="Physical NVIDIA GPU UUID; repeat to split across selected GPUs.")
    local_parser.add_argument("--json", action="store_true")

    doctor_parser = subparsers.add_parser("doctor", help="Check whether this machine is ready to benchmark.")
    doctor_actions = set(doctor_parser._actions)
    _add_run_request_arguments(doctor_parser)
    for action in doctor_parser._actions:
        if action not in doctor_actions:
            action.help = argparse.SUPPRESS
    doctor_parser.add_argument("--api-url", help=argparse.SUPPRESS)
    doctor_parser.add_argument("--run-config-id", help=argparse.SUPPRESS)
    doctor_api_token = _add_api_token_argument(doctor_parser)
    doctor_api_token.help = argparse.SUPPRESS
    doctor_parser.add_argument("--json", action="store_true", help="Print the complete machine-readable report.")

    models_parser = subparsers.add_parser("models", help="Find local GGUF and Hugging Face/vLLM checkpoints; explicitly convert supported checkpoints.")
    model_commands = models_parser.add_subparsers(dest="model_action", required=True)
    model_list = model_commands.add_parser("list", help="Read local model metadata; no downloads or conversion.")
    model_list.add_argument("--folder", action="append", help="Additional model folder; repeat as needed.")
    model_list.add_argument("--converter", help="Explicit local llama.cpp convert_hf_to_gguf.py for architecture support checks.")
    model_list.add_argument("--json", action="store_true")
    model_convert = model_commands.add_parser("convert", help="Convert a complete supported Safetensors checkpoint into a new GGUF file.")
    model_convert.add_argument("--folder", required=True)
    model_convert.add_argument("--converter", required=True)
    model_convert.add_argument("--output", required=True, help="New output .gguf; f16 may need substantial disk space.")
    model_convert.add_argument("--outtype", choices=("f16", "bf16", "f32"), default="f16")
    model_convert.add_argument("--json", action="store_true")

    discover_parser = subparsers.add_parser(
        "discover-runtimes",
        help="Find supported model servers on their standard loopback ports.",
    )
    discover_parser.add_argument("--timeout-seconds", type=float, default=0.35)
    discover_parser.add_argument("--json", action="store_true", help="Print redacted observed-runtime receipts.")

    validate_parser = subparsers.add_parser("validate-bundle", help=_command_help("validate-bundle", "Validate an existing bundle.", show_advanced))
    validate_parser.add_argument("path")

    inspect_parser = subparsers.add_parser("inspect-bundle", help=_command_help("inspect-bundle", "Summarize a bundle.", show_advanced))
    inspect_parser.add_argument("path")

    recommend_parser = subparsers.add_parser("recommend", help=_command_help("recommend", "Compute local frontier-style recommendations.", show_advanced))
    recommend_parser.add_argument("paths", nargs="+")
    recommend_parser.add_argument("--use-case")
    recommend_parser.add_argument("--deployment-profile")
    recommend_parser.add_argument("--max-vram-gb", type=float)
    recommend_parser.add_argument("--verification-level", action="append")

    init_parser = subparsers.add_parser("init-request", help=_command_help("init-request", "Generate a starter run request template.", show_advanced))
    init_parser.add_argument("--format", choices=("yaml", "json"), default="yaml")
    init_parser.add_argument("--output")
    init_parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    init_parser.add_argument("--backend", default="llama.cpp")
    init_parser.add_argument("--tier", default="canary")
    init_parser.add_argument("--use-case")

    upload_parser = subparsers.add_parser("upload-bundle", help=_command_help("upload-bundle", "Upload a local bundle to a InferGrade API.", show_advanced))
    upload_parser.add_argument("path")
    upload_parser.add_argument("--api-url", required=True)
    _add_api_token_argument(upload_parser)

    support_parser = subparsers.add_parser(
        "export-support",
        help=_command_help("export-support", "Write a compact support export for a local run or runner session.", show_advanced),
    )
    support_parser.add_argument("--run-dir", help="Optional run output directory to include in the support export.")
    support_parser.add_argument("--execution-mode", help="Optional execution mode override for environment capture.")
    support_parser.add_argument("--output", help="Optional output path. Prints JSON to stdout when omitted.")

    install_images_parser = subparsers.add_parser(
        "install-images",
        help=_command_help("install-images", "Build the local InferGrade runtime and capability images.", show_advanced),
    )
    install_images_parser.add_argument(
        "--image",
        help="Optional specific image tag to build locally, for example infergrade-llama-cpp:local.",
    )
    install_images_parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force a rebuild of local InferGrade images even if they already exist.",
    )

    cache_parser = subparsers.add_parser("cache", help="Inspect or clean the local artifact cache.")
    cache_parser.add_argument("--artifact-cache-dir", default=default_artifact_cache_dir())
    cache_parser.add_argument("--status", action="store_true", help="Print artifact cache size and free-space details.")
    cache_parser.add_argument("--prune-partials", action="store_true", help="Remove interrupted artifact downloads.")
    cache_parser.add_argument("--dry-run", action="store_true", help="Report what would be removed without deleting files.")
    cache_parser.add_argument("--partial-min-age-seconds", type=int, default=3600, help="Only prune partial downloads at least this old.")
    cache_parser.add_argument("--download-starter", action="store_true", help=argparse.SUPPRESS)
    cache_parser.add_argument("--managed-status", action="store_true")
    cache_parser.add_argument("--clear-unkept", action="store_true")
    cache_parser.add_argument("--artifact-id")
    cache_parser.add_argument("--keep", choices=("yes", "no"))
    cache_parser.add_argument("--limit-gb", choices=("25", "50", "100", "200", "none"))
    cache_parser.add_argument("--trim-oldest", action="store_true", help="Trim unkept owned downloads when setting a limit; active cache readers block deletion.")
    cache_parser.add_argument("--budget-status", action="store_true")
    cache_parser.add_argument("--json", action="store_true", help="Print the complete machine-readable result.")

    runtime_parser = subparsers.add_parser("install-runtime", help="Inspect, install, or select an explicit managed runtime.")
    runtime_parser.add_argument("--runtime", choices=("llama.cpp",), default="llama.cpp")
    runtime_parser.add_argument("--runtime-id")
    runtime_parser.add_argument("--execute", action="store_true", help="Run the manifest install command after inspecting the plan.")
    runtime_parser.add_argument("--select-existing", action="store_true", help="Select existing local binaries as the managed runtime.")
    runtime_parser.add_argument("--llama-cpp-cli-path")
    runtime_parser.add_argument("--llama-cpp-server-path")
    runtime_parser.add_argument("--llama-cpp-perplexity-path")
    runtime_parser.add_argument("--list", action="store_true", help="Print the Runner-owned known-good runtime manifest.")
    runtime_parser.add_argument("--json", action="store_true", help="Print the complete machine-readable result.")

    pair_parser = subparsers.add_parser("pair", help="Pair this local machine with InferGrade Hub and save a reusable runner profile.")
    pair_parser.add_argument("--api-url", default="https://api.infergrade.com")
    pair_parser.add_argument("--prompt-pair-code", action="store_true", help="Enter a Hub-issued code using hidden input instead of device authorization.")
    pair_parser.add_argument("--pair-code")
    pair_parser.add_argument("--pair-code-stdin", action="store_true", help="Read the one-time pair code from stdin.")
    pair_parser.add_argument("--label", "--runner-label", dest="label", help="Optional machine label; defaults to this hostname.")
    pair_parser.add_argument("--hostname")
    pair_parser.add_argument("--json", action="store_true", help="Print the complete machine-readable result.")
    pair_parser.add_argument("--start", action="store_true", help="Start listening immediately after pairing.")

    unpair_parser = subparsers.add_parser("unpair", help="Remove the saved local runner pairing profile.")
    unpair_parser.add_argument("--print-path", action="store_true", help="Only print where the pairing is saved; remove nothing.")
    unpair_parser.add_argument("--json", action="store_true", help="Print the complete machine-readable result.")

    init_config_parser = subparsers.add_parser(
        "init-run-config",
        help=_command_help("init-run-config", "Generate a starter server-style run config document.", show_advanced),
    )
    init_config_parser.add_argument("--format", choices=("yaml", "json"), default="json")
    init_config_parser.add_argument("--output")
    init_config_parser.add_argument("--name", default="General assistant canary run")
    init_config_parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    init_config_parser.add_argument("--backend", default="llama.cpp")
    init_config_parser.add_argument("--tier", default="canary")
    init_config_parser.add_argument("--use-case")

    list_configs_parser = subparsers.add_parser("list-run-configs", help=_command_help("list-run-configs", "List server-side run configs.", show_advanced))
    list_configs_parser.add_argument("--api-url", required=True)
    _add_api_token_argument(list_configs_parser)

    fetch_config_parser = subparsers.add_parser("fetch-run-config", help=_command_help("fetch-run-config", "Fetch a run config from the API.", show_advanced))
    fetch_config_parser.add_argument("--api-url", required=True)
    fetch_config_parser.add_argument("--run-config-id", required=True)
    fetch_config_parser.add_argument("--output")
    _add_api_token_argument(fetch_config_parser)

    publish_config_parser = subparsers.add_parser(
        "publish-run-config",
        help=_command_help("publish-run-config", "Publish a run config to the API.", show_advanced),
    )
    _add_run_request_arguments(publish_config_parser)
    publish_config_parser.add_argument("--api-url", required=True)
    publish_config_parser.add_argument("--name", required=True)
    publish_config_parser.add_argument("--description")
    publish_config_parser.add_argument("--created-by")
    _add_api_token_argument(publish_config_parser)

    run_config_parser = subparsers.add_parser("run-config", help=_command_help("run-config", "Fetch a run config from the API and execute it.", show_advanced), epilog=READINESS_HELP)
    run_config_parser.add_argument("--api-url", required=True)
    run_config_parser.add_argument("--run-config-id", required=True)
    run_config_parser.add_argument("--output")
    run_config_parser.add_argument(
        "--real-run",
        action="store_true",
        help="Attempt real backend execution. Initial implementation still focuses on simulated mode.",
    )
    run_config_parser.add_argument("--resume", action="store_true")
    _add_api_token_argument(run_config_parser)

    run_job_parser = subparsers.add_parser(
        "run-job",
        help=_command_help("run-job", "Claim and execute one Hub-backed run job with automatic upload.", show_advanced),
    )
    run_job_parser.add_argument("--api-url")
    run_job_parser.add_argument("--run-id")
    run_job_parser.add_argument("--run-config-id")
    run_job_parser.add_argument("--execution-mode", choices=("local_container", "local_native", "cloud_container"))
    run_job_parser.add_argument("--worker-id")
    run_job_parser.add_argument("--provider-id")
    run_job_parser.add_argument("--instance-type-id")
    run_job_parser.add_argument("--hostname")
    run_job_parser.add_argument(
        "--simulate",
        action="store_true",
        help="Use simulated execution for this run job instead of real execution.",
    )
    _add_api_token_argument(run_job_parser)
    _add_run_token_argument(run_job_parser)

    from infergrade.speed_bench import BENCH_HELP, add_bench_parser

    add_bench_parser(subparsers, _command_help("bench", BENCH_HELP, show_advanced))

    gpu_parser = subparsers.add_parser("gpu-choice", help="Select physical NVIDIA GPUs for this machine's native benchmarks.")
    gpu_parser.add_argument("action", choices=("status", "select", "reset"))
    gpu_parser.add_argument("--cuda-device", dest="cuda_device_uuids", action="append")
    gpu_parser.add_argument("--json", action="store_true")

    admission_parser = subparsers.add_parser("admission", help="Pause or resume new machine benchmark claims without interrupting active work.")
    admission_parser.add_argument("action", choices=("status", "pause", "resume"))
    admission_parser.add_argument("--json", action="store_true")

    start_parser = subparsers.add_parser("start", help="Start a long-lived local runner that listens for Hub-backed local jobs.")
    start_parser.add_argument("--api-url")
    start_parser.add_argument("--execution-mode", choices=("local_container", "local_native"))
    start_parser.add_argument("--worker-id")
    start_parser.add_argument("--hostname")
    start_parser.add_argument("--poll-interval-seconds", type=float, default=10.0)
    start_parser.add_argument("--max-jobs", type=int)
    start_parser.add_argument("--once", action="store_true", help="Take at most one ordinary job, then stop. Takes no capability index job.")
    start_parser.add_argument(
        "--autopilot",
        action="store_true",
        help="Materialize and execute the paired benchmark agent's bounded Hub work plan, then exit. Takes no capability index job.",
    )
    start_parser.add_argument(
        "--simulate",
        action="store_true",
        help="Use simulated execution when the local runner claims jobs. Takes no capability index job.",
    )
    index_choice = start_parser.add_mutually_exclusive_group()
    index_choice.add_argument(
        "--capability-index",
        action="store_true",
        default=True,
        help="The default: also take capability index jobs, one job of either kind at a time. This machine downloads the model that a job names, a pinned server "
             "and the benchmark tools, and sends each finished run to the Hub.",
    )
    index_choice.add_argument("--no-capability-index", dest="capability_index", action="store_false", help="Take ordinary jobs only.")
    start_parser.add_argument("--files", metavar="DIR", help="Folder for the models and servers that capability index jobs download. It has to be there already. Default: ~/.cache/infergrade/capability-index, which is made")
    start_parser.add_argument("--state", metavar="DIR", help="Folder for capability index jobs and their results. Default: ~/.infergrade/experimental-jobs")
    start_parser.add_argument("--json", action="store_true", help="Print the final machine-readable worker summary.")
    _add_api_token_argument(start_parser)

    worker_parser = subparsers.add_parser("worker", help=_command_help("worker", "Claim and execute API-backed run jobs.", show_advanced))
    worker_parser.add_argument("--api-url")
    worker_parser.add_argument("--execution-mode", choices=("local_container", "local_native", "cloud_container"))
    worker_parser.add_argument("--worker-id")
    worker_parser.add_argument("--run-id")
    worker_parser.add_argument("--run-config-id")
    worker_parser.add_argument("--provider-id")
    worker_parser.add_argument("--instance-type-id")
    worker_parser.add_argument("--hostname")
    worker_parser.add_argument("--poll-interval-seconds", type=float, default=10.0)
    worker_parser.add_argument("--max-jobs", type=int)
    worker_parser.add_argument("--once", action="store_true")
    worker_parser.add_argument(
        "--simulate",
        action="store_true",
        help="Use simulated execution when the worker runs claimed jobs.",
    )
    _add_api_token_argument(worker_parser)

    profiles_parser = subparsers.add_parser("show-profiles", help=_command_help("show-profiles", "Show deployment profiles.", show_advanced))
    profiles_parser.set_defaults(_profiles=True)

    capabilities_parser = subparsers.add_parser("show-capabilities", help=_command_help("show-capabilities", "Show capability suites.", show_advanced))
    capabilities_parser.set_defaults(_capabilities=True)

    observe_parser = subparsers.add_parser(
        "observe-runtime",
        help=_command_help(
            "observe-runtime",
            "Run a non-comparable quick suite against an existing local model server.",
            show_advanced,
        ),
    )
    observe_parser.add_argument(
        "--endpoint",
        help="Loopback OpenAI-compatible server URL; optional with a provider on its standard port.",
    )
    observe_parser.add_argument(
        "--provider",
        choices=("ollama", "lm_studio", "llama_server", "vllm", "tgi"),
        help="Optional compatibility hint; this is not verified runtime identity.",
    )
    observe_parser.add_argument(
        "--model-id",
        help="In-memory model selector; receipts retain only labels that pass the public-label filter.",
    )
    observe_parser.add_argument(
        "--model-id-stdin",
        action="store_true",
        help="Read the in-memory model selector from stdin to avoid shell history.",
    )
    observe_parser.add_argument("--tier", choices=("canary", "standard", "gold"), default="canary")
    observe_parser.add_argument("--max-tokens", type=int, default=512)
    observe_parser.add_argument("--probe-timeout-seconds", type=float, default=2.0)
    observe_parser.add_argument("--generation-timeout-seconds", type=float, default=300.0)
    observe_parser.add_argument("--output", help="Optional path for the redacted observed result.")

    harness_parser = subparsers.add_parser(
        "public-benchmark",
        help=_command_help("public-benchmark", "Experimental: run a pinned public benchmark harness against a local model.", show_advanced),
    )
    public_harness.add_arguments(harness_parser)

    helmet_parser = subparsers.add_parser(
        "helmet-rag",
        help=_command_help("helmet-rag", "Experimental: run HELMET's fixed-passage questions against a local model server.", show_advanced),
    )
    public_harness_helmet.add_arguments(helmet_parser)

    performance_parser = subparsers.add_parser(
        "endpoint-performance",
        help=_command_help("endpoint-performance", "Experimental: time a local model server under a fixed load.", show_advanced),
    )
    endpoint_performance.add_arguments(performance_parser)

    qualification_parser = subparsers.add_parser(
        "engine-qualification",
        help=_command_help("engine-qualification", "Experimental: compare a new llama.cpp build with the one in use.", show_advanced),
    )
    engine_qualification.add_arguments(qualification_parser)
    tuner_parser = subparsers.add_parser(
        "endpoint-tune",
        help=_command_help("endpoint-tune", "Experimental: plan performance runs that find a setup for your traffic.", show_advanced),
    )
    endpoint_tuner.add_arguments(tuner_parser)

    agent_parser = subparsers.add_parser(
        "agent-tasks",
        help=_command_help("agent-tasks", "Experimental: run pinned Terminal-Bench tasks against a local model.", show_advanced),
    )
    agent_tasks.add_arguments(agent_parser)

    index_parser = subparsers.add_parser(
        "index-components",
        help=_command_help("index-components", "Experimental: check finished benchmark runs against the draft rules for a capability index.", show_advanced),
    )
    index_components.add_arguments(index_parser)

    index_run_parser = subparsers.add_parser(
        "capability-index",
        help=_command_help("capability-index", "Experimental: run the capability index for one model file on this machine.", show_advanced),
    )
    _when_used(index_run_parser, _capability_index_arguments)

    jobs_parser = subparsers.add_parser(
        "experimental-worker",
        help=_command_help("experimental-worker", "Experimental: run typed benchmark jobs queued by the paired Hub.", show_advanced),
    )
    experimental_jobs.add_arguments(jobs_parser)

    setup_parser = subparsers.add_parser(
        "experimental-setup",
        help=_command_help("experimental-setup", "Experimental: name one model and server for the experimental worker.", show_advanced),
    )
    experimental_setup.add_arguments(setup_parser)

    return parser


def _warn_ignored_field(line: str) -> None:
    """Standard error only: commands print machine-readable results on standard output."""
    print("warning: request file: %s" % line, file=sys.stderr)


def _request_from_args(args: argparse.Namespace):
    """Resolve a RunRequest from either a request file or direct CLI flags."""
    if args.request_file:
        request = request_from_file(args.request_file, simulate=not args.real_run, warn=_warn_ignored_field)
        request.resume = bool(args.resume)
        if args.output:
            request.output_dir = args.output
        return request
    missing = [name for name in ("model", "backend", "tier") if getattr(args, name) is None]
    if missing:
        raise SystemExit("Missing required arguments for run: %s" % ", ".join(missing))
    return request_from_cli(args)


def _reject_unavailable_standalone_upload(request) -> None:
    """Fail before compute when a standalone command promises an upload it cannot perform."""
    if not request.upload:
        return
    raise SystemExit(
        "Standalone `infergrade run --upload` cannot perform a run-scoped Hub upload, "
        "so no benchmark was started. For normal publication, queue the setup from Hub Build "
        "and keep `infergrade start` listening. To keep a local staged bundle, remove `--upload` "
        "(or set `run.upload` to false). Authorized catalog operators can validate the bundle "
        "and use `infergrade upload-bundle` separately."
    )


def _request_for_doctor(args: argparse.Namespace):
    """Resolve the optional request context used by the doctor command."""
    if args.run_config_id:
        if not args.api_url:
            raise SystemExit("--api-url is required when --run-config-id is provided to doctor.")
        api_url = _require_secure_hub_api_url(args.api_url)
        try:
            payload = fetch_run_config(api_url, args.run_config_id, api_token=args.api_token)
        except (URLError, InsecureApiUrlError) as exc:
            raise SystemExit("Failed to fetch run config %s from %s: %s" % (args.run_config_id, api_url, exc))
        return request_from_run_config_document(payload, simulate=False)
    if args.request_file:
        return request_from_file(args.request_file, simulate=False, warn=_warn_ignored_field)
    provided = any(getattr(args, name, None) is not None for name in ("model", "backend", "tier"))
    if provided:
        missing = [name for name in ("model", "backend", "tier") if getattr(args, name) is None]
        if missing:
            raise SystemExit("Missing required arguments for doctor request context: %s" % ", ".join(missing))
        request = request_from_cli(args)
        request.simulate = False
        return request
    return None


def _require_runner_api_url(api_url: Optional[str], api_token: Optional[str] = None, run_token: Optional[str] = None) -> str:
    """Resolve the API URL for paired-runner commands or stop with a helpful error.

    The saved pairing's token goes to its own Hub alone, so another URL stops here unless a token for it was given.
    """
    resolved = resolve_runner_api_url(api_url)
    if resolved:
        resolved = _require_secure_hub_api_url(resolved)
        try:
            require_token_for(resolved, api_token=api_token, run_token=run_token)
        except TokenOriginError as exc:
            raise SystemExit(str(exc))
        return resolved
    raise SystemExit(
        "No pairing profile found. Open https://infergrade.com/?tab=setup, create a pairing code, "
        "then run `infergrade pair --api-url https://api.infergrade.com --pair-code-stdin`."
    )


def _require_secure_hub_api_url(api_url: str) -> str:
    """Resolve CLI Hub API URLs through the runner transport security policy."""
    try:
        return require_secure_api_url(api_url)
    except InsecureApiUrlError as exc:
        raise SystemExit(str(exc))


def _resolve_local_execution_mode(execution_mode: Optional[str], allow_cloud: bool = False) -> str:
    """Resolve the execution mode for paired-runner commands."""
    if execution_mode:
        return execution_mode
    resolved = resolve_runner_execution_mode(None)
    if allow_cloud:
        return resolved
    if resolved == "cloud_container":
        return preferred_local_execution_mode()
    return resolved


def _resolve_runner_worker_id(worker_id: Optional[str], execution_mode: Optional[str] = None) -> Optional[str]:
    """Resolve the durable runner identifier for paired local-runner commands."""
    if worker_id:
        return resolve_runner_id(worker_id)
    if execution_mode in (None, "local_container", "local_native"):
        return resolve_runner_id(None)
    return None


def _resolve_pair_code(args) -> str:
    """Resolve a pairing code without requiring the secret in shell history."""
    env_pair_code = (os.environ.get("INFERGRADE_PAIR_CODE") or "").strip()
    if env_pair_code:
        return env_pair_code
    if getattr(args, "pair_code_stdin", False):
        if sys.stdin.isatty():
            return _resolve_pair_code(argparse.Namespace(prompt_pair_code=True))
        pair_code = sys.stdin.read().strip()
        if pair_code:
            return pair_code
        raise SystemExit("--pair-code-stdin was set but stdin did not contain a pair code.")
    if getattr(args, "pair_code", None):
        print(
            "Warning: --pair-code <value> may leak into shell history or process listings; prefer INFERGRADE_PAIR_CODE or --pair-code-stdin.",
            file=sys.stderr,
        )
        return str(args.pair_code).strip()
    if getattr(args, "prompt_pair_code", False):
        if not sys.stdin.isatty():
            raise SystemExit("Hidden-input pairing needs a terminal. Use INFERGRADE_PAIR_CODE or --pair-code-stdin.")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", getpass.GetPassWarning)
                pair_code = getpass.getpass("Hub pairing code (hidden): ").strip()
        except getpass.GetPassWarning:
            raise SystemExit("Unable to hide input. Use INFERGRADE_PAIR_CODE or --pair-code-stdin.")
        except (EOFError, KeyboardInterrupt):
            raise SystemExit("Pairing cancelled.")
        if not pair_code:
            raise SystemExit("No pairing code entered.")
        return pair_code
    return ""


def _exit_for_invalid_runner_token(exc: RunnerTokenInvalidError, api_token: Optional[str]) -> None:
    """Stop after Hub rejected a token, and remove the saved pairing if that is the one whose token it was.

    The error says which token its request carried. Where it does not, it is the one that the command handed over.
    Nothing is resolved again here: the profile or the environment can hold another token by now.
    """
    removed = clear_rejected_pairing(exc.rejected or TokenIdentity(api_token))
    suffix = " Cleared saved runner profile at %s." % runner_profile_path() if removed else ""
    raise SystemExit("%s%s" % (str(exc), suffix))


def _format_bytes(value: object) -> str:
    """Format byte counts for concise human CLI summaries."""
    try:
        size = max(0.0, float(value or 0))
    except (TypeError, ValueError):
        size = 0.0
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return ("%.1f %s" % (size, unit)).replace(".0 ", " ")
        size /= 1024
    return "0 B"


def _doctor_summary(report: Dict) -> str:
    """Render the zero-config readiness answer before diagnostic detail."""
    checks = list(report.get("checks") or [])
    hardware = next((item.get("details") or {} for item in checks if item.get("id") == "hardware_snapshot"), {})
    accelerator = hardware.get("accelerator_model") or hardware.get("cpu_model") or "Hardware detected"
    memory = hardware.get("memory_gb")
    try:
        memory_label = "%g GB" % float(memory)
    except (TypeError, ValueError):
        memory_label = "memory unknown"
    architecture = "unified memory" if hardware.get("memory_architecture") == "unified_memory" else "system memory"
    api = str(hardware.get("accelerator_api") or "").upper()
    headline = "✓ Ready to benchmark" if report.get("ok") else "✗ Not ready to benchmark"
    lines = [headline, "%s · %s %s%s" % (accelerator, memory_label, architecture, " · %s" % api if api else "")]
    problems = [item for item in checks if item.get("status") in {"warning", "error"} or item.get("ok") is False]
    for item in problems:
        marker = "!" if item.get("status") == "warning" else "✗"
        lines.append("%s %s" % (marker, item.get("message") or item.get("id") or "Readiness issue"))
    if report.get("ok"):
        lines.append("Next: choose a benchmark at https://infergrade.com/?tab=build")
    else:
        lines.append("Run `infergrade doctor --json` for complete diagnostics.")
    return "\n".join(lines)


def _cache_summary(payload: Dict, pruning: bool = False) -> str:
    if pruning:
        action = "Would remove" if payload.get("dry_run") else "Removed"
        return "%s %s partial download%s · %s" % (
            action,
            payload.get("removed_count", 0),
            "" if payload.get("removed_count") == 1 else "s",
            payload.get("cache_dir") or "artifact cache",
        )
    return "Artifact cache · %s across %s model%s\n%s free · %s partial download%s" % (
        _format_bytes(payload.get("artifact_bytes") or payload.get("total_bytes")),
        payload.get("artifact_count", payload.get("total_count", 0)),
        "" if payload.get("artifact_count", payload.get("total_count", 0)) == 1 else "s",
        _format_bytes(payload.get("free_bytes")),
        payload.get("partial_count", 0),
        "" if payload.get("partial_count") == 1 else "s",
    )


def _runtime_summary(payload: Dict) -> str:
    runtime = payload.get("runtime") or {}
    current = payload.get("current_selection") or {}
    current_cli = ((current.get("binaries") or {}).get("cli") or "").strip()
    lines = ["llama.cpp runtime · %s" % (runtime.get("version_label") or runtime.get("runtime_id") or "managed")]
    if payload.get("action") == "installed":
        lines[0] = "✓ Installed and selected %s" % (runtime.get("version_label") or "llama.cpp")
    elif payload.get("supported_on_this_platform"):
        lines.append("Ready to install · run again with `--execute`.")
    elif not payload.get("message"):
        lines.append("This managed runtime does not match the current platform.")
    if current_cli:
        if os.path.exists(current_cli):
            lines.append("Current selection: %s" % (current.get("version_label") or current.get("runtime_id") or "local binary"))
        else:
            lines.append("Current selection needs repair: its binary no longer exists.")
    if payload.get("message"):
        lines.append(payload["message"])
    lines.append("Use `infergrade install-runtime --json` for provenance and binary details.")
    return "\n".join(lines)


def _runtime_manifest_summary(payload: Dict) -> str:
    lines = ["Known llama.cpp runtimes"]
    for runtime in payload.get("runtimes") or []:
        support = runtime.get("support_tier") or runtime.get("source") or "available"
        lines.append("- %s · %s" % (runtime.get("version_label") or runtime.get("runtime_id"), support))
    lines.append("Use `infergrade install-runtime --list --json` for the complete manifest.")
    return "\n".join(lines)


def _native_runtime_error(exc: NativeRuntimeCommandError) -> int:
    """Report a native runtime command failure on stderr without its raw output; nothing goes to stdout."""
    command = "infergrade-runner runtime %s" % exc.operation
    # Never suggest repeating a mutating install; point to the read-only status command instead.
    check = ("The installation is unconfirmed. The selected runtime may have changed. "
             "Check with the read-only `infergrade-runner runtime status` before any retry.")
    if exc.kind == "missing_cli":
        message = ("the native InferGrade Runner CLI (infergrade-runner) is not on PATH. Install it, or use "
                   "Desktop → Make runtime ready. Docker and WSL are optional.")
    elif exc.kind == "command_error":
        message = "could not run the native Runner command or read its output. "
        message += check if exc.operation == "install" else "Check that infergrade-runner works on this machine."
    elif exc.operation == "install":
        detail = {"operation_failed": "failed (exit %s)" % exc.returncode,
                  "invalid_receipt": "returned output that is not a runtime receipt",
                  "unconfirmed": "did not confirm the requested runtime selection"}.get(exc.kind, "did not complete")
        message = "the native runtime install %s. %s" % (detail, check)
    elif exc.kind == "operation_failed":  # plan and list are read-only
        message = ("`%s` failed (exit %s). Run that read-only command directly "
                   "to see it." % (command, exc.returncode))
    else:
        message = ("`%s` returned output that is not a runtime receipt. Run that read-only command directly to "
                   "inspect it." % command)
    print("infergrade install-runtime: %s" % message, file=sys.stderr)
    return 1


LISTENS = ("start", "worker")  # these go on until somebody stops them


def main(argv: Optional[list] = None) -> int:
    """Run the InferGrade CLI."""
    LATCH.take_from_environment()
    try:
        return _main(argv)
    except KeyboardInterrupt:
        given = list(argv) if argv is not None else sys.argv[1:]
        if next((word for word in given if not word.startswith("-")), None) not in LISTENS:
            raise
        print("Runner stopped, as it was asked to.", file=sys.stderr, flush=True)  # the ordinary end of a listener, and no fault
        return 130


def _main(argv: Optional[list] = None) -> int:
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    parser = build_parser(show_advanced="--all" in raw_argv)
    args = parser.parse_args(argv)

    if args.command == "private-history":
        from infergrade.private_benchmark import private_benchmark_history
        try:
            result = private_benchmark_history()
        except (OSError, ValueError, RuntimeError) as exc:
            raise SystemExit("Private history unavailable: %s" % exc) from exc
        print(json.dumps(result, sort_keys=True) if args.json else
              "Private benchmarks on this machine: %s" % len(result["results"]))
        return 0

    if args.command == "public-benchmark":
        return public_harness.command(args)

    if args.command == "helmet-rag":
        return public_harness_helmet.command(args)

    if args.command == "agent-tasks":
        return agent_tasks.command(args)

    if args.command == "index-components":
        return index_components.command(args)
    if args.command == "capability-index":
        return _capability_index(args)
    if args.command == "experimental-setup":
        return experimental_setup.command(args)
    if args.command == "experimental-worker":
        return experimental_jobs.command(args, "" if args.clear_hold else _require_runner_api_url(args.api_url))
    if args.command == "endpoint-performance":
        return endpoint_performance.command(args)
    if args.command == "engine-qualification":
        return engine_qualification.command(args)
    if args.command == "endpoint-tune":
        return endpoint_tuner.command(args)

    if args.command == "benchmark-local":
        from infergrade.private_benchmark import run_private_benchmark
        try:
            with one_benchmark.by_hand():
                result = run_private_benchmark(
                    args.model_file, args.use_case, args.tier,
                    args.llama_cpp_cli_path, args.llama_cpp_server_path,
                    emit_progress=lambda message: print(message, file=sys.stderr, flush=True),
                    **({"cuda_device_uuids": args.cuda_device_uuids} if args.cuda_device_uuids else {}),
                )
        except one_benchmark.Busy as exc:
            return _not_now(exc)
        except (OSError, ValueError, RuntimeError) as exc:
            raise SystemExit("Private benchmark could not finish: %s" % exc) from exc
        print(json.dumps(result, sort_keys=True) if args.json else
              "Private benchmark finished. The result stayed on this machine.\nLocal report: %s" % result["report_path"])
        return 0

    if args.command == "bench":
        from infergrade.speed_bench import cli_main as bench_main

        try:
            with one_benchmark.by_hand():
                return bench_main(args)
        except one_benchmark.Busy as exc:
            return _not_now(exc)

    if args.command == "gpu-choice":
        from infergrade.cuda_device_policy import policy_status, set_policy
        try:
            if args.action == "select":
                if not args.cuda_device_uuids:
                    raise ValueError("Select at least one full GPU UUID, or explicitly reset the preference.")
                set_policy(args.cuda_device_uuids)
            elif args.cuda_device_uuids:
                raise ValueError("--cuda-device is only valid with select.")
            elif args.action == "reset":
                set_policy([])
            result = policy_status()
        except (OSError, ValueError, RuntimeError, RecursionError) as exc:
            raise SystemExit("GPU choice unavailable: %s" % exc) from exc
        print(json.dumps(result, sort_keys=True) if args.json else
              "GPU choice: %s" % ("%s selected device(s)" % result["policy"]["device_count"]
                                  if result["policy"] else "runtime default"))
        return 0

    if args.command == "admission":
        from infergrade.admission import admission_status, set_admission_paused
        try:
            state = admission_status() if args.action == "status" else set_admission_paused(args.action == "pause")
        except (RuntimeError, OSError) as exc:
            raise SystemExit(str(exc)) from exc
        print(json.dumps(state, sort_keys=True) if args.json else
              "New benchmarks paused; active work continues." if state["paused"] else
              "New benchmarks enabled.")
        return 0

    if args.command == "show-profiles":
        payload = {
            key: {
                "description": profile.description,
                "primary_metrics": profile.primary_metrics,
            }
            for key, profile in DEPLOYMENT_PROFILES.items()
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if args.command == "show-capabilities":
        print(json.dumps(load_capability_catalog(), indent=2, sort_keys=True))
        return 0

    if args.command == "models":
        from .local_models import convert, default_roots, discover
        try:
            if args.model_action == "convert":
                payload = convert(args.folder, args.converter, args.output, args.outtype)
            else:
                payload = discover(default_roots() + [Path(p).expanduser() for p in (args.folder or [])], args.converter)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise SystemExit("Local model operation failed: %s" % exc)
        if args.json or args.model_action == "convert":
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            labels = {"gguf_detected": "GGUF detected", "needs_conversion": "Ready to convert", "needs_compatibility_check": "Check compatibility", "incomplete": "Incomplete checkpoint"}
            for item in payload["files"]:
                print("%s · %s\n  %s\n  %s" % (item["name"], labels[item["status"]], item["path"], item["reason"]))
            if not payload["files"]:
                print("No local models found. Add a model directory with --folder.")
            if not payload["scan_complete"]:
                print("Scan is partial; some locations were unreadable or the scan limit was reached.")
        return 0

    if args.command == "discover-runtimes":
        try:
            payload = discover_local_runtimes(timeout_seconds=args.timeout_seconds)
        except ObservedRuntimeError as exc:
            raise SystemExit("Local runtime discovery could not run: %s" % exc.code)
        if args.json:
            print(json.dumps({"observed_runtimes": payload}, indent=2, sort_keys=True))
            return 0
        compatible = [
            item
            for item in payload
            if (item.get("protocol") or {}).get("models_endpoint") == "compatible"
        ]
        if not compatible:
            print("No supported local model server was detected on a standard loopback port.")
            return 0
        lines = ["Detected local model servers"]
        for item in compatible:
            identity = item.get("identity") or {}
            labels = list(identity.get("reported_model_ids") or [])
            model_summary = ", ".join(labels[:3]) if labels else "model identity withheld"
            lines.append("- %s · %s" % (item.get("provider") or "unknown", model_summary))
        if len(compatible) == 1:
            lines.append(
                "Run `infergrade --all observe-runtime --provider %s` for a redacted canary."
                % compatible[0].get("provider")
            )
        print("\n".join(lines))
        return 0

    if args.command == "observe-runtime":
        if args.model_id and args.model_id_stdin:
            raise SystemExit("Use only one of --model-id or --model-id-stdin.")
        model_id = args.model_id
        if args.model_id_stdin:
            model_id = sys.stdin.readline().rstrip("\r\n")
            if not model_id:
                raise SystemExit("No model ID was provided on stdin.")
        endpoint = args.endpoint
        if not endpoint:
            profiles = {profile.provider: profile for profile in provider_profiles()}
            profile = profiles.get(args.provider)
            if profile is None:
                raise SystemExit("Provide --endpoint, or choose --provider for a standard local port.")
            endpoint = "http://127.0.0.1:%d" % profile.default_port
        try:
            adapter = OpenAICompatibleAdapter(
                endpoint=endpoint,
                provider_hint=args.provider,
                model_id=model_id,
                timeout_seconds=args.probe_timeout_seconds,
                generation_timeout_seconds=args.generation_timeout_seconds,
            )
            with one_benchmark.by_hand():
                payload = run_observed_quick_suite(
                    adapter,
                    tier=args.tier,
                    max_tokens=args.max_tokens,
                )
        except one_benchmark.Busy as exc:
            return _not_now(exc)
        except ObservedRuntimeError as exc:
            raise SystemExit("Observed runtime could not be used: %s" % exc.code)
        except ValueError as exc:
            raise SystemExit("Observed quick suite rejected the request: %s" % exc)
        text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        if args.output:
            write_text(args.output, text)
        else:
            print(text, end="")
        return 0 if payload["status"] == "completed" else 1

    if args.command == "doctor":
        if args.api_url:
            args.api_url = _require_secure_hub_api_url(args.api_url)
        report = run_doctor(request=_request_for_doctor(args), api_url=args.api_url)
        print(json.dumps(report, indent=2, sort_keys=True) if args.json else _doctor_summary(report))
        return 0 if report["ok"] else 1

    if args.command == "validate-bundle":
        validation = validate_bundle(args.path)
        print(json.dumps(validation.to_dict(), indent=2, sort_keys=True))
        return 0 if validation.valid else 1

    if args.command == "inspect-bundle":
        print(json.dumps(summarize_bundle(args.path), indent=2, sort_keys=True))
        return 0

    if args.command == "recommend":
        payload = recommend(
            args.paths,
            use_case=args.use_case,
            deployment_profile=args.deployment_profile,
            max_vram_gb=args.max_vram_gb,
            verification_levels=args.verification_level or (),
        )
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if args.command == "init-request":
        payload = render_run_request_template(
            model=args.model,
            backend=args.backend,
            tier=args.tier,
            use_case=args.use_case,
            output_format=args.format,
        )
        if args.output:
            write_text(args.output, payload)
        else:
            print(payload, end="")
        return 0

    if args.command == "upload-bundle":
        api_url = _require_secure_hub_api_url(args.api_url)
        api_token = str(args.api_token).strip() if args.api_token is not None else None
        api_token = api_token or None
        credential_source = runner_api_credential_source(api_token)
        if credential_source in {"paired_runner_profile", "hub_environment"}:
            raise SystemExit(
                "Cannot upload a standalone bundle with a paired Runner credential. "
                "Paired Runner credentials can upload only to an owned Hub run that the Runner claimed. "
                "For a Hub-queued run, keep the bundle and run `infergrade start` to retry its run-scoped upload. "
                "For new evidence, queue the setup from Hub Build and keep the Runner open. "
                "This standalone bundle has not been uploaded; keep it staged for an authorized catalog import."
            )
        try:
            payload = upload_bundle(args.path, api_url, api_token=api_token)
        except RunnerTokenInvalidError as exc:
            raise SystemExit(
                "Failed to upload bundle to %s: %s Paired Runner credentials do not authorize standalone catalog imports. "
                "Keep the bundle staged; for normal contributions, queue the setup from Hub Build and run `infergrade start`."
                % (api_url, exc)
            )
        except (URLError, InsecureApiUrlError) as exc:
            raise SystemExit("Failed to upload bundle to %s: %s" % (api_url, exc))
        except RuntimeError as exc:
            message = "Failed to upload bundle to %s: %s" % (api_url, exc)
            if "HTTP 401" in str(exc) and credential_source == "none":
                message += (
                    " No catalog-import credential is configured. Pairing does not authorize standalone bundle imports. "
                    "For normal contributions, queue the setup from Hub Build and run `infergrade start`; "
                    "keep this bundle staged."
                )
            elif "HTTP 401" in str(exc) or "HTTP 403" in str(exc):
                message += (
                    " This credential is not authorized for a standalone catalog import. Paired Runner credentials "
                    "can upload only to an owned Hub run that the Runner claimed. Keep the bundle staged; for normal "
                    "contributions, queue the setup from Hub Build and run `infergrade start`."
                )
            raise SystemExit(message)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if args.command == "export-support":
        if args.output:
            path = write_support_export(args.output, run_dir=args.run_dir, execution_mode=args.execution_mode)
            print(json.dumps({"written": True, "path": path}, indent=2, sort_keys=True))
        else:
            print(json.dumps(build_support_export(run_dir=args.run_dir, execution_mode=args.execution_mode), indent=2, sort_keys=True))
        return 0

    if args.command == "install-images":
        payload = install_known_images(image=args.image, rebuild=args.rebuild)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if args.command == "cache":
        from infergrade.cache_control import managed_status, clear_unkept, set_keep, download_starter
        if args.limit_gb is not None or args.budget_status or args.trim_oldest:
            from infergrade.cache_budget import budget_status, set_limit
            try:
                if args.managed_status or args.clear_unkept or args.keep or args.download_starter or args.prune_partials or args.artifact_id:
                    raise ValueError("Choose one cache action; budget options cannot be combined with other cache actions.")
                if args.trim_oldest and args.limit_gb is None:
                    raise ValueError("Choose a limit when trimming oldest downloads.")
                if args.dry_run and args.limit_gb is not None:
                    raise ValueError("Budget updates do not support dry-run; no limit was changed.")
                payload = set_limit(None if args.limit_gb == "none" else int(args.limit_gb), args.artifact_cache_dir, args.trim_oldest) if args.limit_gb is not None else budget_status(args.artifact_cache_dir)
            except (OSError, ValueError, RuntimeError) as exc:
                raise SystemExit("Cache action failed: %s" % exc)
            if args.budget_status and args.limit_gb is not None:
                payload = payload["budget"]
            print(json.dumps(payload, indent=2, sort_keys=True))
            return 0
        if args.managed_status or args.clear_unkept or args.keep or args.download_starter:
            try:
                if args.download_starter:
                    payload = download_starter()
                elif args.keep:
                    payload = set_keep(args.artifact_id, args.keep == "yes", args.artifact_cache_dir)
                elif args.clear_unkept:
                    payload = clear_unkept(args.artifact_cache_dir, args.artifact_id, args.dry_run)
                else:
                    payload = managed_status(args.artifact_cache_dir)
            except (OSError, ValueError, RuntimeError) as exc:
                raise SystemExit("Cache action failed: %s" % exc)
            print(json.dumps(payload, indent=2, sort_keys=True))
            return 0
        if args.prune_partials:
            payload = prune_partial_artifacts(
                cache_dir=args.artifact_cache_dir,
                dry_run=args.dry_run,
                min_age_seconds=args.partial_min_age_seconds,
            )
        else:
            payload = artifact_cache_status(cache_dir=args.artifact_cache_dir)
        print(json.dumps(payload, indent=2, sort_keys=True) if args.json else _cache_summary(payload, pruning=bool(args.prune_partials)))
        return 0

    if args.command == "install-runtime":
        if args.list:
            try:
                payload = runtime_manifest()
            except NativeRuntimeCommandError as exc:
                return _native_runtime_error(exc)
            print(json.dumps(payload, indent=2, sort_keys=True) if args.json else _runtime_manifest_summary(payload))
            return 0
        if args.select_existing:
            payload = select_llama_cpp_runtime(
                runtime_id=args.runtime_id,
                cli_path=args.llama_cpp_cli_path,
                server_path=args.llama_cpp_server_path,
                perplexity_path=args.llama_cpp_perplexity_path,
            )
        else:
            try:
                payload = install_llama_cpp_runtime(runtime_id=args.runtime_id, execute=args.execute,
                                                    confirm_selection=True)
            except NativeRuntimeCommandError as exc:
                return _native_runtime_error(exc)
        payload = dict(payload)
        payload["current_selection"] = selected_llama_cpp_runtime()
        print(json.dumps(payload, indent=2, sort_keys=True) if args.json else _runtime_summary(payload))
        return 0

    if args.command == "pair":
        api_url = _require_secure_hub_api_url(args.api_url)
        pair_code = _resolve_pair_code(args)
        execution_mode = preferred_local_execution_mode()
        if args.start:  # it then listens as the machine that is being paired here, and as no other one that the environment names
            _refuse_a_runs_token("")
            _forget_tokens_in_the_environment()
        environment = capture_environment(execution_mode)
        try:
            details = {
                "label": args.label or (args.hostname or socket.gethostname()).split(".", 1)[0],
                "hostname": args.hostname or socket.gethostname(),
                "execution_mode": execution_mode,
                "environment": environment,
            }
            if not pair_code:
                def show_device_code(issued):
                    print("To connect this machine, open %s\nand enter: %s (expires in %d minutes)\nWaiting for approval…" % (
                        issued["verification_uri"], issued["user_code"], issued["expires_in"] // 60,
                    ), file=sys.stderr, flush=True)
                try:
                    payload = authorize_runner_device(api_url, details, on_issued=show_device_code)
                except DeviceAuthorizationUnavailable:
                    if not sys.stdin.isatty():
                        raise SystemExit("This Hub does not support device pairing. Use INFERGRADE_PAIR_CODE or --pair-code-stdin.")
                    args.prompt_pair_code = True
                    pair_code = _resolve_pair_code(args)
            if pair_code:
                payload = redeem_runner_pairing(api_url=api_url, pair_code=pair_code, **details)
        except KeyboardInterrupt:
            raise SystemExit("Pairing cancelled.")
        except (URLError, RuntimeError, InsecureApiUrlError) as exc:
            raise SystemExit("Failed to redeem runner pairing code against %s: %s" % (api_url, exc))
        profile = dict(payload.get("runner_profile") or {})
        if not profile:
            raise SystemExit("Hub pairing response did not include a runner profile.")
        path = save_runner_profile(profile)
        public_profile = {
            key: profile[key]
            for key in (
                "api_url",
                "runner_id",
                "label",
                "runner_label",
                "runner_kind",
                "preferred_execution_mode",
                "paired_at",
                "expires_at",
                "user",
            )
            if key in profile
        }
        if isinstance(public_profile.get("user"), dict):
            public_profile["user"] = {
                key: public_profile["user"][key]
                for key in ("user_id", "handle", "display_name")
                if key in public_profile["user"]
            }
        result = {
            "paired": True,
            "profile_path": path,
            "runner_profile": public_profile,
            "next_action": "start_runner",
            "commands": {
                "start": "infergrade start",
            },
        }
        if args.json:
            print(json.dumps(result, indent=2, sort_keys=True))
        else:
            label = public_profile.get("label") or public_profile.get("runner_label") or "this machine"
            print("✓ Paired %s%s" % (label, "" if args.start else "\nRun `infergrade start` to listen for benchmarks."))
        if args.start:
            # The Hub's own address for this pairing, which can be another than the one it was reached at. The token goes there alone.
            return main(["start", "--api-url", str(profile.get("api_url") or api_url), "--execution-mode", execution_mode])
        return 0

    if args.command == "unpair":
        profile_path = runner_profile_path()
        removed = False if args.print_path else clear_runner_profile()
        if args.json or args.print_path:
            print(json.dumps({"removed": removed, "profile_path": profile_path}, indent=2, sort_keys=True))
        else:
            print("Pairing removed." if removed else "No saved pairing was found.")
        return 0

    if args.command == "init-run-config":
        payload = render_run_config_template(
            name=args.name,
            model=args.model,
            backend=args.backend,
            tier=args.tier,
            use_case=args.use_case,
            output_format=args.format,
        )
        if args.output:
            write_text(args.output, payload)
        else:
            print(payload, end="")
        return 0

    if args.command == "list-run-configs":
        api_url = _require_secure_hub_api_url(args.api_url)
        try:
            payload = list_run_configs(api_url, api_token=args.api_token)
        except (URLError, InsecureApiUrlError) as exc:
            raise SystemExit("Failed to list run configs from %s: %s" % (api_url, exc))
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if args.command == "fetch-run-config":
        api_url = _require_secure_hub_api_url(args.api_url)
        try:
            payload = fetch_run_config(api_url, args.run_config_id, api_token=args.api_token)
        except (URLError, InsecureApiUrlError) as exc:
            raise SystemExit("Failed to fetch run config %s from %s: %s" % (args.run_config_id, api_url, exc))
        text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        if args.output:
            write_text(args.output, text)
        else:
            print(text, end="")
        return 0

    if args.command == "publish-run-config":
        api_url = _require_secure_hub_api_url(args.api_url)
        request = _request_from_args(args)
        if request.cuda_device_uuids:
            raise SystemExit("Physical CUDA selections are machine-local and cannot be published as reusable run configs.")
        request_payload = {
            "spec_version": "0.1-draft",
            "run": {
                "model": request.model,
                "backend": request.backend,
                "tier": request.tier,
                "use_case": request.use_case,
                "deployment_profiles": request.deployment_profiles,
                "execution_mode": request.execution_mode,
                "upload": request.upload,
                "capability": request.capability,
            },
            "overrides": {
                "backend_flags": request.backend_flags,
                "generation_preset": request.generation_preset,
            },
            "cost": {
                "source": request.cost_source,
                "hourly_rate_usd": request.hourly_rate_usd,
            },
            "metadata": {
                "submitter": request.submitter,
                "notes": request.notes,
            },
        }
        if request.deployment_warmup_runs is not None:
            request_payload["run"]["deployment_warmup_runs"] = request.deployment_warmup_runs
        if request.deployment_measured_runs is not None:
            request_payload["run"]["deployment_measured_runs"] = request.deployment_measured_runs
        if request.quant_artifact:
            if download_address(request) != request.quant_artifact:  # a run config is stored on the Hub, and others can read it
                print("Only the scheme, host and path of the model's address go into the run config. If the download needs the rest of it, that config cannot fetch the model.", file=sys.stderr)
            request_payload["run"]["quant_artifact"] = request.quant_artifact
            quantized_weights = {"uri": request.quant_artifact}
            if request.quant_artifact_sha256:
                quantized_weights["sha256"] = request.quant_artifact_sha256
            if request.quant_artifact_filename:
                quantized_weights["filename"] = request.quant_artifact_filename
            if request.quant_artifact_revision:
                quantized_weights["revision"] = request.quant_artifact_revision
            if request.quant_artifact_download_size_bytes:
                quantized_weights["download_size_bytes"] = request.quant_artifact_download_size_bytes
            if request.quant_artifact_source:
                quantized_weights["source"] = dict(request.quant_artifact_source)
            request_payload["artifacts"] = {"quantized_weights": quantized_weights}
        if request.backend_image or request.quant_artifact_cache_dir or request.llama_cpp_cli_path or request.llama_cpp_server_path or request.llama_cpp_perplexity_path:
            runtime_payload = {}
            if request.backend_image:
                runtime_payload["backend_image"] = request.backend_image
            if request.quant_artifact_cache_dir:
                runtime_payload["artifact_cache_dir"] = request.quant_artifact_cache_dir
            if request.llama_cpp_cli_path:
                runtime_payload["llama_cpp_cli_path"] = request.llama_cpp_cli_path
            if request.llama_cpp_server_path:
                runtime_payload["llama_cpp_server_path"] = request.llama_cpp_server_path
            if request.llama_cpp_perplexity_path:
                runtime_payload["llama_cpp_perplexity_path"] = request.llama_cpp_perplexity_path
            request_payload["runtime"] = runtime_payload
        if request.ontology_hints:
            request_payload["ontology_hints"] = request.ontology_hints
        try:
            payload = publish_run_config(
                api_url,
                request_payload=request_payload,
                name=args.name,
                description=args.description,
                created_by=args.created_by,
                api_token=args.api_token,
            )
        except (URLError, InsecureApiUrlError) as exc:
            raise SystemExit("Failed to publish run config to %s: %s" % (api_url, exc))
        except PrivateRunConfigError as exc:
            raise SystemExit(str(exc))
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if args.command == "run-config":
        api_url = _require_secure_hub_api_url(args.api_url)
        try:
            payload = fetch_run_config(api_url, args.run_config_id, api_token=args.api_token)
        except (URLError, InsecureApiUrlError) as exc:
            raise SystemExit("Failed to fetch run config %s from %s: %s" % (args.run_config_id, api_url, exc))
        request = request_from_run_config_document(payload, simulate=not args.real_run)
        if args.output:
            request.output_dir = args.output
        request.resume = bool(args.resume)
        _reject_unavailable_standalone_upload(request)
        return _run_local_request(request)

    if args.command == "run-job":
        execution_mode = _resolve_local_execution_mode(args.execution_mode, allow_cloud=True)
        api_token = resolve_runner_api_token(args.api_token)
        try:
            result = run_worker_once(
                api_url=_require_runner_api_url(args.api_url, args.api_token, args.run_token),
                execution_mode=execution_mode,
                worker_id=_resolve_runner_worker_id(args.worker_id, execution_mode),
                run_id=args.run_id,
                run_config_id=args.run_config_id,
                provider_id=args.provider_id,
                instance_type_id=args.instance_type_id,
                hostname=args.hostname,
                api_token=api_token,
                run_token=args.run_token,
                simulate=bool(args.simulate),
                emit_progress=lambda message: print(message, file=sys.stderr, flush=True),
            )
        except RunnerTokenInvalidError as exc:
            _exit_for_invalid_runner_token(exc, api_token)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if args.command in LISTENS and not args.once:
        LATCH.begin()

    if args.command == "start":
        execution_mode = _resolve_local_execution_mode(args.execution_mode)
        if args.once:  # one job can have the authority of its own token
            api_url = _require_runner_api_url(args.api_url, args.api_token)
            worker_id = _resolve_runner_worker_id(args.worker_id, execution_mode)
            api_token = resolve_runner_api_token(args.api_token)
        else:  # whichever kinds of jobs it takes
            api_url, worker_id, api_token = _listener_identity(args, execution_mode)
        # Starting a real native listener includes first-start runtime setup.
        # Do this before registration so "listening" cannot mask a missing runtime.
        if execution_mode == "local_native" and not args.simulate:
            try:
                prepare_native_listener_runtime(
                    emit_progress=lambda message: print(message, file=sys.stderr, flush=True)
                )
            except RuntimeError as exc:
                raise SystemExit("Runner setup failed: %s" % exc) from exc
        if args.autopilot:
            if args.once:
                raise SystemExit("--autopilot already stops at the bounded grant; do not combine it with --once.")
            if execution_mode != "local_native":
                raise SystemExit("Benchmark-agent autopilot requires --execution-mode local_native.")
            try:
                result = run_agent_work_loop(
                    api_url=api_url,
                    worker_id=worker_id,
                    hostname=args.hostname,
                    api_token=api_token,
                    simulate=bool(args.simulate),
                    max_jobs=args.max_jobs,
                    emit_progress=lambda message: print(message, file=sys.stderr, flush=True),
                )
            except RunnerTokenInvalidError as exc:
                _exit_for_invalid_runner_token(exc, api_token)
        elif args.once:
            try:
                result = run_worker_once(
                    api_url=api_url,
                    execution_mode=execution_mode,
                    worker_id=worker_id,
                    hostname=args.hostname,
                    api_token=api_token,
                    run_token=None,
                    simulate=bool(args.simulate),
                    emit_progress=lambda message: print(message, file=sys.stderr, flush=True),
                )
            except RunnerTokenInvalidError as exc:
                _exit_for_invalid_runner_token(exc, api_token)
        else:
            try:
                result = run_worker_loop(
                    api_url=api_url,
                    execution_mode=execution_mode,
                    worker_id=worker_id,
                    hostname=args.hostname,
                    api_token=api_token,
                    run_token=None,
                    simulate=bool(args.simulate),
                    poll_interval_seconds=args.poll_interval_seconds,
                    max_jobs=args.max_jobs,
                    emit_progress=lambda message: print(message, file=sys.stderr, flush=True),
                    **({} if args.simulate else _what_index_jobs_need(args, api_url, api_token, args.capability_index)),
                )
            except RunnerTokenInvalidError as exc:
                _exit_for_invalid_runner_token(exc, api_token)
            except RunnerConnectionError as exc:
                raise SystemExit(str(exc))
        if args.json:
            print(json.dumps(result, indent=2, sort_keys=True))
        elif args.once:
            if result.get("admission_paused"):
                print("New benchmarks are paused; queued jobs keep their place.")
            elif result.get("held_back_by"):
                print("%s Queued jobs keep their place." % result["held_back_by"])
            elif result.get("completed"):
                print("Benchmark completed.")
            elif result.get("claimed"):
                print("Runner claimed a benchmark but could not confirm completion. Check its status in InferGrade Hub.")
            else:
                print("No benchmark is queued for this runner.")
        elif args.autopilot:
            print("Benchmark plan finished · %s job%s processed." % (
                result.get("processed_jobs", 0),
                "" if result.get("processed_jobs") == 1 else "s",
            ))
        else:
            print("Runner stopped · %s completed · %s failed or unconfirmed." % (
                result.get("completed_jobs", 0),
                result.get("failed_jobs", 0),
            ))
        return 0

    if args.command == "worker":
        execution_mode = _resolve_local_execution_mode(args.execution_mode, allow_cloud=True)
        listens = not args.once and execution_mode != "cloud_container"  # a rented machine can have the authority of one run and no pairing
        if listens:
            api_url, worker_id, api_token = _listener_identity(args, execution_mode)
        else:
            api_url = _require_runner_api_url(args.api_url, args.api_token)
            worker_id = _resolve_runner_worker_id(args.worker_id, execution_mode)
            api_token = resolve_runner_api_token(args.api_token)
        if args.once:
            try:
                result = run_worker_once(
                    api_url=api_url,
                    execution_mode=execution_mode,
                    worker_id=worker_id,
                    run_id=args.run_id,
                    run_config_id=args.run_config_id,
                    provider_id=args.provider_id,
                    instance_type_id=args.instance_type_id,
                    hostname=args.hostname,
                    api_token=api_token,
                    run_token=None,
                    simulate=bool(args.simulate),
                    emit_progress=lambda message: print(message, file=sys.stderr, flush=True),
                )
            except RunnerTokenInvalidError as exc:
                _exit_for_invalid_runner_token(exc, api_token)
        else:
            try:
                result = run_worker_loop(
                    api_url=api_url,
                    execution_mode=execution_mode,
                    worker_id=worker_id,
                    run_id=args.run_id,
                    run_config_id=args.run_config_id,
                    provider_id=args.provider_id,
                    instance_type_id=args.instance_type_id,
                    hostname=args.hostname,
                    api_token=api_token,
                    run_token=None,
                    simulate=bool(args.simulate),
                    poll_interval_seconds=args.poll_interval_seconds,
                    max_jobs=args.max_jobs,
                    emit_progress=lambda message: print(message, file=sys.stderr, flush=True),
                    **(_what_index_jobs_need(args, api_url, api_token, False) if listens and not args.simulate else {}),
                )
            except RunnerTokenInvalidError as exc:
                _exit_for_invalid_runner_token(exc, api_token)
            except RunnerConnectionError as exc:
                raise SystemExit(str(exc))
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    request = _request_from_args(args)
    _reject_unavailable_standalone_upload(request)
    return _run_local_request(request)


def _listener_identity(args: argparse.Namespace, execution_mode: str) -> Tuple[str, Optional[str], Optional[str]]:
    """The one Hub, machine and token of a listener, whichever kinds of jobs it takes: (address, machine's id, token).

    Settled before anything else is started, and with the tokens out of the environment from here on: a program that Runner starts, for setup or
    for a benchmark, must not find one there. The listener has its own as an argument.
    """
    api_token = resolve_runner_api_token(args.api_token)
    _refuse_a_runs_token(api_token)
    api_url = _require_runner_api_url(args.api_url, api_token)
    worker_id, profile = _resolve_runner_worker_id(args.worker_id, execution_mode), load_runner_profile() or {}
    if not args.worker_id and profile.get("api_url") and api_origin(profile["api_url"]) != api_origin(api_url):
        worker_id = None  # the saved id belongs to a pairing with another Hub
    _forget_tokens_in_the_environment()
    return api_url, worker_id, api_token


def _refuse_a_runs_token(api_token: Optional[str]) -> None:
    """A request would carry it in place of the machine's token, and Hub would see two machines in one listener."""
    run_token = os.environ.get("INFERGRADE_RUN_TOKEN", "").strip()
    if run_token and run_token != api_token:
        raise SystemExit("INFERGRADE_RUN_TOKEN is set. It is a token for one run, and a listener works with this machine's own pairing. "
                         "Unset it and start again, or use `infergrade run-job` for that run.")


def _forget_tokens_in_the_environment() -> None:
    for name in ("INFERGRADE_RUN_TOKEN", "INFERGRADE_HUB_TOKEN", "INFERGRADE_API_TOKEN"):
        os.environ.pop(name, None)


def _what_index_jobs_need(args: argparse.Namespace, api_url: str, api_token: Optional[str], taken: bool) -> Dict[str, Any]:
    """For the listener's loop: its side of the index queue, or only the hold that an index job may have left, which holds ordinary jobs too."""
    state = Path(args.state).expanduser() if getattr(args, "state", None) else Path.home() / ".infergrade" / "experimental-jobs"
    say = lambda message: print(message, file=sys.stderr, flush=True)  # noqa: E731
    if not taken:
        from infergrade.worker.hold import Hold

        return {"hold": Hold(state, say)}
    from infergrade.worker.index_queue import IndexJobs, default_files

    files = Path(args.files).expanduser() if args.files else default_files()
    return {"index_jobs": IndexJobs(api_url, api_token, state, files.resolve(), say, own_files=not args.files)}


def _not_now(reason: Exception) -> int:
    """Say why a run did not start. The exit status is the one of a deferral, because it can be tried again later."""
    print(str(reason), file=sys.stderr, flush=True)
    return EXIT_DEFERRED


def _run_local_request(request) -> int:
    """Run one direct `run` or `run-config` request with host readiness checkpoints.

    These are the only callers that opt in, because the user can continue the same output with --resume. A deferral
    prints its reason and the resume command, then exits 75 (EX_TEMPFAIL). Other failures are unchanged.
    """
    try:
        with contextlib.nullcontext() if request.simulate else one_benchmark.by_hand():
            result = run_infergrade(
                request,
                emit_progress=lambda message: print(message, file=sys.stderr, flush=True),
                measurement_readiness=True,
            )
    except one_benchmark.Busy as exc:
        return _not_now(exc)
    except MeasurementDeferred as exc:
        print(str(exc), file=sys.stderr, flush=True)
        if request.output_dir:
            print("To continue, rerun the same command with --resume --output %s" % shlex.quote(str(request.output_dir)),
                  file=sys.stderr, flush=True)
        return exc.exit_code
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
