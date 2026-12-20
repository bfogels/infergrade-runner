# Third-Party License Audit

This is the public-release audit surface for vendored code and benchmark assets under `third_party/` and capability containers.

The goal is to make every vendored asset inspectable before the repository becomes public:

- identify the upstream source and exact revision
- confirm the upstream license is compatible with Apache-2.0 distribution
- copy required upstream license or notice files into the vendored subtree
- document any benchmark citation requirements
- flag datasets or assets that require access gates instead of vendoring

## Current Inventory

| Path | Source | Revision | Purpose | Status | Required before public release |
| --- | --- | --- | --- | --- | --- |
| `third_party/instruction_following_eval/` | Google Research `instruction_following_eval` | `fa55fe4af97c6756b6fe5b0639464f6b72f37c5a` | IFEval benchmark logic for the instruction-following capability container | Confirmed Apache-2.0; upstream `LICENSE` vendored in the subtree | Keep the vendored `LICENSE` and README citation visible alongside the code. |
| `containers/capability-gpqa/` | Official `idavidrein/gpqa` repository | `56686c06f5e19865c153de0fdb11be3890014df7`; dataset archive SHA-256 `461ae7329f15a3e35f8184d2dac24b990f34fdf12f366ca4062d8e6638cd08dc` | Builds a scorer image from the official 198-question GPQA Diamond split | Dataset confirmed CC BY 4.0; attribution copied to `LICENSE.dataset`; repository code is not vendored | Keep the revision, archive hash, dataset attribution, and strict diagnostic claim boundary pinned. |
| `containers/capability-bfcl/` | Official `ShishirPatil/gorilla` repository | `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8`; individual BFCL V4 source-file and upstream-license SHA-256 digests in `build_snapshot.py` | Builds a 110-case, 11-category single-turn structured tool-use reference snapshot and local deterministic scorer | Upstream Apache-2.0; source rows and the full license are fetched only during image build after digest verification; `LICENSE.upstream` records attribution and the local-protocol boundary | Keep the commit, every source digest, full upstream license, selection policy, attribution, and non-official/non-agentic claim boundary pinned. |
| `containers/capability-longbench-v2/` | `zai-org/LongBench-v2` | Dataset revision `2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9`; source SHA-256 `15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2` | Builds and scores the pinned 23-row short-context local reference snapshot | Apache-2.0 dataset; the source is fetched and hash-verified at build time, and no prompt-bearing source rows are vendored in Git. The local reference and Runner manifest prove only the pinned selection/provenance boundary, not official LongBench results or empirical representativeness. | Keep the revision, source and snapshot hashes, attribution, raw `_id` digest convention, and local-reference claim boundary pinned. |
| `runtime/vllm_container.json` | `vllm/vllm-openai` on Docker Hub, built from `vllm-project/vllm` | v0.35.0; linux/amd64 image digest `sha256:2bc6605febd23ee04e059289f098f85346c403fb43c674df16279ed1aeb7d9ff` | Server image that the experimental `endpoint-performance` command can start | vLLM is Apache-2.0; the image also holds NVIDIA CUDA libraries under NVIDIA's own terms. Only the digest is in this repository | The user pulls the image from Docker Hub. Do not redistribute it |
| `runtime/public_harness/panels/bfcl-multi-turn-40-v1.json` | `ShishirPatil/gorilla` (BFCL) | `dac44e7ac9db5ff26a01ab0c1ec5de5a1e703b7a`; 32 files, each with its SHA-256 in `runtime/public_harness/harnesses.json` | Conversations, answers and simulated tools of the diagnostic BFCL multi-turn panel | Apache-2.0, no NOTICE file upstream. Only conversation ids and digests are in this repository; the files are downloaded and hash-verified by `public-benchmark prepare` | Keep the source link in `docs/bfcl_multi_turn.md`. |
| `runtime/public_harness/workloads/document-chat-30-v1.json` | `IBM/mt-rag-benchmark` (MTRAG) | `e0970de1b1207c2a9506adf238e6e1a22037e38a`; `RAG.jsonl` SHA-256 `5d5201da9fabd072fd8f6b8d051bfaafa7ef031e76722a4920c66e94cede1873` | Requests of the experimental document chat speed workload; nothing is graded | Apache-2.0, no NOTICE file upstream. Only conversation ids are in this repository; the text is downloaded and hash-verified by `public-benchmark prepare` | Keep the paper citation in `docs/endpoint_performance.md` |
| `runtime/engine_qualification.json` (`requests`) | `ggml-org/llama.cpp` server tests, `tools/server/tests/unit/test_tool_call.py` | Tag `b13368` | Text of a few short test requests and tool definitions, two conversations put together from several tests, sent to both builds in the experimental engine qualification; nothing is graded | MIT, Copyright (c) 2023-2026 The ggml authors; the full notice is in the file (`notice`) | Keep the source link and the notice in the file |
| `runtime/public_harness/scicode/` and `runtime/public_harness/panels/scicode-*.json` | `scicode-bench/SciCode`; test data from the `xantheocracy/scicode-mirror` dataset, the copy inspect-evals itself uses | `69a8cfc829fe8788a426ce8b5de6292366dce7ef`; mirror `2f903a64a1c4eb62c7c649b0caf7ecb2c0217590`; every file's SHA-256 in `pins.json` | Experimental SciCode panels and the container that tests their replies | Both Apache-2.0. Only problem ids and digests are in this repository. Problems, test data, the authors' comparison module, the Python base image and its packages are fetched by digest on the user's machine, and the container is built there | Never publish the built container. Cite SciCode (arXiv 2407.13168) wherever a score is shown. |
| `runtime/public_harness/panels/longbench-v2-docs-*.json` | `zai-org/LongBench-v2` | Dataset revision `2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9`; source SHA-256 `15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2` | Questions of the experimental document panels, asked and graded by EvalScope | Apache-2.0 as declared by the dataset's authors; the documents inside are by third parties. Only item ids, lengths and document types are in this repository; the text is downloaded and hash-verified by `public-benchmark prepare --data longbench_v2` | Keep the paper link in `docs/document_questions.md`, and never publish document text or replies |
| `runtime/desktop_python_runtime.json` plus generated Desktop package resource | Astral `python-build-standalone` release `20260728` | CPython `3.12.13`; exact per-platform archive sizes and SHA-256 digests in the manifest | Self-contained Python runtime for packaged Runner-core bridge paths | Source build tooling is MPL-2.0; generated archives contain CPython and bundled dependency licenses. Archives are not checked into Git. | Preserve the target-specific CPython license path and all archive-provided package licenses; keep the source release and immutable archive identity in the generated receipt. |
| `third_party/ifbench/` | Ai2 `allenai/IFBench` | Code `36e538d6c7fd293a810c662db36f2e359f87855d`; data matches `allenai/IFBench_test` revision `ed7c12452594b7028b15807b86d3938150b663ae` | Unmodified official scorer for `ifbench_v1` | Code Apache-2.0, `LICENSE` vendored. Data ODC-BY-1.0, fetched by SHA-256 while packaging and not checked into Git | Credit Ai2 and keep the paper link in the vendored README. The "Licensing" section of that README (`third_party/ifbench/README.md`) says of the data: "It is intended for research and educational use in accordance with Ai2's Responsible Use Guidelines", and that it includes output from third-party models with their own terms. |
| `third_party/ifstruct/` | Liquid AI `Liquid4All/ifstruct` | Code `73e03a6d3a8508357ba430675a106d4887abedf3`; data matches `LiquidAI/ifstruct-v1.0` revision `2e342ca5f2673fb1287411fdbadcdfde82b35682` | Unmodified official validator for `ifstruct_v1` | Apache-2.0, `LICENSE` vendored. Data fetched by SHA-256 while packaging and not checked into Git | State wherever it is shown that the publisher also makes the LFM models. |
| `runtime/public_evaluators.json` plus the generated package resource | PyPI `emoji` 2.16.0, `syllapy` 0.8.0, `PyYAML` 6.0.5 (pure-Python files only); NLTK data revision `550b6625bcef1f2abff2ff770a5a0d272c9c6b2a` (English stop words and part-of-speech tagger) | Exact URLs, sizes and SHA-256 digests in the manifest | Dependencies of the two scorers | BSD-3-Clause, MIT and MIT; licence files ship in the bundle. NLTK data carries its own README where upstream provides one | Keep the licence files in the bundle. |

## Audit Commands

Run from the repo root:

```bash
find third_party -maxdepth 3 -type f | sort
rg -n "license|copyright|notice|citation|arxiv|not an officially supported" third_party
```

These commands do not replace upstream review. They only show what is currently vendored and what attribution text is already present locally.

## Release Rule

Do not add new third-party benchmark code, fixtures, datasets, or generated assets without updating this audit file in the same PR.

Do not vendor access-gated datasets or private benchmark inputs. If a benchmark needs gated data, document the access requirement and make the Runner fail clearly until the user supplies the dataset through an explicit local path or credential flow.
