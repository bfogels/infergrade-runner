# Working in this repository

InferGrade Runner runs model benchmarks on the user's own machine and writes result bundles. This file holds commands
and rules. The guides it links to are the same ones people use.

## Commands

Run everything from the repository root.

```bash
python3 -m pip install -e ./python/runner-core          # set up (Python 3.8 or later)

./scripts/test_all.sh                                   # the whole Python suite
PYTHONPATH=python/runner-core/src python3 -m unittest discover \
  -s python/runner-core/tests -p "test_contracts.py"    # one test module

python3 -m ruff check python scripts                    # lint (CI pins ruff 0.15.22)
python3 scripts/sync_versions.py --check                # version copies agree with VERSION

cargo fmt --all -- --check
cargo test --workspace --exclude infergrade_desktop_runner --locked
./scripts/build_desktop_sidecar.sh && cargo test -p infergrade_desktop_runner --lib --locked
cargo clippy --workspace --all-targets --locked -- -D warnings

npm --prefix apps/desktop-runner ci
npm --prefix apps/desktop-runner run check              # desktop web tests and build

python3 scripts/generate_docs.py                        # rewrite the generated pages in docs/reference/
```

Some tests sign with Ed25519 and need OpenSSL 3. On a Mac, put Homebrew's `openssl@3` first on `PATH`.

## Layout

| Path | Holds |
|---|---|
| `python/runner-core/` | The CLI, benchmark execution, Hub transport, and all Python tests |
| `crates/runner-engine/`, `apps/runner-cli/` | The Rust engine and its command line |
| `apps/desktop-runner/` | The Tauri desktop app: Rust, plain JavaScript, a sidecar that starts the Python part |
| `schemas/` | Request, result and bundle schemas, and the benchmark catalog |
| `runtime/` | Pins: llama.cpp builds, the signed catalog, benchmark tools and question panels |
| `containers/`, `third_party/` | Benchmark images and vendored scorers |

[ARCHITECTURE.md](ARCHITECTURE.md) follows one job through these parts.

## Rules

- **Tests use the standard library's `unittest`.** Do not add pytest.
- **Runner owns the schemas.** The InferGrade Hub pins a released copy of the contract. A schema change needs its code,
  examples and tests in the same change, and a new `contract_version`. Never redefine a contract to fit a consumer.
- **Pinned benchmark tools stay unmodified.** Do not patch EvalScope, Inspect, Harbor or a vendored scorer, and do not add
  prompts, answer parsers or scorers of our own to what a public benchmark grades.
- **A pin is a digest.** Files under `runtime/` and `third_party/` are checked byte for byte. Do not reformat them, and do
  not touch `runtime/catalog/signed/` or a published `capability-index-*.json`. A new index is a new file.
- **Code that a model wrote runs only in the sandbox or a container.** Never add a way around it, in tests either.
- **Failures stay visible.** Failed, partial, skipped and simulated results are recorded as such, never as a zero or a
  success, and never dropped.
- **The desktop front end is plain JavaScript.** Discuss a new framework or build step first.
- **The Python package runs on 3.8** and has few dependencies. Ask before adding one.
- **Never commit** tokens, `.env` files, model files, run folders, raw replies or signing material.
- **Stage files by name.** Do not `git add` a whole folder.
- **Docs:** change an existing page instead of adding one. A new page has to replace one or say why it cannot. Notes on
  one benchmark go in its `README.md` under `runtime/public_harness/`, or beside the folder where Runner hashes every
  file in it (`scicode.md`, `livecodebench.md`). Plans, logs and dated findings go in the issue or
  pull request. Do not edit generated pages by hand.

## Read this first

| When you change | Read |
|---|---|
| Schemas, bundles, the catalog | [Contract ownership](docs/contract_ownership.md), [schemas](docs/reference/schemas.md) |
| A benchmark or panel | [Adding a benchmark](docs/contributing/adding-a-benchmark.md), and that benchmark's README |
| `public_harness*.py` | [The benchmark lane](runtime/public_harness/README.md) |
| `capability_index*.py` | [Capability index](docs/capability-index.md) |
| Scores, intervals, comparisons | [Methodology](docs/local_benchmark_methodology.md), [comparing setups](docs/comparing-setups.md) |
| `confine_linux.py`, sandbox rules | [Sandbox](docs/sandbox.md) |
| llama.cpp pins or the signed catalog | [Runtime updates](docs/contributing/runtime-updates.md) |
| Worker, pairing, uploads | [Hub jobs](docs/hub-jobs.md), [agent API](docs/reference/agent-api.md) |
| Release workflows, packaging | [Releasing](docs/contributing/releasing.md), [desktop distribution](docs/contributing/desktop-distribution.md) |
| Vendored code or data | [Third-party licences](docs/contributing/third-party-licenses.md) |

[CONTRIBUTING.md](CONTRIBUTING.md) has the policy for issues and pull requests and the code style.
