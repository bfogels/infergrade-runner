# IFBench and IFStruct

Two public instruction tests, scored by their authors' own code:

| | `ifbench_v1` | `ifstruct_v1` |
|---|---|---|
| Made by | Ai2 | Liquid AI, which also makes the LFM models |
| Tests | Following precise, unusual instructions | Returning valid JSON or YAML in a requested structure |
| Prompts | All 300 (canary: 25) | A fixed 200 of 2,000 (canary: 20) |
| Headline number | Prompts where every instruction passes the official *loose* check | Replies the official validator accepts |
| Also recorded | Strict accuracy, per-instruction accuracy | JSON and YAML separately |
| Licence | Code Apache-2.0, data ODC-BY-1.0 | Apache-2.0 |

Both are **diagnostic**. They have no weight in any score, they are not in any default
selection, and `local_assistant_score_v4` is unchanged.

They must not be used in a scored path or a ranking, or as evidence for the planned
capability index. The index runs unmodified public harnesses end to end, while here
Runner writes the replies and removes visible reasoning before IFBench is scored.

## Running them

```yaml
run:
  benchmark_check_ids: [ifbench_v1, ifstruct_v1]
  execution_mode: local_native
overrides:
  generation_preset: model_chat_template_v1
```

Selecting both runs the full samples. For a quick check that a setup works, add `tier: canary`.

Runner refuses any other preset or execution mode before it downloads or loads a model,
because the model would be sent raw text instead of its own chat format
([model_chat_template.md](model_chat_template.md)).

## How scoring works

Runner writes the replies, one at a time, with a 2,048-token cap and thinking requested
off. The official scorer then runs in a separate process with no network access, no
ability to start programs and no access to your environment variables.

- The scorer files in `third_party/ifbench` and `third_party/ifstruct` are unmodified
  copies of pinned commits. `runtime/public_evaluators.json` lists every file, package and
  dataset with its SHA-256.
- `runtime/public_evaluators_bootstrap.py` is our only addition: it picks the cases, calls
  the official functions and counts the results. It fixes the random seed, because IFBench
  draws a random value for any argument a prompt leaves out.
- If the official code crashes on a reply, or spends 30 seconds on one, Runner records a
  scorer error, carries on with the rest, and gives **no score** for that run
  (`not_comparable`). A fault in a scorer must not look like a weak model.
- Some models leave reasoning tags such as `<think></think>` in an answer even with thinking
  off. IFBench's README ("How to run the evaluation") says to score "the answer without the
  reasoning chains", so for `ifbench_v1` Runner removes tagged reasoning first, using the
  rule in IFStruct's official validator. Replies without a tag are not touched. The raw
  reply is kept, `reasoning_removed_count` says how many were affected, and the rule is
  part of protocol identity. IFStruct's validator already does this itself.
- If most `ifbench_v1` answers are empty once reasoning is removed, the run gets no score,
  the same as when the server hides the reasoning itself.
- The scorer process ends when Runner does, even if Runner is stopped part-way.
- A reply cut off by the token cap can still pass. `truncated_reply_count` and
  `truncated_correct_count` sit beside the score so this is visible.

Small samples are part of larger ones: cases are ordered by the SHA-256 of their id.

## Packaging

`scripts/prepare_public_evaluators.py` builds a bundle of about 19 MB. It has no compiled
code and no interpreter. It runs under the native IFEval bundle's Python and borrows its
packages, so both bundles must be present, and adding this one does not change IFEval's
identity. The contents are the same on every platform, so it needs no signing or
resealing, and Runner pins its receipt directly in `public_evaluators.py`.

IFBench's code creates a `.nltk_data` folder beside itself when imported. The bundle ships
that folder so the installed files never change and can be read-only.

For a source checkout, build both bundles and point Runner at them:

```bash
python3 scripts/prepare_native_ifeval_bundle.py --output runtime/native-ifeval \
  --identity-output python/runner-core/src/infergrade/_native_ifeval_identity.py
python3 scripts/prepare_public_evaluators.py --output runtime/public-evaluators
```

**Never install `ifbench` or `ifstruct` by name.** IFBench's README says
`pip install ifbench`, but on 2026-12-19 that name was not registered on PyPI, so anyone
could claim it. A test fails if either name appears in a requirement or install command.

To update a scorer: replace the vendored files from the new commit, update the manifest,
build, set the new digests in `public_evaluators.py`, and compare old and new results on the
same saved replies. A change that alters any result needs a new check id.

## Credit

IFBench prompts: IFBench test data by Ai2 (`allenai/IFBench_test`), made available under the
[Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/).
Paper: [Generalizing Verifiable Instruction Following](https://arxiv.org/abs/2507.02833).
IFStruct: [Liquid AI](https://www.liquid.ai/blog/ifstruct-v1.0), Apache-2.0.

## Limits

- Scores here use thinking off. Most published scores use thinking on, so do not compare them.
- With 300 and 200 prompts the 95% margin is roughly 5 to 7 points. That separates models,
  not neighbouring quants of one model.
- IFStruct checks structure, not whether the content is right.
- Linux on ARM and Intel Macs have no native IFEval bundle, so these checks do not run there.
