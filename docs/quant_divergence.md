# How far did a quant move from the reference file? (experimental)

Status: **experimental**. Not a top-level CLI command, not a Runner contract or schema, not a capability score, and no Hub or upload path. It answers one narrow question cheaply: on a text you supply, how often does a quant of a model still rank the same next token first as a reference file of the **same model**, and how far do its token probabilities move?

It exists because task benchmarks are too expensive to run on every quant of every model, and too noisy to separate neighbouring quants. A token-level comparison against a fixed reference needs no scorer, no sampling and no benchmark dataset, and takes about as long as one perplexity pass. It complements task scores; it does not replace them.

```bash
export PYTHONPATH=python/runner-core/src

# 1. Once per model: save the reference file's token probabilities (and REF.logits.json beside them).
python3 -m infergrade.quant_divergence reference --model model-F16.gguf --corpus text.txt --out REF.logits

# 2. The control: compare the reference file with itself. This is the floor of the method.
python3 -m infergrade.quant_divergence compare --reference REF.logits --model model-F16.gguf --out f16.json

# 3. Once per quant.
python3 -m infergrade.quant_divergence compare --reference REF.logits --model model-Q4_K_M.gguf --out q4_k_m.json

# 4. Side by side. Offline; runs nothing.
python3 -m infergrade.quant_divergence read f16.json q4_k_m.json          # table
python3 -m infergrade.quant_divergence read f16.json q4_k_m.json --json   # grouped values
```

`reference` and `compare` run llama.cpp's `llama-perplexity` (found on `PATH`, or `--perplexity-path`). The statistics are that tool's own `--kl-divergence` output. This module adds identity, refusal and a stable record; it does not compute divergence itself.

**Exit status:**
- `0`: a reference or record was written, or a table was printed.
- `2`: refused or invalid, with a reason code and nothing written.

## What it reports, and what it never claims

Per file, against the reference, over the scored tokens:

- **same top token**: the share of positions where both files ranked the same next token first;
- **KL divergence** from the reference to the file in nats per token: mean with the tool's uncertainty, median, 90th/95th/99th/99.9th percentile and maximum. The tail matters: a quant can match on average and still be badly wrong on a few tokens;
- the root-mean-square shift in the probability of the actual next token, and both perplexities with the log ratio between them.

It never says a quant is "lossless", "equivalent", "safe" or "better". It states no threshold, because no threshold has been validated against task outcomes. It never ranks different models: the comparison is only defined between files that share a vocabulary and are meant to be the same checkpoint. Every table ends with "Answer quality unknown".

The reference is whatever file you chose. If it is itself a quant, every number is distance from that quant, not from the original weights. The reference label is display text you control; the record identifies files by SHA-256.

## The self-comparison control

`llama-perplexity` stores the reference probabilities at reduced precision (16 bits per token), so even the reference file compared with itself does not print exactly zero. Run `compare` on the reference file first. That row is marked `(reference itself)` and is the floor: a quant whose numbers are indistinguishable from the floor was not resolved by this method. `read` says so when a group has no control.

## What must match, and what is refused

`reference` writes `OUT.json` beside the probabilities file. It records the SHA-256 and size of the reference model, the text and the probabilities file, the SHA-256 of the `llama-perplexity` executable and the build it reports, the settings (`--context`, `--chunks`, `--gpu-layers`), and the vocabulary size, chunk count and a digest of the exact token ids read back from the probabilities file. A `reference_key` digests all of it.

`compare` refuses, before or after running the tool, when:

| Reason | Meaning |
|---|---|
| `reference_changed` | the probabilities file no longer matches its identity file |
| `reference_truncated`, `reference_unreadable` | the probabilities file is incomplete or not one |
| `tool_changed` | this `llama-perplexity` is not the executable file, or does not report the build, that saved the reference |
| `vocabulary_mismatch` | the file has a different vocabulary size: it is not a quant of the reference model |
| `context_mismatch`, `decode_failed` | the tool could not evaluate the saved chunks |
| `summary_missing`, `summary_not_finite`, `summary_out_of_range` | the tool printed no usable statistics |
| `tool_missing`, `tool_failed`, `tool_timeout` | the tool could not be run to completion |
| `record_invalid` | a reference identity file or a record is not what this module writes (also from `read`) |
| `output_exists`, `output_unwritable`, `label_invalid`, `settings_invalid`, `text_too_short`, `input_unreadable` | the request itself (the output directory is checked before the tool runs) |

`llama-perplexity` only logs a vocabulary or context mismatch and keeps computing. This module treats those log lines as refusals, so a number produced after one is never recorded. Two things keep that from depending on the caller's shell:

- The tool is run without any `LLAMA_*` or `GGML_*` environment variable. llama.cpp tools read about 130 of the first kind, including one that lowers log verbosity and others that change offload, device, batch and threads; the ggml backends read the second kind (Metal fusion, devices, backend path).
- Before the tool runs, the number of tokens the candidate GGUF declares is compared with the reference's vocabulary size, and a difference is refused without consulting the log.

Only the tool's statistics section is parsed, each statistic must appear exactly once, and values that cannot be a divergence summary are refused (`summary_out_of_range`): a negative divergence beyond rounding, a negative uncertainty, or percentiles out of order.

**What "the same tool" covers.** The record carries the SHA-256 of the `llama-perplexity` executable and the build it reports. It does not identify the libraries that executable links to. A Homebrew install is a small launcher linked to `libllama`, `libggml` and others; upgrading one of those can change the arithmetic and leave both recorded values the same. The digest of the saved reference probabilities is part of `reference_key`, so records only share a table when they were measured against the very same saved file, but a candidate measured after such an upgrade is not detected.

An equal vocabulary size does not prove two files are the same checkpoint. A fine-tune or a different model with the same tokenizer will run and produce large numbers. Choosing files of the same model is the operator's responsibility; the record carries both SHA-256 values so the choice can be audited.

`read` puts records in one table only when their `reference_key` is equal: same saved reference probabilities, text, settings, tool executable and reported build. Records from different keys are printed as separate groups and are not comparable. Unknown fields are rejected everywhere, so text, prompts and paths cannot be carried in a record.

## Choosing the text and the settings

You supply the text; none is bundled. The widely used convention for this measurement is the WikiText-2 raw test split, which makes numbers easier to relate to community quant tables, but its licence has not been reviewed for bundling here (see [Third-Party License Audit](third_party_license_audit.md)). Any plain prose longer than `chunks x context` tokens works. A model's behaviour on chat-formatted, code or non-English text can differ from prose, so results describe that text only.

The existing [`perplexity_reference_v1`](capability_benchmarks.md) lane is unchanged. It reports one file's perplexity on a short built-in passage; it has no reference file and cannot say where two quants disagree.

Defaults are `--context 512 --chunks 16`: 4,080 scored tokens. Only the second half of each chunk is scored, so every scored token has at least half a chunk of context. The probabilities file holds about `2 x vocabulary` bytes per scored token: about 1.14 GiB for a 150,000-token vocabulary at the defaults. More chunks narrow the uncertainty and grow the file in proportion. Use the same `--gpu-layers` for every comparison; it is recorded and reused automatically.

## Record (`infergrade.experimental.quant_divergence.v0`)

| Field | Meaning |
|---|---|
| `format` | exactly `infergrade.experimental.quant_divergence.v0` |
| `synthetic` | `true` for invented values (tests); synthetic output is labelled |
| `reference_key` | digest of everything that must match for two records to share a table |
| `reference`, `candidate` | `label` (display only), `sha256`, `size_bytes` |
| `corpus` | `sha256`, `size_bytes` of the text; never the text |
| `settings` | `context_tokens`, `chunks`, `gpu_layers` |
| `runtime` | `tool`, `binary_sha256` of the executable, and `build` as the tool reports it (`b<number>-<commit>`, or null) |
| `reference_logits_sha256` | digest of the saved reference probabilities the file was measured against |
| `role` | `self_control` exactly when the file is the reference file, otherwise `candidate` |
| `scored_tokens` | `chunks x (context_tokens - 1 - context_tokens // 2)` |
| `statistics` | the tool's summary: `same_top_token_pct`, `kld_mean`, `kld_median`, `kld_p90`, `kld_p95`, `kld_p99`, `kld_p999`, `kld_max`, `probability_shift_rms_pct`, `perplexity_candidate`, `perplexity_reference`, `perplexity_log_ratio`, with `_uncertainty` where the tool prints one |
| `duration_s` | wall-clock seconds of the tool run |

The uncertainties are the tool's own and treat tokens as independent; neighbouring tokens are not. They describe this text, not text in general.

## What one real family showed

One model family on one machine, measured on 2026-12-17: an observation, not evidence that this method tracks quality.

- **Machine and tool:** 16 GiB M1 Pro, Metal. `llama-perplexity` from Homebrew, reporting build `b9960-a935fbffe`. This is **not** the Runner's pinned llama.cpp revision or its managed runtime.
- **Text:** a 648,600-byte slice of the WikiText-2 raw test split, kept outside the repository (its licence is not reviewed for bundling). Defaults: 4,080 scored tokens.
- **Reference:** a Qwen3-4B F16 GGUF (sha256 `086aef7ff71d`…) whose own provenance is unverified. Saving it took 33 s and 1.15 GiB; each comparison took 18 to 23 s.
- **Files:** "published" means the file the Runner fetched from `Qwen/Qwen3-4B-GGUF`; "local" means made on this machine from the F16 with `llama-quantize` and no importance matrix. Every statistic in the table was reproduced exactly on a second run after the review fixes; the timings above are from the first run (the second took 23 s for the reference and 17 to 22 s per comparison).

| File | sha256 | Same top token | Mean KLD | 99% KLD |
|---|---|---|---|---|
| F16 (reference itself) | `086aef7ff71d` | 100.00% | 0.000000 | 0.00004 |
| Q8_0, local | `865fbdcb8119` | 98.95% | 0.000495 +/- 0.000019 | 0.0053 |
| Q8_0, published | `8c2f07f26af9` | 98.95% | 0.000495 +/- 0.000019 | 0.0053 |
| Q5_K_M, published | `aca596860e8c` | 94.58% | 0.0165 +/- 0.0011 | 0.168 |
| Q4_K_M, local | `e77fb8aeb324` | 90.20% | 0.0645 +/- 0.0066 | 0.569 |
| Q4_K_M, published | `7485fe6f11af` | 85.96% | 0.1425 +/- 0.0063 | 1.546 |
| Q3_K_M, local | `8a96904f8974` | 81.15% | 0.2334 +/- 0.0097 | 2.506 |
| Q2_K, local | `1d3e53af88b4` | 63.51% | 0.9949 +/- 0.0239 | 7.508 |

- Neighbouring quants differed by many times the tool's uncertainty, and the control sat at the floor. That uncertainty treats tokens as independent and describes this one text.
- Two files with the same quant label differed: the published Q4_K_M moved about twice as far as the local one. Whether that is a different quantization recipe or a different source checkpoint cannot be told from these numbers, because the F16's provenance is unverified. A label does not identify a file.
- tinyllama was refused with `vocabulary_mismatch` before the tool ran (32,000 declared tokens against 151,936).
- **A different model with the same tokenizer was not caught, and did not look wrong.** Qwen3-0.6B Q8_0 (sha256 `e150ed544dfe`) against the Qwen3-4B reference gave 62.33% and a mean KLD of 0.894, slightly *closer* than the real Q2_K. Nothing in the numbers shows the mistake; only the recorded SHA-256 values do.
- **Beside one task result.** Saved MMLU-Pro runs (300 items, Runner 0.3.71 with llama.cpp b9994, so a different runtime from the divergence runs) exist for the three published files, with the same file digests. They scored 106, 105 and 111 for Q8_0, Q5_K_M and Q4_K_M: the score did not fall as divergence rose. The number of items whose outcome differed from the Q8_0 run was 17 for Q5_K_M and 39 for Q4_K_M, against 0 for a repeat of Q8_0. That is two files on one benchmark, so it shows neither that divergence tracks task loss nor that it does not.
- The control's mean prints as `-0.000000`. That is the tool's own output, copied.

## What would have to be true before this informs a recommendation

- A reviewed text with a recorded licence, pinned by digest, so results from different machines share a `reference_key` input.
- A reference-precision policy per model (which file counts as the reference).
- Evidence that these numbers track task-score changes across several model families, including where they do not. Until then the numbers are descriptive.
- A Runner contract and schema, which this module deliberately does not add.
