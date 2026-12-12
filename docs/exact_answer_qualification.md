# Exact-answer v2 qualification

Run this candidate from a source checkout to test whether a larger direct-answer fixture is worth promoting. The CLI writes a private research report. It has no submission path, score weight, Hub check ID or result bundle. Released v1 retains its original 2/3/3 items and scoring policy. The separate thinking-enabled constraint stress experiment is unchanged.

## Local protocol

Use a trusted local GGUF supported by the native direct-answer chat path, a matched llama.cpp installation, and known hashes for both files. Keep a separate record of the runtime archive digest and its libraries. The executable digest covers only the executable. The model name is a user label. The report makes no hardware placement or speed claim.

```sh
PYTHONPATH=python/runner-core/src python3 -m infergrade.qualify_exact \
  --real-run --tier canary --model "$MODEL" \
  --weights "$WEIGHTS" --weights-sha256 "$WEIGHTS_SHA256" \
  --server "$SERVER" --server-sha256 "$SERVER_SHA256" \
  --output ./private-canary.json
```

Choose a new output path for each run. Check the canary items before expanding to standard or gold. Allow for model load and 12, 48 or 96 sequential generations at up to 16 output tokens each. Each full evaluation starts with the same 12 items. A majority of invalid canary replies in any one format stops the run with diagnostic counts. A missing grammar receipt, unexpected stop or failed generation also stops the run. Failed runs produce no complete report.

The chat path requests greedy direct answers with thinking disabled. Receipts identify the requested grammar, with enforcement unverified. A truncated numeric prefix always counts as invalid. The grader requires the entire stripped response to match the requested format. Integer signs matter. Option and yes/no answers ignore ASCII case. Keep incorrect and invalid replies in the denominator. Inspect the number of distinct valid responses per family alongside the correct count. A constant yes response gets half credit on both balanced binary families without discriminating any items.

## What the fixture measures

The frozen corpus digest is `81df6d207c6888403cf39d5b363b9c5d5828c2cb876c86f25ff19607f5842617`. Tests also pin both shorter prefixes and independently solve each rendered question. Each 12-item block draws two instances from each family.

| Family | Check | Design control |
|---|---|---|
| Ledger | Repeated updates and one fee | Both positive and negative results |
| Survey | Count outside two overlapping sets | Counts include the overlap |
| Ferries | Directed reachability in three legs | No shorter successful routes |
| Rooms | Maximum simultaneous bookings | Distinct starts, reuse at end time |
| Queue | Rotation and swap | Vary original position, query and answer letter |
| Compass | Compose turns | Vary start, destination and answer letter |

These are six public templates. Prefixes overlap and items within a template are related. Compare identical item IDs under the same digest, generation protocol and tier. Report per-family counts and paired wins, losses and ties. A difference on these items does not establish general reasoning ability, contamination resistance or a quantization effect across models.

Before promotion, independently check ambiguity and leakage on unseen variants, inspect format failures and ceiling or floor effects across multiple model families, compare against an external reasoning control and specify how a new score handles component weights and uncertainty. Require a separate catalog and contract review, a new score version and a Hub cohort boundary. Never pool the candidate with historical v1 scores. Any content or grading change requires a new revision and renewed qualification.
