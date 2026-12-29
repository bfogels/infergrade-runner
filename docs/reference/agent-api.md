# Hub API for clients

The Hub's HTTP API for programs that search results, ask for recommendations or queue runs. The schemas are in
[the contract](../contract_ownership.md). The Hub publishes what it supports now, with the request schemas, at
`GET /.well-known/infergrade-agent.json`. Read that first: where it and this page differ, it is right.

## Search, recommend, compare

| Tool | Endpoint |
|---|---|
| `infergrade.search_results` | `POST /v1/agent/search-results` |
| `infergrade.recommend` | `POST /v1/agent/recommendations` |
| `infergrade.generate_run_config` | `POST /v1/agent/run-configs` |
| `infergrade.estimate_performance` | `POST /v1/agent/estimate` |
| `infergrade.compare` | `POST /v1/agent/compare` |

A recommendation has `reasons`, `reason_codes`, `tradeoffs`, `tradeoff_codes` and `next_actions`. Errors have one shape:

```json
{"error": {"code": "run_config_not_found", "message": "run config not found", "retryable": false}}
```

## Queue and follow a run

| Endpoint | Does |
|---|---|
| `GET /v1/runs`, `POST /v1/runs` | List runs, create one |
| `GET /v1/runs/{run_id}` | One run |
| `GET /v1/runs/{run_id}/watch` | Its state and events in one reply |
| `GET /v1/runs/{run_id}/events`, `/events/stream` | Its events, or a server-sent stream |
| `POST /v1/runs/{run_id}/resume`, `/cancel` | Resume or cancel |

A run is `awaiting_execution`, `running`, `paused`, `completed`, `failed` or `cancelled`. Events include `run.created`,
`run.claimed`, `run.progress`, `run.completed`, `run.failed`, `run.resume_requested` and `run.cancel_requested`.

`POST /v1/runs` and `POST /v1/agent/run-configs` take an `Idempotency-Key`. The same key with the same body can be sent
again safely. With another body it is a conflict.

## Execute runs

A worker claims a run, reports while it works, uploads the bundle and closes the run:

- `POST /v1/runs/claim`
- `POST /v1/runs/{run_id}/heartbeat`
- `POST /v1/runs/{run_id}/complete`
- `POST /v1/runs/{run_id}/fail`

`infergrade start` does this for a paired machine. [Follow a queued job](../../ARCHITECTURE.md#follow-a-queued-job) shows
the code. Pairing itself is described in [device authorization](../runner_device_authorization.md).

## Estimate performance

`POST /performance/estimate` is public and read-only. It predicts from similar results and runs nothing. Name a run
configuration and a machine:

```json
{
  "run_config_id": "rcfg_example",
  "hardware": {"accelerator_type": "gpu", "accelerator_vendor": "nvidia", "accelerator_model": "RTX 4090",
               "accelerator_vram_gb": 24, "memory_gb": 64}
}
```

or leave out the configuration and give a `target` with `backend_engine`, `execution_mode`, `use_case`,
`deployment_profile_id`, `ontology` (family, checkpoint, size and quantization) and `hardware`. Optional: `metrics`
(`decode_tokens_per_second_p50`, `ttft_p50_ms`, `load_time_ms`), `filters` and `limit_neighbors`.

Each prediction has `estimate`, `low`, `high`, `unit`, `confidence`, `evidence_count`, `reason_codes` and `warnings`.
`similar_results` lists what it rests on. The confidence says how good the evidence is for this target, not how often
estimates are right.
