# Agent API

Hub exposes the HTTP API for discovery, comparison and job creation.
See [Run jobs](run_jobs.md) for how Runner claims work and reports results.

## Current Scope

InferGrade now exposes an initial agent-native surface with:

- discovery via `GET /.well-known/infergrade-agent.json`
- `POST /v1/agent/search-results`
- `POST /v1/agent/recommendations`
- `POST /v1/agent/run-configs`
- `POST /v1/agent/estimate`
- `POST /v1/agent/compare`
- run-job resources under `/v1/runs`

These endpoints are intentionally thin wrappers over the existing decision engine and run-planning logic so human and agent recommendations do not drift apart.

## Design Principles

The agent API should be:

- versioned
- deterministic
- JSON-first
- explicit about trust and uncertainty
- easy to compose into larger workflows

It should not require agents to scrape HTML or infer hidden state from prose.

## Discovery

`GET /.well-known/infergrade-agent.json`

This document advertises:

- current agent API version
- auth requirements
- supported tools
- supported estimation metrics
- trust levels and comparison grades
- planned but not yet implemented tools

This gives an agent enough information to decide how to interact with InferGrade without hard-coding assumptions.

## Current Tool Mapping

- `infergrade.search_results`
  - `POST /v1/agent/search-results`
- `infergrade.recommend`
  - `POST /v1/agent/recommendations`
- `infergrade.generate_run_config`
  - `POST /v1/agent/run-configs`
- `infergrade.estimate_performance`
  - `POST /v1/agent/estimate`
- `infergrade.compare`
  - `POST /v1/agent/compare`

## Structured Recommendation Output

Recommendations now include:

- `reasons`
- `reason_codes`
- `tradeoffs`
- `tradeoff_codes`
- `next_actions`

This is important because agents need machine-readable explanations, not just a headline.

## Structured Errors

Agent endpoints return errors in a stable shape:

```json
{
  "error": {
    "code": "run_config_not_found",
    "message": "run config not found",
    "retryable": false
  }
}
```

This is the preferred contract for agent callers. The legacy human-oriented endpoints may still use simpler error payloads.

## Idempotency

The first write-like agent endpoint, `POST /v1/agent/run-configs`, supports `Idempotency-Key`.

If the same key is reused with the same payload:

- InferGrade replays the stored response

If the same key is reused with a different payload:

- InferGrade returns an `idempotency_key_conflict` error

This makes agent retries safer.

## Limits

Use the HTTP endpoints for discovery and polling. This API does not provide
an MCP server, event streaming or on-demand cloud worker provisioning.
