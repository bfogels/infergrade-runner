# Endpoint performance (experimental)

Times one local model server under a fixed load, using unmodified NVIDIA AIPerf
0.15.0. Server handling, readiness checks and cleanup are those of the
[public benchmark lane](public_harness_lane.md). Results stay on this machine and
feed no score or recommendation.

```bash
infergrade public-benchmark prepare
infergrade endpoint-performance --request-file request.json --output runs/speed
```

```json
{
  "request_version": "infergrade.endpoint_performance_request.experimental_v1",
  "workload": "short-chat-30-v1",
  "model": {"label": "my-model-q4", "path": "/models/m.gguf", "sha256": "<sha256>"},
  "server": {"mode": "managed", "binary": "/path/llama-server", "binary_sha256": "<sha256>",
             "context_tokens": 8192, "gpu_layers": 99},
  "load": {"concurrency": [1, 4], "requests_per_level": 30},
  "reply": {"max_tokens": 256, "thinking": false},
  "first_answer_target_ms": 2000,
  "limits": {"wall_seconds": 1800, "request_timeout_seconds": 120}
}
```

`context_tokens` is per slot, and a managed server gets one slot per concurrent
request. `server` also accepts the lane's `attach` form. Runner leaves an attached
server running and labels the result `community_observation`. A run cannot be resumed.

## What the numbers mean

- **First answer** is the time to the first visible answer text, not the first
  token. A model that thinks for three seconds first has a three-second first answer.
- **Every scheduled request counts.** Failed requests, empty replies and replies that
  only think are misses. If the 95th percentile falls on one of them it is null, not
  quietly computed from the rest.
- **On time** means an answer within `first_answer_target_ms`. The rate per second
  runs from the first request to the last finished one.
- **Checked against the stream.** AIPerf's time must be within 5 ms of the raw stream
  events, and each request must carry the requested settings. Otherwise timing is
  withheld.
- **Withheld for inline thinking.** If a server puts thinking inside the answer text,
  nobody can tell when the answer began, so no first-answer time is given.

## Limits

- One workload so far: 30 short chat prompts, the questions of the IFBench panel used
  as ordinary requests. Nothing is graded. A document workload comes later.
- On an attached server the sampler and GPU use cannot be confirmed.
- Load levels run once, in order, on one server start. Comparing two setups needs
  repeats in alternating order.
- No GPU memory, use or power is recorded yet.
