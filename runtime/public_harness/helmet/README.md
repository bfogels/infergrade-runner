# HELMET

Question answering over given passages (Natural Questions, TriviaQA, HotpotQA, PopQA), with
[HELMET](https://github.com/princeton-nlp/HELMET)'s own code against a server that you started. **The passages are fixed, so it
is no test of retrieval.**

**There is no HELMET result yet.** Its data is one 11.3 GB archive without a stated licence. Runner does not fetch it, and you
name your own copy in the request.

```bash
infergrade helmet-rag prepare
infergrade helmet-rag run --request-file request.json --output runs/one
infergrade helmet-rag rescore --request-file request.json --output runs/one
```

```json
{
  "request_version": "infergrade.helmet_rag_request.experimental_v1",
  "dataset": "kilt_nq", "input_tokens": 8192, "questions": 100, "thinking": false,
  "data": {"test_file": "/data/test.jsonl", "test_sha256": "<sha256>", "demo_file": "/data/demo.jsonl", "demo_sha256": "<sha256>",
           "origin": "unpinned_local_copy"},
  "tokenizer": {"path": "/models/tokenizer", "sha256": "<sha256 of tokenizer.json>"},
  "server": {"url": "http://127.0.0.1:8080/v1", "label": "my-setup", "stand_in": false},
  "limits": {"wall_seconds": 7200, "total_output_tokens": 100000}
}
```

**Why Runner sits in between.** HELMET leaves a failed request out of its average and still ends with status 0, so a score can
rise when replies fail. Runner records every request and gives a score only if every planned item was answered and graded.

**Watch for**

- HELMET cuts long prompts from the end without a warning. `items_with_passages_cut` counts them.
- It gives up on a request after 600 seconds.
- A model that thinks until its tokens run out may return no text, and the run then has no score.
