# HELMET fixed-passage questions (experimental)

Runs the question-answering tasks of [HELMET](https://github.com/princeton-nlp/HELMET) (Natural Questions, TriviaQA, HotpotQA,
PopQA) with HELMET's own unmodified `eval.py` against a model server that you started.
HELMET writes the prompts, sends the requests and grades the replies. Runner counts.

**It measures answers from given passages.** The passages are fixed in the data files. It does not measure retrieval, and
it is not an end-to-end RAG test.

**There is no HELMET result yet.** HELMET's data is one 11.3 GB archive with no stated licence. Runner neither downloads nor
pins it. So far only invented questions and stand-in replies have been run. They test the machinery and say nothing about a model.

## Why HELMET's exit code is not enough

Observed by running the pinned commit against a recording endpoint with invented replies, and kept as tests:

| What happens | What HELMET does |
|---|---|
| One request of several fails, or its reply has no `content` | Leaves the item out of the average, exits 0. Four right answers and one failure give 100 |
| A reply has no `usage` | Loses the whole dataset, writes no result, exits 0 |
| Every item fails, or the data file is missing | Writes no result, exits 0 |
| An error text holds the digits 429, such as "8429 tokens" | Asks again without end, about every 10 seconds |
| HTTP 500 or a dropped connection | Asks 18 times, then leaves the item out |
| The output folder holds an earlier result with the same settings | Asks nothing and keeps the old result, even for other data or another server |
| It is stopped before the end | Writes nothing |
| A gold answer is only an article or punctuation, such as "The" | Counts every reply as right |

A model that thinks until its tokens run out can return no `content`. HELMET would leave that item out, which can raise the score.

## How Runner uses it

The same command runs against three loopback endpoints. Only the endpoint and output folder differ.

1. **Plan.** Every request gets the reply `.`. This shows the exact schedule, and which items any reply would pass.
2. **Record.** Each request goes to your server byte for byte. Requests and replies are saved in `private/`.
3. **Replay.** Only saved replies are given out. `rescore` uses this to grade again offline, and `--resume` to continue.

There is a score only if every planned item was answered and graded, the server stayed the same, and HELMET sent the settings the
report names. The numbers are HELMET's own averages, copied. Otherwise `scores` is empty, `outcome` gives the reason and the command exits 3.

`--resume` continues a run that was stopped from outside. It is refused after HELMET ended by itself, or if an item
was already failing, because continuing would give that item more tries than HELMET allows.

## Use it

```bash
infergrade helmet-rag prepare
infergrade helmet-rag run --request-file request.json --output runs/one
infergrade helmet-rag rescore --request-file request.json --output runs/one
```

`prepare` installs the locked packages (about 750 MB on a Mac; on Linux several GB, because PyTorch brings its CUDA libraries) and
fetches seven small HELMET files by digest. It fetches no benchmark data.

```json
{
  "request_version": "infergrade.helmet_rag_request.experimental_v1",
  "dataset": "kilt_nq", "input_tokens": 8192, "questions": 100, "thinking": false,
  "data": {"test_file": "/data/test.jsonl", "test_sha256": "<sha256>", "demo_file": "/data/demo.jsonl", "demo_sha256": "<sha256>",
           "origin": "synthetic"},
  "tokenizer": {"path": "/models/tokenizer", "sha256": "<sha256 of tokenizer.json>"},
  "server": {"url": "http://127.0.0.1:8080/v1", "label": "my-setup", "stand_in": false},
  "limits": {"wall_seconds": 7200, "total_output_tokens": 100000}
}
```

`origin` is `synthetic` for invented questions or `unpinned_local_copy` for a file whose origin Runner cannot check. With invented
questions or a stand-in server the report says `plumbing_check`, otherwise `community_observation`.

## What to know about the numbers

- HELMET always uses 32 threads. A server with fewer slots queues them, and HELMET's client gives up on a request after 600 seconds. `load` shows how many ran at once and how many extra requests there were.
- The settings are those of HELMET's `configs/rag_short.yaml` with one lasting change: the chat template is on. That file switches it off, and HELMET's file for vLLM servers, made for 128K prompts, switches it on. So this is a mix of the two, not a published configuration. `configuration` lists every change.
- `questions` is a ceiling, and it counts questions, not items. `configuration.questions` shows how many the file had and how many were planned. The real files ask most questions several times with the gold passage in another place. `group` marks the items of one question. They are not independent.
- HELMET shortens a long prompt with the tokenizer you name and cuts passages from the end, without a warning. `items_with_passages_cut` counts them. A tokenizer that adds marks such as `[CLS]` can leave them in the prompt: `items_with_tokenizer_marks`.
- HELMET names neither the row in a request nor the request in a result. For rows with the same prompt, nothing shows which reply got which grade, so those items have no reply or time. The totals still count them. `identical_rows` marks them.
- A reply whose token counts are not whole numbers from 0 up gives no score.
- `total_output_tokens` is not a hard limit. Once the replies that arrived reach it, no further request is passed on. If items are still open then, or more was used than allowed, there is no score. HELMET asks 32 at a time, so the server can still be working on up to 32 replies: 640 tokens, or about 1.05 million with thinking on. Replies that Runner cut off are not in the count, although the server spent time on them. A used-up limit cannot be resumed.
- Replies cut at 20 tokens are graded as they are. `replies_cut_at_token_limit` counts them.
- `thinking: true` passes HELMET's `--thinking` and `--stop_new_line False`. Without the second, HELMET still stops at the first new line. Runner does not switch thinking on or off in the server.
- HELMET sends the tokenizer's path as the model name. llama-server ignores it. Servers that check the name, such as vLLM, have to serve the model under that path.
- HELMET grades the text of any answer with status 200. Runner gives no score if a reply has several choices, no proper ending (`stop` or `length`), more tokens than were asked for, a prompt or text of 0 tokens, or no model name, or if two replies name different models. HELMET's own files and the grade of each item stay in the output. The name is only compared, because an alias need not match the tokenizer.
- `rescore` builds the whole report again from the request, `run.json` and the saved files, lets HELMET plan and grade again, and stops if any field differs. This shows that the grades follow from the saved replies. It is not a new observation. Nothing is signed, so it cannot show who wrote the files, and times and the server's own words have no second source.
- Every file in the tokenizer folder except weights is part of a run's identity. `--resume` and `rescore` stop if one was changed, added or removed.
- A path that contains `gpt`, `claude`, `gemini`, `togetherapi` or `tgi` makes HELMET pick another client, so Runner refuses it.

## Pins

Code: commit `aeadacc6593e9a222a84b0660b186a4e23d2efda`, MIT. HELMET names no package versions, so the lock is ours.
One package differs from its list: `pytrec_eval` 0.5 downloads source code without a digest while it builds, so the lock has
`pytrec-eval-terrier` 0.5.11, which installs the same module. The question tasks import it and never call it.

Tested on an Apple Silicon Mac only.
