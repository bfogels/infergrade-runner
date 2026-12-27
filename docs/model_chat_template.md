# Testing a model in its own chat format

A chat model expects each message wrapped in the format it was trained on. The older
generation presets apply that format only to a fixed list of families (Qwen3, Qwen3.5,
Qwen3.6, Gemma 4, Mistral 3). Every other model is asked to continue raw text and can
score far below what it does in normal use.

`model_chat_template_v1` has no list:

```yaml
overrides:
  generation_preset: model_chat_template_v1
```

or `--generation-preset model_chat_template_v1`. It is **opt-in**. Nothing selects it by
default, and no published score uses it.

## What it does

| | |
|---|---|
| Template | Read from `tokenizer.chat_template` in the GGUF file and applied by `llama-server`. |
| Thinking | Asks for it to be off (`enable_thinking: false`, `thinking_budget_tokens: 0`). A template may ignore this, so the record says *requested*. |
| Sampling | Plain greedy. A model file can carry its own sampling settings, and `llama-server` applies any the request leaves out. LFM3-1.7B sets a repetition penalty of 1.1, which changes replies even at temperature 0. This preset switches every such setting off and records `plain_greedy_v1`. |
| Reply cap | 2,048 tokens for free-form instruction tasks such as IFEval. Every other task keeps its own cap. The cap is part of the protocol identity. |
| Question | Sent whole as one user message, even when it quotes a conversation. Only `multiturn_chat_memory_v1` and the speed test's own prompts are conversations; those become real system, user and assistant turns. |
| Multiple choice | Keeps each check's answer grammar and cap. The older presets' longer retry after an unusable first answer applies only to some model families, so it is off here: every model gets the same cap. Selecting a check that normally forces the direct-answer preset no longer replaces this one. |

## When it refuses

It stops before generating anything, with the reason, when:

- the file has no chat template (a base model, or a conversion that lost it), or its
  metadata is damaged anywhere, including after the template;
- the run is not `local_native` llama.cpp: container and cloud runs send raw text;
- a backend flag or `LLAMA_ARG_*` variable would load another model, replace the template,
  or change how thinking is requested or reported (either spelling, `--chat-template` or
  `--chat_template`);
- a selected check owns a different generation policy.

The flag list errs on the strict side. `--override-kv` is refused whatever it overrides,
because it can replace the template, and `--no-skip-chat-parsing` is refused even though it
only restates the default. Remove them to use this preset.

That list can only name settings we know, so there is a second check. Each time a server
starts, Runner reads `/props` and compares the template the server loaded with the one in
the file, allowing only for llama.cpp's own clean-up: line endings, one final newline, and
two exact error checks it cuts out of `<|channel|>` templates and, on b11429,
`[TOOL_CALLS]` templates. Any other difference stops the run
before a question is asked. A build that does not report `chat_template` there is refused
too, because nothing would show which template it applied. The b11429 and v1.2.0 sources
both report it.

Runner checks the file because the server cannot tell you. When a model has no template,
`llama-server` silently applies a built-in ChatML one (`common_chat_templates_init` in
llama.cpp's `common/chat.cpp`, read at v1.2.0).

## What it records

- `configuration.chat_template_id` in the result: `gguf:` plus the SHA-256 of the exact
  template bytes. Under older presets that field keeps its previous meaning, the use case.
- The same id in each prediction, its prompt transform and the protocol identity, so runs
  with different templates never share a fingerprint and a resume cannot mix them.
- For each reply in `predictions.jsonl`: `thinking.reasoning_content_chars` (thinking the
  server separated out), `thinking.inline_think_tags` (tags left in the answer), and
  `token_budget_exhausted`. Nothing is removed from the answer before scoring.
- For each benchmark, `reply_protocol` in its summary: replies, truncated replies, and
  replies that showed hidden or inline thinking.

- For the speed test, `deployment.visible_answer_rate` and `deployment.hidden_thinking_rate`.

An empty reply counts as the model's own failure, with the evidence above, rather than as
a runtime error. A model that spends the speed test thinking keeps its generation speed,
and its time to first visible token is left empty.

## Limits

- Scores from this preset must not be compared with scores from older presets. **The Hub does
  not separate them yet.** Their protocol fingerprints differ, but that alone does not stop
  a ranking from mixing them, so do not upload results made with this preset.
- Thinking is counted, not prevented, and does not block a score.
- The template is identified by its bytes. llama.cpp versions can render the same template
  differently; the runtime build is recorded separately.
- Templates that control thinking by another name (for example a reasoning-effort setting)
  are not told to switch it off. Their thinking still shows up in the counts.
