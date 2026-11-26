# Prompts (exact versions used in the experiment)

These prompts are copied verbatim from the code. Do not paraphrase them for reproduction; small wording changes can alter the trigger rate and the reported numbers.

| File | Used by | Model | Parameters |
|---|---|---|---|
| `R1_generic_rewriting.txt` | R1, generic rewriting | `qwen-turbo` | `temperature=0`, `max_tokens=128` |
| `R2_legal_domain_rewriting.txt` | R2, legal-domain rewriting | `qwen-turbo` | `temperature=0`, `max_tokens=128` |
| `generation_rag.txt` | Answer generation | `qwen-plus` | `temperature=0.3`, `max_tokens=512` |

The R1/R2 system message is:

```text
你是一名专业的中文查询改写助手。
```

Placeholders:

- `{history}`: concatenated previous turns, each formatted as `用户：...` and, when available, `助手：...`.
- `{question}`: current-turn user question.
- `{articles}`: top-10 retrieved provisions, one per line, formatted as `1. <name>：<content>`.

Generation uses a single user message containing the full `generation_rag.txt` prompt after placeholder substitution. There is no separate system message in `gen_evaluation.py`.

The exact API endpoint is any OpenAI-compatible DashScope endpoint; the code default is `https://dashscope.aliyuncs.com/compatible-mode/v1`. To switch providers, change `OPENAI_BASE_URL`, `REWRITE_MODEL`, and `GEN_MODEL`; record the new values in the manuscript.
