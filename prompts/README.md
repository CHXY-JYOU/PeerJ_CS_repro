# Prompts (exact versions used in the experiment)

These prompts are copied verbatim from the code. Do not paraphrase them for reproduction; small wording changes can alter the trigger rate and the reported numbers.

| File | Used by | Model | Parameters |
|---|---|---|---|
| `R1_generic_rewriting.txt` | R1, generic rewriting | `qwen-turbo` | `temperature=0`, `max_tokens=128` |
| `R2_legal_domain_rewriting.txt` | R2, legal-domain rewriting | `qwen-turbo` | `temperature=0`, `max_tokens=128` |
| `generation_rag.txt` | Answer generation | `qwen-plus` | `temperature=0.3`, `max_tokens=512` |

The R1/R2 system message is (Chinese by design, because the dialogues, the
questions and the provision library are all Chinese):

```text
你是一名专业的中文查询改写助手。
```

English translation: "You are a professional Chinese query-rewriting assistant."

Placeholders:

- `{history}`: concatenated previous turns, each formatted as `用户：...` and, when available, `助手：...`.
- `{question}`: current-turn user question.
- `{articles}`: top-10 retrieved provisions, one per line, formatted as `1. <name>：<content>`.

Generation uses a single user message containing the full `generation_rag.txt` prompt after placeholder substitution. There is no separate system message in `gen_evaluation.py`.

The exact API endpoint is any OpenAI-compatible DashScope endpoint; the code default is `https://dashscope.aliyuncs.com/compatible-mode/v1`. To switch providers, change `OPENAI_BASE_URL`, `REWRITE_MODEL`, and `GEN_MODEL`; record the new values in the manuscript.

## English translations of the prompts

The prompts are kept in Chinese on purpose: the queries, the dialogue history
and the provision library are Chinese, so translating the instructions would
change the task the models were given. The translations below are for readers
only and are not what was executed.

### `R1_generic_rewriting.txt`

> **[Task]** You are a dialogue query-rewriting assistant. Using the dialogue
> history, rewrite the user's current question as a single self-contained query
> that a search engine can index.
> **[Dialogue history]** {history}
> **[Current question]** {question}
> **[Requirements]**
> 1. Resolve pronouns and elided constituents so that the query is
>    understandable without the context;
> 2. Keep every key element of the original question (time, amount, subject,
>    action);
> 3. Output only the rewritten query, with no explanation.

### `R2_legal_domain_rewriting.txt`

> **[Task]** You are a legal-consultation query-rewriting assistant. Using the
> dialogue history, rewrite the user's current question as a single
> self-contained query that a statutory-provision retrieval system can use.
> **[Dialogue history]** {history}
> **[Current question]** {question}
> **[Requirements]**
> 1. Resolve pronouns and elided constituents so that the query is
>    understandable without the context;
> 2. **[Statute-name normalisation]** Replace colloquial names of laws with
>    their official full titles, e.g. "labour law" -> "Labour Law of the
>    People's Republic of China";
> 3. **[Legal-term completion]** Replace everyday wording with the legal term,
>    e.g. "I was fired" -> "the employer unilaterally terminates the labour
>    contract";
> 4. **[Key-element retention]** Legal elements such as time, amount, subject
>    and action must be preserved verbatim;
> 5. Output only the rewritten query, with no explanation.

### `generation_rag.txt`

> You are a professional and rigorous Chinese legal-consultation assistant.
> Using the [user question] and the [retrieved relevant provisions], give an
> accurate, professional, complete and plain-language answer. Answer only from
> the given provisions; do not invent provisions and do not omit key statutory
> information.
> **[User question]** {question}
> **[Retrieved relevant provisions]** {articles}
> **[Answer]**

### Turn formatting

`{history}` joins the previous turns as `用户：<question>` (user:) and, when an
assistant reply exists, `助手：<answer>` (assistant:); `{articles}` formats each
retrieved provision as `<name>：<content>`, one per line, numbered from 1.
