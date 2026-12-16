# Prompts (exact versions used in the experiment)

These prompts are copied verbatim from the code. Do not paraphrase them for reproduction; small wording changes can alter the trigger rate and the reported numbers.

| File | Used by | Model | Parameters |
|---|---|---|---|
| `R1_generic_rewriting.txt` | R1, generic rewriting | `qwen-turbo` | `temperature=0`, `max_tokens=128` |
| `R2_legal_domain_rewriting.txt` | R2, legal-domain rewriting | `qwen-turbo` | `temperature=0`, `max_tokens=128` |
| `generation_rag.txt` | Answer generation | `qwen-plus` | `temperature=0.3`, `max_tokens=512` |
| `judge_quality.txt` | LLM-as-a-Judge scoring | `qwen-plus` | `temperature=0`, `max_tokens=256` |
| `rewrite_system_message.txt` | System message for R1/R2 | `qwen-turbo` | - |
| `history_labels.json` | Speaker labels in `{history}` | - | - |

Every prompt used by the code is a plain-text file here, and the source code
loads it at run time (`src/config.py: read_template`). This keeps all Python
files English-only while preserving the Chinese wording that was actually sent
to the models. `resources/coref_pronouns.txt` holds the Chinese coreference cue
characters used by the ambiguity feature, for the same reason.
`resources/separators.json` holds the full stop, colon and book-title
brackets taken from the Chinese corpus.

An English translation of every template is also provided as a separate file
under `english/` (see `english/README.md`), so a reader who does not read
Chinese can follow the experiment without touching the executed templates.

The R1/R2 system message is Chinese by design, because the dialogues, the
questions and the provision library are all Chinese. The verbatim original is
in `rewrite_system_message.txt`; its English translation is:

> "You are a professional Chinese query-rewriting assistant."

Placeholders:

- `{history}`: concatenated previous turns, each prefixed with the speaker label stored in `history_labels.json` (user label and assistant label; both are Chinese in the executed version).
- `{question}`: current-turn user question.
- `{articles}`: top-10 retrieved provisions, one per line, formatted as `1. <name><colon><content>`, where `<colon>` is the full-width colon from `resources/separators.json`.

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

`{history}` joins the previous turns with the speaker labels stored in
`history_labels.json` (user label and assistant label; both are Chinese in the
executed version); `{articles}` formats each retrieved provision as
`<name>` followed by the full-width colon and `<content>`, one per line,
numbered from 1. The bracket content is Chinese because the questions and the
provision library are Chinese; the labels and separators are stored as plain
resources so the source code stays English-only.

### `judge_quality.txt`

> Score the quality of a legal-consultation answer on five dimensions, 1-10
> each: relevance, legality, completeness, readability and helpfulness.
> **[Question]** {question}
> **[Reference answer]** {reference}
> **[Model answer]** {response}
> Reason briefly first, then output the scores as JSON:
> `{"relevance": n, "legality": n, "completeness": n, "readability": n, "helpfulness": n, "avg": n}`

### `rewrite_system_message.txt`

> You are a professional Chinese query-rewriting assistant.

### What is *not* translated, and why

The Chinese text above is the exact material sent to the models during the
experiment. Translating it would change the input distribution and therefore the
reported numbers. The Python source contains no Chinese characters at all: every
template is read from this directory at run time, and every prompt has an
English translation in this file.
