# English translations of the prompts

These files are translations provided for readers. They are **not** executed:
the code loads the Chinese templates from the parent directory (`../`), because
the questions, the dialogue history and the provision library are Chinese and
translating the instruction would change the task given to the models.

| English file | Original used by the code |
|---|---|
| `R1_generic_rewriting.txt` | `../R1_generic_rewriting.txt` |
| `R2_legal_domain_rewriting.txt` | `../R2_legal_domain_rewriting.txt` |
| `generation_rag.txt` | `../generation_rag.txt` |
| `judge_quality.txt` | `../judge_quality.txt` |
| `rewrite_system_message.txt` | `../rewrite_system_message.txt` |

Placeholders (`{history}`, `{question}`, `{articles}`, `{reference}`,
`{response}`) are identical in both versions.
