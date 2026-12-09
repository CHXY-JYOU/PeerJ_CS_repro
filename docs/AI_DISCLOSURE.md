# AI-use disclosure and writing record

PeerJ CS does not ban generative AI for language editing. It requires **honest disclosure** and author accountability. The risk is not "AI detection" itself; the risk is a manuscript statement that contradicts the actual editing history.

## 1. What must be disclosed

Disclose in Methods or Acknowledgments if a generative AI tool was used for:

- Chinese-to-English translation;
- language polishing or rewriting;
- generating code, figures, or tables that appear in the paper;
- generating research text that was edited and incorporated;
- literature screening or reference formatting, if the tool produced text that was kept.

The disclosure should state: tool name, version/model, what it was used for, why, and that the authors reviewed and edited the output and take responsibility.

AI must not be an author. AI-generated images or data must not be presented as real experimental records.

## 2. The sentence to check first

The 1117 English draft contained:

```text
... the manuscript text itself was written by the authors without LLM assistance.
```

The 1122 manuscript and the PeerJ submission manuscript have removed that denial. They now use a neutral author-responsibility sentence:

```text
The authors reviewed and verified all manuscript text and take full responsibility for its content.
```

If generative AI was used for translation, polishing, code, or figures, add a truthful disclosure from §4. A false "no AI" statement is worse than a clear disclosure.

## 3. What "AI rate" means for this paper

- PeerJ CS evaluates scientific soundness, not an AI-detector score.
- AI detectors are unreliable on technical text and on translated text; no threshold is an official acceptance criterion.
- Do not rewrite good technical sentences merely to lower a detector score. That often damages terminology consistency and clarity.
- The defensible approach is: keep the Chinese original, keep the English drafts, keep a change log, and disclose the tools.
- If a journal or editor asks, provide the original and the edited version. Do not fabricate a "human-only" history.

## 4. Disclosure template

Pick the true one; do not combine claims that did not happen.

### A. Translation and language polishing only

```text
Generative AI disclosure. The authors used <tool name, version> for
Chinese-to-English translation and language polishing of the manuscript.
The tool was not used as an author, did not generate research data, and did not
create the reported analyses. The authors reviewed and edited all AI-assisted
output and take full responsibility for the content. The original Chinese
manuscript and the edited English manuscript are retained.
```

### B. AI-assisted code or figures

```text
Generative AI disclosure. The authors used <tool name, version> to assist with
code refactoring and figure layout. All code was executed and verified by the
authors; all figures were generated from the authors' experimental outputs.
The tool was not used as an author and did not generate research data.
```

### C. No generative AI used

Delete the disclosure rather than writing a denial that cannot be supported. If a translator or human editor was used, that is not generative AI and does not require this disclosure, but it may still be acknowledged.

## 5. A workable writing workflow

This is the workflow that keeps terminology stable and avoids "obviously translated" prose.

1. **Freeze the Chinese manuscript.** Do not edit the Chinese and English at the same time.
2. **Build a terminology table.** One row per term: Chinese, English, forbidden variants, first-use definition. The existing terminology table (Chinese-English glossary for Paper 2) is the base. Treat it as immutable during translation.
3. **Translate section by section.** Translate one section, then revise it before moving on. Do not translate the whole paper in one prompt.
4. **Human rewrite pass.** Read the English aloud; split long sentences; replace nominalizations with verbs; remove repetitive transitions; keep numbers and citations unchanged.
5. **Terminology audit.** Search for each forbidden variant and replace it. Check that a term is defined at first use and then used consistently.
6. **Number audit.** Every number in the abstract, results, tables, and figures must match the CSV. Recompute percentages with a calculator, not by eye.
7. **Reference audit.** Every citation must be real and verifiable. Do not let an LLM add references.
8. **Final AI-likeness edit.** Only after the content is correct, smooth the prose. Do not change technical claims.
9. **Archive the versions.** Keep `zh_original`, `en_draft`, `en_edited`, and a short change log.

## 6. Useful prompts (use with the terminology table attached)

### 6.1 Section translation with a glossary

```text
You are translating an academic manuscript from Chinese to English.
Use ONLY the terms in the attached glossary. If a term is missing, leave a
comment instead of inventing a translation.
Preserve all numbers, citations, table/figure references, and hedging.
Do not add claims, examples, or references.
Translate the following section into concise academic English:
<section>
```

### 6.2 Human-sounding rewrite without changing claims

```text
Rewrite the following English for clarity and natural academic rhythm.
Rules:
- Do not change any number, citation, term, or claim strength.
- Do not add or delete content.
- Prefer active verbs and short sentences.
- Remove repetitive transitions and empty phrases.
- Keep the terminology exactly as in the glossary.
Return only the rewritten text and a list of any term conflicts.
<text>
```

### 6.3 Terminology consistency audit

```text
You are a terminology auditor. Compare the manuscript against the attached
glossary. Return a table with: term, allowed English, occurrences found,
forbidden variants found, location, suggested fix.
Do not rewrite the manuscript. Only report conflicts.
```

### 6.4 Number audit

```text
Extract every numeric claim from the Results and Abstract. For each, give the
surrounding sentence, the value, and the source table or CSV column.
Flag any value that does not match the source, any percentage that cannot be
recomputed from the stated numerator and denominator, and any place where
full-set and test-set values are mixed.
```

### 6.5 Reviewer-style self-check

```text
Act as a PeerJ Computer Science reviewer. Focus on: reproducibility, data/code
availability, statistical reporting, claim strength, and boundary conditions.
List major and minor concerns with the section and the evidence needed.
Do not rewrite the paper.
```

## 7. What to keep in the submission folder

- Chinese original manuscript.
- English draft before and after language editing.
- Terminology table.
- Change log with dates and tools.
- CSV tables and figure scripts.
- The AI disclosure statement, if applicable.

Do not put API keys, raw chat logs with personal data, or unverified AI-generated references in the submission folder.
