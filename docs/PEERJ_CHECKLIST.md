# PeerJ Computer Science submission checklist

> Verify current fees and formatting on the PeerJ CS author page before submission. The values below are the target-journal facts collected for this project; journals change APC and policies.

## 1. Journal fit (why PeerJ CS)

| Item | Value |
|---|---|
| Indexing | SCIE, Scopus, PubMed/PMC |
| Impact factor (collected) | 2.9 |
| Official acceptance rate (collected) | about 33% |
| Median first decision (collected) | about 35 days |
| APC (collected) | 2,370 USD plus local taxes |
| Warning list | Not on the Chinese Early Warning Journal List (as collected) |
| Review model | Single-anonymized peer review; review reports and the submitted manuscript are published; soundness-based, not novelty-only |

PeerJ CS is a reasonable "stable and fast" target for an empirical RAG evaluation. It is not a top-tier AI venue, so do not oversell the contribution; the paper's strength is the controlled comparison and the honest boundary conditions.

## 2. Hard requirements

- [ ] Code and the data underlying the reported results are available **at submission**, not "upon request". The raw LexRAG corpus is the one exception: it is not redistributed, and the manuscript states this and links upstream (see section 3, item 5).
- [ ] GitHub/GitLab repository is archived on Zenodo and has a DOI.
- [ ] Data are machine-readable (CSV/JSON/JSONL). PDFs, PPTs, and screenshots of tables do not count.
- [ ] Third-party code is cited with a DOI or Software Heritage ID.
- [ ] Generative AI use is disclosed in Methods or Acknowledgments: tool name, version, what it was used for, and why.
- [ ] AI is not listed as an author.
- [ ] A one-page cover letter is recommended (PeerJ does not require it, but the submission form gives you a place to paste it). Keep it factual and under one page.
- [ ] Manuscript format: US Letter, 2.54 cm margins, 12 pt Times, left-aligned, line numbers.
- [ ] Abstract ≤ 500 words and ≤ 3,000 characters.
- [ ] Figures and tables are uploaded as separate files, not only embedded in the manuscript.
- [ ] Data Availability and Code Availability sections contain the final DOI, not a placeholder.

## 3. Before you submit: five checks

1. **Law count — resolved.** Use **17,229** everywhere. The released `law_library.jsonl` has 17,229 unique records; the upstream README's 17,228 is stale prose. See `docs/LAW_COUNT_DECISION.md`. Do not leave both numbers in the paper.
2. **Retention number — resolved.** Use 97.5% absolute retention (0.3596 / 0.3690) and 85.6% incremental retention. Remove the old 99.7% figure from all table notes and cover materials.
3. **AI statement — resolved by neutral wording.** The submission manuscript no longer contains "without LLM assistance". If generative AI was used for translation, polishing, code, or figures, add a truthful disclosure from `AI_DISCLOSURE.md`; if not, the neutral author-responsibility sentence is sufficient.
4. **DOI — resolved.** Zenodo record 24558603 is published (version 1.0.0): version DOI `10.5281/zenodo.24558603`, concept DOI `10.5281/zenodo.24558602`. It is already cited in the README, `CITATION.cff`, manuscript, and submission materials.
5. **Data license — resolved by exclusion.** LexRAG has no LICENSE file, so neither the repository nor the Zenodo archive contains raw corpus files; they hold code and derived outputs only (`DATA_LICENSE.md`), and the Data Availability statement points readers to the upstream repository.

## 4. Suggested Data Availability statement

```text
Data Availability. The LexRAG benchmark used in this study is publicly available at
https://github.com/CSHaitao/LexRAG. The raw corpus is not redistributed in this
repository because the upstream repository does not state a license; users should
obtain it from the original repository under its terms. The processed model outputs,
prompts, result tables, and code needed to reproduce the reported results are
available at Zenodo: https://doi.org/10.5281/zenodo.24558603.
```

If the LexRAG authors confirm redistribution, replace the middle sentence with the actual license and include the raw files in the archive.

## 5. Suggested Code Availability statement

```text
Code Availability. All code, prompts, configuration files, result tables, and
figure-generation scripts are available at
https://github.com/CHXY-JYOU/PeerJ_CS_repro and archived at
https://doi.org/10.5281/zenodo.24558603. The repository includes a README with
the exact run order, Python version, dependencies, random seed, model names, and
API parameters. The embedding model is downloaded by script and is not committed.
```

## 6. Suggested AI-use disclosure

Use only if it is true. Fill in the actual tool and version.

```text
Generative AI disclosure. The authors used <tool name and version> for
Chinese-to-English translation and language polishing of the manuscript. The
tool was not used as an author, did not generate research data, and did not
create the reported analyses. The authors reviewed and edited all AI-assisted
output and take full responsibility for the content. The original Chinese
manuscript and the edited English manuscript are retained.
```

If AI was used only for figure code or formatting, say so specifically; do not over-disclose unrelated uses. If no AI was used, delete the statement rather than claiming "no LLM assistance" while using translation tools.

## 7. Suggested submission order

1. Freeze the manuscript and the repository on the same day.
2. Run `python scripts/check_outputs.py`; confirm `结论: 通过`.
3. Create a GitHub release/tag, e.g. `v1.0.0`.
4. Connect the repository to Zenodo, archive the release, obtain the DOI.
5. Put the DOI in the manuscript and in the repository README.
6. Re-run `scripts/check_outputs.py` after any file change.
7. Upload the manuscript, figures, tables, and supplementary files.
8. In the submission form, paste the Data/Code Availability statements and the DOI.
9. Suggest reviewers who work on RAG, legal NLP, or query rewriting; avoid collaborators and recent co-authors.
10. Keep the Chinese manuscript and the English editing history; PeerJ may ask how the text was produced.

## 8. What not to do

- Do not buy a "fast acceptance" service or submit to a paper mill.
- Do not hide the BM25 failure; it is a strength of the paper's boundary analysis.
- Do not claim "first" or "state-of-the-art" without a direct comparison.
- Do not upload a PDF-only dataset and call it reproducible.
- Do not put the API key in the repository, logs, or manuscript.
- Do not use a fake DOI or a placeholder in the submission system.
