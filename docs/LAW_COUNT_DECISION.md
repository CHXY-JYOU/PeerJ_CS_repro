# Law-count decision: 17,229, not 17,228

**Decision date:** 2026-11-26  
**Decision:** use **17,229** as the corpus size in the manuscript, repository, and submission system. Treat 17,228 as an upstream README statement that does not match the released file.

## 1. The two numbers

| Source | Count | What it describes |
|---|---:|---|
| `data/law_library.jsonl` (released file) | **17,229** | One JSON object per line; what the code actually loads and indexes |
| `README.md` / `README_zh.md` (upstream) | 17,228 | Prose description of the corpus |
| 1122 Chinese manuscript and earlier English drafts | 17,228 | Inherited from the upstream README, not from a count of the file |

Upstream README line 22:

> Legal Articles contains 17,228 provisions from various Chinese statutory laws.

The released file is what the experiments used. A reviewer who downloads LexRAG and runs `wc -l data/law_library.jsonl` will see **17,229**.

## 2. Audit of the released file

Run against `$LEXRAG_ROOT/data/law_library.jsonl`:

```text
records                  17,229
unique ids               17,229
id range                 0 .. 17,228
missing ids in range     0
unique names             17,229
empty content            0
duplicate content groups 191 (224 extra records with repeated text)
last record              id 17228, Article 15 of the Supreme People's Court Provisions on Several Issues Concerning Entrusted Enforcement (provision name in Chinese in the corpus)
```

There is **no duplicate id and no duplicate name**. The extra record is a real, uniquely identified provision, not an accidental duplicate row. The audit cannot establish which record the upstream README intended to exclude; the README does not name one. The last record is a Supreme People's Court judicial interpretation, but the corpus contains other judicial interpretations, so "the last one is the excluded one" is not supported by evidence.

## 3. Why 17,229 is the correct number for this paper

1. **It is the experimental condition.** `src/config.py` and `src/retrieve.py` load `law_library.jsonl` as-is. The dense index, BM25 index, and all retrieval results were built over 17,229 records. Writing 17,228 would describe a corpus that was not used.
2. **It is independently checkable.** The count is reproducible with `wc -l` or `len(records)`; 17,228 is only a prose statement.
3. **The difference is not a filtering rule.** There is no code path that drops id 17228, and the file has no duplicate id that would collapse on load.
4. **The effect on reported metrics is negligible but real.** In the cached dense retrieval results, id 17228 appears in **1** of 5,065 R0 top-10 lists and in **0** of 5,065 R2 top-10 lists. Excluding it would change at most one query's retrieved set. It would not justify re-running the whole study, but it also means the paper must not claim 17,228 while indexing 17,229.

## 4. Manuscript treatment

Change every occurrence of `17,228` to `17,229` in the abstract, introduction, and data section. Add one short parenthetical at first mention in the data section:

> The upstream LexRAG README reports a prose count one record lower; the released `law_library.jsonl` contains 17,229 records with consecutive integer IDs and no duplicate IDs, and we use the released file as distributed.

Do not add a "we removed one record" explanation unless a record is actually removed. Do not leave both numbers in the same manuscript.

## 5. If the authors insist on 17,228

Then the only defensible version is to drop id 17228 from the corpus, rebuild the dense and BM25 indexes, and re-run all retrieval, routing, ablation, generation, and heterogeneity results. The reported numbers would change for at least the one query whose R0 top-10 contains id 17228, and every table would need regeneration. This is not recommended for the December submission.

## 6. Repository changes made with this decision

- `README.md` §5.1 and §8 now state 17,229 as the submission number and explain the upstream README mismatch.
- `data/raw/README.md` states the expected count and the audit command.
- `outputs/tables/dataset_stats.csv` keeps both values with explicit labels.
- `docs/REPRODUCIBILITY_NOTES.md` caveat 1 is marked resolved.
- `docs/PEERJ_CHECKLIST.md` blocking fix 1 is marked resolved.
