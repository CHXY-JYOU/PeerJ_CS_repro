# Processed data (derived model outputs)

These files let reviewers recompute the tables without paying for API calls. They are derived from LexRAG and do not transfer ownership of the raw corpus.

| File | Records | Size | Content |
|---|---|---|---|
| `rewrites.jsonl` | 10,130 | ~1.5 MB | R1/R2 rewrites for 5,065 queries; keys `conv_id`, `turn`, `strategy`, `rewritten` |
| `generations.jsonl` | 4,040 | ~9.5 MB | Four strategies × 1,010 test queries; keys `conv_id`, `turn`, `strategy`, `response`, `t` |
| `per_query_dense.npz` | 5,065 | ~650 KB | Per-query attributes, R0/R2 Recall@10, nDCG@10, and retrieved ids; used by `ablation.py` |

Use them with:

```bash
cp data/processed/rewrites.jsonl outputs/rewrites.jsonl
cp data/processed/generations.jsonl outputs/generations.jsonl
python scripts/run_all.py --execute --reuse-generated
```

`src/rewrite.py` already falls back to `data/processed/rewrites.jsonl` when `outputs/rewrites.jsonl` is absent. `scripts/run_all.py --reuse-generated` copies the generations file.

`generations.jsonl` is part of the published archive (version DOI `10.5281/zenodo.24558603`). It holds model responses to benchmark queries, not the raw LexRAG corpus, and is released as a derived output under `DATA_LICENSE.md`. Readers who need the original dialogue text should obtain it from the upstream LexRAG repository.
