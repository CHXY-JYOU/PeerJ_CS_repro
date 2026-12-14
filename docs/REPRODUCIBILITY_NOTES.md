# Reproducibility notes

## Run order

The pipeline is intentionally split into stages so that a reviewer can stop before spending API budget.

```text
download_lexrag.py       # raw corpus -> data/raw/LexRAG
download_models.py       # bge-large-zh-v1.5 -> models/
verify_data.py           # counts and required fields
precompute_vectors.py    # law vectors -> cache/law_vectors_dense.npy
run_pipeline.py          # main experiment (dense + LR)
run_pipeline.py          # robustness: dense+rule, BM25+LR, BM25+rule
gen_evaluation.py        # optional: regenerate 4,040 answers
eval_gen_only.py         # generation metrics
gen_significance.py      # paired Wilcoxon + FDR
heterogeneity.py         # turn/topic stratification
ablation.py              # feature ablation + random/rule baselines
gen_fig4.py              # generation figure from CSV
check_outputs.py         # numeric checks
```

`scripts/run_all.py` encodes this order. It snapshots each configuration into `outputs/runs/<config>/` so that later runs do not overwrite earlier tables.

## Expected resources

| Stage | Time | Notes |
|---|---|---|
| Download data | minutes | GitHub clone; about 16 MB |
| Download model | minutes to tens of minutes | about 1.3 GB |
| Law-vector precompute | 30–60 min CPU; seconds with cache | 17,229 articles, bge-large-zh-v1.5 |
| Main dense+LR run | minutes with cached rewrites/vectors | no API calls |
| Full four-config robustness | tens of minutes | mostly retrieval |
| Regenerate 10,130 rewrites | depends on API quota | qwen-turbo, temperature 0 |
| Regenerate 4,040 answers | depends on API quota | qwen-plus, temperature 0.3 |

The repository includes `rewrites.jsonl`, `generations.jsonl`, and `per_query_dense.npz`, so the default reproduction path does not call the API.

## Data fields

`dataset.json` is a list of conversations. Each conversation has an `id` and a `conversation` list; each turn has:

- `user`: current question
- `assistant`: reference answer
- `keyword`: expert-annotated keywords
- `article`: expert-annotated relevant provisions
- `article_context`: provision text snippets

`law_library.jsonl` has one JSON object per line:

- `id`: integer article id
- `name`: provision name, e.g. "Civil Code of the People's Republic of China, Article 1" (the corpus stores this string in Chinese)
- `content`: provision text

`src/attributes.py` normalizes `conversation`/`user` into `rounds`/`question`; downstream code uses the normalized structure.

## Split and leakage control

- Split unit: conversation, not query.
- Ratio: 80% train / 20% test.
- Seed: 42.
- Train: 4,055 queries; test: 1,010 queries.
- No conversation appears in both sides. This is why the test-set R2 mean (0.3690) differs from the full-set R2 mean (0.3505).

## Statistical tests

- Retrieval and generation comparisons: two-sided paired Wilcoxon signed-rank tests.
- Multiple comparisons: Benjamini–Hochberg FDR.
- Ablation: each configuration vs Sys-All on per-query Recall@10; n = 1,010.
- Random baseline: analytic same-rate mixture plus 100 resamples; report mean ± SD.
- The p-values in `overall_comparison.csv` and `ablation.csv` answer different questions; do not substitute one for the other.

## Known caveats

1. **17,228 vs 17,229 — resolved.** The released file contains 17,229 unique records (IDs 0–17228, no duplicate IDs). The manuscript uses 17,229 and adds a footnote that the upstream README states 17,228. The experiments index the released file as distributed. See `docs/LAW_COUNT_DECISION.md`.
2. **Dense-dependent router features.** Ambiguity uses dense top-10 topic entropy; topic shift uses dense embeddings. Under BM25 the router AUC drops to 0.528, which is reported as a boundary condition, not hidden.
3. **Single seed.** The main split uses seed 42. The paper does not claim multi-seed stability; do not add a multi-seed claim without running it.
4. **Generation evaluated on test set only.** 4,040 generations, not all 5,065 queries. This is an API-budget constraint stated in the paper.
5. **Model versions.** API models can drift. The archive records `qwen-turbo` and `qwen-plus` as used at runtime; if exact snapshots are unavailable, state the access date.
