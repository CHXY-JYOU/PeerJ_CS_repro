# Result tables

All CSVs here are produced by the scripts in this repository. `scripts/check_outputs.py` verifies the key numbers against the manuscript's 1122 version.

| File | Content | Main numbers |
|---|---|---|
| `dataset_stats.csv` | Dataset counts | 1,013 dialogues; 5,065 queries; 17,229 raw law articles |
| `experiment_config.csv` | Models and parameters | bge-large-zh-v1.5; qwen-turbo; qwen-plus; seed 42 |
| `strategy_summary.csv` | R0/R1/R2 on the full set | 0.2987 / 0.3309 / 0.3505 Recall@10; n = 5,065 |
| `strategy_summary_dense.csv` | Dense retriever-only strategy summary | same as above |
| `strategy_summary_bm25.csv` | BM25 strategy summary | 0.1899 / 0.2108 / 0.2668 Recall@10 |
| `feature_importance_dense.csv` | LR coefficients, dense | shift +1.455; coref +0.710; ambig +0.323 |
| `feature_importance_bm25.csv` | LR coefficients, BM25 | shift +0.595; coref +0.471; ambig +0.200 |
| `ablation_systems.csv` | Three-system test-set means | 0.3039 / 0.3690 / 0.3596 Recall@10 |
| `overall_comparison.csv` | Paired tests, dense + LR | all vs router Recall p = 0.205; nDCG p = 0.012 |
| `overall_comparison_dense.csv` | Alias of dense paired tests | same family |
| `overall_comparison_bm25.csv` | Paired tests, BM25 + LR | all vs router Recall p = 0.0023 |
| `ablation.csv` | Feature ablation | full AUC 0.6303; w/o shift 0.5653; retention 0.9405 |
| `ablation_random.csv` | Random / rule baselines | random recall 0.3348; LR 0.3596 |
| `gen_summary.csv` | Generation quality | R0/R2/Router ROUGE-L 0.1396 / 0.1462 / 0.1448 |
| `gen_significance.csv` | Generation paired tests | R2 vs R0 four metrics |
| `heterogeneity.csv` | Turn/topic stratification | ΔRecall by turn and topic |

Notes:

- `strategy_summary.csv` is the full-set table (n = 5,065); `ablation_systems.csv` is the test-set table (n = 1,010). Do not mix them in the manuscript.
- The current manuscript uses 97.5% absolute retention (0.3596 / 0.3690) and 85.6% incremental retention; ignore the old 99.7% figure from `paper2_tables.md`.
- `dataset_stats.csv` records both 17,228 (manuscript) and 17,229 (raw file) so the discrepancy is visible; resolve it before submission.
