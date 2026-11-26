# Figures

English versions used in the manuscript. Each figure has a PDF (vector) and a PNG (preview).

| File | Manuscript figure | Content |
|---|---|---|
| `fig1_architecture_en.pdf` / `.png` | Figure 1 | System architecture and three systems |
| `fig2_generation_en.pdf` / `.png` | Figure 2 | Generation quality, four metrics |
| `fig3_feature_importance_en.pdf` / `.png` | Figure 3 | LR coefficients, dense + BM25 |
| `fig4_cost_effectiveness_en.pdf` / `.png` | Figure 4 | Cost-effectiveness plane |
| `fig5_heterogeneity_en.pdf` / `.png` | Figure 5 | Heterogeneity by turn and topic |

The figures were generated from the same CSV tables or from the per-query cache. `gen_fig4.py` reads `outputs/tables/gen_summary.csv`; the other figure scripts are in the root (`run_pipeline.py` calls `src/visualize.py`, and `heterogeneity.py` writes its own figure).

`cost_performance.png`, `feature_importance.png`, `router_gain_scatter.png`, `heterogeneity.png`, and `generation_metrics.png` are diagnostic versions produced by the scripts. The manuscript uses the five `fig*_en` files above; keep the diagnostic versions only as supporting material.

For PeerJ submission, upload figures as separate files, not embedded in the manuscript. Use the PDF versions for vector quality; use PNG only for preview.
