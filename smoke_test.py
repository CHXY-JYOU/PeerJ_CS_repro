# -*- coding: utf-8 -*-
"""Smoke test: verifies that the routing + statistics + visualisation chain runs
end to end on synthetic data. The real LexRAG data is not involved."""
import sys, os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src import routing, stats, visualize

def main():
    rng = np.random.RandomState(42)
    meta, X, y = [], [], []
    for c in range(50):
        for t in range(1, 5):
            coref = rng.uniform(0, 0.4)
            ellip = rng.uniform(0, 1)
            ambig = rng.uniform(0, 3)
            shift = rng.uniform(0, 0.8)
            X.append([coref, ellip, ambig, shift, float(t)])
            meta.append({"conv_id": f"c{c}", "turn": t})
            prob = 0.2 + 0.3 * (t - 1) / 3 + 0.3 * coref + 0.2 * ambig / 3
            y.append(1.0 if rng.rand() < prob else 0.0)
    X, y = np.asarray(X, dtype="float32"), np.asarray(y, dtype="float32")

    train_idx, test_idx = routing.dialogue_split(meta)
    router = routing.LRRouter().fit(X[train_idx], y[train_idx])
    pred = router.predict(X[test_idx])
    proba = router.predict_proba(X[test_idx])[:, 1]
    rm = routing.router_metrics(y[test_idx], pred, proba)
    print("Routing quality:", {k: round(v, 4) if isinstance(v, float) else v for k, v in rm.items()})
    imp = router.feature_importance()
    print("Feature importance:", {k: round(v, 3) for k, v in imp.items()})

    results = {}
    for name in ("none", "all", "router"):
        results[name] = {
            (meta[test_idx[i]]["conv_id"], meta[test_idx[i]]["turn"]): {
                "recall@10": float(y[test_idx[i]] * 0.5 + rng.rand() * 0.3),
                "ndcg@10": float(y[test_idx[i]] * 0.4),
            }
            for i in range(len(test_idx))
        }
    paired = stats.summarize_paired(results)
    print("Paired comparison rows:", len(paired))
    print(paired.head(3).to_string(index=False))

    p1 = visualize.fig_feature_importance(imp)
    p2 = visualize.fig_cost_performance([
        {"name": "A", "cost_ratio": 0.0, "recall": 0.3},
        {"name": "B", "cost_ratio": 1.0, "recall": 0.5},
        {"name": "C", "cost_ratio": 0.4, "recall": 0.48},
    ])
    print("Figures written:", os.path.basename(p1), os.path.basename(p2))
    print("SMOKE TEST PASS")

if __name__ == "__main__":
    main()