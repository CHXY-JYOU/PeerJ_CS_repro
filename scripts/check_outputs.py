# -*- coding: utf-8 -*-
"""Pre-delivery sanity check of the result tables.

Verifies that the key tables exist and that the headline numbers match the
values reported in the manuscript (full-set configuration, n = 5,065).

Usage:
    python scripts/check_outputs.py

Exit code: 0 = all checks passed; 1 = a file is missing or a value differs.
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"

CHECKS = {
    "strategy_summary.csv": [
        ("strategy", "r0", "mean_recall@10", 0.2987),
        ("strategy", "r1", "mean_recall@10", 0.3309),
        ("strategy", "r2", "mean_recall@10", 0.3505),
    ],
    "ablation_systems.csv": [
        ("system", "Sys-None", "recall@10", 0.3039),
        ("system", "Sys-All", "recall@10", 0.3690),
        ("system", "Sys-Router", "recall@10", 0.3596),
    ],
    "ablation.csv": [
        ("config", "all features (full)", "auc", 0.6303),
        ("config", "w/o shift", "auc", 0.5653),
        ("config", "w/o shift", "retention_vs_all", 0.9405),
    ],
    "gen_summary.csv": [
        ("strategy", "r0", "rouge_l", 0.1396),
        ("strategy", "r2", "rouge_l", 0.1462),
        ("strategy", "router", "rouge_l", 0.1448),
    ],
}

FIGURES_EXPECTED = [
    "fig1_architecture_en.png",
    "fig2_generation_en.png",
    "fig3_feature_importance_en.png",
    "fig4_cost_effectiveness_en.png",
    "fig5_heterogeneity_en.png",
]


def rows(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def close(a, b, tol=0.002):
    return abs(float(a) - float(b)) <= tol


def main():
    ok = True
    for name, spec in CHECKS.items():
        path = TABLES / name
        if not path.exists():
            print(f"[MISSING FILE] {path}")
            ok = False
            continue
        data = rows(path)
        for key_field, key, field, expected in spec:
            hit = [r for r in data if r.get(key_field) == key]
            if not hit:
                print(f"[MISSING ROW] {name}: {key}")
                ok = False
                continue
            actual = hit[0].get(field)
            if actual is None or not close(actual, expected):
                print(f"[MISMATCH] {name}: {key}.{field} = {actual}, expected {expected}")
                ok = False
            else:
                print(f"[OK] {name}: {key}.{field} = {actual}")

    for name in FIGURES_EXPECTED:
        path = FIGURES / name
        if not path.exists():
            print(f"[MISSING FIGURE] {path}")
            ok = False
        else:
            print(f"[OK] figure: {name}")

    # Consistency warning: the reported values refer to the full set.
    if (TABLES / "strategy_summary.csv").exists():
        data = rows(TABLES / "strategy_summary.csv")
        if data and data[0].get("n") != "5065":
            print("[WARNING] strategy_summary n is not 5065; full-set run expected.")
            ok = False

    print("\nResult:", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())