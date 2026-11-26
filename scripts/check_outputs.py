# -*- coding: utf-8 -*-
"""交付前输出校验：检查关键表是否存在，且关键数字与论文 1122 口径一致。

用法：
    python scripts/check_outputs.py

退出码：0 = 通过；1 = 缺文件或关键数字不一致。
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
            print(f"[缺文件] {path}")
            ok = False
            continue
        data = rows(path)
        for key_field, key, field, expected in spec:
            hit = [r for r in data if r.get(key_field) == key]
            if not hit:
                print(f"[缺行] {name}: {key}")
                ok = False
                continue
            actual = hit[0].get(field)
            if actual is None or not close(actual, expected):
                print(f"[不一致] {name}: {key}.{field} = {actual}, 期望 {expected}")
                ok = False
            else:
                print(f"[OK] {name}: {key}.{field} = {actual}")

    for name in FIGURES_EXPECTED:
        path = FIGURES / name
        if not path.exists():
            print(f"[缺图] {path}")
            ok = False
        else:
            print(f"[OK] figure: {name}")

    # 论文口径一致性提醒
    if (TABLES / "strategy_summary.csv").exists():
        data = rows(TABLES / "strategy_summary.csv")
        if data and data[0].get("n") != "5065":
            print("[提醒] strategy_summary n 不是 5065，请确认是否跑了全量。")
            ok = False

    print("\n结论:", "通过" if ok else "未通过")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
