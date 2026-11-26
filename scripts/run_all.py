# -*- coding: utf-8 -*-
"""一键复现入口。

默认只打印命令（dry run），加 --execute 才真正运行：
    python scripts/run_all.py --execute
    python scripts/run_all.py --execute --quick
    python scripts/run_all.py --execute --reuse-generated

说明：
- --quick        只跑前 20 段对话，用于验证管线，不用于论文数字；
- --reuse-generated  直接使用 data/processed/generations.jsonl，不再调用生成 API；
- --with-generation  重新调用 qwen-plus 生成回答（需要 OPENAI_API_KEY，费用较高）。
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
RUNS = OUT / "runs"
PY = sys.executable


def run(cmd, execute, env=None):
    print("  " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
    if execute:
        subprocess.run(cmd, cwd=str(ROOT), check=True, env=env)


def snapshot(name):
    dst = RUNS / name
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "tables").mkdir(parents=True, exist_ok=True)
    (dst / "figures").mkdir(parents=True, exist_ok=True)
    for f in (OUT / "tables").glob("*.csv"):
        shutil.copy2(f, dst / "tables" / f.name)
    for f in (OUT / "figures").glob("*"):
        if f.suffix.lower() in {".png", ".pdf"}:
            shutil.copy2(f, dst / "figures" / f.name)
    print(f"  已快照 -> {dst}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true", help="真正执行；否则只打印命令")
    ap.add_argument("--quick", action="store_true", help="20 段对话快速验证")
    ap.add_argument("--reuse-generated", action="store_true",
                    help="复用 data/processed/generations.jsonl")
    ap.add_argument("--with-generation", action="store_true",
                    help="重新调用生成 API（需要 OPENAI_API_KEY）")
    args = ap.parse_args()

    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")

    print("=" * 72)
    print("PeerJ CS reproducibility pipeline")
    print(f"root: {ROOT}")
    print(f"mode: {'quick(20 dialogues)' if args.quick else 'full'}")
    print("=" * 72)

    print("\n[0] 数据与模型")
    run([PY, "scripts/download_lexrag.py"], args.execute, env)
    run([PY, "scripts/download_models.py", "--source", "modelscope"], args.execute, env)
    run([PY, "scripts/verify_data.py"], args.execute, env)

    print("\n[1] 预计算法条向量（首次约 30-60 分钟 CPU；有 cache 时秒级）")
    run([PY, "precompute_vectors.py"], args.execute, env)

    print("\n[2] 主实验：dense + LR")
    base = [PY, "run_pipeline.py", "--mode", "pilot" if args.quick else "full",
            "--retriever", "dense", "--router", "lr"]
    if args.quick:
        base += ["--limit", "20"]
    run(base, args.execute, env)
    if args.execute:
        snapshot("dense_lr")

    if not args.quick:
        print("\n[3] 稳健性：dense + rule / BM25 + LR / BM25 + rule")
        for retriever, router, name in [
            ("dense", "rule", "dense_rule"),
            ("bm25", "lr", "bm25_lr"),
            ("bm25", "rule", "bm25_rule"),
        ]:
            cmd = [PY, "run_pipeline.py", "--mode", "full",
                   "--retriever", retriever, "--router", router]
            run(cmd, args.execute, env)
            if args.execute:
                snapshot(name)

    print("\n[4] 生成端（4 策略 × 测试集）")
    if args.reuse_generated:
        src = ROOT / "data" / "processed" / "generations.jsonl"
        dst = OUT / "generations.jsonl"
        print(f"  复用 {src} -> {dst}")
        if args.execute:
            shutil.copy2(src, dst)
    elif args.with_generation:
        if not env.get("OPENAI_API_KEY"):
            raise SystemExit("--with-generation 需要设置 OPENAI_API_KEY")
        cmd = [PY, "gen_evaluation.py", "--mode", "pilot" if args.quick else "full",
               "--retriever", "dense", "--gen-concurrency", "16"]
        if args.quick:
            cmd += ["--max-gen", "80"]
        run(cmd, args.execute, env)
    else:
        print("  未选择生成方式：跳过。正式复现请加 --reuse-generated 或 --with-generation。")

    print("\n[5] 生成端评估、显著性、异质性、消融、图")
    for cmd in [
        [PY, "eval_gen_only.py"],
        [PY, "gen_significance.py"],
        [PY, "heterogeneity.py"],
        [PY, "ablation.py"],
        [PY, "gen_fig4.py"],
    ]:
        run(cmd, args.execute, env)

    print("\n[6] 输出校验")
    run([PY, "scripts/check_outputs.py"], args.execute, env)

    if not args.execute:
        print("\n这是 dry run。确认无误后加 --execute。")
    else:
        print("\n完成。结果在 outputs/tables、outputs/figures；各配置快照在 outputs/runs。")


if __name__ == "__main__":
    main()
