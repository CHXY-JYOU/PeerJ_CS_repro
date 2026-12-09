# -*- coding: utf-8 -*-
"""One-command reproduction entry point.

By default only the commands are printed (dry run); add --execute to run them:
    python scripts/run_all.py --execute
    python scripts/run_all.py --execute --quick
    python scripts/run_all.py --execute --reuse-generated

Options:
- --quick             run only the first 20 dialogues, to validate the pipeline
                      (not intended for the numbers reported in the paper);
- --reuse-generated   use data/processed/generations.jsonl instead of calling
                      the generation API;
- --with-generation   regenerate answers with qwen-plus (requires
                      OPENAI_API_KEY; higher cost).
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
    print(f"  Snapshot written -> {dst}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true",
                    help="actually run; otherwise only print the commands")
    ap.add_argument("--quick", action="store_true", help="20-dialogue smoke run")
    ap.add_argument("--reuse-generated", action="store_true",
                    help="reuse data/processed/generations.jsonl")
    ap.add_argument("--with-generation", action="store_true",
                    help="call the generation API again (requires OPENAI_API_KEY)")
    args = ap.parse_args()

    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")

    print("=" * 72)
    print("PeerJ CS reproducibility pipeline")
    print(f"root: {ROOT}")
    print(f"mode: {'quick(20 dialogues)' if args.quick else 'full'}")
    print("=" * 72)

    print("\n[0] Data and models")
    run([PY, "scripts/download_lexrag.py"], args.execute, env)
    run([PY, "scripts/download_models.py", "--source", "modelscope"], args.execute, env)
    run([PY, "scripts/verify_data.py"], args.execute, env)

    print("\n[1] Precompute provision vectors (about 30-60 min CPU on first run;"
          " seconds when the cache exists)")
    run([PY, "precompute_vectors.py"], args.execute, env)

    print("\n[2] Main experiment: dense + LR")
    base = [PY, "run_pipeline.py", "--mode", "pilot" if args.quick else "full",
            "--retriever", "dense", "--router", "lr"]
    if args.quick:
        base += ["--limit", "20"]
    run(base, args.execute, env)
    if args.execute:
        snapshot("dense_lr")

    if not args.quick:
        print("\n[3] Robustness: dense + rule / BM25 + LR / BM25 + rule")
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

    print("\n[4] Generation side (4 strategies x test set)")
    if args.reuse_generated:
        src = ROOT / "data" / "processed" / "generations.jsonl"
        dst = OUT / "generations.jsonl"
        print(f"  Reusing {src} -> {dst}")
        if args.execute:
            shutil.copy2(src, dst)
    elif args.with_generation:
        if not env.get("OPENAI_API_KEY"):
            raise SystemExit("--with-generation requires OPENAI_API_KEY")
        cmd = [PY, "gen_evaluation.py", "--mode", "pilot" if args.quick else "full",
               "--retriever", "dense", "--gen-concurrency", "16"]
        if args.quick:
            cmd += ["--max-gen", "80"]
        run(cmd, args.execute, env)
    else:
        print("  No generation option selected: skipping. For a full reproduction"
              " add --reuse-generated or --with-generation.")

    print("\n[5] Generation-side evaluation, significance, heterogeneity, ablation, figures")
    for cmd in [
        [PY, "eval_gen_only.py"],
        [PY, "gen_significance.py"],
        [PY, "heterogeneity.py"],
        [PY, "ablation.py"],
        [PY, "gen_fig4.py"],
    ]:
        run(cmd, args.execute, env)

    print("\n[6] Output checks")
    run([PY, "scripts/check_outputs.py"], args.execute, env)

    if not args.execute:
        print("\nThis was a dry run. Add --execute once the commands look right.")
    else:
        print("\nDone. Results are in outputs/tables and outputs/figures;"
              " per-configuration snapshots are in outputs/runs.")


if __name__ == "__main__":
    main()