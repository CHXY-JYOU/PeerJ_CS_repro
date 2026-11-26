# -*- coding: utf-8 -*-
"""校验 LexRAG 数据完整性：对话数、查询数、字段、法条数与重复 id。

用法：
    python scripts/verify_data.py

退出码：0 = 通过；1 = 数据缺失或关键字段缺失；2 = 计数与论文口径不一致（仅警告）。
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(os.environ.get("LEXRAG_ROOT", ROOT / "data" / "raw" / "LexRAG"))
DATA = BASE / "data"
DATASET = DATA / "dataset.json"
LAWS = DATA / "law_library.jsonl"
EXPECTED_DIALOGUES = 1013
EXPECTED_QUERIES = 5065
EXPECTED_LAWS = {17229}


def main():
    if not DATASET.exists() or not LAWS.exists():
        print(f"缺少数据文件：{DATASET} 或 {LAWS}")
        print("先运行：python scripts/download_lexrag.py")
        return 1

    with open(DATASET, "r", encoding="utf-8") as f:
        raw = json.load(f)
    convs = raw.get("conversations", raw) if isinstance(raw, dict) else raw

    n_queries = 0
    bad_rounds = 0
    for conv in convs:
        rounds = conv.get("conversation", conv.get("rounds", []))
        n_queries += len(rounds)
        for rnd in rounds:
            if not rnd.get("user") and not rnd.get("question"):
                bad_rounds += 1

    laws = []
    bad_laws = 0
    with open(LAWS, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                laws.append(json.loads(line))
            except json.JSONDecodeError:
                bad_laws += 1
                print(f"第 {i} 行不是合法 JSON")

    law_ids = {law.get("id") for law in laws}
    print(f"对话数: {len(convs)}（期望 {EXPECTED_DIALOGUES}）")
    print(f"查询数: {n_queries}（期望 {EXPECTED_QUERIES}）")
    print(f"法条数: {len(laws)}（投稿口径 17,229；上游 README 写 17,228）")
    print(f"法条唯一 id: {len(law_ids)}")
    print(f"缺 user/question 的轮次: {bad_rounds}")
    print(f"非法 JSON 法条行: {bad_laws}")

    ok = True
    if len(convs) != EXPECTED_DIALOGUES or n_queries != EXPECTED_QUERIES:
        print("计数与论文不一致，请检查数据版本。")
        ok = False
    if bad_rounds or bad_laws:
        print("存在字段缺失或非法行，不能直接用于复现。")
        ok = False
    if len(laws) not in EXPECTED_LAWS:
        print("法条数与论文口径不一致，需要统一后再投稿。")
        ok = False
    if len(law_ids) != len(laws):
        print("法条 id 存在重复，检索结果可能不可复现。")
        ok = False

    print("\n结论:", "通过" if ok else "未通过")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
