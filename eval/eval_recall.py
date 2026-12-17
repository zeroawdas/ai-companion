"""记忆检索评测：在预置记忆库上计算 recall@1 / @3 / @5，对比三种检索方式。

用法（在 ai-companion 目录下）：
    python eval/eval_recall.py

评测使用临时目录，不会读写真实记忆库（~/.ai-companion/memory_data）。
"""
import json
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# 必须在 import config 之前设置，避免评测污染真实记忆库
_TMP_DIR = tempfile.mkdtemp(prefix="ac_eval_")
os.environ["MEMORY_DIR"] = _TMP_DIR

from memory_store import MemoryStore

MODES = [("vector", "向量检索"), ("bm25", "BM25 检索"), ("hybrid", "混合检索(RRF)")]
KS = [1, 3, 5]


def load_dataset():
    path = os.path.join(ROOT, "data", "eval_queries.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    dataset = load_dataset()
    memories = dataset["memories"]
    queries = dataset["queries"]

    store = MemoryStore(memory_dir=os.path.join(_TMP_DIR, "eval"))
    # 用真实写入路径（含去重）建库，顺便验证评测集本身没有相近到被去重的记忆
    skipped = [m for m in memories if store.add_memory(m) is None]
    if skipped:
        print(f"[警告] 有 {len(skipped)} 条记忆被去重丢弃，评测集需要调整：")
        for m in skipped:
            print("   -", m)
    n_mem = len(store.get_all_memories())
    print(f"评测集：{n_mem} 条记忆，{len(queries)} 个问题\n")

    def recall_at(mode, k):
        hit = 0
        for q in queries:
            results = store.search(q["query"], top_k=k, mode=mode)
            if any(r["content"] == q["expected"] for r in results):
                hit += 1
        return hit / len(queries) * 100

    header = f"{'检索方式':<14}" + "".join(f"{'Recall@' + str(k):>12}" for k in KS)
    print(header)
    print("-" * len(header))
    report = {}
    for mode, name in MODES:
        scores = [recall_at(mode, k) for k in KS]
        report[mode] = scores
        print(f"{name:<14}" + "".join(f"{s:>11.1f}%" for s in scores))

    # 打印混合检索 top-5 都召不回的坏例，方便排查
    misses = []
    for q in queries:
        results = store.search(q["query"], top_k=5, mode="hybrid")
        if not any(r["content"] == q["expected"] for r in results):
            misses.append((q["query"], q["expected"]))
    print(f"\n混合检索 top-5 漏召回：{len(misses)} 条")
    for query, expected in misses:
        print(f"   问题：{query}  ->  期望：{expected}")

    shutil.rmtree(_TMP_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()
