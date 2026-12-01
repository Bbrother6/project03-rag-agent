"""对比三种检索方式：TF-IDF / BM25 / 混合

跑法：python eval/compare.py
只统计库内 18 条题目的 top1 / top3 命中率。
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from kb import build_index, load_docs, split_chunks, tokenize  # noqa: E402
from hybrid import RRF_WEIGHTS, bm25_rank, rrf_fuse_weighted, vector_rank  # noqa: E402

TOP_K = 3
CANDIDATE_K = 10


def ranking(mode, question, chunks, idf):
    if mode == "tfidf":
        order, _ = vector_rank(question, chunks, idf, use_embedding=False)
        return order[:TOP_K]
    if mode == "bm25":
        order, _ = bm25_rank(question, chunks)
        return order[:TOP_K]
    if mode == "vector":
        order, _ = vector_rank(question, chunks, idf, use_embedding=True)
        return order[:TOP_K]

    bm, _ = bm25_rank(question, chunks)
    vec, _ = vector_rank(question, chunks, idf, use_embedding=True)
    fused = rrf_fuse_weighted([bm[:CANDIDATE_K], vec[:CANDIDATE_K]], RRF_WEIGHTS)
    return [idx for idx, _ in fused[:TOP_K]]


def main():
    chunks = []
    for doc in load_docs():
        for text in split_chunks(doc["text"]):
            chunks.append({"source": doc["source"], "text": text, "tokens": tokenize(text)})
    idf = build_index(chunks)

    cases = json.loads((Path(__file__).parent / "questions.json").read_text(encoding="utf-8"))
    in_scope = [c for c in cases if c["source"]]

    print(f"{'模式':<8} {'top1':>10} {'top3':>10}")
    print("-" * 32)

    detail = {}
    for mode in ("tfidf", "bm25", "vector", "hybrid"):
        h1 = h3 = 0
        misses = []
        for case in in_scope:
            idxs = ranking(mode, case["question"], chunks, idf)
            texts = [chunks[i]["text"] for i in idxs]
            a1 = case["must_contain"] in texts[0]
            a3 = any(case["must_contain"] in t for t in texts)
            h1 += a1
            h3 += a3
            if not a1:
                misses.append(case["id"])
        n = len(in_scope)
        detail[mode] = misses
        print(f"{mode:<8} {h1:>4}/{n} {h1/n:>5.0%} {h3:>4}/{n} {h3/n:>5.0%}")

    print("\ntop1 未命中的题号：")
    for mode, misses in detail.items():
        print(f"  {mode:<8} {misses}")


if __name__ == "__main__":
    main()
