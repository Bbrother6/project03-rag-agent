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
from hybrid import (  # noqa: E402
    RRF_WEIGHTS,
    THRESHOLD_EMB,
    bm25_rank,
    hybrid_search,
    multi_query_search,
    rrf_fuse_weighted,
    vector_rank,
)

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

    if mode == "hybrid+rr":
        hits, _ = hybrid_search(question, chunks, idf, top_k=TOP_K, candidate_k=CANDIDATE_K,
                                use_rerank=True)
        idx_by_id = {id(c): i for i, c in enumerate(chunks)}
        return [idx_by_id[id(c)] for _, c in hits]

    if mode == "multi":
        hits, _ = multi_query_search(question, chunks, idf, top_k=TOP_K, candidate_k=CANDIDATE_K)
        idx_by_id = {id(c): i for i, c in enumerate(chunks)}
        return [idx_by_id[id(c)] for _, c in hits]

    bm, _ = bm25_rank(question, chunks)
    vec, _ = vector_rank(question, chunks, idf, use_embedding=True)
    fused = rrf_fuse_weighted([bm[:CANDIDATE_K], vec[:CANDIDATE_K]], RRF_WEIGHTS)
    return [idx for idx, _ in fused[:TOP_K]]


def evaluate(mode, cases, chunks, idf):
    """按分类统计 top1 / top3。"""
    buckets = {}
    for case in cases:
        if not case["source"]:
            continue
        bucket = buckets.setdefault(case.get("cat", "全部"), {"n": 0, "h1": 0, "h3": 0, "miss": []})
        bucket["n"] += 1

        idxs = ranking(mode, case["question"], chunks, idf)
        texts = [chunks[i]["text"] for i in idxs]
        a1 = case["must_contain"] in texts[0]
        a3 = any(case["must_contain"] in t for t in texts)
        bucket["h1"] += a1
        bucket["h3"] += a3
        if not a1:
            bucket["miss"].append(case["id"])
    return buckets


def main():
    chunks = []
    for doc in load_docs():
        for text in split_chunks(doc["text"]):
            chunks.append({"source": doc["source"], "text": text, "tokens": tokenize(text)})
    idf = build_index(chunks)

    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "questions.json"
    cases = json.loads(path.read_text(encoding="utf-8"))
    print(f"题目文件：{path.name}　共 {len(cases)} 条\n")

    for mode in ("tfidf", "bm25", "vector", "hybrid", "hybrid+rr", "multi"):
        buckets = evaluate(mode, cases, chunks, idf)
        print(f"【{mode}】")
        for name, b in buckets.items():
            print(f"  {name:<4} top1 {b['h1']:>2}/{b['n']:<2} {b['h1']/b['n']:>4.0%}   "
                  f"top3 {b['h3']:>2}/{b['n']:<2} {b['h3']/b['n']:>4.0%}   漏 {b['miss']}")
        print()

    # ---------- 库外拒答 ----------
    out_scope = [c for c in cases if not c["source"]]
    if out_scope:
        hits_by_id = {}
        correct = 0
        for c in out_scope:
            _, best = hybrid_search(c["question"], chunks, idf, top_k=3)
            ok = best < THRESHOLD_EMB
            correct += ok
            hits_by_id[c["id"]] = (c["question"], best, ok)

        print(f"【拒答】{correct}/{len(out_scope)} = {correct/len(out_scope):.0%}"
              f"　阈值 {THRESHOLD_EMB}")
        for cid, (q, score, ok) in hits_by_id.items():
            mark = "✓" if ok else "✗ 误答"
            print(f"  {mark:<4} #{cid:<2} 最高分 {score:.3f}  {q}")

        scores = [v[1] for v in hits_by_id.values()]
        print(f"\n  库外最高分 {max(scores):.3f}　（阈值 {THRESHOLD_EMB}，越接近越危险）")


if __name__ == "__main__":
    main()
