"""实验：不同融合策略对 top1/top3 的影响"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from kb import build_index, load_docs, split_chunks, tokenize
from hybrid import bm25_rank, vector_rank

chunks = []
for d in load_docs():
    for t in split_chunks(d["text"]):
        chunks.append({"source": d["source"], "text": t, "tokens": tokenize(t)})
idf = build_index(chunks)

cases = json.loads(Path("eval/questions.json").read_text(encoding="utf-8"))
in_scope = [c for c in cases if c["source"]]


def weighted_rrf(lists, weights, k):
    scores = {}
    for ranked, w in zip(lists, weights):
        for rank, idx in enumerate(ranked, start=1):
            scores[idx] = scores.get(idx, 0.0) + w * (1.0 / (k + rank))
    return [i for i, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]


def score_fusion(bm_scores, vec_scores, alpha):
    def norm(xs):
        lo, hi = min(xs), max(xs)
        return [(x - lo) / (hi - lo) if hi > lo else 0.0 for x in xs]

    nb, nv = norm(bm_scores), norm(vec_scores)
    fused = [(alpha * nb[i] + (1 - alpha) * nv[i], i) for i in range(len(chunks))]
    return [i for _, i in sorted(fused, reverse=True)]


def evaluate(name, rank_fn):
    h1 = h3 = 0
    miss = []
    for c in in_scope:
        order = rank_fn(c["question"])
        texts = [chunks[i]["text"] for i in order[:3]]
        a1 = c["must_contain"] in texts[0]
        a3 = any(c["must_contain"] in t for t in texts)
        h1 += a1
        h3 += a3
        if not a1:
            miss.append(c["id"])
    n = len(in_scope)
    print(f"{name:<26} top1 {h1:>2}/{n} ({h1/n:4.0%})   top3 {h3:>2}/{n} ({h3/n:4.0%})   漏 {miss}")


def ranks(q):
    b, bs = bm25_rank(q, chunks)
    v, vs = vector_rank(q, chunks, idf)
    return b, bs, v, vs


print("=== 单路基线 ===")
evaluate("只 BM25", lambda q: ranks(q)[0])
evaluate("只 向量", lambda q: ranks(q)[2])

print("\n=== RRF（只看名次） ===")
for k, w in [(60, (1, 1)), (60, (1, 2)), (60, (1, 3)), (10, (1, 1)), (10, (1, 2))]:
    evaluate(
        f"RRF k={k} 权重{w}",
        lambda q, k=k, w=w: weighted_rrf([ranks(q)[0], ranks(q)[2]], w, k),
    )

print("\n=== 分数融合（归一化后加权，alpha 是 BM25 权重） ===")
for a in (0.3, 0.5, 0.7):
    evaluate(
        f"分数融合 alpha={a}",
        lambda q, a=a: score_fusion(ranks(q)[1], ranks(q)[3], a),
    )
