"""混合检索：BM25 + TF-IDF 向量，用 RRF 融合

为什么要有这个文件：
    单一检索器各有短板——BM25 精确匹配强但不懂语义，向量懂语义但精确匹配弱。
    混合召回取长补短，再用 RRF 融合两路排名。

RRF（Reciprocal Rank Fusion）：
    分数 = Σ 1 / (k + 名次)
    只看排名、不看原始分数，所以能融合量纲完全不同的检索器，业界最常用。

接真 embedding 的位置在 `vector_rank` 里标了 TODO。
"""

import math
import os
from collections import Counter

import embedding
import rerank
from kb import cosine, tokenize

RRF_K = 60

# 两路权重：(BM25, 向量)
# 为什么向量给 2 倍：BM25 靠词频，容易把「同一个词反复出现」的段落排到第一；
# 语义向量对「是不是真的在问这件事」判断更准。等权融合会把向量的置信度优势抹平。
# 警告：这个权重是在 18 条库内问题上调出来的，样本扩大后必须重新验证（有过拟合风险）。
RRF_WEIGHTS = (1.0, 2.0)

# 拒答阈值。两种向量算法分数尺度不同，不能共用一个值：
# - embedding 余弦：库内最低约 0.55、库外最高约 0.53，边界很窄
# - TF-IDF 余弦：0.25 左右
# 阈值必须靠评测集标定，不能拍脑袋。
THRESHOLD_EMB = 0.537
THRESHOLD_TFIDF = 0.25


# ============================================================
# BM25
# ============================================================
class BM25:
    """TF-IDF 的改进版，多了「词频饱和」和「文档长度归一化」。

    直觉：
    - 一个词出现越多越相关，但增长会饱和（不会因为出现 100 次就加 100 分）
    - 文档越长越容易撞词，所以要按长度打折
    - 词在库里越少见，越有区分度
    """

    def __init__(self, docs_tokens, k1=1.5, b=0.75):
        self.tfs = [Counter(d) for d in docs_tokens]
        self.dls = [len(d) for d in docs_tokens]
        self.N = len(docs_tokens) or 1
        self.avgdl = sum(self.dls) / self.N or 1
        self.k1 = k1
        self.b = b

        df = Counter()
        for tokens in docs_tokens:
            for t in set(tokens):
                df[t] += 1

        self.idf = {
            t: math.log((self.N - n + 0.5) / (n + 0.5) + 1) for t, n in df.items()
        }

    def scores(self, query_tokens):
        out = []
        for i, tf in enumerate(self.tfs):
            s = 0.0
            dl = self.dls[i]
            for t in query_tokens:
                if t not in tf:
                    continue
                f = tf[t]
                denom = f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                s += self.idf.get(t, 0.0) * (f * (self.k1 + 1)) / denom
            out.append(s)
        return out


# ============================================================
# 两路召回
# ============================================================
def bm25_rank(query, chunks):
    model = BM25([c["tokens"] for c in chunks])
    scores = model.scores(tokenize(query))
    order = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
    return order, scores


def vector_rank(query, chunks, idf, use_embedding=True):
    """向量路。

    use_embedding=True  且有 fastembed → 用 bge 真语义向量
    否则 → 退回 TF-IDF 余弦（只认字面）

    两种情况下，排序和融合逻辑完全一样。
    """
    if use_embedding and embedding.available():
        embedding.attach(chunks)
        query_vec = embedding.embed([query])[0]
        sims = [embedding.cos_vec(query_vec, c["emb"]) for c in chunks]
        return sorted(range(len(chunks)), key=lambda i: sims[i], reverse=True), sims

    tokens = tokenize(query)
    tf = Counter(tokens)
    n = len(tokens) or 1
    query_vec = {t: (c / n) * idf[t] for t, c in tf.items() if t in idf}

    sims = [cosine(query_vec, c["vec"]) for c in chunks]
    order = sorted(range(len(chunks)), key=lambda i: sims[i], reverse=True)
    return order, sims


# ============================================================
# RRF 融合
# ============================================================
def rrf_fuse(ranked_lists, k=RRF_K):
    scores = {}
    for ranked in ranked_lists:
        for rank, idx in enumerate(ranked, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)


def rrf_fuse_weighted(ranked_lists, weights, k=RRF_K):
    """带权重的 RRF。

    为什么需要权重：等权 RRF 只看名次、不看分差。
    如果一路以 0.72 对 0.63 明显领先，另一路只是词频堆出来的第一名，
    等权融合会把前者的置信度优势直接抹平——实测就差这一条题。
    """
    scores = {}
    for ranked, weight in zip(ranked_lists, weights):
        for rank, idx in enumerate(ranked, start=1):
            scores[idx] = scores.get(idx, 0.0) + weight * (1.0 / (k + rank))
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)


def hybrid_search(query, chunks, idf, top_k=3, candidate_k=10, use_rerank=None):
    """返回 (hits, best_similarity)。

    hits: [(分数, chunk), ...]　分数是融合分（重排后仍显示融合分，便于对比）
    best_similarity: 向量路的最高余弦，用来判断「到底有没有找到」

    流程：两路召回 → 加权 RRF 融合 → （可选）cross-encoder 精排 → 取 top_k
    """
    if use_rerank is None:
        use_rerank = os.getenv("ENABLE_RERANK", "1") == "1"

    bm25_order, _ = bm25_rank(query, chunks)
    vec_order, vec_scores = vector_rank(query, chunks, idf)

    fused = rrf_fuse_weighted(
        [bm25_order[:candidate_k], vec_order[:candidate_k]],
        RRF_WEIGHTS,
    )

    # 归一化：两路都排第 1 时 = 1.0
    max_possible = sum(RRF_WEIGHTS) * (1.0 / (RRF_K + 1))
    fused_score = {idx: score / max_possible for idx, score in fused}

    # 精排：先取 candidate_k 条候选，用 cross-encoder 逐对打分再排序
    if use_rerank and embedding.available() and rerank.available() and len(fused) > top_k:
        candidates = [chunks[idx] for idx, _ in fused[:candidate_k]]
        reranked = rerank.rerank(query, candidates, top_k=top_k)
        by_text = {chunks[idx]["text"]: fused_score[idx] for idx, _ in fused[:candidate_k]}
        hits = [(by_text.get(c["text"], 0.0), c) for _, c in reranked]
    else:
        hits = [(fused_score[idx], chunks[idx]) for idx, _ in fused[:top_k]]

    return hits, max(vec_scores) if vec_scores else 0.0
