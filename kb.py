# 最小知识库（零依赖版）
# 用 TF-IDF 代替 embedding，把 RAG 的完整流程跑一遍。
# 运行：python kb.py

import hashlib
import math
import re
import sys
from datetime import datetime
from pathlib import Path

DOCS_DIR = Path(__file__).parent / "docs"


# ---------- 第 1 步：读文档 ----------
def load_docs():
    """读全部文档，并带上元数据。

    为什么带 hash：判断「这篇文档变没变」，是增量更新的基础。
    为什么带 updated_at：回答时能说明依据是哪天的政策。
    """
    docs = []
    for path in sorted(DOCS_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        raw = path.read_bytes()
        docs.append({
            "source": path.name,
            "text": text,
            "hash": hashlib.sha1(raw).hexdigest()[:12],
            "updated_at": datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d"),
        })
    return docs


# ---------- 第 2 步：切块（chunk） ----------
def split_chunks(text, size=80, overlap=15):
    """按段落切，段落太长再按字数切。overlap 让相邻块有重叠，避免切断语义。"""
    paragraphs = [p.strip() for p in text.split("\n") if p.strip() and not p.startswith("#")]

    chunks = []
    for para in paragraphs:
        if len(para) <= size:
            chunks.append(para)
        else:
            start = 0
            while start < len(para):
                chunks.append(para[start:start + size])
                start += size - overlap
    return chunks


# ---------- 第 3 步：分词 ----------
def tokenize(text):
    """中文按单字，英文按单词。只是为了演示，真实项目用专业分词器。"""
    return re.findall(r"[a-zA-Z]+|[\u4e00-\u9fff]", text.lower())


# ---------- 第 4 步：建索引（TF-IDF） ----------
def build_index(chunks):
    # 文档频率 DF：有多少个块包含这个词
    df = {}
    for chunk in chunks:
        for token in set(chunk["tokens"]):
            df[token] = df.get(token, 0) + 1

    total = len(chunks)
    # IDF：越少见的词，权重越高
    idf = {token: math.log((total + 1) / (count + 1)) + 1 for token, count in df.items()}

    for chunk in chunks:
        tf = {}
        for token in chunk["tokens"]:
            tf[token] = tf.get(token, 0) + 1

        length = len(chunk["tokens"])
        chunk["vec"] = {
            token: (count / length) * idf[token] for token, count in tf.items()
        }

    return idf


# ---------- 第 5 步：检索 ----------
def cosine(a, b):
    common = set(a) & set(b)
    if not common:
        return 0.0
    dot = sum(a[t] * b[t] for t in common)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def search(question, chunks, idf, top_k=3):
    tokens = tokenize(question)
    tf = {}
    for token in tokens:
        tf[token] = tf.get(token, 0) + 1

    length = len(tokens)
    query_vec = {
        token: (count / length) * idf[token]
        for token, count in tf.items()
        if token in idf  # 词表外的词直接忽略
    }

    scored = [(cosine(query_vec, chunk["vec"]), chunk) for chunk in chunks]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return scored[:top_k]


# ---------- 第 6 步：拼成 prompt（增强） ----------
def build_prompt(question, hits):
    context = "\n\n".join(
        f"[{i + 1}] 来源：{chunk['source']}\n{chunk['text']}"
        for i, (score, chunk) in enumerate(hits)
    )
    return (
        "请只根据下面的资料回答问题。资料里没有的信息，就说「资料中没有」。\n\n"
        f"资料：\n{context}\n\n"
        f"问题：{question}"
    )


def main():
    top_k = int(sys.argv[1]) if len(sys.argv) > 1 else 3

    docs = load_docs()
    chunks = []
    for doc in docs:
        for text in split_chunks(doc["text"]):
            chunks.append({"source": doc["source"], "text": text, "tokens": tokenize(text)})

    idf = build_index(chunks)

    print(f"文档 {len(docs)} 篇，切出 {len(chunks)} 个块，top_k = {top_k}\n")

    questions = [
        "耳机进水了还能保修吗？",
        "新疆多久能到？",
        "金卡打几折？",
        "满多少包邮？",
        "发票怎么开？",
    ]

    for question in questions:
        print("=" * 50)
        print("问题：", question)
        hits = search(question, chunks, idf, top_k=top_k)
        for rank, (score, chunk) in enumerate(hits, 1):
            print(f"  第 {rank} 名  相似度 {score:.3f}  来自 {chunk['source']}")
            print(f"    {chunk['text'][:40]}...")

        print("\n----- 送给模型的 prompt（截断显示）-----")
        print(build_prompt(question, hits)[:300])
        print()


if __name__ == "__main__":
    main()
