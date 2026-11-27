"""RAG 检索评测

跑法：python eval/run_eval.py

指标：
- top1 命中率：第 1 名结果就包含正确答案
- top3 命中率：前 3 名里包含正确答案
- 拒答准确率：知识库外的提问，最高分低于阈值
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from kb import build_index, load_docs, search, split_chunks, tokenize  # noqa: E402

TOP_K = 3
THRESHOLD = 0.25


def build_chunks():
    chunks = []
    for doc in load_docs():
        for text in split_chunks(doc["text"]):
            chunks.append({"source": doc["source"], "text": text, "tokens": tokenize(text)})
    return chunks


def main():
    chunks = build_chunks()
    idf = build_index(chunks)

    with open(Path(__file__).parent / "questions.json", encoding="utf-8") as f:
        cases = json.load(f)

    hit1 = hit3 = refused = 0
    in_scope = [c for c in cases if c["source"]]
    out_scope = [c for c in cases if not c["source"]]

    print(f"{'ID':>3} {'问题':<24} {'top1':>5} {'top3':>5}  第一名来源 / 分数")
    print("-" * 92)

    for case in cases:
        hits = search(case["question"], chunks, idf, top_k=TOP_K)
        top_score, top_chunk = hits[0]

        if case["source"] is None:
            ok = top_score < THRESHOLD
            refused += ok
            print(f"{case['id']:>3} {case['question'][:22]:<24} {'—':>5} {'—':>5}  "
                  f"{'✓ 正确拒答' if ok else '✗ 误答'} ({top_score:.2f})")
            continue

        def has_answer(chunk_list):
            return any(case["must_contain"] in c["text"] for _, c in chunk_list)

        a1 = has_answer(hits[:1])
        a3 = has_answer(hits[:3])
        hit1 += a1
        hit3 += a3
        print(f"{case['id']:>3} {case['question'][:22]:<24} "
              f"{'✓' if a1 else '✗':>5} {'✓' if a3 else '✗':>5}  "
              f"{top_chunk['source']} ({top_score:.2f})")

    n = len(in_scope)
    print("-" * 92)
    print(f"检索引擎：TF-IDF    文档：{len(load_docs())} 篇    切块：{len(chunks)} 个")
    print(f"top1 命中率    : {hit1}/{n}  = {hit1 / n:.0%}")
    print(f"top3 命中率    : {hit3}/{n}  = {hit3 / n:.0%}")
    print(f"拒答准确率     : {refused}/{len(out_scope)} = "
          f"{refused / len(out_scope):.0%}" if out_scope else "")


if __name__ == "__main__":
    main()
