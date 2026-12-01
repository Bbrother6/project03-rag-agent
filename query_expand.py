"""查询改写（multi-query）：让模型把一个问法扩成多个检索查询

为什么有用：
用户问「我买的东西坏了能退吗」，字面里没有「质量问题」「退换货」；
模型能把它扩成「商品质量问题退货」「退换货政策」等更容易命中的查询。

代价：
一次额外的模型调用（约 0.5 秒、几百 token）。
"""

import os

_llm = None

PROMPT = """把用户问题改写成 3 个不同的检索查询，用于在客服知识库里搜索。
要求：
1. 每个查询都尽量覆盖不同的说法（同义词、书面语、口语）
2. 不要解释，不要编号，每行一个
3. 只输出这 3 行

用户问题：{question}"""


def get_llm():
    global _llm
    if _llm is None:
        from langchain_openai import ChatOpenAI

        _llm = ChatOpenAI(
            model=os.getenv("MODEL_NAME", "deepseek-chat"),
            base_url=os.getenv("MODEL_BASE_URL", "https://api.deepseek.com"),
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            temperature=0.3,   # 稍微放开，让改写多样一些
            max_tokens=120,
        )
    return _llm


def expand(question: str, limit: int = 3) -> list[str]:
    """返回 [原问题, 变体1, 变体2, ...]。失败时退回只有原问题。"""
    try:
        resp = get_llm().invoke(PROMPT.format(question=question))
        lines = [ln.strip(" -·\t") for ln in str(resp.content).splitlines()]
        variants = [ln for ln in lines if ln]
        # 去重、去空、不要把原问题重复算一次
        seen = {question}
        out = [question]
        for v in variants:
            if v not in seen:
                seen.add(v)
                out.append(v)
            if len(out) > limit:
                break
        return out
    except Exception as exc:
        print(f"[query_expand] 改写失败，只用原问题：{type(exc).__name__}")
        return [question]
