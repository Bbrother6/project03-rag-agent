"""重排（rerank）：用 cross-encoder 给「问题-段落」逐对打分

和向量召回的区别：
- 双塔（embedding）：问题和文档分别编码，再算余弦 —— 快，但两者从未「见过面」
- 交叉编码（rerank）：把问题和文档拼在一起送进模型 —— 慢，但能看清两者关系

所以典型用法是「召回 20 条 → 精排取 3 条」，而不是直接用来检索全库。

模型：BAAI/bge-reranker-v2-m3-int8（约 570MB，多语言，中文效果好）
没有装 fastembed 或模型拉不下来时，`available()` 返回 False，检索自动跳过这一层。
"""

import os
from pathlib import Path

MODEL_NAME = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3-int8")

_model = None
_checked = False


def available() -> bool:
    global _checked
    if _model is not None:
        return True
    if _checked:
        return False
    _checked = True
    try:
        from fastembed.rerank.cross_encoder import TextCrossEncoder  # noqa: F401
    except ImportError:
        return False
    return True


def get_model():
    global _model
    if _model is None:
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        # 缓存放项目目录，避免被系统清理临时文件时删掉（会重新下载 600MB）
        cache_dir = Path(__file__).parent / ".cache"
        _model = TextCrossEncoder(MODEL_NAME, cache_dir=str(cache_dir))
    return _model


def rerank(query: str, chunks: list, top_k: int = 3) -> list:
    """返回 [(score, chunk), ...]，按相关度倒序。"""
    if not chunks:
        return []

    model = get_model()
    scores = list(model.rerank(query, [c["text"] for c in chunks]))
    pairs = list(zip(scores, chunks))
    pairs.sort(key=lambda pair: pair[0], reverse=True)
    return pairs[:top_k]
