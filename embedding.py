"""Embedding 向量化（本地模型，不需要 API key）

模型：BAAI/bge-small-zh-v1.5（中文语义，512 维，约 90MB）
首次运行会自动下载，之后走本地缓存。

如果没装 fastembed，`available()` 返回 False，检索会自动退回 TF-IDF。
"""

import math
import os
from pathlib import Path

MODEL_NAME = "BAAI/bge-small-zh-v1.5"

# 模型缓存放到项目目录下，不要放系统 %TEMP%
# 原因：Windows 清理临时文件会把几百 MB 的模型删掉，下次启动又要重新下载
CACHE_DIR = Path(__file__).parent / ".cache"

_model = None
_checked = False


def available():
    """有没有可用的 embedding 能力。"""
    global _model, _checked
    if _model is not None:
        return True
    if _checked:
        return False
    _checked = True
    try:
        from fastembed import TextEmbedding  # noqa: F401
    except ImportError:
        return False
    return True


def get_model():
    global _model
    if _model is None:
        # 国内直连 huggingface 常失败，走镜像
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        from fastembed import TextEmbedding

        _model = TextEmbedding(MODEL_NAME, cache_dir=str(CACHE_DIR))
    return _model


def embed(texts):
    """文本列表 → 向量列表。"""
    return [list(map(float, v)) for v in get_model().embed(list(texts))]


def cos_vec(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na and nb else 0.0


def attach(chunks):
    """给每个 chunk 算好向量，挂在 chunk["emb"] 上。只算一次。"""
    todo = [c for c in chunks if "emb" not in c]
    if not todo:
        return chunks
    vectors = embed([c["text"] for c in todo])
    for chunk, vec in zip(todo, vectors):
        chunk["emb"] = vec
    return chunks
