"""可观测性：请求日志 + 运行指标

两个东西：
1. `logs/requests.jsonl` —— 每次请求一行，出问题能回溯
2. `STATS` —— 进程内累计计数，供 /stats 查看

为什么用 jsonl：
一行一条记录，追加写不用读全文，用 `tail` 就能看最近的；
也可以用 pandas / jq 直接分析。
"""

import json
import threading
import time
from pathlib import Path

LOG_DIR = Path(__file__).parent / "logs"
LOG_FILE = LOG_DIR / "requests.jsonl"

_lock = threading.Lock()

STATS = {
    "requests": 0,
    "errors": 0,
    "tokens_in": 0,
    "tokens_out": 0,
    "latency_ms_sum": 0,
    "tool_calls": 0,
    "refusals": 0,
    "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
}


def record(
    *,
    path: str,
    status: int,
    latency_ms: int,
    session_id: str = "",
    question_len: int = 0,
    tokens_in: int = 0,
    tokens_out: int = 0,
    tool_calls: int = 0,
    refused: bool = False,
    note: str = "",
):
    """记一笔请求。既写文件，也更新内存计数。"""
    row = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "path": path,
        "status": status,
        "latency_ms": latency_ms,
        "session": session_id,
        "q_len": question_len,
        "tok_in": tokens_in,
        "tok_out": tokens_out,
        "tools": tool_calls,
        "refused": refused,
    }
    if note:
        row["note"] = note

    with _lock:
        STATS["requests"] += 1
        STATS["latency_ms_sum"] += latency_ms
        STATS["tokens_in"] += tokens_in
        STATS["tokens_out"] += tokens_out
        STATS["tool_calls"] += tool_calls
        if refused:
            STATS["refusals"] += 1
        if status >= 400:
            STATS["errors"] += 1

        LOG_DIR.mkdir(exist_ok=True)
        with LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def usage_from_messages(messages) -> tuple[int, int]:
    """从 LangChain 的消息里累加 token 用量。

    每轮模型调用的 AIMessage 上带 usage_metadata（如果厂商返回了）。
    """
    tin = tout = 0
    for m in messages:
        usage = getattr(m, "usage_metadata", None) or {}
        tin += int(usage.get("input_tokens", 0) or 0)
        tout += int(usage.get("output_tokens", 0) or 0)
    return tin, tout


def snapshot() -> dict:
    """给 /stats 用的聚合结果。"""
    n = STATS["requests"] or 1
    return {
        **STATS,
        "avg_latency_ms": round(STATS["latency_ms_sum"] / n, 1),
        "error_rate": round(STATS["errors"] / n, 3),
    }
