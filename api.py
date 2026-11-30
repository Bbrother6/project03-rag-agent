"""FastAPI 服务：把 Agent 暴露成 HTTP 接口（API Key 鉴权 + 限流）

跑法：
    setx APP_API_KEYS "key1,key2"   # 可选，不配会自动生成一个临时 key
    setx RATE_LIMIT_PER_MIN "20"     # 可选，默认每 key 每分钟 20 次
    python api.py
    浏览器打开 http://127.0.0.1:8000/docs

接口：
    GET  /health   健康检查（公开，方便监控探活）
    POST /chat     需要请求头 X-API-Key，且受限流；支持多轮（传 session_id 续聊）
"""

import os
import secrets
import time
from collections import deque

import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from agent import MODEL_NAME, build_agent, search_knowledge


# ---------- 鉴权：启动时载入允许的 key ----------
def load_api_keys():
    raw = os.getenv("APP_API_KEYS", "")
    keys = {k.strip() for k in raw.split(",") if k.strip()}
    if not keys:
        # 没配置就临时生成一个，并在启动日志里打印。
        # 比「不配置就放行」安全：默认是关着的，不是开着的。
        generated = secrets.token_urlsafe(16)
        print(f"[鉴权] 未配置 APP_API_KEYS，本次启动临时 key：{generated}")
        keys = {generated}
    return keys


API_KEYS = load_api_keys()


def require_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")):
    """FastAPI 依赖注入：每个需要鉴权的接口挂上它就行。"""
    if not x_api_key or not any(secrets.compare_digest(x_api_key, k) for k in API_KEYS):
        # compare_digest 是恒定时间比较，避免通过响应时间猜 key
        raise HTTPException(
            status_code=401,
            detail="无效的 API Key",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    return x_api_key


app = FastAPI(title="客服知识库 Agent", version="0.4.0")

# ---------- 多轮会话：进程内的会话表 ----------
# 结构：{session_id: [HumanMessage, AIMessage, ToolMessage, ...]}
# 注意：内存表，进程重启就没了；多 worker 之间也不共享。生产要放 Redis。
_sessions: dict[str, list] = {}
MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "20"))


def trim_history(messages, limit=MAX_HISTORY_MESSAGES):
    """超长时从最早的消息开始丢，但不能从「工具结果」开始——否则模型对不上号。"""
    if len(messages) <= limit:
        return messages
    kept = list(messages[-limit:])
    while kept and type(kept[0]).__name__ != "HumanMessage":
        kept.pop(0)
    return kept or list(messages[-1:])

# ---------- 限流：每个 key 每分钟最多 N 次（滑动窗口） ----------
# 为什么用滑动窗口而不是固定窗口：
#   固定窗口在窗口边界会有「双倍突发」——第 59 秒打满，第 61 秒又能打满。
RATE_LIMIT = int(os.getenv("RATE_LIMIT_PER_MIN", "20"))
RATE_WINDOW = 60.0
_hits: dict[str, deque] = {}


def check_rate_limit(key: str) -> None:
    """在接口函数体里调用，而不是做成依赖。

    为什么：做成 Depends 时，限流会在请求体校验「之前」执行——
    结果是参数写错的请求（422）也消耗额度。
    放进函数体后，执行顺序变成「鉴权 → 校验 → 限流」，只有合法请求才计数。
    """
    now = time.time()
    bucket = _hits.setdefault(key, deque())

    # 滑出窗口的旧请求
    while bucket and now - bucket[0] > RATE_WINDOW:
        bucket.popleft()

    if len(bucket) >= RATE_LIMIT:
        retry = int(RATE_WINDOW - (now - bucket[0])) + 1
        raise HTTPException(
            status_code=429,
            detail=f"请求过于频繁，{retry} 秒后重试",
            headers={"Retry-After": str(retry)},
        )

    bucket.append(now)

# 启动时构建一次，所有请求复用同一个 Agent
OFFLINE = not bool(os.getenv("DEEPSEEK_API_KEY"))
_agent = None if OFFLINE else build_agent(offline=False)


class ChatRequest(BaseModel):
    question: str
    session_id: str | None = None   # 不传就自动开一个新会话


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    turn: int
    mode: str
    message_count: int
    tool_calls: list[str]


@app.get("/health")
def health():
    """健康检查：故意不鉴权，部署平台探活要用。"""
    return {"status": "ok", "mode": "offline" if OFFLINE else MODEL_NAME}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, _key: str = Depends(require_key)):
    check_rate_limit(_key)

    # 没带 session_id 就开新会话，并在响应里返回，客户端下次带上就能续聊
    sid = req.session_id or secrets.token_urlsafe(8)

    if OFFLINE:
        passages = search_knowledge.invoke({"query": req.question})
        return ChatResponse(
            answer=passages,
            session_id=sid,
            turn=1,
            mode="offline(仅检索)",
            message_count=0,
            tool_calls=[f"search_knowledge({req.question})"],
        )

    # 取历史 + 追加这一句，一起发给模型
    history = trim_history(list(_sessions.get(sid, [])))
    payload = history + [HumanMessage(content=req.question)]

    try:
        result = _agent.invoke({"messages": payload})
    except Exception as exc:
        name = type(exc).__name__
        text = f"{name} {exc}".lower()
        print(f"[上游错误] {name}: {exc}")

        # 注意：LangChain 会把 OpenAI 的异常再包一层，类名可能是
        # OpenAIInvalidRequestError / OpenAIBadRequestError，所以连消息一起匹配。
        if any(k in text for k in ("badrequest", "invalidrequest", "not found", "does not exist")):
            # 上游说「请求结构不对 / 模型名不存在」——通常是我们自己拼错了，
            # 责任在本服务 → 500（我的 bug），不是 502（上游的锅）。
            raise HTTPException(
                status_code=500,
                detail="服务端内部错误：上游拒绝了请求结构，请检查消息构造或模型名",
            )
        if "Authentication" in name or "PermissionDenied" in name:
            raise HTTPException(
                status_code=502,
                detail="上游模型认证失败，请检查服务端的 DEEPSEEK_API_KEY 是否有效",
            )
        if "RateLimit" in name:
            raise HTTPException(status_code=503, detail="上游模型限流，请稍后重试")
        raise HTTPException(status_code=502, detail=f"上游模型调用失败（{name}）")

    messages = result["messages"]
    # 把完整历史存回去（含工具调用和结果），下一轮才有上下文
    _sessions[sid] = trim_history(messages)

    tool_calls = []
    for m in messages:
        for tc in getattr(m, "tool_calls", None) or []:
            tool_calls.append(f"{tc['name']}({tc['args']})")

    turn = sum(1 for m in messages if type(m).__name__ == "HumanMessage")

    return ChatResponse(
        answer=messages[-1].content,
        session_id=sid,
        turn=turn,
        mode=MODEL_NAME,
        message_count=len(messages),
        tool_calls=tool_calls,
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
