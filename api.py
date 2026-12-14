"""FastAPI 服务：把 Agent 暴露成 HTTP 接口（鉴权 + 限流 + 多轮 + 流式）

跑法：
    setx APP_API_KEYS "key1,key2"   # 可选，不配会自动生成一个临时 key
    setx RATE_LIMIT_PER_MIN "20"     # 可选，默认每 key 每分钟 20 次
    python api.py
    浏览器打开 http://127.0.0.1:8000/docs

接口：
    GET  /health        健康检查（公开，方便监控探活）
    POST /chat          一次性返回完整回答；支持多轮（传 session_id 续聊）
    POST /chat/stream   流式返回（SSE），字一个个蹦
"""

import json
import os
import secrets
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

import settings  # noqa: F401  必须先加载 .env，再读环境变量
import embedding
import metrics
import rerank
import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from pydantic import BaseModel

WEB_DIR = Path(__file__).parent / "web"

from agent import (
    CURRENT_SESSION,
    MODEL_NAME,
    PENDING_ACTIONS,
    build_agent,
    execute_pending,
    rebuild_index,
    search_knowledge,
)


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
    # 「没带」和「带错了」分开报，否则调试时分不清是哪种
    if not x_api_key:
        raise HTTPException(
            status_code=401,
            detail="缺少 X-API-Key 请求头",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    if not any(secrets.compare_digest(x_api_key, k) for k in API_KEYS):
        # compare_digest 是恒定时间比较，避免通过响应时间猜 key
        raise HTTPException(
            status_code=401,
            detail="无效的 API Key",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    return x_api_key


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """服务启动时在后台预热模型（不阻塞启动）。

    注意：这里引用后面才定义的 _do_warmup —— 调用发生在启动时，
    那时模块已经加载完，所以没问题。
    """
    if os.getenv("WARMUP", "1") == "1":
        threading.Thread(target=_do_warmup, daemon=True, name="warmup").start()
    yield


app = FastAPI(title="客服知识库 Agent", version="0.5.0", lifespan=lifespan)

# ---------- 多轮会话：进程内的会话表 ----------
# 结构：{session_id: [HumanMessage, AIMessage, ToolMessage, ...]}
# 注意：内存表，进程重启就没了；多 worker 之间也不共享。生产要放 Redis。
_sessions: dict[str, list] = {}
MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "20"))

# 写操作冷却：同一会话两次确认之间至少隔这么多秒
WRITE_COOLDOWN = int(os.getenv("WRITE_COOLDOWN_SEC", "10"))
_last_write: dict[str, float] = {}


def trim_history(messages, limit=MAX_HISTORY_MESSAGES):
    """超长时从最早的消息开始丢，但不能从「工具结果」开始——否则模型对不上号。"""
    if len(messages) <= limit:
        return messages
    kept = list(messages[-limit:])
    while kept and type(kept[0]).__name__ != "HumanMessage":
        kept.pop(0)
    return kept or list(messages[-1:])


TOOL_RESULT_KEEP = int(os.getenv("TOOL_RESULT_KEEP", "120"))


def slim_history(messages, keep=TOOL_RESULT_KEEP):
    """把历史里的工具结果截断，降低每轮重发的 token。

    为什么需要：工具一次返回 3 段资料（几百字），而每轮都要把完整历史
    重发给模型。聊三轮 = 把三轮的资料反复发一遍。

    坑（我踩过）：第一版写的是「保留最后一条工具结果」，
    结果一条都没精简掉——因为历史是在「本轮检索之前」构建的，
    历史里最新那条工具结果其实是上一轮的，早就不需要原文了。
    所以这里对历史里所有工具结果一视同仁，全部截断。
    """
    out = []
    for m in messages:
        if type(m).__name__ == "ToolMessage":
            text = str(m.content)
            if len(text) > keep:
                m = ToolMessage(
                    content=text[:keep] + "…（历史检索结果已精简）",
                    tool_call_id=m.tool_call_id,
                )
        out.append(m)
    return out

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

# 预热状态：让 /health 能回答「模型加载好了没」
_warm = {"ready": False, "ms": None, "rerank": False, "error": None}


def _do_warmup():
    """两段式预热。

    第一段：语义模型（检索必需，约 1 秒）→ 就绪后服务就能正常回答。
    第二段：精排模型（约 4 秒）→ 后台补上，避免首个请求卡 3 秒。

    整个过程不阻塞启动：uvicorn 4.8 秒就能接请求，模型在后台慢慢暖。
    """
    t0 = time.perf_counter()
    try:
        embedding.embed(["预热"])
        _warm["ready"] = True
        _warm["ms"] = int((time.perf_counter() - t0) * 1000)
        print(f"[预热] 语义模型就绪，耗时 {_warm['ms']} ms")
    except Exception as exc:
        _warm["error"] = type(exc).__name__
        print(f"[预热] 语义模型失败：{type(exc).__name__}: {exc}")
        return

    if os.getenv("ENABLE_RERANK", "1") != "1":
        return
    try:
        t1 = time.perf_counter()
        rerank.get_model()
        _warm["rerank"] = True
        print(f"[预热] 精排模型就绪，额外耗时 {int((time.perf_counter() - t1) * 1000)} ms")
    except Exception as exc:
        print(f"[预热] 精排模型失败：{type(exc).__name__}: {exc}")


@app.middleware("http")
async def observe_rejections(request: Request, call_next):
    """把「被拒绝的请求」也记进统计。

    为什么需要它：401（鉴权失败）、429（限流）、422（参数错）都在
    进入接口函数体之前就返回了，函数体里的 metrics.record 根本执行不到。
    结果就是：有人暴力试 key，/stats 却显示一切正常。

    这里只记 status >= 400 的请求；成功的请求仍由接口自己记（带 token、工具调用等业务字段）。
    """
    t0 = time.perf_counter()
    response = await call_next(request)

    if response.status_code >= 400 and request.url.path not in ("/stats", "/health"):
        metrics.record(
            path=request.url.path,
            status=response.status_code,
            latency_ms=int((time.perf_counter() - t0) * 1000),
            note="rejected",
        )
    return response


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
    pending: dict | None = None   # 有待用户确认的写操作时返回
    tokens_in: int = 0            # 本轮输入 token
    tokens_out: int = 0           # 本轮输出 token


class ConfirmRequest(BaseModel):
    session_id: str
    confirm: bool = True


@app.get("/")
def index():
    """极简聊天页：直接用浏览器打开就能看到流式效果。"""
    return FileResponse(WEB_DIR / "index.html", media_type="text/html")


@app.get("/health")
def health():
    """健康检查：故意不鉴权，部署平台探活要用。

    `warm` 表示模型加载好了没：false 时服务能响应，但首个检索会慢。
    """
    return {
        "status": "ok",
        "mode": "offline" if OFFLINE else MODEL_NAME,
        "warm": _warm["ready"],
        "warmup_ms": _warm["ms"],
        "rerank_warm": _warm["rerank"],
    }


@app.get("/stats")
def stats():
    """运行指标：请求数、错误率、平均延迟、token 消耗。

    不鉴权，方便本机排查；生产环境建议只在内网暴露。
    """
    return metrics.snapshot()


@app.post("/admin/reindex")
def admin_reindex(_key: str = Depends(require_key)):
    """重建知识库索引，不用重启服务。

    改完 docs/ 下的文档后调它，下一次提问就能检索到新内容。
    返回里带「这次变了哪些文件」，方便确认更新有没有生效。
    """
    t0 = time.perf_counter()
    state = rebuild_index()
    ms = int((time.perf_counter() - t0) * 1000)
    metrics.record(path="/admin/reindex", status=200, latency_ms=ms, note="reindex")
    return {"status": "ok", "elapsed_ms": ms, **state}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, _key: str = Depends(require_key)):
    check_rate_limit(_key)
    t_start = time.perf_counter()

    # 没带 session_id 就开新会话，并在响应里返回，客户端下次带上就能续聊
    sid = req.session_id or secrets.token_urlsafe(8)

    # 本轮开始前会话里是否已有待确认动作（用于判断「本轮是否新产生」）
    pending_before = PENDING_ACTIONS.get(sid)

    if OFFLINE:
        passages = search_knowledge.invoke({"query": req.question})
        metrics.record(
            path="/chat", status=200, session_id=sid,
            latency_ms=int((time.perf_counter() - t_start) * 1000),
            question_len=len(req.question), note="offline",
        )
        return ChatResponse(
            answer=passages,
            session_id=sid,
            turn=1,
            mode="offline(仅检索)",
            message_count=0,
            tool_calls=[f"search_knowledge({req.question})"],
        )

    history = slim_history(trim_history(list(_sessions.get(sid, []))))
    payload = history + [HumanMessage(content=req.question)]

    # 让写操作工具知道当前是哪个会话（工具拿不到请求对象）
    token = CURRENT_SESSION.set(sid)

    try:
        result = _agent.invoke({"messages": payload})
    except Exception as exc:
        name = type(exc).__name__
        text = f"{name} {exc}".lower()
        print(f"[上游错误] {name}: {exc}")
        # 不再在这里记 metrics：下面的 raise 会变成 4xx/5xx 响应，
        # 由 observe_rejections 中间件统一记录，避免同一次请求记两遍。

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
    finally:
        CURRENT_SESSION.reset(token)

    messages = result["messages"]
    # 把完整历史存回去（含工具调用和结果），下一轮才有上下文
    _sessions[sid] = trim_history(messages)

    tool_calls = []
    for m in messages:
        for tc in getattr(m, "tool_calls", None) or []:
            tool_calls.append(f"{tc['name']}({tc['args']})")

    turn = sum(1 for m in messages if type(m).__name__ == "HumanMessage")

    answer = str(messages[-1].content)
    # 只统计本轮新增的消息。messages 里含有历史，历史里每条 AIMessage 都带
    # usage_metadata，全部求和会把前几轮的 token 重复累加（实测第 2 轮就从
    # 1984 虚报成 3576）。
    tin, tout = metrics.usage_from_messages(messages[len(payload):])
    metrics.record(
        path="/chat", status=200, session_id=sid,
        latency_ms=int((time.perf_counter() - t_start) * 1000),
        question_len=len(req.question),
        tokens_in=tin, tokens_out=tout,
        tool_calls=len(tool_calls),
        refused=("没有找到" in answer or "不知道" in answer),
    )

    pending_now = PENDING_ACTIONS.get(sid)
    return ChatResponse(
        answer=answer,
        session_id=sid,
        # 只有本轮新产生的待确认动作才返回（不然每轮都会再渲染一个确认框）
        pending=pending_now if pending_now is not pending_before else None,
        turn=turn,
        mode=MODEL_NAME,
        message_count=len(messages),
        tool_calls=tool_calls,
        tokens_in=tin,
        tokens_out=tout,
    )


def sse(payload: dict) -> str:
    """SSE 协议：每条消息以 'data: ' 开头，用两个换行结束。"""
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest, _key: str = Depends(require_key)):
    """流式问答：模型每生成一小段，就立刻推给客户端。

    事件类型：
        start  {session_id}
        token  {content}      正文片段，客户端拼接显示
        done   {session_id, turn, message_count, tool_calls}
        error  {message}
    """
    check_rate_limit(_key)
    t_start = time.perf_counter()
    sid = req.session_id or secrets.token_urlsafe(8)

    # 本轮开始前是否已有待确认动作
    pending_before = PENDING_ACTIONS.get(sid)

    if OFFLINE:
        async def gen_offline():
            passages = search_knowledge.invoke({"query": req.question})
            yield sse({"type": "start", "session_id": sid})
            yield sse({"type": "token", "content": passages})
            yield sse({"type": "done", "session_id": sid, "turn": 1,
                       "message_count": 0, "tool_calls": []})

        return StreamingResponse(gen_offline(), media_type="text/event-stream")
    history = slim_history(trim_history(list(_sessions.get(sid, []))))
    payload = history + [HumanMessage(content=req.question)]

    async def gen():
        yield sse({"type": "start", "session_id": sid})
        final_state = None
        token = CURRENT_SESSION.set(sid)

        # 只推「这一轮新产生的」工具结果。
        # 历史里已经有的 ToolMessage 不能再推一遍，否则前端会看到上一轮的工具卡片。
        tool_seen = sum(1 for m in payload if type(m).__name__ == "ToolMessage")

        try:
            # 两种模式一起用：
            #   messages —— 逐 token 流出，用来推给前端
            #   values   —— 每步的完整状态，最后一份就是带工具消息的完整历史
            async for mode, data in _agent.astream(
                {"messages": payload}, stream_mode=["messages", "values"]
            ):
                if mode == "messages":
                    chunk, _meta = data
                    # 只转发模型正文；工具结果也会走这个通道，要过滤掉
                    if isinstance(chunk, AIMessageChunk) and chunk.content:
                        yield sse({"type": "token", "content": chunk.content})
                else:
                    final_state = data
                    msgs = data.get("messages", [])
                    tools = [m for m in msgs if type(m).__name__ == "ToolMessage"]
                    # 工具一执行完就推一条事件，前端能实时显示「正在查什么」
                    while tool_seen < len(tools):
                        t = tools[tool_seen]
                        tool_seen += 1
                        yield sse({
                            "type": "tool",
                            "content": str(t.content).replace("\n", " ")[:90],
                        })
        except Exception as exc:
            name = type(exc).__name__
            print(f"[上游错误] 流式 {name}: {exc}")
            metrics.record(
                path="/chat/stream", status=502, session_id=sid,
                latency_ms=int((time.perf_counter() - t_start) * 1000),
                question_len=len(req.question), note=name,
            )
            yield sse({"type": "error", "message": f"上游调用失败（{name}）"})
            return
        finally:
            CURRENT_SESSION.reset(token)

        if final_state is None:
            yield sse({"type": "error", "message": "没有拿到模型输出"})
            return

        messages = final_state["messages"]
        _sessions[sid] = trim_history(messages)

        tool_calls = []
        for m in messages:
            for tc in getattr(m, "tool_calls", None) or []:
                tool_calls.append(f"{tc['name']}({tc['args']})")

        turn = sum(1 for m in messages if type(m).__name__ == "HumanMessage")

        answer = str(messages[-1].content)
        # 同样只算本轮新增（否则历史里的 usage 会被重复累加）
        tin, tout = metrics.usage_from_messages(messages[len(payload):])
        metrics.record(
            path="/chat/stream", status=200, session_id=sid,
            latency_ms=int((time.perf_counter() - t_start) * 1000),
            question_len=len(req.question),
            tokens_in=tin, tokens_out=tout,
            tool_calls=len(tool_calls),
            refused=("没有找到" in answer or "不知道" in answer),
        )

        pending_now = PENDING_ACTIONS.get(sid)
        yield sse({
            "type": "done",
            "session_id": sid,
            "turn": turn,
            "message_count": len(messages),
            "tool_calls": tool_calls,
            # 只有本轮新产生的才返回，否则前端每轮都会多渲染一个确认框
            "pending": pending_now if pending_now is not pending_before else None,
            "tokens_in": tin,
            "tokens_out": tout,
        })

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",   # 让 nginx 不缓冲，否则流式会变成一次性
        },
    )


@app.get("/pending/{session_id}")
def get_pending(session_id: str, _key: str = Depends(require_key)):
    """查询这个会话有没有等待确认的写操作。"""
    return {"session_id": session_id, "pending": PENDING_ACTIONS.get(session_id)}


@app.post("/confirm")
def confirm(req: ConfirmRequest, _key: str = Depends(require_key)):
    """确认或取消待执行的写操作。

    为什么要有这一步：写操作不可逆，必须让人看一眼再执行。
    模型只能「提议」，执行权在用户手里。
    """
    check_rate_limit(_key)

    if req.confirm:
        # 同一会话的连续写操作加冷却。
        # 就算模型被注入、疯狂提议工单，也刷不快——爆炸半径是有限的。
        now = time.time()
        last = _last_write.get(req.session_id, 0.0)
        if now - last < WRITE_COOLDOWN:
            wait = int(WRITE_COOLDOWN - (now - last)) + 1
            raise HTTPException(
                status_code=429,
                detail=f"写操作过于频繁，{wait} 秒后再试",
                headers={"Retry-After": str(wait)},
            )

    if not req.confirm:
        dropped = PENDING_ACTIONS.pop(req.session_id, None)
        # 让会话历史知道「这次提议被撤回了」，否则模型下一轮还以为待确认
        _sessions.setdefault(req.session_id, []).append(
            AIMessage(content="用户取消了这次工单提交，未做任何改动。")
        )
        return {"status": "cancelled", "dropped": dropped}

    record = execute_pending(req.session_id)
    if not record:
        raise HTTPException(status_code=404, detail="没有待确认的操作")

    _last_write[req.session_id] = time.time()

    # 关键：把「已提交」写回会话历史。
    # 不写的话，历史里还留着「待确认」的工具结果，
    # 下一轮模型会继续说「仍是待确认状态」——自相矛盾。
    # 措辞要明确否掉旧状态，否则模型更相信工具返回的那句「尚未提交」。
    _sessions.setdefault(req.session_id, []).append(
        AIMessage(
            content=(
                f"【系统通知】用户已确认，工单 {record['ticket_id']} 已正式提交成功。"
                "此前那条「待确认 / 尚未提交」的状态已失效，不要再让用户确认。"
            )
        )
    )
    return {"status": "created", "ticket": record}


# ============================================================
# LangGraph 版（与上面的手写链路并存，用于对比和演示）
# 差别：中断与恢复由框架的 checkpointer 负责，不靠 PENDING_ACTIONS 字典
# ============================================================
class GraphChatRequest(BaseModel):
    question: str
    thread_id: str | None = None


@app.post("/graph/chat")
def graph_chat(req: GraphChatRequest, _key: str = Depends(require_key)):
    """LangGraph 版问答。如果触发写操作，会停在执行前，返回 pending。"""
    import graph_agent

    check_rate_limit(_key)
    tid = req.thread_id or secrets.token_urlsafe(8)
    t0 = time.perf_counter()

    n0 = graph_agent.message_count(tid)
    graph_agent.start(req.question, tid)
    pending = graph_agent.pending_action(tid)
    tin, tout = graph_agent.usage_since(tid, n0)

    metrics.record(path="/graph/chat", status=200, session_id=tid,
                   latency_ms=int((time.perf_counter() - t0) * 1000),
                   question_len=len(req.question),
                   tokens_in=tin, tokens_out=tout)

    return {
        "thread_id": tid,
        "answer": graph_agent.last_answer(tid),
        "pending": pending,
        "stopped_at": list(graph_agent.graph.get_state(graph_agent.cfg(tid)).next),
        "tokens_in": tin,
        "tokens_out": tout,
    }


@app.post("/graph/confirm")
def graph_confirm(req: ConfirmRequest, _key: str = Depends(require_key)):
    """从断点继续执行写操作。"""
    import graph_agent

    check_rate_limit(_key)
    if not graph_agent.pending_action(req.session_id):
        raise HTTPException(status_code=404, detail="没有待确认的操作")

    n0 = graph_agent.message_count(req.session_id)
    graph_agent.confirm(req.session_id)
    tin, tout = graph_agent.usage_since(req.session_id, n0)
    metrics.record(path="/graph/confirm", status=200, session_id=req.session_id,
                   latency_ms=0, tokens_in=tin, tokens_out=tout)
    return {
        "status": "created",
        "answer": graph_agent.last_answer(req.session_id),
        "stopped_at": list(graph_agent.graph.get_state(graph_agent.cfg(req.session_id)).next),
        "tokens_in": tin,
        "tokens_out": tout,
    }


@app.get("/graph/pending/{thread_id}")
def graph_pending(thread_id: str, _key: str = Depends(require_key)):
    """查这个 thread 有没有停在待确认状态。"""
    import graph_agent

    return {"thread_id": thread_id, "pending": graph_agent.pending_action(thread_id)}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
