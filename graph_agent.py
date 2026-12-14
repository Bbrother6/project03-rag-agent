"""LangGraph 版的 Agent 循环（与 agent.py 并存，用独立接口调用）

为什么单独一个文件而不是直接替换 agent.py：
现有链路已经跑通并有测试覆盖。新实现先并存，验证稳定后再考虑替换——
这叫「可回退的重构」。直接改主干，出问题就得回滚整个提交。

和 agent.py 的关键差别：
- agent.py：手写循环 + PENDING_ACTIONS 字典自己管待确认
- 这里：StateGraph + checkpointer，中断和恢复由框架负责

只读工具（search_knowledge / calculator）直接执行；
写工具（create_ticket）会停在 write 节点前，等人工确认。
"""

import os
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

import settings  # noqa: F401
from agent import SYSTEM_PROMPT, calculator, create_ticket, search_knowledge

WRITE_TOOLS = {"create_ticket"}
TOOLS = [search_knowledge, calculator, create_ticket]
TOOL_MAP = {t.name: t for t in TOOLS}


class State(TypedDict):
    messages: Annotated[list, add_messages]


def _model():
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=os.getenv("MODEL_NAME", "deepseek-chat"),
        base_url=os.getenv("MODEL_BASE_URL", "https://api.deepseek.com"),
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        temperature=0,
    ).bind_tools(TOOLS)


# ---------- 节点 ----------
def call_model(state: State):
    """调模型。系统提示放在最前面（不进 State，避免被截断）。"""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}] + state["messages"]
    return {"messages": [_model().invoke(msgs)]}


def _run_tool_calls(state: State):
    last = state["messages"][-1]
    outs = []
    for tc in state["messages"][-1].tool_calls:
        tool = TOOL_MAP.get(tc["name"])
        try:
            result = tool.invoke(tc["args"]) if tool else f"没有这个工具：{tc['name']}"
        except Exception as exc:
            result = f"工具执行失败：{type(exc).__name__}"
        outs.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))
    return {"messages": outs}


def run_read_tools(state: State):
    """只读工具：直接执行。"""
    return _run_tool_calls(state)


def run_write_tools(state: State):
    """写工具：只有人工确认后才会走到这里。"""
    outs = []
    for tc in state["messages"][-1].tool_calls:
        if tc["name"] in WRITE_TOOLS:
            record = _write_ticket(tc)
            # 措辞必须明确「已生效」，否则模型看到工具描述里写着「只登记待确认」，
            # 会继续说「请回复确认」——自相矛盾
            content = (
                f"工单已正式提交并生效，工单号 {record['ticket_id']}。"
                "用户已经确认过了，不要再让用户确认。"
            )
        else:
            tool = TOOL_MAP.get(tc["name"])
            content = str(tool.invoke(tc["args"])) if tool else "没有这个工具"
        outs.append(ToolMessage(content=content, tool_call_id=tc["id"]))
    return {"messages": outs}


def _write_ticket(tc):
    """真正写盘。LangGraph 版不需要会话字典中转，参数直接从 tool_call 里拿。"""
    import json
    import time

    from agent import DATA_DIR

    DATA_DIR.mkdir(exist_ok=True)
    record = {
        "ticket_id": f"T{int(time.time() * 1000) % 10_000_000}",
        "summary": str(tc["args"].get("summary", ""))[:200],
        "order_id": str(tc["args"].get("order_id", ""))[:32],
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with (DATA_DIR / "tickets.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


# ---------- 路由 ----------
def route(state: State) -> str:
    last = state["messages"][-1]
    calls = getattr(last, "tool_calls", None)
    if not calls:
        return "end"
    return "write" if any(c["name"] in WRITE_TOOLS for c in calls) else "read"


# ---------- 组装 ----------
builder = StateGraph(State)
builder.add_node("model", call_model)
builder.add_node("read", run_read_tools)
builder.add_node("write", run_write_tools)

builder.add_edge(START, "model")
builder.add_conditional_edges("model", route, {"read": "read", "write": "write", "end": END})
builder.add_edge("read", "model")
builder.add_edge("write", "model")

graph = builder.compile(
    checkpointer=MemorySaver(),
    interrupt_before=["write"],     # ★ 执行写操作前停下，等人确认
)


def cfg(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def start(question: str, thread_id: str):
    """跑一轮。如果模型要写操作，会停在 write 之前。"""
    return graph.invoke(
        {"messages": [HumanMessage(content=question)]},
        cfg(thread_id),
    )


def pending_action(thread_id: str):
    """查当前线程有没有「已停住、等人确认」的写操作。"""
    snap = graph.get_state(cfg(thread_id))
    if not snap.next:
        return None
    last = snap.values["messages"][-1]
    for tc in getattr(last, "tool_calls", None) or []:
        if tc["name"] in WRITE_TOOLS:
            return {"type": tc["name"], "args": tc["args"]}
    return None


def confirm(thread_id: str):
    """从断点继续（None = 不给新输入）。"""
    graph.invoke(None, cfg(thread_id))
    return graph.get_state(cfg(thread_id))


def last_answer(thread_id: str) -> str:
    msgs = graph.get_state(cfg(thread_id)).values["messages"]
    for m in reversed(msgs):
        if isinstance(m, AIMessage) and m.content:
            return str(m.content)
    return ""


def message_count(thread_id: str) -> int:
    """当前线程有多少条消息（用来算本轮新增了多少）。"""
    snap = graph.get_state(cfg(thread_id))
    if not snap.values:
        return 0
    return len(snap.values.get("messages", []))


def usage_since(thread_id: str, n0: int):
    """第 n0 条之后新增消息的 token 用量。

    和手写版一样，只统计本轮——整段历史里每条 AIMessage 都带 usage，
    全加起来会重复累加。
    """
    snap = graph.get_state(cfg(thread_id))
    if not snap.values:
        return 0, 0
    msgs = snap.values.get("messages", [])[n0:]
    tin = tout = 0
    for m in msgs:
        u = getattr(m, "usage_metadata", None) or {}
        tin += int(u.get("input_tokens", 0) or 0)
        tout += int(u.get("output_tokens", 0) or 0)
    return tin, tout
