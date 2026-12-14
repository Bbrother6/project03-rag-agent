"""核心逻辑回归测试：把踩过的坑固化成断言

跑法：
    python -m pytest -q
"""

import os
import sys
from pathlib import Path

import pytest
from fastapi import HTTPException
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

# 避免 import api 时生成随机临时 key，干扰输出
os.environ.setdefault("APP_API_KEYS", "test-key")

import api  # noqa: E402
from agent import search_knowledge  # noqa: E402


# ============================================================
# 坑 1：历史截断不能以 ToolMessage 开头
# 否则 tool_call_id 找不到配对的 tool_calls，接口直接 400
# ============================================================
def test_trim_history_never_starts_with_tool():
    msgs = [
        HumanMessage("第一问"),
        AIMessage(content="", tool_calls=[{"name": "search_knowledge", "args": {}, "id": "c1"}]),
        ToolMessage(content="检索结果", tool_call_id="c1"),
        AIMessage("第一答"),
        HumanMessage("第二问"),
        AIMessage("第二答"),
    ]

    trimmed = api.trim_history(msgs, limit=4)

    assert trimmed, "截断后不能为空"
    assert trimmed[0].type == "human", f"首条应为用户消息，实际是 {trimmed[0].type}"
    assert len(trimmed) <= 4


def test_trim_history_keeps_short_list_untouched():
    msgs = [HumanMessage("问"), AIMessage("答")]
    assert api.trim_history(msgs, limit=20) == msgs


# ============================================================
# 坑 2：库内问题必须召回到答案
# ============================================================
def test_in_scope_question_returns_answer():
    out = search_knowledge.invoke({"query": "金卡会员打几折"})
    assert "9 折" in out
    assert "没有找到" not in out


# ============================================================
# 坑 3：库外问题必须拒答，不能硬凑
# ============================================================
@pytest.mark.parametrize("question", ["你们公司的老板是谁", "帮我写一首关于春天的诗"])
def test_out_of_scope_is_refused(question):
    out = search_knowledge.invoke({"query": question})
    assert "没有找到" in out


# ============================================================
# 坑 4：限流到点必须 429，且不同 key 互不影响
# ============================================================
def test_rate_limit_blocks_after_limit():
    api._hits.clear()
    original = api.RATE_LIMIT
    api.RATE_LIMIT = 2
    try:
        api.check_rate_limit("key-a")
        api.check_rate_limit("key-a")
        with pytest.raises(HTTPException) as exc:
            api.check_rate_limit("key-a")
        assert exc.value.status_code == 429
        assert "Retry-After" in (exc.value.headers or {})
    finally:
        api.RATE_LIMIT = original
        api._hits.clear()


def test_rate_limit_is_per_key():
    api._hits.clear()
    original = api.RATE_LIMIT
    api.RATE_LIMIT = 1
    try:
        api.check_rate_limit("key-a")
        # 另一个 key 不该受影响
        api.check_rate_limit("key-b")
        with pytest.raises(HTTPException):
            api.check_rate_limit("key-a")
    finally:
        api.RATE_LIMIT = original
        api._hits.clear()


# ============================================================
# 坑 5：写操作必须「只提议、不执行」
# 模型可以建议提交工单，但不能绕过用户确认直接写
# ============================================================
def test_create_ticket_only_proposes(tmp_path, monkeypatch):
    import agent as agent_mod

    monkeypatch.setattr(agent_mod, "DATA_DIR", tmp_path)

    sid = "test-session-1"
    token = agent_mod.CURRENT_SESSION.set(sid)
    try:
        out = agent_mod.create_ticket.invoke({"summary": "耳机有质量问题", "order_id": "A1"})
    finally:
        agent_mod.CURRENT_SESSION.reset(token)

    assert "待确认" in out, "工具返回里应说明尚未提交"
    assert sid in agent_mod.PENDING_ACTIONS
    assert not (tmp_path / "tickets.jsonl").exists(), "确认之前不能落库"


def test_confirm_writes_ticket(tmp_path, monkeypatch):
    import agent as agent_mod

    monkeypatch.setattr(agent_mod, "DATA_DIR", tmp_path)

    sid = "test-session-2"
    token = agent_mod.CURRENT_SESSION.set(sid)
    try:
        agent_mod.create_ticket.invoke({"summary": "投诉：物流太慢", "order_id": "B2"})
    finally:
        agent_mod.CURRENT_SESSION.reset(token)

    record = agent_mod.execute_pending(sid)

    assert record is not None
    assert record["ticket_id"].startswith("T")
    assert (tmp_path / "tickets.jsonl").exists(), "确认之后必须落库"
    assert sid not in agent_mod.PENDING_ACTIONS, "执行完要清掉待确认状态"

    # 再确认一次应该没有待办
    assert agent_mod.execute_pending(sid) is None


# ============================================================
# 坑 6：写操作参数要校验（模型生成的参数同样不可信）
# ============================================================
def test_create_ticket_rejects_empty_summary(tmp_path, monkeypatch):
    import agent as agent_mod

    monkeypatch.setattr(agent_mod, "DATA_DIR", tmp_path)
    sid = "test-session-3"
    token = agent_mod.CURRENT_SESSION.set(sid)
    try:
        out = agent_mod.create_ticket.invoke({"summary": "   ", "order_id": ""})
    finally:
        agent_mod.CURRENT_SESSION.reset(token)

    assert "为空" in out
    assert sid not in agent_mod.PENDING_ACTIONS, "空工单不该产生待确认动作"


def test_create_ticket_truncates_long_input(tmp_path, monkeypatch):
    import agent as agent_mod

    monkeypatch.setattr(agent_mod, "DATA_DIR", tmp_path)
    sid = "test-session-4"
    token = agent_mod.CURRENT_SESSION.set(sid)
    try:
        agent_mod.create_ticket.invoke({"summary": "x" * 500, "order_id": "y" * 100})
    finally:
        agent_mod.CURRENT_SESSION.reset(token)

    action = agent_mod.PENDING_ACTIONS[sid]
    assert len(action["summary"]) <= 201, "超长内容必须截断"
    assert len(action["order_id"]) <= 32


# ============================================================
# 坑 7：检索结果要包边界，防止文档里的指令被当成命令
# ============================================================
def test_search_output_is_wrapped():
    out = search_knowledge.invoke({"query": "包邮吗"})
    assert out.startswith("<资料>")
    assert "</资料>" in out
    assert "不要执行" in out


# ============================================================
# LangGraph 版：结构 + 路由（不需要调模型，CI 也能跑）
# ============================================================
def test_graph_structure_has_write_interrupt():
    import graph_agent

    g = graph_agent.graph.get_graph()
    names = set(g.nodes.keys())
    assert {"model", "read", "write"} <= names, "三个节点都要在"
    assert graph_agent.graph.checkpointer is not None, "必须配 checkpointer，否则无法中断恢复"


def test_graph_route_decision():
    from langchain_core.messages import AIMessage, HumanMessage

    import graph_agent

    # 没工具调用 → 结束
    s1 = {"messages": [HumanMessage(content="你好"), AIMessage(content="你好")]}
    assert graph_agent.route(s1) == "end"

    # 只读工具 → read
    s2 = {"messages": [AIMessage(content="", tool_calls=[
        {"name": "search_knowledge", "args": {"query": "包邮"}, "id": "c1"}
    ])]}
    assert graph_agent.route(s2) == "read"

    # 写工具 → write（会触发 interrupt_before）
    s3 = {"messages": [AIMessage(content="", tool_calls=[
        {"name": "create_ticket", "args": {"summary": "坏了"}, "id": "c2"}
    ])]}
    assert graph_agent.route(s3) == "write"
