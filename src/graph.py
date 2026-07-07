"""
graph.py — LangGraph 图组装（v2.0：HITL）
========================================
6 个节点 + 真 interrupt() + SqliteSaver 持久化。

图结构：

    START
      │
      ▼
  [parser]              Node 1: 文档解析（纯规则）
      │
      ├──────────────┐
      ▼              ▼
  [clause_extractor] [policy_matcher]   Node 2 ∥ Node 3 (并行)
      │              │
      └──────┬───────┘
             ▼
        [risk_scorer]   Node 4: 风险评分（纯计算）
             │
             ▼
      [report_generator] Node 5: 报告生成（LLM）
             │
        ┌────┴────┐
        │ needs_approval?
        │         │
     HIGH/CRITICAL  LOW/MEDIUM
        │         │
        ▼         ▼
  [human_approval]  END
    (interrupt)
        │
        ▼
       END

v2.0 关键变更：
  - MemorySaver → SqliteSaver（持久化断点）
  - Mock 审批 → 真 interrupt() + Command(resume)
  - 面试可答：HITL / Checkpoint / 审批审计三件套
"""

import sqlite3
from pathlib import Path
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from .state import ContractReviewState
from .nodes import (
    parse_document,
    extract_clauses,
    match_policies,
    score_risks,
    generate_report,
    human_approval_node,
)


# ── checkpointer 路径 ──
def _get_checkpoint_db_path() -> str:
    """获取 checkpointer SQLite 数据库路径"""
    project_root = Path(__file__).parent.parent
    checkpoints_dir = project_root / "data" / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    return str(checkpoints_dir / "checkpoints.db")


# 模块级单例
_checkpointer = None
_checkpointer_conn = None


def build_graph(policy_store=None):
    """
    构建审查 Agent 图。

    返回：
        tuple — (编译后的 graph, SqliteSaver checkpointer)
    """
    global _checkpointer, _checkpointer_conn

    builder = StateGraph(ContractReviewState)

    # ── 注册节点 ──────────────────────────
    builder.add_node("parser", parse_document)
    builder.add_node("clause_extractor", extract_clauses)
    builder.add_node(
        "policy_matcher",
        lambda s: match_policies(s, policy_store=policy_store),
    )
    builder.add_node("risk_scorer", score_risks)
    builder.add_node("report_generator", generate_report)
    builder.add_node("human_approval", human_approval_node)

    # ── 定义边 ──
    builder.add_edge(START, "parser")
    builder.add_edge("parser", "clause_extractor")
    builder.add_edge("parser", "policy_matcher")
    builder.add_edge("clause_extractor", "risk_scorer")
    builder.add_edge("policy_matcher", "risk_scorer")
    builder.add_edge("risk_scorer", "report_generator")

    builder.add_conditional_edges(
        "report_generator",
        _route_approval,
        {"human_review": "human_approval", "auto_approve": END},
    )
    builder.add_edge("human_approval", END)

    # ── 编译（带 SqliteSaver）──
    if _checkpointer is None:
        db_path = _get_checkpoint_db_path()
        _checkpointer_conn = sqlite3.connect(db_path, check_same_thread=False)
        _checkpointer = SqliteSaver(_checkpointer_conn)

    graph = builder.compile(checkpointer=_checkpointer)
    return graph, _checkpointer


def resume_graph(graph, checkpointer, thread_id: str, decision: str) -> dict:
    """
    恢复被 interrupt() 暂停的图执行。

    当审批人提交决策后，通过此函数恢复执行。

    参数：
        graph — 编译后的图
        checkpointer — SqliteSaver 实例
        thread_id (str) — 暂停时的 thread_id（即 review_id）
        decision (str)  — 审批决策: "approved" | "rejected" | "modified"

    返回：
        dict — 最终 state

    面试要点：
      这是 Command(resume=...) 的用法。
      resume 值会作为 interrupt() 的返回值回到 human_approval 节点。
    """
    config = {"configurable": {"thread_id": thread_id}}
    return graph.invoke(Command(resume=decision), config)


def _route_approval(state: ContractReviewState) -> str:
    """
    条件路由：CRITICAL / HIGH → human_approval，其余 → 直接结束。

    为什么不是在 human_approval 节点内部判断？
      状态机语义：路由决策应该在边上做，不在节点内做。
      节点负责"做什么"，边负责"去哪"。职责分离。
    """
    return "human_review" if state.get("needs_approval", False) else "auto_approve"
