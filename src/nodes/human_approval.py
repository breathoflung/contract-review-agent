"""
human_approval.py — Node: 人工审批（HITL）
=========================================
用 LangGraph 原生 interrupt() 暂停图执行，等待人工审批决策。

工作流程：
  1. 到达此节点时，Agent 检查风险项
  2. 调用 interrupt() 暂停图执行
  3. 状态被 SqliteSaver 持久化
  4. 审批人通过 API POST /approvals/{id}/decide 提交决策
  5. 图从暂停点恢复，携带审批决策继续执行

面试要点（Q6-7 必问）：
  - interrupt() + Command(resume=...) = 真正的"人在回路"
  - SqliteSaver 持久化断点 → 不是模拟，是可恢复的
  - 审批超时 + 审计追踪 → 生产级 HITL
"""

import time
from langgraph.types import interrupt

from ..state import ContractReviewState


def human_approval_node(state: ContractReviewState) -> dict:
    """
    人工审批节点。

    这是 ⑥ 人机协同 的核心实现：
      - 不是模拟打印一行就过
      - 是真的暂停图执行，持久化状态，等待外部决策

    参数：
        state (ContractReviewState) — 完整审查状态

    返回：
        dict — {"approval_decision": "approved"|"rejected"|"modified"}
    """
    t0 = time.time()

    risk_items = state.get("risk_items", [])
    overall_risk = state.get("overall_risk", "LOW")
    contract_id = state.get("contract_id", "")

    # ── 筛选需要审批的高风险项 ──
    high_risk_items = [
        {
            "section_num": r.get("section_num", 0),
            "section_title": r.get("section_title", ""),
            "risk_type": r.get("risk_type", ""),
            "severity": r.get("severity", ""),
            "score": r.get("score", 0),
            "reason": r.get("reason", ""),
            "suggestion": r.get("suggestion", ""),
        }
        for r in risk_items
        if r.get("severity") in ("CRITICAL", "HIGH")
    ]

    critical_count = sum(1 for r in risk_items if r.get("severity") == "CRITICAL")
    high_count = sum(1 for r in risk_items if r.get("severity") == "HIGH")

    # ── 调用 interrupt() — 这里是真正的暂停点 ──
    # interrupt() 会：
    #   1. 序列化当前 state 到 SqliteSaver
    #   2. 抛出 GraphInterrupt 异常
    #   3. 调用方（API/CLI）捕获异常，返回"待审批"状态
    #   4. 审批人决策后，通过 Command(resume=decision) 恢复执行
    #   5. 恢复时，interrupt() 返回审批决策值
    approval_payload = {
        "contract_id": contract_id,
        "overall_risk": overall_risk,
        "critical_count": critical_count,
        "high_count": high_count,
        "total_risk_items": len(risk_items),
        "high_risk_items": high_risk_items,
        "message": (
            f"合同 {contract_id} 综合风险 {overall_risk}，"
            f"发现 {critical_count} 项重大风险、{high_count} 项高风险，"
            f"需要人工审批。"
        ),
    }

    decision = interrupt(approval_payload)

    # ── 恢复后：根据审批决策更新状态 ──
    # decision 由 API 的 Command(resume=decision) 传入
    # 有效值: "approved" | "rejected" | "modified"
    valid_decisions = {"approved", "rejected", "modified"}
    if decision not in valid_decisions:
        decision = "rejected"  # 默认拒绝，安全侧

    elapsed = time.time() - t0

    return {
        "approval_decision": decision,
        "node_timings": {"human_approval": elapsed},
    }
