"""
approvals.py — 人工审批路由 (v2.0: HITL resume)
===============================================
高风险合同的审批端点。

v2.0 新增：POST /approvals/{review_id}/decide — 恢复被 interrupt() 暂停的图

工作流程：
  1. 审查被 interrupt() 暂停 → 返回 status="awaiting_approval"
  2. 审批人查看审批载荷 → 决策
  3. POST /approvals/{id}/decide → Command(resume=decision) → 图恢复
  4. 图从 human_approval 节点继续 → END
  5. 最终结果持久化到数据库
"""

import time
from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from ..schemas import ApprovalRequest, ApprovalResponse
from ...db.repository import ReviewRepository, ApprovalRepository, ContractRepository
from ...db.models import Review, RiskItem, ApprovalDecision, ReviewStatus
from ...graph import resume_graph, build_graph
from ...tools.policy_store import PolicyStore
from ...config import config as get_config

router = APIRouter(prefix="/api/v1/approvals", tags=["approvals"])


def _get_graph():
    """获取缓存的 graph 和 checkpointer"""
    if not hasattr(_get_graph, "_graph"):
        policy_store = PolicyStore(f"{get_config().data_dir}/policies")
        _get_graph._graph, _get_graph._checkpointer = build_graph(
            policy_store=policy_store,
        )
    return _get_graph._graph, _get_graph._checkpointer


@router.post("/{review_id}/decide")
def submit_decision(review_id: str, req: ApprovalRequest):
    """
    提交审批决策 + 恢复 Agent 执行。

    这是 v2.0 的 HITL 核心端点：
      1. 验证审查记录存在且处于 awaiting_approval 状态
      2. 通过 Command(resume=decision) 恢复被 interrupt() 暂停的图
      3. 图继续执行 human_approval → END
      4. 最终结果持久化

    返回：
      200: {"status": "completed", ...} — 审批完成
      400: 无效决策值或状态不匹配
      404: 审查记录不存在
    """
    t_start = time.time()

    # ── 验证审查记录 ──
    review = ReviewRepository.get(review_id)
    if review is None:
        raise HTTPException(status_code=404, detail=f"审查记录不存在: {review_id}")

    if review.status != "awaiting_approval":
        raise HTTPException(
            status_code=400,
            detail=f"该审查不需要审批或已处理，当前状态: {review.status}",
        )

    # ── 验证决策值 ──
    valid_decisions = {"approved", "rejected", "modified"}
    if req.decision not in valid_decisions:
        raise HTTPException(
            status_code=400,
            detail=f"无效的决策值。有效值: {valid_decisions}",
        )

    # ── 恢复图执行 ──
    graph, checkpointer = _get_graph()

    try:
        final_state = resume_graph(
            graph=graph,
            checkpointer=checkpointer,
            thread_id=review_id,
            decision=req.decision,
        )
    except Exception as e:
        ReviewRepository.update_status(review_id, "failed")
        raise HTTPException(
            status_code=500,
            detail=f"Agent 恢复执行失败: {e}",
        )

    # ── 持久化最终结果 ──
    total_time_ms = (time.time() - t_start) * 1000

    risk_items = []
    for r in final_state.get("risk_items", []):
        risk_items.append(RiskItem(
            section_num=r.get("section_num", 0),
            section_title=r.get("section_title", ""),
            risk_type=r.get("risk_type", ""),
            severity=r.get("severity", ""),
            score=r.get("score", 0),
            reason=r.get("reason", ""),
            policy_ref=r.get("policy_ref", ""),
            policy_name=r.get("policy_name", ""),
            suggestion=r.get("suggestion", ""),
        ))

    final_review = Review(
        id=review_id,
        contract_id=review.contract_id,
        status=ReviewStatus.COMPLETED.value,
        overall_risk=final_state.get("overall_risk", ""),
        report_text=final_state.get("report", ""),
        needs_approval=True,
        approval_status=req.decision,
        risk_items=risk_items,
        error_log=final_state.get("error_log", []),
        node_timings=final_state.get("node_timings", {}),
        total_time_ms=total_time_ms,
    )

    ReviewRepository.save_result(review_id, final_review)

    # ── 记录审批决策 ──
    ApprovalRepository.create(
        review_id=review_id,
        decision=req.decision,
        comment=req.comment or "",
        reviewer=req.reviewer or "",
    )

    return {
        "status": "completed",
        "review_id": review_id,
        "contract_id": review.contract_id,
        "decision": req.decision,
        "overall_risk": final_state.get("overall_risk", ""),
        "risk_count": len(risk_items),
    }


@router.get("/{review_id}", response_model=list[ApprovalResponse])
def list_approvals(review_id: str):
    """查询某审查记录的所有审批历史"""
    approvals = ApprovalRepository.get_by_review(review_id)
    return [
        ApprovalResponse(
            id=a.id or 0,
            review_id=a.review_id,
            decision=a.decision,
            comment=a.comment,
            reviewer=a.reviewer,
            created_at=a.created_at,
        )
        for a in approvals
    ]


# ── 保留原有端点（向后兼容，用于非 HITL 场景）──
@router.post("/{review_id}", response_model=ApprovalResponse, status_code=201)
def submit_approval(review_id: str, req: ApprovalRequest):
    """
    [旧端点] 提交审批决策（非 HITL 场景，仅记录）。

    用于不需要 interrupt 恢复的场景（手动审批已完成审查的记录）。
    """
    review = ReviewRepository.get(review_id)
    if review is None:
        raise HTTPException(status_code=404, detail=f"审查记录不存在: {review_id}")

    if review.status != "completed":
        raise HTTPException(
            status_code=400,
            detail=f"审查未完成，当前状态: {review.status}",
        )

    valid_decisions = {"approved", "rejected", "modified"}
    if req.decision not in valid_decisions:
        raise HTTPException(
            status_code=400,
            detail=f"无效的决策值。有效值: {valid_decisions}",
        )

    approval = ApprovalRepository.create(
        review_id=review_id,
        decision=req.decision,
        comment=req.comment or "",
        reviewer=req.reviewer or "",
    )

    return ApprovalResponse(
        id=approval.id or 0,
        review_id=approval.review_id,
        decision=approval.decision,
        comment=approval.comment,
        reviewer=approval.reviewer,
        created_at=approval.created_at,
    )
