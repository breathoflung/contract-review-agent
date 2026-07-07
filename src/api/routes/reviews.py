"""
reviews.py — 审查流程路由 (v2.0: HITL)
======================================
核心业务路由：启动审查 → 被 interrupt 暂停 → 返回待审批状态

v2.0 变更：
  - _run_agent_review() 捕获 GraphInterrupt（真正的 interrupt()）
  - 中断时返回 status="awaiting_approval" + 审批所需信息
  - 审批人通过 POST /approvals/{id}/decide 恢复执行
"""

import time
import json
from fastapi import APIRouter, HTTPException
from langgraph.errors import GraphInterrupt

from ..schemas import (
    ReviewRequest,
    ReviewResponse,
    RiskItemResponse,
    StatsResponse,
)
from ...db.repository import (
    ContractRepository,
    ReviewRepository,
    ApprovalRepository,
)
from ...db.models import Review, RiskItem, ApprovalDecision, ReviewStatus
from ...graph import build_graph, resume_graph
from ...tools.policy_store import PolicyStore
from ...tools.contract_loader import ContractLoader
from ...config import config as get_config

router = APIRouter(prefix="/api/v1/reviews", tags=["reviews"])

# ── 模块级实例缓存 ──
_policy_store = None
_contract_loader = None
_graph = None
_checkpointer = None


def _get_policy_store() -> PolicyStore:
    global _policy_store
    if _policy_store is None:
        cfg = get_config()
        _policy_store = PolicyStore(f"{cfg.data_dir}/policies")
    return _policy_store


def _get_graph():
    global _graph, _checkpointer
    if _graph is None:
        _graph, _checkpointer = build_graph(policy_store=_get_policy_store())
    return _graph, _checkpointer


def _run_agent_review(contract_data: dict, review_id: str) -> dict:
    """
    运行 Agent 审查流程。

    返回三种状态：
      1. {"status": "completed", ...}  — 低风险，自动通过
      2. {"status": "awaiting_approval", ...} — 高风险，interrupt 暂停
      3. {"status": "failed", ...} — 执行异常
    """
    t_start = time.time()
    graph, checkpointer = _get_graph()

    initial_state = {
        "contract_id": contract_data["id"],
        "contract": contract_data,
        "metadata": {},
        "extracted_clauses": [],
        "matched_policies": [],
        "risk_items": [],
        "overall_risk": "",
        "report": "",
        "needs_approval": False,
        "approval_decision": "pending",
        "error_log": [],
        "node_timings": {},
    }

    config = {"configurable": {"thread_id": review_id}}

    try:
        final_state = graph.invoke(initial_state, config)

        # ── 检查 interrupt ──
        # LangGraph 1.x: invoke() 不抛异常，state.__interrupt__ 标记中断
        if final_state.get("__interrupt__"):
            interrupt_data = final_state["__interrupt__"]
            interrupt_payload = interrupt_data[0].value if interrupt_data else {}

            total_time_ms = (time.time() - t_start) * 1000

            return {
                "status": "awaiting_approval",
                "review_id": review_id,
                "contract_id": contract_data["id"],
                "approval_payload": interrupt_payload,
                "total_time_ms": total_time_ms,
                "message": (
                    f"审查已暂停，等待人工审批。"
                    f"请通过 POST /api/v1/approvals/{review_id}/decide 提交决策。"
                ),
            }

    except Exception as e:
        total_time_ms = (time.time() - t_start) * 1000
        return {
            "status": "failed",
            "review_id": review_id,
            "contract_id": contract_data["id"],
            "error": str(e),
            "total_time_ms": total_time_ms,
        }

    # ── 低风险：自动通过 ──
    total_time_ms = (time.time() - t_start) * 1000
    overall_risk = final_state.get("overall_risk", "LOW")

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

    review = Review(
        id=review_id,
        contract_id=contract_data["id"],
        status=ReviewStatus.COMPLETED.value,
        overall_risk=overall_risk,
        report_text=final_state.get("report", ""),
        needs_approval=False,
        approval_status=ApprovalDecision.APPROVED.value,
        risk_items=risk_items,
        error_log=final_state.get("error_log", []),
        node_timings=final_state.get("node_timings", {}),
        total_time_ms=total_time_ms,
    )

    ReviewRepository.save_result(review_id, review)

    return {
        "status": "completed",
        "review_id": review_id,
        "contract_id": contract_data["id"],
        "overall_risk": overall_risk,
        "risk_count": len(risk_items),
        "total_time_ms": total_time_ms,
    }


@router.post("")
def start_review(req: ReviewRequest):
    """
    启动合同审查。

    返回：
      200: {"status": "completed", ...}  — 低风险自动通过
      202: {"status": "awaiting_approval", ...} — 需要人工审批
      500: {"status": "failed", ...}
    """
    contract = ContractRepository.get(req.contract_id)
    if contract is None:
        raise HTTPException(status_code=404, detail=f"合同不存在: {req.contract_id}")

    review_record = ReviewRepository.create(req.contract_id)
    result = _run_agent_review(contract.raw_json, review_record.id)

    if result["status"] == "failed":
        ReviewRepository.update_status(review_record.id, "failed")
        raise HTTPException(status_code=500, detail=result.get("error", "审查失败"))

    if result["status"] == "awaiting_approval":
        ReviewRepository.update_status(review_record.id, "awaiting_approval")

        # 返回 202 Accepted — "已接受请求，等待进一步处理"
        from fastapi.responses import JSONResponse
        return JSONResponse(status_code=202, content=result)

    return result


@router.get("/{review_id}", response_model=ReviewResponse)
def get_review(review_id: str):
    """查询审查结果"""
    review = ReviewRepository.get(review_id)
    if review is None:
        raise HTTPException(status_code=404, detail=f"审查记录不存在: {review_id}")

    critical_count = sum(1 for r in review.risk_items if r.severity == "CRITICAL")
    high_count = sum(1 for r in review.risk_items if r.severity == "HIGH")

    return ReviewResponse(
        id=review.id,
        contract_id=review.contract_id,
        status=review.status,
        overall_risk=review.overall_risk,
        report_text=review.report_text,
        needs_approval=review.needs_approval,
        approval_status=review.approval_status,
        risk_items=[
            RiskItemResponse(
                section_num=r.section_num,
                section_title=r.section_title,
                risk_type=r.risk_type,
                severity=r.severity,
                score=r.score,
                reason=r.reason,
                policy_ref=r.policy_ref,
                policy_name=r.policy_name,
                suggestion=r.suggestion,
            )
            for r in review.risk_items
        ],
        risk_count=len(review.risk_items),
        critical_count=critical_count,
        high_count=high_count,
        node_timings=review.node_timings,
        total_time_ms=review.total_time_ms,
        error_log=review.error_log,
        created_at=review.created_at,
    )


@router.get("/contract/{contract_id}", response_model=list[ReviewResponse])
def list_reviews_by_contract(contract_id: str):
    """列出某合同的所有审查记录"""
    reviews = ReviewRepository.list_by_contract(contract_id)
    results = []
    for review in reviews:
        if review is None:
            continue
        critical_count = sum(1 for r in review.risk_items if r.severity == "CRITICAL")
        high_count = sum(1 for r in review.risk_items if r.severity == "HIGH")
        results.append(ReviewResponse(
            id=review.id,
            contract_id=review.contract_id,
            status=review.status,
            overall_risk=review.overall_risk,
            report_text=review.report_text,
            needs_approval=review.needs_approval,
            approval_status=review.approval_status,
            risk_items=[
                RiskItemResponse(
                    section_num=r.section_num,
                    section_title=r.section_title,
                    risk_type=r.risk_type,
                    severity=r.severity,
                    score=r.score,
                    reason=r.reason,
                    policy_ref=r.policy_ref,
                    policy_name=r.policy_name,
                    suggestion=r.suggestion,
                )
                for r in review.risk_items
            ],
            risk_count=len(review.risk_items),
            critical_count=critical_count,
            high_count=high_count,
            node_timings=review.node_timings,
            total_time_ms=review.total_time_ms,
            error_log=review.error_log,
            created_at=review.created_at,
        ))
    return results


@router.get("/stats/overview", response_model=StatsResponse)
def get_stats():
    """获取 Dashboard 统计数据"""
    stats = ReviewRepository.get_stats()
    return StatsResponse(
        total_reviews=stats.total_reviews,
        completed_reviews=stats.completed_reviews,
        approval_rate=stats.approval_rate,
        by_severity=stats.by_severity,
        avg_time_ms=stats.avg_time_ms,
        recent_reviews=[],
    )
