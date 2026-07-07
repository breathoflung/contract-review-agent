"""
badcases.py — Badcase 管理路由
==============================
记录和查询 badcase（误报/漏检），驱动改进闭环。

端点：
  GET  /api/v1/badcases/stats     — badcase 统计
  POST /api/v1/badcases           — 手动提交 badcase
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Optional

from ...evaluation.badcase_tracker import BadcaseTracker
from ...config import config as get_config

router = APIRouter(prefix="/api/v1/badcases", tags=["badcases"])

_tracker = None


def _get_tracker() -> BadcaseTracker:
    global _tracker
    if _tracker is None:
        _tracker = BadcaseTracker(get_config().data_dir)
    return _tracker


class BadcaseRecord(BaseModel):
    review_id: str = Field(..., description="审查记录 ID")
    contract_id: str = Field(..., description="合同编号")
    section_num: Optional[int] = Field(None, description="条款编号")
    risk_type: Optional[str] = Field(None, description="风险类型")
    case_type: str = Field(..., description="false_positive | false_negative")
    reason: str = Field("", description="原因说明")
    reported_by: str = Field("manual", description="提交人")


@router.get("/stats")
def badcase_stats():
    """获取 badcase 统计"""
    tracker = _get_tracker()
    return tracker.get_stats()


@router.post("", status_code=201)
def record_badcase(req: BadcaseRecord):
    """手动记录一条 badcase"""
    tracker = _get_tracker()

    if req.case_type == "false_positive":
        tracker.record_false_positive(
            review_id=req.review_id,
            contract_id=req.contract_id,
            section_num=req.section_num or 0,
            risk_type=req.risk_type or "",
            reason=req.reason,
            reported_by=req.reported_by,
        )
    elif req.case_type == "false_negative":
        tracker.record_false_negative(
            review_id=req.review_id,
            contract_id=req.contract_id,
            section_num=req.section_num or 0,
            risk_type=req.risk_type or "",
            reason=req.reason,
            reported_by=req.reported_by,
        )
    else:
        raise HTTPException(
            status_code=400,
            detail="case_type 必须是 false_positive 或 false_negative",
        )

    return {"status": "ok", "message": f"Badcase recorded: {req.case_type}"}
