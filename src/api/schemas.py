"""
schemas.py — Pydantic 请求/响应模型
===================================
API 层的类型安全 + 自动文档（FastAPI 从 Pydantic 生成 OpenAPI schema）。
"""

from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime


# ═══════════════════════════════════════
# 合同相关
# ═══════════════════════════════════════

class ContractParty(BaseModel):
    """合同签约方"""
    name: str = Field(..., description="签约方名称")
    role: str = Field("乙方", description="角色（甲方/乙方）")


class ContractSection(BaseModel):
    """合同条款"""
    num: int = Field(..., description="条款编号")
    title: str = Field(..., description="条款标题")
    content: str = Field(..., description="条款内容")


class ContractUploadRequest(BaseModel):
    """上传合同请求"""
    id: str = Field(..., description="合同编号，如 C-006")
    type: str = Field(..., description="合同类型：采购合同|技术开发合同|保密协议|服务合同")
    title: str = Field(..., description="合同名称")
    parties: dict = Field(..., description='签约方，如 {"甲方":"星辰科技","乙方":"鑫源电子"}')
    amount: Optional[float] = Field(None, description="合同金额（元）")
    sign_date: Optional[str] = Field(None, description="签署日期 YYYY-MM-DD")
    sections: list[ContractSection] = Field(..., description="合同条款列表")


class ContractResponse(BaseModel):
    """合同查询响应"""
    id: str
    title: str
    contract_type: str
    parties: dict
    amount: Optional[float]
    sign_date: Optional[str]
    section_count: int
    created_at: str | None = None
    updated_at: Optional[str]


# ═══════════════════════════════════════
# 审查相关
# ═══════════════════════════════════════

class ReviewRequest(BaseModel):
    """发起审查请求"""
    contract_id: str = Field(..., description="合同编号")


class RiskItemResponse(BaseModel):
    """风险项响应"""
    section_num: int
    section_title: str
    risk_type: str
    severity: str
    score: int
    reason: str
    policy_ref: str
    policy_name: str
    suggestion: str


class ReviewResponse(BaseModel):
    """审查结果响应"""
    id: str
    contract_id: str
    status: str
    overall_risk: Optional[str]
    report_text: Optional[str]
    needs_approval: bool
    approval_status: str
    risk_items: list[RiskItemResponse] = []
    risk_count: int = 0
    critical_count: int = 0
    high_count: int = 0
    node_timings: dict[str, float] = {}
    total_time_ms: Optional[float] = None
    error_log: list[str] = []
    created_at: str | None = None


# ═══════════════════════════════════════
# 审批相关
# ═══════════════════════════════════════

class ApprovalRequest(BaseModel):
    """提交审批决策"""
    decision: str = Field(..., description="approved | rejected | modified")
    comment: Optional[str] = Field("", description="审批意见")
    reviewer: Optional[str] = Field("", description="审批人")


class ApprovalResponse(BaseModel):
    """审批记录响应"""
    id: int
    review_id: str
    decision: str
    comment: Optional[str]
    reviewer: Optional[str]
    created_at: str | None = None


# ═══════════════════════════════════════
# 统计相关
# ═══════════════════════════════════════

class StatsResponse(BaseModel):
    """Dashboard 统计"""
    total_reviews: int
    completed_reviews: int
    approval_rate: float
    by_severity: dict[str, int]
    avg_time_ms: float
    # 最近审查
    recent_reviews: list[ReviewResponse] = []


# ═══════════════════════════════════════
# 通用
# ═══════════════════════════════════════

class ErrorResponse(BaseModel):
    """错误响应"""
    error: str
    detail: Optional[str] = None
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())


class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str = "ok"
    version: str = "1.0.0"
    db_connected: bool = True
    policy_count: int = 0
    contract_count: int = 0
