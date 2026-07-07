"""
models.py — 数据模型（dataclass + Pydantic）
===========================================
纯数据结构，不含业务逻辑。
用于数据库读写和 API 序列化。
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
from enum import Enum


class ReviewStatus(str, Enum):
    """审查状态"""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class RiskSeverity(str, Enum):
    """风险严重度"""
    INFO = "INFO"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class ApprovalDecision(str, Enum):
    """审批决策"""
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    MODIFIED = "modified"


@dataclass
class Contract:
    """合同数据模型"""
    id: str
    title: str
    contract_type: str
    parties: dict
    amount: Optional[float]
    sign_date: Optional[str]
    raw_json: dict
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


@dataclass
class RiskItem:
    """风险项数据模型"""
    section_num: int
    section_title: str
    risk_type: str
    severity: str
    score: int
    reason: str
    policy_ref: str
    policy_name: str
    suggestion: str
    review_id: Optional[str] = None
    id: Optional[int] = None


@dataclass
class Review:
    """审查记录数据模型"""
    id: str
    contract_id: str
    status: str = ReviewStatus.PENDING.value
    overall_risk: Optional[str] = None
    report_text: Optional[str] = None
    needs_approval: bool = False
    approval_status: str = ApprovalDecision.PENDING.value
    risk_items: list[RiskItem] = field(default_factory=list)
    error_log: list[str] = field(default_factory=list)
    node_timings: dict[str, float] = field(default_factory=dict)
    total_time_ms: Optional[float] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


@dataclass
class Approval:
    """审批记录数据模型"""
    review_id: str
    decision: str
    comment: Optional[str] = None
    reviewer: Optional[str] = None
    id: Optional[int] = None
    created_at: Optional[str] = None


@dataclass
class ReviewStats:
    """审查统计数据模型"""
    total_reviews: int = 0
    completed_reviews: int = 0
    avg_risk_score: float = 0.0
    approval_rate: float = 0.0
    by_severity: dict[str, int] = field(default_factory=dict)
    by_contract_type: dict[str, int] = field(default_factory=dict)
    avg_time_ms: float = 0.0
