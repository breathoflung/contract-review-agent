"""
schemas.py — LLM 结构化输出的 Pydantic 模型
===========================================
供 clause_extractor / policy_matcher / document_parser
的 with_structured_output() 使用。

替代所有 re.search(r'```json...') + json.loads() 的手写模式。
"""

from pydantic import BaseModel, Field
from typing import Optional


# ═══════════════════════════════════════
# clause_extractor 用
# ═══════════════════════════════════════

class ClauseItem(BaseModel):
    """单条条款的 LLM 分析结果"""
    section_num: int = Field(description="条款编号")
    topic: str = Field(description="条款的主题类别，如：付款条件、质保条款、违约责任、知识产权等")
    summary: str = Field(description="一句话概括条款核心内容")
    flags: list[str] = Field(default_factory=list, description="条款中需要注意的风险点")


class ClauseList(BaseModel):
    """条款列表包装 — with_structured_output() 要求顶层是 Pydantic model 而非泛型 list"""
    items: list[ClauseItem] = Field(description="条款分析结果列表")


# ═══════════════════════════════════════
# policy_matcher 用
# ═══════════════════════════════════════

class MatchDecision(BaseModel):
    """单条候选规则的 LLM 验证结果"""
    index: int = Field(description="候选规则序号（从1开始）")
    decision: str = Field(description="YES 表示规则适用，NO 表示不适用")
    reason: str = Field(default="", description="判断理由")


class MatchDecisions(BaseModel):
    """批量验证结果"""
    decisions: list[MatchDecision] = Field(description="对每条候选规则的判断")


# ═══════════════════════════════════════
# document_parser 用
# ═══════════════════════════════════════

class ContractSection(BaseModel):
    """合同条款"""
    num: int = Field(description="条款编号")
    title: str = Field(description="条款标题")
    content: str = Field(description="条款完整内容")


class ContractMeta(BaseModel):
    """合同元信息"""
    type: str = Field(description="合同类型，如：采购合同、技术开发合同、保密协议")
    title: str = Field(description="合同名称")
    parties: dict[str, str] = Field(description="签约方，如 {甲方: xxx, 乙方: yyy}")
    amount: Optional[float] = Field(default=None, description="合同金额")
    sign_date: str = Field(default="", description="签署日期，格式 YYYY-MM-DD")
    sections: list[ContractSection] = Field(description="合同条款列表")
