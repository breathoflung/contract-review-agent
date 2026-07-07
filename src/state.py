"""
state.py — Agent 状态定义 (Pydantic BaseModel)
==============================================
LangGraph 原生支持 Pydantic BaseModel 作为 State。
TypedDict → BaseModel 的好处：
  1. 自动校验：字段类型不对直接报错，不等到 runtime
  2. 默认值：Field(default_factory=...) 替代手动初始化
  3. 序列化：Pydantic 的 model_dump() 比 TypedDict 更可靠

Reducer 仍然用 Annotated：
  - error_log: operator.add → 并行节点合并 list
  - node_timings: _merge_dicts → 并行节点合并 dict
"""

from typing import Annotated
import operator

from pydantic import BaseModel, Field


def _merge_dicts(a: dict, b: dict) -> dict:
    """合并两个字典，b 的值覆盖 a 的同名键。

    用于并行节点同时写入 node_timings 时的 reducer。
    LangGraph 并行 fan-out 时，两个节点返回的 dict 都会被收集，
    通过这个 reducer 合并后再写入 state。
    """
    return {**a, **b}


class ContractReviewState(BaseModel):
    """合同审查 Agent 的全局状态。

    字段分四类：
    1. 输入层：用户提交的合同数据
    2. 中间层：各节点产生的分析结果
    3. 决策层：风险评分和审批标记
    4. 观测层：错误日志和耗时统计

    兼容 dict 访问（state["contract"] + state.get("key", default)）
    """

    def __getitem__(self, key: str):
        """支持 state["key"] 语法"""
        return getattr(self, key)

    def get(self, key: str, default=None):
        """支持 state.get("key", default) 语法"""
        return getattr(self, key, default)

    # ── 输入层 ──────────────────────────────
    contract_id: str = ""
    """合同编号，如 C-001"""

    contract: dict = Field(default_factory=dict)
    """完整合同 JSON"""

    # ── Node 1 输出：文档解析 ────────────────
    metadata: dict = Field(default_factory=dict)
    """解析后的元信息：{type, parties, amount, section_count}"""

    # ── Node 2 输出：条款提取 ────────────────
    extracted_clauses: list[dict] = Field(default_factory=list)
    """LLM 提取的条款列表"""

    # ── Node 3 输出：政策匹配 ────────────────
    matched_policies: list[dict] = Field(default_factory=list)
    """匹配到的政策规则"""

    # ── Node 4 输出：风险评分 ────────────────
    risk_items: list[dict] = Field(default_factory=list)
    """量化后的风险项"""

    overall_risk: str = ""
    """综合风险等级: LOW | MEDIUM | HIGH | CRITICAL"""

    # ── Node 5 输出：审查报告 ────────────────
    report: str = ""
    """最终审查报告（Markdown 格式）"""

    needs_approval: bool = False
    """是否需要人工审批"""

    # ── 人机协同 ────────────────────────────
    approval_decision: str = "pending"
    """审批决策: pending | approved | rejected | modified"""

    # ── 可观测性 ────────────────────────────
    error_log: Annotated[list[str], operator.add] = Field(default_factory=list)
    """错误日志。operator.add reducer 保证并行节点追加而非覆盖。"""

    node_timings: Annotated[dict[str, float], _merge_dicts] = Field(default_factory=dict)
    """各节点耗时（秒）：{parser: 0.01, clause_extractor: 2.3, ...}"""
