"""
parser.py — Node 1: 文档解析
===========================
从合同 JSON 中提取结构化元数据。
这是纯规则节点，不调用 LLM — 数据已经在 JSON 里了，不需要模型来"理解"。

输入: state["contract"] — 完整合同 JSON
输出: state["metadata"] — {type, parties, amount, sign_date, section_count}
"""

from ..state import ContractReviewState


def parse_document(state: ContractReviewState) -> dict:
    """
    解析合同文档，提取元信息。

    为什么这个节点不用 LLM？
      JSON 里的 parties/amount/type 本身就是结构化字段。
      用 LLM 去"提取"已经结构化好的数据 = 浪费 token + 引入幻觉风险。
      LLM 应该用在真正需要语义理解的节点（条款提取、报告生成）。

    参数：
        state (ContractReviewState) — 当前状态，必须含 contract 字段

    返回：
        dict — 部分状态更新，只含 metadata 字段
    """
    contract = state["contract"]

    metadata = {
        "type": contract.get("type", "未知"),
        "title": contract.get("title", ""),
        "parties": contract.get("parties", {}),
        "amount": contract.get("amount"),
        "sign_date": contract.get("sign_date", ""),
        "section_count": len(contract.get("sections", [])),
    }

    return {"metadata": metadata}
