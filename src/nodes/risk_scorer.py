"""
risk_scorer.py — Node 4: 风险评分
=================================
纯计算节点，从匹配结果生成量化风险项。

配置来源: src/config.py → risk (阈值 + 加成)
"""

import time, re
from ..state import ContractReviewState
from ..config import config as get_config


def score_risks(state: ContractReviewState) -> dict:
    """对匹配到的政策违规进行量化评分 + 综合风险等级"""
    cfg = get_config().risk
    t0 = time.time()

    matched = state.get("matched_policies", [])
    sections = state["contract"].get("sections", [])
    section_map = {s["num"]: s for s in sections}

    risk_items = []
    for match in matched:
        severity = match.get("severity", "LOW")
        base_score = cfg.severity_scores.get(severity, 25)

        section_num = match.get("section_num", 0)
        section = section_map.get(section_num, {})
        section_text = f"{section.get('title', '')} {section.get('content', '')}"

        bonus = 0
        bonus_reasons = []

        if _contains_amount(section_text):
            bonus += cfg.amount_bonus
            bonus_reasons.append("涉及金额")
        if _favors_counterparty(match.get("category", ""), section_text):
            bonus += cfg.counterparty_bonus
            bonus_reasons.append("条款明显有利于对方")
        if _unlimited_liability(section_text):
            bonus += cfg.liability_bonus
            bonus_reasons.append("赔偿责任无上限")

        final_score = min(base_score + bonus, cfg.max_score)

        risk_items.append({
            "section_num": section_num,
            "section_title": section.get("title", ""),
            "risk_type": match.get("category", ""),
            "severity": severity,
            "score": final_score,
            "reason": match.get("match_reason", ""),
            "policy_ref": match.get("rule_id", ""),
            "policy_name": match.get("policy_name", ""),
            "policy_description": match.get("description", ""),
            "suggestion": _generate_suggestion(
                match.get("category", ""), severity, match.get("description", ""),
            ),
        })

    max_score = max([r["score"] for r in risk_items], default=0)
    thresholds = cfg.overall_thresholds
    if max_score >= thresholds["CRITICAL"]:
        overall = "CRITICAL"
    elif max_score >= thresholds["HIGH"]:
        overall = "HIGH"
    elif max_score >= thresholds["MEDIUM"]:
        overall = "MEDIUM"
    else:
        overall = "LOW"

    return {
        "risk_items": risk_items,
        "overall_risk": overall,
        "node_timings": {"risk_scorer": time.time() - t0},
    }


def _contains_amount(text: str) -> bool:
    return bool(re.search(r"[\d,]+(?:\.\d+)?\s*(?:元|万|亿)", text))


def _favors_counterparty(category: str, text: str) -> bool:
    return any([
        "乙方所在地" in text and category in ("争议解决", "争议管辖"),
        "乙方所有" in text and "知识产权" in category,
        "归乙方" in text,
    ])


def _unlimited_liability(text: str) -> bool:
    return any(ind in text for ind in ["不设上限", "无上限", "无限", "全部损失", "全部实际损失"])


def _generate_suggestion(category: str, severity: str, policy_desc: str) -> str:
    templates = {
        "CRITICAL": f"[必须修改] {policy_desc}",
        "HIGH": f"[强烈建议修改] {policy_desc}",
        "MEDIUM": f"[建议修改] {policy_desc}",
        "LOW": f"[可协商] {policy_desc}",
    }
    return templates.get(severity, f"[注意] {policy_desc}")
