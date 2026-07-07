"""
policy_matcher.py — Node 3: 政策匹配 v4.0
=========================================
v4.0: with_structured_output() 替代 regex JSON 扣取

架构：
  Qdrant 检索 Top-N 候选规则 → LLM 逐条验证是否适用 → 关键词兜底

面试要点：
  - 不是"if keyword in text"的玩具
  - Qdrant + LLM 双层过滤：粗筛 → 精判
  - LLM 挂掉自动退关键词，系统不崩
"""

import time

from langchain_deepseek import ChatDeepSeek

from ..state import ContractReviewState
from ..schemas import MatchDecision, MatchDecisions
from ..config import config as get_config


def match_policies(state: ContractReviewState, policy_store=None) -> dict:
    """
    将合同条款与公司政策进行比对。

    v4.0 三级策略：
      Level 1 (LLM): Qdrant 候选 → LLM 逐条验证
      Level 2 (关键词): LLM 不可用时兜底
      Level 3 (空): 都不行返回空列表
    """
    t0 = time.time()
    error_log: list[str] = []

    contract_type = state.get("metadata", {}).get("type", "")
    sections = state["contract"].get("sections", [])

    if policy_store is None:
        return {
            "matched_policies": [],
            "error_log": ["policy_matcher: policy_store is None"],
            "node_timings": {"policy_matcher": time.time() - t0},
        }

    all_matches = []

    for section in sections:
        section_text = f"{section['title']} {section['content']}"

        # ── 检索候选规则 ──
        candidates = policy_store.match(contract_type, section_text)

        # ── LLM 验证 ──
        verified = []
        if candidates:
            try:
                verified = _llm_verify_matches(section_text, candidates)
            except Exception as e:
                error_log.append(f"LLM验证失败，退关键词: {e}")
                verified = candidates

        for m in verified:
            m["section_num"] = section["num"]
        all_matches.extend(verified)

    # ── 去重 ──
    seen = set()
    unique = []
    for m in all_matches:
        key = (m.get("rule_id", ""), m["section_num"])
        if key not in seen:
            seen.add(key)
            unique.append(m)

    return {
        "matched_policies": unique,
        "error_log": error_log,
        "node_timings": {"policy_matcher": time.time() - t0},
    }


def _llm_verify_matches(section_text: str, candidates: list[dict]) -> list[dict]:
    """
    LLM 验证每条候选规则是否真的适用于该条款。
    使用 with_structured_output() 替代手写 regex JSON 扣取。
    """
    if not candidates:
        return []

    BATCH = 10
    verified = []
    cfg = get_config().llm.clause_extractor

    for batch_start in range(0, len(candidates), BATCH):
        batch = candidates[batch_start:batch_start + BATCH]

        candidates_text = ""
        for i, c in enumerate(batch):
            candidates_text += (
                f"[{i+1}] 规则: {c.get('category', '')}\n"
                f"    严重度: {c.get('severity', '')}\n"
                f"    描述: {c.get('description', '')}\n\n"
            )

        prompt = f"""你是合同审查专家。请判断以下政策规则是否适用于给定的合同条款。

## 合同条款
{section_text[:1000]}

## 候选规则
{candidates_text}

## 要求
对每条候选规则，判断是否真的适用于该条款。
- YES: 条款内容与该规则明确相关
- NO: 条款不涉及该规则关注的风险点

请返回 decisions 数组，每个元素包含 index（序号）、decision（YES/NO）、reason（简短理由）。"""

        llm = ChatDeepSeek(
            model=cfg.model,
            temperature=0.0,
            api_key=get_config().deepseek_api_key,
        )
        # 用 Pydantic 模型接收 LLM 的结构化输出
        structured_llm = llm.with_structured_output(MatchDecisions, method="json_mode")

        try:
            result = structured_llm.invoke(prompt)
            decisions = result.decisions
        except Exception:
            # with_structured_output 解析失败 → 全部保留
            verified.extend(batch)
            continue

        # 按 decision 过滤
        decision_map = {}
        for d in decisions:
            decision_map[d.index - 1] = d.decision.upper() == "YES"

        for i, c in enumerate(batch):
            if decision_map.get(i, True):  # 默认保留
                c["match_reason"] = c.get("match_reason", "") + " [LLM验证通过]"
                verified.append(c)

    return verified
