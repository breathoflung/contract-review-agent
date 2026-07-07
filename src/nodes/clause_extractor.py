"""
clause_extractor.py — Node 2: 条款提取
=====================================
LLM 批量分析合同条款 + 规则兜底。

v4.0: with_structured_output() 替代 regex JSON 扣取
"""

import time

from langchain_deepseek import ChatDeepSeek

from ..state import ContractReviewState
from ..schemas import ClauseItem, ClauseList
from ..config import config as get_config


def extract_clauses(state: ContractReviewState) -> dict:
    contract = state["contract"]
    sections = contract.get("sections", [])
    metadata = state.get("metadata", {})
    error_log: list[str] = []
    t0 = time.time()

    try:
        extracted = _llm_extract_with_retry(sections, metadata)
    except Exception as e:
        error_log.append(f"条款提取 LLM 全部重试失败: {e}")
        extracted = _rule_extract(sections)

    return {
        "extracted_clauses": extracted,
        "error_log": error_log,
        "node_timings": {"clause_extractor": time.time() - t0},
    }


def _llm_extract_with_retry(sections: list[dict], metadata: dict) -> list[dict]:
    """指数退避重试（运行时读配置，不是装饰器）"""
    import time as _time
    cfg = get_config().retry.clause_extractor

    last_error = None
    for attempt in range(cfg.max_attempts):
        try:
            raw_items = _llm_extract(sections, metadata)
            return [item.model_dump() for item in raw_items]
        except Exception as e:
            last_error = e
            if attempt < cfg.max_attempts - 1:
                delay = min(cfg.base_delay * (2 ** attempt), cfg.max_delay)
                _time.sleep(delay)
    raise last_error


def _llm_extract(sections: list[dict], metadata: dict) -> list[ClauseItem]:
    """使用 with_structured_output() 直接返回 Pydantic 对象列表"""
    llm_cfg = get_config().llm.clause_extractor

    sections_text = ""
    for s in sections:
        sections_text += f"[第{s['num']}条] {s['title']}\n{s['content']}\n\n"

    prompt = f"""你是一位资深法务顾问。请分析以下{metadata.get('type', '合同')}的条款。

对每条条款，提取：section_num（条款编号）、topic（条款主题类别）、summary（一句话概括）、flags（风险点列表）。

合同条款如下：
{sections_text}

请严格按以下 JSON 对象格式输出，不要输出其他内容：
{{"items": [{{"section_num": 1, "topic": "...", "summary": "...", "flags": ["..."]}}, ...]}}"""

    llm = ChatDeepSeek(
        model=llm_cfg.model,
        temperature=llm_cfg.temperature,
        api_key=get_config().deepseek_api_key,
    )
    structured_llm = llm.with_structured_output(ClauseList, method="json_mode")
    result = structured_llm.invoke(prompt)
    return result.items


def _rule_extract(sections: list[dict]) -> list[dict]:
    extracted = []
    for s in sections:
        extracted.append({
            "section_num": s["num"],
            "topic": s["title"],
            "summary": s["content"][:100] + ("..." if len(s["content"]) > 100 else ""),
            "flags": [],
        })
    return extracted
