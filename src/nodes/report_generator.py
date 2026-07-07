"""
report_generator.py — Node 5: 审查报告生成
==========================================
LLM 合成 Markdown 报告 + 模板兜底。

重试：tenacity（运行时读取配置）
"""

import json, time

from langchain_deepseek import ChatDeepSeek

from ..state import ContractReviewState
from ..config import config as get_config


def generate_report(state: ContractReviewState) -> dict:
    t0 = time.time()
    error_log: list[str] = []

    metadata = state.get("metadata", {})
    risk_items = state.get("risk_items", [])
    overall_risk = state.get("overall_risk", "LOW")
    needs_approval = overall_risk in ("CRITICAL", "HIGH")

    try:
        report = _llm_report_with_retry(metadata, risk_items, overall_risk)
    except Exception as e:
        error_log.append(f"报告生成 LLM 全部重试失败: {e}")
        report = _template_report(metadata, risk_items, overall_risk)

    return {
        "report": report,
        "needs_approval": needs_approval,
        "error_log": error_log,
        "node_timings": {"report_generator": time.time() - t0},
    }


def _llm_report_with_retry(metadata: dict, risk_items: list[dict], overall_risk: str) -> str:
    """指数退避重试"""
    import time as _time
    cfg = get_config().retry.report_generator

    last_error = None
    for attempt in range(cfg.max_attempts):
        try:
            return _llm_report(metadata, risk_items, overall_risk)
        except Exception as e:
            last_error = e
            if attempt < cfg.max_attempts - 1:
                delay = min(cfg.base_delay * (2 ** attempt), cfg.max_delay)
                _time.sleep(delay)
    raise last_error


def _llm_report(metadata: dict, risk_items: list[dict], overall_risk: str) -> str:
    llm_cfg = get_config().llm.report_generator

    risks_summary = [{
        "条款": f"第{r['section_num']}条 {r.get('section_title', '')}",
        "风险类型": r.get("risk_type", ""),
        "严重程度": r.get("severity", ""),
        "评分": r.get("score", 0),
        "政策依据": r.get("policy_name", ""),
        "问题说明": r.get("reason", ""),
    } for r in risk_items]

    prompt = f"""你是星辰科技有限公司的法务顾问。请根据以下分析数据，生成一份合同审查报告。

## 合同基本信息
- 合同名称：{metadata.get('title', '')}
- 合同类型：{metadata.get('type', '')}
- 签约方：{metadata.get('parties', {})}
- 合同金额：{metadata.get('amount', '未约定')} 元

## 风险分析结果
综合风险等级：{overall_risk}

风险项列表：
{json.dumps(risks_summary, ensure_ascii=False, indent=2)}

## 要求
请按以下 Markdown 结构生成审查报告：

# 合同审查报告

## 一、基本信息
（合同编号、类型、双方、金额、日期）

## 二、风险总览
（综合风险等级 + 风险项数量和分布）

## 三、风险项明细
（逐条列出每个风险项，包括：条款位置、风险描述、严重程度、政策依据、修改建议）

## 四、总体建议
（根据风险等级给出：可以直接签署 / 建议修改后签署 / 不建议签署）

只输出报告正文，不要输出其他内容。
"""

    llm = ChatDeepSeek(
        model=llm_cfg.model,
        temperature=llm_cfg.temperature,
        api_key=get_config().deepseek_api_key,
    )
    response = llm.invoke(prompt)
    content = response.content if hasattr(response, "content") else str(response)
    return content.strip()


def _template_report(metadata: dict, risk_items: list[dict], overall_risk: str) -> str:
    severity_emoji = {"CRITICAL": "🔴", "HIGH": "🟠", "MEDIUM": "🟡", "LOW": "🟢", "INFO": "⚪"}
    risk_level_label = {
        "CRITICAL": "重大风险 — 不建议签署",
        "HIGH": "高风险 — 必须修改后签署",
        "MEDIUM": "中等风险 — 建议修改",
        "LOW": "低风险 — 可签署",
    }

    parties = metadata.get("parties", {})
    party_str = "、".join(f"{k}: {v}" for k, v in parties.items())

    lines = [
        "# 合同审查报告", "",
        "## 一、基本信息", "",
        f"- **合同名称**：{metadata.get('title', '')}",
        f"- **合同类型**：{metadata.get('type', '')}",
        f"- **签约方**：{party_str}",
        f"- **合同金额**：{metadata.get('amount', '未约定')} 元",
        f"- **签署日期**：{metadata.get('sign_date', '')}",
        "", "## 二、风险总览", "",
        f"**综合风险等级：{severity_emoji.get(overall_risk, '')} {overall_risk}**",
        f"**评估结论：{risk_level_label.get(overall_risk, '')}**", "",
    ]

    severity_counts = {}
    for r in risk_items:
        severity_counts[r["severity"]] = severity_counts.get(r["severity"], 0) + 1
    lines.append(f"- 风险项总数：{len(risk_items)}")
    for sev in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]:
        count = severity_counts.get(sev, 0)
        if count:
            lines.append(f"  - {severity_emoji.get(sev, '')} {sev}: {count} 项")
    lines.extend(["", "## 三、风险项明细", ""])

    for i, r in enumerate(sorted(risk_items, key=lambda x: x.get("score", 0), reverse=True), 1):
        emoji = severity_emoji.get(r["severity"], "")
        lines.extend([
            f"### {i}. {emoji} 第{r['section_num']}条 {r.get('section_title', '')}", "",
            f"- **风险类型**：{r.get('risk_type', '')}",
            f"- **严重程度**：{r.get('severity', '')}（评分 {r.get('score', 0)}/100）",
            f"- **政策依据**：{r.get('policy_name', '')} > {r.get('policy_ref', '')}",
            f"- **问题说明**：{r.get('reason', '')}",
            f"- **修改建议**：{r.get('suggestion', '')}", "",
        ])

    lines.extend(["## 四、总体建议", "", risk_level_label.get(overall_risk, "")])
    return "\n".join(lines)
