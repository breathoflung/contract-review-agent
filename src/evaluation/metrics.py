"""
metrics.py — 评估指标计算
=======================
对比 Agent 输出的风险项与 ground truth 标注，计算：
  - Precision（精确率）：Agent 报的风险有多少是对的
  - Recall（召回率）：真实风险有多少被 Agent 发现
  - F1 Score
  - 误报率（False Positive Rate）

评估策略：
  匹配条件是 (section_num, risk_type) 对上就算命中。
  不是文本相似度匹配 — section_num + risk_type 是硬指标。
  面试官问"怎么评估"：答"对比人工标注的 ground truth，用 Precision/Recall/F1"。
"""

import json
from typing import Any


def evaluate_single(
    contract_id: str,
    detected_risks: list[dict],
    ground_truth: list[dict],
) -> dict[str, Any]:
    """
    评估单份合同的审查结果。

    匹配逻辑：
      对每个 ground_truth 风险，检查 agent 输出中是否有 (section_num, risk_type) 匹配的项。

      为什么用 (section_num, risk_type) 而不是文本相似度？
        文本表述千变万化，LLM 说的"付款条件存在提前支付风险" 和 ground truth 的
        "付款条件" 算不算匹配？用文本相似度你需要定阈值，阈值本身就是 bias。
        用结构化字段 (section_num, risk_type) 是硬匹配，更客观。

    参数：
        contract_id (str)         — 合同编号
        detected_risks (list)     — Agent 输出的 risk_items
        ground_truth (list)       — 标注的风险 [{section_num, risk_type, severity}]

    返回：
        dict — {
            "contract_id": str,
            "true_positives": int,      # 正确检出
            "false_positives": int,     # Agent 报了但实际没有
            "false_negatives": int,     # 实际有但 Agent 没报
            "precision": float,
            "recall": float,
            "f1": float,
            "details": [...]           # 每个风险项的匹配详情
        }
    """

    # ── 构建 agent 输出的 (section_num, risk_type) 集合 ──
    detected_set = set()
    detected_map = {}  # (section_num, risk_type) → 完整风险项，用于报告
    for r in detected_risks:
        key = (r.get("section_num", 0), r.get("risk_type", ""))
        detected_set.add(key)
        detected_map[key] = r

    # ── 构建 ground truth 的 (section_num, risk_type) 集合 ──
    gt_set = set()
    for g in ground_truth:
        # ground truth 里的 risk_type 可能和 policy matcher 的 category 名称不完全一致
        # 做模糊匹配：检查 agent 的 risk_type 是否包含 gt 的 risk_type 或反之
        gt_set.add((g["section_num"], g["risk_type"]))

    # ── 计数 ──
    true_positives = 0
    false_negatives = 0
    matched_gt = set()

    for gt_key in gt_set:
        # 精确匹配
        if gt_key in detected_set:
            true_positives += 1
            matched_gt.add(gt_key)
        else:
            # 模糊匹配：同 section_num、risk_type 相似
            matched = _fuzzy_match(gt_key, detected_set)
            if matched:
                true_positives += 1
                matched_gt.add(gt_key)
            else:
                false_negatives += 1

    false_positives = len(detected_set) - true_positives

    # ── 计算指标 ──
    precision = true_positives / len(detected_set) if detected_set else 0.0
    recall = true_positives / len(gt_set) if gt_set else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    # ── 构建详细匹配信息 ──
    details = []
    for gt_key in gt_set:
        is_matched = _fuzzy_match(gt_key, detected_set) is not None
        details.append({
            "section_num": gt_key[0],
            "risk_type": gt_key[1],
            "detected": is_matched,
        })

    return {
        "contract_id": contract_id,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "details": details,
    }


def evaluate_all(
    all_results: list[dict],
    ground_truth_path: str,
) -> dict[str, Any]:
    """
    批量评估多份合同。

    参数：
        all_results (list)       — 每份合同的 {contract_id, risk_items} 列表
        ground_truth_path (str)  — ground_truth.json 路径

    返回：
        dict — 包含每份合同的详细指标和汇总指标
    """
    with open(ground_truth_path, "r", encoding="utf-8") as f:
        gt_data = json.load(f)

    gt_contracts = gt_data.get("contracts", {})

    per_contract = []
    total_tp = 0
    total_fp = 0
    total_fn = 0

    for result in all_results:
        cid = result["contract_id"]
        gt = gt_contracts.get(cid, {}).get("known_risks", [])

        eval_result = evaluate_single(cid, result["risk_items"], gt)
        per_contract.append(eval_result)

        total_tp += eval_result["true_positives"]
        total_fp += eval_result["false_positives"]
        total_fn += eval_result["false_negatives"]

    # ── 宏观指标 ──
    total_detected = total_tp + total_fp
    total_gt = total_tp + total_fn

    macro_precision = total_tp / total_detected if total_detected > 0 else 0.0
    macro_recall = total_tp / total_gt if total_gt > 0 else 0.0
    macro_f1 = (
        2 * macro_precision * macro_recall / (macro_precision + macro_recall)
        if (macro_precision + macro_recall) > 0
        else 0.0
    )

    return {
        "per_contract": per_contract,
        "summary": {
            "total_contracts": len(per_contract),
            "total_ground_truth_risks": total_gt,
            "total_detected_risks": total_detected,
            "true_positives": total_tp,
            "false_positives": total_fp,
            "false_negatives": total_fn,
            "precision": round(macro_precision, 3),
            "recall": round(macro_recall, 3),
            "f1": round(macro_f1, 3),
        },
    }


def print_evaluation_report(eval_result: dict) -> None:
    """格式化输出评估报告到终端"""

    summary = eval_result["summary"]

    print()
    print("=" * 70)
    print("  评估报告")
    print("=" * 70)
    print()
    print(f"  合同数量:          {summary['total_contracts']}")
    print(f"  Ground Truth 风险: {summary['total_ground_truth_risks']}")
    print(f"  Agent 检出风险:    {summary['total_detected_risks']}")
    print()
    print(f"  True Positives:    {summary['true_positives']}")
    print(f"  False Positives:   {summary['false_positives']}")
    print(f"  False Negatives:   {summary['false_negatives']}")
    print()
    print(f"  Precision (精确率): {summary['precision']:.1%}  — Agent 报的风险有多少是对的")
    print(f"  Recall (召回率):    {summary['recall']:.1%}  — 真实风险有多少被 Agent 发现")
    print(f"  F1 Score:           {summary['f1']:.1%}")
    print()

    # ── 逐合同详情 ──
    for c in eval_result["per_contract"]:
        cid = c["contract_id"]
        status = "✅" if c["f1"] >= 0.7 else ("⚠️" if c["f1"] >= 0.4 else "❌")
        print(f"  {status} {cid}: P={c['precision']:.1%}  R={c['recall']:.1%}  F1={c['f1']:.1%}  "
              f"(TP={c['true_positives']} FP={c['false_positives']} FN={c['false_negatives']})")

        # 如果有漏检，列出
        missed = [d for d in c["details"] if not d["detected"]]
        if missed:
            for m in missed:
                print(f"     漏检 → 第{m['section_num']}条 {m['risk_type']}")
    print()


def _fuzzy_match(
    gt_key: tuple[int, str],
    detected_set: set[tuple[int, str]],
) -> tuple[int, str] | None:
    """
    模糊匹配：同一个 section_num 下，risk_type 相似就算命中。

    为什么需要模糊匹配？
      ground truth 的 risk_type 标注的是 "付款条件"，
      但 agent 输出的 risk_type 可能是 "付款条件"（关键词匹配的 category）。
      实际上它们基本一致，但有少数 case 不完全相同。
      比如 gt="工期与里程碑"，agent="工期条款"。

    参数：
        gt_key (tuple)          — (section_num, risk_type)
        detected_set (set)      — Agent 输出的风险 key 集合

    返回：
        tuple | None — 匹配到的 key，没匹配到返回 None
    """
    gt_section, gt_type = gt_key

    # 先尝试精确匹配
    if gt_key in detected_set:
        return gt_key

    # 模糊匹配：
    for d_section, d_type in detected_set:
        if d_section == gt_section:
            # 检查包含关系
            if gt_type in d_type or d_type in gt_type:
                return (d_section, d_type)
            # 检查关键词重叠
            gt_words = set(gt_type)
            d_words = set(d_type)
            overlap = len(gt_words & d_words)
            if overlap >= 2:  # 至少 2 个共同字
                return (d_section, d_type)

    return None
