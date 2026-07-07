"""
LLM 直审评估 — 去掉检索层，41 类写进 system prompt，LLM 逐 clause 判。
并发 5 条，预计 112 条 ~2min，全量 2431 条 ~15-20min。
"""
import json, time, os, asyncio, re
from pathlib import Path

os.environ.pop("SSL_CERT_FILE", None)

# 加载配置
import sys; sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import config as get_config
cfg = get_config()

from openai import AsyncOpenAI

client = AsyncOpenAI(
    api_key=cfg.deepseek_api_key,
    base_url=cfg.deepseek_api_base or "https://api.deepseek.com",
)

# ── 41 CUAD 类别定义 ──
CUAD_DEFS = {
    "Document Name": "合同名称是否明确",
    "Parties": "签约双方或多方是否明确",
    "Agreement Date": "合同签署日期是否存在",
    "Effective Date": "合同生效日期是否存在",
    "Expiration Date": "合同初始期限届满日期",
    "Renewal Term": "初始期限届满后的续约条款",
    "Notice Period To Terminate Renewal": "终止续约的通知期限",
    "Governing Law": "适用哪国/州法律管辖",
    "Most Favored Nation": "第三方是否获得更优条款",
    "Non-Compete": "竞业限制条款",
    "Exclusivity": "排他性交易条款",
    "No-Solicit Of Customers": "禁止招揽客户条款",
    "Competitive Restriction Exception": "竞争限制的例外情形",
    "No-Solicit Of Employees": "禁止招揽员工条款",
    "Non-Disparagement": "禁止贬损条款",
    "Termination For Convenience": "无因终止权条款",
    "Rofr/Rofo/Rofn": "优先购买权/优先要约权/优先谈判权",
    "Change Of Control": "控制权变更终止条款",
    "Anti-Assignment": "转让需同意条款",
    "IP Ownership Assignment": "知识产权归属条款",
    "License Grant": "许可授权条款",
    "Affiliate License-Licensor": "许可方关联方许可",
    "Affiliate License-Licensee": "被许可方关联方许可",
    "Covenant Not To Sue": "不起诉承诺",
    "Non-Transferable License": "不可转让许可",
    "Cap On Liability": "责任上限条款",
    "Uncapped Liability": "无上限责任条款",
    "Indemnification": "赔偿条款",
    "Volume Restriction": "数量限制条款",
    "Payment Terms": "付款条款",
    "Audit Rights": "审计权条款",
    "Warranty Duration": "保修期限条款",
    "Insurance": "保险条款",
    "Third Party Beneficiary": "第三方受益人条款",
    "Revenue/Profit Sharing": "收入/利润分成条款",
    "Price Restrictions": "价格限制条款",
    "Minimum Commitment": "最低承诺条款",
    "Post-Termination Services": "终止后服务条款",
    "Cure Period": "补救期条款",
    "Source Code Escrow": "源代码托管条款",
    "Perpetual License": "永久许可条款",
}

CAT_NAMES = list(CUAD_DEFS.keys())

SYSTEM_PROMPT = f"""你是合同审查专家。阅读以下合同条款，判断涉及以下哪些风险类别。

## 41 个风险类别：
{chr(10).join(f"{i+1}. {cat}: {desc}" for i, (cat, desc) in enumerate(CUAD_DEFS.items()))}

## 规则：
- 逐条判断，只输出确实涉及的类别
- 从原文找到明确证据才判 YES
- 一条 clause 可能同时匹配多个类别
- 输出严格 JSON 数组，只包含匹配的类别名

## 输出格式：
["类别1", "类别2"]

只输出 JSON 数组，不要解释。"""


async def judge_clause(clause_text: str, semaphore: asyncio.Semaphore) -> list[str]:
    """单条 clause LLM 直审，返回匹配的类别列表"""
    async with semaphore:
        for attempt in range(3):
            try:
                resp = await client.chat.completions.create(
                    model="deepseek-chat",
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": clause_text[:3000]},
                    ],
                    temperature=0.0,
                    max_tokens=1024,
                    timeout=45,
                )
                raw = resp.choices[0].message.content.strip()
                # 解析 JSON 数组
                # 处理可能的 markdown 包裹
                raw = re.sub(r'```(?:json)?\s*', '', raw).strip('`').strip()
                cats = json.loads(raw)
                if isinstance(cats, list):
                    return [c for c in cats if c in CAT_NAMES]
            except Exception as e:
                if attempt < 2:
                    await asyncio.sleep(2 ** attempt)
                else:
                    print(f"  LLM ERROR after 3 attempts: {e}", flush=True)
                    return []

    return []


async def evaluate(samples: list[dict], concurrency: int = 5) -> dict:
    """并发评估所有样本"""
    semaphore = asyncio.Semaphore(concurrency)
    
    t0 = time.time()
    total = len(samples)
    
    # 创建所有任务
    tasks = [judge_clause(s["user_input"], semaphore) for s in samples]
    
    # 并发执行，带进度
    results = []
    for i, coro in enumerate(asyncio.as_completed(tasks)):
        cats = await coro
        results.append(cats)
        if (i + 1) % 20 == 0 or i == 0:
            elapsed = time.time() - t0
            done = i + 1
            rate = done / elapsed if elapsed > 0 else 0
            eta = (total - done) / rate if rate > 0 else 0
            print(f"  {done}/{total} ({elapsed:.0f}s, {rate:.1f}/s, ETA {eta:.0f}s)", flush=True)
    
    elapsed = time.time() - t0
    print(f"\n  Done in {elapsed:.0f}s ({total/elapsed:.1f} clauses/s)", flush=True)
    
    # 计算指标
    tg = tm = tr = 0  # total_gt, total_matched, total_retrieved
    details = []
    
    for i, (sample, preds) in enumerate(zip(samples, results)):
        gt = sample.get("reference_context_ids", [])
        if not gt:
            continue  # 无 GT 的跳过
        
        matched = len(set(gt) & set(preds))
        tg += len(gt)
        tm += matched
        tr += len(preds)
        
        # 错误分析
        missed = set(gt) - set(preds)
        false_pos = set(preds) - set(gt)
        if missed or false_pos:
            details.append({
                "clause_idx": i,
                "contract_id": sample.get("metadata", {}).get("contract_id", "?"),
                "section": sample.get("metadata", {}).get("section_num", "?"),
                "gt": list(gt),
                "pred": preds,
                "missed": list(missed),
                "false_positive": list(false_pos),
            })
    
    r = tm / max(1, tg)
    p = tm / max(1, tr)
    f1 = 2*r*p/(r+p) if r+p > 0 else 0
    
    return {
        "total_samples": total,
        "samples_with_gt": sum(1 for s in samples if s.get("reference_context_ids")),
        "total_gt": tg,
        "total_matched": tm,
        "total_retrieved": tr,
        "recall": r,
        "precision": p,
        "f1": f1,
        "elapsed_sec": elapsed,
        "error_details": details[:20],  # top 20 错误
    }


async def main():
    data_path = Path(__file__).parent.parent / "data" / "cuad" / "ragas_eval.jsonl"
    
    with open(data_path) as f:
        all_samples = [json.loads(line) for line in f]
    
    print(f"Loaded {len(all_samples)} clauses from CUAD")
    print(f"  With GT: {sum(1 for s in all_samples if s.get('reference_context_ids'))}")
    print(f"  Without GT: {sum(1 for s in all_samples if not s.get('reference_context_ids'))}")
    
    # ── 选择评估范围 ──
    USE_FULL = False  # 先跑 30 合同（112 条），验证通过再跑全量
    
    if USE_FULL:
        # 全量：所有有 GT 的样本（1234 条）
        samples = [s for s in all_samples if s.get("reference_context_ids")]
        print(f"\nRunning FULL evaluation on {len(samples)} clauses with GT...")
    else:
        # 快速验证：前 112 条
        samples = all_samples[:112]
        print(f"\nRunning QUICK evaluation on first {len(samples)} clauses...")
    
    concurrency = 5
    result = await evaluate(samples, concurrency=concurrency)
    
    # ── 输出 ──
    print(f"\n{'='*60}")
    print("RESULTS — LLM Direct Review (no retrieval)")
    print(f"{'='*60}")
    print(f"Samples:        {result['total_samples']}")
    print(f"With GT:        {result['samples_with_gt']}")
    print(f"Total GT cats:  {result['total_gt']}")
    print(f"Total matched:  {result['total_matched']}")
    print(f"Total retrieved:{result['total_retrieved']}")
    print(f"Time:           {result['elapsed_sec']:.0f}s")
    print(f"{'='*60}")
    print(f"Recall:    {result['recall']:.2%}")
    print(f"Precision: {result['precision']:.2%}")
    print(f"F1:        {result['f1']:.2%}")
    print(f"{'='*60}")
    
    # 对比基线
    print(f"\nBaseline (BGE-M3 + BM25 + Reranker): Recall 50.15%  F1 40.25%")
    delta_r = result['recall'] - 0.5015
    delta_f = result['f1'] - 0.4025
    print(f"LLM Direct vs Baseline:    Recall {delta_r:+.1%}  F1 {delta_f:+.1%}")
    
    # 错误样例
    if result["error_details"]:
        print(f"\nTop errors ({len(result['error_details'])} total):")
        for err in result["error_details"][:8]:
            print(f"  [{err['contract_id']} §{err['section']}]")
            print(f"    GT:       {err['gt']}")
            print(f"    Pred:     {err['pred']}")
            if err['missed']:
                print(f"    MISSED:   {err['missed']}")
            if err['false_positive']:
                print(f"    FALSE +:  {err['false_positive']}")
            print()


if __name__ == "__main__":
    asyncio.run(main())
