"""
两段式 v2 — BGE-M3 (rich desc) + BM25 (short desc) 混合召回 → LLM 逐类判断
"""
import json, time, os, asyncio, re
from pathlib import Path

os.environ.pop("SSL_CERT_FILE", None)
os.environ['HF_HUB_OFFLINE'] = '1'

import sys
from pathlib import Path

import torch
import numpy as np
from dotenv import load_dotenv
load_dotenv(str(Path(__file__).parent.parent / ".env"))

from openai import AsyncOpenAI
from sentence_transformers import SentenceTransformer

# LangChain 标准库 — 不手写检索
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever

client = AsyncOpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY", ""),
    base_url=os.environ.get("DEEPSEEK_API_BASE", "https://api.deepseek.com"),
)

# ═══════════════════════════════════════════════════════════════
# 两套描述：短英文 (BM25) + 长中英 (BGE-M3)
# ═══════════════════════════════════════════════════════════════
DESC_SHORT = {  # CUAD 原始格式 → BM25 精确匹配
    "Document Name": "The name of the agreement",
    "Parties": "The parties to the agreement",
    "Agreement Date": "The date the agreement was signed",
    "Effective Date": "The effective date of the agreement",
    "Expiration Date": "The expiration date of the agreement",
    "Renewal Term": "Renewal term of the agreement",
    "Notice Period To Terminate Renewal": "Notice period to terminate renewal",
    "Governing Law": "Governing law of the agreement",
    "Most Favored Nation": "Most favored nation clause",
    "Non-Compete": "Non-compete clause",
    "Exclusivity": "Exclusivity clause",
    "No-Solicit Of Customers": "No-solicit of customers clause",
    "Competitive Restriction Exception": "Competitive restriction exception",
    "No-Solicit Of Employees": "No-solicit of employees clause",
    "Non-Disparagement": "Non-disparagement clause",
    "Termination For Convenience": "Termination for convenience",
    "Rofr/Rofo/Rofn": "Right of first refusal, first offer, or first negotiation",
    "Change Of Control": "Change of control clause",
    "Anti-Assignment": "Anti-assignment clause",
    "IP Ownership Assignment": "IP ownership assignment",
    "License Grant": "License grant",
    "Affiliate License-Licensor": "Affiliate license of licensor",
    "Affiliate License-Licensee": "Affiliate license of licensee",
    "Covenant Not To Sue": "Covenant not to sue",
    "Non-Transferable License": "Non-transferable license",
    "Cap On Liability": "Cap on liability",
    "Uncapped Liability": "Uncapped liability",
    "Indemnification": "Indemnification",
    "Volume Restriction": "Volume restriction",
    "Payment Terms": "Payment terms",
    "Audit Rights": "Audit rights",
    "Warranty Duration": "Warranty duration",
    "Insurance": "Insurance",
    "Third Party Beneficiary": "Third party beneficiary",
    "Revenue/Profit Sharing": "Revenue or profit sharing",
    "Price Restrictions": "Price restrictions",
    "Minimum Commitment": "Minimum commitment",
    "Post-Termination Services": "Post-termination services",
    "Cure Period": "Cure period",
    "Source Code Escrow": "Source code escrow",
    "Perpetual License": "Perpetual license",
}

DESC_RICH = {  # 中英混合增强描述 → BGE-M3 语义匹配
    "Document Name": (
        "合同名称。协议的正式标题，通常在文档第一行或标题块。"
        "The formal title of this agreement. Found in the document header, first line, or title block. "
        "Examples: Master Services Agreement, Software License Agreement, Distribution Agreement."
    ),
    "Parties": (
        "签约各方。出现在合同开头的序言部分。Look for: by and between Party A and Party B. "
        "The parties entering into this agreement. Found in the preamble after 'by and between', 'entered into by'."
    ),
    "Agreement Date": (
        "合同签署日期。Look for: dated as of, made this day of, effective as of, signature block dates."
    ),
    "Effective Date": (
        "合同生效日期。Look for: effective as of, shall commence on, takes effect on. "
        "May differ from the signing date. The date when agreement terms become legally effective."
    ),
    "Expiration Date": (
        "合同到期日期。Look for: shall expire on, terminates on, initial term of X years ending, continue until."
    ),
    "Renewal Term": (
        "自动续约条款。Look for: automatically renew, successive terms of, renewal periods, extend for additional terms."
    ),
    "Notice Period To Terminate Renewal": (
        "终止续约的通知期限。Look for: written notice of non-renewal, X days prior to expiration."
    ),
    "Governing Law": (
        "管辖法律条款。规定合同受哪个州/国家的法律管辖。"
        "Look for: governed by the laws of, construed in accordance with, subject to Delaware law, New York law."
    ),
    "Most Favored Nation": (
        "最惠客户条款(MFN)。保证一方获得的条件不低于任何第三方。"
        "Look for: most favored nation, most favored customer, MFN, no less favorable than, pricing parity, terms no worse than."
    ),
    "Non-Compete": (
        "竞业限制条款。禁止一方从事竞争性活动。"
        "Look for: shall not compete, prohibited from competing, refrain from engaging in competitive activities, non-competition."
    ),
    "Exclusivity": (
        "排他性交易条款。Look for: exclusive rights, sole distributor, shall not purchase from others, exclusive supplier."
    ),
    "No-Solicit Of Customers": (
        "禁止招揽客户条款。Look for: shall not solicit customers, no solicitation of clients."
    ),
    "Competitive Restriction Exception": (
        "竞争限制例外情形。Look for: notwithstanding the foregoing, shall not apply to, exception to."
    ),
    "No-Solicit Of Employees": (
        "禁止招揽员工条款。Look for: shall not hire employees, no solicitation of personnel, non-solicitation of employees."
    ),
    "Non-Disparagement": (
        "禁止贬损条款。Look for: shall not disparage, refrain from negative comments, no public criticism."
    ),
    "Termination For Convenience": (
        "无因终止权条款。Look for: terminate for convenience, terminate without cause, terminate at will, upon X days notice."
    ),
    "Rofr/Rofo/Rofn": (
        "优先购买权/优先要约权/优先谈判权。Look for: right of first refusal, right of first offer, ROFR, ROFO, ROFN."
    ),
    "Change Of Control": (
        "控制权变更条款。Look for: change of control, merger or acquisition, transfer of ownership, change in controlling interest."
    ),
    "Anti-Assignment": (
        "禁止转让条款。Look for: shall not assign, may not transfer, assignment prohibited, without prior written consent."
    ),
    "IP Ownership Assignment": (
        "知识产权归属条款。Look for: intellectual property, IP ownership, all rights title and interest, work made for hire, assigns all IP."
    ),
    "License Grant": (
        "许可授权条款。Look for: grants a license, hereby grants, non-exclusive license, right to use, licensed to."
    ),
    "Affiliate License-Licensor": (
        "许可方关联方许可。Look for: affiliates of licensor, licensor and its affiliates."
    ),
    "Affiliate License-Licensee": (
        "被许可方关联方许可。Look for: affiliates of licensee, licensee and its affiliates, may sublicense to affiliates."
    ),
    "Covenant Not To Sue": (
        "不起诉承诺条款。Look for: covenant not to sue, agrees not to assert, shall not bring any action, release of claims."
    ),
    "Non-Transferable License": (
        "不可转让许可条款。Look for: non-transferable, may not sublicense, personal to licensee, cannot be assigned."
    ),
    "Cap On Liability": (
        "责任上限条款。限制最高赔偿金额。Look for: liability shall not exceed, cap on liability, maximum aggregate liability."
    ),
    "Uncapped Liability": (
        "无上限责任条款。Look for: no limit shall apply, liability shall be unlimited, cap shall not apply to."
    ),
    "Indemnification": (
        "赔偿/补偿条款。Look for: indemnify and hold harmless, shall indemnify, defend indemnify and hold harmless."
    ),
    "Volume Restriction": (
        "数量限制条款。Look for: minimum volume, maximum quantity, volume commitment."
    ),
    "Payment Terms": (
        "付款条款。Look for: payment shall be made, due within X days, net 30, invoice, shall pay."
    ),
    "Audit Rights": (
        "审计权条款。Look for: right to audit, shall have the right to inspect, audit rights, books and records."
    ),
    "Warranty Duration": (
        "保修期限条款。Look for: warranty period, warrants for a period of, X-month warranty."
    ),
    "Insurance": (
        "保险条款。Look for: shall maintain insurance, insurance coverage, general liability."
    ),
    "Third Party Beneficiary": (
        "第三方受益人条款。Look for: third party beneficiary, intended beneficiary, no third party beneficiaries."
    ),
    "Revenue/Profit Sharing": (
        "收入/利润分成条款。Look for: revenue share, profit sharing, share of revenue, royalty."
    ),
    "Price Restrictions": (
        "价格限制条款。Look for: price shall not exceed, minimum resale price, pricing restrictions."
    ),
    "Minimum Commitment": (
        "最低承诺条款。Look for: minimum commitment, minimum purchase, minimum spend, take or pay."
    ),
    "Post-Termination Services": (
        "终止后过渡服务条款。Look for: post-termination, transition services, survival of obligations."
    ),
    "Cure Period": (
        "补救期条款。Look for: cure period, opportunity to cure, within X days to cure."
    ),
    "Source Code Escrow": (
        "源代码托管条款。Look for: source code escrow, escrow agent, deposit of source code."
    ),
    "Perpetual License": (
        "永久许可条款。Look for: perpetual license, perpetual right, license in perpetuity, irrevocable license."
    ),
}

CAT_NAMES = list(DESC_SHORT.keys())


# ═══════════════════════════════════════════════════════════════
# 阶段一：BGE-M3 + BM25 混合召回（LangChain EnsembleRetriever）
# ═══════════════════════════════════════════════════════════════

class HybridRetriever:
    """Dense + BM25 混合召回"""
    
    def __init__(self, model_name: str = "Qwen/Qwen3-Embedding-4B"):
        # BM25: 短英文描述
        self.bm25_docs = [
            Document(page_content=desc, metadata={"category": cat})
            for cat, desc in DESC_SHORT.items()
        ]
        self.bm25 = BM25Retriever.from_documents(self.bm25_docs, k=20)
        
        # Dense: 选择嵌入模型
        print(f"Loading {model_name}...", flush=True)
        self.model = SentenceTransformer(
            model_name, device='cuda',
        )
        print(f"  Dim={self.model.get_sentence_embedding_dimension()}", flush=True)
        
        # Dense retriever（自定义 — LangChain 没有原生的 SentenceTransformer retriever）
        self.desc_texts = [f"{cat}: {desc}" for cat, desc in DESC_RICH.items()]
        self.desc_embs = self.model.encode(
            self.desc_texts, normalize_embeddings=True, show_progress_bar=False
        )
    
    def retrieve(self, query: str, top_n: int = 20) -> list[str]:
        """纯 Dense 召回"""
        q_emb = self.model.encode(
            [query[:2000]], normalize_embeddings=True, show_progress_bar=False
        )[0]
        scores = q_emb @ self.desc_embs.T
        dense_order = np.argsort(-scores)
        return [CAT_NAMES[i] for i in dense_order[:top_n]]


# ═══════════════════════════════════════════════════════════════
# 阶段二：逐类 LLM 判断
# ═══════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """你是一个合同审查专家。你的任务是判断给定的合同文本是否包含指定的条款类别。

## 规则：
- 你必须从合同的原文中找到明确的措辞证据，才能判定为 YES。
- 如果合同中没有该条款的明确文字，判定为 NO。
- 不要猜测、不要推理、不要根据"应该有"来判断。
- 如果你不确定，判定为 NO。

## 输出格式（严格 JSON）：
{"found": true/false, "evidence": "合同原文中支持判断的关键句子（不超过50个字）"}

只输出 JSON，不要任何解释。"""


async def judge_one_clause(
    contract_text: str, clause_name: str, clause_desc: str, semaphore: asyncio.Semaphore
) -> dict:
    user_msg = f"""## 待判断类别
**{clause_name}**: {clause_desc}

## 合同文本
{contract_text[:3000]}"""

    async with semaphore:
        for attempt in range(3):
            try:
                resp = await client.chat.completions.create(
                    model="deepseek-chat",
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                    temperature=0.0,
                    max_tokens=256,
                    timeout=60,
                )
                raw = resp.choices[0].message.content.strip()
                raw = re.sub(r'```(?:json)?\s*', '', raw).strip('`').strip()
                result = json.loads(raw)
                if isinstance(result, dict) and "found" in result:
                    return result
                return {"found": False, "evidence": f"BAD_FORMAT: {raw[:100]}"}
            except json.JSONDecodeError:
                if attempt < 2:
                    await asyncio.sleep(2 ** attempt)
                else:
                    return {"found": False, "evidence": f"JSON_ERR: {raw[:100]}"}
            except Exception as e:
                if attempt < 2:
                    await asyncio.sleep(2 ** attempt)
                else:
                    return {"found": False, "evidence": f"ERROR: {e}"}
    return {"found": False, "evidence": "max retries"}


async def evaluate(retriever: HybridRetriever, samples: list[dict], top_n: int = 20, concurrency: int = 5) -> dict:
    semaphore = asyncio.Semaphore(concurrency)
    
    t0 = time.time()
    total = len(samples)
    
    # ── 阶段一：混合召回 ──
    print(f"Stage 1: BGE-M3 pure dense → top-{top_n}...", flush=True)
    t1 = time.time()
    all_candidates = []
    for i, s in enumerate(samples):
        candidates = retriever.retrieve(s["user_input"], top_n=top_n)
        all_candidates.append(candidates)
        if (i + 1) % 20 == 0 or i == 0:
            print(f"  {i+1}/{total} ({time.time()-t1:.1f}s)", flush=True)
    
    stage1_time = time.time() - t1
    print(f"  Stage 1 done in {stage1_time:.1f}s", flush=True)
    
    # 一阶段召回上限
    stage1_tg = stage1_tm = 0
    for i, (s, cand) in enumerate(zip(samples, all_candidates)):
        gt = s.get("reference_context_ids", [])
        if gt:
            stage1_tg += len(gt)
            stage1_tm += len(set(gt) & set(cand))
    if stage1_tg > 0:
        print(f"  Stage 1 recall ceiling: {stage1_tm}/{stage1_tg} = {stage1_tm/stage1_tg:.1%}", flush=True)
    
    # ── 阶段二：逐类 LLM ──
    print(f"\nStage 2: {top_n} calls/sample, {total * top_n} total...", flush=True)
    
    tasks = []
    for sample_idx, (sample, candidates) in enumerate(zip(samples, all_candidates)):
        for cat in candidates:
            desc = DESC_RICH[cat]
            task = asyncio.create_task(
                judge_one_clause(sample["user_input"][:2000], cat, desc, semaphore)
            )
            tasks.append((task, sample_idx, cat))
    
    results_per_sample = [set() for _ in range(total)]
    completed = 0
    for task, sample_idx, cat in tasks:
        result = await task
        if result.get("found"):
            results_per_sample[sample_idx].add(cat)
        completed += 1
        elapsed = time.time() - t0
        if completed % 30 == 0 or completed == 1:
            rate = completed / elapsed if elapsed > 0 else 0
            eta = (len(tasks) - completed) / rate if rate > 0 else 0
            print(f"  {completed}/{len(tasks)} calls ({elapsed:.0f}s, {rate:.1f}/s, ETA {eta:.0f}s)", flush=True)
    
    results = [list(s) for s in results_per_sample]
    elapsed = time.time() - t0
    
    # ── 指标 ──
    tg = tm = tr = 0
    for i, (sample, preds) in enumerate(zip(samples, results)):
        gt = sample.get("reference_context_ids", [])
        if not gt:
            continue
        matched = len(set(gt) & set(preds))
        tg += len(gt)
        tm += matched
        tr += len(preds)
    
    r = tm / max(1, tg)
    p = tm / max(1, tr)
    f1 = 2*r*p/(r+p) if r+p > 0 else 0
    
    return {
        "samples": total,
        "with_gt": sum(1 for s in samples if s.get("reference_context_ids")),
        "total_gt": tg, "matched": tm, "retrieved": tr,
        "recall": r, "precision": p, "f1": f1,
        "elapsed_sec": elapsed, "stage1_sec": stage1_time,
        "llm_calls": len(tasks), "top_n": top_n,
        "stage1_ceiling": stage1_tm/stage1_tg if stage1_tg else 0,
    }


async def main():
    data_path = Path(__file__).parent.parent / "data" / "cuad" / "ragas_eval.jsonl"
    with open(data_path) as f:
        all_samples = [json.loads(line) for line in f]
    
    print(f"Loaded {len(all_samples)} clauses")
    
    model_name = "models/Qwen3-Embedding-4B"
    retriever = HybridRetriever(model_name=model_name)
    
    samples = all_samples[:30]
    print(f"\nRunning on {len(samples)} clauses...")
    
    result = await evaluate(retriever, samples, top_n=20, concurrency=5)
    
    print(f"\n{'='*60}")
    print("RESULTS — Hybrid (BM25 + BGE-M3) → DeepSeek Reasoner")
    print(f"{'='*60}")
    print(f"Stage 1 ceiling:  {result['stage1_ceiling']:.1%}")
    print(f"Recall:           {result['recall']:.2%}")
    print(f"Precision:        {result['precision']:.2%}")
    print(f"F1:               {result['f1']:.2%}")
    print(f"Time:             {result['elapsed_sec']:.0f}s")
    print(f"{'='*60}")
    print(f"\nBaseline:  方案A 40.25% | 方案C(v1) 57.73%")


if __name__ == "__main__":
    asyncio.run(main())
