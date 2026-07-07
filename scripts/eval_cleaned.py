"""
eval_cleaned.py — 合同条款检索评估 (数据清理版)

改造点 (对照 shopkeeper-agent 模式)：
  旧: DESC_SHORT / DESC_RICH 硬编码在脚本里
  新: ClauseCleaner.build() → ClauseEntity list → 自动生成检索文档

  旧: 每个 eval 脚本重复定义 CUAD dict
  新: 统一从 clauses.yaml 加载，经 ClauseCleaner 清理后使用

  旧: 短描述和富描述手工维护，不一致
  新: ClauseCleaner 自动 normalize + enrich + validate

Pipeline:
  clauses.yaml → ClauseCleaner → ClauseEntity[] → BM25+Dense → LLM → RAGAS
"""

import asyncio, json, os, re, sys, time
from pathlib import Path

os.environ.pop("SSL_CERT_FILE", None)
os.environ['HF_HUB_OFFLINE'] = '1'

import numpy as np
import torch
from dotenv import load_dotenv
load_dotenv(str(Path(__file__).parent.parent / ".env"))

from openai import AsyncOpenAI
from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever

# ═══════════════════════════════════════════════════════
# 导入改造后的数据层
# ═══════════════════════════════════════════════════════
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from clause_cleaner import ClauseCleaner
from clause_entity import ClauseEntity

PROJECT_ROOT = Path(__file__).parent.parent
CONFIG_PATH = PROJECT_ROOT / "data" / "clauses.yaml"
EVAL_PATH = PROJECT_ROOT / "data" / "cuad" / "ragas_eval.jsonl"


client = AsyncOpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY", ""),
    base_url=os.environ.get("DEEPSEEK_API_BASE", "https://api.deepseek.com"),
)


# ═══════════════════════════════════════════════════════
# 改造后的检索器: 数据来自 ClauseCleaner 而非硬编码 dict
# ═══════════════════════════════════════════════════════

class CleanedRetriever:
    """参照 shopkeeper: 数据和检索逻辑分离

    数据流: clauses.yaml → ClauseCleaner → ClauseEntity[] → 检索器

    不再硬编码 DESC_SHORT / DESC_RICH，而是从 ClauseEntity 的
    short_doc 和 rich_doc 属性自动生成 BM25 和 Dense 的文档。
    """

    def __init__(self, entities: list[ClauseEntity], model_name: str = "Qwen/Qwen3-Embedding-4B"):
        self.entities = entities
        self.cat_names = [e.name for e in entities]

        # BM25: 用 short_doc (短描述) 做 sparse retrieval
        self.bm25_docs = [
            Document(page_content=e.short_doc, metadata={"category": e.name})
            for e in entities
        ]
        self.bm25 = BM25Retriever.from_documents(self.bm25_docs, k=20)

        # Dense: 用 rich_doc (富描述) 做 dense retrieval
        print(f"Loading {model_name}...", flush=True)
        self.model = SentenceTransformer(
            model_name, device='cuda',
        )
        dim = self.model.get_sentence_embedding_dimension()
        print(f"  Dim={dim} | {len(entities)} documents", flush=True)

        # ★ 改造核心: 不只是 name:desc，而是所有别名也生成向量点
        # 参照 shopkeeper: 一个字段 = name + desc + alias × N = 多个向量点
        self.desc_texts = []
        self.desc_entity_map = []  # 每个向量点对应哪个 entity

        for entity in entities:
            # 主描述
            self.desc_texts.append(entity.rich_doc)
            self.desc_entity_map.append(entity.name)
            # 别名 (每个别名独立向量点)
            for alias in entity.aliases:
                self.desc_texts.append(f"{entity.name} (aka {alias}): {entity.rich_desc}")
                self.desc_entity_map.append(entity.name)
            # 关键词组合
            if entity.keywords:
                self.desc_texts.append(f"{entity.name} keywords: {' '.join(entity.keywords)}")
                self.desc_entity_map.append(entity.name)

        print(f"  Total vector points: {len(self.desc_texts)} "
              f"(avg {len(self.desc_texts)/len(entities):.1f} per clause)", flush=True)

        self.desc_embs = self.model.encode(
            self.desc_texts, normalize_embeddings=True, show_progress_bar=False
        )

    def retrieve(self, query: str, top_n: int = 20) -> list[str]:
        """纯 Dense 召回 — 每个 entity 取最高分的那个点"""
        q_emb = self.model.encode(
            [query[:2000]], normalize_embeddings=True, show_progress_bar=False
        )[0]
        scores = q_emb @ self.desc_embs.T

        # 按 entity 聚合: 同一个 entity 多个点 → 取最高分
        entity_best_score: dict[str, float] = {}
        for i, entity_name in enumerate(self.desc_entity_map):
            s = float(scores[i])
            if entity_name not in entity_best_score or s > entity_best_score[entity_name]:
                entity_best_score[entity_name] = s

        # 排序
        sorted_entities = sorted(entity_best_score.items(), key=lambda x: -x[1])
        return [name for name, _ in sorted_entities[:top_n]]


# ═══════════════════════════════════════════════════════
# LLM 判断 (同原版，不受改造影响)
# ═══════════════════════════════════════════════════════

SYSTEM_PROMPT = """你是一个合同审查专家。你的任务是判断给定的合同文本是否包含指定的条款类别。

## 规则：
- 你必须从合同的原文中找到明确的措辞证据，才能判定为 YES。
- 如果合同中没有该条款的明确文字，判定为 NO。
- 不要猜测、不要推理、不要根据"应该有"来判断。
- 如果你不确定，判定为 NO。

## 输出格式（严格 JSON）：
{"found": true/false, "evidence": "合同原文中支持判断的关键句子（不超过50个字）"}

只输出 JSON，不要任何解释。"""


# ═══════════════════════════════════════════════════════
# 获取 rich_desc (从 ClauseCleaner 产出的实体中)
# ═══════════════════════════════════════════════════════

def _get_rich_descs(entities: list[ClauseEntity]) -> dict[str, str]:
    """从实体列表中提取 rich_desc 映射"""
    return {e.name: e.rich_desc for e in entities}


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


# ═══════════════════════════════════════════════════════
# 评估主流程
# ═══════════════════════════════════════════════════════

async def evaluate(
    retriever: CleanedRetriever,
    entities: list[ClauseEntity],
    samples: list[dict],
    top_n: int = 20,
    concurrency: int = 5,
) -> dict:
    semaphore = asyncio.Semaphore(concurrency)
    rich_descs = _get_rich_descs(entities)

    t0 = time.time()
    total = len(samples)

    # ── 阶段一：Dense 召回 ──
    print(f"Stage 1: Multi-point Dense → top-{top_n}...", flush=True)
    t1 = time.time()
    all_candidates = []
    for i, s in enumerate(samples):
        candidates = retriever.retrieve(s["user_input"], top_n=top_n)
        all_candidates.append(candidates)
        if (i + 1) % 20 == 0 or i == 0:
            print(f"  {i+1}/{total} ({time.time()-t1:.1f}s)", flush=True)

    stage1_time = time.time() - t1
    print(f"  Stage 1 done in {stage1_time:.1f}s", flush=True)

    # Stage 1 召回上限
    stage1_tg = stage1_tm = 0
    for s, cand in zip(samples, all_candidates):
        gt = s.get("reference_context_ids", [])
        if gt:
            stage1_tg += len(gt)
            stage1_tm += len(set(gt) & set(cand))
    if stage1_tg > 0:
        print(f"  Stage 1 recall ceiling: {stage1_tm}/{stage1_tg} = {stage1_tm/stage1_tg:.1%}", flush=True)

    # ── 阶段二：逐类 LLM 判断 ──
    print(f"\nStage 2: {top_n} calls/sample, {total * top_n} total...", flush=True)

    tasks = []
    for sample_idx, (sample, candidates) in enumerate(zip(samples, all_candidates)):
        for cat in candidates:
            desc = rich_descs.get(cat, cat)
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
    for sample, preds in zip(samples, results):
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


# ═══════════════════════════════════════════════════════
# 主入口
# ═══════════════════════════════════════════════════════

async def main():
    # ── Step 1: 数据桥接 — 参照 shopkeeper build() 模式 ──
    print("=" * 60)
    print("STEP 1: ClauseCleaner — load → normalize → enrich → validate")
    print("=" * 60)
    cleaner = ClauseCleaner()
    entities = cleaner.build(CONFIG_PATH)

    stats = cleaner.stats()
    print(f"\n数据统计:")
    print(f"  条款数:     {stats['total_clauses']}")
    print(f"  别名总数:   {stats['total_aliases']}")
    print(f"  关键词总数: {stats['total_keywords']}")
    print(f"  向量点总数: {stats['total_vector_points']}")
    print(f"  类别分布:   {stats['categories']}")
    print(f"  预警:       {stats['warnings']}")
    print()

    # ── Step 2: 加载评估数据 ──
    with open(EVAL_PATH) as f:
        all_samples = [json.loads(line) for line in f]
    print(f"Loaded {len(all_samples)} clauses from ragas_eval.jsonl")

    # ── Step 3: 初始化检索器 (数据来自 ClauseCleaner) ──
    print()
    print("=" * 60)
    print("STEP 2: 初始化检索器 (数据来自 ClauseCleaner)")
    print("=" * 60)
    model_name = "models/Qwen3-Embedding-4B"
    retriever = CleanedRetriever(entities, model_name=model_name)

    # ── Step 4: 跑评估 ──
    samples = all_samples[:30]
    print(f"\nRunning on {len(samples)} clauses...")
    print()
    print("=" * 60)
    print("STEP 3: 两段式评估")
    print("=" * 60)

    result = await evaluate(retriever, entities, samples, top_n=20, concurrency=5)

    print(f"\n{'='*60}")
    print("RESULTS — Cleaned Data (ClauseCleaner Pipeline)")
    print(f"  改造: clauses.yaml → ClauseCleaner → ClauseEntity → 检索")
    print(f"{'='*60}")
    print(f"Stage 1 ceiling:  {result['stage1_ceiling']:.1%}")
    print(f"Recall:           {result['recall']:.2%}")
    print(f"Precision:        {result['precision']:.2%}")
    print(f"F1:               {result['f1']:.2%}")
    print(f"Time:             {result['elapsed_sec']:.0f}s")
    print(f"Total GT:         {result['total_gt']}")
    print(f"Matched:          {result['matched']}")
    print(f"Retrieved:        {result['retrieved']}")
    print(f"{'='*60}")
    print(f"\nBaseline:  方案A 40.25% | 方案C(v1) 57.73%")
    print(f"Cleaned:   {result['f1']:.2%}")


if __name__ == "__main__":
    asyncio.run(main())
