"""
eval_cleaned_v2.py — 合同条款检索评估 (同步版，参照原版 eval_cuad_full.py)

数据层: clauses.yaml → ClauseCleaner → ClauseEntity[] (shopkeeper 模式)
检索层: BGE-M3 Dense + BM25 + CrossEncoder Reranker → Batch LLM
"""

import json, os, re, sys, time
from pathlib import Path

os.environ.pop("SSL_CERT_FILE", None)
os.environ['HF_HUB_OFFLINE'] = '1'

import numpy as np
from dotenv import load_dotenv
load_dotenv(str(Path(__file__).parent.parent / ".env"))

from FlagEmbedding import BGEM3FlagModel
from sentence_transformers import CrossEncoder
from openai import OpenAI
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from clause_cleaner import ClauseCleaner
from clause_entity import ClauseEntity

PROJECT_ROOT = Path(__file__).parent.parent
CONFIG_PATH = PROJECT_ROOT / "data" / "clauses.yaml"

# ═══════════════════════════════════════════════════════════
# Step 1: 数据桥接
# ═══════════════════════════════════════════════════════════
print("=" * 60)
print("STEP 1: ClauseCleaner — load → normalize → enrich → validate")
print("=" * 60)

cleaner = ClauseCleaner()
entities = cleaner.build(CONFIG_PATH)
stats = cleaner.stats()
print(f"  条款:{stats['total_clauses']} 别名:{stats['total_aliases']} "
      f"关键词:{stats['total_keywords']} 向量点:{stats['total_vector_points']}")
print(f"  类别:{stats['categories']}")

# ═══════════════════════════════════════════════════════════
# Step 2: 构建检索器
# ═══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 2: BGE-M3 + BM25 + BGE-Reranker")
print("=" * 60)

cat_names = [e.name for e in entities]
n_cats = len(entities)

# BGE-M3
print("Loading BGE-M3...", flush=True)
bge = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True, local_files_only=True)

desc_texts = []
desc_entity_map = []
for e in entities:
    desc_texts.append(f"{e.name}: {e.rich_desc}")
    desc_entity_map.append(e.name)
    for alias in e.aliases:
        desc_texts.append(f"{e.name} (aka {alias}): {e.rich_desc}")
        desc_entity_map.append(e.name)
    if e.keywords:
        kw = ' '.join(e.keywords[:8])
        desc_texts.append(f"{e.name}: {e.short_desc}. Keywords: {kw}")
        desc_entity_map.append(e.name)

print(f"  Encoding {len(desc_texts)} points...", flush=True)
cat_embs = bge.encode(desc_texts, batch_size=64,
    return_dense=True, return_sparse=False, return_colbert_vecs=False)["dense_vecs"]
print(f"  Done. Shape={cat_embs.shape} ({len(desc_texts)/n_cats:.1f} pts/clause)", flush=True)

# BM25
bm25_docs = [
    Document(page_content=f"{e.name}: {e.short_desc}\nKeywords: {' '.join(e.keywords)}",
             metadata={"category": e.name})
    for e in entities
]
bm25 = BM25Retriever.from_documents(bm25_docs, k=20)
print(f"  BM25: {len(bm25_docs)} docs", flush=True)

# Reranker
print("Loading BGE-Reranker-v2-m3...", flush=True)
reranker = CrossEncoder("BAAI/bge-reranker-v2-m3", local_files_only=True)
print(f"  Done", flush=True)

# LLM Judge (OpenAI 直接调用，不用 langchain-deepseek)
print("Loading DeepSeek...", flush=True)
llm = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY", ""),
    base_url=os.environ.get("DEEPSEEK_API_BASE", "https://api.deepseek.com"),
)
print(f"  Done", flush=True)

# ═══════════════════════════════════════════════════════════
# Step 3: 评估
# ═══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 3: Eval — BGE-M3 dense → Ensemble → Reranker → Batch LLM")
print("=" * 60)

entity_map = {e.name: e for e in entities}
cuads = {}
for e in entities:
    cuads[e.name] = e.short_desc

with open(PROJECT_ROOT / "data" / "cuad" / "CUADv1.json") as f:
    cuad = json.load(f)

TEST = 30
tp = fp = fn = 0
tg = td = 0
t0 = time.time()

print(f"  {TEST} contracts\n", flush=True)

for i in range(TEST):
    ex = cuad["data"][i]
    # Split contract into clauses
    all_cl = []
    for p in ex["paragraphs"]:
        ctx = p["context"]
        cl = re.split(r'\n(?=(?:SECTION|ARTICLE)\s+\d+|[A-Z][A-Z\s]{5,}:|\d+\.\s+[A-Z])', ctx)
        if len(cl) <= 2:
            cl = re.split(r'\n\s*\n', ctx)
        cl = [c.strip() for c in cl if len(c.strip()) > 80]
        if not cl:
            cl = [ctx[:1200]]
        all_cl.extend(cl)
    if not all_cl:
        continue

    # BGE-M3 batch encode all clauses
    q_embs = bge.encode(all_cl, batch_size=64,
        return_dense=True, return_sparse=False, return_colbert_vecs=False)["dense_vecs"]
    scores = q_embs @ cat_embs.T  # (n_clauses, n_points)

    detected = set()
    for ci, clause in enumerate(all_cl):
        # Dense: aggregate by entity → top-20
        entity_scores = {}
        for pi, ename in enumerate(desc_entity_map):
            s = float(scores[ci][pi])
            if ename not in entity_scores or s > entity_scores[ename]:
                entity_scores[ename] = s
        top20 = [n for n, _ in sorted(entity_scores.items(), key=lambda x: -x[1])[:20]]

        # BM25 supplement
        for d in bm25.invoke(clause):
            cn = d.metadata["category"]
            if cn not in top20:
                top20.append(cn)
        top20 = top20[:20]

        # CrossEncoder rerank → top-8
        if len(top20) <= 8:
            ranked = top20
        else:
            pairs = [
                (clause, f"{cat}: {entity_map[cat].rich_desc}" if cat in entity_map else cat)
                for cat in top20
            ]
            rs = reranker.predict(pairs)
            if not isinstance(rs, list):
                rs = [rs]
            ranked = [top20[i] for i in sorted(range(len(rs)), key=lambda x: rs[x], reverse=True)[:8]]

        # Batch LLM judge (OpenAI 格式)
        if ranked:
            cand_text = "\n".join(
                f"[{j+1}] {name}: {entity_map[name].rich_desc}"
                if name in entity_map else f"[{j+1}] {name}"
                for j, name in enumerate(ranked)
            )
            try:
                r = llm.chat.completions.create(
                    model="deepseek-chat",
                    messages=[{"role":"user","content":(
                        f"Contract expert. Which categories apply?\n"
                        f"## Clause\n{clause[:1200]}\n"
                        f"## Candidates\n{cand_text}\n"
                        f'Output ONLY: ["1:YES","2:NO","3:YES"]'
                    )}],
                    temperature=0.0,
                    max_tokens=256,
                )
                content = r.choices[0].message.content
                m = re.search(r'\[(.*?)\]', content, re.DOTALL)
                if m:
                    for x in m.group(1).split(","):
                        p = x.strip().strip('"').split(":")
                        if len(p) == 2 and p[1].strip().upper() == "YES":
                            try:
                                idx = int(p[0].strip()) - 1
                                if 0 <= idx < len(ranked):
                                    detected.add(ranked[idx])
                            except:
                                pass
            except Exception as e:
                print(f"  Judge error: {e}", flush=True)

    # Ground truth
    gt = set()
    for p in ex["paragraphs"]:
        for q in p["qas"]:
            cat = q["question"].split('"')[1] if '"' in q["question"] else ""
            if cat in cuads and q["answers"] and not q.get("is_impossible", False):
                gt.add(cat)

    ti = len(detected & gt)
    fi = len(detected - gt)
    ni = len(gt - detected)
    tp += ti; fp += fi; fn += ni
    tg += len(gt); td += len(detected)

    if i < 5 or i % 5 == 0:
        elapsed = time.time() - t0
        pct = int((i + 1) / TEST * 100)
        print(f"  [{pct:2d}%] {ex['title'][:40]} | GT:{len(gt)} Det:{len(detected)} "
              f"TP:{ti} FP:{fi} FN:{ni} | {elapsed:.0f}s", flush=True)

elapsed = time.time() - t0
p = tp / td if td > 0 else 0
r = tp / tg if tg > 0 else 0
f1 = 2 * p * r / (p + r) if p + r > 0 else 0

print(f"\n{'='*60}")
print(f"RESULTS ({TEST} contracts, {elapsed:.0f}s)")
print(f"{'='*60}")
print(f"  GT:{tg}  Det:{td}  TP:{tp}  FP:{fp}  FN:{fn}")
print(f"  Precision: {p:.1%}")
print(f"  Recall:    {r:.1%}")
print(f"  F1:        {f1:.1%}")
print(f"{'='*60}")
print(f"\n  基线(原版 eval_cuad_full.py): P:66.1% R:51.3% F1:57.73%")
print(f"  Cleaned v2:                   P:{p:.1%} R:{r:.1%} F1:{f1:.1%}")
