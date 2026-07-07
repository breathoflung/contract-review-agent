"""
对比 BGE-M3 vs Legal-BERT 的 dense retrieval 效果
Legal-BERT 用 mean pooling + 余弦相似度
"""
import json, time, os, sys, numpy as np

os.environ.pop("SSL_CERT_FILE", None)
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

CUAD = {
    "Document Name":"The name","Parties":"Parties","Agreement Date":"Date",
    "Effective Date":"Effective","Expiration Date":"Expiration","Renewal Term":"Renewal",
    "Notice Period To Terminate Renewal":"Notice","Governing Law":"Governing law",
    "Most Favored Nation":"MFN","Non-Compete":"Non-compete","Exclusivity":"Exclusivity",
    "No-Solicit Of Customers":"No-solicit customers","Competitive Restriction Exception":"Exception",
    "No-Solicit Of Employees":"No-solicit employees","Non-Disparagement":"Non-disparagement",
    "Termination For Convenience":"Termination","Rofr/Rofo/Rofn":"ROFR",
    "Change Of Control":"Change of control","Anti-Assignment":"Anti-assignment",
    "IP Ownership Assignment":"IP ownership","License Grant":"License",
    "Affiliate License-Licensor":"Affiliate licensor","Affiliate License-Licensee":"Affiliate licensee",
    "Covenant Not To Sue":"Covenant","Non-Transferable License":"Non-transferable",
    "Cap On Liability":"Cap","Uncapped Liability":"Uncapped","Indemnification":"Indemnification",
    "Volume Restriction":"Volume","Payment Terms":"Payment","Audit Rights":"Audit",
    "Warranty Duration":"Warranty","Insurance":"Insurance","Third Party Beneficiary":"Third party",
    "Revenue/Profit Sharing":"Revenue sharing","Price Restrictions":"Price",
    "Minimum Commitment":"Minimum","Post-Termination Services":"Post-termination",
    "Cure Period":"Cure","Source Code Escrow":"Escrow","Perpetual License":"Perpetual"
}
cats = list(CUAD.keys())
policy_docs = [Document(page_content=f"{c}: {CUAD[c]}", metadata={"policy_id": c}) for c in CUAD]
policy_texts = [d.page_content for d in policy_docs]

def evaluate_model(name, encode_fn):
    """给定编码函数，评估 dense-only 检索"""
    t0 = time.time()
    doc_embs = np.array(encode_fn(policy_texts))
    if doc_embs.ndim == 1:
        doc_embs = doc_embs.reshape(1, -1)
    
    with open("data/cuad/ragas_eval.jsonl") as f:
        samples = [json.loads(line) for line in f][:112]
    
    tg = tm = tr = 0
    for s in samples:
        q_emb = np.array(encode_fn([s["user_input"][:2000]]))
        if q_emb.ndim == 1:
            q_emb = q_emb.reshape(1, -1)
        sims = (q_emb @ doc_embs.T)[0]
        top20 = np.argsort(-sims)[:20]
        ret_ids = [cats[i] for i in top20]
        gt = s.get("reference_context_ids", [])
        if gt:
            m = len(set(gt) & set(ret_ids))
            tg += len(gt); tm += m; tr += len(ret_ids)
    
    r = tm / max(1, tg); p = tm / max(1, tr)
    f1 = 2*r*p/(r+p) if r+p > 0 else 0
    elapsed = time.time() - t0
    return {"recall": r, "precision": p, "f1": f1, "time": elapsed}


# ── 1. BGE-M3 baseline ──
print("=" * 60)
print("1. BGE-M3 dense only")
print("=" * 60)

from sentence_transformers import SentenceTransformer
st_bge = SentenceTransformer("BAAI/bge-m3", device="cuda", model_kwargs={"local_files_only": True})
bge_encode = lambda texts: st_bge.encode(texts, normalize_embeddings=True, show_progress_bar=False)

r1 = evaluate_model("BGE-M3", bge_encode)
print(f"  Recall: {r1['recall']:.2%}  Precision: {r1['precision']:.2%}  F1: {r1['f1']:.2%}  ({r1['time']:.0f}s)")


# ── 2. Sweep top_n on dense-only ──
print("\n" + "=" * 60)
print("2. Dense-only top_n sweep (BGE-M3)")
print("=" * 60)

# Pre-compute all embeddings
doc_embs_arr = st_bge.encode(policy_texts, normalize_embeddings=True, show_progress_bar=False)
with open("data/cuad/ragas_eval.jsonl") as f:
    all_samples = [json.loads(line) for line in f][:112]
query_texts = [s["user_input"][:2000] for s in all_samples]
query_embs_arr = st_bge.encode(query_texts, normalize_embeddings=True, show_progress_bar=False)

print(f"{'top_n':<8} {'Recall':<10} {'Precision':<12} {'F1':<10}")
print(f"{'-'*40}")

results = []
for top_n in [5, 6, 7, 8, 9, 10, 12, 15, 20]:
    tg = tm = tr = 0
    for i, s in enumerate(all_samples):
        q_emb = query_embs_arr[i]
        top_idx = np.argsort(-(q_emb @ doc_embs_arr.T))[:top_n]
        ret_ids = [cats[j] for j in top_idx]
        gt = s.get("reference_context_ids", [])
        if gt:
            m = len(set(gt) & set(ret_ids))
            tg += len(gt); tm += m; tr += len(ret_ids)
    r = tm / max(1, tg)
    p = tm / max(1, tr)
    f1 = 2*r*p/(r+p) if r+p > 0 else 0
    results.append((top_n, r, p, f1))
    print(f"{top_n:<8} {r:>7.2%}   {p:>7.2%}    {f1:>7.2%}")

best = max(results, key=lambda x: x[3])

print(f"\n{'='*60}")
print("SUMMARY")
print(f"{'='*60}")
print(f"Dense top-20 (no cutoff):            Recall {r1['recall']:.2%}  Precision {r1['precision']:.2%}  F1 {r1['f1']:.2%}")
print(f"Dense best top_n={best[0]}:                Recall {best[1]:.2%}  Precision {best[2]:.2%}  F1 {best[3]:.2%}")
print(f"Dense+BM25+Reranker top-8 (baseline): Recall 50.15%  F1 40.25%")
print(f"{'='*60}")
