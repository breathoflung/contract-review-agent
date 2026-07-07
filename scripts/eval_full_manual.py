"""Full Pipeline 扫参 — 手动 RRF + sentence_transformers CrossEncoder"""
import json, os, time
import numpy as np

os.environ['PYTHONUNBUFFERED'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ.pop("SSL_CERT_FILE", None)

from dotenv import load_dotenv; load_dotenv(".env")
import torch; print(f"PyTorch {torch.__version__} CUDA={torch.cuda.is_available()}", flush=True)

from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from sentence_transformers import SentenceTransformer, CrossEncoder

CUAD = {
    "Document Name":"The name","Parties":"Parties","Agreement Date":"Date",
    "Effective Date":"Effective","Expiration Date":"Expiration","Renewal Term":"Renewal",
    "Notice Period To Terminate Renewal":"Notice","Governing Law":"Law",
    "Most Favored Nation":"MFN","Non-Compete":"Non-compete","Exclusivity":"Exclusivity",
    "No-Solicit Of Customers":"No-solicit","Competitive Restriction Exception":"Exception",
    "No-Solicit Of Employees":"No-solicit emp","Non-Disparagement":"Non-disparage",
    "Termination For Convenience":"Termination","Rofr/Rofo/Rofn":"ROFR",
    "Change Of Control":"Change","Anti-Assignment":"Assignment",
    "IP Ownership Assignment":"IP","License Grant":"License",
    "Affiliate License-Licensor":"Affiliate L","Affiliate License-Licensee":"Affiliate E",
    "Covenant Not To Sue":"Covenant","Non-Transferable License":"Non-transfer",
    "Cap On Liability":"Cap","Uncapped Liability":"Uncapped","Indemnification":"Indemnity",
    "Volume Restriction":"Volume","Payment Terms":"Payment","Audit Rights":"Audit",
    "Warranty Duration":"Warranty","Insurance":"Insurance","Third Party Beneficiary":"Third party",
    "Revenue/Profit Sharing":"Revenue","Price Restrictions":"Price","Minimum Commitment":"Minimum",
    "Post-Termination Services":"Post-term","Cure Period":"Cure","Source Code Escrow":"Escrow","Perpetual License":"Perpetual"
}
cats = list(CUAD.keys())
policy_docs = [Document(page_content=f"{c}: {CUAD[c]}", metadata={"policy_id": c}) for c in CUAD]

# ── 数据 ──
with open("data/cuad/ragas_eval.jsonl") as f:
    samples = [json.loads(line) for line in f][:112]

# ── 加载模型 ──
print("Loading BGE-M3...", flush=True)
st = SentenceTransformer("BAAI/bge-m3", device="cuda", model_kwargs={"local_files_only": True})
print("Encoding docs...", flush=True)
doc_embs = st.encode([d.page_content for d in policy_docs], normalize_embeddings=True, show_progress_bar=True)
print("Encoding queries...", flush=True)
query_embs = st.encode([s["user_input"][:2000] for s in samples], normalize_embeddings=True, show_progress_bar=True)
print("Loading Reranker...", flush=True)
ce = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cuda")

# ── BM25 ──
print("Building BM25...", flush=True)
bm25 = BM25Retriever.from_documents(policy_docs)
bm25_results = []
for s in samples:
    docs = bm25.invoke(s["user_input"][:2000])
    bm25_results.append([d.metadata["policy_id"] for d in docs])

# ── Dense top-K ──
def dense_topk(q_emb, doc_embs, k):
    idx = np.argsort(-(q_emb @ doc_embs.T))[:k]
    return [cats[i] for i in idx]

# ── RRF fusion ──
def rrf_fuse(dense_ids, bm25_ids, w_dense, k_output, rrf_k=60):
    scores = {}
    for rank, did in enumerate(dense_ids):
        scores[did] = scores.get(did, 0) + w_dense / (rrf_k + rank + 1)
    for rank, did in enumerate(bm25_ids):
        scores[did] = scores.get(did, 0) + (1-w_dense) / (rrf_k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)[:k_output]

# ── Rerank ──
def rerank(query, candidates, top_n):
    pairs = [[query, f"{c}: {CUAD.get(c, c)}"] for c in candidates]
    scores = ce.predict(pairs, show_progress_bar=False)
    ranked = [candidates[j] for j in np.argsort(-scores)[:top_n]]
    return ranked

# ── 扫参 ──
print(f"\n{'='*75}")
print(f"Full Pipeline sweep (Dense + BM25 + RRF + Reranker)")
print(f"{'='*75}")
print(f"{'dense_k':<8} {'w_dense':<8} {'rrf_k':<8} {'top_n':<8} {'Recall':<10} {'Prec':<10} {'F1':<10} {'Time':<8}")
print(f"{'-'*65}")

results = []
for dk in [10, 15, 20]:
    dense_results = [dense_topk(query_embs[i], doc_embs, dk) for i in range(len(samples))]
    bm25_results_trunc = [[r for r in br[:dk]] for br in bm25_results]  # same k for fair comparison
    
    for w_dense in [0.2, 0.3, 0.5]:
        for rrf_k_out in [15, 20, 25]:  # RRF output before reranker
            # RRF fuse
            rrf_out = [rrf_fuse(dense_results[i], bm25_results_trunc[i], w_dense, rrf_k_out) for i in range(len(samples))]
            
            for top_n in [5, 8, 10, 12, 15]:
                t0 = time.time(); tg = tm = tr = 0
                for i, s in enumerate(samples):
                    ranked = rerank(s["user_input"][:2000], rrf_out[i], top_n)
                    gt = s.get("reference_context_ids", [])
                    if gt:
                        m = len(set(gt) & set(ranked))
                        tg += len(gt); tm += m; tr += len(ranked)
                
                r = tm / max(1, tg); p = tm / max(1, tr)
                f1 = 2*r*p/(r+p) if r+p > 0 else 0
                elapsed = time.time() - t0
                results.append((dk, w_dense, rrf_k_out, top_n, r, p, f1, elapsed))
                print(f"{dk:<8} {w_dense:<8.1f} {rrf_k_out:<8} {top_n:<8} {r:>7.2%}   {p:>7.2%}   {f1:>7.2%}   {elapsed:>4.0f}s", flush=True)

# ── 最佳 ──
best = max(results, key=lambda x: x[6])
print(f"\n{'='*75}")
print(f"BEST: dense_k={best[0]}  w_dense={best[1]}  rrf_k={best[2]}  top_n={best[3]}")
print(f"  Recall={best[4]:.2%}  Precision={best[5]:.2%}  F1={best[6]:.2%}")
print(f"{'='*75}")
print(f"\nBaseline (k=20, w=0.3, top_n=8):  Recall 50.15%  F1 40.25%")
print(f"Dense only top-20:                 Recall 59.94%  Precision 16.07%  F1 25.34%")

# Top 5
print(f"\nTop 5 by F1:")
for i, (dk, w, rk, tn, rec, prec, f1, t) in enumerate(sorted(results, key=lambda x: x[6], reverse=True)[:5]):
    print(f"  {i+1}. dk={dk} w={w} rrf_k={rk} top_n={tn}  R={rec:.2%} P={prec:.2%} F1={f1:.2%}")
