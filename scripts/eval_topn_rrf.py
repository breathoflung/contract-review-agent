"""纯 RRF 融合（dense+BM25），扫 top_n，不加 Reranker"""
import json, time, os, numpy as np, gc

os.environ.pop("SSL_CERT_FILE", None)

from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever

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

with open("data/cuad/ragas_eval.jsonl") as f:
    samples = [json.loads(line) for line in f][:112]

# ── Phase 1: BGE-M3 encode ──
print("Loading BGE-M3...", flush=True)
st = SentenceTransformer("BAAI/bge-m3", device="cuda", model_kwargs={"local_files_only": True})
print("Encoding...", flush=True)
t0 = time.time()
doc_embs = st.encode([d.page_content for d in policy_docs], normalize_embeddings=True, show_progress_bar=True)
query_embs = st.encode([s["user_input"][:2000] for s in samples], normalize_embeddings=True, show_progress_bar=True)
print(f"  {time.time()-t0:.0f}s", flush=True)
del st; gc.collect()

# ── Phase 2: BM25 ──
print("Building BM25...", flush=True)
bm25 = BM25Retriever.from_documents(policy_docs); bm25.k = 20
bm25_results = []
for s in samples:
    docs = bm25.invoke(s["user_input"][:2000])
    bm25_results.append([d.metadata["policy_id"] for d in docs])

# ── Phase 3: Dense top-20 ──
dense_results = []
for q_emb in query_embs:
    top_idx = np.argsort(-(q_emb @ doc_embs.T))[:20]
    dense_results.append([cats[i] for i in top_idx])

# ── Phase 4: RRF fusion + sweep top_n ──
def rrf(d_ids, b_ids, top_n, k=60):
    scores = {}
    for rank, did in enumerate(d_ids):
        scores[did] = scores.get(did, 0) + 0.3/(k + rank + 1)  # weight 0.3
    for rank, did in enumerate(b_ids):
        scores[did] = scores.get(did, 0) + 0.7/(k + rank + 1)  # weight 0.7
    return sorted(scores, key=scores.get, reverse=True)[:top_n]

print(f"\n{'='*55}")
print(f"RRF (dense 0.3 + BM25 0.7) — sweep top_n")
print(f"{'='*55}")
print(f"{'top_n':<8} {'Recall':<10} {'Precision':<12} {'F1':<10}")
print(f"{'='*55}")

results = []
for top_n in [5, 6, 7, 8, 9, 10, 12, 15, 20]:
    tg = tm = tr = 0
    for i, s in enumerate(samples):
        fused = rrf(dense_results[i], bm25_results[i], top_n)
        gt = s.get("reference_context_ids", [])
        if gt:
            m = len(set(gt) & set(fused))
            tg += len(gt); tm += m; tr += len(fused)
    r = tm / max(1, tg)
    p = tm / max(1, tr)
    f1 = 2*r*p/(r+p) if r+p > 0 else 0
    results.append((top_n, r, p, f1))
    print(f"{top_n:<8} {r:>7.2%}   {p:>7.2%}    {f1:>7.2%}")

best = max(results, key=lambda x: x[3])
print(f"\n{'='*55}")
print(f"Best (no reranker): top_n={best[0]}  Recall={best[1]:.2%}  Precision={best[2]:.2%}  F1={best[3]:.2%}")
print(f"{'='*55}")
print(f"\nDense only top-20:              Recall 59.94%  Precision 16.07%  F1 25.34%")
print(f"Full pipeline (reranker top-8): Recall 50.15%  Precision 33.61%  F1 40.25%")
