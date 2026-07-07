"""一次加载、扫全部 top_n"""
import json, time, os, numpy as np, gc

os.environ.pop("SSL_CERT_FILE", None)

from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever, ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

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

# ═══ Phase 1: Encode everything with BGE-M3 ═══
print("Loading BGE-M3...", flush=True)
st = SentenceTransformer("BAAI/bge-m3", device="cuda", model_kwargs={"local_files_only": True})

print("Encoding docs+queries...", flush=True)
t0 = time.time()
doc_embs = st.encode([d.page_content for d in policy_docs], normalize_embeddings=True, show_progress_bar=True)
query_texts = [s["user_input"][:2000] for s in samples]
query_embs = st.encode(query_texts, normalize_embeddings=True, show_progress_bar=True)
print(f"  Encoded in {time.time()-t0:.0f}s", flush=True)

# Free BGE-M3 VRAM
del st; gc.collect()
import torch; torch.cuda.empty_cache()

# ═══ Phase 2: Build BM25 + Dense results (no GPU needed) ═══
print("Building BM25...", flush=True)
bm25 = BM25Retriever.from_documents(policy_docs); bm25.k = 20

# Dense top-20 per query (pre-computed from embeddings)
dense_results = []
for q_emb in query_embs:
    top_idx = np.argsort(-(q_emb @ doc_embs.T))[:20]
    dense_results.append([cats[i] for i in top_idx])

# BM25 top-20 per query
bm25_results = []
for s in samples:
    docs = bm25.invoke(s["user_input"][:2000])
    bm25_results.append([d.metadata["policy_id"] for d in docs])

# ═══ Phase 3: RRF fusion (RRF k=60) ═══
print("RRF fusion...", flush=True)
def rrf_fuse(dense_ids, bm25_ids, k=60):
    scores = {}
    for rank, did in enumerate(dense_ids):
        scores[did] = scores.get(did, 0) + 1/(k + rank + 1)
    for rank, did in enumerate(bm25_ids):
        scores[did] = scores.get(did, 0) + 1/(k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)[:20]

rrf_results = [rrf_fuse(d, b) for d, b in zip(dense_results, bm25_results)]

# ═══ Phase 4: Load Reranker, sweep top_n ═══
print("Loading Reranker...", flush=True)
ce = HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-v2-m3", model_kwargs={'device': 'cuda'})
# Use reranker.rank() for efficiency
from sentence_transformers import CrossEncoder
ce_model = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cuda")

print(f"\n{'='*55}")
print(f"{'top_n':<8} {'Recall':<10} {'Precision':<12} {'F1':<10} {'Time':<8}")
print(f"{'='*55}")

results = []
for top_n in [5, 6, 7, 8, 9, 10, 12, 15, 20]:
    t0 = time.time(); tg = tm = tr = 0
    for i, s in enumerate(samples):
        # Get RRF-fused top-20
        fused_ids = rrf_results[i]
        # Rerank: score all 20 candidates vs query
        pairs = [[s["user_input"][:2000], f"{c}: {CUAD.get(c, c)}"] for c in fused_ids]
        scores = ce_model.predict(pairs, show_progress_bar=False)
        # Sort by score, take top_n
        ranked = [fused_ids[j] for j in np.argsort(-scores)[:top_n]]
        
        gt = s.get("reference_context_ids", [])
        if gt:
            m = len(set(gt) & set(ranked))
            tg += len(gt); tm += m; tr += len(ranked)
    
    r = tm / max(1, tg); p = tm / max(1, tr)
    f1 = 2*r*p/(r+p) if r+p > 0 else 0
    elapsed = time.time() - t0
    results.append((top_n, r, p, f1, elapsed))
    print(f"{top_n:<8} {r:>7.2%}   {p:>7.2%}    {f1:>7.2%}   {elapsed:>4.0f}s", flush=True)

best = max(results, key=lambda x: x[3])
print(f"\n{'='*55}")
print(f"Best F1: top_n={best[0]}  Recall={best[1]:.2%}  Precision={best[2]:.2%}  F1={best[3]:.2%}")
print(f"{'='*55}")
print(f"\nBaseline (EnsembleRertriever, top_n=8): Recall 50.15%  F1 40.25%")
print(f"Dense only top-20:                      Recall 59.94%  Precision 16.07%  F1 25.34%")
