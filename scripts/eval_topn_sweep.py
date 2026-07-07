"""
扫 top_n: 5 到 20，找 Precision-Recall 最优平衡点
"""
import json, time, os, numpy as np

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
    "Revenue/Profit Sharing":"Revenue","Price Restrictions":"Price",
    "Minimum Commitment":"Minimum","Post-Termination Services":"Post-term",
    "Cure Period":"Cure","Source Code Escrow":"Escrow","Perpetual License":"Perpetual"
}
cats = list(CUAD.keys())
policy_docs = [Document(page_content=f"{c}: {CUAD[c]}", metadata={"policy_id": c}) for c in CUAD]

print("Loading BGE-M3...", flush=True)
st = SentenceTransformer("BAAI/bge-m3", device="cuda", model_kwargs={"local_files_only": True})
doc_embs = st.encode([d.page_content for d in policy_docs], normalize_embeddings=True, show_progress_bar=False)

class STRetriever(BaseRetriever):
    docs: list; embs: np.ndarray; k: int = 20
    def __init__(self, docs, embs, k=20): super().__init__(docs=docs, embs=embs.astype(np.float32), k=k)
    def _get_relevant_documents(self, q, *, run_manager=None):
        e = st.encode([q], normalize_embeddings=True, show_progress_bar=False)[0].astype(np.float32)
        return [self.docs[i] for i in np.argsort(-(e @ self.embs.T))[:self.k]]

dense = STRetriever(policy_docs, doc_embs, k=20)
bm25 = BM25Retriever.from_documents(policy_docs); bm25.k = 20
ensemble = EnsembleRetriever(retrievers=[dense, bm25], weights=[0.3, 0.7])

print("Loading BGE-Reranker...", flush=True)
ce = HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-v2-m3", model_kwargs={'device': 'cuda'})

with open("data/cuad/ragas_eval.jsonl") as f:
    samples = [json.loads(line) for line in f][:112]

print(f"\n{'='*60}")
print(f"{'top_n':<8} {'Recall':<10} {'Precision':<12} {'F1':<10} {'Time':<8}")
print(f"{'='*60}")

results = []
for top_n in [5, 6, 8, 10, 12, 15, 18, 20]:
    compressor = CrossEncoderReranker(model=ce, top_n=top_n)
    retriever = ContextualCompressionRetriever(base_compressor=compressor, base_retriever=ensemble)
    
    t0 = time.time(); tg = tm = tr = 0
    for s in samples:
        docs = retriever.invoke(s["user_input"][:2000])
        ret_ids = [d.metadata["policy_id"] for d in docs]
        gt = s.get("reference_context_ids", [])
        if gt:
            m = len(set(gt) & set(ret_ids))
            tg += len(gt); tm += m; tr += len(ret_ids)
    
    r = tm / max(1, tg); p = tm / max(1, tr)
    f1 = 2*r*p/(r+p) if r+p > 0 else 0
    elapsed = time.time() - t0
    results.append((top_n, r, p, f1, elapsed))
    print(f"{top_n:<8} {r:>7.2%}   {p:>7.2%}    {f1:>7.2%}   {elapsed:>4.0f}s")

# 最佳 F1
best = max(results, key=lambda x: x[3])
print(f"\n{'='*60}")
print(f"Best F1: top_n={best[0]}  Recall={best[1]:.2%}  Precision={best[2]:.2%}  F1={best[3]:.2%}")
print(f"{'='*60}")

# Dense only top-20 as reference
print(f"\nReference: BGE-M3 dense only top-20  |  Recall 59.94%  Precision 16.07%  F1 25.34%")
