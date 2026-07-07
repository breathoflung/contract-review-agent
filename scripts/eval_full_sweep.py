"""Full Pipeline 扫参 — 完全复制原脚本加载方式"""
import json, os, time
import numpy as np

os.environ['PYTHONUNBUFFERED'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ.pop("SSL_CERT_FILE", None)

from dotenv import load_dotenv; load_dotenv(".env")
import torch; print(f"PyTorch {torch.__version__} CUDA={torch.cuda.is_available()}", flush=True)

from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever, ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_core.retrievers import BaseRetriever
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from sentence_transformers import SentenceTransformer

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

# ── 加载模型 ──
print("Loading BGE-M3...", flush=True)
st = SentenceTransformer("BAAI/bge-m3", device="cuda", model_kwargs={"local_files_only": True})
doc_embs = st.encode([d.page_content for d in policy_docs], normalize_embeddings=True, show_progress_bar=False)

class STRetriever(BaseRetriever):
    docs: list; embs: np.ndarray; k: int = 20
    def __init__(self, docs, embs, k=20): super().__init__(docs=docs, embs=embs.astype(np.float32), k=k)
    def _get_relevant_documents(self, q, *, run_manager=None):
        e = st.encode([q], normalize_embeddings=True, show_progress_bar=False)[0].astype(np.float32)
        return [self.docs[i] for i in np.argsort(-(e @ self.embs.T))[:self.k]]

dense = STRetriever(policy_docs, doc_embs)
bm25 = BM25Retriever.from_documents(policy_docs); bm25.k = 20

print("Loading Reranker...", flush=True)
ce = HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-v2-m3", model_kwargs={'device': 'cuda'})

# ── 数据 ──
with open("data/cuad/ragas_eval.jsonl") as f:
    samples = [json.loads(line) for line in f][:112]

# ── 扫参 ──
print(f"\n{'='*70}")
print(f"Full Pipeline 扫参 (Dense + BM25 + Reranker)")
print(f"{'='*70}")
print(f"{'k':<5} {'w_dense':<8} {'top_n':<8} {'Recall':<10} {'Precision':<12} {'F1':<10} {'Time':<8}")
print(f"{'-'*60}")

results = []
# 扫 k (dense top-k, same as bm25 top-k)
for k in [10, 15, 20]:
    dense.k = k; bm25.k = k
    # 扫 weights
    for w_dense in [0.2, 0.3, 0.5]:
        ensemble = EnsembleRetriever(retrievers=[dense, bm25], weights=[w_dense, 1-w_dense])
        # 扫 top_n
        for top_n in [5, 8, 10, 12, 15]:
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
            results.append((k, w_dense, top_n, r, p, f1, elapsed))
            print(f"{k:<5} {w_dense:<8.1f} {top_n:<8} {r:>7.2%}   {p:>7.2%}    {f1:>7.2%}   {elapsed:>4.0f}s", flush=True)

# ── 最佳 ──
best = max(results, key=lambda x: x[5])  # max by F1
print(f"\n{'='*70}")
print(f"BEST: k={best[0]}  w_dense={best[1]}  top_n={best[2]}")
print(f"  Recall={best[3]:.2%}  Precision={best[4]:.2%}  F1={best[5]:.2%}")
print(f"{'='*70}")

print(f"\nBaseline (k=20, w=0.3, top_n=8):  Recall 50.15%  F1 40.25%")
print(f"Dense only top-20:                 Recall 59.94%  Precision 16.07%  F1 25.34%")
