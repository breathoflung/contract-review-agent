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


# ── 2. Legal-BERT with mean pooling ──
print("\n" + "=" * 60)
print("2. Legal-BERT (nlpaueb/legal-bert-base-uncased) mean pooling")
print("=" * 60)

import torch
from transformers import AutoTokenizer, AutoModel

print("  Loading Legal-BERT...", flush=True)
try:
    tokenizer = AutoTokenizer.from_pretrained("nlpaueb/legal-bert-base-uncased")
    model = AutoModel.from_pretrained("nlpaueb/legal-bert-base-uncased").to("cuda")
    model.eval()
except Exception as e:
    print(f"  DOWNLOAD FAILED: {e}")
    print("  Trying locally cached path...")
    # Fallback: try local path
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            "nlpaueb/legal-bert-base-uncased", 
            local_files_only=True
        )
        model = AutoModel.from_pretrained(
            "nlpaueb/legal-bert-base-uncased",
            local_files_only=True
        ).to("cuda")
        model.eval()
        print("  Loaded from cache!")
    except:
        print("  SKIP: Cannot load Legal-BERT")
        import sys; sys.exit(0)

def legalbert_encode(texts):
    """Mean pooling over Legal-BERT last hidden states"""
    if isinstance(texts, str):
        texts = [texts]
    embs = []
    for text in texts:
        inputs = tokenizer(
            text, return_tensors="pt", truncation=True, 
            max_length=512, padding=True
        ).to("cuda")
        with torch.no_grad():
            outputs = model(**inputs)
            # Mean pooling over token dimension
            attention_mask = inputs["attention_mask"]
            hidden = outputs.last_hidden_state
            mask_expanded = attention_mask.unsqueeze(-1).expand(hidden.size()).float()
            sum_emb = torch.sum(hidden * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            emb = sum_emb / sum_mask
            # L2 normalize
            emb = emb / emb.norm(dim=1, keepdim=True)
            embs.append(emb.cpu().numpy())
    return np.vstack(embs)

r2 = evaluate_model("Legal-BERT (mean pool)", legalbert_encode)
print(f"  Recall: {r2['recall']:.2%}  Precision: {r2['precision']:.2%}  F1: {r2['f1']:.2%}  ({r2['time']:.0f}s)")


# ── 3. Legal-BERT + BM25 + Reranker (full pipeline) ──
print("\n" + "=" * 60)
print("3. Legal-BERT + BM25 + Reranker (full pipeline)")
print("=" * 60)

from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever, ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

# Build retriever with Legal-BERT embeddings
doc_embs_lb = np.array(legalbert_encode(policy_texts))

class DenseRetriever(BaseRetriever):
    docs: list; embs: np.ndarray; k: int = 20
    def __init__(self, docs, embs, k=20):
        super().__init__(docs=docs, embs=embs.astype(np.float32), k=k)
    def _get_relevant_documents(self, query, *, run_manager=None):
        e = np.array(legalbert_encode([query]))[0].astype(np.float32)
        return [self.docs[i] for i in np.argsort(-(e @ self.embs.T))[:self.k]]

dense_lb = DenseRetriever(policy_docs, doc_embs_lb)
bm25 = BM25Retriever.from_documents(policy_docs); bm25.k = 20
ensemble_lb = EnsembleRetriever(retrievers=[dense_lb, bm25], weights=[0.3, 0.7])

print("  Loading BGE-Reranker...", flush=True)
ce = HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-v2-m3", model_kwargs={'device': 'cuda'})
compressor = CrossEncoderReranker(model=ce, top_n=8)
retriever_lb = ContextualCompressionRetriever(base_compressor=compressor, base_retriever=ensemble_lb)

with open("data/cuad/ragas_eval.jsonl") as f:
    samples = [json.loads(line) for line in f][:112]

t0 = time.time(); tg = tm = tr = 0
for i, s in enumerate(samples):
    docs = retriever_lb.invoke(s["user_input"][:2000])
    ret_ids = [d.metadata["policy_id"] for d in docs]
    gt = s.get("reference_context_ids", [])
    if gt:
        m = len(set(gt) & set(ret_ids))
        tg += len(gt); tm += m; tr += len(ret_ids)

r = tm / max(1, tg); p = tm / max(1, tr)
f1 = 2*r*p/(r+p) if r+p > 0 else 0

print(f"\n{'='*60}")
print("SUMMARY")
print(f"{'='*60}")
print(f"BGE-M3 dense only:                   Recall {r1['recall']:.2%}  F1 {r1['f1']:.2%}")
print(f"Legal-BERT dense only:               Recall {r2['recall']:.2%}  F1 {r2['f1']:.2%}")
print(f"Legal-BERT + BM25 + Reranker:        Recall {r:.2%}  F1 {f1:.2%}")
print(f"BGE-M3 + BM25 + Reranker (baseline): Recall 50.15%  F1 40.25%")
print(f"{'='*60}")
