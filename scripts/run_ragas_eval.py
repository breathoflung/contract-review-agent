"""
LoRA 微调模型评估 — SentenceTransformer 直接编码
"""
import json, os, time
import numpy as np
os.environ['PYTHONUNBUFFERED'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
from dotenv import load_dotenv; load_dotenv(".env")
import torch; print(f"PyTorch {torch.__version__} CUDA={torch.cuda.is_available()}",flush=True)
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever, ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_core.retrievers import BaseRetriever
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from sentence_transformers import SentenceTransformer

CUAD = {"Document Name":"The name of the contract","Parties":"The two or more parties","Agreement Date":"The date of the contract","Effective Date":"The date when the contract is effective","Expiration Date":"On what date will the contract's initial term expire?","Renewal Term":"What is the renewal term after the initial term expires?","Notice Period To Terminate Renewal":"What is the notice period required to terminate renewal?","Governing Law":"Which state/country's law governs interpretation of the contract?","Most Favored Nation":"Is there a clause that if a third party gets better terms?","Non-Compete":"Restriction on competing","Exclusivity":"Exclusive dealing commitment","No-Solicit Of Customers":"Restricted from soliciting customers?","Competitive Restriction Exception":"Exceptions to Non-Compete, Exclusivity and No-Solicit","No-Solicit Of Employees":"Restriction on soliciting employees?","Non-Disparagement":"Requirement not to disparage?","Termination For Convenience":"Terminate without cause?","Rofr/Rofo/Rofn":"Right of first refusal?","Change Of Control":"Terminate on change of control?","Anti-Assignment":"Consent required for assignment?","IP Ownership Assignment":"Who owns IP created?","License Grant":"What license rights?","Affiliate License-Licensor":"Licensor affiliates use license?","Affiliate License-Licensee":"Licensee affiliates use license?","Covenant Not To Sue":"Covenant not to sue?","Non-Transferable License":"License non-transferable?","Cap On Liability":"Cap on liability?","Uncapped Liability":"Liabilities uncapped?","Indemnification":"Indemnification obligations?","Volume Restriction":"Volume restriction?","Payment Terms":"Payment terms?","Audit Rights":"Audit rights?","Warranty Duration":"Warranty duration?","Insurance":"Insurance requirements?","Third Party Beneficiary":"Third party beneficiary?","Revenue/Profit Sharing":"Revenue sharing?","Price Restrictions":"Price restrictions?","Minimum Commitment":"Minimum commitment?","Post-Termination Services":"Post-termination services?","Cure Period":"Cure period?","Source Code Escrow":"Source code escrow?","Perpetual License":"Perpetual license?"}
policy_docs = [Document(page_content=f"{c}: {CUAD[c]}", metadata={"policy_id": c}) for c in CUAD]

# Dense: SentenceTransformer 直接编码 LoRA 模型
print("Loading LoRA model...",flush=True)
ft = SentenceTransformer("models/bge-m3-lora-full", device="cuda")
doc_embs = ft.encode([d.page_content for d in policy_docs], normalize_embeddings=True, show_progress_bar=False)

class STRetriever(BaseRetriever):
    docs: list; embs: np.ndarray; k: int = 20
    def __init__(self, docs, embs, k=20):
        super().__init__(docs=docs, embs=embs.astype(np.float32), k=k)
    def _get_relevant_documents(self, query, *, run_manager=None):
        e = ft.encode([query], normalize_embeddings=True, show_progress_bar=False)[0].astype(np.float32)
        return [self.docs[i] for i in np.argsort(-(e @ self.embs.T))[:self.k]]

dense = STRetriever(policy_docs, doc_embs)
bm25 = BM25Retriever.from_documents(policy_docs); bm25.k = 20
ensemble = EnsembleRetriever(retrievers=[dense, bm25], weights=[0.3, 0.7])
ce = HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-v2-m3", model_kwargs={'device': 'cuda'})
compressor = CrossEncoderReranker(model=ce, top_n=8)
retriever = ContextualCompressionRetriever(base_compressor=compressor, base_retriever=ensemble)

# Eval
with open("data/cuad/ragas_eval.jsonl") as f: samples = [json.loads(line) for line in f]
samples = samples[:112]  # 只测30合同 对比基线
t0=time.time(); tg=tm=tr=0
for i,s in enumerate(samples):
    docs=retriever.invoke(s["user_input"][:2000])
    ret_ids=[d.metadata["policy_id"] for d in docs]
    gt=s.get("reference_context_ids",[])
    if gt:
        m = len(set(gt)&set(ret_ids)); tg+=len(gt); tm+=m; tr+=len(ret_ids)
    if (i+1)%20==0: print(f"  {i+1}/112 ({time.time()-t0:.0f}s)",flush=True)

r=tm/max(1,tg); p=tm/max(1,tr); f1=2*r*p/(r+p) if r+p else 0
print(f"\nLoRA微调模型: Recall:{r:.2%} Precision:{p:.2%} F1:{f1:.2%} | {time.time()-t0:.0f}s")
print(f"基线(未微调): Recall:50.15% F1:40.25%")
