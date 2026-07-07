"""LoRA微调 + save_pretrained → 评估"""
import json, os, numpy as np
os.environ['HF_HUB_OFFLINE'] = '1'
from dotenv import load_dotenv; load_dotenv(".env")
import torch; print(f"PyTorch {torch.__version__} CUDA={torch.cuda.is_available()}",flush=True)
from sentence_transformers import SentenceTransformer, losses, InputExample
from torch.utils.data import DataLoader
from peft import LoraConfig, get_peft_model, PeftModel, TaskType
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever, ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

CUAD = {"Document Name":"The name of the contract","Parties":"Two or more parties","Agreement Date":"Date of the contract","Effective Date":"Date when effective","Expiration Date":"Initial term expire date?","Renewal Term":"Renewal term after initial","Notice Period To Terminate Renewal":"Notice to terminate renewal","Governing Law":"Which law governs","Most Favored Nation":"Better terms for third party?","Non-Compete":"Restriction on competing","Exclusivity":"Exclusive dealing","No-Solicit Of Customers":"Restricted from soliciting","Competitive Restriction Exception":"Exceptions to restrictions","No-Solicit Of Employees":"Soliciting employees?","Non-Disparagement":"Not to disparage?","Termination For Convenience":"Terminate without cause","Rofr/Rofo/Rofn":"First refusal/first offer","Change Of Control":"Terminate on change of control","Anti-Assignment":"Assignment consent","IP Ownership Assignment":"IP ownership","License Grant":"License rights","Affiliate License-Licensor":"Licensor affiliate license","Affiliate License-Licensee":"Licensee affiliate license","Covenant Not To Sue":"Covenant not to sue","Non-Transferable License":"Non-transferable license","Cap On Liability":"Cap on liability","Uncapped Liability":"Uncapped liabilities","Indemnification":"Indemnification","Volume Restriction":"Volume restriction","Payment Terms":"Payment terms","Audit Rights":"Audit rights","Warranty Duration":"Warranty duration","Insurance":"Insurance","Third Party Beneficiary":"Third party beneficiary","Revenue/Profit Sharing":"Revenue sharing","Price Restrictions":"Price restrictions","Minimum Commitment":"Minimum commitment","Post-Termination Services":"Post-termination services","Cure Period":"Cure period","Source Code Escrow":"Source code escrow","Perpetual License":"Perpetual license"}
cats = list(CUAD.keys())
policy_docs = [Document(page_content=f"{c}: {CUAD[c]}", metadata={"policy_id": c}) for c in CUAD]

# ===== Step 1: Prepare data =====
with open("data/cuad/ragas_eval.jsonl") as f:
    samples = [json.loads(line) for line in f if json.loads(line)["reference_context_ids"]]
pairs = [InputExample(texts=[s["user_input"][:2000], f'{c}: {CUAD[c]}']) for s in samples for c in s["reference_context_ids"] if c in CUAD]
np.random.seed(42); np.random.shuffle(pairs)
train = pairs[:int(len(pairs)*0.8)]
print(f"Train: {len(train)} pairs",flush=True)

# ===== Step 2: Load + LoRA =====
print("Loading BGE-M3 + LoRA...",flush=True)
st = SentenceTransformer("BAAI/bge-m3", device="cuda", model_kwargs={"local_files_only":True})
peft_model = get_peft_model(st._first_module().auto_model, LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, r=16, lora_alpha=32, lora_dropout=0.1, target_modules=["query","key","value","dense"]))
st._first_module().auto_model = peft_model
print(f"  Trainable: {sum(p.numel() for p in st.parameters() if p.requires_grad):,}",flush=True)

# ===== Step 3: Train =====
loss_fn = losses.MultipleNegativesRankingLoss(st)
loader = DataLoader(train, batch_size=12, shuffle=True)  # 4070 12GB安全
total_steps = len(loader)
print(f"Training 3 epochs ({total_steps} steps/epoch)...",flush=True)
st.fit(train_objectives=[(loader, loss_fn)], epochs=3, warmup_steps=total_steps//10, optimizer_params={'lr':2e-5}, use_amp=True, show_progress_bar=True)

# ===== Step 4: Save adapter (方案A) =====
# 训完后SentenceTransformers解包了PeftModel, 但我们保留的peft_model引用还在
peft_model.save_pretrained("models/lora-adapter")
print("✅ models/lora-adapter (28MB)",flush=True)

# ===== Step 5: Evaluate =====
print("\nEvaluating with LoRA adapter...",flush=True)
# Reload with adapter
st2 = SentenceTransformer("BAAI/bge-m3", device="cuda", model_kwargs={"local_files_only":True})
st2._first_module().auto_model = PeftModel.from_pretrained(st2._first_module().auto_model, "models/lora-adapter")

doc_embs = st2.encode([d.page_content for d in policy_docs], normalize_embeddings=True, show_progress_bar=False)

class STRetriever(BaseRetriever):
    docs: list; embs: np.ndarray; k: int = 20
    def __init__(self, docs, embs, k=20): super().__init__(docs=docs, embs=embs.astype(np.float32), k=k)
    def _get_relevant_documents(self, query, *, run_manager=None):
        e = st2.encode([query], normalize_embeddings=True, show_progress_bar=False)[0].astype(np.float32)
        return [self.docs[i] for i in np.argsort(-(e @ self.embs.T))[:self.k]]

dense = STRetriever(policy_docs, doc_embs)
bm25 = BM25Retriever.from_documents(policy_docs); bm25.k = 20
ensemble = EnsembleRetriever(retrievers=[dense, bm25], weights=[0.3, 0.7])
ce = HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-v2-m3", model_kwargs={'device': 'cuda'})
compressor = CrossEncoderReranker(model=ce, top_n=8)
retriever = ContextualCompressionRetriever(base_compressor=compressor, base_retriever=ensemble)

with open("data/cuad/ragas_eval.jsonl") as f: samples = [json.loads(line) for line in f][:112]
import time; t0=time.time(); tg=tm=tr=0
for i,s in enumerate(samples):
    docs=retriever.invoke(s["user_input"][:2000])
    ret_ids=[d.metadata["policy_id"] for d in docs]
    gt=s.get("reference_context_ids",[])
    if gt: m=len(set(gt)&set(ret_ids)); tg+=len(gt); tm+=m; tr+=len(ret_ids)
    if (i+1)%20==0: print(f"  {i+1}/112 ({time.time()-t0:.0f}s)",flush=True)

r=tm/max(1,tg); p=tm/max(1,tr); f1=2*r*p/(r+p) if r+p else 0
print(f"\nLoRA(save_pretrained): Recall:{r:.2%} Precision:{p:.2%} F1:{f1:.2%}")
print(f"基线(BGE-M3): Recall:50.15% F1:40.25%")
