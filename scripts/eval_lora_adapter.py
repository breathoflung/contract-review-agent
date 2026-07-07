"""Evaluate LoRA adapter"""
import json, time, numpy as np, os
os.environ['HF_HUB_OFFLINE']='1'
from dotenv import load_dotenv; load_dotenv('.env')
from sentence_transformers import SentenceTransformer
from peft import PeftModel
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever, ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

CUAD={'Document Name':'The name','Parties':'Parties','Agreement Date':'Date','Effective Date':'Effective','Expiration Date':'Expiration','Renewal Term':'Renewal','Notice Period To Terminate Renewal':'Notice','Governing Law':'Governing law','Most Favored Nation':'MFN','Non-Compete':'Non-compete','Exclusivity':'Exclusivity','No-Solicit Of Customers':'No-solicit customers','Competitive Restriction Exception':'Exception','No-Solicit Of Employees':'No-solicit employees','Non-Disparagement':'Non-disparagement','Termination For Convenience':'Termination','Rofr/Rofo/Rofn':'ROFR','Change Of Control':'Change of control','Anti-Assignment':'Anti-assignment','IP Ownership Assignment':'IP ownership','License Grant':'License','Affiliate License-Licensor':'Affiliate licensor','Affiliate License-Licensee':'Affiliate licensee','Covenant Not To Sue':'Covenant','Non-Transferable License':'Non-transferable','Cap On Liability':'Cap','Uncapped Liability':'Uncapped','Indemnification':'Indemnification','Volume Restriction':'Volume','Payment Terms':'Payment','Audit Rights':'Audit','Warranty Duration':'Warranty','Insurance':'Insurance','Third Party Beneficiary':'Third party','Revenue/Profit Sharing':'Revenue sharing','Price Restrictions':'Price','Minimum Commitment':'Minimum','Post-Termination Services':'Post-termination','Cure Period':'Cure','Source Code Escrow':'Escrow','Perpetual License':'Perpetual'}
cats=list(CUAD.keys())
policy_docs=[Document(page_content=f'{c}: {CUAD[c]}', metadata={'policy_id': c}) for c in CUAD]

print('Loading LoRA adapter...',flush=True)
st=SentenceTransformer('BAAI/bge-m3', device='cuda', model_kwargs={'local_files_only':True})
st._first_module().auto_model = PeftModel.from_pretrained(st._first_module().auto_model, 'models/lora-adapter')
doc_embs=st.encode([d.page_content for d in policy_docs], normalize_embeddings=True, show_progress_bar=False)

class R(BaseRetriever):
    docs:list; embs:np.ndarray; k:int=20
    def __init__(self,docs,embs,k=20): super().__init__(docs=docs, embs=embs.astype(np.float32), k=k)
    def _get_relevant_documents(self,q,*,run_manager=None):
        e=st.encode([q],normalize_embeddings=True,show_progress_bar=False)[0].astype(np.float32)
        return [self.docs[i] for i in np.argsort(-(e@self.embs.T))[:self.k]]

dense=R(policy_docs,doc_embs)
bm25=BM25Retriever.from_documents(policy_docs); bm25.k=20
ensemble=EnsembleRetriever(retrievers=[dense,bm25],weights=[0.3,0.7])
ce=HuggingFaceCrossEncoder(model_name='BAAI/bge-reranker-v2-m3',model_kwargs={'device':'cuda'})
retriever=ContextualCompressionRetriever(base_compressor=CrossEncoderReranker(model=ce,top_n=8),base_retriever=ensemble)

with open('data/cuad/ragas_eval.jsonl') as f: samples=[json.loads(line) for line in f][:112]
t0=time.time(); tg=tm=tr=0
for i,s in enumerate(samples):
    docs=retriever.invoke(s['user_input'][:2000])
    ret_ids=[d.metadata['policy_id'] for d in docs]
    gt=s.get('reference_context_ids',[])
    if gt: m=len(set(gt)&set(ret_ids)); tg+=len(gt); tm+=m; tr+=len(ret_ids)
    if (i+1)%20==0: print(f'  {i+1}/112 ({time.time()-t0:.0f}s)',flush=True)

r=tm/max(1,tg); p=tm/max(1,tr); f1=2*r*p/(r+p) if r+p else 0
print(f'\nLoRA adapter: Recall:{r:.2%} Precision:{p:.2%} F1:{f1:.2%} | {time.time()-t0:.0f}s')
print(f'基线(BGE-M3): Recall:50.15% F1:40.25%')
