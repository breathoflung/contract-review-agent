"""
CUAD eval: BGE-M3 dense → CrossEncoder → LLM
全部第三方库, 零手写检索/排序/融合
"""
import json, os, time, re
import numpy as np
os.environ['PYTHONUNBUFFERED'] = '1'
from dotenv import load_dotenv; load_dotenv(".env")
import torch; print(f"PyTorch {torch.__version__} CUDA={torch.cuda.is_available()}",flush=True)
from langchain_deepseek import ChatDeepSeek
from FlagEmbedding import BGEM3FlagModel
from sentence_transformers import CrossEncoder

CUAD = {
    "Document Name":"The name of the contract","Parties":"The two or more parties who signed the contract",
    "Agreement Date":"The date of the contract","Effective Date":"The date when the contract is effective",
    "Expiration Date":"On what date will the contract's initial term expire?",
    "Renewal Term":"What is the renewal term after the initial term expires?",
    "Notice Period To Terminate Renewal":"What is the notice period required to terminate renewal?",
    "Governing Law":"Which state/country's law governs interpretation of the contract?",
    "Most Favored Nation":"Is there a clause that if a third party gets better terms?",
    "Non-Compete":"Is there a restriction on competing with the counterparty?","Exclusivity":"Is there an exclusive dealing commitment?",
    "No-Solicit Of Customers":"Is a party restricted from soliciting customers?",
    "Competitive Restriction Exception":"Exceptions to Non-Compete, Exclusivity and No-Solicit",
    "No-Solicit Of Employees":"Is there a restriction on soliciting or hiring employees?",
    "Non-Disparagement":"Is there a requirement not to disparage?",
    "Termination For Convenience":"Can a party terminate without cause?",
    "Rofr/Rofo/Rofn":"Is there a right of first refusal, first offer or first negotiation?",
    "Change Of Control":"Does one party have the right to terminate on change of control?",
    "Anti-Assignment":"Is consent required for assignment to a third party?",
    "IP Ownership Assignment":"Does the contract specify who owns IP created?",
    "License Grant":"What license rights are granted?","Affiliate License-Licensor":"Can licensor's affiliates use the license?",
    "Affiliate License-Licensee":"Can licensee's affiliates use the license?",
    "Covenant Not To Sue":"Is there a covenant not to sue for patent infringement?",
    "Non-Transferable License":"Is the license non-transferable?",
    "Cap On Liability":"Is there a cap on liability? What amount?","Uncapped Liability":"Are there liabilities that are uncapped?",
    "Indemnification":"What are the indemnification obligations?","Volume Restriction":"Is there a restriction on volume or quantity?",
    "Payment Terms":"What are the payment terms and amounts?","Audit Rights":"Does one party have audit rights?",
    "Warranty Duration":"What is the warranty duration?","Insurance":"What insurance requirements exist?",
    "Third Party Beneficiary":"Is there a third party beneficiary clause?",
    "Revenue/Profit Sharing":"Is there revenue or profit sharing?",
    "Price Restrictions":"Are there price restrictions or adjustments?",
    "Minimum Commitment":"Is there a minimum commitment or volume requirement?",
    "Post-Termination Services":"Are there post-termination services obligations?",
    "Cure Period":"What cure period is allowed for breaches?","Source Code Escrow":"Is source code escrow required?",
    "Perpetual License":"Is the license perpetual or irrevocable?",
}
cats = list(CUAD.keys())
cat_texts = [f"{c}: {CUAD[c]}" for c in cats]

print("CUAD...",flush=True)
with open("data/cuad/CUADv1.json") as f: cuad = json.load(f)

print("BGE-M3...",flush=True)
model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True, local_files_only=True)
cat_emb = model.encode(cat_texts, batch_size=64, return_dense=True, return_sparse=False, return_colbert_vecs=False)["dense_vecs"]

print("CrossEncoder BGE-Reranker-v2-m3...",flush=True)
reranker = CrossEncoder("BAAI/bge-reranker-v2-m3", local_files_only=True)

print("DeepSeek...",flush=True)
llm = ChatDeepSeek(model="deepseek-chat", temperature=0.0)

def judge(clause, ranked):
    if not ranked: return set()
    s="\n".join(f"[{j+1}] {cats[i]}: {CUAD[cats[i]]}" for j,i in enumerate(ranked))
    r=llm.invoke(f"""Contract expert. Which categories apply?
## Clause\n{clause[:1200]}
## Candidates\n{s}
Output ONLY: ["1:YES","2:NO","3:YES"]""")
    c=r.content if hasattr(r,"content") else str(r)
    m=re.search(r'\[(.*?)\]',c,re.DOTALL)
    if not m: return set()
    d=set()
    for x in m.group(1).split(","):
        p=x.strip().strip('"').split(":")
        if len(p)==2 and p[1].strip().upper()=="YES":
            try:
                idx=int(p[0].strip())-1
                if 0<=idx<len(ranked): d.add(cats[ranked[idx]])
            except: pass
    return d

# ═══ Eval ═══
TEST=30; tp=fp=fn=tg=td=0
print(f"\n{'='*50}\nBGE-M3 dense → CrossEncoder → LLM\n{TEST} contracts\n{'='*50}",flush=True)
t0=time.time()

for i in range(TEST):
    ex=cuad["data"][i]
    all_cl=[]
    for p in ex["paragraphs"]:
        ctx=p["context"]
        cl=re.split(r'\n(?=(?:SECTION|ARTICLE)\s+\d+|[A-Z][A-Z\s]{5,}:|\d+\.\s+[A-Z])',ctx)
        if len(cl)<=2: cl=re.split(r'\n\s*\n',ctx)
        cl=[c.strip() for c in cl if len(c.strip())>80]
        if not cl: cl=[ctx[:1200]]
        all_cl.extend(cl)
    if not all_cl: continue

    # BGE-M3 batch encode → 一行矩阵乘得全部 dense 分数
    q_emb = model.encode(all_cl, batch_size=64, return_dense=True, return_sparse=False, return_colbert_vecs=False)["dense_vecs"]
    scores = q_emb @ cat_emb.T  # (n_clauses, 41)

    det=set()
    for ci, clause in enumerate(all_cl):
        top20 = np.argsort(-scores[ci])[:20].tolist()
        # CrossEncoder 精排
        pairs = [(clause, cat_texts[j]) for j in top20]
        rs = reranker.predict(pairs)
        if not isinstance(rs,list): rs=[rs]
        ranked = [top20[i] for i in sorted(range(len(rs)), key=lambda i: rs[i], reverse=True)[:8]]
        det|=judge(clause, ranked)

    gt=set()
    for p in ex["paragraphs"]:
        for q in p["qas"]:
            cat=q["question"].split('"')[1] if '"' in q["question"] else ""
            if cat in CUAD and q["answers"] and not q.get("is_impossible",False): gt.add(cat)
    ti,fi,ni=len(det&gt),len(det-gt),len(gt-det)
    tp+=ti;fp+=fi;fn+=ni;tg+=len(gt);td+=len(det)
    if i<5 or i%5==0: print(f"  [{int((i+1)/TEST*100)}%] {ex['title'][:40]} | GT:{len(gt)} D:{len(det)} TP:{ti} FP:{fi} FN:{ni} | {time.time()-t0:.0f}s",flush=True)

el=time.time()-t0
p=tp/td if td>0 else 0; r=tp/tg if tg>0 else 0; f1=2*p*r/(p+r) if p+r>0 else 0
print(f"\n{'='*50}\n结果 ({TEST} contracts, {el:.0f}s)\n{'='*50}")
print(f"  GT:{tg} Det:{td} TP:{tp} FP:{fp} FN:{fn}")
print(f"  P:{p:.1%} R:{r:.1%} F1:{f1:.1%}")
