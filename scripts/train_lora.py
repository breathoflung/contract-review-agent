"""LoRA微调 — PeftModel手动训练 + merge"""
import json, os, numpy as np, torch
os.environ['HF_HUB_OFFLINE'] = '1'
from dotenv import load_dotenv; load_dotenv(".env")
from sentence_transformers import SentenceTransformer
from peft import LoraConfig, get_peft_model, TaskType
from torch.utils.data import DataLoader

CUAD = {"Document Name":"The name of the contract","Parties":"The two or more parties","Agreement Date":"The date of the contract","Effective Date":"The date when the contract is effective","Expiration Date":"On what date will the contract's initial term expire?","Renewal Term":"What is the renewal term after the initial term expires?","Notice Period To Terminate Renewal":"What is the notice period required to terminate renewal?","Governing Law":"Which state/country's law governs interpretation of the contract?","Most Favored Nation":"Is there a clause that if a third party gets better terms?","Non-Compete":"Restriction on competing","Exclusivity":"Exclusive dealing commitment","No-Solicit Of Customers":"Restricted from soliciting customers?","Competitive Restriction Exception":"Exceptions to Non-Compete, Exclusivity and No-Solicit","No-Solicit Of Employees":"Restriction on soliciting employees?","Non-Disparagement":"Requirement not to disparage?","Termination For Convenience":"Terminate without cause?","Rofr/Rofo/Rofn":"Right of first refusal?","Change Of Control":"Terminate on change of control?","Anti-Assignment":"Consent required for assignment?","IP Ownership Assignment":"Who owns IP created?","License Grant":"What license rights?","Affiliate License-Licensor":"Licensor affiliates use license?","Affiliate License-Licensee":"Licensee affiliates use license?","Covenant Not To Sue":"Covenant not to sue?","Non-Transferable License":"License non-transferable?","Cap On Liability":"Cap on liability?","Uncapped Liability":"Liabilities uncapped?","Indemnification":"Indemnification obligations?","Volume Restriction":"Volume restriction?","Payment Terms":"Payment terms?","Audit Rights":"Audit rights?","Warranty Duration":"Warranty duration?","Insurance":"Insurance requirements?","Third Party Beneficiary":"Third party beneficiary?","Revenue/Profit Sharing":"Revenue sharing?","Price Restrictions":"Price restrictions?","Minimum Commitment":"Minimum commitment?","Post-Termination Services":"Post-termination services?","Cure Period":"Cure period?","Source Code Escrow":"Source code escrow?","Perpetual License":"Perpetual license?"}

with open("data/cuad/ragas_eval.jsonl") as f:
    samples = [json.loads(line) for line in f if json.loads(line)["reference_context_ids"]]
pairs = [(s["user_input"][:2000], f'{c}: {CUAD[c]}') for s in samples for c in s["reference_context_ids"] if c in CUAD]
np.random.seed(42); np.random.shuffle(pairs)
train = pairs[:int(len(pairs)*0.8)]
print(f"Train: {len(train)} pairs",flush=True)

# Load model, encode all texts into embeddings, train with contrastive loss
print("Loading BGE-M3 + LoRA...",flush=True)
st = SentenceTransformer("BAAI/bge-m3", device="cuda", model_kwargs={"local_files_only":True})
base_model = st._first_module().auto_model
peft_model = get_peft_model(base_model, LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, r=8, lora_alpha=16, lora_dropout=0.1, target_modules=["query","key","value","dense"]))
st._first_module().auto_model = peft_model

opt = torch.optim.AdamW(peft_model.parameters(), lr=5e-5)
loader = DataLoader(train, batch_size=16, shuffle=True)
print(f"Epochs: 3, Steps: {len(loader)}",flush=True)

for epoch in range(3):
    total_loss = 0
    for i, (a, p) in enumerate(loader):
        # Encode anchor and positive
        emb_a = st.encode(a, show_progress_bar=False, convert_to_tensor=True, normalize_embeddings=True)
        emb_p = st.encode(p, show_progress_bar=False, convert_to_tensor=True, normalize_embeddings=True)
        
        # MultipleNegativesRankingLoss: in-batch cosine similarity
        scores = emb_a @ emb_p.T * 20  # temperature scale
        labels = torch.arange(len(emb_a), device=scores.device)
        loss = torch.nn.functional.cross_entropy(scores, labels)
        
        opt.zero_grad(); loss.backward(); opt.step()
        total_loss += loss.item()
        if (i+1) % 50 == 0:
            print(f"  epoch {epoch+1} step {i+1}/{len(loader)} loss: {loss.item():.4f}",flush=True)
    print(f"  epoch {epoch+1} avg loss: {total_loss/len(loader):.4f}",flush=True)

# Merge and save
print("Merging...",flush=True)
merged = peft_model.merge_and_unload()
st._first_module().auto_model = merged
st.save("models/bge-m3-lora-merged")
print("✅ models/bge-m3-lora-merged",flush=True)
