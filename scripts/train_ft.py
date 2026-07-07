"""BGE-M3 全参数微调"""
import json, os, numpy as np
os.environ['HF_HUB_OFFLINE'] = '1'
from dotenv import load_dotenv; load_dotenv(".env")
import torch; print(f"PyTorch {torch.__version__} CUDA={torch.cuda.is_available()}",flush=True)
from sentence_transformers import SentenceTransformer, losses, InputExample
from torch.utils.data import DataLoader

CUAD = {"Document Name":"The name of the contract","Parties":"The two or more parties","Agreement Date":"The date of the contract","Effective Date":"The date when the contract is effective","Expiration Date":"On what date will the contract's initial term expire?","Renewal Term":"What is the renewal term after the initial term expires?","Notice Period To Terminate Renewal":"What is the notice period required to terminate renewal?","Governing Law":"Which state/country's law governs interpretation of the contract?","Most Favored Nation":"Is there a clause that if a third party gets better terms?","Non-Compete":"Restriction on competing","Exclusivity":"Exclusive dealing commitment","No-Solicit Of Customers":"Restricted from soliciting customers?","Competitive Restriction Exception":"Exceptions to Non-Compete, Exclusivity and No-Solicit","No-Solicit Of Employees":"Restriction on soliciting employees?","Non-Disparagement":"Requirement not to disparage?","Termination For Convenience":"Terminate without cause?","Rofr/Rofo/Rofn":"Right of first refusal?","Change Of Control":"Terminate on change of control?","Anti-Assignment":"Consent required for assignment?","IP Ownership Assignment":"Who owns IP created?","License Grant":"What license rights?","Affiliate License-Licensor":"Licensor affiliates use license?","Affiliate License-Licensee":"Licensee affiliates use license?","Covenant Not To Sue":"Covenant not to sue?","Non-Transferable License":"License non-transferable?","Cap On Liability":"Cap on liability?","Uncapped Liability":"Liabilities uncapped?","Indemnification":"Indemnification obligations?","Volume Restriction":"Volume restriction?","Payment Terms":"Payment terms?","Audit Rights":"Audit rights?","Warranty Duration":"Warranty duration?","Insurance":"Insurance requirements?","Third Party Beneficiary":"Third party beneficiary?","Revenue/Profit Sharing":"Revenue sharing?","Price Restrictions":"Price restrictions?","Minimum Commitment":"Minimum commitment?","Post-Termination Services":"Post-termination services?","Cure Period":"Cure period?","Source Code Escrow":"Source code escrow?","Perpetual License":"Perpetual license?"}

with open("data/cuad/ragas_eval.jsonl") as f:
    samples = [json.loads(line) for line in f if json.loads(line)["reference_context_ids"]]
pairs = [InputExample(texts=[s["user_input"][:2000], f'{c}: {CUAD[c]}']) for s in samples for c in s["reference_context_ids"] if c in CUAD]
np.random.seed(42); np.random.shuffle(pairs)
train = pairs[:int(len(pairs)*0.8)]
print(f"Train: {len(train)} pairs (total: {len(pairs)})",flush=True)

print("Loading BGE-M3...",flush=True)
model = SentenceTransformer("BAAI/bge-m3", device="cuda", model_kwargs={"local_files_only": True})
loss = losses.MultipleNegativesRankingLoss(model)
loader = DataLoader(train, batch_size=8, shuffle=True)

print(f"Full FT 3 epochs ({len(loader)} steps/epoch)...",flush=True)
model.fit(train_objectives=[(loader, loss)], epochs=3, warmup_steps=100, optimizer_params={'lr': 1e-5}, use_amp=True, show_progress_bar=True)
model.save("models/bge-m3-ft")
print("✅ models/bge-m3-ft",flush=True)
