"""LoRA微调 — SentenceTransformerTrainer (官方推荐)"""
import json, os, numpy as np
os.environ['HF_HUB_OFFLINE'] = '1'
from dotenv import load_dotenv; load_dotenv(".env")
import torch; print(f"PyTorch {torch.__version__} CUDA={torch.cuda.is_available()}",flush=True)
from sentence_transformers import SentenceTransformer
from sentence_transformers.losses import MultipleNegativesRankingLoss
from sentence_transformers.training_args import SentenceTransformerTrainingArguments
from sentence_transformers.trainer import SentenceTransformerTrainer
from datasets import Dataset
from peft import LoraConfig, get_peft_model, TaskType

CUAD = {"Document Name":"The name","Parties":"Parties","Agreement Date":"Date","Effective Date":"Effective","Expiration Date":"Expiration","Renewal Term":"Renewal","Notice Period To Terminate Renewal":"Notice","Governing Law":"Law","Most Favored Nation":"MFN","Non-Compete":"Non-compete","Exclusivity":"Exclusivity","No-Solicit Of Customers":"No-solicit","Competitive Restriction Exception":"Exception","No-Solicit Of Employees":"No-solicit","Non-Disparagement":"Non-disparage","Termination For Convenience":"Termination","Rofr/Rofo/Rofn":"ROFR","Change Of Control":"Change","Anti-Assignment":"Assignment","IP Ownership Assignment":"IP","License Grant":"License","Affiliate License-Licensor":"Affiliate","Affiliate License-Licensee":"Licensee","Covenant Not To Sue":"Covenant","Non-Transferable License":"Non-transfer","Cap On Liability":"Cap","Uncapped Liability":"Uncapped","Indemnification":"Indemnity","Volume Restriction":"Volume","Payment Terms":"Payment","Audit Rights":"Audit","Warranty Duration":"Warranty","Insurance":"Insurance","Third Party Beneficiary":"Third party","Revenue/Profit Sharing":"Revenue","Price Restrictions":"Price","Minimum Commitment":"Minimum","Post-Termination Services":"Post-termination","Cure Period":"Cure","Source Code Escrow":"Escrow","Perpetual License":"Perpetual"}

with open("data/cuad/ragas_eval.jsonl") as f:
    samples = [json.loads(line) for line in f if json.loads(line)["reference_context_ids"]]
pairs = [(s["user_input"][:2000], f'{c}: {CUAD[c]}') for s in samples for c in s["reference_context_ids"] if c in CUAD]
np.random.seed(42); np.random.shuffle(pairs)
train = pairs[:int(len(pairs)*0.8)]
print(f"Train: {len(train)} pairs",flush=True)

ds = Dataset.from_dict({"anchor": [p[0] for p in train], "positive": [p[1] for p in train]})

print("Loading BGE-M3 + LoRA...",flush=True)
model = SentenceTransformer("BAAI/bge-m3", device="cuda", model_kwargs={"local_files_only":True})
peft_model = get_peft_model(model._first_module().auto_model, LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, r=16, lora_alpha=32, lora_dropout=0.1, target_modules=["query","key","value","dense"]))
model._first_module().auto_model = peft_model

loss = MultipleNegativesRankingLoss(model)
args = SentenceTransformerTrainingArguments(output_dir="models/lora-adapter", num_train_epochs=3, per_device_train_batch_size=16, warmup_ratio=0.1, learning_rate=2e-5, fp16=True, eval_strategy="no", save_strategy="no", logging_steps=50, report_to="none")
trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=ds, loss=loss)
trainer.train()

peft_model.save_pretrained("models/lora-adapter")
print("✅ models/lora-adapter",flush=True)
