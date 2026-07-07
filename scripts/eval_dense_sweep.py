"""最简版：BGE-M3 encode → 扫 top_n（无 BM25，无 Reranker）"""
import json, time, os, numpy as np

os.environ.pop("SSL_CERT_FILE", None)
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document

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

with open("data/cuad/ragas_eval.jsonl") as f:
    samples = [json.loads(line) for line in f][:112]

print("Loading BGE-M3...", flush=True)
st = SentenceTransformer("BAAI/bge-m3", device="cuda", model_kwargs={"local_files_only": True})

print("Encoding...", flush=True)
t0 = time.time()
doc_embs = st.encode([d.page_content for d in policy_docs], normalize_embeddings=True, show_progress_bar=True)
query_embs = st.encode([s["user_input"][:2000] for s in samples], normalize_embeddings=True, show_progress_bar=True)
print(f"  {time.time()-t0:.0f}s", flush=True)

# Sweep top_n (dense only)
print(f"\n{'='*55}")
print(f"Dense only (BGE-M3 top-20) — sweep top_n cutoff")
print(f"{'='*55}")
print(f"{'top_n':<8} {'Recall':<10} {'Precision':<12} {'F1':<10}")
print(f"{'='*55}")

results = []
for top_n in [5, 6, 7, 8, 9, 10, 12, 15, 20]:
    tg = tm = tr = 0
    for i, s in enumerate(samples):
        q_emb = query_embs[i]
        top_idx = np.argsort(-(q_emb @ doc_embs.T))[:top_n]
        ret_ids = [cats[j] for j in top_idx]
        gt = s.get("reference_context_ids", [])
        if gt:
            m = len(set(gt) & set(ret_ids))
            tg += len(gt); tm += m; tr += len(ret_ids)
    r = tm / max(1, tg)
    p = tm / max(1, tr)
    f1 = 2*r*p/(r+p) if r+p > 0 else 0
    results.append((top_n, r, p, f1))
    print(f"{top_n:<8} {r:>7.2%}   {p:>7.2%}    {f1:>7.2%}")

best = max(results, key=lambda x: x[3])
print(f"\nBest F1 (dense only): top_n={best[0]}  R={best[1]:.2%}  P={best[2]:.2%}  F1={best[3]:.2%}")

# Baseline from earlier
print(f"\nFull pipeline (reranker top-8):  Recall 50.15%  F1 40.25%")
print(f"Dense top-20 (no filter):       Recall 59.94%  Precision 16.07%  F1 25.34%")
