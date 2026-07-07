"""
CUAD → RAGAS v6 — 完整标准管线
Step 1: CUADv1.json → 合并全文
Step 2: 合同→Markdown→MarkdownHeaderTextSplitter (strip_headers=False)
Step 3: GT 标注 → 内容匹配 (标准管线推荐方法A)
Step 4: 组装 SingleTurnSample JSONL
"""
import json, re, os
from langchain_text_splitters import MarkdownHeaderTextSplitter

os.environ['PYTHONUNBUFFERED'] = '1'

print("Loading CUAD...", flush=True)
with open("data/cuad/CUADv1.json") as f:
    cuad = json.load(f)

CUAD_CATEGORIES = {
    "Document Name": "The name of the contract",
    "Parties": "The two or more parties who signed the contract",
    "Agreement Date": "The date of the contract",
    "Effective Date": "The effective date of the contract",
    "Expiration Date": "Expiration date of the contract",
    "Renewal Term": "Renewal term after initial term expires",
    "Notice Period To Terminate Renewal": "Notice period to terminate renewal",
    "Governing Law": "State/country law governing the contract",
    "Most Favored Nation": "Most favored nation clause",
    "Non-Compete": "Non-compete restriction",
    "Exclusivity": "Exclusive dealing commitment",
    "No-Solicit Of Customers": "Restriction on soliciting customers",
    "Competitive Restriction Exception": "Exception to competitive restrictions",
    "No-Solicit Of Employees": "Restriction on soliciting employees",
    "Non-Disparagement": "Non-disparagement requirement",
    "Termination For Convenience": "Termination without cause",
    "Rofr/Rofo/Rofn": "Right of first refusal/offer/negotiation",
    "Change Of Control": "Termination on change of control",
    "Anti-Assignment": "Assignment consent required",
    "IP Ownership Assignment": "IP ownership assignment",
    "License Grant": "License rights granted",
    "Affiliate License-Licensor": "Licensor affiliates license",
    "Affiliate License-Licensee": "Licensee affiliates license",
    "Covenant Not To Sue": "Covenant not to sue",
    "Non-Transferable License": "Non-transferable license",
    "Cap On Liability": "Cap on liability",
    "Uncapped Liability": "Uncapped liability",
    "Indemnification": "Indemnification obligations",
    "Volume Restriction": "Volume restriction",
    "Payment Terms": "Payment terms",
    "Audit Rights": "Audit rights",
    "Warranty Duration": "Warranty duration",
    "Insurance": "Insurance requirements",
    "Third Party Beneficiary": "Third party beneficiary",
    "Revenue/Profit Sharing": "Revenue or profit sharing",
    "Price Restrictions": "Price restrictions",
    "Minimum Commitment": "Minimum commitment",
    "Post-Termination Services": "Post-termination services",
    "Cure Period": "Cure period",
    "Source Code Escrow": "Source code escrow",
    "Perpetual License": "Perpetual license",
}


def contract_to_markdown(text: str) -> str:
    """合同编号 → Markdown 标题。只保留明确的 section 编号。"""
    lines = text.split('\n')
    result = []
    for line in lines:
        s = line.strip()
        if not s:
            result.append('')
        elif re.match(r'^(?:ARTICLE|SECTION)\s+[IVX0-9]+', s, re.IGNORECASE):
            result.append(f'# {s}')
        elif re.match(r'^\d+\.\d+\.\d+\s+[A-Z]', s):
            result.append(f'#### {s}')
        elif re.match(r'^\d+\.\d+\s+[A-Z]', s):
            result.append(f'### {s}')
        elif re.match(r'^\d+\.\s+[A-Z][A-Z\s,]+', s):
            result.append(f'## {s}')
        else:
            result.append(s)
    return '\n'.join(result)


splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#","h1"),("##","h2"),("###","h3"),("####","h4")],
    strip_headers=False,
)

TEST = 510
all_samples = []
stats = {"total_chunks":0, "annotated_chunks":0, "total_gt":0, "content_matched":0, "unmapped":0}

print(f"Processing {TEST} contracts...", flush=True)
for i in range(TEST):
    ex = cuad["data"][i]
    cid = f"CUAD-{i+1:03d}"
    
    # Step 1: 合并全文
    text = ""
    for p in ex["paragraphs"]:
        text += p.get("context", "")
    
    # Step 2: 合同→Markdown→MarkdownHeaderTextSplitter
    md = contract_to_markdown(text)
    chunks = splitter.split_text(md)
    
    # Step 3: GT 标注 → 内容匹配（标准管线推荐方法A）
    # 收集所有 QA pair
    qa_pairs = []
    for p in ex["paragraphs"]:
        for qa in p["qas"]:
            if qa.get("is_impossible") or not qa.get("answers"):
                continue
            cat = qa["question"].split('"')[1] if '"' in qa["question"] else ""
            if cat not in CUAD_CATEGORIES:
                continue
            qa_pairs.append({
                "category": cat,
                "answer_text": qa["answers"][0]["text"],
            })
    
    # 逐 chunk 匹配 GT
    for chunk in chunks:
        content = chunk.page_content
        gt_cats = []
        for qa in qa_pairs:
            if qa["answer_text"] in content:
                gt_cats.append(qa["category"])
                stats["content_matched"] += 1
        
        if gt_cats:
            stats["annotated_chunks"] += 1
            stats["total_gt"] += len(gt_cats)
        
        stats["total_chunks"] += 1
        
        # 去重（一个 answer 可能匹配多个 chunk，保留首次匹配）
        sample = {
            "user_input": content[:3000],
            "reference_contexts": [f"{c}: {CUAD_CATEGORIES[c]}" for c in gt_cats],
            "reference_context_ids": gt_cats,
            "reference": f"{chunk.metadata.get('h2',chunk.metadata.get('h1','Preamble'))}: {', '.join(gt_cats)}" if gt_cats else "",
            "metadata": {
                "contract_id": cid,
                "h1": chunk.metadata.get("h1", ""),
                "h2": chunk.metadata.get("h2", ""),
                "h3": chunk.metadata.get("h3", ""),
                "chunk_index": len(all_samples),
            }
        }
        all_samples.append(sample)

# Step 4: 保存
out_path = "data/cuad/ragas_eval.jsonl"
with open(out_path, "w", encoding="utf-8") as f:
    for s in all_samples:
        f.write(json.dumps(s, ensure_ascii=False) + "\n")

total_gt = stats['content_matched'] + stats['unmapped']
print(f"\n{'='*50}")
print(f"ragas_eval v6 — Standard Pipeline")
print(f"{'='*50}")
print(f"  Contracts:        510")
print(f"  Chunks:           {stats['total_chunks']}")
print(f"  有标注 chunks:    {stats['annotated_chunks']}")
print(f"  GT 匹配数:        {stats['content_matched']}")
print(f"  未匹配:           {stats['unmapped']}")
print(f"  总样本:           {len(all_samples)}")
print(f"  正样本:           {stats['annotated_chunks']}")
print(f"  负样本:           {len(all_samples) - stats['annotated_chunks']}")
print(f"\n✅ {out_path}")
