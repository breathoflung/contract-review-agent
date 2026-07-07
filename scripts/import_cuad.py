"""CUAD → 中文翻译 + 结构化 → 跑审查"""
import json, sys
sys.path.insert(0, ".")
from dotenv import load_dotenv
load_dotenv(".env")
from langchain_deepseek import ChatDeepSeek

with open("data/cuad/CUADv1.json") as f:
    cuad = json.load(f)

# CUAD 41类 → 我们的policy规则映射
CUAD_MAP = {
    "Document Name": None,
    "Parties": None,
    "Agreement Date": None,
    "Effective Date": None,
    "Expiration Date": None,
    "Renewal Term": None,
    "Notice Period To Terminate Renewal": None,
    "Governing Law": "争议解决",
    "Most Favored Nation": None,
    "Non-Compete": None,
    "Exclusivity": None,
    "No-Solicit Of Customers": None,
    "Competitive Restriction Exception": None,
    "No-Solicit Of Employees": None,
    "Non-Disparagement": None,
    "Termination For Convenience": None,
    "Rofr/Rofo/Rofn": None,
    "Change Of Control": None,
    "Anti-Assignment": None,
    "IP Ownership Assignment": "知识产权",
    "License Grant": None,
    "Affiliate License-Licensor": None,
    "Affiliate License-Licensee": None,
    "Covenant Not To Sue": None,
    "Non-Transferable License": None,
    "Cap On Liability": "违约责任",
    "Uncapped Liability": "违约责任",
    "Indemnification": "违约责任",
    "Volume Restriction": None,
    "Payment Terms": "付款条件",
    "Audit Rights": None,
    "Warranty Duration": "质保条款",
    "Insurance": None,
    "Third Party Beneficiary": None,
    "Revenue/Profit Sharing": None,
    "Price Restrictions": "价格条款",
    "Minimum Commitment": None,
    "Post-Termination Services": None,
    "Cure Period": None,
    "Source Code Escrow": None,
    "Perpetual License": None,
}

llm = ChatDeepSeek(model="deepseek-chat", temperature=0.1)

contracts = []
for i in range(5):
    ex = cuad["data"][i]
    title = ex["title"]
    context = ""
    for p in ex["paragraphs"]:
        context += p["context"] + "\n"

    # Translate
    prompt = f"""Translate this English contract to Chinese. Keep the structure.

{context[:3000]}

Output as JSON:
{{"title": "中文标题", "sections": [{{"num": 1, "title": "条款标题", "content": "条款内容"}}, ...]}}

Split into 5-8 numbered sections. Only output JSON."""
    
    resp = llm.invoke(prompt)
    content = resp.content.strip()
    if "```" in content:
        content = content.split("```")[1]
        if content.startswith("json"):
            content = content[4:]
    
    try:
        c = json.loads(content)
        c["id"] = f"CUAD-{i+1:03d}"
        c["type"] = "采购合同"
        c["parties"] = {"甲方": "买方", "乙方": "卖方"}
        c["amount"] = 100000
        c["sign_date"] = "2024-01-01"
        c["source"] = "CUAD"
        contracts.append(c)
        
        # 提取CUAD标注 → 我们的格式
        risks = []
        for p in ex["paragraphs"]:
            for qa in p["qas"]:
                cat = qa["question"].split('"')[1] if '"' in qa["question"] else ""
                mapped = CUAD_MAP.get(cat)
                if mapped and qa["answers"]:
                    risks.append({"risk_type": mapped, "cuad_category": cat, "answer": qa["answers"][0]["text"][:80]})
        
        print(f"✅ CUAD-{i+1:03d}: {c['title'][:40]}, {len(c['sections'])}条款, {len(risks)}标注风险")
        
    except Exception as e:
        print(f"❌ CUAD-{i+1:03d}: {e}")

# Save
for c in contracts:
    with open(f"data/contracts/{c['id']}.json", "w", encoding="utf-8") as f:
        json.dump(c, f, ensure_ascii=False, indent=2)

with open("data/cuad/translated.json", "w", encoding="utf-8") as f:
    json.dump(contracts, f, ensure_ascii=False, indent=2)

print(f"\n✅ {len(contracts)}份CUAD合同翻译完成 → data/contracts/")
