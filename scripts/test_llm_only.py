"""纯LLM能力测试"""
import json, os, sys
sys.path.insert(0, ".")
from dotenv import load_dotenv
load_dotenv(".env")
from langchain_deepseek import ChatDeepSeek

with open("data/contracts/C-001.json") as f:
    c = json.load(f)

rules = []
for pf in ["data/policies/procurement.json"]:
    with open(pf) as f:
        for r in json.load(f)["rules"]:
            rules.append(r)

rules_text = ""
for i, r in enumerate(rules):
    rules_text += f"[{i+1}] {r['category']} ({r['severity']}): {r['description'][:100]}\n"

for section in [c["sections"][5], c["sections"][6]]:  # §6 违约责任, §7 争议解决
    text = f"{section['title']}: {section['content']}"
    prompt = f"""你是合同审查专家。以下是合同条款和所有政策规则。

## 条款
{text[:500]}

## 全部规则
{rules_text}

## 任务
逐条判断每条规则是否适用于该条款。只输出 YES 的规则编号。
格式: [1, 5, 7]

只输出数组。"""

    llm = ChatDeepSeek(model="deepseek-chat", temperature=0)
    resp = llm.invoke(prompt)
    print(f"§{section['num']} {section['title']}")
    print(f"  LLM: {resp.content.strip()}")
    print()
