"""用 DeepSeek 生成真实风格采购合同"""
import json, sys
sys.path.insert(0, ".")
from dotenv import load_dotenv
load_dotenv(".env")
from langchain_deepseek import ChatDeepSeek

PROMPT = """生成一份中国政府采购网风格的采购合同公告JSON。格式如下:

{
  "id": "GOV-00X",
  "type": "采购合同",
  "title": "XXXX采购项目合同公告",
  "parties": {"甲方": "XXX单位", "乙方": "中标公司全称"},
  "amount": 金额数字,
  "sign_date": "YYYY-MM-DD",
  "source": "中国政府采购网",
  "sections": [
    {"num": 1, "title": "合同标的", "content": "详细描述采购内容...至少50字"},
    {"num": 2, "title": "合同金额与付款方式", "content": "金额+付款条件...至少80字"},
    {"num": 3, "title": "交货时间与地点", "content": "具体时间+地点...至少50字"},
    {"num": 4, "title": "质量保证与验收标准", "content": "质保期限+验收条款...至少80字"},
    {"num": 5, "title": "售后服务", "content": "服务内容+响应时间...至少50字"},
    {"num": 6, "title": "违约责任", "content": "详细的违约条款...至少80字"},
    {"num": 7, "title": "争议解决", "content": "争议解决方式...至少50字"}
  ]
}

要求:
- 甲方是真实存在的政府/事业单位名称变体
- 金额在10万-500万之间
- 条款措辞模仿真实采购合同风格(不要过于理想化,可以有一些模糊措辞)
- 违约责任条款要体现真实合同常见的一边倒倾向

只输出JSON，不要其他内容。"""

llm = ChatDeepSeek(model="deepseek-chat", temperature=0.8)
contracts = []
for i in range(1, 6):
    resp = llm.invoke(PROMPT)
    content = resp.content.strip()
    if "```" in content:
        content = content.split("```")[1]
        if content.startswith("json"):
            content = content[4:]
    try:
        c = json.loads(content)
        c["id"] = f"GOV-{i:03d}"
        contracts.append(c)
        print(f"✅ {c['id']}: {c['title'][:40]}")
    except Exception as e:
        print(f"❌ fail: {e}")

with open("data/contracts/GOV-contracts.json", "w", encoding="utf-8") as f:
    json.dump(contracts, f, ensure_ascii=False, indent=2)
# Also write individual files for ContractLoader
for c in contracts:
    cid = c["id"]
    with open(f"data/contracts/{cid}.json", "w", encoding="utf-8") as f:
        json.dump(c, f, ensure_ascii=False, indent=2)
print(f"\n✅ 生成 {len(contracts)} 份合同")
