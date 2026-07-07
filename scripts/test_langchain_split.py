"""用 LangChain MarkdownHeaderTextSplitter 结构化 CUAD"""
import json, re
from langchain_text_splitters import MarkdownHeaderTextSplitter

with open("data/cuad/CUADv1.json") as f:
    cuad = json.load(f)

# 第一份合同前 5000 字
text = cuad["data"][0]["paragraphs"][0]["context"][:5000]

# 编号格式 → markdown headers
md = re.sub(r'(?m)^\s*(\d+\.\d+)\s+([A-Z][^\n]+)$', r'### \1 \2', text)
md = re.sub(r'(?m)^\s*(\d+)\.\s+([A-Z][A-Z\s,]+)$', r'## \1. \2', md)

# LangChain 自动拆分
splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("##", "section"), ("###", "subsection")],
    strip_headers=False,
)
docs = splitter.split_text(md)

print(f"拆出 {len(docs)} 个 sections\n")
for d in docs[:10]:
    sec = d.metadata.get("section", "")
    sub = d.metadata.get("subsection", "")
    content = d.page_content[:100].replace("\n", " ")
    print(f"  section={sec[:35]:35s} | sub={sub[:25]:25s} | {content}")
