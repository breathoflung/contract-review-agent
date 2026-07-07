"""
document_parser.py — 真实文档解析 (docling + tenacity)
======================================================
docling (IBM, 62.5K★) 替代手写正则:
  - PDF/DOCX → 结构化 DoclingDocument（标题层级/表格/段落/坐标）
  - 不再需要手写 _cn_num_to_int、re.finditer "第X条"、金额正则
  - LLM 只在 metadata 提取时调用一次

两级策略：
  Level 1: docling 结构化 + LLM 提取元信息（类型/签约方/金额/日期）
  Level 2: docling 结构化 + 规则分条（LLM 不可用时的兜底）
"""

import re
import time
from pathlib import Path
from typing import Optional

from ..config import config as get_config
from ..schemas import ContractMeta


def parse_pdf(file_path: str) -> dict:
    """解析 PDF 合同 → 结构化 dict。使用 docling 替代 pymupdf。"""
    return _parse_with_docling(file_path, source="pdf")


def parse_docx(file_path: str) -> dict:
    """解析 DOCX 合同 → 结构化 dict。使用 docling 替代 python-docx。"""
    return _parse_with_docling(file_path, source="docx")


def _parse_with_docling(file_path: str, source: str) -> dict:
    """docling 统一解析 PDF/DOCX → 提取结构化合同信息"""
    from docling.document_converter import DocumentConverter

    t0 = time.time()
    file_id = Path(file_path).stem

    converter = DocumentConverter()
    result = converter.convert(file_path)
    doc = result.document

    # ── 从 docling 输出构建 full_text ──
    full_text = doc.export_to_markdown()

    # ── 从 docling 的 section headers 提取条款 ──
    sections = _extract_sections_from_docling(doc)

    # ── LLM 提取元信息 ──
    try:
        meta_obj = _llm_extract_with_retry(full_text)
        meta = meta_obj.model_dump()
    except Exception:
        meta = _rule_extract_contract_meta(full_text)

    meta["id"] = file_id
    meta["_source"] = source
    meta["_parse_time"] = time.time() - t0
    if not meta.get("sections") and sections:
        meta["sections"] = sections
    elif not meta.get("sections"):
        meta["sections"] = _rule_extract_sections(full_text)

    return meta


def _extract_sections_from_docling(doc) -> list[dict]:
    """从 docling Document 的 markdown 输出按标题层级提取条款"""
    sections = []
    md_text = doc.export_to_markdown()
    current_section = None
    section_idx = 0

    for line in md_text.split("\n"):
        line = line.strip()
        if not line:
            continue

        # 检测 markdown 标题（# / ## / ###）
        is_heading = line.startswith("# ")
        if is_heading or line.startswith("## ") or line.startswith("### "):
            if current_section and current_section.get("content"):
                sections.append(current_section)
            section_idx += 1
            title = line.lstrip("#").strip()
            # 去掉 markdown 格式（粗体 ** 等）
            title = title.replace("**", "").replace("__", "").strip()
            current_section = {"num": section_idx, "title": title, "content": ""}
        elif current_section is not None:
            if current_section["content"]:
                current_section["content"] += "\n" + line
            else:
                current_section["content"] = line

    if current_section and current_section.get("content"):
        sections.append(current_section)

    return sections


# ═══════════════════════════════════════
# LLM 元信息提取
# ═══════════════════════════════════════

def _llm_extract_with_retry(text: str) -> ContractMeta:
    """指数退避重试"""
    import time as _time
    cfg = get_config().retry.document_parser

    last_error = None
    for attempt in range(cfg.max_attempts):
        try:
            return _llm_extract_contract_meta(text)
        except Exception as e:
            last_error = e
            if attempt < cfg.max_attempts - 1:
                delay = min(cfg.base_delay * (2 ** attempt), cfg.max_delay)
                _time.sleep(delay)
    raise last_error

def _llm_extract_contract_meta(text: str) -> ContractMeta:
    """LLM 从全文提取合同元信息 + 条款（with_structured_output）"""
    from langchain_deepseek import ChatDeepSeek

    llm_cfg = get_config().llm.document_parser
    doc_cfg = get_config().doc_parser
    truncated = text[:doc_cfg.llm_truncate_chars]

    prompt = f"""你是一位合同文档解析专家。请从以下合同文本中提取结构化信息。

要求：
1. type: 合同类型（如：采购合同、技术开发合同、保密协议、服务合同）
2. title: 合同名称
3. parties: 签约方，如 {{"甲方": "...", "乙方": "..."}}
4. amount: 合同金额（数字，无则为null）
5. sign_date: 签署日期（YYYY-MM-DD格式，无则为空字符串）
6. sections: 按"第X条"拆分条款，每条包含 num（编号）、title（标题）、content（完整内容）

合同文本：
{truncated}"""

    llm = ChatDeepSeek(
        model=llm_cfg.model,
        temperature=llm_cfg.temperature,
        api_key=get_config().deepseek_api_key,
    )
    structured_llm = llm.with_structured_output(ContractMeta, method="json_mode")
    return structured_llm.invoke(prompt)


# ═══════════════════════════════════════
# 规则兜底
# ═══════════════════════════════════════

def _rule_extract_contract_meta(text: str) -> dict:
    """规则兜底：提取元信息"""
    lines = [l.strip() for l in text.split("\n") if l.strip()]

    title = "未命名合同"
    for line in lines:
        if " | " in line and len(line.split("|")) >= 3:
            continue
        if len(line) > 3 and not line.startswith("第"):
            title = line
            break

    parties = {}
    for line in lines[:30]:
        m = re.search(r'甲\s*方(?:\([^)]*\))?\s*[：:]\s*(.+?)(?:[，,\s]|$)', line)
        if not m:
            m = re.search(r'甲\s*方(?:\([^)]*\))?\s*\|\s*(.+?)(?:\||$)', line)
        if m:
            parties["甲方"] = re.sub(r'\s*_{2,}\s*$', '', m.group(1).strip().rstrip("，,。_ "))

        m = re.search(r'乙\s*方(?:\([^)]*\))?\s*[：:]\s*(.+?)(?:[，,\s]|$)', line)
        if not m:
            m = re.search(r'乙\s*方(?:\([^)]*\))?\s*\|\s*(.+?)(?:\||$)', line)
        if m:
            parties["乙方"] = re.sub(r'\s*_{2,}\s*$', '', m.group(1).strip().rstrip("，,。_ "))

    amount = None
    for line in lines[:30]:
        m = re.search(
            r'(?:金额|总价|价款)[：:]\s*(?:人民币\s*)?[¥￥]?\s*([\d,]+(?:\.\d+)?)\s*(?:元|万)?', line
        )
        if m:
            val = float(m.group(1).replace(",", ""))
            amount = val * 10000 if "万" in line else val
            break

    sections = _rule_extract_sections(text)

    return {
        "type": "未知",
        "title": title,
        "parties": parties,
        "amount": amount,
        "sign_date": "",
        "sections": sections,
        "_rule_fallback": True,
    }


def _rule_extract_sections(text: str) -> list[dict]:
    """按 "第X条" 或数字编号拆分条款"""
    sections = []

    # 匹配 "第X条" — 支持中文数字一到九十九
    pattern = r'(?:^|\n)\s*第\s*([一二三四五六七八九十百千\d]+)\s*条\s*(.*?)(?=\n\s*第\s*[一二三四五六七八九十百千\d]+\s*条|\Z)'
    matches = list(re.finditer(pattern, text, re.DOTALL))

    if not matches:
        pattern_num = r'(?:^|\n)\s*(\d+)\s*[\.、）\)]\s*(.+?)(?=\n\s*\d+\s*[\.、）\)]|\Z)'
        matches = list(re.finditer(pattern_num, text, re.DOTALL))

    for i, m in enumerate(matches):
        num_str = m.group(1)
        num = _cn_num_to_int(num_str) if not num_str.isdigit() else int(num_str)
        section_text = m.group(0).strip()

        title_match = re.match(r'第\s*\S+\s*条\s*(.+)', section_text.split('\n')[0])
        section_title = title_match.group(1).strip() if title_match else f"第{num}条"

        content_lines = section_text.split('\n')[1:] if '\n' in section_text else [section_text]
        content = '\n'.join(content_lines).strip()
        if not content:
            content = section_text

        sections.append({"num": num, "title": section_title, "content": content[:500]})

    return sections


def _cn_num_to_int(cn: str) -> int:
    """中文数字 → int（支持一到九十九）"""
    mapping = {
        "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
        "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
    }
    if cn in mapping:
        return mapping[cn]
    # 处理 "二十" "三十五" 等
    if "十" in cn:
        parts = cn.split("十")
        tens = mapping.get(parts[0], 1) if parts[0] else 1
        ones = mapping.get(parts[1], 0) if len(parts) > 1 and parts[1] else 0
        return tens * 10 + ones
    return int(cn) if cn.isdigit() else 1
