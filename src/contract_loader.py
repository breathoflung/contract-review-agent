"""
contract_loader.py — 合同文档加载器

PDF RAG 第1层：类型识别 + 第2层：结构保留
=============================================

不是 "PDF转文本" 就完了。
步骤：
  1. 判断文档类型（原生文本 / 扫描件 / 图文混排）
  2. 选择对应的加载策略
  3. 保留文档结构（章节、条款、页码、表格）
  4. 产出 ContractDocument 结构体

对照 shopkeeper-agent 的 data loader 模式：
  MetadataLoader → MetaKnowledgeService.build()
合同审查版：
  ContractLoader → ClauseChunker → ClauseCleaner
"""

import json
import sys
import zipfile
import re
from pathlib import Path
from typing import Optional

# 确保 src/ 在 Python path 中（兼容脚本和模块两种运行方式）
sys.path.insert(0, str(Path(__file__).parent))

from contract_document import (
    ContractDocument, ContractClause, DocSection,
    DocType, ClauseType,
)


class ContractLoader:
    """合同文档加载器 — 统一入口
    
    支持格式：.json（已结构化的合同）、.docx、.txt
    未来扩展：.pdf（原生/扫描/混排）
    """
    
    def __init__(self):
        self.warnings: list[str] = []
    
    # ═══════════════════════════════════════
    # 主入口：根据文件类型分发
    # ═══════════════════════════════════════
    def load(self, file_path: Path) -> ContractDocument:
        """加载合同文件，自动检测类型
        
        Args:
            file_path: 合同文件路径
        
        Returns:
            结构化的 ContractDocument
        """
        self.warnings = []
        suffix = file_path.suffix.lower()
        
        if suffix == '.json':
            return self._load_json(file_path)
        elif suffix == '.docx':
            return self._load_docx(file_path)
        elif suffix == '.txt':
            return self._load_txt(file_path)
        elif suffix == '.pdf':
            return self._load_pdf(file_path)
        else:
            raise ValueError(f"不支持的文件格式: {suffix}")
    
    # ═══════════════════════════════════════
    # JSON 格式（已结构化的合同，如 CUAD 翻译后）
    # ═══════════════════════════════════════
    def _load_json(self, file_path: Path) -> ContractDocument:
        """加载 JSON 格式的结构化合同"""
        with open(file_path, encoding='utf-8') as f:
            data = json.load(f)
        
        # 跳过数组格式（如 GOV-contracts.json 是多个合同的列表）
        if isinstance(data, list):
            self.warnings.append(f"{file_path.name}: 数组格式，取第一个元素")
            if not data:
                raise ValueError(f"空数组: {file_path}")
            data = data[0]
        
        doc = ContractDocument(
            document_id=file_path.stem,
            title=data.get('title', file_path.stem),
            doc_type=DocType.NATIVE_TEXT,
            source_path=str(file_path),
            loader_method="json",
        )
        
        # 解析 sections
        sections = []
        raw_sections = data.get('sections', [])
        
        if isinstance(raw_sections, dict):
            raw_sections = [raw_sections]
        
        clause_idx = 0
        for sec in raw_sections:
            sec_num = str(sec.get('num', ''))
            sec_title = sec.get('title', '')
            
            doc_section = DocSection(
                number=sec_num,
                title=sec_title,
                level=1,
                page_start=1,
                page_end=1,
            )
            doc.sections.append(doc_section)
            
            # 解析该 section 下的 clauses
            raw_clauses = sec.get('clauses', [])
            if not raw_clauses:
                # 如果没有子条款，整个 section 作为一个 clause
                content = sec.get('content', '')
                if content.strip():
                    clause = ContractClause(
                        clause_id=f"{doc.document_id}-§{sec_num}",
                        clause_number=sec_num,
                        clause_title=sec_title,
                        clause_type=ClauseType.BOILERPLATE,
                        raw_text=content,
                        full_text=content,
                        document_id=doc.document_id,
                        page_number=1,
                        section_path=sec_title,
                    )
                    doc.clauses.append(clause)
                continue
            
            for clause_data in raw_clauses:
                clause_idx += 1
                clause_num = clause_data.get('num', str(clause_idx))
                clause_title = clause_data.get('title', '')
                clause_content = clause_data.get('content', '')
                
                # 判断条款类型
                clause_type = self._detect_clause_type(clause_title, clause_content)
                
                # 检测表格
                has_table, table_text = self._detect_table(clause_content)
                
                # 检测列表
                has_list, list_items = self._detect_list(clause_content)
                
                # 提取关键术语
                key_terms = self._extract_key_terms(clause_content)
                
                clause = ContractClause(
                    clause_id=f"{doc.document_id}-§{sec_num}.{clause_num}",
                    clause_number=f"{sec_num}.{clause_num}",
                    clause_title=clause_title,
                    clause_type=clause_type,
                    raw_text=clause_content,
                    full_text=clause_content,
                    document_id=doc.document_id,
                    page_number=1,
                    section_path=f"{sec_title} > {clause_title}" if clause_title else sec_title,
                    has_table=has_table,
                    table_text=table_text,
                    has_list=has_list,
                    list_items=list_items,
                    key_terms=key_terms,
                )
                doc.clauses.append(clause)
        
        return doc
    
    # ═══════════════════════════════════════
    # DOCX 格式（Word 合同）
    # ═══════════════════════════════════════
    def _load_docx(self, file_path: Path) -> ContractDocument:
        """加载 Word 格式合同
        
        用 python-docx 提取文本，尝试识别章节结构。
        失败则 fallback 到 XML 提取。
        """
        try:
            from docx import Document
            docx = Document(str(file_path))
            full_text = "\n".join(p.text for p in docx.paragraphs if p.text.strip())
            loader_method = "python-docx"
        except Exception:
            # Fallback: XML 提取
            full_text, loader_method = self._extract_docx_via_xml(file_path)
        
        doc = ContractDocument(
            document_id=file_path.stem,
            title=file_path.stem,
            doc_type=DocType.NATIVE_TEXT,
            source_path=str(file_path),
            loader_method=loader_method,
        )
        
        # 尝试识别章节结构
        sections = self._parse_doc_sections(full_text)
        doc.sections = sections
        
        # 把每个 section 转成 clause
        for sec in sections:
            # 尝试在该 section 内找条款编号
            clause_parts = self._split_into_clauses(sec, full_text)
            for clause_num, clause_title, clause_text in clause_parts:
                clause_type = self._detect_clause_type(clause_title, clause_text)
                has_table, table_text = self._detect_table(clause_text)
                key_terms = self._extract_key_terms(clause_text)
                
                clause = ContractClause(
                    clause_id=f"{doc.document_id}-§{clause_num}",
                    clause_number=clause_num,
                    clause_title=clause_title,
                    clause_type=clause_type,
                    raw_text=clause_text,
                    full_text=clause_text,
                    document_id=doc.document_id,
                    page_number=1,
                    section_path=f"{sec.title} > {clause_title}" if clause_title else sec.title,
                    has_table=has_table,
                    table_text=table_text,
                    key_terms=key_terms,
                )
                doc.clauses.append(clause)
        
        return doc
    
    # ═══════════════════════════════════════
    # TXT 格式（纯文本合同）
    # ═══════════════════════════════════════
    def _load_txt(self, file_path: Path) -> ContractDocument:
        """加载纯文本合同"""
        with open(file_path, encoding='utf-8') as f:
            full_text = f.read()
        
        doc = ContractDocument(
            document_id=file_path.stem,
            title=file_path.stem,
            doc_type=DocType.NATIVE_TEXT,
            source_path=str(file_path),
            loader_method="txt",
        )
        
        sections = self._parse_doc_sections(full_text)
        doc.sections = sections
        
        for sec in sections:
            clause_parts = self._split_into_clauses(sec, full_text)
            for clause_num, clause_title, clause_text in clause_parts:
                clause = ContractClause(
                    clause_id=f"{doc.document_id}-§{clause_num}",
                    clause_number=clause_num,
                    clause_title=clause_title,
                    clause_type=self._detect_clause_type(clause_title, clause_text),
                    raw_text=clause_text,
                    full_text=clause_text,
                    document_id=doc.document_id,
                    page_number=1,
                    section_path=f"{sec.title} > {clause_title}" if clause_title else sec.title,
                    key_terms=self._extract_key_terms(clause_text),
                )
                doc.clauses.append(clause)
        
        return doc
    
    # ═══════════════════════════════════════
    # PDF 格式（未来扩展）
    # ═══════════════════════════════════════
    def _load_pdf(self, file_path: Path) -> ContractDocument:
        """加载 PDF 合同
        
        第1层：判断 PDF 类型（原生/扫描/混排）
        第2层：选择加载策略
        """
        # TODO: 通过 pymupdf/pdfplumber 检测 PDF 类型
        # 当前先标记为原生文本，后续按需扩展 OCR/多模态
        doc = ContractDocument(
            document_id=file_path.stem,
            title=file_path.stem,
            doc_type=DocType.NATIVE_TEXT,
            source_path=str(file_path),
            loader_method="pdf-pymupdf",
        )
        
        try:
            import fitz  # pymupdf
            pdf = fitz.open(str(file_path))
            doc.total_pages = len(pdf)
            
            full_text = ""
            for page_num in range(len(pdf)):
                page = pdf[page_num]
                text = page.get_text()
                full_text += text + "\n"
            
            # 按页分割章节
            sections = self._parse_doc_sections(full_text)
            doc.sections = sections
            
            # 条款解析
            for sec in sections:
                clause_parts = self._split_into_clauses(sec, full_text)
                for clause_num, clause_title, clause_text in clause_parts:
                    # 推断页码（基于文本位置）
                    estimated_page = self._estimate_page(clause_text, full_text, doc.total_pages)
                    
                    clause = ContractClause(
                        clause_id=f"{doc.document_id}-§{clause_num}",
                        clause_number=clause_num,
                        clause_title=clause_title,
                        clause_type=self._detect_clause_type(clause_title, clause_text),
                        raw_text=clause_text,
                        full_text=clause_text,
                        document_id=doc.document_id,
                        page_number=estimated_page,
                        section_path=f"{sec.title} > {clause_title}" if clause_title else sec.title,
                        key_terms=self._extract_key_terms(clause_text),
                    )
                    doc.clauses.append(clause)
            
            pdf.close()
        except ImportError:
            doc.loader_warnings.append("pymupdf 未安装，跳过 PDF 文本提取")
        except Exception as e:
            doc.loader_warnings.append(f"PDF 加载异常: {e}")
        
        return doc
    
    # ═══════════════════════════════════════
    # 辅助方法
    # ═══════════════════════════════════════
    
    def _extract_docx_via_xml(self, file_path: Path) -> tuple[str, str]:
        """XML fallback: 从 .docx 的 XML 中提取文本（含文本框）"""
        try:
            with zipfile.ZipFile(str(file_path), 'r') as z:
                xml = z.read('word/document.xml').decode('utf-8')
            texts = re.findall(r'<w:t(?: [^>]*)?>(.*?)</w:t>', xml, re.DOTALL)
            return ''.join(texts), "xml_fallback"
        except Exception:
            return "", "xml_failed"
    
    def _parse_doc_sections(self, text: str) -> list[DocSection]:
        """从文本中识别章节结构
        
        中文合同常见格式：
          第X章 / 第X条 / 一、/ 1. / 第一条
        """
        sections = []
        # 匹配 "第X章" 或 "第X条" 或 "一、" 或 "1."
        pattern = r'(?:^|\n)\s*(第[一二三四五六七八九十百千\d]+[章节条]|[\d一二三四五六七八九十]+[、.．])\s*(.+?)(?=\n|$)'
        matches = re.findall(pattern, text, re.MULTILINE)
        
        for i, (num, title) in enumerate(matches):
            sections.append(DocSection(
                number=num,
                title=title.strip() if title else "",
                level=1,
                page_start=1,
                page_end=1,
            ))
        
        if not sections:
            # 如果没有章节结构，整个文档作为一个 section
            sections.append(DocSection(
                number="1", title="合同正文", level=1, page_start=1, page_end=1
            ))
        
        return sections
    
    def _split_into_clauses(self, section: DocSection, full_text: str) -> list[tuple]:
        """在 section 内识别子条款"""
        # 尝试找 "第X条" 模式
        pattern = r'第[一二三四五六七八九十百千\d]+条\s*(.+?)(?=第[一二三四五六七八九十百千\d]+条|$)'
        matches = re.findall(pattern, full_text, re.DOTALL)
        
        if matches:
            clauses = []
            for i, content in enumerate(matches):
                clauses.append((f"{section.number}.{i+1}", f"第{i+1}条", content.strip()))
            return clauses
        
        # 没有子条款，整个 section 作为一个 clause
        return [(section.number, section.title, full_text[:2000])]
    
    def _detect_clause_type(self, title: str, content: str) -> ClauseType:
        """根据标题和内容判断条款类型"""
        text = (title + " " + content).lower()
        
        if any(kw in text for kw in ['支付', '付款', '价格', '费用', '金额', '价款']):
            return ClauseType.PAYMENT
        if any(kw in text for kw in ['责任', '赔偿', '违约金', 'liability', 'indemnif']):
            return ClauseType.LIABILITY
        if any(kw in text for kw in ['知识产权', '专利', '商标', '著作权', 'ip', 'intellectual']):
            return ClauseType.IP
        if any(kw in text for kw in ['终止', '解除', 'terminat']):
            return ClauseType.TERMINATION
        if any(kw in text for kw in ['管辖', '争议', '仲裁', '法律适用', 'governing']):
            return ClauseType.GOVERNING
        if any(kw in text for kw in ['定义', '释义', 'defin']):
            return ClauseType.DEFINITION
        if any(kw in text for kw in ['义务', '保证', '承诺', 'obligation']):
            return ClauseType.OBLIGATION
        if any(kw in text for kw in ['附件', '附录', 'schedule', 'exhibit']):
            return ClauseType.SCHEDULE
        
        return ClauseType.BOILERPLATE
    
    def _detect_table(self, text: str) -> tuple[bool, Optional[str]]:
        """检测文本中是否含表格，尝试提取表格内容"""
        # 简单检测：连续多行的 "|" 分隔或制表符
        lines = text.split('\n')
        pipe_lines = [l for l in lines if l.count('|') >= 2]
        if len(pipe_lines) >= 2:
            return True, '\n'.join(pipe_lines)
        
        tab_lines = [l for l in lines if l.count('\t') >= 2]
        if len(tab_lines) >= 2:
            return True, '\n'.join(tab_lines)
        
        return False, None
    
    def _detect_list(self, text: str) -> tuple[bool, list[str]]:
        """检测文本中的列表项"""
        list_pattern = r'(?:^|\n)\s*[（(]?[\d一二三四五六七八九十]+[）.])]?\s*(.+?)(?=\n|$)'
        items = re.findall(list_pattern, text, re.MULTILINE)
        if len(items) >= 2:
            return True, [item.strip() for item in items]
        return False, []
    
    def _extract_key_terms(self, text: str) -> list[str]:
        """从条款文本中提取关键术语
        
        识别金额、百分比、期限、人名/公司名等实体。
        """
        terms = []
        
        # 金额
        money = re.findall(r'(?:人民币|美元|欧元)?\s*[\d,]+(?:\.\d{1,2})?\s*(?:元|美元|万元|万)', text)
        terms.extend(money[:3])
        
        # 百分比
        pct = re.findall(r'\d{1,3}(?:\.\d)?%', text)
        terms.extend(pct[:3])
        
        # 期限
        deadline = re.findall(r'\d+\s*(?:个?\s*(?:工作日|天|日|月|年))', text)
        terms.extend(deadline[:3])
        
        return terms
    
    def _estimate_page(self, clause_text: str, full_text: str, total_pages: int) -> int:
        """根据文本位置估算页码"""
        pos = full_text.find(clause_text[:50])
        if pos < 0:
            return 1
        ratio = pos / max(len(full_text), 1)
        return max(1, min(total_pages, int(ratio * total_pages) + 1))
