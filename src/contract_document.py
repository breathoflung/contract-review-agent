"""
contract_document.py — 合同文档结构体

PDF RAG 第1-2层：类型识别 + 结构保留
============================================

合同文档不是纯文本。每一段内容必须知道自己在原文里的位置——
页码、章节、条款编号、附件关系。这样检索到的 chunk 才能溯源。

对照 shopkeeper-agent 的 MetaKnowledgeService 模式：
  Entity → Repository → Service
合同审查版：
  ContractDocument → ClauseChunker → ClauseCleaner
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class DocType(Enum):
    """PDF RAG 第1层：文档类型识别"""
    NATIVE_TEXT = "native_text"       # 原生文本（Word导出的PDF、数字化合同）
    SCANNED = "scanned"               # 扫描件（需OCR）
    MIXED = "mixed"                   # 图文混排（有表格、签章、流程图）


class ClauseType(Enum):
    """条款类型"""
    DEFINITION = "definition"         # 定义条款
    OBLIGATION = "obligation"         # 义务条款
    PAYMENT = "payment"               # 付款条款
    LIABILITY = "liability"           # 责任条款
    IP = "ip"                         # 知识产权
    TERMINATION = "termination"       # 终止条款
    GOVERNING = "governing"           # 管辖/争议解决
    BOILERPLATE = "boilerplate"       # 格式条款
    SCHEDULE = "schedule"             # 附件/附录


@dataclass
class DocSection:
    """文档章节"""
    number: str                       # 章节编号，如 "2"、"2.1"、"附件一"
    title: str                        # 章节标题
    level: int                        # 层级深度 (1=章, 2=节, 3=条)
    page_start: int                   # 起始页码
    page_end: int                     # 结束页码
    parent_number: Optional[str] = None  # 父章节编号


@dataclass
class ContractClause:
    """合同条款 — 最小语义单元
    
    不是随意切成500字的片段。
    一个条款 = 一个完整的权利义务陈述，保留原文结构和页码。
    """
    
    # ── 定位信息（PDF RAG 第2层：结构保留） ──
    clause_id: str                    # 唯一标识，如 "C-001-§4.2"
    clause_number: str                # 条款编号，如 "4.2"、"第七条第二款"
    clause_title: str                 # 条款标题
    clause_type: ClauseType           # 条款类型
    
    # ── 原文内容 ──
    raw_text: str                     # 原始文本（保留原文措辞）
    full_text: str                    # 完整条款文本（含子条款）
    
    # ── 位置溯源（PDF RAG 核心：每段内容知道自己在哪） ──
    document_id: str                  # 所属文档
    page_number: int                  # 所在页码
    section_path: str                 # 章节路径，如 "第四章 > 第二节 > 付款条款"
    parent_clause_id: Optional[str] = None  # 父条款（子条款时用）
    
    # ── 表格/列表（PDF RAG 第2层：特殊元素单独处理） ──
    has_table: bool = False           # 是否包含表格
    table_text: Optional[str] = None  # 表格的结构化文本
    has_list: bool = False            # 是否包含列表
    list_items: list[str] = field(default_factory=list)
    
    # ── 语义增强（PDF RAG 第3层：chunk 带上下文） ──
    chunk_context: str = ""           # 给模型的上下文说明
    key_terms: list[str] = field(default_factory=list)  # 关键术语
    
    def __post_init__(self):
        """自动生成上下文说明"""
        if not self.chunk_context:
            self.chunk_context = (
                f"本段来自合同「{self.document_id}」"
                f"第{self.page_number}页，"
                f"属于{self.section_path}，"
                f"条款编号{self.clause_number}「{self.clause_title}」。"
                f"条款类型：{self.clause_type.value}。"
            )
    
    def to_chunk_text(self) -> str:
        """生成带上下文的 chunk 文本（给 embedding 用）"""
        parts = [self.chunk_context]
        if self.table_text:
            parts.append(f"[表格内容] {self.table_text}")
        parts.append(self.raw_text)
        if self.key_terms:
            parts.append(f"[关键术语] {'; '.join(self.key_terms)}")
        return "\n".join(parts)
    
    def to_metadata(self) -> dict:
        """生成 chunk metadata（给检索和引用用）"""
        return {
            "clause_id": self.clause_id,
            "clause_number": self.clause_number,
            "clause_title": self.clause_title,
            "clause_type": self.clause_type.value,
            "document_id": self.document_id,
            "page_number": self.page_number,
            "section_path": self.section_path,
            "has_table": self.has_table,
            "has_list": self.has_list,
            "key_terms": self.key_terms,
        }


@dataclass
class ContractDocument:
    """合同文档 — 结构化表示
    
    不是一坨纯文本。
    保留：文档类型、元信息、章节树、条款列表、页码映射。
    """
    
    document_id: str                  # 文档唯一标识
    title: str                        # 合同标题
    doc_type: DocType                 # 文档类型（原生/扫描/混排）
    source_path: Optional[str] = None # 原始文件路径
    
    # ── 元信息 ──
    parties: list[str] = field(default_factory=list)       # 签约方
    effective_date: Optional[str] = None                    # 生效日期
    expiration_date: Optional[str] = None                   # 到期日期
    total_pages: int = 0                                    # 总页数
    
    # ── 结构 ──
    sections: list[DocSection] = field(default_factory=list)  # 章节树
    clauses: list[ContractClause] = field(default_factory=list)  # 条款列表
    
    # ── 特殊元素 ──
    has_attachments: bool = False     # 是否有附件
    attachment_ids: list[str] = field(default_factory=list)
    has_signatures: bool = False      # 是否有签章页
    
    # ── 加载信息（PDF RAG 第1层：记录怎么加载的） ──
    loader_method: str = ""           # "python-docx" | "xml" | "ocr" | "multimodal"
    loader_warnings: list[str] = field(default_factory=list)  # 加载过程中的警告
    
    def to_context_summary(self) -> str:
        """生成合同摘要（给 Agent 的 system prompt 用）"""
        return (
            f"合同「{self.title}」(ID:{self.document_id})\n"
            f"类型: {self.doc_type.value} | 加载方式: {self.loader_method}\n"
            f"签约方: {', '.join(self.parties) if self.parties else '未识别'}\n"
            f"共 {self.total_pages} 页, {len(self.sections)} 个章节, "
            f"{len(self.clauses)} 个条款\n"
            f"{'含附件' if self.has_attachments else '无附件'}"
            f"{' | 含签章页' if self.has_signatures else ''}"
        )
