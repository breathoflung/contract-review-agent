"""
contract_tools.py — Agent 工具链

PDF RAG 第4层：Agent 按需调用工具，不一次性塞全文
==================================================

每个工具是一个 LangChain Tool，Agent 在需要时调用：
  search_contract   → 检索相关条款
  read_clause       → 读取指定条款全文
  extract_table     → 抽取表格
  get_contract_info → 获取合同元信息
  cite_source       → 返回带页码/条款号的引用

面试可以直接讲这套工具链设计。
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent))

from contract_document import ContractDocument
from contract_chunker import ClauseChunker, SemanticChunk


@dataclass
class SearchResult:
    """检索结果 — 带溯源信息"""
    chunk: SemanticChunk
    score: float
    citation: str                     # 可引用格式: "合同C-001 第3页 §4.2 付款条款"


class ContractToolkit:
    """合同审查 Agent 工具集
    
    对照 Anthropic 的 "prompt engineering your tools" 原则：
      每个工具有清晰的描述、参数、成功/失败返回格式
    
    面试要点：
      - 不把整份合同塞进 context → Token 省 90%+
      - 每个检索结果带页码和条款号 → 可溯源
      - 表格单独抽取 → 不会被段落切碎
    """
    
    def __init__(self, documents: dict[str, ContractDocument]):
        """
        Args:
            documents: document_id → ContractDocument 的映射
        """
        self.documents = documents
        self.chunker = ClauseChunker()
        
        # 预计算所有 chunk
        self._all_chunks: dict[str, list[SemanticChunk]] = {}
        self._chunk_index: dict[str, SemanticChunk] = {}
        
        for doc_id, doc in documents.items():
            chunks = self.chunker.chunk_document(doc)
            # 填充 document_title
            for c in chunks:
                c.metadata.document_title = doc.title
            self._all_chunks[doc_id] = chunks
            for c in chunks:
                self._chunk_index[c.chunk_id] = c
    
    # ═══════════════════════════════════════
    # Tool 1: search_contract
    # ═══════════════════════════════════════
    def search_contract(
        self, 
        query: str, 
        document_id: Optional[str] = None,
        clause_type: Optional[str] = None,
        top_k: int = 5,
    ) -> str:
        """检索合同中的相关条款
        
        这是 Agent 最常用的工具。不返回全文，返回 top_k 个最相关的条款片段，
        每个带页码和条款编号。
        
        Args:
            query: 检索查询，如 "付款条件"、"违约责任上限"
            document_id: 限定合同（None = 检索所有合同）
            clause_type: 限定条款类型（payment/liability/ip/...）
            top_k: 返回结果数
        
        Returns:
            JSON: [{"citation": "C-001 §4.2 付款条款 p3", "text": "...", "score": 0.92}, ...]
        """
        results = []
        
        # 收集候选 chunks
        candidates: list[tuple[SemanticChunk, float]] = []
        for did, chunks in self._all_chunks.items():
            if document_id and did != document_id:
                continue
            for chunk in chunks:
                if clause_type and chunk.metadata.clause_type != clause_type:
                    continue
                # 简单关键词匹配评分（生产环境用 embedding + cosine similarity）
                score = self._keyword_score(query, chunk.text)
                if score > 0:
                    candidates.append((chunk, score))
        
        # 排序取 top_k
        candidates.sort(key=lambda x: -x[1])
        for chunk, score in candidates[:top_k]:
            citation = (
                f"合同「{chunk.metadata.document_title}」"
                f"({chunk.metadata.document_id}) "
                f"第{chunk.metadata.page_number}页 "
                f"§{chunk.metadata.clause_number} "
                f"「{chunk.metadata.clause_title}」"
            )
            results.append({
                "citation": citation,
                "clause_id": chunk.metadata.clause_id,
                "clause_type": chunk.metadata.clause_type,
                "text": chunk.text[:500],
                "score": round(score, 3),
            })
        
        return json.dumps(results, ensure_ascii=False, indent=2)
    
    # ═══════════════════════════════════════
    # Tool 2: read_clause
    # ═══════════════════════════════════════
    def read_clause(self, clause_id: str) -> str:
        """读取指定条款的完整内容
        
        Agent 先用 search_contract 找到相关条款的 ID，
        再用这个工具读取完整内容做深度分析。
        
        Args:
            clause_id: 条款 ID，如 "C-001-§4.2"
        
        Returns:
            条款完整文本 + metadata
        """
        chunk = self._chunk_index.get(f"{clause_id}-main")
        if not chunk:
            return json.dumps({"error": f"未找到条款: {clause_id}"}, ensure_ascii=False)
        
        return json.dumps({
            "clause_id": chunk.metadata.clause_id,
            "clause_number": chunk.metadata.clause_number,
            "clause_title": chunk.metadata.clause_title,
            "clause_type": chunk.metadata.clause_type,
            "document": chunk.metadata.document_title,
            "page": chunk.metadata.page_number,
            "section": chunk.metadata.section_path,
            "full_text": chunk.text,
            "key_terms": chunk.metadata.key_terms,
            "has_table": chunk.metadata.has_table,
        }, ensure_ascii=False, indent=2)
    
    # ═══════════════════════════════════════
    # Tool 3: extract_table
    # ═══════════════════════════════════════
    def extract_table(self, clause_id: str) -> str:
        """抽取条款中的表格内容
        
        表格不能和段落混在一起检索。这个工具专门处理表格。
        
        Args:
            clause_id: 条款 ID
        
        Returns:
            表格的结构化文本
        """
        chunk = self._chunk_index.get(f"{clause_id}-table")
        if not chunk:
            return json.dumps(
                {"found": False, "message": f"条款 {clause_id} 不含表格"},
                ensure_ascii=False
            )
        
        return json.dumps({
            "found": True,
            "clause_id": chunk.metadata.clause_id,
            "citation": f"{chunk.metadata.document_title} §{chunk.metadata.clause_number}",
            "table_text": chunk.text,
        }, ensure_ascii=False, indent=2)
    
    # ═══════════════════════════════════════
    # Tool 4: get_contract_info
    # ═══════════════════════════════════════
    def get_contract_info(self, document_id: str) -> str:
        """获取合同元信息
        
        Agent 开始时先调用这个工具了解合同概况，
        再决定用什么策略审查。
        
        Args:
            document_id: 合同 ID
        
        Returns:
            合同摘要（标题、签约方、条款数、页数等）
        """
        doc = self.documents.get(document_id)
        if not doc:
            return json.dumps({"error": f"未找到合同: {document_id}"}, ensure_ascii=False)
        
        return json.dumps({
            "document_id": doc.document_id,
            "title": doc.title,
            "doc_type": doc.doc_type.value,
            "parties": doc.parties,
            "total_pages": doc.total_pages,
            "section_count": len(doc.sections),
            "clause_count": len(doc.clauses),
            "has_attachments": doc.has_attachments,
            "has_signatures": doc.has_signatures,
            "sections": [
                {"number": s.number, "title": s.title}
                for s in doc.sections
            ],
            "clause_types": list(set(
                c.clause_type.value for c in doc.clauses
            )),
        }, ensure_ascii=False, indent=2)
    
    # ═══════════════════════════════════════
    # Tool 5: cite_source
    # ═══════════════════════════════════════
    def cite_source(self, clause_id: str) -> str:
        """生成可引用的原文出处
        
        给 Agent 的回答加上引用来源。
        格式: "合同「XXX」第X页 §X.X「条款名」: 原文内容..."
        
        Args:
            clause_id: 条款 ID
        
        Returns:
            格式化的引用文本
        """
        chunk = self._chunk_index.get(f"{clause_id}-main")
        if not chunk:
            return f"[引用失败: 未找到条款 {clause_id}]"
        
        return (
            f"📄 合同「{chunk.metadata.document_title}」"
            f"第{chunk.metadata.page_number}页 "
            f"§{chunk.metadata.clause_number} "
            f"「{chunk.metadata.clause_title}」:\n"
            f"> {chunk.text[:300]}"
        )
    
    # ═══════════════════════════════════════
    # 辅助
    # ═══════════════════════════════════════
    def _keyword_score(self, query: str, text: str) -> float:
        """简单的关键词匹配评分"""
        query_lower = query.lower()
        text_lower = text.lower()
        
        # 分词
        query_words = set(query_lower.split())
        text_words = set(text_lower.split())
        
        if not query_words:
            return 0.0
        
        overlap = query_words & text_words
        return len(overlap) / len(query_words)
    
    def get_tool_schemas(self) -> list[dict]:
        """返回 LangChain 兼容的 tool schema"""
        return [
            {
                "name": "search_contract",
                "description": "检索合同中的相关条款。输入查询关键词，返回匹配的条款片段（带页码和条款编号）。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "检索查询，如'付款条件'、'违约责任上限'"},
                        "document_id": {"type": "string", "description": "限制合同ID（可选）"},
                        "clause_type": {"type": "string", "description": "限制条款类型：payment/liability/ip/termination/governing（可选）"},
                        "top_k": {"type": "integer", "description": "返回结果数，默认5"},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "read_clause",
                "description": "读取指定条款的完整内容。先通过search_contract找到clause_id，再调用此工具获取全文。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "clause_id": {"type": "string", "description": "条款ID，如'C-001-§4.2'"},
                    },
                    "required": ["clause_id"],
                },
            },
            {
                "name": "extract_table",
                "description": "抽取条款中的表格内容（如果该条款包含表格）。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "clause_id": {"type": "string", "description": "条款ID"},
                    },
                    "required": ["clause_id"],
                },
            },
            {
                "name": "get_contract_info",
                "description": "获取合同元信息（标题、签约方、条款数、页数等）。审查前先调用此工具了解合同概况。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "document_id": {"type": "string", "description": "合同ID"},
                    },
                    "required": ["document_id"],
                },
            },
            {
                "name": "cite_source",
                "description": "生成可引用的原文出处。给审查结论加上带页码和条款号的引用。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "clause_id": {"type": "string", "description": "条款ID"},
                    },
                    "required": ["clause_id"],
                },
            },
        ]
