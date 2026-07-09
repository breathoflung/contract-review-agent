"""
contract_chunker.py — 语义切片器

PDF RAG 第3层：按语义切片，不按固定长度
=============================================

核心原则（来自 Anthropic + 7个案例的教训）：
1. 一个条款保持完整，不切碎
2. 标题和正文不拆开
3. 表格单独抽成结构化文本
4. 每个 chunk 带 metadata（文档ID、页码、章节、条款编号）
5. 每个 chunk 补上下文说明

对照 shopkeeper-agent: ColumnInfo.generate_chunks() 
合同审查版: ClauseChunker.chunk()
"""

import re
from dataclasses import dataclass, field
from typing import Optional

from contract_document import (
    ContractDocument, ContractClause, ClauseType, DocSection
)


@dataclass
class ChunkMetadata:
    """每个 chunk 的元数据 — 用于检索溯源和引用"""
    chunk_id: str
    clause_id: str
    clause_number: str
    clause_title: str
    clause_type: str
    document_id: str
    document_title: str
    page_number: int
    section_path: str
    chunk_context: str
    has_table: bool = False
    has_list: bool = False
    key_terms: list[str] = field(default_factory=list)
    word_count: int = 0


@dataclass
class SemanticChunk:
    """语义完整的检索单元
    
    不是 "500字一段"。是一个完整条款 + 上下文 + 元数据。
    """
    chunk_id: str
    text: str                         # 给 embedding 的文本
    metadata: ChunkMetadata
    embedding: Optional[list[float]] = None  # 预计算的 embedding


class ClauseChunker:
    """合同条款语义切片器
    
    对照 shopkeeper-agent 的 chunk 策略：
      ColumnInfo → name chunk + description chunk + alias chunks
    合同审查版：
      ContractClause → clause chunk + table chunk (如果有) + context chunk
    
    关键改进：
    - 不再按固定长度切，按条款边界切
    - 表格不会混在段落里被切碎
    - 每个 chunk 知道自己在原文的第几页第几条
    """
    
    # 配置
    MAX_CHUNK_WORDS = 800             # 单 chunk 上限（一个超长条款也保留完整）
    MIN_CHUNK_WORDS = 50              # 太短的合并到相邻 chunk
    CONTEXT_PREFIX_WORDS = 30         # 上下文前缀长度
    
    def chunk_document(self, doc: ContractDocument) -> list[SemanticChunk]:
        """对整份合同做语义切片
        
        Args:
            doc: 结构化合同文档
        
        Returns:
            语义完整的 chunk 列表，每个带 metadata
        """
        chunks = []
        
        for clause in doc.clauses:
            clause_chunks = self._chunk_clause(clause)
            chunks.extend(clause_chunks)
        
        # 太短的 chunk 合并到相邻
        chunks = self._merge_short_chunks(chunks)
        
        return chunks
    
    def _chunk_clause(self, clause: ContractClause) -> list[SemanticChunk]:
        """对一个条款生成 chunk
        
        策略：
        1. 主条款文本 → 一个 chunk
        2. 如果有表格 → 单独一个 chunk（表格不能和段落混切）
        3. 如果有列表 → 保留列表结构
        """
        chunks = []
        
        # ── Chunk 1: 主条款文本 ──
        main_text = clause.to_chunk_text()
        meta = ChunkMetadata(
            chunk_id=f"{clause.clause_id}-main",
            clause_id=clause.clause_id,
            clause_number=clause.clause_number,
            clause_title=clause.clause_title,
            clause_type=clause.clause_type.value,
            document_id=clause.document_id,
            document_title="",   # 由调用方填充
            page_number=clause.page_number,
            section_path=clause.section_path,
            chunk_context=clause.chunk_context,
            has_table=clause.has_table,
            has_list=clause.has_list,
            key_terms=clause.key_terms,
            word_count=len(main_text),
        )
        chunks.append(SemanticChunk(
            chunk_id=meta.chunk_id,
            text=main_text,
            metadata=meta,
        ))
        
        # ── Chunk 2: 表格内容（单独 chunk，不混在段落里） ──
        if clause.has_table and clause.table_text:
            table_meta = ChunkMetadata(
                chunk_id=f"{clause.clause_id}-table",
                clause_id=clause.clause_id,
                clause_number=clause.clause_number,
                clause_title=f"{clause.clause_title} - 附表",
                clause_type=clause.clause_type.value,
                document_id=clause.document_id,
                document_title="",
                page_number=clause.page_number,
                section_path=clause.section_path,
                chunk_context=f"{clause.chunk_context} 本段为该条款的表格内容。",
                has_table=True,
                key_terms=clause.key_terms,
                word_count=len(clause.table_text),
            )
            chunks.append(SemanticChunk(
                chunk_id=table_meta.chunk_id,
                text=clause.table_text,
                metadata=table_meta,
            ))
        
        return chunks
    
    def _merge_short_chunks(self, chunks: list[SemanticChunk]) -> list[SemanticChunk]:
        """合并太短的 chunk
        
        如果相邻两个 chunk 属于同一文档同一章节，
        且第一个太短，则合并。
        """
        if len(chunks) <= 1:
            return chunks
        
        merged = []
        i = 0
        while i < len(chunks):
            current = chunks[i]
            if (i + 1 < len(chunks) 
                and current.metadata.word_count < self.MIN_CHUNK_WORDS
                and current.metadata.section_path == chunks[i+1].metadata.section_path):
                # 合并
                next_chunk = chunks[i+1]
                merged_text = current.text + "\n" + next_chunk.text
                merged_meta = ChunkMetadata(
                    chunk_id=f"{current.metadata.clause_id}-merged",
                    clause_id=current.metadata.clause_id,
                    clause_number=current.metadata.clause_number,
                    clause_title=current.metadata.clause_title,
                    clause_type=current.metadata.clause_type,
                    document_id=current.metadata.document_id,
                    document_title=current.metadata.document_title,
                    page_number=current.metadata.page_number,
                    section_path=current.metadata.section_path,
                    chunk_context=current.metadata.chunk_context,
                    has_table=current.metadata.has_table or next_chunk.metadata.has_table,
                    key_terms=list(set(current.metadata.key_terms + next_chunk.metadata.key_terms)),
                    word_count=len(merged_text),
                )
                merged.append(SemanticChunk(
                    chunk_id=merged_meta.chunk_id,
                    text=merged_text,
                    metadata=merged_meta,
                ))
                i += 2
            else:
                merged.append(current)
                i += 1
        return merged


def generate_chunk_summary(chunks: list[SemanticChunk]) -> str:
    """生成 chunk 统计摘要（给评估/调试用）"""
    total = len(chunks)
    total_words = sum(c.metadata.word_count for c in chunks)
    avg_words = total_words / total if total > 0 else 0
    has_table = sum(1 for c in chunks if c.metadata.has_table)
    
    return (
        f"Chunk 统计: 共 {total} 个 chunk, "
        f"总 {total_words} 字, 平均 {avg_words:.0f} 字/chunk, "
        f"{has_table} 个含表格"
    )
