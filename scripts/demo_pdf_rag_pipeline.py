"""
demo_pdf_rag_pipeline.py — PDF RAG 四层方法 完整演示

展示合同审查项目的数据桥接和语义chunk优化。

运行: python scripts/demo_pdf_rag_pipeline.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.contract_loader import ContractLoader
from src.contract_chunker import ClauseChunker, generate_chunk_summary
from src.contract_tools import ContractToolkit


def main():
    print("=" * 70)
    print("  PDF RAG 四层方法 — 合同审查数据桥接演示")
    print("=" * 70)
    
    # ═══════════════════════════════════════
    # 第1层：类型识别 + 加载
    # ═══════════════════════════════════════
    print("\n📄 第1层：文档类型识别 + 结构保留加载")
    print("-" * 50)
    
    loader = ContractLoader()
    
    # 加载所有合同
    contracts_dir = Path("data/contracts")
    documents = {}
    
    for json_file in sorted(contracts_dir.glob("*.json")):
        doc = loader.load(json_file)
        documents[doc.document_id] = doc
        print(f"  ✅ {doc.document_id}: {doc.title}")
        print(f"     类型: {doc.doc_type.value} | 加载: {doc.loader_method}")
        print(f"     章节: {len(doc.sections)} | 条款: {len(doc.clauses)}")
        if doc.loader_warnings:
            for w in doc.loader_warnings:
                print(f"     ⚠️ {w}")
    
    # ═══════════════════════════════════════
    # 第2层：结构保留检查
    # ═══════════════════════════════════════
    print(f"\n📑 第2层：结构保留验证 (共 {len(documents)} 份合同)")
    print("-" * 50)
    
    for doc_id, doc in documents.items():
        clauses_with_table = sum(1 for c in doc.clauses if c.has_table)
        clauses_with_list = sum(1 for c in doc.clauses if c.has_list)
        clause_types = set(c.clause_type.value for c in doc.clauses)
        print(f"  {doc_id}:")
        print(f"    条款数: {len(doc.clauses)}")
        print(f"    含表格: {clauses_with_table} | 含列表: {clauses_with_list}")
        print(f"    条款类型: {', '.join(sorted(clause_types))}")
        # 展示第一个条款的结构
        if doc.clauses:
            c = doc.clauses[0]
            print(f"    示例: §{c.clause_number}「{c.clause_title}」({c.clause_type.value})")
            print(f"          关键词: {c.key_terms[:3] if c.key_terms else '无'}")
    
    # ═══════════════════════════════════════
    # 第3层：语义切片
    # ═══════════════════════════════════════
    print(f"\n✂️ 第3层：语义切片 (按条款边界切，不按固定长度)")
    print("-" * 50)
    
    chunker = ClauseChunker()
    toolkit = ContractToolkit(documents)
    
    for doc_id, doc in documents.items():
        chunks = chunker.chunk_document(doc)
        summary = generate_chunk_summary(chunks)
        print(f"  {doc_id}: {summary}")
        # 展示第一个 chunk 的 metadata
        if chunks:
            c = chunks[0]
            print(f"    chunk示例: {c.chunk_id}")
            print(f"    文本长度: {len(c.text)} 字")
            print(f"    metadata: 页码={c.metadata.page_number}, "
                  f"条款={c.metadata.clause_number}, "
                  f"路径={c.metadata.section_path[:50]}...")
    
    # ═══════════════════════════════════════
    # 第4层：Agent 工具链演示
    # ═══════════════════════════════════════
    print(f"\n🔧 第4层：Agent 工具链 (5个工具，按需调用)")
    print("-" * 50)
    
    # 选第一份合同做演示
    demo_doc_id = list(documents.keys())[0]
    
    # Tool: get_contract_info
    print(f"\n  工具1: get_contract_info({demo_doc_id})")
    info = toolkit.get_contract_info(demo_doc_id)
    import json
    info_dict = json.loads(info)
    print(f"    合同: {info_dict['title']}")
    print(f"    条款数: {info_dict['clause_count']}")
    print(f"    条款类型: {', '.join(info_dict['clause_types'][:5])}")
    
    # Tool: search_contract
    print(f"\n  工具2: search_contract(query='违约责任')")
    results = json.loads(toolkit.search_contract("违约责任", top_k=3))
    for i, r in enumerate(results):
        print(f"    [{i+1}] {r['citation']}")
        print(f"        相关度: {r['score']}")
        print(f"        文本: {r['text'][:100]}...")
    
    # Tool: read_clause
    if results:
        clause_id = results[0]['clause_id']
        print(f"\n  工具3: read_clause({clause_id})")
        clause_data = json.loads(toolkit.read_clause(clause_id))
        if 'error' not in clause_data:
            print(f"    条款: §{clause_data['clause_number']}「{clause_data['clause_title']}」")
            print(f"    类型: {clause_data['clause_type']}")
            print(f"    关键术语: {clause_data.get('key_terms', [])}")
    
    # Tool: cite_source
    if results:
        print(f"\n  工具5: cite_source({clause_id})")
        citation = toolkit.cite_source(clause_id)
        print(f"    {citation[:200]}...")
    
    # ═══════════════════════════════════════
    # 总结
    # ═══════════════════════════════════════
    print("\n" + "=" * 70)
    print("  ✅ 四层 PDF RAG 管线就绪")
    print("=" * 70)
    print(f"""
  对比改进前:
    ❌ 旧: CUAD JSON → 简单文本提取 → 固定500字切块
    ✅ 新: 类型识别 → 结构保留 → 语义切片 → Agent工具链
    
  面试可以讲的点:
    1. 不是'PDF转文本再向量化'，而是四层处理
    2. 每个chunk带页码+条款号+章节路径 → 可溯源引用
    3. 表格单独抽取，不和段落混切
    4. Agent用5个工具按需检索，不一次塞全文
    5. 对照 shopkeeper-agent 的 MetaKnowledge 数据桥接模式
    """)


if __name__ == "__main__":
    main()
