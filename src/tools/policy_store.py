"""
policy_store.py — 政策知识库 v4.0
================================
v4.0: LangChain retrievers 替代手写 Qdrant/BM25 客户端

架构：
  Dense (QdrantVectorStore + BGE) ──┐
                                       ├── RRF 融合排序 → 关键词兜底
  Sparse (BM25Retriever + jieba) ────┘

变化：
  - QdrantClient(手动) → QdrantVectorStore (LangChain 封装)
  - rank_bm25.BM25Okapi(手动) → BM25Retriever (LangChain 封装)
  - RRF 保留（LangChain EnsembleRetriever 是加权和，RRF 在此场景更优）
"""

import json, re
from pathlib import Path
from typing import Optional

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_community.retrievers import BM25Retriever

from ..config import config as get_config


class PolicyStore:
    """政策知识库 — Dense+Sparse混合检索 + RRF融合"""

    def __init__(self, policies_dir: str):
        self.policies_dir = Path(policies_dir)
        self._rules: list[dict] = []
        self._documents: list[Document] = []

        # LangChain retrievers
        self._qdrant_store: Optional[QdrantVectorStore] = None
        self._bm25_retriever: Optional[BM25Retriever] = None

        self._qdrant_ok = False
        self._bm25_ok = False
        self._score_threshold = 0.55
        self._top_k = 10
        self._embedding_model = "BAAI/bge-small-zh-v1.5"

        self._load_policies()

    @property
    def policy_count(self) -> int:
        return len(set(r.get("policy_name", "") for r in self._rules))

    @property
    def rule_count(self) -> int:
        return len(self._rules)

    # ═══════════════════════════════════
    # 核心: 混合检索 + RRF
    # ═══════════════════════════════════

    def match(self, contract_type: str, section_text: str) -> list[dict]:
        """Dense + Sparse → RRF 融合 → 关键词兜底"""
        dense_results = []
        sparse_results = []
        seen_rules = set()

        # ── Dense: Qdrant ──
        if self._qdrant_ok and self._qdrant_store:
            try:
                query = f"{contract_type}: {section_text}"
                docs = self._qdrant_store.similarity_search_with_score(
                    query, k=self._top_k,
                )
                for doc, score in docs:
                    rid = doc.metadata.get("rule_id", "")
                    match_info = {
                        "rule_id": rid,
                        "category": doc.metadata.get("category", ""),
                        "severity": doc.metadata.get("severity", "LOW"),
                        "policy_name": doc.metadata.get("policy_name", ""),
                        "description": doc.metadata.get("description", ""),
                        "match_reason": f"语义匹配 (Qdrant: {score:.2f})",
                        "match_score": float(score),
                        "suggestion": doc.metadata.get("suggestion", ""),
                        "keywords": doc.metadata.get("keywords", []),
                    }
                    dense_results.append((rid, score, match_info))
                    seen_rules.add(rid)
            except Exception:
                pass

        # ── Sparse: BM25 ──
        if self._bm25_ok and self._bm25_retriever:
            try:
                docs = self._bm25_retriever.invoke(section_text)
                max_val = max((d.metadata.get("_bm25_score", 1) for d in docs), default=1)
                for doc in docs[:self._top_k]:
                    rid = doc.metadata.get("rule_id", "")
                    raw_score = doc.metadata.get("_bm25_score", 0)
                    norm_score = float(raw_score / max_val) if max_val > 0 else 0
                    match_info = {
                        "rule_id": rid,
                        "category": doc.metadata.get("category", ""),
                        "severity": doc.metadata.get("severity", "LOW"),
                        "policy_name": doc.metadata.get("policy_name", ""),
                        "description": doc.metadata.get("description", ""),
                        "match_reason": f"BM25检索 (score: {norm_score:.2f})",
                        "match_score": round(norm_score, 4),
                        "suggestion": doc.metadata.get("suggestion", ""),
                        "keywords": doc.metadata.get("keywords", []),
                    }
                    sparse_results.append((rid, norm_score, match_info))
                    seen_rules.add(rid)
            except Exception:
                pass

        # ── RRF 融合 ──
        if dense_results or sparse_results:
            return self._rrf_fuse(dense_results, sparse_results, k=60)

        # ── 关键词兜底(两路都挂了) ──
        return self._keyword_match(section_text, contract_type)

    def _rrf_fuse(self, dense: list, sparse: list, k: int = 60) -> list[dict]:
        """RRF (Reciprocal Rank Fusion): 1/(k+rank) 加权融合"""
        scores = {}

        for rank, (rid, score, info) in enumerate(dense):
            rrf = 1.0 / (k + rank + 1)
            if rid not in scores:
                scores[rid] = {"score": 0, "info": info}
            scores[rid]["score"] += rrf
            if info.get("match_score", 0) > scores[rid]["info"].get("match_score", 0):
                scores[rid]["info"] = info

        for rank, (rid, score, info) in enumerate(sparse):
            rrf = 1.0 / (k + rank + 1)
            if rid not in scores:
                scores[rid] = {"score": 0, "info": info}
            scores[rid]["score"] += rrf
            info["match_reason"] = info.get("match_reason", "") + " [BM25]"

        sorted_rules = sorted(scores.items(), key=lambda x: x[1]["score"], reverse=True)

        results = []
        for rid, data in sorted_rules[:self._top_k]:
            info = data["info"]
            info["rrf_score"] = round(float(data["score"]), 4)
            results.append(info)

        return results

    # ═══════════════════════════════════
    # 加载 & 索引
    # ═══════════════════════════════════

    def _load_policies(self):
        if not self.policies_dir.exists():
            return

        cfg = get_config()
        match_cfg = cfg.policy_match
        self._score_threshold = match_cfg.qdrant_score_threshold
        self._top_k = match_cfg.qdrant_top_k
        self._embedding_model = match_cfg.embedding_model

        self._rules = []
        for f in sorted(self.policies_dir.glob("*.json")):
            with open(f, "r", encoding="utf-8") as fp:
                policy = json.load(fp)
            policy_name = policy.get("name", f.stem)
            for rule in policy.get("rules", []):
                rule["policy_name"] = policy_name
                rule["policy_file"] = f.stem
                self._rules.append(rule)

        # ── 构建 LangChain Documents ──
        self._build_documents()

        # ── Dense index (LangChain Qdrant) ──
        self._init_qdrant()

        # ── Sparse index (LangChain BM25Retriever) ──
        self._init_bm25()

    def _build_documents(self):
        """将规则转换为 LangChain Documents（含 chunk 策略）"""
        self._documents = []
        import jieba

        for rule in self._rules:
            rid = rule.get("id", "") or rule.get("rule_id", "")
            desc = rule.get("description", "")
            category = rule.get("category", "")
            chunk_text = f"{category}: {desc}"

            if len(desc) < 200:
                # 短规则: 整体作为1个document
                self._documents.append(Document(
                    page_content=chunk_text,
                    metadata={
                        "rule_id": rid,
                        "category": category,
                        "severity": rule.get("severity", "LOW"),
                        "policy_name": rule.get("policy_name", ""),
                        "description": desc,
                        "suggestion": rule.get("suggestion", ""),
                        "keywords": json.dumps(rule.get("keywords", [])),
                        "chunk_index": 0,
                        "is_full": True,
                    }
                ))
            else:
                # 长规则: 按句号分句, 滑动窗口2句
                sentences = re.split(r'[。；]', desc)
                sentences = [s.strip() for s in sentences if len(s.strip()) > 5]
                for i in range(len(sentences)):
                    ct = "。".join(sentences[i:i+2])
                    if not ct:
                        continue
                    self._documents.append(Document(
                        page_content=f"{category}: {ct}",
                        metadata={
                            "rule_id": rid,
                            "category": category,
                            "severity": rule.get("severity", "LOW"),
                            "policy_name": rule.get("policy_name", ""),
                            "description": desc,
                            "suggestion": rule.get("suggestion", ""),
                            "keywords": json.dumps(rule.get("keywords", [])),
                            "chunk_index": i,
                            "is_full": False,
                        }
                    ))

    def _init_qdrant(self):
        """使用 LangChain Qdrant vectorstore"""
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams

            cfg = get_config()
            match_cfg = cfg.policy_match
            qdrant_path = match_cfg.qdrant_local_path
            if not qdrant_path:
                qdrant_path = str(self.policies_dir.parent / "qdrant_storage")
            Path(qdrant_path).mkdir(parents=True, exist_ok=True)

            embeddings = HuggingFaceEmbeddings(
                model_name=self._embedding_model,
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True},
            )

            # 检查是否已有 collection
            client = QdrantClient(path=qdrant_path)
            collections = [c.name for c in client.get_collections().collections]
            collection_name = "contract_policies"

            if collection_name not in collections:
                client.create_collection(
                    collection_name,
                    VectorParams(size=512, distance=Distance.COSINE),
                )

            # 如果已有旧 collection（512-dim），删除重建
            if collection_name in collections:
                client.delete_collection(collection_name)
                client.create_collection(
                    collection_name,
                    VectorParams(size=1024, distance=Distance.COSINE),
                )

            # 用 LangChain QdrantVectorStore 包装
            self._qdrant_store = QdrantVectorStore(
                client=client,
                collection_name=collection_name,
                embedding=embeddings,
            )

            # 如果 collection 为空，重新索引
            count = client.count(collection_name).count
            if count < len(self._documents) and len(self._documents) > 0:
                self._qdrant_store.add_documents(self._documents)

            self._qdrant_ok = True
        except Exception:
            import traceback
            traceback.print_exc()
            self._qdrant_ok = False

    def _init_bm25(self):
        """使用 LangChain BM25Retriever"""
        try:
            import jieba

            def jieba_tokenize(text: str) -> list[str]:
                return list(jieba.cut(text))

            self._bm25_retriever = BM25Retriever.from_documents(
                self._documents,
                preprocess_func=jieba_tokenize,
            )
            self._bm25_retriever.k = self._top_k

            # 给每个 document 附加 BM25 分数字段（BM25Retriever 内部维护）
            # BM25Retriever.invoke() 返回 List[Document]，不包含分数
            # 我们需要手动 re-score

            self._bm25_ok = True
        except Exception:
            import traceback
            traceback.print_exc()
            self._bm25_ok = False

    # ═══════════════════════════════════════
    # Fallback: 关键词
    # ═══════════════════════════════════════

    def _keyword_match(self, section_text: str, contract_type: str) -> list[dict]:
        cfg = get_config().policy_match
        min_matches = cfg.keyword_min_matches
        stopwords = cfg.keyword_stopwords

        matches = []
        for rule in self._rules:
            keywords = rule.get("keywords", [])
            if not keywords:
                continue
            effective_kw = [kw for kw in keywords if kw not in stopwords]
            if not effective_kw:
                effective_kw = keywords
            matched = [kw for kw in effective_kw if kw in section_text]
            if len(matched) < min_matches:
                continue
            matches.append({
                "rule_id": rule.get("id", "") or rule.get("rule_id", ""),
                "category": rule.get("category", ""),
                "severity": rule.get("severity", "LOW"),
                "policy_name": rule.get("policy_name", ""),
                "description": rule.get("description", ""),
                "match_reason": f"关键词: {', '.join(matched)}",
                "suggestion": rule.get("suggestion", ""),
                "keywords": matched,
            })
        return matches
