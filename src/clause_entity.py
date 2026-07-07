"""
ClauseEntity — 合同条款业务实体

对应 shopkeeper-agent 的 TableInfo / ColumnInfo / MetricInfo 模式：
纯 Python dataclass，不依赖任何框架，在 Service 和 Repository 之间
传递统一的条款语义信息。
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ClauseEntity:
    """系统内部统一使用的合同条款表达

    每个 CUAD 条款类别 = 一个 ClauseEntity。
    参照 shopkeeper-agent：一个字段生成多个向量点 (name + desc + alias)，
    一个条款也生成多个嵌入入口 (short_desc + rich_desc + aliases + keywords)。
    """

    # ── 基础标识 ──
    name: str                    # 条款唯一标识，如 "Cap On Liability"
    category: str = "uncategorized"  # 条款大类: meta, term, legal, commercial, ip, liability, restrictive, rights

    # ── 多语义描述 (类比 shopkeeper: name + description + alias = 多个向量入口) ──
    short_desc: str = ""         # 短英文描述 → BM25 sparse retrieval
    rich_desc: str = ""          # 富中英描述 → BGE-M3 dense retrieval

    # ── 别名体系 (类比 shopkeeper: column_info.alias = 额外向量点) ──
    aliases: list[str] = field(default_factory=list)  # 用户可能的表述，如 "MFN" → "Most Favored Nation"
    keywords: list[str] = field(default_factory=list)  # 检索高权重词，如 ["liability", "cap", "exceed"]

    # ── 运行时派生字段 ──
    cleaned_name: str = ""       # 清理后的名称 (lowercase, 去标点)
    all_search_texts: list[str] = field(default_factory=list)  # 所有可检索文本合集

    def __post_init__(self):
        """实体创建后自动做基本清理"""
        if not self.cleaned_name:
            self.cleaned_name = self._normalize(self.name)

    @staticmethod
    def _normalize(text: str) -> str:
        """参照 shopkeeper: 统一小写、去多余空格"""
        return " ".join(text.lower().split())

    def to_points(self) -> list[dict]:
        """参照 shopkeeper: 一个实体拆成多个向量点

        shopkeeper 的做法：
          column_info → name point + description point + N alias points
        每个 point 有独立的 embedding_text 和共享的 payload

        返回格式：
          [{"id": ..., "embedding_text": ..., "payload": {...}}, ...]
        """
        points = []

        # Point 1: 短描述 (BM25 索引用)
        points.append({
            "embedding_text": self.short_desc,
            "text_type": "short_desc",
        })

        # Point 2: 富描述 (Dense 索引用)
        points.append({
            "embedding_text": self.rich_desc,
            "text_type": "rich_desc",
        })

        # Points 3-N: 别名 (每个别名独立向量点，多语义入口)
        for alias in self.aliases:
            points.append({
                "embedding_text": f"{self.name}: {alias}",
                "text_type": "alias",
            })

        # Points 附加: keywords 组合 (高权重检索入口)
        if self.keywords:
            points.append({
                "embedding_text": f"{self.name} keywords: {' '.join(self.keywords)}",
                "text_type": "keywords",
            })

        return points

    @property
    def short_doc(self) -> str:
        """给 BM25 的文档文本"""
        return f"{self.name}: {self.short_desc}"

    @property
    def rich_doc(self) -> str:
        """给 Dense 的文档文本"""
        return f"{self.name}: {self.rich_desc}"
