"""
ClauseCleaner — 合同条款数据清理/规范化/丰富服务

对应 shopkeeper-agent 的 MetaKnowledgeService.build() 模式：
  1. load_config()    — 从 YAML 读取原始配置
  2. normalize()      — 统一格式化、去标点、规范化缩写
  3. enrich()         — 自动补充别名和关键词
  4. validate()       — 检测空值、重复、不一致
  5. to_entities()    — 产出干净的 ClauseEntity 列表

shopkeeper 的做法：Entity → Mapper → Repository → Service
合同审查简化版：YAML config → ClauseCleaner → ClauseEntity list
(不需要 ORM/MySQL 持久化层，直接内存流转)
"""

import re
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import yaml

from clause_entity import ClauseEntity


class ClauseCleaner:
    """合同条款数据清理服务

    参照 shopkeeper MetaKnowledgeService 的模式：
    - builder 入口统一调度
    - 每一步有明确的输入/输出
    - 清理逻辑集中在 Service 层，不污染 Entity
    """

    def __init__(self, config_path: Optional[Path] = None):
        self.config_path = config_path
        self.raw_clauses: list[dict] = []
        self.entities: list[ClauseEntity] = []
        self.warnings: list[str] = []

    # ═══════════════════════════════════════
    # Step 1: 加载配置 (YAML → dict list)
    # ═══════════════════════════════════════
    def load_config(self, config_path: Optional[Path] = None) -> "ClauseCleaner":
        """从 YAML 配置文件加载原始条款数据"""
        path = config_path or self.config_path
        if not path:
            raise ValueError("config_path is required")
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        self.raw_clauses = data.get("clauses", [])
        print(f"[load_config] 加载 {len(self.raw_clauses)} 条原始条款")
        return self

    # ═══════════════════════════════════════
    # Step 2: 数据清理 (dict list → cleaned dict list)
    # ═══════════════════════════════════════
    def normalize(self) -> "ClauseCleaner":
        """规范化每条条款的文本

        参照 shopkeeper: Service 层做 normalize，不污染 Entity

        操作：
        - strip 多余空白
        - 统一缩写格式 (MFN, ROFR 保持大写)
        - 合并连续空格
        """
        for clause in self.raw_clauses:
            clause["name"] = clause.get("name", "").strip()
            clause["short_desc"] = self._clean_text(clause.get("short_desc", ""))
            clause["rich_desc"] = self._clean_text(clause.get("rich_desc", ""))
            clause["aliases"] = [a.strip() for a in clause.get("aliases", []) if a.strip()]
            clause["keywords"] = [k.strip().lower() for k in clause.get("keywords", []) if k.strip()]
            clause["category"] = clause.get("category", "uncategorized").strip().lower()
        print(f"[normalize] 清理完成: {len(self.raw_clauses)} 条")
        return self

    def _clean_text(self, text: str) -> str:
        """文本清理: 参照 shopkeeper 实体层的 _normalize"""
        text = text.strip()
        text = re.sub(r'\s+', ' ', text)       # 合并空格
        text = re.sub(r'\n\s*', ' ', text)      # 去换行
        return text

    # ═══════════════════════════════════════
    # Step 3: 数据丰富 (自动补全缺失字段)
    # ═══════════════════════════════════════
    def enrich(self) -> "ClauseCleaner":
        """自动丰富条款元数据

        参照 shopkeeper: Service 层做 enrichment
        - 从 rich_desc 提取额外的关键词
        - 从 name 自动生成基础 alias
        - 补充空关键词
        """
        for clause in self.raw_clauses:
            name = clause["name"]

            # 自动生成 alias: "Cap On Liability" → ["cap on liability"]
            auto_alias = name.lower().strip()
            if auto_alias not in [a.lower() for a in clause["aliases"]]:
                clause["aliases"].append(name)

            # 从 rich_desc 提取 "Look for:" 后面的关键词
            rich = clause.get("rich_desc", "")
            lookfor_match = re.search(r'Look for:\s*(.+?)(?:\.|$)', rich)
            if lookfor_match:
                lookfor_text = lookfor_match.group(1)
                extra_keywords = [
                    w.strip().lower().rstrip(',.;')
                    for w in lookfor_text.split(',')
                    if len(w.strip()) > 2
                ]
                existing = set(k.lower() for k in clause["keywords"])
                for kw in extra_keywords:
                    if kw not in existing:
                        clause["keywords"].append(kw)

            # 确保至少有一个 keyword
            if not clause["keywords"]:
                clause["keywords"] = [name.lower().replace(' ', '-')]

        print(f"[enrich] 丰富完成: {len(self.raw_clauses)} 条")
        return self

    # ═══════════════════════════════════════
    # Step 4: 校验 (检测数据问题)
    # ═══════════════════════════════════════
    def validate(self) -> "ClauseCleaner":
        """校验条款数据完整性

        参照 shopkeeper: Service 层做质量检查
        """
        self.warnings = []
        names = []

        for i, clause in enumerate(self.raw_clauses):
            name = clause.get("name", "")
            if not name:
                self.warnings.append(f"条款 #{i}: 缺少 name")
                continue
            if not clause.get("short_desc"):
                self.warnings.append(f"[{name}]: short_desc 为空")
            if not clause.get("rich_desc"):
                self.warnings.append(f"[{name}]: rich_desc 为空")
            if not clause.get("aliases"):
                self.warnings.append(f"[{name}]: 无 aliases")
            names.append(name)

        # 检测重复
        seen = set()
        for n in names:
            lower = n.lower().strip()
            if lower in seen:
                self.warnings.append(f"[{n}]: 重复条款名")
            seen.add(lower)

        if self.warnings:
            print(f"[validate] ⚠️ {len(self.warnings)} 个警告:")
            for w in self.warnings[:5]:
                print(f"  - {w}")
        else:
            print(f"[validate] ✅ 全部 {len(self.raw_clauses)} 条通过校验")
        return self

    # ═══════════════════════════════════════
    # Step 5: 构建实体 (dict list → ClauseEntity list)
    # ═══════════════════════════════════════
    def to_entities(self) -> list[ClauseEntity]:
        """将清理后的数据转换为 ClauseEntity 列表

        参照 shopkeeper: load → normalize → enrich → validate → build entities
        """
        self.entities = []
        for clause in self.raw_clauses:
            entity = ClauseEntity(
                name=clause["name"],
                category=clause.get("category", "uncategorized"),
                short_desc=clause.get("short_desc", ""),
                rich_desc=clause.get("rich_desc", ""),
                aliases=clause.get("aliases", []),
                keywords=clause.get("keywords", []),
            )
            # __post_init__ 自动做 cleaned_name 和 all_search_texts
            self.entities.append(entity)

        print(f"[to_entities] 生成 {len(self.entities)} 个 ClauseEntity")
        return self.entities

    # ═══════════════════════════════════════
    # Builder 入口 (参照 shopkeeper build() 模式)
    # ═══════════════════════════════════════
    def build(self, config_path: Optional[Path] = None) -> list[ClauseEntity]:
        """一键构建：加载 → 清理 → 丰富 → 校验 → 产出实体

        对应 shopkeeper MetaKnowledgeService.build() 的调度模式
        """
        return (
            self.load_config(config_path)
            .normalize()
            .enrich()
            .validate()
            .to_entities()
        )

    # ═══════════════════════════════════════
    # 统计信息
    # ═══════════════════════════════════════
    def stats(self) -> dict:
        """输出数据质量统计"""
        total_aliases = sum(len(e.aliases) for e in self.entities)
        total_keywords = sum(len(e.keywords) for e in self.entities)
        total_points = sum(len(e.to_points()) for e in self.entities)
        categories = {}
        for e in self.entities:
            categories[e.category] = categories.get(e.category, 0) + 1

        return {
            "total_clauses": len(self.entities),
            "total_aliases": total_aliases,
            "total_keywords": total_keywords,
            "total_vector_points": total_points,
            "categories": categories,
            "warnings": len(self.warnings),
        }
