"""
badcase_tracker.py — Badcase 追踪与评估闭环
===========================================
记录每次人工审批/评估中发现的误报和漏检，形成改进闭环。

面试要点：
  - 不是"一次性项目"：有 badcase 积累 → 定期复评 → 驱动迭代
  - 全链路可追溯：每条 badcase 记录来源（审批人/评估）
"""

import json
import time
from pathlib import Path
from datetime import datetime
from typing import Optional

from ..db.database import get_db


class BadcaseTracker:
    """Badcase 追踪器"""

    def __init__(self, data_dir: str = None):
        if data_dir is None:
            from ..config import config as get_config
            data_dir = get_config().data_dir
        self.data_dir = Path(data_dir)
        self._ensure_table()

    def _ensure_table(self):
        """创建 badcase 表（幂等）"""
        db = get_db()
        db.execute("""
            CREATE TABLE IF NOT EXISTS badcases (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                review_id TEXT NOT NULL,
                contract_id TEXT NOT NULL,
                section_num INTEGER,
                risk_type TEXT,
                case_type TEXT NOT NULL,   -- 'false_positive' | 'false_negative'
                severity TEXT,
                reason TEXT,
                reported_by TEXT,
                created_at TEXT DEFAULT (datetime('now'))
            )
        """)
        db.execute("""
            CREATE INDEX IF NOT EXISTS idx_badcases_review ON badcases(review_id)
        """)
        db.execute("""
            CREATE INDEX IF NOT EXISTS idx_badcases_type ON badcases(case_type)
        """)
        db.commit()

    def record_false_positive(
        self,
        review_id: str,
        contract_id: str,
        section_num: int,
        risk_type: str,
        reason: str = "",
        reported_by: str = "evaluation",
    ):
        """记录误报：Agent 报了但实际没有的风险"""
        db = get_db()
        db.execute(
            """INSERT INTO badcases (review_id, contract_id, section_num, risk_type,
               case_type, reason, reported_by)
               VALUES (?, ?, ?, ?, 'false_positive', ?, ?)""",
            (review_id, contract_id, section_num, risk_type, reason, reported_by),
        )
        db.commit()

    def record_false_negative(
        self,
        review_id: str,
        contract_id: str,
        section_num: int,
        risk_type: str,
        reason: str = "",
        reported_by: str = "evaluation",
    ):
        """记录漏检：实际有但 Agent 没报的风险"""
        db = get_db()
        db.execute(
            """INSERT INTO badcases (review_id, contract_id, section_num, risk_type,
               case_type, reason, reported_by)
               VALUES (?, ?, ?, ?, 'false_negative', ?, ?)""",
            (review_id, contract_id, section_num, risk_type, reason, reported_by),
        )
        db.commit()

    def get_stats(self) -> dict:
        """获取 badcase 统计"""
        db = get_db()
        total = db.execute("SELECT COUNT(*) as c FROM badcases").fetchone()["c"]
        fp = db.execute(
            "SELECT COUNT(*) as c FROM badcases WHERE case_type='false_positive'"
        ).fetchone()["c"]
        fn = db.execute(
            "SELECT COUNT(*) as c FROM badcases WHERE case_type='false_negative'"
        ).fetchone()["c"]

        recent = db.execute(
            "SELECT * FROM badcases ORDER BY created_at DESC LIMIT 10"
        ).fetchall()

        return {
            "total": total,
            "false_positives": fp,
            "false_negatives": fn,
            "recent": [
                {
                    "review_id": r["review_id"],
                    "contract_id": r["contract_id"],
                    "section_num": r["section_num"],
                    "risk_type": r["risk_type"],
                    "case_type": r["case_type"],
                    "reason": r["reason"],
                    "created_at": r["created_at"],
                }
                for r in recent
            ],
        }

    def sync_from_evaluation(self, eval_result: dict, review_id: str, contract_id: str):
        """
        从评估结果自动同步 badcase。

        评估返回 per_contract 包含每个风险项的 detected 状态。
        遍历 details，未检出的自动记录为 false_negative。
        """
        for contract_eval in eval_result.get("per_contract", []):
            if contract_eval.get("contract_id") != contract_id:
                continue
            for detail in contract_eval.get("details", []):
                if not detail.get("detected"):
                    self.record_false_negative(
                        review_id=review_id,
                        contract_id=contract_id,
                        section_num=detail["section_num"],
                        risk_type=detail["risk_type"],
                        reason=f"评估发现漏检（evaluation run）",
                        reported_by="auto_evaluation",
                    )
