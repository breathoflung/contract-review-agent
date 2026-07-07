"""
repository.py — 数据访问层（Repository Pattern）
================================================
封装所有数据库操作。
Agent 节点和 API 路由不直接写 SQL，通过 Repository 操作数据。

设计：Repository Pattern
  - 隔离业务逻辑和数据库实现
  - 换数据库（SQLite → PostgreSQL）只需改这个文件
  - 方便单元测试（Mock Repository）
"""

import json
import uuid
from datetime import datetime
from typing import Optional

from .database import get_db
from .models import (
    Contract, Review, RiskItem, Approval, ReviewStats,
    ReviewStatus, ApprovalDecision,
)


class ContractRepository:
    """合同数据访问"""

    @staticmethod
    def save(contract: Contract) -> Contract:
        """保存或更新合同（UPSERT）"""
        db = get_db()
        db.execute("""
            INSERT OR REPLACE INTO contracts (id, title, contract_type, parties, amount, sign_date, raw_json, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, datetime('now'))
        """, (
            contract.id,
            contract.title,
            contract.contract_type,
            json.dumps(contract.parties, ensure_ascii=False),
            contract.amount,
            contract.sign_date,
            json.dumps(contract.raw_json, ensure_ascii=False),
        ))
        db.commit()
        return contract

    @staticmethod
    def get(contract_id: str) -> Optional[Contract]:
        """按 ID 查询合同"""
        db = get_db()
        row = db.execute(
            "SELECT * FROM contracts WHERE id = ?", (contract_id,)
        ).fetchone()
        if row is None:
            return None
        return ContractRepository._row_to_contract(row)

    @staticmethod
    def list_all(limit: int = 50, offset: int = 0) -> list[Contract]:
        """列出所有合同"""
        db = get_db()
        rows = db.execute(
            "SELECT * FROM contracts ORDER BY created_at DESC LIMIT ? OFFSET ?",
            (limit, offset),
        ).fetchall()
        return [ContractRepository._row_to_contract(r) for r in rows]

    @staticmethod
    def delete(contract_id: str) -> bool:
        """删除合同及其关联的审查记录"""
        db = get_db()
        db.execute("DELETE FROM approvals WHERE review_id IN (SELECT id FROM reviews WHERE contract_id = ?)", (contract_id,))
        db.execute("DELETE FROM review_risks WHERE review_id IN (SELECT id FROM reviews WHERE contract_id = ?)", (contract_id,))
        db.execute("DELETE FROM reviews WHERE contract_id = ?", (contract_id,))
        db.execute("DELETE FROM contracts WHERE id = ?", (contract_id,))
        db.commit()
        return True

    @staticmethod
    def _row_to_contract(row) -> Contract:
        """数据库行 → Contract 对象"""
        return Contract(
            id=row["id"],
            title=row["title"],
            contract_type=row["contract_type"],
            parties=json.loads(row["parties"]) if row["parties"] else {},
            amount=row["amount"],
            sign_date=row["sign_date"],
            raw_json=json.loads(row["raw_json"]) if row["raw_json"] else {},
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )


class ReviewRepository:
    """审查记录数据访问"""

    @staticmethod
    def create(contract_id: str) -> Review:
        """创建审查记录（初始状态 pending）"""
        review_id = str(uuid.uuid4())[:8]
        db = get_db()
        db.execute(
            "INSERT INTO reviews (id, contract_id, status) VALUES (?, ?, ?)",
            (review_id, contract_id, ReviewStatus.PENDING.value),
        )
        db.commit()
        return Review(id=review_id, contract_id=contract_id)

    @staticmethod
    def get(review_id: str) -> Optional[Review]:
        """按 ID 查询审查记录（含风险项列表）"""
        db = get_db()
        row = db.execute(
            "SELECT * FROM reviews WHERE id = ?", (review_id,)
        ).fetchone()

        if row is None:
            return None

        # 查询关联的风险项
        risk_rows = db.execute(
            "SELECT * FROM review_risks WHERE review_id = ? ORDER BY score DESC",
            (review_id,),
        ).fetchall()

        risk_items = [
            RiskItem(
                id=r["id"],
                review_id=r["review_id"],
                section_num=r["section_num"],
                section_title=r["section_title"] or "",
                risk_type=r["risk_type"],
                severity=r["severity"],
                score=r["score"] or 0,
                reason=r["reason"] or "",
                policy_ref=r["policy_ref"] or "",
                policy_name=r["policy_name"] or "",
                suggestion=r["suggestion"] or "",
            )
            for r in risk_rows
        ]

        return Review(
            id=row["id"],
            contract_id=row["contract_id"],
            status=row["status"],
            overall_risk=row["overall_risk"],
            report_text=row["report_text"],
            needs_approval=bool(row["needs_approval"]),
            approval_status=row["approval_status"] or ApprovalDecision.PENDING.value,
            risk_items=risk_items,
            error_log=json.loads(row["error_log"]) if row["error_log"] else [],
            node_timings=json.loads(row["node_timings"]) if row["node_timings"] else {},
            total_time_ms=row["total_time_ms"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def list_by_contract(contract_id: str) -> list[Review]:
        """列出某合同的所有审查记录"""
        db = get_db()
        rows = db.execute(
            "SELECT id FROM reviews WHERE contract_id = ? ORDER BY created_at DESC",
            (contract_id,),
        ).fetchall()
        # 不加载 risk_items（性能考虑），只返回基本字段
        return [ReviewRepository.get(r["id"]) for r in rows if ReviewRepository.get(r["id"])]

    @staticmethod
    def update_status(review_id: str, status: str) -> None:
        """更新审查状态"""
        db = get_db()
        db.execute(
            "UPDATE reviews SET status = ?, updated_at = datetime('now') WHERE id = ?",
            (status, review_id),
        )
        db.commit()

    @staticmethod
    def save_result(review_id: str, review: Review) -> None:
        """
        保存审查结果（包括报告、风险项、耗时等）。

        这个方法是审查完成后的核心持久化操作。
        在一个事务中完成：更新 review、批量插入 risk_items。
        """
        db = get_db()

        # ── 更新 review 主记录 ──
        db.execute("""
            UPDATE reviews SET
                status = ?, overall_risk = ?, report_text = ?,
                needs_approval = ?, approval_status = ?,
                error_log = ?, node_timings = ?, total_time_ms = ?,
                updated_at = datetime('now')
            WHERE id = ?
        """, (
            ReviewStatus.COMPLETED.value,
            review.overall_risk,
            review.report_text,
            1 if review.needs_approval else 0,
            review.approval_status,
            json.dumps(review.error_log, ensure_ascii=False),
            json.dumps(review.node_timings, ensure_ascii=False),
            review.total_time_ms,
            review_id,
        ))

        # ── 先删除旧的风险项（幂等：允许重复审查）──
        db.execute("DELETE FROM review_risks WHERE review_id = ?", (review_id,))

        # ── 批量插入风险项 ──
        for risk in review.risk_items:
            db.execute("""
                INSERT INTO review_risks
                    (review_id, section_num, section_title, risk_type, severity, score, reason, policy_ref, policy_name, suggestion)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                review_id,
                risk.section_num,
                risk.section_title,
                risk.risk_type,
                risk.severity,
                risk.score,
                risk.reason,
                risk.policy_ref,
                risk.policy_name,
                risk.suggestion,
            ))

        db.commit()

    @staticmethod
    def get_stats() -> ReviewStats:
        """计算审查统计数据（Dashboard 用）"""
        db = get_db()

        # 总数
        total = db.execute("SELECT COUNT(*) as c FROM reviews").fetchone()["c"]
        completed = db.execute(
            "SELECT COUNT(*) as c FROM reviews WHERE status = ?",
            (ReviewStatus.COMPLETED.value,),
        ).fetchone()["c"]

        # 按严重度
        severity_counts = {}
        for row in db.execute(
            "SELECT severity, COUNT(*) as c FROM review_risks GROUP BY severity"
        ).fetchall():
            severity_counts[row["severity"]] = row["c"]

        # 平均耗时
        avg_time = db.execute(
            "SELECT AVG(total_time_ms) as avg FROM reviews WHERE total_time_ms IS NOT NULL"
        ).fetchone()["avg"] or 0.0

        # 审批率
        total_with_approval = db.execute(
            "SELECT COUNT(*) as c FROM reviews WHERE needs_approval = 1"
        ).fetchone()["c"]
        approved = db.execute(
            "SELECT COUNT(*) as c FROM reviews WHERE approval_status = ?",
            (ApprovalDecision.APPROVED.value,),
        ).fetchone()["c"]
        approval_rate = approved / total_with_approval if total_with_approval > 0 else 0.0

        return ReviewStats(
            total_reviews=total,
            completed_reviews=completed,
            avg_risk_score=0.0,  # 后续可加
            approval_rate=approval_rate,
            by_severity=severity_counts,
            by_contract_type={},  # 后续可加
            avg_time_ms=avg_time,
        )


class ApprovalRepository:
    """审批记录数据访问"""

    @staticmethod
    def create(review_id: str, decision: str, comment: str = "", reviewer: str = "") -> Approval:
        """创建审批记录，同时更新 review 的审批状态"""
        db = get_db()

        # 插入审批记录
        db.execute(
            "INSERT INTO approvals (review_id, decision, comment, reviewer) VALUES (?, ?, ?, ?)",
            (review_id, decision, comment, reviewer),
        )

        # 更新 review 的审批状态
        db.execute(
            "UPDATE reviews SET approval_status = ?, updated_at = datetime('now') WHERE id = ?",
            (decision, review_id),
        )

        db.commit()

        return Approval(
            review_id=review_id,
            decision=decision,
            comment=comment,
            reviewer=reviewer,
        )

    @staticmethod
    def get_by_review(review_id: str) -> list[Approval]:
        """查询某审查记录的所有审批"""
        db = get_db()
        rows = db.execute(
            "SELECT * FROM approvals WHERE review_id = ? ORDER BY created_at DESC",
            (review_id,),
        ).fetchall()
        return [
            Approval(
                id=r["id"],
                review_id=r["review_id"],
                decision=r["decision"],
                comment=r["comment"],
                reviewer=r["reviewer"],
                created_at=r["created_at"],
            )
            for r in rows
        ]
