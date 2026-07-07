"""
database.py — 数据库连接管理
===========================
当前用 SQLite（零依赖，开发友好），生产换 PostgreSQL 只需改 .env。

设计：DataProvider 模式
  - 所有数据库操作走 get_db() 获取连接
  - 底层是 SQLite 还是 PostgreSQL 对上层代码透明
  - 换库 = 改连接字符串，不改代码
"""

import sqlite3
import os
from pathlib import Path
from typing import Optional

# 模块级连接实例（单例模式）
_db: Optional[sqlite3.Connection] = None


def get_db() -> sqlite3.Connection:
    """
    获取数据库连接（单例）。

    首次调用时自动创建连接并初始化表结构。
    后续调用返回同一个连接。

    SQLite 的 check_same_thread=False 允许跨线程使用
    （FastAPI 的 async handler 在不同线程中执行）。

    返回：
        sqlite3.Connection
    """
    global _db

    if _db is not None:
        return _db

    # ── 确定数据库路径 ──
    from ..config import config as get_config
    cfg = get_config()

    if cfg.database.url:
        # PostgreSQL 模式（暂未实现，预留接口）
        raise NotImplementedError(
            "PostgreSQL 支持待实现。"
            "安装 psycopg2-binary 后设置 DATABASE_URL 即可。"
        )

    db_path = cfg.database.sqlite_path
    if not db_path:
        db_path = str(Path(__file__).parent.parent.parent / "data" / "app.db")

    # 确保目录存在
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    _db = sqlite3.connect(db_path, check_same_thread=False)
    _db.row_factory = sqlite3.Row  # 让查询结果支持 dict-like 访问

    # 启用 WAL 模式，提升并发性能
    _db.execute("PRAGMA journal_mode=WAL")
    _db.execute("PRAGMA foreign_keys=ON")

    # 初始化表结构
    _init_tables(_db)

    return _db


def init_db() -> None:
    """
    显式初始化数据库。

    通常在应用启动时调用一次。
    幂等：多次调用不会重复创建表。
    """
    get_db()  # get_db 内部已调用 _init_tables


def _init_tables(conn: sqlite3.Connection) -> None:
    """
    创建所有表（幂等：IF NOT EXISTS）。

    表设计原则：
      - contracts: 合同原文 + 元数据，JSON 完整存储
      - reviews: 每次审查一个记录，关联 contract_id
      - approvals: 审批决策，关联 review_id
      - review_risks: 审查发现的每条风险项

    为什么合同原文用 JSON 存而不是拆字段？
      合同结构高度可变（有的有金额、有的没有、字段名不一）。
      拆字段会让 schema 不断膨胀。JSON 列在 SQLite 中通过 json_extract()
      也可以查询，灵活性 > 结构化。
    """
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS contracts (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            contract_type TEXT NOT NULL,
            parties TEXT NOT NULL,        -- JSON: {"甲方": "...", "乙方": "..."}
            amount REAL,
            sign_date TEXT,
            raw_json TEXT NOT NULL,       -- 完整合同 JSON
            created_at TEXT DEFAULT (datetime('now')),
            updated_at TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS reviews (
            id TEXT PRIMARY KEY,          -- UUID
            contract_id TEXT NOT NULL REFERENCES contracts(id),
            status TEXT NOT NULL DEFAULT 'pending',
            -- pending | processing | completed | failed
            overall_risk TEXT,            -- LOW | MEDIUM | HIGH | CRITICAL
            report_text TEXT,             -- Markdown 报告
            needs_approval INTEGER DEFAULT 0,
            approval_status TEXT DEFAULT 'pending',
            -- pending | approved | rejected
            error_log TEXT,               -- JSON array
            node_timings TEXT,            -- JSON object
            total_time_ms REAL,           -- 总耗时（毫秒）
            created_at TEXT DEFAULT (datetime('now')),
            updated_at TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS review_risks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            review_id TEXT NOT NULL REFERENCES reviews(id),
            section_num INTEGER NOT NULL,
            section_title TEXT,
            risk_type TEXT NOT NULL,
            severity TEXT NOT NULL,
            score INTEGER,
            reason TEXT,
            policy_ref TEXT,
            policy_name TEXT,
            suggestion TEXT
        );

        CREATE TABLE IF NOT EXISTS approvals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            review_id TEXT NOT NULL REFERENCES reviews(id),
            decision TEXT NOT NULL,        -- approved | rejected | modified
            comment TEXT,
            reviewer TEXT,
            created_at TEXT DEFAULT (datetime('now'))
        );

        CREATE INDEX IF NOT EXISTS idx_reviews_contract ON reviews(contract_id);
        CREATE INDEX IF NOT EXISTS idx_reviews_status ON reviews(status);
        CREATE INDEX IF NOT EXISTS idx_review_risks_review ON review_risks(review_id);
        CREATE INDEX IF NOT EXISTS idx_approvals_review ON approvals(review_id);
    """)

    conn.commit()
