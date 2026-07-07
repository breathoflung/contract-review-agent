"""
logger.py — 结构化日志
=====================
基于 structlog 的结构化日志。

为什么用 structlog 而不是 print/logging？
  - 生产环境可以输出 JSON 格式，方便日志采集（ELK/Loki）
  - 自动绑定 request_id、contract_id 等上下文
  - 面试官问"日志怎么做的"→ "structlog 结构化日志，JSON 输出到 stdout，容器采集"

如果 structlog 未安装，降级为标准 logging（不阻塞功能）。
"""

import logging
import sys

try:
    import structlog
    STRUCTLOG_AVAILABLE = True
except ImportError:
    STRUCTLOG_AVAILABLE = False


def setup_logging(log_level: str = "INFO", log_format: str = "structured"):
    """
    初始化日志系统。

    参数：
        log_level (str)  — DEBUG | INFO | WARNING | ERROR
        log_format (str) — "structured"（JSON）| "console"（可读文本）

    在应用启动时调用一次即可。
    """
    if not STRUCTLOG_AVAILABLE:
        logging.basicConfig(
            level=getattr(logging, log_level.upper(), logging.INFO),
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            stream=sys.stdout,
        )
        return

    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            structlog.stdlib.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer()
            if log_format == "console"
            else structlog.processors.JSONRenderer(),
        ],
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    # 设置根日志级别
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, log_level.upper(), logging.INFO),
    )


def get_logger(name: str = "contract-review"):
    """
    获取结构化日志器。

    参数：
        name (str) — 日志器名称，默认 "contract-review"

    返回：
        structlog.BoundLogger 或 logging.Logger（降级）

    用法：
        logger = get_logger(__name__)
        logger.info("review_started", contract_id="C-001")
        logger.error("llm_failed", error=str(e), node="clause_extractor")
    """
    if STRUCTLOG_AVAILABLE:
        return structlog.get_logger(name)
    else:
        return logging.getLogger(name)
