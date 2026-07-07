"""
tracer.py — LangFuse 追踪集成
=============================
对 Agent 节点执行进行追踪，记录：
  - 节点名称
  - 输入/输出摘要
  - 耗时
  - 异常信息

LangFuse 未安装时自动降级为 no-op tracer（不阻塞功能）。

面试话术：
  "用 LangFuse 做 LLM 可观测性，跟 LangSmith 同类的产品。
   每个 Agent 节点执行时自动创建 span，可以看到完整调用链、
   每个节点的 token 消耗、耗时、以及失败点。"
"""

import time
import functools
from typing import Optional, Callable, Any
from contextlib import contextmanager

try:
    from langfuse import Langfuse
    LANGFUSE_AVAILABLE = True
except ImportError:
    LANGFUSE_AVAILABLE = False


class TraceContext:
    """
    追踪上下文管理器。

    用法：
        with TraceContext("clause_extractor", contract_id="C-001") as ctx:
            result = do_something()
            ctx.set_output("clauses_extracted", len(result))
    """

    def __init__(self, node_name: str, **metadata):
        self.node_name = node_name
        self.metadata = metadata
        self.start_time = 0.0
        self._output: dict[str, Any] = {}
        self._error: Optional[str] = None

    def __enter__(self):
        self.start_time = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = (time.time() - self.start_time) * 1000

        if exc_type is not None:
            self._error = str(exc_val)

        # 如果有 LangFuse，创建 span
        if LANGFUSE_AVAILABLE and _langfuse_client is not None:
            try:
                _langfuse_client.create_span(
                    name=self.node_name,
                    metadata={
                        **self.metadata,
                        "duration_ms": elapsed,
                        "error": self._error,
                        "output": self._output,
                    },
                )
            except Exception:
                pass  # LangFuse 失败不影响主流程

        return False  # 不吞异常

    def set_output(self, key: str, value: Any):
        """记录输出指标（如 clauses_count=7）"""
        self._output[key] = value


# 模块级 LangFuse 客户端（懒初始化）
_langfuse_client = None


def init_langfuse(public_key: str, secret_key: str, host: str = "https://cloud.langfuse.com"):
    """初始化 LangFuse 客户端。在应用启动时调用。"""
    global _langfuse_client
    if LANGFUSE_AVAILABLE and public_key and secret_key:
        try:
            _langfuse_client = Langfuse(
                public_key=public_key,
                secret_key=secret_key,
                host=host,
            )
        except Exception:
            _langfuse_client = None


def trace_node(node_name: str):
    """
    装饰器：自动追踪节点执行。

    用法：
        @trace_node("clause_extractor")
        def extract_clauses(state):
            ...
    """
    def decorator(func: Callable):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            with TraceContext(node_name) as ctx:
                result = func(*args, **kwargs)
                if isinstance(result, dict):
                    ctx.set_output("keys", list(result.keys()))
                return result
        return wrapper
    return decorator
