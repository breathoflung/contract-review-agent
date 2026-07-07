"""
retry.py — 已废弃，迁移至 tenacity
==================================
原 with_retry 装饰器已被 tenacity.retry 替代。
保留此文件以保证旧 import 路径不崩（re-export tenacity）。
"""

from tenacity import retry, stop_after_attempt, wait_exponential

# 向后兼容
with_retry = retry
RetryConfig = None  # 类型提示兼容
