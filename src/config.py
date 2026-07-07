"""
config.py — 全局配置管理 (pydantic-settings)
============================================
BaseSettings 自动读取 .env + 环境变量 + 类型转换 + 嵌套校验。
原来是 300 行手动 os.getenv + _env_bool，现在 pydantic-settings 一行搞定。

加载顺序：.env → 环境变量 → 默认值（BaseSettings 内置）
"""

import os
from pathlib import Path
from typing import Optional

# 修复 Windows 上 Anaconda 的 SSL_CERT_FILE 指向不存在路径的问题
os.environ.pop("SSL_CERT_FILE", None)

# 手动加载 .env（pydantic-settings 的 env_file 依赖 CWD，不可靠）
_PROJECT_ROOT = Path(__file__).parent.parent
_ENV_FILE = _PROJECT_ROOT / ".env"
if _ENV_FILE.exists():
    with open(_ENV_FILE, encoding="utf-8") as _f:
        for _line in _f:
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _key, _, _val = _line.partition("=")
                _key = _key.strip()
                _val = _val.strip().strip('"').strip("'")
                os.environ[_key] = _val

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# ═══════════════════════════════════════
# 子配置模型
# ═══════════════════════════════════════

class LLMNodeConfig(BaseSettings):
    """单个节点的 LLM 配置"""
    model: str = "deepseek-chat"
    temperature: float = 0.1
    max_tokens: int = 4096

    model_config = SettingsConfigDict(env_prefix="", extra="ignore")


class RetryConfigData(BaseSettings):
    """重试配置"""
    max_attempts: int = 3
    base_delay: float = 2.0
    max_delay: float = 15.0
    timeout: float = 30.0

    model_config = SettingsConfigDict(env_prefix="", extra="ignore")


class RiskScorerConfig(BaseSettings):
    """风险评分阈值"""
    severity_scores: dict = Field(default_factory=lambda: {
        "CRITICAL": 100, "HIGH": 75, "MEDIUM": 50, "LOW": 25, "INFO": 0,
    })
    overall_thresholds: dict = Field(default_factory=lambda: {
        "CRITICAL": 80, "HIGH": 60, "MEDIUM": 30,
    })
    amount_bonus: int = 10
    counterparty_bonus: int = 5
    liability_bonus: int = 10
    max_score: int = 100

    model_config = SettingsConfigDict(env_prefix="RISK_", extra="ignore")


class PolicyMatchConfig(BaseSettings):
    """政策匹配参数"""
    qdrant_score_threshold: float = 0.55
    qdrant_top_k: int = 10
    qdrant_local_path: str = ""
    embedding_model: str = "BAAI/bge-m3"
    # 如果 HuggingFace 连不上（如校园网），使用本地缓存路径：
    # embedding_model: str = "D:\\contract-review-agent\\models\\bge-m3\\models--BAAI--bge-m3\\snapshots\\5617a9f61b028005a4858fdac845db406aefb181"
    keyword_min_matches: int = 2
    keyword_stopwords: list = Field(default_factory=lambda: [
        "协商", "所在地", "提出", "请求", "履行", "对方", "自行"
    ])

    model_config = SettingsConfigDict(env_prefix="POLICY_MATCH_", extra="ignore")


class DatabaseConfig(BaseSettings):
    """数据库配置"""
    url: str = ""
    sqlite_path: str = ""

    model_config = SettingsConfigDict(env_prefix="DATABASE_", extra="ignore")


class QdrantConfig(BaseSettings):
    """Qdrant 配置"""
    enabled: bool = False
    url: str = "http://localhost:6333"
    collection_name: str = "contract_policies"
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    local_mode: bool = True
    local_path: str = ""

    model_config = SettingsConfigDict(env_prefix="QDRANT_", extra="ignore")


class ObservabilityConfig(BaseSettings):
    """可观测性配置"""
    langfuse_enabled: bool = False
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"
    log_level: str = "INFO"
    log_format: str = "structured"

    model_config = SettingsConfigDict(env_prefix="", extra="ignore")


class DocumentParserConfig(BaseSettings):
    """文档解析配置"""
    cjk_fonts: list[str] = Field(default_factory=lambda: [
        "C:/Windows/Fonts/simsun.ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ])
    llm_truncate_chars: int = 8000

    model_config = SettingsConfigDict(env_prefix="DOC_PARSER_", extra="ignore")


# ═══════════════════════════════════════
# 主配置
# ═══════════════════════════════════════

class AppConfig(BaseSettings):
    """应用配置 — 自动从 .env 和环境变量加载"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="",
        extra="ignore",
    )

    # ── 基础 ──
    app_name: str = "contract-review-agent"
    version: str = "1.0.0"
    debug: bool = False
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    data_dir: str = ""
    project_root: str = ""

    # ── LLM ──
    deepseek_api_key: str = Field(default="", alias="DEEPSEEK_API_KEY")
    deepseek_api_base: str = Field(default="", alias="DEEPSEEK_API_BASE")

    llm_clause_model: str = Field(default="deepseek-chat", alias="LLM_CLAUSE_MODEL")
    llm_clause_temp: float = Field(default=0.1, alias="LLM_CLAUSE_TEMP")
    llm_report_model: str = Field(default="deepseek-chat", alias="LLM_REPORT_MODEL")
    llm_report_temp: float = Field(default=0.3, alias="LLM_REPORT_TEMP")
    llm_parse_model: str = Field(default="deepseek-chat", alias="LLM_PARSE_MODEL")
    llm_parse_temp: float = Field(default=0.0, alias="LLM_PARSE_TEMP")

    # ── 子配置 ──
    risk: RiskScorerConfig = Field(default_factory=RiskScorerConfig)
    policy_match: PolicyMatchConfig = Field(default_factory=PolicyMatchConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    qdrant: QdrantConfig = Field(default_factory=QdrantConfig)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)
    doc_parser: DocumentParserConfig = Field(default_factory=DocumentParserConfig)

    # ── 重试（各节点）──
    retry_clause_attempts: int = Field(default=3, alias="RETRY_CLAUSE_ATTEMPTS")
    retry_report_attempts: int = Field(default=3, alias="RETRY_REPORT_ATTEMPTS")
    retry_parse_attempts: int = Field(default=2, alias="RETRY_PARSE_ATTEMPTS")
    retry_base_delay: float = Field(default=2.0, alias="RETRY_BASE_DELAY")
    retry_max_delay: float = Field(default=15.0, alias="RETRY_MAX_DELAY")
    retry_clause_timeout: float = Field(default=30.0, alias="RETRY_CLAUSE_TIMEOUT")
    retry_report_timeout: float = Field(default=45.0, alias="RETRY_REPORT_TIMEOUT")
    retry_parse_timeout: float = Field(default=30.0, alias="RETRY_PARSE_TIMEOUT")

    @property
    def llm(self):
        """兼容旧 API 的 LLM 配置聚合"""
        from types import SimpleNamespace
        return SimpleNamespace(
            api_key=self.deepseek_api_key,
            api_base=self.deepseek_api_base,
            clause_extractor=SimpleNamespace(model=self.llm_clause_model, temperature=self.llm_clause_temp),
            report_generator=SimpleNamespace(model=self.llm_report_model, temperature=self.llm_report_temp),
            document_parser=SimpleNamespace(model=self.llm_parse_model, temperature=self.llm_parse_temp),
        )

    @property
    def retry(self):
        """兼容旧 API 的重试配置聚合"""
        from types import SimpleNamespace
        return SimpleNamespace(
            clause_extractor=SimpleNamespace(
                max_attempts=self.retry_clause_attempts, base_delay=self.retry_base_delay,
                max_delay=self.retry_max_delay, timeout=self.retry_clause_timeout,
            ),
            report_generator=SimpleNamespace(
                max_attempts=self.retry_report_attempts, base_delay=self.retry_base_delay,
                max_delay=self.retry_max_delay, timeout=self.retry_report_timeout,
            ),
            document_parser=SimpleNamespace(
                max_attempts=self.retry_parse_attempts, base_delay=self.retry_base_delay,
                max_delay=self.retry_max_delay, timeout=self.retry_parse_timeout,
            ),
        )


# ═══════════════════════════════════════
# 模块级单例
# ═══════════════════════════════════════

_config: Optional[AppConfig] = None


def config() -> AppConfig:
    """获取配置单例"""
    global _config
    if _config is None:
        _project_root = Path(__file__).parent.parent
        _config = AppConfig(
            data_dir=str(_project_root / "data"),
            project_root=str(_project_root),
            policy_match=PolicyMatchConfig(
                qdrant_local_path=str(_project_root / "data" / "qdrant_storage"),
            ),
        )
    return _config
