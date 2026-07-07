"""
main.py — FastAPI 应用工厂
==========================
create_app() 创建 FastAPI 实例，注册路由和中间件。

生产部署：
  uvicorn src.api.main:app --host 0.0.0.0 --port 8000
"""

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import time

from .routes import contracts_router, reviews_router, approvals_router, badcases_router
from .schemas import HealthResponse, ErrorResponse
from ..config import config as get_config
from ..db.database import init_db
from ..tools.policy_store import PolicyStore
from ..tools.contract_loader import ContractLoader


def create_app() -> FastAPI:
    """
    FastAPI 应用工厂。

    设计：
      用工厂函数而非全局 app 实例，
      好处是测试时可以创建独立实例，不影响全局状态。
    """
    cfg = get_config()

    app = FastAPI(
        title="智能合同审查 Agent API",
        description="基于 LangGraph 的企业级合同智能审查系统",
        version=cfg.version,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # ── CORS（允许前端跨域调用）──
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── 请求计时中间件 ──
    @app.middleware("http")
    async def add_timing_header(request: Request, call_next):
        start = time.time()
        response = await call_next(request)
        elapsed = time.time() - start
        response.headers["X-Process-Time"] = f"{elapsed:.3f}s"
        return response

    # ── 全局异常处理 ──
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                error="internal_error",
                detail=str(exc),
            ).model_dump(),
        )

    # ── 注册路由 ──
    app.include_router(contracts_router)
    app.include_router(reviews_router)
    app.include_router(approvals_router)
    app.include_router(badcases_router)

    # ── 健康检查 ──
    @app.get("/api/v1/health", response_model=HealthResponse, tags=["system"])
    def health_check():
        """健康检查 + 基本状态信息"""
        try:
            data_dir = cfg.data_dir
            policy_store = PolicyStore(f"{data_dir}/policies")
            contract_loader = ContractLoader(f"{data_dir}/contracts")

            return HealthResponse(
                status="ok",
                version=cfg.version,
                db_connected=True,
                policy_count=policy_store.policy_count,
                contract_count=len(contract_loader.list_all()),
            )
        except Exception as e:
            return HealthResponse(
                status="degraded",
                version=cfg.version,
                db_connected=False,
            )

    # ── 启动事件：初始化数据库 + 同步合同数据 ──
    @app.on_event("startup")
    def on_startup():
        """应用启动时执行"""
        init_db()

        # 将 data/contracts/ 中的 JSON 合同同步到数据库
        try:
            loader = ContractLoader(f"{cfg.data_dir}/contracts")
            from ..db.repository import ContractRepository
            from ..db.models import Contract

            for cid in loader.list_all():
                contract_json = loader.load(cid)
                existing = ContractRepository.get(cid)
                if existing is None:
                    contract = Contract(
                        id=contract_json["id"],
                        title=contract_json.get("title", ""),
                        contract_type=contract_json.get("type", ""),
                        parties=contract_json.get("parties", {}),
                        amount=contract_json.get("amount"),
                        sign_date=contract_json.get("sign_date", ""),
                        raw_json=contract_json,
                    )
                    ContractRepository.save(contract)
                    print(f"  📄 已同步合同到数据库: {cid}")
        except Exception as e:
            print(f"  ⚠️ 合同数据同步失败: {e}")

        print(f"🚀 API 已启动: http://{cfg.api_host}:{cfg.api_port}")
        print(f"📚 API 文档: http://{cfg.api_host}:{cfg.api_port}/docs")

    return app


# ── 模块级 app 实例（供 uvicorn 直接引用）──
app = create_app()
