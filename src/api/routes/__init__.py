"""routes 包 — API 路由"""

from .contracts import router as contracts_router
from .reviews import router as reviews_router
from .approvals import router as approvals_router
from .badcases import router as badcases_router

__all__ = [
    "contracts_router",
    "reviews_router",
    "approvals_router",
    "badcases_router",
]
