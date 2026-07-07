"""
conftest.py — 测试夹具
=====================
共享的测试基础设施：fixtures for nodes, graph, API client。
"""

import sys
from pathlib import Path
import pytest

# 项目根目录加入 path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.tools.policy_store import PolicyStore
from src.tools.contract_loader import ContractLoader
from src.graph import build_graph


@pytest.fixture(scope="module")
def policy_store():
    """政策存储实例（模块级复用）"""
    data_dir = Path(__file__).parent.parent / "data"
    return PolicyStore(str(data_dir / "policies"))


@pytest.fixture(scope="module")
def contract_loader():
    """合同加载器（模块级复用）"""
    data_dir = Path(__file__).parent.parent / "data"
    return ContractLoader(str(data_dir / "contracts"))


@pytest.fixture(scope="module")
def sample_contract(contract_loader):
    """C-001 合同数据"""
    return contract_loader.load("C-001")


@pytest.fixture(scope="module")
def graph_and_cp(policy_store):
    """编译后的 graph + checkpointer（模块级复用）"""
    return build_graph(policy_store=policy_store)


@pytest.fixture
def initial_state(sample_contract):
    """初始 state（每个测试独立）"""
    return {
        "contract_id": "C-001",
        "contract": sample_contract,
        "metadata": {},
        "extracted_clauses": [],
        "matched_policies": [],
        "risk_items": [],
        "overall_risk": "",
        "report": "",
        "needs_approval": False,
        "approval_decision": "pending",
        "error_log": [],
        "node_timings": {},
    }
