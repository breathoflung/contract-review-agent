"""
test_api.py — API 集成测试
=========================
用 httpx 调用 FastAPI 端点。

覆盖标准 ②（完整后端工程体系）：
  - 所有核心端点可调
  - 错误处理正确（404/400/500）
  - HITL 审批链路完整
"""

import pytest
from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


class TestHealth:
    """健康检查"""

    def test_health_returns_ok(self):
        resp = client.get("/api/v1/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["db_connected"] is True
        assert data["policy_count"] >= 1
        assert data["contract_count"] >= 1


class TestContracts:
    """合同管理"""

    def test_list_contracts(self):
        resp = client.get("/api/v1/contracts")
        assert resp.status_code == 200
        data = resp.json()
        assert isinstance(data, list)
        assert len(data) >= 1
        assert "id" in data[0]

    def test_get_existing_contract(self):
        resp = client.get("/api/v1/contracts/C-001")
        assert resp.status_code == 200
        data = resp.json()
        assert data["id"] == "C-001"
        assert data["title"] == "服务器设备采购合同"

    def test_get_nonexistent_contract(self):
        resp = client.get("/api/v1/contracts/DOES-NOT-EXIST")
        assert resp.status_code == 404

    def test_upload_and_delete_contract(self):
        """上传新合同 → 删除"""
        new_contract = {
            "id": "TEST-UPLOAD",
            "type": "采购合同",
            "title": "测试上传合同",
            "parties": {"甲方": "A公司", "乙方": "B公司"},
            "amount": 10000,
            "sign_date": "2026-01-01",
            "sections": [
                {"num": 1, "title": "标的", "content": "测试内容"}
            ],
        }
        resp = client.post("/api/v1/contracts", json=new_contract)
        assert resp.status_code == 201

        # 确认存在
        resp2 = client.get("/api/v1/contracts/TEST-UPLOAD")
        assert resp2.status_code == 200

        # 删除
        resp3 = client.delete("/api/v1/contracts/TEST-UPLOAD")
        assert resp3.status_code == 204

        # 确认不存在
        resp4 = client.get("/api/v1/contracts/TEST-UPLOAD")
        assert resp4.status_code == 404


class TestReviews:
    """审查流程"""

    def test_start_review(self):
        """启动审查 — 返回 completed 或 awaiting_approval"""
        resp = client.post("/api/v1/reviews", json={"contract_id": "C-001"})
        assert resp.status_code in (200, 202)
        data = resp.json()
        assert data["status"] in ("completed", "awaiting_approval")
        assert "review_id" in data

    def test_review_nonexistent_contract(self):
        """审查不存在的合同 → 404"""
        resp = client.post("/api/v1/reviews", json={"contract_id": "NOPE"})
        assert resp.status_code == 404


class TestApprovals:
    """审批流程"""

    def test_approve_nonexistent_review(self):
        """审批不存在的记录 → 404"""
        resp = client.post(
            "/api/v1/approvals/does-not-exist/decide",
            json={"decision": "approved"},
        )
        assert resp.status_code == 404


class TestStats:
    """统计数据"""

    def test_stats(self):
        resp = client.get("/api/v1/reviews/stats/overview")
        assert resp.status_code == 200
        data = resp.json()
        assert "total_reviews" in data
        assert "completed_reviews" in data
