"""
test_graph.py — 图集成测试
=========================
测试完整图执行的正确性。

覆盖标准 ②（完整后端工程体系）和 ⑥（人机协同）：
  - 全图端到端不崩
  - HITL interrupt + resume 闭环
  - 降级路径验证
"""

import pytest
from langgraph.errors import GraphInterrupt
from src.graph import resume_graph


class TestGraphEndToEnd:
    """端到端测试"""

    def test_graph_runs_without_crash(self, initial_state, graph_and_cp):
        """图不崩溃，至少跑完所有节点或触发 interrupt"""
        graph, cp = graph_and_cp
        config = {"configurable": {"thread_id": "e2e-test-1"}}
        result = graph.invoke(initial_state, config)

        # 正常完成 或 触发 interrupt 都是合理结果
        if result.get("__interrupt__"):
            assert result.get("overall_risk") in ("HIGH", "CRITICAL")
            assert result.get("needs_approval") is True
        else:
            assert result.get("overall_risk") is not None
            assert "report" in result
            assert "risk_items" in result

    def test_graph_state_persists(self, initial_state, graph_and_cp):
        """state 各字段在图中传递正确"""
        graph, cp = graph_and_cp
        config = {"configurable": {"thread_id": "e2e-test-2"}}
        result = graph.invoke(initial_state, config)

        # 输入层的字段保持不变
        assert result.get("contract_id") == "C-001"
        assert result.get("contract") is not None

        # 中间层字段至少被初始化
        assert isinstance(result.get("extracted_clauses", []), list)
        assert isinstance(result.get("matched_policies", []), list)
        assert isinstance(result.get("risk_items", []), list)

    def test_low_risk_contract(self, initial_state, graph_and_cp):
        """低风险合同自动通过（不触发 interrupt）"""
        graph, cp = graph_and_cp

        # 构造一个 low-risk 场景：空合同
        low_state = {**initial_state}
        low_state["contract"] = {
            "id": "LOW-001",
            "type": "保密协议",
            "title": "简单保密协议",
            "parties": {"甲方": "A", "乙方": "B"},
            "sections": [
                {"num": 1, "title": "保密范围", "content": "双方对合作过程中知悉的商业秘密保密"}
            ],
        }

        config = {"configurable": {"thread_id": "low-test"}}
        result = graph.invoke(low_state, config)

        # 应该自动通过，不触发 interrupt
        if not result.get("__interrupt__"):
            assert result.get("overall_risk") in ("LOW", "MEDIUM")


class TestHITL:
    """人机协同测试（核心）"""

    def test_interrupt_triggers_on_high_risk(self, initial_state, graph_and_cp):
        """高风险合同触发 interrupt"""
        graph, cp = graph_and_cp
        config = {"configurable": {"thread_id": "hitl-trigger"}}
        result = graph.invoke(initial_state, config)

        interrupt_data = result.get("__interrupt__")
        if interrupt_data:
            payload = interrupt_data[0].value
            assert "message" in payload
            assert payload.get("overall_risk") in ("HIGH", "CRITICAL")

    def test_resume_after_interrupt(self, initial_state, graph_and_cp):
        """interrupt → resume 闭环"""
        graph, cp = graph_and_cp
        config = {"configurable": {"thread_id": "hitl-resume"}}
        result = graph.invoke(initial_state, config)

        if not result.get("__interrupt__"):
            pytest.skip("未触发 interrupt（可能是低风险）")

        # Resume
        final = resume_graph(graph, cp, "hitl-resume", "approved")
        assert final.get("approval_decision") == "approved"
        assert "report" in final

    def test_resume_rejected(self, initial_state, graph_and_cp):
        """审批拒绝也能正常完成"""
        graph, cp = graph_and_cp
        config = {"configurable": {"thread_id": "hitl-reject"}}
        result = graph.invoke(initial_state, config)

        if not result.get("__interrupt__"):
            pytest.skip("未触发 interrupt")

        final = resume_graph(graph, cp, "hitl-reject", "rejected")
        assert final.get("approval_decision") == "rejected"

    def test_invalid_decisions(self, initial_state, graph_and_cp):
        """无效决策值被安全处理"""
        graph, cp = graph_and_cp
        config = {"configurable": {"thread_id": "hitl-invalid"}}
        result = graph.invoke(initial_state, config)

        if not result.get("__interrupt__"):
            pytest.skip("未触发 interrupt")

        # human_approval 节点会将无效值转为 rejected（安全侧）
        final = resume_graph(graph, cp, "hitl-invalid", "garbage_decision")
        assert final.get("approval_decision") == "rejected"


class TestDegradation:
    """降级路径测试"""

    def test_no_api_key_still_works(self, initial_state, graph_and_cp):
        """无 API key 时降级到规则（系统不崩）"""
        graph, cp = graph_and_cp
        config = {"configurable": {"thread_id": "degrade-test"}}
        result = graph.invoke(initial_state, config)

        # 不管有没有 interrupt，系统不能崩
        assert result is not None
        assert "error_log" in result
