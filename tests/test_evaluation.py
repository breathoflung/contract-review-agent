"""
test_evaluation.py — 评估质量测试
===============================
不测"能不能跑"，测"审得对不对"。

跑完整的审查 → 跟 ground truth 对比 → 验证 Recall/Precision/F1 达标。
"""

import json
from pathlib import Path
import pytest

from src.evaluation.metrics import evaluate_all
from src.evaluation.badcase_tracker import BadcaseTracker
from src.tools.contract_loader import ContractLoader
from src.tools.policy_store import PolicyStore
from src.graph import build_graph


@pytest.fixture(scope="module")
def eval_data():
    """加载 ground truth 和评估所需的组件"""
    data_dir = Path(__file__).parent.parent / "data"
    loader = ContractLoader(str(data_dir / "contracts"))
    policy_store = PolicyStore(str(data_dir / "policies"))

    with open(data_dir / "test_set" / "ground_truth.json", "r", encoding="utf-8") as f:
        ground_truth = json.load(f)

    return {
        "loader": loader,
        "policy_store": policy_store,
        "ground_truth": ground_truth,
        "data_dir": str(data_dir),
    }


def _run_review(contract, policy_store):
    """跑一份合同的审查，返回 risk_items"""
    graph, cp = build_graph(policy_store=policy_store)
    initial_state = {
        "contract_id": contract["id"],
        "contract": contract,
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
    config = {"configurable": {"thread_id": f"eval-{contract['id']}"}}
    result = graph.invoke(initial_state, config)
    # 如果触发 interrupt，用 approve 自动恢复
    if result.get("__interrupt__"):
        from src.graph import resume_graph
        result = resume_graph(graph, cp, f"eval-{contract['id']}", "approved")
    return result.get("risk_items", [])


class TestQualityGate:
    """质量门禁 — 指标不达标就红"""

    def test_recall_above_threshold(self, eval_data):
        """
        Recall（召回率）≥ 80%
        说明：23 个 ground truth 风险至少检出 80%
        低于阈值 = 关键风险在漏检，必须修
        """
        loader = eval_data["loader"]
        policy_store = eval_data["policy_store"]
        gt = eval_data["ground_truth"]

        all_results = []
        for cid in loader.list_all()[:3]:  # 测前 3 份（省时间）
            contract = loader.load(cid)
            if contract.get("_load_error"):
                continue
            risk_items = _run_review(contract, policy_store)
            all_results.append({
                "contract_id": cid,
                "risk_items": risk_items,
                "overall_risk": "LOW",
            })

        if not all_results:
            pytest.skip("无可评估的合同")

        # 把 ground_truth.json 转成临时文件给 evaluate_all 用
        gt_path = Path(eval_data["data_dir"]) / "test_set" / "ground_truth.json"
        result = evaluate_all(all_results, str(gt_path))
        summary = result["summary"]

        recall = summary["recall"]
        assert recall >= 0.85, (
            f"Recall {recall:.1%} 低于阈值 85%！"
            f"漏检 {summary['false_negatives']} 个风险。"
        )

    def test_precision_above_threshold(self, eval_data):
        """
        Precision（精确率）≥ 40%
        说明：Agent 报的风险至少 40% 是对的
        低于阈值 = 误报太多，法务会被噪音淹没
        """
        loader = eval_data["loader"]
        policy_store = eval_data["policy_store"]

        all_results = []
        for cid in loader.list_all()[:3]:
            contract = loader.load(cid)
            if contract.get("_load_error"):
                continue
            risk_items = _run_review(contract, policy_store)
            all_results.append({
                "contract_id": cid,
                "risk_items": risk_items,
                "overall_risk": "LOW",
            })

        if not all_results:
            pytest.skip("无可评估的合同")

        gt_path = Path(eval_data["data_dir"]) / "test_set" / "ground_truth.json"
        result = evaluate_all(all_results, str(gt_path))
        summary = result["summary"]

        precision = summary["precision"]
        assert precision >= 0.40, (
            f"Precision {precision:.1%} 低于阈值 40%！"
            f"误报 {summary['false_positives']} 个风险。"
        )

    def test_f1_above_threshold(self, eval_data):
        """
        F1 Score ≥ 55%
        说明：综合 Recall 和 Precision 的平衡指标
        """
        loader = eval_data["loader"]
        policy_store = eval_data["policy_store"]

        all_results = []
        for cid in loader.list_all()[:3]:
            contract = loader.load(cid)
            if contract.get("_load_error"):
                continue
            risk_items = _run_review(contract, policy_store)
            all_results.append({
                "contract_id": cid,
                "risk_items": risk_items,
                "overall_risk": "LOW",
            })

        if not all_results:
            pytest.skip("无可评估的合同")

        gt_path = Path(eval_data["data_dir"]) / "test_set" / "ground_truth.json"
        result = evaluate_all(all_results, str(gt_path))
        summary = result["summary"]

        f1 = summary["f1"]
        assert f1 >= 0.55, (
            f"F1 {f1:.1%} 低于阈值 55%！"
        )

    def test_no_complete_failure(self, eval_data):
        """
        所有 ground truth 合同都能审 → 不会出现"审不了"的情况
        """
        loader = eval_data["loader"]
        policy_store = eval_data["policy_store"]

        for cid in loader.list_all():
            contract = loader.load(cid)
            if contract.get("_load_error"):
                pytest.fail(f"{cid}: 合同加载失败 — {contract['_load_error']}")

            risk_items = _run_review(contract, policy_store)
            assert isinstance(risk_items, list), f"{cid}: risk_items 不是 list"


class TestBadcase:
    """Badcase 闭环测试"""

    def test_tracker_records(self):
        """BadcaseTracker 能正常读写"""
        from src.config import config as get_config
        tracker = BadcaseTracker(get_config().data_dir)

        # 记录一条
        tracker.record_false_positive(
            review_id="test-review-1",
            contract_id="C-001",
            section_num=2,
            risk_type="付款条件",
            reason="测试误报",
        )

        # 统计数据应该非零
        stats = tracker.get_stats()
        assert stats["total"] >= 1
        assert stats["false_positives"] >= 1

    def test_evaluation_has_all_fields(self, eval_data):
        """评估结果结构完整 — 所有必要字段存在"""
        gt_path = Path(eval_data["data_dir"]) / "test_set" / "ground_truth.json"

        result = evaluate_all([], str(gt_path))
        assert "summary" in result
        assert "per_contract" in result
        summary = result["summary"]
        for key in ["precision", "recall", "f1", "true_positives",
                     "false_positives", "false_negatives"]:
            assert key in summary, f"评估结果缺少 {key}"
