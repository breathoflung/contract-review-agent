"""
main.py — 智能合同审查 Agent 入口 (typer)
=========================================
v3.0: typer CLI 替代手写 sys.argv 解析

用法：
  python main.py                       审查所有合同 + 评估
  python main.py C-001                 只审查指定合同
  python main.py --resume C-001 --decision approved  恢复被暂停的审查
  python main.py --evaluate            只跑评估
"""

import json
import time
from pathlib import Path
from typing import Optional, Annotated

import typer

app = typer.Typer(help="智能合同审查 Agent v3.0 — 6节点 LangGraph + HITL")

PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"


@app.command()
def review(
    contract_ids: Annotated[
        Optional[list[str]],
        typer.Argument(help="合同 ID 列表，如 C-001 C-002。不指定则审查全部"),
    ] = None,
    evaluate: Annotated[
        bool, typer.Option("--evaluate", help="只运行评估，不审查")
    ] = False,
    resume: Annotated[
        Optional[str], typer.Option("--resume", help="恢复被中断的审查: review_id")
    ] = None,
    decision: Annotated[
        Optional[str], typer.Option("--decision", help="审批决策: approved|rejected|modified")
    ] = None,
):
    """审查合同"""
    # ── Resume 模式 ──
    if resume:
        _do_resume(resume, decision or "approved")
        return

    # ── 初始化 ──
    from src.tools.contract_loader import ContractLoader
    from src.tools.policy_store import PolicyStore
    from src.graph import build_graph

    loader = ContractLoader(str(DATA_DIR / "contracts"))
    policy_store = PolicyStore(str(DATA_DIR / "policies"))

    typer.echo(f"\n📋 已加载 {policy_store.policy_count} 份政策文档、{policy_store.rule_count} 条规则")
    typer.echo(f"📄 可用合同: {', '.join(loader.list_all())}")
    typer.echo()

    if evaluate:
        _run_evaluate_only()
        return

    # ── 构建图 ──
    graph, checkpointer = build_graph(policy_store=policy_store)

    # ── 加载合同 ──
    all_contracts = loader.load_batch(contract_ids)
    typer.echo(f"🔍 开始审查 {len(all_contracts)} 份合同...\n")

    all_results = []
    interrupted = []

    for contract in all_contracts:
        if contract.get("_load_error"):
            typer.echo(f"  ⚠️ {contract['id']}: 加载失败 — {contract['_load_error']}")
            continue

        cid = contract["id"]
        typer.echo(f"  📝 审查 {cid}: {contract.get('title', '')}")

        initial_state = {
            "contract_id": cid,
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

        config = {"configurable": {"thread_id": cid}}
        t_start = time.time()

        try:
            final_state = graph.invoke(initial_state, config)

            if final_state.get("__interrupt__"):
                interrupt_data = final_state["__interrupt__"]
                payload = interrupt_data[0].value if interrupt_data else {}
                total_time = time.time() - t_start

                typer.echo(f"    ⏸️  审查暂停 — 需要人工审批")
                typer.echo(f"    综合风险: {final_state.get('overall_risk', '?')}")
                typer.echo(f"    重大风险: {payload.get('critical_count', 0)} 项")
                typer.echo(f"    高风险: {payload.get('high_count', 0)} 项")
                typer.echo(f"    ⏱ 耗时: {total_time:.1f}s")
                typer.echo(f"    💡 恢复: python main.py --resume {cid} --decision approved")
                typer.echo()

                interrupted.append({"contract_id": cid, "payload": payload})
                continue

        except Exception as e:
            typer.echo(f"    ❌ Agent 执行异常: {e}")
            continue

        total_time = time.time() - t_start
        overall_risk = final_state.get("overall_risk", "?")
        risk_count = len(final_state.get("risk_items", []))
        needs_approval = "🔴 需审批" if final_state.get("needs_approval") else "🟢 自动通过"

        typer.echo(f"    综合风险: {overall_risk} | 风险项: {risk_count} | {needs_approval}")
        typer.echo(f"    ⏱ 耗时: {total_time:.1f}s")

        timings = final_state.get("node_timings", {})
        if timings:
            timing_str = " | ".join(f"{k}: {v:.1f}s" for k, v in timings.items())
            typer.echo(f"    节点耗时: {timing_str}")

        errors = final_state.get("error_log", [])
        if errors:
            for err in errors:
                typer.echo(f"    ⚠️ {err}")

        report = final_state.get("report", "")
        if report:
            report_path = PROJECT_ROOT / "data" / "reports" / f"{cid}_report.md"
            report_path.parent.mkdir(exist_ok=True)
            report_path.write_text(report, encoding="utf-8")
            typer.echo(f"    📄 报告: {report_path}")

        typer.echo()

        all_results.append({
            "contract_id": cid,
            "risk_items": final_state.get("risk_items", []),
            "overall_risk": overall_risk,
        })

    # ── 汇总 ──
    if interrupted:
        typer.echo("=" * 70)
        typer.echo(f"  ⏸️  {len(interrupted)} 份合同等待人工审批:")
        for item in interrupted:
            typer.echo(f"     {item['contract_id']}: --resume {item['contract_id']} --decision <decision>")
        typer.echo("=" * 70)
        typer.echo()

    # ── 评估 ──
    if all_results:
        from src.evaluation.metrics import evaluate_all, print_evaluation_report
        typer.echo("=" * 70)
        typer.echo("  运行评估...")
        typer.echo("=" * 70)

        gt_path = str(DATA_DIR / "test_set" / "ground_truth.json")
        eval_result = evaluate_all(all_results, gt_path)
        print_evaluation_report(eval_result)

        eval_path = PROJECT_ROOT / "data" / "reports" / "evaluation_results.json"
        eval_path.parent.mkdir(exist_ok=True)
        eval_path.write_text(json.dumps(eval_result, ensure_ascii=False, indent=2), encoding="utf-8")
        typer.echo(f"  评估结果: {eval_path}")


def _do_resume(thread_id: str, decision: str) -> None:
    """恢复被 interrupt 暂停的审查"""
    valid = {"approved", "rejected", "modified"}
    if decision not in valid:
        typer.echo(f"❌ 无效决策: {decision}。有效值: {valid}")
        return

    from src.tools.policy_store import PolicyStore
    from src.graph import build_graph, resume_graph

    typer.echo(f"🔄 恢复审查 {thread_id}，决策: {decision}...")

    policy_store = PolicyStore(str(DATA_DIR / "policies"))
    graph, checkpointer = build_graph(policy_store=policy_store)

    try:
        final_state = resume_graph(graph, checkpointer, thread_id, decision)
    except Exception as e:
        typer.echo(f"❌ 恢复失败: {e}")
        return

    overall_risk = final_state.get("overall_risk", "?")
    risk_count = len(final_state.get("risk_items", []))
    approval_decision = final_state.get("approval_decision", "?")

    typer.echo(f"✅ 审查完成")
    typer.echo(f"   综合风险: {overall_risk} | 风险项: {risk_count} | 审批: {approval_decision}")

    report = final_state.get("report", "")
    if report:
        report_path = PROJECT_ROOT / "data" / "reports" / f"{thread_id}_report.md"
        report_path.parent.mkdir(exist_ok=True)
        report_path.write_text(report, encoding="utf-8")
        typer.echo(f"   📄 报告: {report_path}")


def _run_evaluate_only() -> None:
    """只跑评估"""
    from src.evaluation.metrics import print_evaluation_report

    eval_path = PROJECT_ROOT / "data" / "reports" / "evaluation_results.json"
    if eval_path.exists():
        with open(eval_path, "r", encoding="utf-8") as f:
            prev = json.load(f)
        typer.echo("📊 上次评估结果:")
        print_evaluation_report(prev)
    else:
        typer.echo("⚠️ 无已保存评估结果，请先运行 python main.py")


def main():
    app()


if __name__ == "__main__":
    main()
