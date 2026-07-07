"""全量评估: 真实合同 + 混合检索"""
import sys, os
sys.path.insert(0, ".")
from src.tools.contract_loader import ContractLoader
from src.tools.policy_store import PolicyStore
from src.graph import build_graph, resume_graph
from src.evaluation.metrics import evaluate_all, print_evaluation_report

loader = ContractLoader("data/contracts")
ids = [x for x in loader.list_all() if x.startswith("C-") or x.startswith("GOV-")][:8]
print(f"合同: {len(ids)}份")

ps = PolicyStore("data/policies")
print(f"Qdrant:{ps._qdrant_ok} BM25:{ps._bm25_ok} Rules:{ps.rule_count} Chunks:{len(ps._chunks)}")

graph, cp = build_graph(policy_store=ps)
results = []

for cid in ids:
    c = loader.load(cid)
    if c.get("_load_error"):
        print(f"  {cid}: SKIP ({c['_load_error']})")
        continue
    print(f"  {cid}...")
    s = {
        "contract_id": cid, "contract": c, "metadata": {},
        "extracted_clauses": [], "matched_policies": [], "risk_items": [],
        "overall_risk": "", "report": "", "needs_approval": False,
        "approval_decision": "pending", "error_log": [], "node_timings": {},
    }
    r = graph.invoke(s, {"configurable": {"thread_id": f"y-{cid}"}})
    if r.get("__interrupt__"):
        r = resume_graph(graph, cp, f"y-{cid}", "approved")
    nm = len(r.get("matched_policies", []))
    qd = sum(1 for m in r.get("matched_policies", []) if "Qdrant" in m.get("match_reason", ""))
    bm = sum(1 for m in r.get("matched_policies", []) if "BM25" in m.get("match_reason", ""))
    nr = len(r.get("risk_items", []))
    print(f"    匹配{nm}(Qdrant:{qd} BM25:{bm}) 风险{nr}")
    results.append({
        "contract_id": cid,
        "risk_items": r.get("risk_items", []),
        "overall_risk": r.get("overall_risk", ""),
    })

print()
print_evaluation_report(evaluate_all(results, "data/test_set/ground_truth.json"))
