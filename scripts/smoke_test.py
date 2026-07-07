"""Quick smoke test: DOCX → review pipeline"""
import sys, json, time
sys.path.insert(0, ".")

from src.tools.document_parser import parse_docx
from src.tools.policy_store import PolicyStore
from src.graph import build_graph

# 1. Parse DOCX
print("=== 1. Parse DOCX ===")
contract = parse_docx("data/documents/C-001.docx")
print(f"ID: {contract['id']}")
print(f"Type: {contract['type']}")
print(f"Title: {contract['title']}")
print(f"Parties: {contract.get('parties', {})}")
print(f"Sections: {len(contract.get('sections', []))}")
print(f"Source: {contract.get('_source', '?')}")
print(f"Rule fallback: {contract.get('_rule_fallback', False)}")

# 2. Load policies
print("\n=== 2. Load Policies ===")
ps = PolicyStore("data/policies")
print(f"Policies: {ps.policy_count}, Rules: {ps.rule_count}")

# 3. Build graph
print("\n=== 3. Build Graph ===")
graph, cp = build_graph(policy_store=ps)
print("Graph built OK")

# 4. Run review
print("\n=== 4. Run Review ===")
t0 = time.time()
initial_state = {
    "contract_id": contract['id'], "contract": contract, "metadata": {},
    "extracted_clauses": [], "matched_policies": [], "risk_items": [],
    "overall_risk": "", "report": "", "needs_approval": False,
    "approval_decision": "pending", "error_log": [], "node_timings": {},
}
config = {"configurable": {"thread_id": "docx-smoke"}}
result = graph.invoke(initial_state, config)
elapsed = time.time() - t0

if result.get("__interrupt__"):
    payload = result["__interrupt__"][0].value
    print(f"⏸️  INTERRUPTED — {payload['overall_risk']}")
    print(f"   Critical: {payload['critical_count']}, High: {payload['high_count']}, Total: {payload['total_risk_items']}")
    print(f"   Time: {elapsed:.1f}s")

    # 5. Resume
    print("\n=== 5. Resume ===")
    from src.graph import resume_graph
    final = resume_graph(graph, cp, "docx-smoke", "approved")
    print(f"Decision: {final.get('approval_decision')}")
    print(f"Risk: {final.get('overall_risk')}")
    print(f"Risk items: {len(final.get('risk_items', []))}")
    report = final.get('report', '')[:200]
    print(f"Report preview: {report[:200]}...")
else:
    print(f"✅ AUTO-PASSED — {result.get('overall_risk')} ({elapsed:.1f}s)")
    print(f"Risk items: {len(result.get('risk_items', []))}")

print("\n=== DONE ===")
