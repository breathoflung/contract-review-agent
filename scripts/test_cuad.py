"""CUAD合同审查测试"""
import sys; sys.path.insert(0,".")
from src.tools.contract_loader import ContractLoader
from src.tools.policy_store import PolicyStore
from src.graph import build_graph, resume_graph

loader = ContractLoader("data/contracts")
cuad_ids = [x for x in loader.list_all() if x.startswith("CUAD-")]
print(f"CUAD合同: {cuad_ids}")
ps = PolicyStore("data/policies")
graph, cp = build_graph(policy_store=ps)

for cid in cuad_ids:
    c = loader.load(cid)
    if c.get("_load_error"): print(f"{cid}: SKIP"); continue
    s = {"contract_id":cid,"contract":c,"metadata":{},"extracted_clauses":[],"matched_policies":[],"risk_items":[],"overall_risk":"","report":"","needs_approval":False,"approval_decision":"pending","error_log":[],"node_timings":{}}
    r = graph.invoke(s, {"configurable":{"thread_id":f"c-{cid}"}})
    if r.get("__interrupt__"): r = resume_graph(graph,cp,f"c-{cid}","approved")
    risks = r.get("risk_items",[])
    print(f"\n{cid}: {c['title'][:50]}")
    print(f"  风险:{len(risks)} 等级:{r.get('overall_risk','?')}")
    for ri in risks[:8]:
        print(f"  §{ri['section_num']} {ri['risk_type']} ({ri['severity']})")
