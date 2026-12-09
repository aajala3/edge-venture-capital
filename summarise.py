"""Write a readable summary of the checked claims for one deck.

Usage: python summarise.py                          (Candel)
       python summarise.py outputs/run1/<deck name>
"""
import json
import sys

d = sys.argv[1] if len(sys.argv) > 1 else "outputs/run1/09_candel"
c = {x["id"]: x for x in json.load(open(f"{d}/claims.json"))["claims"]}
out = []
for v in json.load(open(f"{d}/verdicts.json")):
    cl = c[v["claim_id"]]
    if v["label"] == "not_checked" or (not v.get("tool_calls") and cl.get("claim_type") == "market"):
        continue
    tools = [t["tool"] + " " + json.dumps(t["input"]) for t in v.get("tool_calls", [])]
    out.append(f"[{v['label']}] slide {cl['slide']} | {cl['claim_type']} | {cl['claim_text']}\n"
               f"   tools: {tools}\n   evidence: {v.get('evidence', '')}\n"
               f"   discrepancy: {v.get('discrepancy', '')}\n")
open(f"{d}/check_summary.txt", "w").write("\n".join(out))
print(len(out), "checked claims written to", f"{d}/check_summary.txt")
