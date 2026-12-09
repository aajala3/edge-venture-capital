"""Compute the metrics table. Two passes:

  python -m eval.score            # pass 1: auto-match, writes review CSVs in eval/review/
  (open the review CSVs, fill in the 'human' column: 1 = yes, 0 = no; leave blank to accept 'auto')
  python -m eval.score            # pass 2: uses your overrides, writes eval/results.md

Metrics:
  planted-error recall (strict = labelled contradicted; lenient = contradicted or unverified)
  false-flag rate on original decks (contradicted claims that are not real problems / checked claims)
  baseline recall, run-to-run label consistency, claim-extraction coverage, thesis-fit agreement, time and cost
"""
import csv
import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
REV = ROOT / "eval" / "review"
GT = ROOT / "data" / "ground_truth.csv"
CHECKED = {"verified", "contradicted", "unverified"}


def norm(s):
    return re.sub(r"[\s,%$]", "", str(s or "").lower())


def load_json(p):
    return json.loads(p.read_text()) if p.exists() else None


def deck_run(run, stem):
    d = OUT / f"run{run}" / stem
    c, v = load_json(d / "claims.json"), load_json(d / "verdicts.json")
    if not c or v is None:
        return None
    vb = {x["claim_id"]: x for x in v}
    return [{**cl, **{k: vb.get(cl["id"], {}).get(k) for k in
                      ("label", "discrepancy", "evidence", "missing_competitors")}} for cl in c["claims"]]


def claim_blob(c):
    return norm(" ".join([c.get("claim_text", ""), " ".join(c.get("numbers") or []), c.get("nct_id", ""),
                          c.get("phase", ""), c.get("discrepancy") or ""]))


def read_review(path):
    """Return {key: human_value} for rows a person has filled in."""
    if not path.exists():
        return {}
    return {r["key"]: r["human"].strip() for r in csv.DictReader(path.open()) if r.get("human", "").strip()}


def write_review(path, rows, fields):
    REV.mkdir(parents=True, exist_ok=True)
    old = read_review(path)
    for r in rows:
        r["human"] = old.get(r["key"], "")
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields + ["auto", "human"])
        w.writeheader()
        w.writerows(rows)


def decided(r):
    return int(r["human"]) if r["human"] in ("0", "1") else int(r["auto"])


def match_error(err, claims):
    """Find the agent's claim corresponding to a planted error. Returns (claim or None)."""
    slide = int(err["slide"])
    on_slide = [c for c in claims if abs(int(c["slide"]) - slide) <= 0]
    if err["error_type"] == "omitted_competitor":
        land = [c for c in on_slide if c.get("claim_type") == "competitor_landscape"]
        hit = [c for c in land if any(norm(err["original_value"]) in norm(m) or norm(m) in norm(err["original_value"])
                                      for m in (c.get("missing_competitors") or []))]
        return (hit or land or [None])[0]
    pv = norm(err["planted_value"])
    hit = [c for c in on_slide if pv and pv in claim_blob(c)]
    return (hit or [None])[0]


# ---------------- metrics ----------------

def recall(run=1):
    gt = [r for r in csv.DictReader(GT.open()) if r["status"] in ("ok", "manual")]
    rows = []
    for i, e in enumerate(gt):
        claims = deck_run(run, e["altered_deck"])
        if claims is None:
            continue
        c = match_error(e, claims)
        label = c.get("label") if c else "not_extracted"
        if e["error_type"] == "omitted_competitor":
            caught = bool(c and c.get("missing_competitors") and any(
                norm(e["original_value"]) in norm(m) for m in c["missing_competitors"]))
        else:
            caught = label == "contradicted"
        rows.append({"key": f"r{run}-{i}", "deck": e["altered_deck"], "slide": e["slide"],
                     "error_type": e["error_type"], "planted": e["planted_value"] or f"(removed {e['original_value']})",
                     "agent_claim": (c or {}).get("claim_text", ""), "agent_label": label,
                     "discrepancy": (c or {}).get("discrepancy") or "", "lenient": int(label in ("contradicted", "unverified")),
                     "auto": int(caught)})
    path = REV / f"recall_run{run}.csv"
    write_review(path, rows, ["key", "deck", "slide", "error_type", "planted", "agent_claim", "agent_label",
                              "discrepancy", "lenient"])
    rows = list(csv.DictReader(path.open()))
    n = len(rows)
    strict = sum(decided(r) for r in rows)
    lenient = sum(max(decided(r), int(r["lenient"])) for r in rows)
    by_type = {}
    for r in rows:
        t = by_type.setdefault(r["error_type"], [0, 0])
        t[0] += decided(r)
        t[1] += 1
    return {"n": n, "strict": strict, "lenient": lenient, "by_type": by_type, "rows": rows}


def false_flags(run=1):
    rows, checked = [], 0
    for d in sorted((OUT / f"run{run}").glob("*")):
        if d.name.endswith("_ALTERED"):
            continue
        claims = deck_run(run, d.name)
        if not claims:
            continue
        for c in claims:
            if c.get("label") in CHECKED:
                checked += 1
            if c.get("label") == "contradicted":
                rows.append({"key": f"f{run}-{d.name}-{c['id']}", "deck": d.name, "slide": c["slide"],
                             "claim": c["claim_text"], "discrepancy": c.get("discrepancy") or "",
                             "auto": 1})  # 1 = assume false flag until a human says it is a real issue (0)
    path = REV / f"false_flags_run{run}.csv"
    write_review(path, rows, ["key", "deck", "slide", "claim", "discrepancy"])
    rows = list(csv.DictReader(path.open()))
    ff = sum(decided(r) for r in rows)
    return {"checked": checked, "contradicted": len(rows), "false_flags": ff,
            "reviewed": sum(1 for r in rows if r["human"])}


def baseline_recall():
    gt = [r for r in csv.DictReader(GT.open()) if r["status"] in ("ok", "manual")]
    rows = []
    for i, e in enumerate(gt):
        f = load_json(OUT / "baseline" / e["altered_deck"] / "flags.json")
        if f is None:
            continue
        on_slide = [x for x in f["flags"] if int(x.get("slide", -1)) == int(e["slide"])]
        val = norm(e["planted_value"] or e["original_value"])
        hit = [x for x in on_slide if val and val in norm(x.get("claim_text", "") + x.get("concern", ""))]
        rows.append({"key": f"b-{i}", "deck": e["altered_deck"], "slide": e["slide"], "error_type": e["error_type"],
                     "planted": e["planted_value"], "baseline_flags_on_slide": " | ".join(x["concern"] for x in on_slide),
                     "auto": int(bool(hit))})
    path = REV / "recall_baseline.csv"
    write_review(path, rows, ["key", "deck", "slide", "error_type", "planted", "baseline_flags_on_slide"])
    rows = list(csv.DictReader(path.open()))
    return {"n": len(rows), "caught": sum(decided(r) for r in rows)}


def consistency():
    same = total = 0
    for d in sorted((OUT / "run1").glob("*")):
        a, b = deck_run(1, d.name), deck_run(2, d.name)
        if not a or not b:
            continue
        for c in a:
            if c.get("label") not in CHECKED:
                continue
            cands = [x for x in b if x["slide"] == c["slide"]]
            if not cands:
                continue
            best = max(cands, key=lambda x: SequenceMatcher(None, x["claim_text"], c["claim_text"]).ratio())
            if SequenceMatcher(None, best["claim_text"], c["claim_text"]).ratio() < 0.6:
                continue
            total += 1
            same += best.get("label") == c.get("label")
    return {"pairs": total, "agree": same}


def coverage():
    """eval/manual_claims.csv: deck,slide,claim_text  (a team member's hand-listed claims for ~5 decks)."""
    p = ROOT / "eval" / "manual_claims.csv"
    if not p.exists():
        return None
    hit = n = 0
    for r in csv.DictReader(p.open()):
        claims = deck_run(1, r["deck"]) or []
        on = [c for c in claims if int(c["slide"]) == int(r["slide"])]
        nums = set(re.findall(r"\d+(?:\.\d+)?", r["claim_text"]))
        n += 1
        hit += any(SequenceMatcher(None, c["claim_text"].lower(), r["claim_text"].lower()).ratio() > 0.5
                   or (nums and nums & set(re.findall(r"\d+(?:\.\d+)?", c["claim_text"]))) for c in on)
    return {"manual": n, "covered": hit}


def thesis_fit():
    """eval/human_fit_scores.csv: deck,rater,score"""
    p = ROOT / "eval" / "human_fit_scores.csv"
    if not p.exists():
        return None
    within = n = 0
    for r in csv.DictReader(p.open()):
        s = load_json(OUT / "run1" / r["deck"] / "summary.json")
        if not s:
            continue
        n += 1
        within += abs(int(s["thesis_fit"]) - int(r["score"])) <= 1
    return {"pairs": n, "within_1": within}


def time_cost(folder="run1"):
    sums = [load_json(p) for p in (OUT / folder).glob("*/summary.json")]
    if not sums:
        return None
    k = len(sums)
    return {"decks": k, "min_per_deck": round(sum(s["minutes"] for s in sums) / k, 1),
            "cost_per_deck": round(sum(s["usage"]["cost_usd"] for s in sums) / k, 3)}


def pct(a, b):
    return f"{a}/{b} ({100 * a / b:.0f}%)" if b else "n/a"


def main():
    if not GT.exists():
        sys.exit("data/ground_truth.csv not found — run eval/alter_deck.py first")
    lines = ["# Evaluation results", "", "| Metric | Result | Target |", "|---|---|---|"]
    r1 = recall(1)
    lines.append(f"| Planted-error recall, strict (contradicted) | {pct(r1['strict'], r1['n'])} | ≥ 70% |")
    lines.append(f"| Planted-error recall, lenient (contradicted or unverified) | {pct(r1['lenient'], r1['n'])} | — |")
    b = baseline_recall()
    lines.append(f"| No-tools baseline recall | {pct(b['caught'], b['n'])} | lower than agent |")
    ff = false_flags(1)
    lines.append(f"| False-flag rate (original decks) | {pct(ff['false_flags'], ff['checked'])} "
                 f"[{ff['reviewed']}/{ff['contradicted']} flags reviewed] | ≤ 15% |")
    cs = consistency()
    lines.append(f"| Run-to-run label agreement | {pct(cs['agree'], cs['pairs'])} | — |")
    cv = coverage()
    if cv:
        lines.append(f"| Claim extraction coverage | {pct(cv['covered'], cv['manual'])} | ≥ 80% |")
    tf = thesis_fit()
    if tf:
        lines.append(f"| Thesis fit within 1 point of humans | {pct(tf['within_1'], tf['pairs'])} | — |")
    tc = time_cost()
    if tc:
        lines.append(f"| Time per deck | {tc['min_per_deck']} min (n={tc['decks']}) | vs 60–90 min manual |")
        lines.append(f"| API cost per deck | ${tc['cost_per_deck']} | — |")
    lines += ["", "## Recall by error type (strict)", "", "| Error type | Caught |", "|---|---|"]
    for t, (c, n) in sorted(r1["by_type"].items()):
        lines.append(f"| {t} | {pct(c, n)} |")
    if (OUT / "run2").exists():
        r2 = recall(2)
        lines += ["", f"Run 2 strict recall: {pct(r2['strict'], r2['n'])}"]
    lines += planted_error_table(r1["rows"])
    md = "\n".join(lines)
    (ROOT / "eval").mkdir(parents=True, exist_ok=True)
    (ROOT / "eval" / "results.md").write_text(md)
    write_results_pdf(md)
    print(md)
    print(f"\nReview files in {REV} — fill the 'human' column, then re-run.")


def _cell(s, n=120):
    s = " ".join(str(s or "").split()).replace("|", "/")
    return s if len(s) <= n else s[:n - 1] + "…"


def planted_error_table(rows):
    """One row per planted error: what was planted, what the agent said, and whether it counts as caught."""
    if not rows:
        return []
    out = ["", "## Planted errors, one by one (run 1)", "", "All decks below are the altered copies.", "",
           "| Deck | Slide | Error type | Planted | Agent label | Caught | Agent's discrepancy |",
           "|---|---|---|---|---|---|---|"]
    for r in rows:
        caught = "yes" if decided(r) else "no"
        if r.get("human", "").strip() in ("0", "1"):
            caught += " (human)"
        out.append(f"| {_cell(r['deck'].replace('_ALTERED', ''), 30)} | {r['slide']} | {r['error_type']} | {_cell(r['planted'], 50)} "
                   f"| {r['agent_label']} | {caught} | {_cell(r['discrepancy'])} |")
    out += ["", "Agent label `not_extracted` = the slide reader never pulled the claim; `not_checked` = extracted "
                "but not among the claims selected for verification."]
    return out


def write_results_pdf(md):
    """eval/results.md -> eval/evaluation_results.pdf. A PDF problem never stops scoring: results.md is already saved."""
    try:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from src import report_pdf
        p = report_pdf.write_pdf(md, ROOT / "eval" / report_pdf.RESULTS_PDF, title="Evaluation results",
                                 footer=report_pdf.RESULTS_FOOTER)
        print(f"wrote {p}")
    except Exception as e:
        print(f"WARNING: evaluation results PDF not written ({type(e).__name__}: {e}); "
              f"retry with: python -m src.report_pdf eval/results.md")


if __name__ == "__main__":
    main()
