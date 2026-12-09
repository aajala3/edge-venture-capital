"""Step 2: for each checkable claim, an agent loop chooses tools, gathers evidence, and records ONE label.
The verifier only labels claims; it never judges the company."""
import hashlib
import json
import os
import re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from . import llm
from .tools import TOOL_SPECS, run_tool

CHECKABLE = {"trial", "efficacy", "enrolment", "competitor_landscape", "market"}
MAX_TOOL_ROUNDS = 2
TOOL_RESULT_CHARS = 6000  # cap on each tool result shown to the model (re-sent on every later round)
LABELS = ("verified", "contradicted", "unverified")

VERDICT_TOOL = {
    "name": "record_verdict",
    "description": "Record the final label for this claim. Call exactly once, when you are done gathering evidence.",
    "input_schema": {
        "type": "object",
        "properties": {
            "label": {"type": "string", "enum": ["verified", "contradicted", "unverified"]},
            "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
            "discrepancy": {"type": "string",
                            "description": "If contradicted: exactly what differs, deck value vs source value (e.g. 'deck says Phase 2; registry says PHASE1'). Else empty."},
            "evidence": {"type": "string", "description": "One or two sentences summarising what the sources show."},
            "sources": {"type": "array", "items": {"type": "string"}, "description": "URLs used"},
            "missing_competitors": {"type": "array", "items": {"type": "string"},
                                    "description": "For competitor_landscape claims: notable programmes (same indication/target, same or later phase) not on the slide."},
        },
        "required": ["label", "confidence", "evidence"],
    },
}

SYSTEM = """You are a fact-checker for a life-sciences VC fund. You check ONE claim from a biotech pitch deck against public sources using the tools provided, then call record_verdict.

Labels:
- verified: a source clearly supports the claim (matching phase, NCT ID, enrolment, result, etc.).
- contradicted: a source clearly conflicts with the claim. Examples: the NCT ID does not exist or belongs to a different drug/sponsor; the registry lists a different phase; deck enrolment or response figures are materially higher than the registry or publication; a landscape slide omits a same-target competitor at the same or a later phase. State the exact discrepancy.
- unverified: you could not find evidence either way. Absence of evidence is NOT contradiction. Preclinical claims and market sizes are usually unverified.

Rules:
- Be precise about numbers: an ACTUAL enrolment of 46 on the registry vs 64 in the deck is a contradiction. An ESTIMATED enrolment is a target set at registration and is often out of date: a difference from an ESTIMATED figure is NEVER a contradiction (label unverified and note it).
- Sponsors: many trials are run by an academic centre or investigator rather than the company (investigator-sponsored), and drugs change names (e.g. rQNestin34.5v.2 = CAN-3110 = linoserpaturev; CAN-2409 = aglatimagene besadenovec). A different sponsor or an earlier/code name is NOT a contradiction. Only contradict an NCT ID if the registered drug is clearly a different drug, or the NCT ID does not exist.
- A contradiction must concern the specific facts in THIS claim (its phase, numbers, ID, result or competitors), not something else about the trial.
- Only compare like with like. A result contradicts the claim only if the source reports the SAME endpoint, population and timepoint (e.g. cancer-specific DFS vs all-cause DFS, a subgroup vs the ITT population, 2-year vs 5-year rates, or an interim vs final analysis are DIFFERENT measures). If the source reports a different measure, the label is unverified and you should say which measure the source reports.
- Phase naming: registry PHASE1|PHASE2 = 'Phase 1/2'; 'Phase 1b' and 'Phase 2a' are sub-phases of Phase 1 and 2.
- Do not trust the deck's own footnotes as proof; check the source itself.
- Companies change names and drugs have code names (e.g. CAN-2409 = aglatimagene); search by both when needed.
- For market-size claims, use no tools: label unverified unless the number is clearly implausible, in which case note it in evidence.
- You MUST base every verdict on tool results from THIS session. Never label a claim verified or contradicted from memory or training data; if the tools returned nothing useful, the label is unverified.
- Use at most 2 extra lookups, then call record_verdict."""


def _first_drug(claim, deck_drugs):
    return (claim.get("drug") or "").strip() or (deck_drugs[0] if len(deck_drugs) == 1 else "")


def prefetch(claim, company, deck_drugs):
    """Run the obvious lookups for this claim in code, before the model sees it. Returns [(tool, input, result)]."""
    t = claim.get("claim_type")
    drug = _first_drug(claim, deck_drugs)
    ind = (claim.get("indication") or "").strip()
    plan = []
    if claim.get("nct_id"):
        plan.append(("get_trial", {"nct_id": claim["nct_id"].strip()}))
    if t == "competitor_landscape" and ind:
        plan.append(("find_competitors", {"indication": ind, "target": claim.get("target", ""),
                                          "exclude_sponsor": company}))
    elif drug and not claim.get("nct_id"):
        plan.append(("search_trials", {"intervention": drug, "condition": ind}))
    if t == "efficacy" and drug:
        plan.append(("search_pubmed", {"query": f"{drug} {ind}".strip()}))
    out = []
    for name, args in plan:
        res = run_tool(name, args)
        # if a drug+indication search finds nothing, retry with the drug alone
        if name == "search_trials" and not res.get("n_returned") and args.get("condition"):
            args = {"intervention": drug}
            res = run_tool(name, args)
        out.append((name, args, res))
    return out


def _clean_verdict(inp):
    """Validate and normalise a verdict. Returns None if the label is missing or not one of LABELS
    (e.g. 'false', 'not_checked'); fixes harmless variations like 'Verified' or a missing confidence."""
    if not isinstance(inp, dict):
        return None
    out = dict(inp)
    label = str(out.get("label", "")).strip().lower()
    if label not in LABELS:
        return None
    out["label"] = label
    conf = str(out.get("confidence", "")).strip().lower()
    out["confidence"] = conf if conf in ("high", "medium", "low") else "low"
    out["evidence"] = str(out.get("evidence") or "")
    src = out.get("sources") or []
    out["sources"] = [str(s) for s in (src if isinstance(src, list) else [src])]
    for key in ("discrepancy",):
        out[key] = str(out.get(key) or "")
    mc = out.get("missing_competitors") or []
    out["missing_competitors"] = [str(m) for m in (mc if isinstance(mc, list) else [mc])]
    return out


def verify_claim(claim, company, deck_drugs):
    if claim.get("claim_type") not in CHECKABLE:
        return {"claim_id": claim["id"], "label": "not_checked", "confidence": "", "evidence":
                f"Claim type '{claim.get('claim_type')}' is not checked by this agent.", "sources": [],
                "tool_calls": []}
    user = (f"Company: {company}\nDrugs/programmes in this deck, and other names they go by: {', '.join(deck_drugs) or 'unknown'}\n\n"
            f"Claim to check (from slide {claim['slide']}):\n{json.dumps(claim, indent=2)}")
    fetched = prefetch(claim, company, deck_drugs)
    tool_log = [{"tool": n, "input": a, **({"error": True} if isinstance(r, dict) and r.get("error") else {})}
                for n, a, r in fetched]
    if fetched:
        user += "\n\nLookups already run for you:\n" + "\n\n".join(
            f"--- {n} {json.dumps(a)} ---\n{json.dumps(r)[:TOOL_RESULT_CHARS]}" for n, a, r in fetched)
        user += ("\n\nIf these results settle the claim, call record_verdict now. Otherwise you may run up to two "
                 "more lookups (for example a different drug name or search term) first.")
    messages = [{"role": "user", "content": user}]
    tools = TOOL_SPECS + [VERDICT_TOOL]
    for round_ in range(MAX_TOOL_ROUNDS + 1):
        force = round_ == MAX_TOOL_ROUNDS
        resp = llm.call(messages, system=SYSTEM, tools=tools,
                        tool_choice={"type": "tool", "name": "record_verdict"} if force else {"type": "auto"},
                        max_tokens=2000)
        messages.append({"role": "assistant", "content": resp.content})
        uses = [b for b in resp.content if b.type == "tool_use"]
        verdict = next((b for b in uses if b.name == "record_verdict"), None)
        looked_up = any(not t.get("error") for t in tool_log)
        if verdict and not tool_log and not force:
            # No verdict without looking something up first.
            messages.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": verdict.id,
                "content": "Rejected: you must call at least one lookup tool (get_trial, search_trials, "
                           "find_competitors or search_pubmed) before recording a verdict. Do not rely on memory."}]})
            continue
        if verdict:
            out = _clean_verdict(verdict.input)
            if out is None and not force:
                # In claude_code mode a free-choice verdict is not schema-checked: make the model fix it.
                messages.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": verdict.id,
                    "content": f"Rejected: 'label' must be exactly one of {', '.join(LABELS)}; also give "
                               f"'confidence' and 'evidence'. Call record_verdict again."}]})
                continue
            if out is None:
                out = {"label": "unverified", "confidence": "low", "sources": [],
                       "evidence": "[Invalid verdict from the model; recorded as unverified]"}
            if not looked_up and out.get("label") in ("verified", "contradicted"):
                out["evidence"] = "[Downgraded: no source was checked] " + out.get("evidence", "")
                out["label"], out["confidence"] = "unverified", "low"
            out["claim_id"] = claim["id"]
            out["tool_calls"] = tool_log
            return out
        if not uses:  # model answered in text without a verdict: push it to record one
            messages.append({"role": "user", "content": "Please call record_verdict now."})
            continue
        results = []
        for u in uses:
            res = run_tool(u.name, u.input)
            failed = isinstance(res, dict) and bool(res.get("error"))
            tool_log.append({"tool": u.name, "input": u.input, **({"error": True} if failed else {})})
            results.append({"type": "tool_result", "tool_use_id": u.id,
                            "content": json.dumps(res)[:TOOL_RESULT_CHARS]})
        messages.append({"role": "user", "content": results})
    return {"claim_id": claim["id"], "label": "unverified", "confidence": "low",
            "evidence": "Agent did not reach a verdict.", "sources": [], "tool_calls": tool_log}


MAX_VERIFY = int(os.getenv("MAX_VERIFY", "30"))
PER_SLIDE = int(os.getenv("MAX_VERIFY_PER_SLIDE", "3"))


LOW_VALUE = re.compile(r"\bpatient\s+[A-Z]{1,3}-?\d|\bmedian age\b|\bcaucasian\b|\bwhite\b|\bsmok|\bdropout|"
                       r"\bdiscontinu|\btarget lesion\b|\bbaseline characteristic|\bPD-L1 expression was\b|\b\d+-year-old\b",
                       re.I)


def priority(c):
    """Higher = more worth checking. Registry-checkable facts (trial ID, phase, headline enrolment and results)
    first; patient-level and demographic detail, which no public source reports, last."""
    t = c.get("claim_type")
    text = c.get("claim_text", "")
    score = {"trial": 3, "enrolment": 2, "competitor_landscape": 4, "efficacy": 2}.get(t, 0)
    score += 5 * bool(c.get("nct_id")) + 3 * bool(c.get("phase")) + 2 * bool(c.get("drug"))
    score += min(len(c.get("numbers") or []), 2)
    if LOW_VALUE.search(text):
        score -= 8
    return score


def _key(c):
    return (c.get("nct_id") or "", (c.get("phase") or "").lower(), tuple(sorted(c.get("numbers") or [])),
            (c.get("drug") or "").lower() if not c.get("numbers") else "")


def select_claims(claims, k=MAX_VERIFY, per_slide=PER_SLIDE, types=None):
    """Pick the k most checkable claims, skipping duplicates and spreading across slides."""
    allowed = (set(types) & CHECKABLE if types else CHECKABLE) - {"market"}
    cands = [c for c in claims if c.get("claim_type") in allowed]
    cands.sort(key=lambda c: (-priority(c), c["slide"]))
    chosen, seen, per = [], set(), {}
    for c in cands:
        key = _key(c)
        if key in seen and any(key):
            continue
        if per.get(c["slide"], 0) >= per_slide:
            continue
        chosen.append(c)
        seen.add(key)
        per[c["slide"]] = per.get(c["slide"], 0) + 1
        if len(chosen) >= k:
            break
    return {c["id"] for c in chosen}


def _verdict_sig(claim, company, drugs):
    """Changes if the claim, its context, the prompt, the tools or the model change: stale verdicts are never reused."""
    model = llm.MODEL if llm.BACKEND == "api" else llm.CLI_MODEL
    raw = json.dumps([claim, company, drugs, SYSTEM, VERDICT_TOOL, TOOL_SPECS, MAX_TOOL_ROUNDS, prefetch.__doc__,
                      TOOL_RESULT_CHARS, llm.BACKEND, model], sort_keys=True, default=str)
    return hashlib.sha1(raw.encode()).hexdigest()[:12]


def _cacheable(v):
    """Keep only clean verdicts: none where a tool failed or the agent ran out of rounds, so those get retried."""
    return (v.get("label") in LABELS
            and not any(t.get("error") for t in v.get("tool_calls", []))
            and v.get("evidence") != "Agent did not reach a verdict."
            and not str(v.get("evidence", "")).startswith("[Invalid verdict"))


def verify_all(claims, company, workers=int(os.getenv("WORKERS", "3")), aliases=None, check_types=None, cache_dir=None):
    """aliases/check_types come from the website. With cache_dir, each finished verdict is saved at once, so a
    crash (e.g. in the memo step) doesn't re-check every claim on the rerun."""
    drugs = sorted({c.get("drug") for c in claims if c.get("drug")} | set(aliases or []))
    chosen = select_claims(claims, types=check_types)
    print(f"  checking {len(chosen)} of {len(claims)} claims (MAX_VERIFY={MAX_VERIFY})")
    cache_dir = Path(cache_dir) if cache_dir else None
    reused = [0]

    def checked(c):
        f = cache_dir / f"claim_{c['id']:03d}.json" if cache_dir else None
        sig = _verdict_sig(c, company, drugs) if f else ""
        if f and f.exists():
            try:
                saved = json.loads(f.read_text())
                if saved.get("sig") == sig:
                    reused[0] += 1
                    return saved["verdict"]
            except (json.JSONDecodeError, KeyError):
                pass
        v = verify_claim(c, company, drugs)
        if f and _cacheable(v):
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps({"sig": sig, "verdict": v}))
            tmp.replace(f)
        return v

    def one(c):
        if c["id"] in chosen:
            return checked(c)
        if c.get("claim_type") == "market" and (not check_types or "market" in check_types):
            return {"claim_id": c["id"], "label": "unverified", "confidence": "low", "sources": [], "tool_calls": [],
                    "evidence": "Market sizes cannot be checked against the trial registry or PubMed."}
        return {"claim_id": c["id"], "label": "not_checked", "confidence": "", "sources": [], "tool_calls": [],
                "evidence": "Not among the highest-priority claims selected for checking."}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        verdicts = list(ex.map(one, claims))
    if reused[0]:
        print(f"  reused {reused[0]} saved verdicts")
    return verdicts
