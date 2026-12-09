"""Step 3: combine claims + verdicts + fund thesis into a screening memo (markdown) and a structured summary."""
import json
from datetime import date
from pathlib import Path

from . import llm

ROOT = Path(__file__).resolve().parent.parent
THESIS = (ROOT / "context" / "fund_thesis.md").read_text()
TEMPLATE = (ROOT / "context" / "memo_template.md").read_text()
VERSION = "v10"

SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {
        "memo_markdown": {"type": "string", "description": "The full memo, following the template exactly"},
        "thesis_fit": {"type": "integer", "minimum": 1, "maximum": 5},
        "recommendation": {"type": "string", "enum": ["Take to partner meeting", "Request more information", "Pass"]},
        "top_red_flags": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["memo_markdown", "thesis_fit", "recommendation"],
}

def system_prompt(thesis=THESIS):
    return f"""You write first-pass screening memos for a VC analyst at the fund described below.
Follow the memo template exactly. Use ONLY the claim labels you are given — do not re-judge claims or add facts.
List every contradicted claim under Red flags, with the questions it raises for the founders.
You may also be given flags from a whole-deck consistency review (an analyst reading the slides together, with no
external lookups). Put the CONCRETE ones under Red flags, after the contradicted claims, each marked "[Deck consistency]"
and citing the slide(s): two figures in the deck that disagree, arithmetic that does not add up, a slide title that
contradicts its body, an IP, market or financial claim that is internally implausible. Do not present them as verified
facts. Skip generic opinions (e.g. "small team", "immature data") unless they change the recommendation; turn the
important ones into questions for the founders. Do not change any claim label because of these flags.
Apply the thesis scoring table honestly. Score 1 only for the thesis red lines about the COMPANY (e.g. devices or
diagnostics-only, a single preclinical asset with no human evidence). A contradicted claim does not by itself make
the score 1: lower the score by one point and recommend that the discrepancy be resolved before a partner meeting.
Be concise: the whole memo should fit on two pages.

=== FUND THESIS ===
{thesis}

=== MEMO TEMPLATE ===
{TEMPLATE}"""


def write_memo(company, deck_file, claims, verdicts, meta=None, deck_flags=None):
    meta = meta or {}
    deck_file = deck_file.replace("_ALTERED", "")  # never tell the model this copy has planted errors
    by_id = {v["claim_id"]: v for v in verdicts}
    rows = []
    for c in claims:
        v = by_id.get(c["id"], {})
        rows.append({"id": c["id"], "slide": c["slide"], "type": c.get("claim_type"), "claim": c["claim_text"],
                     "label": v.get("label"), "discrepancy": v.get("discrepancy", ""),
                     "evidence": v.get("evidence", ""), "sources": v.get("sources", []),
                     "missing_competitors": v.get("missing_competitors", [])})
    extra = "".join(f"{label}: {meta[k]}\n" for k, label in (("deck_date", "Deck date"), ("round", "Round"),
                    ("analyst", "Analyst"), ("notes", "Analyst notes")) if meta.get(k))
    user = (f"Company: {company}\nDeck file: {deck_file}\nDate: {date.today().isoformat()}\nAgent version: {VERSION}\n{extra}\n"
            f"Checked claims (JSON):\n{json.dumps(rows, indent=1)}")
    if deck_flags:
        slim = [{"slide": f.get("slide"), "claim": f.get("claim_text", ""), "concern": f.get("concern", ""),
                 "severity": f.get("severity", "")} for f in deck_flags]
        user += f"\n\nWhole-deck consistency review flags (JSON, not verified against external sources):\n{json.dumps(slim, indent=1)}"
    out = llm.structured([{"role": "user", "content": user}], "write_memo", SUMMARY_SCHEMA,
                         "Return the memo and its structured summary.", system=system_prompt(meta.get("thesis") or THESIS), max_tokens=8000)
    return out
