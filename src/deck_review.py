"""Step 2b: whole-deck consistency review.

Claude reads the slides together (20 per request, no lookup tools) and flags concerns. This catches what claim-by-claim
registry checks cannot see: numbers that disagree across slides, arithmetic that does not add up, a slide title that
contradicts its own body, implausible IP or market claims. The registry/PubMed verifier catches the opposite kind of
error (fabricated trial IDs, wrong phase, inflated enrolment), so the two are complementary.

The prompt and schema are the same as the no-tools baseline (eval/baseline.py), so saved baseline flags for a deck
are reused instead of paying for the same review twice.

Set DECK_REVIEW=0 to switch this step off.
"""
import json
import os
import shutil
from pathlib import Path

from . import llm
from .slide_reader import render_pdf, image_block

ROOT = Path(__file__).resolve().parent.parent
CHUNK = 20  # slides per request

SCHEMA = {
    "type": "object",
    "properties": {"flags": {"type": "array", "items": {"type": "object", "properties": {
        "slide": {"type": "integer"},
        "claim_text": {"type": "string"},
        "concern": {"type": "string"},
        "severity": {"type": "string", "enum": ["high", "medium", "low"]}},
        "required": ["slide", "claim_text", "concern"]}}},
    "required": ["flags"],
}
PROMPT = ("You are an analyst at a life-sciences VC fund. Review this pitch deck and flag concerns, "
          "especially any claims that may be false or misleading. Give the slide number for each flag.")


def enabled():
    return os.getenv("DECK_REVIEW", "1").strip().lower() not in ("0", "false", "no", "off")


def review_deck(pdf, out):
    """Return the list of flags for this deck, saved in <out>/deck_flags.json.
    Reuses, in order: a saved deck_flags.json, then a no-tools baseline run for the same deck."""
    pdf, out = Path(pdf), Path(out)
    saved = out / "deck_flags.json"
    if saved.exists():
        return json.loads(saved.read_text())["flags"]
    baseline = ROOT / "outputs" / "baseline" / pdf.stem / "flags.json"
    if baseline.exists():
        out.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(baseline, saved)
        flags = json.loads(saved.read_text())["flags"]
        print(f"[{pdf.name}] reusing {len(flags)} whole-deck review flags from the baseline run")
        return flags
    imgs = render_pdf(pdf, out / "review_slides", dpi=100)
    flags = []
    for start in range(0, len(imgs), CHUNK):
        content = []
        for i, p in enumerate(imgs[start:start + CHUNK], start=start + 1):
            content += [{"type": "text", "text": f"Slide {i}:"}, image_block(p)]
        content.append({"type": "text", "text": PROMPT})
        res = llm.structured([{"role": "user", "content": content}], "record_flags", SCHEMA,
                             "Record your flags.", max_tokens=4000)
        flags += res.get("flags", [])
    out.mkdir(parents=True, exist_ok=True)
    saved.write_text(json.dumps({"deck": pdf.name, "flags": flags}, indent=2))
    return flags
