"""Step 1: PDF -> slide images -> structured claims (one vision call per slide)."""
import base64
import hashlib
import os
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pymupdf as fitz  # PyMuPDF

from . import llm

CLAIM_TYPES = ["trial", "efficacy", "enrolment", "competitor_landscape", "patent",
               "market", "regulatory", "financial", "company", "other"]

CLAIM_SCHEMA = {
    "type": "object",
    "properties": {
        "slide_title": {"type": "string"},
        "company_name": {"type": "string", "description": "Company name if shown on this slide, else empty"},
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim_text": {"type": "string", "description": "The claim, restated in one sentence with all numbers exactly as shown"},
                    "claim_type": {"type": "string", "enum": CLAIM_TYPES},
                    "drug": {"type": "string", "description": "Drug or programme name, else empty"},
                    "target": {"type": "string", "description": "Molecular target (e.g. B7-H4), else empty"},
                    "indication": {"type": "string", "description": "Disease, else empty"},
                    "phase": {"type": "string", "description": "e.g. Preclinical, Phase 1, Phase 1b, Phase 2a, Phase 3; else empty"},
                    "nct_id": {"type": "string", "description": "NCT number exactly as shown, else empty"},
                    "numbers": {"type": "array", "items": {"type": "string"},
                                "description": "Every figure in the claim with its unit, e.g. 'n=46', 'ORR 32%', '$52B'"},
                    "competitors_named": {"type": "array", "items": {"type": "string"},
                                          "description": "For competitor_landscape claims: every company or drug listed"},
                    "source_on_slide": {"type": "string", "description": "Footnote or citation given on the slide, else empty"},
                    "from_chart": {"type": "boolean", "description": "True if the claim was read from a chart or figure rather than text"},
                },
                "required": ["claim_text", "claim_type"],
            },
        },
    },
    "required": ["claims"],
}

SYSTEM = """You extract factual claims from one slide of a biotech pitch deck for a VC analyst who will check them.
Rules:
- Extract only the MOST MATERIAL checkable claims on the slide, at most 5: trial phase/status/IDs, patient numbers, headline efficacy or safety results, competitor lists, market size, regulatory designations, cash/runway.
- Merge related figures from the same trial into ONE claim (e.g. "Phase 2b NCT01234567 in pancreatic cancer, n=46, mOS 31.4 vs 12.5 months").
- Skip minor sub-group results, axis labels, individual patient data and statistics that repeat a headline figure.
- Read numbers from charts, tables and figure labels too, and set from_chart=true for these.
- Copy numbers, NCT IDs and phases EXACTLY as shown. Never correct or round them, even if they look wrong.
- A competitive-landscape slide is ONE claim of type competitor_landscape listing every competitor in competitors_named.
- Skip boilerplate (forward-looking statements, disclaimers), slogans, and purely aspirational statements.
- If the slide has no checkable claims, return an empty list."""


def render_pdf(pdf_path, out_dir, dpi=150):
    """Render each page to PNG. Returns list of image paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(pdf_path)
    paths = []
    for i, page in enumerate(doc, start=1):
        p = out_dir / f"slide_{i:03d}.png"
        if not p.exists():
            page.get_pixmap(dpi=dpi).save(p)
        paths.append(p)
    return paths


def image_block(path):
    data = base64.standard_b64encode(Path(path).read_bytes()).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}


def _signature():
    """Changes whenever the prompt, schema or model changes, so stale per-slide results are never reused."""
    raw = SYSTEM + json.dumps(CLAIM_SCHEMA, sort_keys=True) + f"{llm.BACKEND}|{llm.extract_model() or (llm.MODEL if llm.BACKEND == 'api' else llm.CLI_MODEL)}"
    return hashlib.sha1(raw.encode()).hexdigest()[:12]


def read_slide(slide_no, img_path, cache_dir=None, sig=""):
    """Read one slide. With cache_dir, each finished slide is saved at once, so a crash or a failed call
    on slide 58 doesn't lose (or re-pay for) slides 1-57."""
    cache_file = Path(cache_dir) / f"slide_{slide_no:03d}.json" if cache_dir else None
    if cache_file and cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text())
            if cached.get("sig") == sig:
                return cached["result"]
        except (json.JSONDecodeError, KeyError):
            pass  # corrupt or old file: just read the slide again
    messages = [{"role": "user", "content": [
        image_block(img_path),
        {"type": "text", "text": f"This is slide {slide_no}. Extract its checkable claims."},
    ]}]
    out = llm.structured(messages, "record_claims", CLAIM_SCHEMA,
                         "Record the claims found on this slide.", system=SYSTEM,
                         model=llm.extract_model())  # cheaper model for reading slides (None = main model)
    for c in out.get("claims", []):
        c["slide"] = slide_no
    out["slide"] = slide_no
    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_suffix(".tmp")
        tmp.write_text(json.dumps({"sig": sig, "result": out}))
        tmp.replace(cache_file)  # atomic: a crash can't leave a half-written file
    return out


def read_deck(pdf_path, out_dir, workers=int(os.getenv("WORKERS", "3")), reread=False):
    """Returns (company_name, flat list of claims with ids). Saves claims.json.
    Per-slide results are cached in out_dir/slide_cache/; reread=True discards them."""
    out_dir = Path(out_dir)
    cache_dir = out_dir / "slide_cache"
    if reread and cache_dir.exists():
        shutil.rmtree(cache_dir)
    images = render_pdf(pdf_path, out_dir / "slides")
    sig = _signature()
    def _fresh(i):
        try:
            return json.loads((cache_dir / f"slide_{i:03d}.json").read_text()).get("sig") == sig
        except (OSError, json.JSONDecodeError):
            return False
    cached = sum(_fresh(i) for i in range(1, len(images) + 1))
    if cached:
        print(f"  {cached}/{len(images)} slides already read (cached); reading the rest")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        slides = list(ex.map(lambda a: read_slide(a[0], a[1], cache_dir, sig), enumerate(images, start=1)))
    claims, names = [], []
    for s in sorted(slides, key=lambda s: s["slide"]):
        if s.get("company_name"):
            names.append(s["company_name"])
        claims.extend(s.get("claims", []))
    for i, c in enumerate(claims, start=1):
        c["id"] = i
    company = max(set(names), key=names.count) if names else Path(pdf_path).stem
    (out_dir / "claims.json").write_text(json.dumps({"company": company, "n_slides": len(images),
                                                     "claims": claims}, indent=2))
    return company, claims
