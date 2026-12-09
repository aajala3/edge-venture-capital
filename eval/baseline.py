"""No-tools baseline: the same slide images, one prompt, no verification tools.

Usage: python -m eval.baseline data/decks/altered      (or a single PDF; also run on data/decks/original)
Output: outputs/baseline/<deck_stem>/flags.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import llm  # noqa: E402
from src.slide_reader import render_pdf, image_block  # noqa: E402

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


def run(pdf):
    pdf = Path(pdf)
    out = ROOT / "outputs" / "baseline" / pdf.stem
    out.mkdir(parents=True, exist_ok=True)
    llm.reset_usage()
    t0 = time.time()
    imgs = render_pdf(pdf, ROOT / "outputs" / "baseline_slides" / pdf.stem, dpi=100)
    flags = []
    for start in range(0, len(imgs), CHUNK):
        content = []
        for i, p in enumerate(imgs[start:start + CHUNK], start=start + 1):
            content += [{"type": "text", "text": f"Slide {i}:"}, image_block(p)]
        content.append({"type": "text", "text": PROMPT})
        res = llm.structured([{"role": "user", "content": content}], "record_flags", SCHEMA,
                             "Record your flags.", max_tokens=4000)
        flags += res.get("flags", [])
    (out / "flags.json").write_text(json.dumps({"deck": pdf.name, "flags": flags,
                                                "minutes": round((time.time() - t0) / 60, 2),
                                                "usage": llm.usage_summary()}, indent=2))
    print(f"[baseline {pdf.name}] {len(flags)} flags")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    p = Path(ap.parse_args().path)
    for pdf in (sorted(p.glob("*.pdf")) if p.is_dir() else [p]):
        try:
            run(pdf)
        except Exception as e:
            print(f"[baseline {pdf.name}] FAILED: {e}")
