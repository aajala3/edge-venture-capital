"""Make altered copies of decks with planted errors, and write data/ground_truth.csv.

1. Fill in data/error_plan.csv: one row per planted error
     deck,slide,error_type,original_value,planted_value,notes
     09_compass.pdf,7,wrong_phase,Phase 1b,Phase 2,
     09_compass.pdf,12,fake_nct,NCT04495153,NCT04495135,digits swapped
     09_compass.pdf,15,omitted_competitor,Merck,,remove Merck from landscape
   error_type: wrong_phase | fake_nct | inflated_number | omitted_competitor | market_size
   original_value must be text that appears on the slide EXACTLY (case-sensitive) — copy it from the PDF.
   planted_value empty = delete the text (use for omitted competitors).
2. python eval/alter_deck.py
   -> data/decks/altered/<stem>_ALTERED.pdf  and  data/ground_truth.csv
Rows whose text cannot be found (e.g. it is inside an image) are marked FAILED: edit those by hand
(Acrobat / Preview / Keynote) or pick a different claim, then set status=manual in ground_truth.csv.
"""
import csv
from collections import defaultdict
from pathlib import Path

import pymupdf as fitz

ROOT = Path(__file__).resolve().parent.parent
ORIG = ROOT / "data" / "decks" / "original"
ALT = ROOT / "data" / "decks" / "altered"
PLAN = ROOT / "data" / "error_plan.csv"
GT = ROOT / "data" / "ground_truth.csv"


def span_style(page, rect):
    """Font size and colour of the text under rect (fallback: 12pt black)."""
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for s in l["spans"]:
                if fitz.Rect(s["bbox"]).intersects(rect):
                    c = s["color"]
                    return (s["size"], ((c >> 16) / 255, ((c >> 8) & 255) / 255, (c & 255) / 255),
                            s.get("flags", 0), s["origin"][1])
    return 12, (0, 0, 0), 0, rect.y1


def background(page, rect):
    """Sample the background colour just left of the text so the patch blends in."""
    probe = fitz.Rect(rect.x0 - 3, rect.y0, rect.x0 - 1, rect.y1) & page.rect
    if probe.is_empty:
        probe = rect
    pix = page.get_pixmap(clip=probe, dpi=72)
    r, g, b = pix.pixel(0, pix.height // 2)[:3]
    return (r / 255, g / 255, b / 255)


def apply_row(page, original, planted):
    rects = page.search_for(original)
    if not rects:
        return 0
    styles = [(r, *span_style(page, r), background(page, r)) for r in rects]
    for r, *_ , bg in styles:
        # shrink horizontally so neighbouring letters are not caught by the redaction
        inner = fitz.Rect(r.x0 + 1.5, r.y0, r.x1 - 1.5, r.y1)
        page.add_redact_annot(inner, fill=False)  # remove the glyphs only; background stays intact
    page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_NONE)
    if planted:
        for r, size, color, flags, baseline, bg in styles:
            font = "hebo" if flags & 16 else "helv"  # bold if original was bold
            # shrink the font if the new text is wider than the gap, so it doesn't overlap the next word
            w = fitz.get_text_length(planted, fontname=font, fontsize=size)
            fs = size * min(1.0, 0.95 * r.width / w) if w else size
            page.insert_text((r.x0, baseline), planted, fontsize=fs, fontname=font, color=color)
    return len(rects)


def main():
    ALT.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(PLAN.open()))
    by_deck = defaultdict(list)
    for r in rows:
        by_deck[r["deck"]].append(r)
    out_rows = []
    for deck, errs in by_deck.items():
        doc = fitz.open(ORIG / deck)
        for r in errs:
            page = doc[int(r["slide"]) - 1]
            n = apply_row(page, r["original_value"], r["planted_value"])
            status = "ok" if n else "FAILED"
            print(f"{deck} slide {r['slide']} {r['error_type']}: {status} ({n} replacements)")
            out_rows.append({"altered_deck": Path(deck).stem + "_ALTERED", "original_deck": Path(deck).stem,
                             "slide": r["slide"], "error_type": r["error_type"],
                             "original_value": r["original_value"], "planted_value": r["planted_value"],
                             "status": status, "notes": r.get("notes", "")})
        # No visible "altered" label: models under test must not be told the deck contains errors.
        doc.save(ALT / f"{Path(deck).stem}_ALTERED.pdf", garbage=3, deflate=True)
    with GT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    failed = sum(r["status"] == "FAILED" for r in out_rows)
    print(f"\n{len(out_rows)} errors planted in {len(by_deck)} decks; {failed} FAILED -> fix by hand. Wrote {GT}")


if __name__ == "__main__":
    main()
