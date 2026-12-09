"""Print the checkable lines of each slide (trial IDs, phases, patient numbers, percentages, patents,
competitors, market sizes) exactly as they appear in the PDF, so planted errors can copy them precisely.

Usage: python eval/dump_claims.py data/decks/original/09_candel.pdf data/decks/original/11_Pyxis_Oncology.pdf ...
Writes eval/deck_claims_dump.txt
"""
import re
import sys
from pathlib import Path

import pymupdf as fitz

KEY = re.compile(
    r"NCT\d{6,}|\bphase\b|\bn\s*=\s*\d|\bN=\d|\d+(\.\d+)?\s*%|\bpatent|\bIP\b|exclusiv|\bORR\b|\bmOS\b|\bmPFS\b|"
    r"\bPFS\b|\bOS\b|\bDCR\b|\bHR\b|hazard|\bp\s*[=<]\s*0|response rate|complete response|\$\s?\d|billion|million|"
    r"competit|landscape|first-in-class|best-in-class|only\b|approved|FDA|orphan|fast track|breakthrough|"
    r"patients|enrol|randomi", re.I)
LANDSCAPE = re.compile(r"competit|landscape", re.I)


def main(paths):
    out = []
    for path in paths:
        doc = fitz.open(path)
        out.append(f"\n################ {Path(path).name}  ({len(doc)} slides) ################")
        for i, page in enumerate(doc, start=1):
            text = page.get_text()
            lines = [l.strip() for l in text.splitlines() if l.strip()]
            if not lines:
                continue
            if LANDSCAPE.search(text):
                keep = lines  # keep the whole competitor slide, so a competitor can be removed
            else:
                keep = [l for l in lines if KEY.search(l)]
            if keep:
                out.append(f"\n--- slide {i} ---")
                out.extend(keep[:40])
    dest = Path("eval/deck_claims_dump.txt")
    dest.write_text("\n".join(out))
    print(f"wrote {dest} ({sum(1 for l in out if '--- slide' in l)} slides with checkable lines)")


if __name__ == "__main__":
    main(sys.argv[1:])
