"""Run the full pipeline: deck PDF -> claims -> verdicts -> memo.

Usage:
  python -m src.agent data/decks/original/09_compass.pdf            # one deck, run 1
  python -m src.agent data/decks/original --run 2                    # every PDF in a folder, run 2
  python -m src.agent data/decks/altered --skip-existing             # resume after a crash
Saved work is reused automatically after a crash: claims.json (or the per-slide cache) skips slide reading,
and verdict_cache/ skips claims already checked. --reread clears both for a fully fresh run.
Outputs go to outputs/run<N>/<deck_stem>/: claims.json, verdicts.json, memo.md, <deck>_screening_memo.pdf, summary.json
"""
import argparse
import json
import time
from pathlib import Path

import shutil

from . import deck_review, llm, report_pdf
from .slide_reader import read_deck
from .verifier import verify_all
from .memo_writer import write_memo

ROOT = Path(__file__).resolve().parent.parent


def run_deck(pdf, run=1, skip_existing=False, reread=False, out=None, meta=None, rememo=False):
    """meta (optional, from the website): company, deck_date, round, notes, analyst, thesis, aliases, check_types."""
    pdf = Path(pdf)
    meta = meta or {}
    out = Path(out) if out else ROOT / "outputs" / f"run{run}" / pdf.stem
    if rememo:
        if not (out / "claims.json").exists() or not (out / "verdicts.json").exists():
            raise SystemExit(f"--rememo needs a finished run in {out}")
    elif skip_existing and (out / "summary.json").exists():
        print(f"skip {pdf.name}")
        return
    out.mkdir(parents=True, exist_ok=True)
    llm.reset_usage()
    t0 = time.time()
    saved = out / "claims.json"
    if saved.exists() and not reread:
        data = json.loads(saved.read_text())
        company, claims = data["company"], data["claims"]
        print(f"[{pdf.name}] reusing {len(claims)} saved claims (use --reread to read the slides again)")
    else:
        print(f"[{pdf.name}] reading slides...")
        company, claims = read_deck(pdf, out, reread=reread)
    if meta.get("company"):
        company = meta["company"]
    if rememo:
        verdicts = json.loads((out / "verdicts.json").read_text())
        print(f"[{pdf.name}] reusing {len(verdicts)} saved verdicts (--rememo)")
    else:
        print(f"[{pdf.name}] {len(claims)} claims from {company}; verifying...")
        vcache = out / "verdict_cache"
        if reread and vcache.exists():
            shutil.rmtree(vcache)  # --reread = a fully fresh run: re-read slides AND re-check claims
        verdicts = verify_all(claims, company, aliases=meta.get("aliases"), check_types=meta.get("check_types"),
                              cache_dir=vcache)
        (out / "verdicts.json").write_text(json.dumps(verdicts, indent=2))
    deck_flags = []
    if deck_review.enabled():
        print(f"[{pdf.name}] whole-deck consistency review...")
        try:  # a review problem must never cost the run
            deck_flags = deck_review.review_deck(pdf, out)
        except Exception as e:
            print(f"[{pdf.name}] WARNING: whole-deck review skipped ({type(e).__name__}: {e})")
    print(f"[{pdf.name}] writing memo...")
    shown = [c for c, v in zip(claims, verdicts) if v["label"] != "not_checked"]
    memo = write_memo(company, pdf.name.replace("_ALTERED", ""), shown, [v for v in verdicts if v["label"] != "not_checked"], meta=meta,
                      deck_flags=deck_flags)
    (out / "memo.md").write_text(memo["memo_markdown"])
    try:  # a PDF problem must never cost the run: memo.md is already saved
        report_pdf.build_for_folder(out)
    except Exception as e:
        print(f"[{pdf.name}] WARNING: screening memo PDF not written ({type(e).__name__}: {e}); "
              f"retry with: python -m src.report_pdf {out}")
    labels = [v["label"] for v in verdicts]
    summary = {
        "deck": pdf.name, "company": company, "run": run,
        "n_claims": len(claims),
        "label_counts": {l: labels.count(l) for l in sorted(set(labels))},
        "n_deck_flags": len(deck_flags),
        "thesis_fit": memo["thesis_fit"], "recommendation": memo["recommendation"],
        "top_red_flags": memo.get("top_red_flags", []),
        "minutes": round((time.time() - t0) / 60, 2),
        "usage": llm.usage_summary(),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[{pdf.name}] done in {summary['minutes']} min: {summary['label_counts']}, "
          f"fit {summary['thesis_fit']}, cost ${summary['usage']['cost_usd']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="A PDF or a folder of PDFs")
    ap.add_argument("--run", type=int, default=1)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--reread", action="store_true", help="fresh run: re-read slides and re-check claims, ignoring saved work")
    ap.add_argument("--rememo", action="store_true",
                    help="reuse saved claims and verdicts; only run the whole-deck review (or reuse it) and rewrite the memo")
    ap.add_argument("--out", help="output folder (single deck only; used by the website)")
    ap.add_argument("--meta", help="JSON file with deck details from the website")
    a = ap.parse_args()
    p = Path(a.path)
    pdfs = sorted(p.glob("*.pdf")) if p.is_dir() else [p]
    meta = json.loads(Path(a.meta).read_text()) if a.meta else {}
    if a.out and len(pdfs) != 1:
        raise SystemExit("--out works with a single deck only")
    for pdf in pdfs:
        try:
            run_deck(pdf, a.run, a.skip_existing, a.reread, out=a.out, meta=meta, rememo=a.rememo)
        except Exception as e:  # keep going on the batch
            print(f"[{pdf.name}] FAILED: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
