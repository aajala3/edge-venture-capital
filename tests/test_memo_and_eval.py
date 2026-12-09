"""Step 3 (memo writer) and the evaluation tooling: planting errors, the no-tools baseline, and scoring."""
import csv
import json

import pymupdf
import pytest

from src import llm, memo_writer
from eval import alter_deck, baseline, score


# ---------- memo writer ----------

def test_memo_hides_altered_name_and_passes_labels(monkeypatch):
    seen = {}

    def fake(messages, name, schema, desc, system=None, max_tokens=4096, model=None):
        seen.update(prompt=messages[0]["content"], system=system, model=model, name=name)
        return {"memo_markdown": "# memo", "thesis_fit": 2, "recommendation": "Pass"}
    monkeypatch.setattr(llm, "structured", fake)
    claims = [{"id": 1, "slide": 3, "claim_type": "trial", "claim_text": "Phase 3 NCT1"}]
    verdicts = [{"claim_id": 1, "label": "contradicted", "discrepancy": "deck Phase 3; registry PHASE2",
                 "evidence": "e", "sources": ["u"]}]
    out = memo_writer.write_memo("Acme", "09_compass_ALTERED.pdf", claims, verdicts)
    assert out["thesis_fit"] == 2
    assert "_ALTERED" not in seen["prompt"] and "09_compass.pdf" in seen["prompt"]
    assert '"label": "contradicted"' in seen["prompt"] and "registry PHASE2" in seen["prompt"]
    assert "FUND THESIS" in seen["system"] and "MEMO TEMPLATE" in seen["system"]
    assert seen["model"] is None, "the memo must use the main model, not the cheap extraction model"


# ---------- alter_deck ----------

@pytest.fixture
def altered(tmp_path, make_pdf, monkeypatch):
    for name, val in {"ORIG": tmp_path / "orig", "ALT": tmp_path / "alt",
                      "PLAN": tmp_path / "plan.csv", "GT": tmp_path / "gt.csv"}.items():
        monkeypatch.setattr(alter_deck, name, val)
    make_pdf(tmp_path / "orig" / "09_x.pdf", ["Lead asset in Phase 1b trial", "Competitors: Merck, Pfizer", "end"])
    (tmp_path / "plan.csv").write_text(
        "deck,slide,error_type,original_value,planted_value,notes\n"
        "09_x.pdf,1,wrong_phase,Phase 1b,Phase 2,\n"
        "09_x.pdf,2,omitted_competitor,Merck,,\n"
        "09_x.pdf,3,inflated_number,n=46,n=64,text not on slide\n")
    alter_deck.main()
    doc = pymupdf.open(tmp_path / "alt" / "09_x_ALTERED.pdf")
    gt = list(csv.DictReader((tmp_path / "gt.csv").open()))
    return doc, gt


def test_alter_deck_plants_errors(altered):
    doc, _ = altered
    assert "Phase 2" in doc[0].get_text() and "Phase 1b" not in doc[0].get_text()
    assert "Merck" not in doc[1].get_text() and "Pfizer" in doc[1].get_text()


def test_altered_deck_gives_no_hint_of_errors(altered):
    """Regression: an on-slide 'contains deliberate errors' note was visible to the agent and the baseline.
    The PDF metadata must not say so either: some models (e.g. a teammate's text-based screener) read it."""
    doc, _ = altered
    text = " ".join(p.get_text() for p in doc).upper()
    assert "ALTERED" not in text and "DELIBERATE" not in text
    meta = " ".join(str(v) for v in (doc.metadata or {}).values()).upper()
    assert "DELIBERATE" not in meta


def test_ground_truth_logs_each_error_and_failures(altered):
    _, gt = altered
    assert [(r["altered_deck"], r["error_type"], r["status"]) for r in gt] == [
        ("09_x_ALTERED", "wrong_phase", "ok"), ("09_x_ALTERED", "omitted_competitor", "ok"),
        ("09_x_ALTERED", "inflated_number", "FAILED")]


# ---------- baseline ----------

def test_baseline_chunks_slides_and_uses_main_model(tmp_path, make_pdf, monkeypatch, fake_claude):
    monkeypatch.setattr(baseline, "ROOT", tmp_path)
    pdf = make_pdf(tmp_path / "d_ALTERED.pdf", [f"slide {i}" for i in range(1, 26)])
    fake_claude.responder = lambda k, p, m: {"flags": [{"slide": 1, "claim_text": "x", "concern": "y"}]}
    baseline.run(pdf)
    assert fake_claude.kinds() == ["flags", "flags"]                 # 25 slides -> chunks of 20 + 5
    assert fake_claude.models_by_kind() == {"flags": {"sonnet"}}
    assert fake_claude.calls[0]["prompt"].count("[Image:") == 20
    assert "_ALTERED" not in fake_claude.calls[0]["prompt"]
    out = json.loads((tmp_path / "outputs" / "baseline" / "d_ALTERED" / "flags.json").read_text())
    assert len(out["flags"]) == 2


# ---------- score ----------

def write_json(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj))


def deck_output(out, run, stem, claims, labels, extra=None):
    d = out / f"run{run}" / stem
    write_json(d / "claims.json", {"company": "X", "claims": claims})
    write_json(d / "verdicts.json", [{"claim_id": cl["id"], "label": lab, **((extra or {}).get(cl["id"], {}))}
                                     for cl, lab in zip(claims, labels)])
    write_json(d / "summary.json", {"thesis_fit": 3, "minutes": 2.0, "usage": {"cost_usd": 0.5}})


@pytest.fixture
def scored(tmp_path, monkeypatch):
    monkeypatch.setattr(score, "ROOT", tmp_path)
    monkeypatch.setattr(score, "OUT", tmp_path / "outputs")
    monkeypatch.setattr(score, "REV", tmp_path / "eval" / "review")
    monkeypatch.setattr(score, "GT", tmp_path / "gt.csv")
    (tmp_path / "gt.csv").write_text(
        "altered_deck,original_deck,slide,error_type,original_value,planted_value,status,notes\n"
        "X_ALTERED,X,3,wrong_phase,Phase 1b,Phase 2,ok,\n"
        "X_ALTERED,X,4,fake_nct,NCT04495153,NCT04495135,ok,\n"
        "X_ALTERED,X,5,omitted_competitor,Merck,,ok,\n"
        "X_ALTERED,X,6,inflated_number,n=46,n=64,ok,\n"
        "X_ALTERED,X,7,market_size,$5B,$50B,FAILED,\n")
    out = tmp_path / "outputs"
    alt_claims = [{"id": 1, "slide": 3, "claim_text": "Lead asset in Phase 2", "claim_type": "trial"},
                  {"id": 2, "slide": 4, "claim_text": "Trial NCT04495135", "nct_id": "NCT04495135", "claim_type": "trial"},
                  {"id": 3, "slide": 5, "claim_text": "Landscape: Pfizer", "claim_type": "competitor_landscape"}]
    deck_output(out, 1, "X_ALTERED", alt_claims, ["contradicted", "unverified", "contradicted"],
                {3: {"missing_competitors": ["Merck & Co"]}})
    orig_claims = [{"id": i, "slide": i, "claim_text": f"claim {i}", "claim_type": "trial"} for i in range(1, 5)]
    deck_output(out, 1, "X", orig_claims, ["verified", "verified", "unverified", "contradicted"])
    return tmp_path


def test_recall_strict_and_lenient(scored):
    r = score.recall(1)
    assert r["n"] == 4, "FAILED plantings are excluded"
    assert r["strict"] == 2          # wrong phase + omitted competitor
    assert r["lenient"] == 3         # + the unverified fake NCT; the unextracted number stays a miss
    assert r["by_type"]["fake_nct"] == [0, 1]


def test_human_review_overrides_auto_match(scored):
    score.recall(1)
    path = scored / "eval" / "review" / "recall_run1.csv"
    rows = list(csv.DictReader(path.open()))
    for r in rows:
        if r["error_type"] == "fake_nct":
            r["human"] = "1"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    assert score.recall(1)["strict"] == 3
    assert score.recall(1)["strict"] == 3, "human overrides must survive a re-run"


def test_false_flags_count_only_original_decks(scored):
    ff = score.false_flags(1)
    assert ff["checked"] == 4 and ff["contradicted"] == 1 and ff["false_flags"] == 1


def test_baseline_recall(scored):
    write_json(scored / "outputs" / "baseline" / "X_ALTERED" / "flags.json",
               {"flags": [{"slide": 3, "claim_text": "Phase 2 trial", "concern": "phase looks advanced"}]})
    assert score.baseline_recall() == {"n": 4, "caught": 1}


def test_consistency_between_runs(scored):
    out = scored / "outputs"
    claims = json.loads((out / "run1" / "X" / "claims.json").read_text())["claims"]
    deck_output(out, 2, "X", claims, ["verified", "verified", "verified", "contradicted"])
    cs = score.consistency()
    assert cs == {"pairs": 4, "agree": 3}


def test_main_writes_results_table(scored, capsys):
    (scored / "eval").mkdir(exist_ok=True)
    (scored / "eval" / "manual_claims.csv").write_text("deck,slide,claim_text\nX,1,claim 1\nX,2,something else\n")
    (scored / "eval" / "human_fit_scores.csv").write_text("deck,rater,score\nX,a,4\nX,b,1\n")
    score.main()
    md = (scored / "eval" / "results.md").read_text()
    assert "Planted-error recall, strict (contradicted) | 2/4 (50%)" in md
    assert "Claim extraction coverage | 1/2 (50%)" in md
    assert "Thesis fit within 1 point of humans | 1/2 (50%)" in md
    assert "$0.5" in md


def test_main_reports_run_2_when_present(scored):
    out = scored / "outputs"
    claims = json.loads((out / "run1" / "X_ALTERED" / "claims.json").read_text())["claims"]
    deck_output(out, 2, "X_ALTERED", claims, ["contradicted", "contradicted", "contradicted"],
                {3: {"missing_competitors": ["Merck"]}})
    score.main()
    assert "Run 2 strict recall: 3/4 (75%)" in (scored / "eval" / "results.md").read_text()


def test_score_without_ground_truth_exits_with_a_clear_message(tmp_path, monkeypatch):
    monkeypatch.setattr(score, "GT", tmp_path / "missing.csv")
    with pytest.raises(SystemExit, match="ground_truth.csv not found"):
        score.main()


# ---------- memo PDF ----------

from src import report_pdf  # noqa: E402

MEMO_MD = """# Screening memo: Acme Bio

**Deck:** 09_acme.pdf · **Screened:** 2026-12-06
**Recommendation:** Pass
**Thesis fit:** 1 / 5

> First-pass screen generated by an AI agent.

## 2. Claim check
| # | Slide | Claim | Label | Evidence and source |
|---|---|---|---|---|
| 1 | 4 | Phase 3 NCT09999999 | contradicted | No such trial [NCT09999999](https://clinicaltrials.gov/study/NCT09999999) |
| 2 | 9 | n=168 | verified | Registry 168 |

## 3. Red flags
1. Fake NCT ID
"""


def test_memo_pdf_has_content_links_and_footer(tmp_path):
    p = report_pdf.write_pdf(MEMO_MD, tmp_path / "memo.pdf", title="09_acme")
    doc = pymupdf.open(p)
    text = " ".join(pg.get_text() for pg in doc)
    for s in ("Screening memo: Acme Bio", "contradicted", "Fake NCT ID", "page 1 of", "analyst must review", "09_acme"):
        assert s in text, s
    assert any(l.get("uri", "").endswith("NCT09999999") for pg in doc for l in pg.get_links())


def test_memo_header_lines_stay_separate():
    html = report_pdf.md_to_html(MEMO_MD)
    assert "<br" in html.split("Recommendation")[0][-40:], "header fields must not merge into one line"
    assert '<span class="contradicted">contradicted</span>' in html


def test_build_for_folder_hides_altered_in_title(tmp_path):
    d = tmp_path / "09_acme_ALTERED"
    d.mkdir()
    (d / "memo.md").write_text(MEMO_MD)
    pdf = report_pdf.build_for_folder(d)
    assert pdf.name == "09_acme_ALTERED_screening_memo.pdf", "file name = deck name + what the document is"
    doc = pymupdf.open(pdf)
    assert "ALTERED" not in " ".join(pg.get_text() for pg in doc) and doc.metadata["title"] == "09_acme"
    assert report_pdf.build_for_folder(tmp_path) is None          # no memo.md -> nothing to build


# ---------- evaluation results PDF ----------

def test_score_writes_results_pdf_with_per_error_table(scored):
    score.main()
    md = (scored / "eval" / "results.md").read_text()
    assert "## Planted errors, one by one (run 1)" in md
    assert "| X | 4 | fake_nct | NCT04495135 | unverified | no |" in md
    assert "| X | 6 | inflated_number | n=64 | not_extracted | no |" in md
    pdf = scored / "eval" / "evaluation_results.pdf"
    doc = pymupdf.open(pdf)
    text = " ".join(pg.get_text() for pg in doc)
    assert "Evaluation results" in text and "Planted errors, one by one" in text
    assert "Pitch-screener evaluation" in text and "page 1 of" in text


def test_results_pdf_failure_does_not_stop_scoring(scored, monkeypatch, capsys):
    monkeypatch.setattr(report_pdf, "write_pdf", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("broken")))
    score.main()
    assert (scored / "eval" / "results.md").exists() and not (scored / "eval" / "evaluation_results.pdf").exists()
    assert "WARNING: evaluation results PDF not written" in capsys.readouterr().out


def test_table_cells_cannot_break_the_markdown_table():
    assert score._cell("a | b\nc") == "a / b c"
    assert len(score._cell("x" * 500)) == 120


def test_report_pdf_cli_builds_results_pdf(tmp_path):
    md = tmp_path / "results.md"
    md.write_text("# Evaluation results\n\n| Metric | Result |\n|---|---|\n| Recall | 2/4 |\n")
    report_pdf.main([str(md)])
    doc = pymupdf.open(tmp_path / "evaluation_results.pdf")
    assert doc.metadata["title"] == "Evaluation results" and "Recall" in doc[0].get_text()
