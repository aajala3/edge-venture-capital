"""End to end: deck PDF -> claims -> verdicts -> memo, with the real code everywhere except the two
external boundaries (a fake `claude -p` and a fake registry)."""
import json
import re

import pytest

from src import agent
from helpers import study

SLIDES = {
    1: [{"claim_text": "Phase 2 NCT04495153 n=90", "claim_type": "trial", "nct_id": "NCT04495153",
         "phase": "Phase 2", "drug": "CAN-2409", "numbers": ["n=90"]},
        {"claim_text": "Market is $50B", "claim_type": "market", "numbers": ["$50B"]}],
    2: [{"claim_text": "Phase 3 NCT09999999 n=500", "claim_type": "trial", "nct_id": "NCT09999999",
         "phase": "Phase 3", "numbers": ["n=500"]}],
    3: [{"claim_text": "Patent US 10,000,000", "claim_type": "patent"}],
}


class Model:
    """Plays a sensible model: extracts SLIDES, looks the NCT up, labels from the registry answer, writes a memo."""

    def __init__(self):
        self.memo_prompts = []
        self.crash_memo_once = False

    def __call__(self, kind, prompt, model):
        if kind == "claims":
            n = int(re.search(r"This is slide (\d+)", prompt).group(1))
            return {"company_name": "Acme Bio", "claims": SLIDES[n]}
        if kind == "memo":
            self.memo_prompts.append(prompt)
            if self.crash_memo_once:
                self.crash_memo_once = False
                raise RuntimeError("memo step crashed")
            return {"memo_markdown": "# Screening memo: Acme Bio", "thesis_fit": 2,
                    "recommendation": "Request more information", "top_red_flags": ["NCT09999999 does not exist"]}
        # verifier turns
        if '"found": false' in prompt or '"found": true' in prompt:
            lab = "contradicted" if '"found": false' in prompt else "verified"
            v = {"label": lab, "confidence": "high", "evidence": "registry", "sources": ["https://clinicaltrials.gov"],
                 "discrepancy": "no such trial" if lab == "contradicted" else ""}
            return v if kind == "verdict" else {"tool": "record_verdict", "input": v}
        nct = re.search(r"NCT\d{8}", prompt.split("Claim to check")[1]).group(0)
        return {"tool": "get_trial", "input": {"nct_id": nct}}


@pytest.fixture
def setup(tmp_path, monkeypatch, make_pdf, fake_claude, fake_http):
    monkeypatch.setattr(agent, "ROOT", tmp_path)
    fake_http.trials["NCT04495153"] = study("NCT04495153")
    model = Model()
    fake_claude.responder = model
    pdf = make_pdf(tmp_path / "99_acme_ALTERED.pdf", ["slide 1", "slide 2", "slide 3"])
    out = tmp_path / "outputs" / "run1" / pdf.stem
    return pdf, out, model, fake_claude, fake_http


def test_end_to_end_outputs_and_labels(setup):
    pdf, out, model, claude, http = setup
    agent.run_deck(pdf, run=1)
    for f in ("claims.json", "verdicts.json", "memo.md", f"{pdf.stem}_screening_memo.pdf", "summary.json"):
        assert (out / f).exists(), f
    labels = {v["claim_id"]: v["label"] for v in json.loads((out / "verdicts.json").read_text())}
    assert labels == {1: "verified", 2: "unverified", 3: "contradicted", 4: "not_checked"}
    s = json.loads((out / "summary.json").read_text())
    assert s["n_claims"] == 4 and s["thesis_fit"] == 2 and s["recommendation"] == "Request more information"
    assert s["label_counts"] == {"contradicted": 1, "not_checked": 1, "unverified": 1, "verified": 1}
    assert s["usage"]["calls"] == len(claude.calls) and s["usage"]["cost_usd"] > 0
    assert (out / "memo.md").read_text().startswith("# Screening memo")


def test_each_stage_uses_the_intended_model(setup):
    pdf, _, _, claude, _ = setup
    agent.run_deck(pdf, run=1)
    m = claude.models_by_kind()
    assert m["claims"] == {"haiku"}
    assert m["memo"] == {"sonnet"}
    assert m.get("choose_tool", set()) | m.get("verdict", set()) == {"sonnet"}


def test_registry_is_actually_consulted(setup):
    pdf, _, _, _, http = setup
    agent.run_deck(pdf, run=1)
    looked_up = {url.rsplit("/", 1)[1] for url, _ in http.calls}
    assert looked_up == {"NCT04495153", "NCT09999999"}


def test_memo_sees_only_checked_claims_and_no_altered_hint(setup):
    pdf, _, model, _, _ = setup
    agent.run_deck(pdf, run=1)
    p = model.memo_prompts[0]
    assert "_ALTERED" not in p
    assert "Patent US" not in p, "not_checked claims stay out of the memo"
    assert "NCT09999999" in p and "Market is $50B" in p


def test_crash_in_memo_step_resumes_without_repaying(setup):
    pdf, out, model, claude, _ = setup
    model.crash_memo_once = True
    with pytest.raises(RuntimeError, match="memo step crashed"):
        agent.run_deck(pdf, run=1)
    before = len(claude.calls)
    agent.run_deck(pdf, run=1)
    rerun = claude.kinds()[before:]
    assert rerun == ["memo"], f"rerun should only redo the memo, got {rerun}"
    assert (out / "summary.json").exists()


def test_skip_existing_and_reread(setup):
    pdf, _, _, claude, _ = setup
    agent.run_deck(pdf, run=1)
    n = len(claude.calls)
    agent.run_deck(pdf, run=1, skip_existing=True)
    assert len(claude.calls) == n
    agent.run_deck(pdf, run=1, reread=True)
    assert claude.kinds()[n:].count("claims") == 3, "--reread must read every slide again"
    assert len(claude.calls) - n == n, "--reread is a fully fresh run"


def test_batch_keeps_going_after_one_deck_fails(tmp_path, monkeypatch, make_pdf, capsys):
    monkeypatch.setattr(agent, "ROOT", tmp_path)
    make_pdf(tmp_path / "decks" / "a.pdf", ["x"])
    make_pdf(tmp_path / "decks" / "b.pdf", ["x"])
    seen = []

    def fake_run(pdf, run, skip, reread, **kw):
        seen.append(pdf.name)
        if pdf.name == "a.pdf":
            raise RuntimeError("boom")
    monkeypatch.setattr(agent, "run_deck", fake_run)
    monkeypatch.setattr("sys.argv", ["agent", str(tmp_path / "decks")])
    agent.main()
    assert seen == ["a.pdf", "b.pdf"]
    assert "[a.pdf] FAILED" in capsys.readouterr().out


def test_pdf_failure_does_not_fail_the_run(setup, monkeypatch, capsys):
    pdf, out, _, _, _ = setup
    def boom(d):
        raise RuntimeError("pdf engine broke")
    monkeypatch.setattr(agent.report_pdf, "build_for_folder", boom)
    agent.run_deck(pdf, run=1)
    assert (out / "summary.json").exists() and (out / "memo.md").exists()
    assert "WARNING: screening memo PDF not written" in capsys.readouterr().out
