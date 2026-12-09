"""Whole-deck consistency review (src/deck_review.py) and how the agent uses it."""
import json

import pytest

from src import agent, deck_review
from test_pipeline import Model, study  # reuse the pipeline's fake model and registry


@pytest.fixture
def setup(tmp_path, monkeypatch, make_pdf, fake_claude, fake_http):
    monkeypatch.setenv("DECK_REVIEW", "1")
    monkeypatch.setattr(agent, "ROOT", tmp_path)
    monkeypatch.setattr(deck_review, "ROOT", tmp_path)
    fake_http.trials["NCT04495153"] = study("NCT04495153")
    model = Model()
    flag = {"slide": 2, "claim_text": "ORR 47%", "concern": "Slide 2 says 47% but the table on slide 3 gives 37%",
            "severity": "high"}
    fake_claude.responder = lambda kind, prompt, m: {"flags": [flag]} if kind == "flags" else model(kind, prompt, m)
    pdf = make_pdf(tmp_path / "99_acme_ALTERED.pdf", ["slide 1", "slide 2", "slide 3"])
    out = tmp_path / "outputs" / "run1" / pdf.stem
    return pdf, out, fake_claude


def test_review_runs_once_saves_flags_and_feeds_the_memo(setup):
    pdf, out, claude = setup
    agent.run_deck(pdf, run=1)
    assert claude.kinds().count("flags") == 1
    assert json.loads((out / "deck_flags.json").read_text())["flags"][0]["slide"] == 2
    memo_prompt = next(c["prompt"] for c in claude.calls if c["kind"] == "memo")
    assert "Whole-deck consistency review flags" in memo_prompt and "37%" in memo_prompt
    assert json.loads((out / "summary.json").read_text())["n_deck_flags"] == 1


def test_review_reuses_saved_baseline_flags(setup, tmp_path):
    pdf, out, claude = setup
    b = tmp_path / "outputs" / "baseline" / pdf.stem
    b.mkdir(parents=True)
    (b / "flags.json").write_text(json.dumps({"deck": pdf.name, "flags": [{"slide": 1, "claim_text": "x", "concern": "y"}]}))
    agent.run_deck(pdf, run=1)
    assert "flags" not in claude.kinds()
    assert json.loads((out / "deck_flags.json").read_text())["flags"][0]["concern"] == "y"


def test_rememo_reuses_claims_and_verdicts_and_only_rewrites_the_memo(setup):
    pdf, out, claude = setup
    agent.run_deck(pdf, run=1)
    before = json.loads((out / "verdicts.json").read_text())
    claude.calls.clear()
    agent.run_deck(pdf, run=1, rememo=True)
    assert set(claude.kinds()) == {"memo"}          # no slide reading, no verifying, review reused
    assert json.loads((out / "verdicts.json").read_text()) == before


def test_review_can_be_switched_off(setup, monkeypatch):
    pdf, out, claude = setup
    monkeypatch.setenv("DECK_REVIEW", "0")
    agent.run_deck(pdf, run=1)
    assert "flags" not in claude.kinds() and not (out / "deck_flags.json").exists()


def test_a_failed_review_never_costs_the_run(setup, monkeypatch):
    pdf, out, claude = setup
    monkeypatch.setattr(deck_review, "review_deck", lambda *a: (_ for _ in ()).throw(RuntimeError("boom")))
    agent.run_deck(pdf, run=1)
    assert (out / "memo.md").exists()
