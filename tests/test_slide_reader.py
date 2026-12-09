"""Step 1: slide rendering, claim extraction, and the per-slide cache."""
import json
import re

import pytest

from src import llm, slide_reader as sr


class FakeExtractor:
    """Stands in for llm.structured in the slide reader. Records slide numbers and models requested."""

    def __init__(self, per_slide=None, names=None, fail_on=()):
        self.per_slide = per_slide or {}
        self.names = names or {}
        self.fail_on = set(fail_on)
        self.slides, self.models = [], []

    def __call__(self, messages, name, schema, desc, system=None, max_tokens=4096, model=None):
        n = int(re.search(r"This is slide (\d+)", messages[0]["content"][1]["text"]).group(1))
        self.slides.append(n)
        self.models.append(model)
        if n in self.fail_on:
            raise RuntimeError(f"slide {n} failed")
        claims = [dict(c) for c in self.per_slide.get(n, [{"claim_text": f"claim on {n}", "claim_type": "trial"}])]
        return {"company_name": self.names.get(n, ""), "claims": claims}


@pytest.fixture
def deck(tmp_path, make_pdf):
    return make_pdf(tmp_path / "deck.pdf", ["slide one", "slide two", "slide three"])


def test_render_pdf_one_png_per_page(deck, tmp_path):
    paths = sr.render_pdf(deck, tmp_path / "slides")
    assert [p.name for p in paths] == ["slide_001.png", "slide_002.png", "slide_003.png"]
    assert all(p.stat().st_size > 0 for p in paths)


def test_read_deck_flattens_claims_and_numbers_them(deck, tmp_path, monkeypatch):
    fx = FakeExtractor(per_slide={1: [{"claim_text": "a", "claim_type": "trial"},
                                      {"claim_text": "b", "claim_type": "market"}],
                                  2: [], 3: [{"claim_text": "c", "claim_type": "efficacy"}]},
                       names={1: "Acme Bio", 2: "Acme Bio", 3: "Other"})
    monkeypatch.setattr(llm, "structured", fx)
    company, claims = sr.read_deck(deck, tmp_path / "out", workers=1)
    assert company == "Acme Bio"                                    # majority vote across slides
    assert [(c["id"], c["slide"], c["claim_text"]) for c in claims] == [(1, 1, "a"), (2, 1, "b"), (3, 3, "c")]
    saved = json.loads((tmp_path / "out" / "claims.json").read_text())
    assert saved["n_slides"] == 3 and len(saved["claims"]) == 3


def test_company_falls_back_to_file_name(deck, tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "structured", FakeExtractor())
    company, _ = sr.read_deck(deck, tmp_path / "out", workers=1)
    assert company == "deck"


def test_extraction_uses_the_cheap_extraction_model(deck, tmp_path, monkeypatch):
    fx = FakeExtractor()
    monkeypatch.setattr(llm, "structured", fx)
    sr.read_deck(deck, tmp_path / "out", workers=1)
    assert set(fx.models) == {"haiku"}


def test_failed_slide_does_not_lose_finished_slides(deck, tmp_path, monkeypatch):
    out = tmp_path / "out"
    monkeypatch.setattr(llm, "structured", FakeExtractor(fail_on={2}))
    with pytest.raises(RuntimeError):
        sr.read_deck(deck, out, workers=1)
    retry = FakeExtractor()
    monkeypatch.setattr(llm, "structured", retry)
    _, claims = sr.read_deck(deck, out, workers=1)
    assert retry.slides == [2], "only the failed slide should be read again"
    assert len(claims) == 3


def test_full_cache_hit_makes_no_calls(deck, tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "structured", FakeExtractor())
    sr.read_deck(deck, tmp_path / "out", workers=1)
    again = FakeExtractor()
    monkeypatch.setattr(llm, "structured", again)
    sr.read_deck(deck, tmp_path / "out", workers=1)
    assert again.slides == []


@pytest.mark.parametrize("change", ["prompt", "model", "reread"])
def test_cache_is_invalidated(deck, tmp_path, monkeypatch, change):
    monkeypatch.setattr(llm, "structured", FakeExtractor())
    sr.read_deck(deck, tmp_path / "out", workers=1)
    if change == "prompt":
        monkeypatch.setattr(sr, "SYSTEM", sr.SYSTEM + " (edited)")
    elif change == "model":
        monkeypatch.setattr(llm, "CLI_EXTRACT_MODEL", "sonnet")
    again = FakeExtractor()
    monkeypatch.setattr(llm, "structured", again)
    sr.read_deck(deck, tmp_path / "out", workers=1, reread=(change == "reread"))
    assert sorted(again.slides) == [1, 2, 3]


def test_corrupt_cache_file_is_read_again(deck, tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "structured", FakeExtractor())
    sr.read_deck(deck, tmp_path / "out", workers=1)
    (tmp_path / "out" / "slide_cache" / "slide_002.json").write_text("{not json")
    again = FakeExtractor()
    monkeypatch.setattr(llm, "structured", again)
    sr.read_deck(deck, tmp_path / "out", workers=1)
    assert again.slides == [2]


def test_resume_works_with_parallel_workers(tmp_path, make_pdf, monkeypatch):
    """The real default is WORKERS=3: a failure mid-deck must still keep every other slide."""
    deck = make_pdf(tmp_path / "big.pdf", [f"slide {i}" for i in range(1, 9)])
    monkeypatch.setattr(llm, "structured", FakeExtractor(fail_on={5}))
    with pytest.raises(RuntimeError):
        sr.read_deck(deck, tmp_path / "out", workers=3)
    retry = FakeExtractor()
    monkeypatch.setattr(llm, "structured", retry)
    _, claims = sr.read_deck(deck, tmp_path / "out", workers=3)
    assert retry.slides == [5] and len(claims) == 8
