"""Shared fixtures. Every unit test is hermetic: no real network, no real `claude`, no sleeping,
fresh tool caches, fixed model settings (whatever is in your .env), outputs in a temp folder."""
import subprocess
import sys
from pathlib import Path

import pymupdf
import pytest
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import llm, tools  # noqa: E402
from helpers import FakeClaude, FakeHTTP  # noqa: E402


@pytest.fixture(autouse=True)
def _isolate(request, monkeypatch, tmp_path):
    live = request.node.get_closest_marker("live") is not None
    if not live:
        def no_network(*a, **k):
            raise AssertionError("real network call in a unit test: use the fake_http fixture")

        def no_claude(*a, **k):
            raise AssertionError("real `claude` call in a unit test: use the fake_claude fixture")
        monkeypatch.setattr(requests, "get", no_network)
        monkeypatch.setattr(subprocess, "run", no_claude)
        monkeypatch.setattr(llm.time, "sleep", lambda s: None)  # retries/backoff/rate limits run instantly
    # Pin model settings so results don't depend on a developer's .env
    monkeypatch.setenv("DECK_REVIEW", "0")  # the whole-deck review has its own tests (test_deck_review.py)
    monkeypatch.setattr(llm, "BACKEND", "claude_code")
    monkeypatch.setattr(llm, "MODEL", "claude-sonnet-5-5")
    monkeypatch.setattr(llm, "CLI_MODEL", "sonnet")
    monkeypatch.setattr(llm, "EXTRACT_MODEL", "claude-haiku-5-5")
    monkeypatch.setattr(llm, "CLI_EXTRACT_MODEL", "haiku")
    monkeypatch.setattr(llm, "IMG_DIR", tmp_path / "_llm_images")
    if not live:
        monkeypatch.setattr(tools, "NCBI_KEY", "")
        monkeypatch.setattr(tools, "NCBI_EMAIL", "")
    monkeypatch.setattr(tools, "_ncbi_next", 0.0)
    tools.get_trial.cache_clear()
    tools.search_trials.cache_clear()
    tools._pubmed_cache.clear()
    llm.reset_usage()
    yield


@pytest.fixture
def fake_http(monkeypatch):
    f = FakeHTTP()
    monkeypatch.setattr(requests, "get", f.get)
    return f


@pytest.fixture
def fake_claude(monkeypatch):
    f = FakeClaude()
    monkeypatch.setattr(subprocess, "run", f.run)
    return f


@pytest.fixture
def make_pdf():
    def _make(path, texts):
        doc = pymupdf.open()
        for t in texts:
            page = doc.new_page()
            for i, line in enumerate(t.split("\n")):
                page.insert_text((72, 72 + 20 * i), line)
        path.parent.mkdir(parents=True, exist_ok=True)
        doc.save(path)
        return path
    return _make
