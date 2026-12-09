"""Opt-in smoke tests against the real services. Skipped unless asked for:
    RUN_LIVE=1 pytest -m live            # ClinicalTrials.gov + PubMed (free)
    RUN_LIVE_LLM=1 pytest -m live        # also one tiny real Claude call (uses your Claude quota)
"""
import os

import pytest

from src import llm, tools

pytestmark = pytest.mark.live
net = pytest.mark.skipif(not (os.getenv("RUN_LIVE") or os.getenv("RUN_LIVE_LLM")), reason="set RUN_LIVE=1")
model = pytest.mark.skipif(not os.getenv("RUN_LIVE_LLM"), reason="set RUN_LIVE_LLM=1")


@net
def test_live_registry_known_and_fake_ids():
    real = tools.get_trial("NCT04495153")
    assert real["found"] is True and real["phases"]
    assert tools.get_trial("NCT09999999")["found"] is False
    assert tools.get_trial("NCT00000000")["found"] is False


@net
def test_live_pubmed():
    r = tools.search_pubmed("aglatimagene AND prostate cancer")
    assert "error" not in r and r["n_results"] > 0


@model
def test_live_claude_structured_output_on_both_models():
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
    msg = [{"role": "user", "content": "Return ok=true."}]
    assert llm.structured(msg, "answer", schema, "Answer.") == {"ok": True}
    assert llm.structured(msg, "answer", schema, "Answer.", model=llm.extract_model()) == {"ok": True}
