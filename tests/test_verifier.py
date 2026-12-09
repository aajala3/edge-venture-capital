"""Step 2: the per-claim agent loop, its guardrails, claim selection and the verdict cache."""
import json

import pytest

from src import llm, verifier
from helpers import text_reply, tool_use

CLAIM = {"id": 1, "slide": 2, "claim_type": "trial", "claim_text": "Phase 2 NCT04495153 n=90",
         "nct_id": "NCT04495153", "phase": "Phase 2", "numbers": ["n=90"]}


def verdict(label="verified", **kw):
    return tool_use("record_verdict", {"label": label, "confidence": "high", "evidence": "registry",
                                       "sources": ["https://clinicaltrials.gov/study/NCT04495153"], **kw})


class Script:
    """Stands in for llm.call: replays a list of responses and records what the verifier sent."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.sent = []

    def __call__(self, messages, system=None, tools=None, tool_choice=None, max_tokens=None, model=None):
        self.sent.append({"messages": [dict(m) for m in messages], "tool_choice": tool_choice, "tools": tools})
        return self.responses.pop(0)


@pytest.fixture(autouse=True)
def _no_prefetch(request, monkeypatch):
    """The agent-loop tests below exercise the model's own lookups, so the code-side prefetch is switched off.
    Tests marked @pytest.mark.prefetch keep it on."""
    if request.node.get_closest_marker("prefetch") is None:
        monkeypatch.setattr(verifier, "prefetch", lambda *a, **k: [])


@pytest.fixture
def tool_results(monkeypatch):
    calls = []

    def run(name, args):
        calls.append((name, args))
        return run.result
    run.result = {"found": True, "phases": ["PHASE2"], "enrollment": 90}
    run.calls = calls
    monkeypatch.setattr(verifier, "run_tool", run)
    return run


def script(monkeypatch, *responses):
    s = Script(responses)
    monkeypatch.setattr(llm, "call", s)
    return s


# ---------- the loop ----------

def test_lookup_then_verdict(monkeypatch, tool_results):
    s = script(monkeypatch, tool_use("get_trial", {"nct_id": "NCT04495153"}), verdict())
    v = verifier.verify_claim(CLAIM, "Acme", ["CAN-2409"])
    assert v["label"] == "verified" and v["claim_id"] == 1
    assert v["tool_calls"] == [{"tool": "get_trial", "input": {"nct_id": "NCT04495153"}}]
    assert tool_results.calls == [("get_trial", {"nct_id": "NCT04495153"})]
    assert "record_verdict" in [t["name"] for t in s.sent[0]["tools"]]


def test_verdict_from_memory_is_rejected(monkeypatch, tool_results):
    s = script(monkeypatch, verdict("contradicted"), tool_use("get_trial", {"nct_id": "NCT04495153"}),
               verdict("contradicted", discrepancy="deck Phase 2; registry PHASE1"))
    v = verifier.verify_claim(CLAIM, "Acme", [])
    assert v["label"] == "contradicted" and len(v["tool_calls"]) == 1
    rejection = s.sent[1]["messages"][-1]["content"][0]["content"]
    assert rejection.startswith("Rejected")


def test_final_forced_round_without_lookup_is_downgraded(monkeypatch, tool_results):
    s = script(monkeypatch, *[verdict("contradicted")] * (verifier.MAX_TOOL_ROUNDS + 1))
    v = verifier.verify_claim(CLAIM, "Acme", [])
    assert v["label"] == "unverified" and v["confidence"] == "low"
    assert v["evidence"].startswith("[Downgraded")
    assert s.sent[-1]["tool_choice"] == {"type": "tool", "name": "record_verdict"}
    assert all(c["tool_choice"] == {"type": "auto"} for c in s.sent[:-1])


def test_text_reply_is_nudged_to_a_verdict(monkeypatch, tool_results):
    s = script(monkeypatch, text_reply("Let me think"), tool_use("get_trial", {"nct_id": "NCT04495153"}), verdict())
    assert verifier.verify_claim(CLAIM, "Acme", [])["label"] == "verified"
    assert s.sent[1]["messages"][-1]["content"] == "Please call record_verdict now."


def test_agent_that_never_decides_ends_unverified(monkeypatch, tool_results):
    script(monkeypatch, *[tool_use("search_pubmed", {"query": "q"})] * (verifier.MAX_TOOL_ROUNDS + 1))
    v = verifier.verify_claim(CLAIM, "Acme", [])
    assert v["label"] == "unverified" and v["evidence"] == "Agent did not reach a verdict."
    assert len(v["tool_calls"]) == verifier.MAX_TOOL_ROUNDS + 1


def test_tool_results_are_capped(monkeypatch, tool_results):
    tool_results.result = {"blob": "x" * 50_000}
    s = script(monkeypatch, tool_use("search_trials", {"term": "x"}), verdict())
    verifier.verify_claim(CLAIM, "Acme", [])
    sent = s.sent[1]["messages"][-1]["content"][0]["content"]
    assert len(sent) == verifier.TOOL_RESULT_CHARS


def test_tool_errors_are_marked_and_not_cacheable(monkeypatch, tool_results):
    tool_results.result = {"error": "PubMed unavailable"}
    script(monkeypatch, tool_use("search_pubmed", {"query": "q"}), verdict("unverified"))
    v = verifier.verify_claim(CLAIM, "Acme", [])
    assert v["tool_calls"][0]["error"] is True
    assert verifier._cacheable(v) is False


def test_prompt_contains_claim_and_deck_context(monkeypatch, tool_results):
    s = script(monkeypatch, tool_use("get_trial", {"nct_id": "NCT04495153"}), verdict())
    verifier.verify_claim(CLAIM, "Acme Bio", ["CAN-2409", "aglatimagene"])
    first = s.sent[0]["messages"][0]["content"]
    assert "Acme Bio" in first and "CAN-2409, aglatimagene" in first and "NCT04495153" in first


# ---------- claim selection ----------

def c(id_, slide=1, type_="trial", **kw):
    return {"id": id_, "slide": slide, "claim_type": type_, "claim_text": kw.pop("text", f"claim {id_}"), **kw}


def test_selection_skips_market_and_unchecked_types():
    claims = [c(1, type_="market"), c(2, type_="patent"), c(3, type_="trial", nct_id="NCT1")]
    assert verifier.select_claims(claims, k=30, per_slide=3) == {3}


def test_selection_caps_claims_per_slide():
    claims = [c(i, slide=1, nct_id=f"NCT{i}") for i in range(1, 6)]
    assert len(verifier.select_claims(claims, k=30, per_slide=3)) == 3


def test_selection_drops_duplicate_trial_facts():
    claims = [c(1, slide=1, nct_id="NCT1", phase="Phase 2", numbers=["n=90"]),
              c(2, slide=5, nct_id="NCT1", phase="Phase 2", numbers=["n=90"])]
    assert verifier.select_claims(claims, k=30, per_slide=3) == {1}


def test_selection_prefers_registry_checkable_claims():
    claims = [c(1, type_="efficacy", text="median age 64 years", slide=1),
              c(2, type_="efficacy", text="ORR 30%", slide=2),
              c(3, type_="trial", nct_id="NCT04495153", phase="Phase 2", slide=3)]
    assert verifier.select_claims(claims, k=1, per_slide=3) == {3}
    ranked = sorted(claims, key=lambda x: -verifier.priority(x))
    assert ranked[-1]["id"] == 1, "patient/demographic detail should rank last"


# ---------- verify_all ----------

def test_verify_all_labels_every_claim_in_order(monkeypatch):
    monkeypatch.setattr(verifier, "verify_claim",
                        lambda cl, co, dr: {"claim_id": cl["id"], "label": "verified", "tool_calls": []})
    claims = [c(1, nct_id="NCT1"), c(2, type_="market"), c(3, type_="patent")]
    v = verifier.verify_all(claims, "Acme", workers=2)
    assert [(x["claim_id"], x["label"]) for x in v] == [(1, "verified"), (2, "unverified"), (3, "not_checked")]


def test_verdict_cache_reuse_and_invalidation(monkeypatch, tmp_path):
    n = {"calls": 0}

    def fake(cl, co, dr):
        n["calls"] += 1
        return {"claim_id": cl["id"], "label": "verified", "evidence": "ok", "tool_calls": [{"tool": "get_trial"}]}
    monkeypatch.setattr(verifier, "verify_claim", fake)
    claims = [c(1, nct_id="NCT1")]
    verifier.verify_all(claims, "Acme", workers=1, cache_dir=tmp_path)
    verifier.verify_all(claims, "Acme", workers=1, cache_dir=tmp_path)
    assert n["calls"] == 1, "second run should reuse the saved verdict"
    claims[0]["claim_text"] = "edited claim"
    verifier.verify_all(claims, "Acme", workers=1, cache_dir=tmp_path)
    assert n["calls"] == 2, "a changed claim must be checked again"
    monkeypatch.setattr(verifier, "SYSTEM", verifier.SYSTEM + " (edited)")
    verifier.verify_all(claims, "Acme", workers=1, cache_dir=tmp_path)
    assert n["calls"] == 3, "a changed prompt must invalidate saved verdicts"


@pytest.mark.parametrize("bad", [{"tool_calls": [{"tool": "search_pubmed", "error": True}], "evidence": "x"},
                                 {"tool_calls": [], "evidence": "Agent did not reach a verdict."}])
def test_unclean_verdicts_are_not_cached(monkeypatch, tmp_path, bad):
    n = {"calls": 0}

    def fake(cl, co, dr):
        n["calls"] += 1
        return {"claim_id": cl["id"], "label": "unverified", **bad}
    monkeypatch.setattr(verifier, "verify_claim", fake)
    claims = [c(1, nct_id="NCT1")]
    verifier.verify_all(claims, "Acme", workers=1, cache_dir=tmp_path)
    verifier.verify_all(claims, "Acme", workers=1, cache_dir=tmp_path)
    assert n["calls"] == 2
    assert not list(tmp_path.glob("*.json"))


def test_verdict_schema_labels():
    assert verifier.VERDICT_TOOL["input_schema"]["properties"]["label"]["enum"] == \
        ["verified", "contradicted", "unverified"]
    assert json.dumps(verifier.VERDICT_TOOL)  # serialisable for the CLI backend


# ---------- second review ----------

def test_unchecked_claim_type_makes_no_model_call(monkeypatch):
    script(monkeypatch)                                        # any call would pop from an empty list
    v = verifier.verify_claim(c(1, type_="patent"), "Acme", [])
    assert v["label"] == "not_checked"


def test_corrupt_verdict_cache_is_checked_again(monkeypatch, tmp_path):
    n = {"calls": 0}

    def fake(cl, co, dr):
        n["calls"] += 1
        return {"claim_id": cl["id"], "label": "verified", "evidence": "ok", "tool_calls": [{"tool": "get_trial"}]}
    monkeypatch.setattr(verifier, "verify_claim", fake)
    claims = [c(1, nct_id="NCT1")]
    verifier.verify_all(claims, "Acme", workers=1, cache_dir=tmp_path)
    (tmp_path / "claim_001.json").write_text("{broken")
    verifier.verify_all(claims, "Acme", workers=1, cache_dir=tmp_path)
    assert n["calls"] == 2


# ---------- malformed verdicts (third review) ----------
# On the claude_code backend only the tool NAME of a free-choice turn is schema-checked, not its input.

@pytest.mark.parametrize("bad", [{"confidence": "high", "evidence": "x"},          # no label
                                 {"label": "false", "evidence": "x"},               # not an allowed label
                                 {"label": "not_checked", "evidence": "x"}])
def test_invalid_verdict_is_rejected_and_retried(monkeypatch, tool_results, bad):
    s = script(monkeypatch, tool_use("get_trial", {"nct_id": "NCT04495153"}),
               tool_use("record_verdict", bad), verdict("contradicted"))
    v = verifier.verify_claim(CLAIM, "Acme", [])
    assert v["label"] == "contradicted"
    assert "must be exactly one of" in s.sent[2]["messages"][-1]["content"][0]["content"]


def test_harmless_variations_are_normalised(monkeypatch, tool_results):
    script(monkeypatch, tool_use("get_trial", {"nct_id": "NCT04495153"}),
           tool_use("record_verdict", {"label": " Verified ", "confidence": "HIGH", "sources": "https://x"}))
    v = verifier.verify_claim(CLAIM, "Acme", [])
    assert (v["label"], v["confidence"], v["sources"], v["evidence"]) == ("verified", "high", ["https://x"], "")


def test_invalid_verdict_on_final_round_becomes_unverified_and_is_not_cached(monkeypatch, tool_results):
    script(monkeypatch, tool_use("get_trial", {"nct_id": "NCT04495153"}),
           *[tool_use("record_verdict", {"label": "maybe"})] * verifier.MAX_TOOL_ROUNDS)
    v = verifier.verify_claim(CLAIM, "Acme", [])
    assert v["label"] == "unverified" and v["evidence"].startswith("[Invalid verdict")
    assert verifier._cacheable(v) is False


def test_every_verdict_has_a_valid_label(monkeypatch, tool_results):
    """Guards agent.py, which indexes v['label'] for every verdict."""
    script(monkeypatch, tool_use("get_trial", {"nct_id": "NCT04495153"}), tool_use("record_verdict", "garbage"),
           *[tool_use("record_verdict", {})] * 3)
    assert verifier.verify_claim(CLAIM, "Acme", [])["label"] in verifier.LABELS


# ---------- prefetch: the obvious lookups run in code before the model sees the claim ----------

@pytest.mark.prefetch
def test_prefetch_runs_get_trial_for_nct_and_counts_as_a_lookup(monkeypatch, tool_results):
    sc = Script([verdict("verified")])
    monkeypatch.setattr(llm, "call", sc)
    v = verifier.verify_claim(CLAIM, "Acme", [])
    assert tool_results.calls[0] == ("get_trial", {"nct_id": "NCT04495153"})
    assert v["label"] == "verified" and v["tool_calls"][0]["tool"] == "get_trial"
    assert "Lookups already run for you" in sc.sent[0]["messages"][0]["content"]


@pytest.mark.prefetch
def test_prefetch_retries_drug_only_when_drug_plus_indication_finds_nothing(monkeypatch, tool_results):
    seen = []

    def run(name, args):
        seen.append((name, dict(args)))
        return {"n_returned": 0, "studies": []} if args.get("condition") else {"n_returned": 1, "studies": [{}]}
    monkeypatch.setattr(verifier, "run_tool", run)
    claim = {"id": 2, "slide": 3, "claim_type": "trial", "claim_text": "X-1 in Phase 2 for NSCLC",
             "drug": "X-1", "indication": "NSCLC"}
    out = verifier.prefetch(claim, "Acme", [])
    assert seen == [("search_trials", {"intervention": "X-1", "condition": "NSCLC"}),
                    ("search_trials", {"intervention": "X-1"})]
    assert out[-1][1] == {"intervention": "X-1"}


@pytest.mark.prefetch
def test_failed_prefetch_does_not_count_as_evidence(monkeypatch, tool_results):
    tool_results.result = {"error": "ClinicalTrials.gov request failed"}
    script_ = Script([verdict("contradicted")] * (verifier.MAX_TOOL_ROUNDS + 1))
    monkeypatch.setattr(llm, "call", script_)
    v = verifier.verify_claim(CLAIM, "Acme", [])
    assert v["label"] == "unverified" and "Downgraded" in v["evidence"]
