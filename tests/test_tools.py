"""External lookup tools: ClinicalTrials.gov and PubMed, against a fake HTTP layer."""
import pytest
import requests

from src import tools
from helpers import FakeResponse, study


# ---------- get_trial ----------

def test_get_trial_found_normalises_id(fake_http):
    fake_http.trials["NCT04495153"] = study("NCT04495153")
    r = tools.get_trial(" nct04495153 ")
    assert r["found"] is True
    assert r["phases"] == ["PHASE2"] and r["enrollment"] == 90
    assert r["lead_sponsor"] == "Candel Therapeutics, Inc."
    assert r["url"] == "https://clinicaltrials.gov/study/NCT04495153"


def test_unknown_nct_is_not_found_and_not_retried(fake_http):
    r = tools.get_trial("NCT09999999")
    assert r["found"] is False
    assert len(fake_http.calls) == 1, "a 404 is a real answer: retrying wastes time on every fake NCT ID"


def test_malformed_nct_is_not_found(fake_http):
    """The registry answers 400 for e.g. NCT00000000; that is evidence the ID is fake, not a tool failure."""
    r = tools.get_trial("NCT00000000")
    assert r["found"] is False and "invalid" in r["note"]
    assert "error" not in r


@pytest.mark.parametrize("transient", [FakeResponse(503), FakeResponse(429), requests.ConnectionError("down")])
def test_get_trial_retries_transient_failures(fake_http, transient):
    fake_http.trials["NCT04495153"] = study("NCT04495153")
    fake_http.queue = [transient]
    assert tools.get_trial("NCT04495153")["found"] is True
    assert len(fake_http.calls) == 2


def test_tool_failure_is_reported_and_not_cached(fake_http):
    fake_http.trials["NCT04495153"] = study("NCT04495153")
    fake_http.queue = [requests.ConnectionError("down")] * 3       # all 3 attempts fail
    r1 = tools.get_trial("NCT04495153")
    assert "error" in r1 and "not evidence" in r1["error"]
    r2 = tools.get_trial("NCT04495153")                             # network back: must retry, not replay the error
    assert r2["found"] is True


def test_successful_lookup_is_cached(fake_http):
    fake_http.trials["NCT04495153"] = study("NCT04495153")
    tools.get_trial("NCT04495153")
    tools.get_trial("NCT04495153")
    assert len(fake_http.calls) == 1


# ---------- search_trials / find_competitors ----------

def test_search_trials_returns_compact_capped_results(fake_http):
    fake_http.search = [study(f"NCT0000001{i}") for i in range(10)]
    r = tools.search_trials(intervention="aglatimagene")
    assert r["n_returned"] == 8
    assert set(r["studies"][0]) == {"nct_id", "title", "phases", "status", "enrollment", "enrollment_type",
                                    "sponsor", "conditions", "interventions", "url"}
    assert "primary_outcomes" not in r["studies"][0]
    url, params = fake_http.calls[0]
    assert params["query.intr"] == "aglatimagene" and params["pageSize"] == 8


def test_search_trials_needs_a_field(fake_http):
    assert "error" in tools.search_trials()
    assert fake_http.calls == []


def test_find_competitors_excludes_own_company_and_ranks_by_phase(fake_http):
    fake_http.search = [study("NCT00000011", phases=("PHASE1",), sponsor="SmallCo", interventions=("drugA",)),
                        study("NCT00000012", phases=("PHASE3",), sponsor="BigPharma", interventions=("drugB",)),
                        study("NCT00000013", phases=("PHASE3",), sponsor="Candel Therapeutics", interventions=("x",))]
    r = tools.find_competitors("prostate cancer", exclude_sponsor="Candel")
    sponsors = [p["sponsor"] for p in r["programmes"]]
    assert sponsors == ["BigPharma", "SmallCo"]


# ---------- PubMed ----------

def test_search_pubmed_happy_path(fake_http, monkeypatch):
    monkeypatch.setattr(tools, "NCBI_EMAIL", "team@example.com")
    monkeypatch.setattr(tools, "NCBI_KEY", "k123")
    fake_http.pmids = ["111", "222"]
    fake_http.abstracts = "A" * 5000
    r = tools.search_pubmed("aglatimagene AND prostate cancer")
    assert r["n_results"] == 2
    assert r["articles"][0]["url"] == "https://pubmed.ncbi.nlm.nih.gov/111/"
    assert len(r["abstracts_text"]) == 4000
    for _, params in fake_http.calls:
        assert params["email"] == "team@example.com" and params["api_key"] == "k123"
        assert params["tool"] == "pitch-screener"


def test_search_pubmed_no_hits_makes_one_request(fake_http):
    r = tools.search_pubmed("nothing matches")
    assert r == {"query": "nothing matches", "n_results": 0, "articles": []}
    assert len(fake_http.calls) == 1


def test_search_pubmed_failure_warns_and_is_not_cached(fake_http, capsys):
    fake_http.queue = [requests.ConnectionError("blocked")] * 3
    r1 = tools.search_pubmed("q")
    assert "error" in r1 and "not evidence" in r1["error"]
    assert "WARNING: PubMed search failed" in capsys.readouterr().out
    fake_http.pmids = ["1"]
    assert tools.search_pubmed("q")["n_results"] == 1


@pytest.mark.parametrize("key,gap", [("", 0.36), ("k", 0.11)])
def test_ncbi_rate_limiter_spaces_requests(monkeypatch, key, gap):
    """Shared across threads: 3 back-to-back calls must be spread out, ~3/s without a key, ~10/s with one."""
    monkeypatch.setattr(tools, "NCBI_KEY", key)
    sleeps = []
    monkeypatch.setattr(tools.time, "monotonic", lambda: 100.0)  # frozen clock: all calls arrive at once
    monkeypatch.setattr(tools.time, "sleep", sleeps.append)
    monkeypatch.setattr(tools, "_get", lambda url, params: "ok")
    for _ in range(3):
        tools._ncbi_get("u", {})
    assert sleeps == pytest.approx([gap, 2 * gap])


# ---------- run_tool ----------

def test_run_tool_unknown_tool_and_bad_args_return_errors(capsys):
    assert "error" in tools.run_tool("nope", {})
    assert "error" in tools.run_tool("get_trial", {})          # missing nct_id
    assert capsys.readouterr().out.count("WARNING") == 2


def test_tool_specs_match_tool_funcs():
    assert {t["name"] for t in tools.TOOL_SPECS} == set(tools.TOOL_FUNCS)


# ---------- failure paths and parameters (second review) ----------

def test_rate_limited_until_out_of_retries_is_an_error(fake_http):
    fake_http.queue = [FakeResponse(429)] * 3
    r = tools.get_trial("NCT04495153")
    assert "error" in r and "not evidence" in r["error"]


@pytest.mark.parametrize("kw,param", [({"condition": "NSCLC"}, "query.cond"), ({"intervention": "x"}, "query.intr"),
                                      ({"sponsor": "Pfizer"}, "query.spons"), ({"term": "B7-H4"}, "query.term")])
def test_search_trials_maps_each_field_to_registry_parameter(fake_http, kw, param):
    tools.search_trials(**kw)
    assert fake_http.calls[0][1][param] == list(kw.values())[0]


def test_search_and_competitor_failures_are_errors(fake_http):
    fake_http.queue = [requests.ConnectionError("down")] * 6
    assert "error" in tools.search_trials(term="x")
    assert "error" in tools.find_competitors("NSCLC", target="KRAS")


def test_find_competitors_passes_target(fake_http):
    tools.find_competitors("ovarian cancer", target="B7-H4")
    params = fake_http.calls[0][1]
    assert params["query.cond"] == "ovarian cancer" and params["query.term"] == "B7-H4"


def test_pubmed_success_is_cached(fake_http):
    fake_http.pmids = ["1"]
    tools.search_pubmed("q")
    n = len(fake_http.calls)
    tools.search_pubmed("q")
    assert len(fake_http.calls) == n


def test_run_tool_warns_when_a_tool_returns_an_error(fake_http, capsys):
    tools.run_tool("search_trials", {})          # no fields -> error dict, not an exception
    assert "WARNING: tool search_trials returned an error" in capsys.readouterr().out
