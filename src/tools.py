"""External tools the verifier can call. All free, no keys required (NCBI key optional)."""
import functools
import os
import threading
import time

import requests

from . import env  # noqa: F401  (loads .env so NCBI_EMAIL / NCBI_API_KEY are set, even when run standalone)

CTGOV = "https://clinicaltrials.gov/api/v2/studies"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
HEADERS = {"User-Agent": "pitch-screener (MIT 15.071 class project)"}
NCBI_EMAIL = os.getenv("NCBI_EMAIL", "")
NCBI_KEY = os.getenv("NCBI_API_KEY", "")


def _cache_ok(fn):
    """Like lru_cache, but never caches an {"error": ...} result: a transient failure must not stick."""
    cache = {}

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        key = (args, tuple(sorted(kwargs.items())))
        if key in cache:
            return cache[key]
        res = fn(*args, **kwargs)
        if not (isinstance(res, dict) and res.get("error")):
            cache[key] = res
        return res
    wrapper.cache_clear = cache.clear  # same API as lru_cache (used by the tests)
    return wrapper


def _get(url, params, retries=3):
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=30)
            if r.status_code == 429:
                if attempt == retries - 1:
                    r.raise_for_status()  # out of retries: surface the 429 as an error
                time.sleep(2 ** attempt * 2)
                continue
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            code = getattr(getattr(e, "response", None), "status_code", None)
            if code is not None and 400 <= code < 500 and code != 429:
                raise  # a real answer (e.g. 404 = no such trial): retrying won't change it
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError(f"GET failed: {url}")


# ---------- ClinicalTrials.gov ----------

def _summarise_study(s):
    p = s.get("protocolSection", {})
    ident = p.get("identificationModule", {})
    status = p.get("statusModule", {})
    design = p.get("designModule", {})
    spons = p.get("sponsorCollaboratorsModule", {})
    cond = p.get("conditionsModule", {})
    arms = p.get("armsInterventionsModule", {})
    outc = p.get("outcomesModule", {})
    enrol = design.get("enrollmentInfo", {})
    return {
        "nct_id": ident.get("nctId"),
        "title": ident.get("briefTitle"),
        "phases": design.get("phases", []),
        "overall_status": status.get("overallStatus"),
        "start_date": status.get("startDateStruct", {}).get("date"),
        "completion_date": status.get("primaryCompletionDateStruct", {}).get("date"),
        "enrollment": enrol.get("count"),
        "enrollment_type": enrol.get("type"),  # ACTUAL or ESTIMATED
        "lead_sponsor": spons.get("leadSponsor", {}).get("name"),
        "conditions": cond.get("conditions", []),
        "interventions": [i.get("name") for i in arms.get("interventions", [])],
        "primary_outcomes": [o.get("measure") for o in outc.get("primaryOutcomes", [])][:3],
        "url": f"https://clinicaltrials.gov/study/{ident.get('nctId')}",
    }


@_cache_ok
def get_trial(nct_id: str):
    """Look up one trial by NCT number."""
    nct_id = nct_id.strip().upper()
    try:
        r = _get(f"{CTGOV}/{nct_id}", None)
    except requests.HTTPError as e:
        code = e.response.status_code if e.response is not None else None
        if code == 404:
            return {"found": False, "nct_id": nct_id,
                    "note": "No trial with this NCT number exists on ClinicalTrials.gov"}
        if code == 400:  # registry rejects malformed IDs (e.g. NCT00000000): not a valid NCT number either
            return {"found": False, "nct_id": nct_id,
                    "note": "ClinicalTrials.gov rejects this as an invalid NCT number (incorrect format); "
                            "it does not identify any real trial"}
        return {"error": f"ClinicalTrials.gov request failed: {e}. This is a tool failure, not evidence about the claim."}
    except requests.RequestException as e:
        return {"error": f"ClinicalTrials.gov request failed: {e}. This is a tool failure, not evidence about the claim."}
    return {"found": True, **_summarise_study(r.json())}


def _compact(t):
    """Short form of a study for search results (each result is re-sent to the model on every later round).
    Full detail stays available through get_trial."""
    return {"nct_id": t["nct_id"], "title": (t["title"] or "")[:120], "phases": t["phases"],
            "status": t["overall_status"], "enrollment": t["enrollment"], "enrollment_type": t["enrollment_type"],
            "sponsor": t["lead_sponsor"], "conditions": t["conditions"][:3], "interventions": t["interventions"][:4],
            "url": t["url"]}


@_cache_ok
def search_trials(condition: str = "", intervention: str = "", sponsor: str = "", term: str = "", max_results: int = 8):
    """Search trials by condition / intervention (drug name) / sponsor / free text."""
    params = {"pageSize": max_results, "format": "json"}
    if condition:
        params["query.cond"] = condition
    if intervention:
        params["query.intr"] = intervention
    if sponsor:
        params["query.spons"] = sponsor
    if term:
        params["query.term"] = term
    if len(params) == 2:
        return {"error": "give at least one of condition, intervention, sponsor, term"}
    try:
        data = _get(CTGOV, params).json()
    except Exception as e:
        return {"error": str(e)}
    studies = [_compact(_summarise_study(s)) for s in data.get("studies", [])]
    return {"n_returned": len(studies), "studies": studies,
            "note": "Short summaries; call get_trial with an nct_id for full detail (outcomes, dates)."}


def find_competitors(indication: str, target: str = "", exclude_sponsor: str = "", max_results: int = 25):
    """Other industry programmes in the same indication (and target, if given), most advanced first."""
    params = {"pageSize": max_results, "format": "json", "query.cond": indication,
              "filter.overallStatus": "RECRUITING,ACTIVE_NOT_RECRUITING,NOT_YET_RECRUITING,ENROLLING_BY_INVITATION,COMPLETED"}
    if target:
        params["query.term"] = target
    try:
        data = _get(CTGOV, params).json()
    except Exception as e:
        return {"error": str(e)}
    order = {"PHASE4": 5, "PHASE3": 4, "PHASE2": 3, "PHASE1": 2, "EARLY_PHASE1": 1}
    progs = {}
    for s in data.get("studies", []):
        t = _summarise_study(s)
        sp = t["lead_sponsor"] or ""
        if exclude_sponsor and exclude_sponsor.lower() in sp.lower():
            continue
        key = (sp, tuple(t["interventions"][:1]))
        rank = max([order.get(ph, 0) for ph in t["phases"]] or [0])
        if key not in progs or rank > progs[key]["rank"]:
            progs[key] = {"sponsor": sp, "interventions": t["interventions"][:3], "phases": t["phases"],
                          "nct_id": t["nct_id"], "status": t["overall_status"], "rank": rank}
    out = sorted(progs.values(), key=lambda x: -x["rank"])
    for o in out:
        o.pop("rank")
    return {"indication": indication, "target": target, "programmes": out[:15]}


# ---------- PubMed ----------

def _ncbi_params(extra):
    p = {"db": "pubmed", "retmode": "json", "tool": "pitch-screener"}
    if NCBI_EMAIL:
        p["email"] = NCBI_EMAIL
    if NCBI_KEY:
        p["api_key"] = NCBI_KEY
    p.update(extra)
    return p


# NCBI allows ~3 requests/s without an API key, ~10/s with one. One limiter shared by all threads.
_ncbi_lock = threading.Lock()
_ncbi_next = 0.0
_pubmed_cache = {}  # successes only: a transient failure must not stick for the rest of the run


def _ncbi_get(url, params):
    global _ncbi_next
    gap = 0.11 if NCBI_KEY else 0.36
    with _ncbi_lock:
        now = time.monotonic()
        wait = _ncbi_next - now
        _ncbi_next = max(now, _ncbi_next) + gap
    if wait > 0:
        time.sleep(wait)
    return _get(url, params)


def search_pubmed(query: str, max_results: int = 5):
    """Search PubMed; returns titles, journals, years and abstracts (truncated) of top hits.
    On failure returns {"error": ...} (never cached) and prints a warning."""
    key = (query, max_results)
    if key in _pubmed_cache:
        return _pubmed_cache[key]
    try:
        ids = _ncbi_get(f"{EUTILS}/esearch.fcgi", _ncbi_params({"term": query, "retmax": max_results,
                                                                "sort": "relevance"})).json()
        pmids = ids.get("esearchresult", {}).get("idlist", [])
        if not pmids:
            res = {"query": query, "n_results": 0, "articles": []}
            _pubmed_cache[key] = res
            return res
        summ = _ncbi_get(f"{EUTILS}/esummary.fcgi", _ncbi_params({"id": ",".join(pmids)})).json()
        abs_txt = _ncbi_get(f"{EUTILS}/efetch.fcgi", {**_ncbi_params({"id": ",".join(pmids)}),
                                                       "rettype": "abstract", "retmode": "text"}).text
    except Exception as e:
        print(f"  WARNING: PubMed search failed for {query!r}: {type(e).__name__}: {e}")
        return {"error": f"PubMed unavailable ({type(e).__name__}: {e}). This is a tool failure, "
                         f"not evidence about the claim."}
    res = summ.get("result", {})
    arts = []
    for pid in pmids:
        a = res.get(pid, {})
        arts.append({"pmid": pid, "title": a.get("title"), "journal": a.get("fulljournalname"),
                     "year": (a.get("pubdate") or "")[:4], "url": f"https://pubmed.ncbi.nlm.nih.gov/{pid}/"})
    res = {"query": query, "n_results": len(arts), "articles": arts,
           "abstracts_text": abs_txt[:4000]}
    _pubmed_cache[key] = res
    return res


# ---------- Tool specs for the LLM ----------

TOOL_SPECS = [
    {"name": "get_trial",
     "description": "Look up a clinical trial on ClinicalTrials.gov by NCT number. Returns phase, status, enrollment, sponsor, conditions, interventions, primary outcomes. found=false means the NCT number does not exist.",
     "input_schema": {"type": "object", "properties": {"nct_id": {"type": "string"}}, "required": ["nct_id"]}},
    {"name": "search_trials",
     "description": "Search ClinicalTrials.gov by condition, intervention (drug name or code), sponsor (company) and/or free-text term. Use when the deck names a drug but gives no NCT number.",
     "input_schema": {"type": "object", "properties": {
         "condition": {"type": "string"}, "intervention": {"type": "string"},
         "sponsor": {"type": "string"}, "term": {"type": "string"}}}},
    {"name": "find_competitors",
     "description": "List other companies' clinical programmes in an indication (optionally the same molecular target), most advanced phase first. Use to check whether a competitive-landscape slide omits important competitors.",
     "input_schema": {"type": "object", "properties": {
         "indication": {"type": "string"}, "target": {"type": "string"},
         "exclude_sponsor": {"type": "string", "description": "The deck's own company, to exclude"}},
         "required": ["indication"]}},
    {"name": "search_pubmed",
     "description": "Search PubMed for publications supporting efficacy, mechanism or preclinical claims. Use PubMed query syntax, e.g. 'aglatimagene AND prostate cancer'.",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
]

TOOL_FUNCS = {
    "get_trial": lambda a: get_trial(a["nct_id"]),
    "search_trials": lambda a: search_trials(a.get("condition", ""), a.get("intervention", ""),
                                             a.get("sponsor", ""), a.get("term", "")),
    "find_competitors": lambda a: find_competitors(a["indication"], a.get("target", ""), a.get("exclude_sponsor", "")),
    "search_pubmed": lambda a: search_pubmed(a["query"]),
}


def run_tool(name, args):
    try:
        res = TOOL_FUNCS[name](args)
    except Exception as e:
        print(f"  WARNING: tool {name} failed: {type(e).__name__}: {e}")
        return {"error": f"{type(e).__name__}: {e}"}
    if isinstance(res, dict) and res.get("error"):
        print(f"  WARNING: tool {name} returned an error: {str(res['error'])[:200]}")
    return res


if __name__ == "__main__":
    import json, sys
    # self-test: python -m src.tools [NCT04495153]   (checks ClinicalTrials.gov AND PubMed)
    nct = sys.argv[1] if len(sys.argv) > 1 else "NCT04495153"
    trial = get_trial(nct)
    print(json.dumps(trial, indent=2))
    ok_ct = bool(trial) and not trial.get("error") and trial.get("found", True)
    pm = search_pubmed("aglatimagene AND prostate cancer")
    ok_pm = not pm.get("error") and pm.get("n_results", 0) > 0
    print(f"\nClinicalTrials.gov: {'OK' if ok_ct else 'FAILED'}")
    print(f"PubMed:             {'OK (%d results)' % pm['n_results'] if ok_pm else 'FAILED: ' + str(pm.get('error', 'no results'))}")
    print(f"NCBI_API_KEY set: {bool(NCBI_KEY)}   NCBI_EMAIL set: {bool(NCBI_EMAIL)}")
