"""Test doubles: a fake HTTP layer for ClinicalTrials.gov / NCBI and a fake `claude -p`."""
import json
import re
from types import SimpleNamespace

import requests

from src import tools


class FakeResponse:
    def __init__(self, status=200, payload=None, text=""):
        self.status_code = status
        self._payload = payload
        self.text = text or (json.dumps(payload) if payload is not None else "")

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} error", response=self)


def study(nct, phases=("PHASE2",), enrollment=90, sponsor="Candel Therapeutics, Inc.",
          interventions=("aglatimagene besadenovec",), conditions=("Prostate Cancer",), etype="ACTUAL"):
    """A ClinicalTrials.gov v2 study record with the fields tools._summarise_study reads."""
    return {"protocolSection": {
        "identificationModule": {"nctId": nct, "briefTitle": f"Trial {nct}"},
        "statusModule": {"overallStatus": "COMPLETED", "startDateStruct": {"date": "2020-01"},
                         "primaryCompletionDateStruct": {"date": "2023-01"}},
        "designModule": {"phases": list(phases), "enrollmentInfo": {"count": enrollment, "type": etype}},
        "sponsorCollaboratorsModule": {"leadSponsor": {"name": sponsor}},
        "conditionsModule": {"conditions": list(conditions)},
        "armsInterventionsModule": {"interventions": [{"name": i} for i in interventions]},
        "outcomesModule": {"primaryOutcomes": [{"measure": "Overall survival"}]},
    }}


class FakeHTTP:
    """Replaces requests.get. Mirrors real registry behaviour observed on 2026-12-06:
    a well-formed unknown NCT ID -> 404; a malformed one (e.g. NCT00000000) -> 400."""
    MALFORMED = {"NCT00000000"}

    def __init__(self):
        self.calls = []
        self.trials = {}          # nct -> study()
        self.search = []          # studies returned by any registry search
        self.pmids = []
        self.abstracts = "Abstract text."
        self.queue = []           # injected responses/exceptions, consumed first

    def get(self, url, params=None, headers=None, timeout=None):
        params = dict(params or {})
        self.calls.append((url, params))
        if self.queue:
            x = self.queue.pop(0)
            if isinstance(x, BaseException):
                raise x
            return x
        if url.startswith(tools.CTGOV + "/"):
            nct = url.rsplit("/", 1)[1]
            if nct in self.MALFORMED or not re.fullmatch(r"NCT\d+", nct):
                return FakeResponse(400, text="Parameter `nctId` has incorrect format")
            if nct not in self.trials:
                return FakeResponse(404, text=f"NCT number {nct} not found")
            return FakeResponse(200, self.trials[nct])
        if url == tools.CTGOV:
            return FakeResponse(200, {"studies": self.search[:int(params.get("pageSize", 10))]})
        if url.endswith("esearch.fcgi"):
            return FakeResponse(200, {"esearchresult": {"idlist": self.pmids[:int(params.get("retmax", 5))]}})
        if url.endswith("esummary.fcgi"):
            ids = params["id"].split(",")
            return FakeResponse(200, {"result": {i: {"title": f"Paper {i}", "fulljournalname": "J Onc",
                                                     "pubdate": "2024 Jan"} for i in ids}})
        if url.endswith("efetch.fcgi"):
            return FakeResponse(200, text=self.abstracts)
        raise AssertionError(f"unexpected URL in test: {url}")


def schema_kind(schema):
    props = schema.get("properties", {})
    if "claims" in props:
        return "claims"
    if "memo_markdown" in props:
        return "memo"
    if "flags" in props:
        return "flags"
    if "tool" in props:
        return "choose_tool"
    if "label" in props:
        return "verdict"
    return "other"


class FakeClaude:
    """Replaces subprocess.run for `claude -p`. Set .responder(kind, prompt, model) -> structured output dict."""

    def __init__(self):
        self.calls = []
        self.responder = lambda kind, prompt, model: {}
        self.fail_times = 0
        self.cost = 0.001

    def run(self, cmd, input=None, **kw):
        assert cmd[:2] == ["claude", "-p"], cmd
        model = cmd[cmd.index("--model") + 1]
        schema = json.loads(cmd[cmd.index("--json-schema") + 1])
        kind = schema_kind(schema)
        self.calls.append({"kind": kind, "model": model, "prompt": input, "cmd": cmd, "schema": schema,
                           "env": kw.get("env")})
        if self.fail_times:
            self.fail_times -= 1
            return SimpleNamespace(returncode=1, stdout="", stderr="simulated failure")
        out = self.responder(kind, input, model)
        return SimpleNamespace(returncode=0, stderr="", stdout=json.dumps(
            {"structured_output": out, "usage": {"input_tokens": 10, "output_tokens": 5},
             "total_cost_usd": self.cost}))

    def kinds(self):
        return [c["kind"] for c in self.calls]

    def models_by_kind(self):
        out = {}
        for c in self.calls:
            out.setdefault(c["kind"], set()).add(c["model"])
        return out


def tool_use(name, inp, id_="tu1"):
    return SimpleNamespace(content=[SimpleNamespace(type="tool_use", name=name, input=inp, id=id_)])


def text_reply(t):
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=t)])
