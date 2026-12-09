"""Local web GUI for the pitch screener. Standard library only.

    python server.py            # then open http://localhost:8501

Serves web/index.html and runs the existing pipeline (python -m src.agent) as a subprocess per job,
so the GUI and the command line behave identically. Binds to 127.0.0.1 only.
"""
import base64
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass
WEB = ROOT / "web"
JOBS_DIR = ROOT / "outputs" / "web"
EXAMPLES = ROOT / "data" / "decks" / "original"
EXAMPLE_DIRS = [EXAMPLES, ROOT / "data" / "decks" / "altered"]  # altered decks (planted errors) are listed too
MAX_PDF = 100 * 1024 * 1024  # PDF bytes; the JSON body carries it base64-encoded
PORT = int(os.getenv("PORT", "8501"))
JOB_ID = re.compile(r"^[a-f0-9]{12}$")
CHECK_TYPES = {"trial", "efficacy", "enrolment", "competitor_landscape", "market"}

JOBS = {}  # id -> dict(status, started, log, proc)
LOCK = threading.Lock()


def clean_meta(m):
    """Whitelist and sanitise metadata coming from the browser."""
    out = {}
    for k in ("company", "deck_date", "round", "notes", "analyst", "thesis"):
        v = str(m.get(k) or "").strip()
        if v:
            out[k] = v[:20000] if k == "thesis" else v[:2000]
    if out.get("deck_date") and not re.match(r"^\d{4}-\d{2}$", out["deck_date"]):
        out.pop("deck_date")
    al = [str(a).strip()[:80] for a in (m.get("aliases") or []) if str(a).strip()]
    if al:
        out["aliases"] = al[:30]
    ct = [c for c in (m.get("check_types") or []) if c in CHECK_TYPES]
    if ct:
        out["check_types"] = ct
    return out


def engine_env(e):
    """Environment overrides for this job only. Keys are never written to disk."""
    env = dict(os.environ)
    backend = e.get("backend")
    if backend in ("claude_code", "api"):
        env["LLM_BACKEND"] = backend
    model = re.sub(r"[^A-Za-z0-9._:-]", "", str(e.get("model") or ""))[:80]
    if model:
        env["CLAUDE_CODE_MODEL" if backend == "claude_code" else "MODEL"] = model
    try:
        env["WORKERS"] = str(max(1, min(8, int(e.get("workers")))))
    except (TypeError, ValueError):
        pass
    if e.get("ncbi_email"):
        env["NCBI_EMAIL"] = str(e["ncbi_email"])[:200]
    if backend == "api" and e.get("api_key"):
        env["ANTHROPIC_API_KEY"] = str(e["api_key"]).strip()
    return env


def start_job(pdf_bytes, filename, meta, engine):
    jid = uuid.uuid4().hex[:12]
    jdir = JOBS_DIR / jid
    jdir.mkdir(parents=True, exist_ok=True)
    pdf = jdir / "deck.pdf"
    pdf.write_bytes(pdf_bytes)
    (jdir / "meta.json").write_text(json.dumps(meta, indent=2))
    cmd = [sys.executable, "-u", "-m", "src.agent", str(pdf), "--meta", str(jdir / "meta.json"),
           "--out", str(jdir / "out")]
    job = {"status": "running", "started": time.time(), "log": [], "name": filename}
    with LOCK:
        JOBS[jid] = job

    def run():
        try:
            proc = subprocess.Popen(cmd, cwd=ROOT, env=engine_env(engine), stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, bufsize=1)
            job["proc"] = proc
            for line in proc.stdout:
                job["log"].append(line.rstrip())
            proc.wait()
        except Exception as ex:  # could not even start
            job["log"].append(f"FAILED: {type(ex).__name__}: {ex}")
        job["finished"] = time.time()
        ok = (jdir / "out" / "summary.json").exists()
        job["status"] = "done" if ok else ("cancelled" if job.get("cancelled") else "failed")

    threading.Thread(target=run, daemon=True).start()
    return jid


SAVED_FILES = ("summary.json", "claims.json", "verdicts.json", "memo.md")


def saved_result(stem):
    """Latest finished command-line run for this deck (outputs/run<N>/<stem>), if any."""
    runs = sorted((ROOT / "outputs").glob(f"run*/{stem}/summary.json"),
                  key=lambda p: int(re.sub(r"\D", "", p.parent.parent.name) or 0), reverse=True)
    return runs[0].parent if runs else None


def load_saved(src, filename):
    """Create an already-finished job from saved results, so the browser shows them instantly."""
    import shutil
    jid = uuid.uuid4().hex[:12]
    out = JOBS_DIR / jid / "out"
    out.mkdir(parents=True, exist_ok=True)
    for n in SAVED_FILES:
        if (src / n).exists():
            shutil.copy2(src / n, out / n)
    now = time.time()
    with LOCK:
        JOBS[jid] = {"status": "done", "started": now, "finished": now, "name": filename,
                     "log": [f"Loaded saved results from {src.relative_to(ROOT)}",
                             "verifying...", "writing memo...", "done in 0 min (saved run)"]}
    return jid


def stage_of(log):
    text = "\n".join(log)
    if "done in" in text:
        return 4
    if "writing memo" in text:
        return 3
    if "verifying" in text:
        return 2
    return 1


def job_payload(jid):
    job = JOBS.get(jid)
    jdir = JOBS_DIR / jid
    if not job:
        # job from an earlier server session: report only if results are on disk
        if (jdir / "out" / "summary.json").exists():
            job = {"status": "done", "started": 0, "log": [], "finished": 0, "name": "deck.pdf"}
        else:
            return None
    res = {"id": jid, "status": job["status"], "stage": stage_of(job["log"]),
           "elapsed": round((job.get("finished") or time.time()) - job["started"], 1) if job["started"] else 0,
           "log": job["log"][-60:]}
    if job["status"] == "failed":
        errs = [l for l in job["log"] if "FAILED" in l or "Error" in l or "Traceback" in l]
        res["error"] = errs[-1] if errs else (job["log"][-1] if job["log"] else "The run stopped before producing results.")
    if job["status"] == "done":
        out = jdir / "out"
        rd = lambda n, d: json.loads((out / n).read_text()) if (out / n).exists() else d
        res["result"] = {"summary": rd("summary.json", {}), "claims": rd("claims.json", {}),
                         "verdicts": rd("verdicts.json", []),
                         "memo": (out / "memo.md").read_text() if (out / "memo.md").exists() else ""}
    return res


class Handler(BaseHTTPRequestHandler):
    server_version = "PitchScreener"

    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else (body if isinstance(body, str) else json.dumps(body)).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype + ("; charset=utf-8" if ctype.startswith("text") or "json" in ctype else ""))
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urlparse(self.path)
        path = u.path
        if path in ("/", "/index.html"):
            return self.send(200, (WEB / "index.html").read_bytes(), "text/html")
        if path == "/api/defaults":
            thesis = (ROOT / "context" / "fund_thesis.md").read_text()
            return self.send(200, {
                "thesis": thesis,
                "backend": os.getenv("LLM_BACKEND", "claude_code"),
                "has_api_key": bool(os.getenv("ANTHROPIC_API_KEY")),
                "ncbi_email": os.getenv("NCBI_EMAIL", ""),
                "workers": int(os.getenv("WORKERS", "3")),
                "examples": sorted({p.name for d in EXAMPLE_DIRS if d.exists() for p in d.glob("*.pdf")}),
            })
        m = re.match(r"^/api/jobs/([a-f0-9]{12})$", path)
        if m:
            p = job_payload(m.group(1))
            return self.send(200 if p else 404, p or {"error": "unknown job"})
        return self.send(404, {"error": "not found"})

    def do_POST(self):
        u = urlparse(self.path)
        m = re.match(r"^/api/jobs/([a-f0-9]{12})/cancel$", u.path)
        if m:
            job = JOBS.get(m.group(1))
            if job and job.get("proc") and job["status"] == "running":
                job["cancelled"] = True
                job["proc"].terminate()
            return self.send(200, {"ok": True})
        if u.path != "/api/screen":
            return self.send(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > MAX_PDF * 4 // 3 + 200_000:
            return self.send(400, {"error": "Attach a PDF under 100 MB."})
        try:
            body = json.loads(self.rfile.read(n))
        except ValueError:
            return self.send(400, {"error": "Bad request."})
        meta = clean_meta(body.get("meta") or {})
        engine = body.get("engine") or {}
        if body.get("example"):
            name = Path(str(body["example"])).name
            f = next((d / name for d in EXAMPLE_DIRS if (d / name).is_file()), EXAMPLES / name)
            if not f.is_file():
                return self.send(400, {"error": "Unknown example deck."})
            data, fname = f.read_bytes(), f.name
            saved = None if body.get("rerun") else saved_result(f.stem)
            if saved:
                return self.send(200, {"id": load_saved(saved, fname), "cached": True})
        else:
            try:
                data = base64.b64decode(body.get("pdf_b64") or "", validate=True)
            except ValueError:
                return self.send(400, {"error": "Could not read the uploaded file."})
            if not data.startswith(b"%PDF"):
                return self.send(400, {"error": "That file is not a PDF."})
            fname = Path(str(body.get("filename") or "deck.pdf")).name[:120]
        return self.send(200, {"id": start_job(data, fname, meta, engine)})


def main():
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Pitch Screener GUI → http://localhost:{PORT}   (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
