"""Model access with two interchangeable backends.

LLM_BACKEND=claude_code (default): every model call runs `claude -p` (Claude Code in print mode),
    signed in with your own Claude account (e.g. MIT Sloan Enterprise). No API key or credits needed.
LLM_BACKEND=api: the Anthropic API with ANTHROPIC_API_KEY.

Both expose the same call() / structured() interface, so the rest of the code doesn't care which is used.
In claude_code mode, tool use is emulated: the model returns {"tool": ..., "input": {...}} as validated JSON,
and our Python code runs the tool, exactly as with the API's native tool use.
"""
import base64
import hashlib
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from . import env  # noqa: F401  (loads .env, with or without python-dotenv)

ROOT = Path(__file__).resolve().parent.parent
BACKEND = os.getenv("LLM_BACKEND", "claude_code").strip()
MODEL = os.getenv("MODEL", "claude-sonnet-5-5")
CLI_MODEL = os.getenv("CLAUDE_CODE_MODEL", "sonnet")
# Cheaper model for slide extraction only (the verifier and memo writer keep MODEL / CLI_MODEL).
# Leave these empty to use the main model everywhere.
EXTRACT_MODEL = os.getenv("EXTRACT_MODEL", "").strip()                    # API backend, e.g. claude-haiku-5-5
CLI_EXTRACT_MODEL = os.getenv("CLAUDE_CODE_EXTRACT_MODEL", "").strip()    # claude_code backend, e.g. haiku


def extract_model():
    """The model override for slide extraction on the active backend (None = use the main model)."""
    return (EXTRACT_MODEL if BACKEND == "api" else CLI_EXTRACT_MODEL) or None


CLI_TIMEOUT = int(os.getenv("CLAUDE_CODE_TIMEOUT", "300"))
PRICE_IN = float(os.getenv("PRICE_INPUT_PER_MTOK", "0") or 0)
PRICE_OUT = float(os.getenv("PRICE_OUTPUT_PER_MTOK", "0") or 0)
IMG_DIR = ROOT / "outputs" / "_llm_images"

_lock = threading.Lock()
USAGE = {"input_tokens": 0, "output_tokens": 0, "calls": 0, "cli_cost_usd": 0.0}


def reset_usage():
    with _lock:
        USAGE.update(input_tokens=0, output_tokens=0, calls=0, cli_cost_usd=0.0)


def usage_summary():
    cost = USAGE["input_tokens"] / 1e6 * PRICE_IN + USAGE["output_tokens"] / 1e6 * PRICE_OUT
    if BACKEND == "claude_code":
        cost = USAGE["cli_cost_usd"]  # Claude Code's own estimate of the API-equivalent cost
    return {**USAGE, "backend": BACKEND, "cost_usd": round(cost, 4)}


def _track(inp, out, cli_cost=0.0):
    with _lock:
        USAGE["input_tokens"] += inp or 0
        USAGE["output_tokens"] += out or 0
        USAGE["calls"] += 1
        USAGE["cli_cost_usd"] += cli_cost or 0.0


# =====================================================================
# Backend 1: Anthropic API
# =====================================================================
_client = None


def _api_call(messages, system, tools, tool_choice, max_tokens, retries=4, model=None):
    global _client
    import anthropic
    if _client is None:
        _client = anthropic.Anthropic()
    kwargs = dict(model=model or MODEL, max_tokens=max_tokens, temperature=0, messages=messages)
    if system:
        kwargs["system"] = system
    if tools:
        kwargs["tools"] = tools
    if tool_choice:
        kwargs["tool_choice"] = tool_choice
    for attempt in range(retries):
        try:
            resp = _client.messages.create(**kwargs)
            _track(resp.usage.input_tokens, resp.usage.output_tokens)
            return resp
        except (anthropic.RateLimitError, anthropic.APIStatusError, anthropic.APIConnectionError) as e:
            status = getattr(e, "status_code", None)
            if status is not None and status < 500 and status != 429:
                raise
            wait = 2 ** attempt * 5
            print(f"  API error ({e.__class__.__name__}); retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError("API call failed after retries")


# =====================================================================
# Backend 2: Claude Code (claude -p)
# =====================================================================

def _save_image(block):
    data = block["source"]["data"]
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    # Hash the WHOLE image: two slides sharing a template header can have identical first bytes, and a
    # collision would make the model read the wrong slide.
    p = IMG_DIR / (hashlib.sha1(data.encode()).hexdigest()[:16] + ".png")
    if not p.exists():
        p.write_bytes(base64.standard_b64decode(data))
    return p


def _blocks(content):
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    out = []
    for b in content:
        out.append(b if isinstance(b, dict) else
                   {"type": b.type, **({"text": b.text} if b.type == "text" else
                                       {"name": b.name, "input": b.input, "id": b.id})})
    return out


def _transcript(messages):
    """Flatten an API-style message list into one prompt. Returns (prompt, image_paths)."""
    parts, images = [], []
    for m in messages:
        role = "USER" if m["role"] == "user" else "ASSISTANT"
        lines = []
        for b in _blocks(m["content"]):
            t = b.get("type")
            if t == "text":
                lines.append(b["text"])
            elif t == "image":
                p = _save_image(b)
                images.append(p)
                lines.append(f"[Image: use the Read tool to view {p}]")
            elif t == "tool_use":
                lines.append(f"(called tool `{b['name']}` with input {json.dumps(b['input'])})")
            elif t == "tool_result":
                lines.append(f"TOOL RESULT:\n{b['content']}")
        parts.append(f"### {role}\n" + "\n".join(lines))
    return "\n\n".join(parts), images


def _run_cli(prompt, system, schema, use_read, retries=4, model=None):
    cmd = ["claude", "-p", "--output-format", "json", "--model", model or CLI_MODEL,
           "--no-session-persistence", "--json-schema", json.dumps(schema),
           "--system-prompt", system or "You are a careful assistant. Answer only with the requested JSON.",
           "--tools", "Read" if use_read else "",
           # Ignore any MCP servers / skills configured in the user's own Claude Code, so the model can only
           # use the lookup tools this project provides (returned as JSON and run by our Python code).
           "--strict-mcp-config", "--disable-slash-commands"]
    if use_read:
        cmd += ["--allowedTools", "Read"]
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}  # use your Claude login, not a key
    last = ""
    for attempt in range(retries):
        try:
            r = subprocess.run(cmd, input=prompt, capture_output=True, text=True,
                               timeout=CLI_TIMEOUT, cwd=ROOT, env=env)
        except subprocess.TimeoutExpired:
            last = "timeout"
            print(f"  claude -p timed out; retrying ({attempt + 1}/{retries})")
            continue
        out = (r.stdout or "").strip()
        try:
            data = json.loads(out.splitlines()[-1]) if out else {}
        except json.JSONDecodeError:
            data = {}
        if r.returncode == 0 and data and not data.get("is_error"):
            u = data.get("usage") or {}
            _track(u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0)
                   + u.get("cache_creation_input_tokens", 0), u.get("output_tokens", 0),
                   data.get("total_cost_usd", 0.0))
            return data
        last = (data.get("result") if data else None) or r.stderr.strip() or out
        limited = any(w in str(last).lower() for w in ("limit", "rate", "overloaded", "429", "529"))
        wait = 60 * (attempt + 1) if limited else 5 * 2 ** attempt
        print(f"  claude -p failed ({str(last)[:160]}); retrying in {wait}s")
        time.sleep(wait)
    raise RuntimeError(f"claude -p failed after retries: {str(last)[:500]}")


def _parse_json(data):
    if isinstance(data.get("structured_output"), dict):
        return data["structured_output"]
    txt = data.get("result") or ""
    txt = re.sub(r"^```(?:json)?|```$", "", txt.strip(), flags=re.M).strip()
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", txt, re.S)
        if m:
            return json.loads(m.group(0))
    raise ValueError(f"Could not parse JSON from Claude Code output: {txt[:300]}")


def _cli_call(messages, system, tools, tool_choice, max_tokens, model=None):
    prompt, images = _transcript(messages)
    forced = tool_choice.get("name") if tool_choice and tool_choice.get("type") == "tool" else None
    if forced:
        tool = next(t for t in tools if t["name"] == forced)
        schema = tool["input_schema"]
        prompt += (f"\n\n### INSTRUCTIONS\nRespond with the input for `{forced}` ({tool['description']}) "
                   f"as JSON matching the schema.")
        if images:
            prompt += " First use the Read tool to view every image referenced above."
        data = _run_cli(prompt, system, schema, bool(images), model=model)
        inp = _parse_json(data)
        content = [SimpleNamespace(type="tool_use", name=forced, input=inp, id=f"tu_{time.time_ns()}")]
    elif tools:
        names = [t["name"] for t in tools]
        catalogue = "\n".join(f"- `{t['name']}`: {t['description']}\n  input schema: {json.dumps(t['input_schema'])}"
                              for t in tools)
        schema = {"type": "object", "properties": {
            "tool": {"type": "string", "enum": names},
            "input": {"type": "object", "description": "Arguments for the tool, matching its input schema"}},
            "required": ["tool", "input"]}
        prompt += (f"\n\n### AVAILABLE TOOLS\n{catalogue}\n\n### INSTRUCTIONS\nYou have NO tools of your own and no web "
                   f"access. The ONLY way to look something up is to choose one of the tools above: return "
                   f"{{\"tool\": <name>, \"input\": {{...}}}} as JSON and the system will run it and show you the result "
                   f"in the next turn. Choose exactly ONE tool now.")
        data = _run_cli(prompt, system, schema, bool(images), model=model)
        out = _parse_json(data)
        if out.get("tool") in names:
            inp = out.get("input")
            content = [SimpleNamespace(type="tool_use", name=out["tool"], input=inp if isinstance(inp, dict) else {},
                                       id=f"tu_{time.time_ns()}")]
        else:  # no valid choice: return as text so the caller can ask again instead of crashing
            content = [SimpleNamespace(type="text", text=json.dumps(out)[:500])]
    else:
        schema = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}
        data = _run_cli(prompt + "\n\nReturn your answer as {\"text\": ...}.", system, schema, bool(images),
                        model=model)
        content = [SimpleNamespace(type="text", text=_parse_json(data).get("text", ""))]
    return SimpleNamespace(content=content, usage=SimpleNamespace(input_tokens=0, output_tokens=0))


# =====================================================================
# Public interface
# =====================================================================

def call(messages, system=None, tools=None, tool_choice=None, max_tokens=4096, model=None):
    """model: optional override for this call only (API model id, or claude_code alias like 'haiku')."""
    if BACKEND == "api":
        return _api_call(messages, system, tools, tool_choice, max_tokens, model=model)
    return _cli_call(messages, system, tools, tool_choice, max_tokens, model=model)


def structured(messages, schema_name, schema, description, system=None, max_tokens=4096, model=None):
    """Force a JSON answer matching `schema`."""
    tool = {"name": schema_name, "description": description, "input_schema": schema}
    resp = call(messages, system=system, tools=[tool],
                tool_choice={"type": "tool", "name": schema_name}, max_tokens=max_tokens, model=model)
    for block in resp.content:
        if block.type == "tool_use":
            return block.input
    raise ValueError("Model did not return structured output")
