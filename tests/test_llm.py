"""Model access layer: the `claude -p` backend (emulated tool use), the API backend, and .env loading."""
import base64
import os
import sys
from types import SimpleNamespace

import pytest

from src import env, llm

SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
MSG = [{"role": "user", "content": "hi"}]


def arg(cmd, flag):
    return cmd[cmd.index(flag) + 1]


def test_forced_call_sends_schema_system_prompt_and_main_model(fake_claude):
    fake_claude.responder = lambda k, p, m: {"a": 1}
    assert llm.structured(MSG, "rec", SCHEMA, "desc", system="SYS") == {"a": 1}
    cmd = fake_claude.calls[0]["cmd"]
    assert arg(cmd, "--model") == "sonnet"
    assert fake_claude.calls[0]["schema"] == SCHEMA
    assert arg(cmd, "--system-prompt") == "SYS"
    assert arg(cmd, "--tools") == ""                     # no Claude Code tools without images
    assert "--strict-mcp-config" in cmd and "--no-session-persistence" in cmd


def test_per_call_model_override(fake_claude):
    fake_claude.responder = lambda k, p, m: {"a": 1}
    llm.structured(MSG, "rec", SCHEMA, "desc", model="haiku")
    assert arg(fake_claude.calls[0]["cmd"], "--model") == "haiku"


def test_auto_tool_choice_is_emulated_as_a_json_choice(fake_claude):
    tools = [{"name": "t1", "description": "d1", "input_schema": {"type": "object"}},
             {"name": "t2", "description": "d2", "input_schema": {"type": "object"}}]
    fake_claude.responder = lambda k, p, m: {"tool": "t2", "input": {"x": 1}}
    resp = llm.call(MSG, tools=tools, tool_choice={"type": "auto"})
    block = resp.content[0]
    assert (block.type, block.name, block.input) == ("tool_use", "t2", {"x": 1})
    assert fake_claude.calls[0]["schema"]["properties"]["tool"]["enum"] == ["t1", "t2"]
    assert "AVAILABLE TOOLS" in fake_claude.calls[0]["prompt"]


def test_transcript_carries_prior_tool_calls_and_results(fake_claude):
    fake_claude.responder = lambda k, p, m: {"a": 1}
    msgs = [{"role": "user", "content": "check"},
            {"role": "assistant", "content": [SimpleNamespace(type="tool_use", name="get_trial",
                                                              input={"nct_id": "NCT1"}, id="x")]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "x", "content": '{"found": true}'}]}]
    llm.structured(msgs, "rec", SCHEMA, "desc")
    p = fake_claude.calls[0]["prompt"]
    assert "called tool `get_trial`" in p and 'TOOL RESULT:\n{"found": true}' in p


def _png_b64(tail):
    return "A" * 5000 + tail * 100


def test_images_are_saved_and_read_tool_enabled(fake_claude):
    fake_claude.responder = lambda k, p, m: {"a": 1}
    img = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _png_b64("B")}}
    llm.structured([{"role": "user", "content": [img, {"type": "text", "text": "read"}]}], "rec", SCHEMA, "d")
    cmd, prompt = fake_claude.calls[0]["cmd"], fake_claude.calls[0]["prompt"]
    assert arg(cmd, "--tools") == "Read" and "--allowedTools" in cmd
    saved = list(llm.IMG_DIR.glob("*.png"))
    assert len(saved) == 1 and str(saved[0]) in prompt


def test_image_files_do_not_collide_on_shared_prefix():
    """Regression: names used to hash only the first 4 KB, so slides sharing a template header could collide."""
    a = llm._save_image({"source": {"data": _png_b64("B")}})
    b = llm._save_image({"source": {"data": _png_b64("C")}})
    assert a != b
    assert base64.standard_b64decode(_png_b64("C")) == b.read_bytes()


def test_cli_retries_then_succeeds(fake_claude):
    fake_claude.fail_times = 2
    fake_claude.responder = lambda k, p, m: {"a": 1}
    assert llm.structured(MSG, "rec", SCHEMA, "d") == {"a": 1}
    assert len(fake_claude.calls) == 3


def test_cli_gives_up_after_retries(fake_claude):
    fake_claude.fail_times = 99
    with pytest.raises(RuntimeError, match="failed after retries"):
        llm.structured(MSG, "rec", SCHEMA, "d")


def test_api_key_is_not_passed_to_claude_cli(fake_claude, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    fake_claude.responder = lambda k, p, m: {"a": 1}
    llm.structured(MSG, "rec", SCHEMA, "d")
    assert "ANTHROPIC_API_KEY" not in fake_claude.calls[0]["env"]


def test_usage_accumulates_cli_cost(fake_claude):
    fake_claude.responder = lambda k, p, m: {"a": 1}
    llm.structured(MSG, "rec", SCHEMA, "d")
    llm.structured(MSG, "rec", SCHEMA, "d")
    u = llm.usage_summary()
    assert u["calls"] == 2 and u["cost_usd"] == pytest.approx(0.002)
    assert u["input_tokens"] == 20 and u["output_tokens"] == 10


def test_extract_model_follows_backend(monkeypatch):
    assert llm.extract_model() == "haiku"
    monkeypatch.setattr(llm, "BACKEND", "api")
    assert llm.extract_model() == "claude-haiku-5-5"
    monkeypatch.setattr(llm, "EXTRACT_MODEL", "")
    assert llm.extract_model() is None          # empty setting = use the main model


def test_api_backend_uses_override_and_temperature_zero(monkeypatch):
    seen = {}

    class Messages:
        def create(self, **kw):
            seen.update(kw)
            return SimpleNamespace(content=[SimpleNamespace(type="tool_use", name="rec", input={"a": 1}, id="1")],
                                   usage=SimpleNamespace(input_tokens=3, output_tokens=2))
    monkeypatch.setattr(llm, "BACKEND", "api")
    monkeypatch.setattr(llm, "_client", SimpleNamespace(messages=Messages()))
    assert llm.structured(MSG, "rec", SCHEMA, "d", model="claude-haiku-5-5") == {"a": 1}
    assert seen["model"] == "claude-haiku-5-5" and seen["temperature"] == 0
    assert seen["tool_choice"] == {"type": "tool", "name": "rec"}
    llm.structured(MSG, "rec", SCHEMA, "d")
    assert seen["model"] == "claude-sonnet-5-5"


def test_env_loader_works_without_python_dotenv(monkeypatch, tmp_path):
    f = tmp_path / ".env"
    f.write_text("# comment\nPS_TEST_A=1\nPS_TEST_B='two'\n\nPS_TEST_C=fromfile\nnot a setting\n")
    monkeypatch.setattr(env, "ENV_FILE", f)
    monkeypatch.setitem(sys.modules, "dotenv", None)       # simulate python-dotenv not installed
    monkeypatch.setenv("PS_TEST_C", "real")
    try:
        env.load()
        assert os.environ["PS_TEST_A"] == "1"
        assert os.environ["PS_TEST_B"] == "two"
        assert os.environ["PS_TEST_C"] == "real", "a real environment variable must win over .env"
    finally:
        os.environ.pop("PS_TEST_A", None)
        os.environ.pop("PS_TEST_B", None)


# ---------- failure paths (second review) ----------

def test_cli_timeout_is_retried(monkeypatch, fake_claude):
    import subprocess as sp
    fake_claude.responder = lambda k, p, m: {"a": 1}
    real, n = fake_claude.run, {"timeouts": 0}

    def run(cmd, **kw):
        if n["timeouts"] < 1:
            n["timeouts"] += 1
            raise sp.TimeoutExpired(cmd, 300)
        return real(cmd, **kw)
    monkeypatch.setattr(sp, "run", run)
    assert llm.structured(MSG, "rec", SCHEMA, "d") == {"a": 1}


def test_cli_garbage_output_is_retried(monkeypatch, fake_claude):
    import subprocess as sp
    fake_claude.responder = lambda k, p, m: {"a": 1}
    real, n = fake_claude.run, {"bad": 0}

    def run(cmd, **kw):
        if n["bad"] < 1:
            n["bad"] += 1
            return SimpleNamespace(returncode=0, stdout="not json at all", stderr="")
        return real(cmd, **kw)
    monkeypatch.setattr(sp, "run", run)
    assert llm.structured(MSG, "rec", SCHEMA, "d") == {"a": 1}


@pytest.mark.parametrize("result,expected", [
    ('```json\n{"a": 1}\n```', {"a": 1}),            # fenced JSON in the text result
    ('Here you go: {"a": 2} hope that helps', {"a": 2}),
    ('{"a": 3}', {"a": 3}),
])
def test_parse_json_falls_back_to_text_result(result, expected):
    """If claude -p ever answers in text instead of structured_output, the JSON must still be recovered."""
    assert llm._parse_json({"result": result}) == expected


def test_parse_json_rejects_non_json():
    with pytest.raises(ValueError, match="Could not parse JSON"):
        llm._parse_json({"result": "I cannot help with that."})


def test_plain_text_call_without_tools(fake_claude):
    fake_claude.responder = lambda k, p, m: {"text": "hello"}
    resp = llm.call(MSG)
    assert resp.content[0].type == "text" and resp.content[0].text == "hello"


def _api(monkeypatch, create):
    monkeypatch.setattr(llm, "BACKEND", "api")
    monkeypatch.setattr(llm, "_client", SimpleNamespace(messages=SimpleNamespace(create=create)))


def _api_ok(**kw):
    return SimpleNamespace(content=[SimpleNamespace(type="tool_use", name="rec", input={"a": 1}, id="1")],
                           usage=SimpleNamespace(input_tokens=1, output_tokens=1))


def test_api_retries_connection_errors_and_passes_system(monkeypatch):
    import anthropic
    import httpx
    calls = []

    def create(**kw):
        calls.append(kw)
        if len(calls) == 1:
            raise anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com"))
        return _api_ok()
    _api(monkeypatch, create)
    assert llm.structured(MSG, "rec", SCHEMA, "d", system="SYS") == {"a": 1}
    assert len(calls) == 2 and calls[1]["system"] == "SYS"


def test_api_does_not_retry_client_errors(monkeypatch):
    import anthropic
    import httpx
    calls = []

    def create(**kw):
        calls.append(kw)
        req = httpx.Request("POST", "https://api.anthropic.com")
        raise anthropic.BadRequestError("bad", response=httpx.Response(400, request=req), body=None)
    _api(monkeypatch, create)
    with pytest.raises(anthropic.BadRequestError):
        llm.structured(MSG, "rec", SCHEMA, "d")
    assert len(calls) == 1


def test_structured_raises_when_model_returns_no_tool_use(monkeypatch):
    _api(monkeypatch, lambda **kw: SimpleNamespace(content=[SimpleNamespace(type="text", text="no")],
                                                   usage=SimpleNamespace(input_tokens=1, output_tokens=1)))
    with pytest.raises(ValueError, match="did not return structured output"):
        llm.structured(MSG, "rec", SCHEMA, "d")


def test_env_loader_prefers_python_dotenv_when_installed(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setitem(sys.modules, "dotenv", SimpleNamespace(load_dotenv=seen.append))
    monkeypatch.setattr(env, "ENV_FILE", tmp_path / ".env")
    env.load()
    assert seen == [tmp_path / ".env"]


def test_invalid_tool_choice_becomes_text_not_a_crash(fake_claude, monkeypatch):
    tools = [{"name": "t1", "description": "d", "input_schema": {"type": "object"}}]
    fake_claude.responder = lambda k, p, m: {"input": {}}           # no 'tool' key
    resp = llm.call(MSG, tools=tools, tool_choice={"type": "auto"})
    assert resp.content[0].type == "text"
