"""LitellmModel (with a fake litellm), the `pearl` CLI and the olas-ocb-agent REPL."""

import sys
import types

import pytest
from mock_connect.server import LLM_MECH

from olas_ocb_agent import cli, pearl_cli
from olas_ocb_agent.model import LitellmModel, ModelError, parse_spec

# ---- LitellmModel ------------------------------------------------------------------


class _BadRequest(Exception):
    pass


def _fake_litellm(tool_args='{"command": "ls"}', reject_stop=True):
    calls = []

    def chunk(text):
        return types.SimpleNamespace(choices=[types.SimpleNamespace(delta=types.SimpleNamespace(content=text))])

    def completion(**kw):
        calls.append(kw)
        if reject_stop and "stop" in kw:
            raise _BadRequest("stop not supported")
        return [chunk("hel"), chunk("lo"), types.SimpleNamespace(choices=[])]

    def builder(chunks, messages):
        tc = types.SimpleNamespace(id="c1", function=types.SimpleNamespace(name="bash", arguments=tool_args))
        msg = types.SimpleNamespace(tool_calls=[tc])
        usage = types.SimpleNamespace(model_dump=lambda: {"prompt_tokens": 3, "completion_tokens": 2})
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)], usage=usage)

    def cost(completion_response):
        raise KeyError("no price")

    mod = types.SimpleNamespace(
        completion=completion,
        stream_chunk_builder=builder,
        completion_cost=cost,
        exceptions=types.SimpleNamespace(BadRequestError=_BadRequest),
    )
    return mod, calls


def test_litellm_model_streams_tools_and_falls_back(monkeypatch):
    mod, calls = _fake_litellm()
    monkeypatch.setitem(sys.modules, "litellm", mod)
    seen = []
    m = LitellmModel.from_spec("openrouter/x?tools=1&provider=fireworks")
    out = m.query([{"role": "user", "content": "hi"}], on_token=seen.append)
    assert out["content"] == "hello" and seen == ["hel", "lo"] and out["cost"] == 0.0
    assert out["usage"]["prompt_tokens"] == 3
    assert out["tool_calls"][0]["command"] == "ls"
    assert "stop" not in calls[-1] and calls[-1]["extra_body"]["provider"]["only"] == ["fireworks"]
    assert calls[-1]["num_retries"] == 3  # a provider's 429 is retried, not a failed trial (OnchainBench)
    mod2, _ = _fake_litellm(tool_args="not json", reject_stop=False)
    monkeypatch.setitem(sys.modules, "litellm", mod2)
    assert LitellmModel("x").query([{"role": "user", "content": "hi"}])["tool_calls"][0]["command"] == ""


def test_litellm_reasoning_effort_is_sent_only_when_set(monkeypatch):
    mod, calls = _fake_litellm(reject_stop=False)
    monkeypatch.setitem(sys.modules, "litellm", mod)
    msgs = [{"role": "user", "content": "hi"}]
    LitellmModel.from_spec("openai/x").query(msgs)
    assert "reasoning_effort" not in calls[-1]  # the default request is unchanged
    for level in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
        LitellmModel.from_spec(f"openai/x?tools=1&reasoning_effort={level}").query(msgs)
        assert calls[-1]["reasoning_effort"] == level and calls[-1]["tools"]
    for bad in ("openai/x?reasoning_effort=ultra", "openai/x?reasoning_effort"):
        with pytest.raises(
            ValueError, match="reasoning_effort must be one of none, minimal, low, medium, high, xhigh, max"
        ):
            LitellmModel.from_spec(bad)


def test_parse_spec_options():
    assert parse_spec("m?tools=0&flag&provider=a") == ("m", {"tools": False, "flag": True, "provider": "a"})


# ---- the pearl CLI ---------------------------------------------------------------------


def test_pearl_cli_commands(connect_ws, mock, monkeypatch, capsys):
    monkeypatch.chdir(connect_ws)  # the real .mcp.json here points straight at the mock
    assert pearl_cli.main([]) == 0 and "pearl tools" in capsys.readouterr().out
    assert pearl_cli.main(["tools"]) == 0 and "wallet_info" in capsys.readouterr().out
    assert pearl_cli.main(["help", "safe_transaction"]) == 0 and "parameters" in capsys.readouterr().out
    assert pearl_cli.main(["help", "nope"]) == 2
    capsys.readouterr()
    assert pearl_cli.main(["help", "safe_transaction", "wallet_info"]) == 0  # several tools in one call
    out = capsys.readouterr().out
    assert "== safe_transaction ==" in out and "\n== wallet_info ==" in out and out.count("parameters:") == 2
    assert pearl_cli.main(["help", "wallet_info", "nope"]) == 2  # the known ones, and the unknown named
    cap = capsys.readouterr()
    assert "== wallet_info ==" in cap.out and "unknown tool 'nope'" in cap.err
    assert pearl_cli.main(["help"]) == 2 and "name a tool" in capsys.readouterr().err
    assert pearl_cli.main(["help", "wallet_info", "wallet_info"]) == 0  # a name given twice is shown once
    out = capsys.readouterr().out
    assert out.count("parameters:") == 1 and "==" not in out
    assert pearl_cli.main(["wallet_info"]) == 0 and '"eoa"' in capsys.readouterr().out
    assert pearl_cli.main(["mech_result", "request_id=x"]) == 1  # tool error
    assert pearl_cli.main(["safe_transaction", "--chain"]) == 1  # flag without a value
    assert pearl_cli.main(["safe_transaction", "oops"]) == 1  # not key=value
    monkeypatch.chdir(connect_ws.parent.parent)
    assert pearl_cli.main(["tools"]) == 1  # no .mcp.json anywhere up the tree


# ---- the olas-ocb-agent REPL ------------------------------------------------------------------


def test_console_ui_prints(capsys):
    ui = cli.console_ui()
    ui.on_token("t")
    ui.on_action("ls ")
    ui.on_observation({"output": "\n".join(str(i) for i in range(20)), "returncode": 1})
    ui.on_observation({"output": "", "returncode": 0})
    ui.on_info("i")
    out = capsys.readouterr().out
    assert "more lines" in out and "(rc=0)" in out and "$ ls" in out


def test_console_info_starts_on_its_own_line_after_a_streamed_reply(capsys):
    ui = cli.console_ui()
    ui.on_token("4")  # a single-chunk reply, streamed without a trailing newline
    ui.on_info("DONE")
    out = capsys.readouterr().out
    assert "4DONE" not in out and "\n" in out.split("4", 1)[1].split("DONE", 1)[0]


def test_console_lines_start_without_a_blank_line_when_nothing_streamed(capsys):
    ui = cli.console_ui(color=False)
    ui.on_info("compacted")  # before any reply has streamed: no stray empty line
    ui.on_token("done\n")  # a reply that ends its own line
    ui.on_action("ls")
    assert capsys.readouterr().out == "compacted\ndone\n$ ls\n"


def test_cli_main_paths(connect_ws, mock, monkeypatch, capsys):
    monkeypatch.setattr(cli, "discover_connect_workspace", lambda: None)
    assert cli.main([]) == 2
    mock.s.llm_backend = lambda msgs: "DONE: hi there"
    mock.s.prepaid = 10**18
    args = ["--dir", str(connect_ws), "--model", f"connect:chat@{LLM_MECH}", "--sandbox", "none"]
    assert cli.main([*args, "-p", "hello"]) == 0
    replies = iter(["", "/cost", "/compact", "chat", "boom", "stop", "/exit"])
    monkeypatch.setattr("builtins.input", lambda *a: next(replies))
    real_send = cli.build.__globals__["Agent"].send

    def send(self, text, ui=None):
        if text == "boom":
            raise ModelError("budget\x1b[2J exhausted")
        if text == "stop":
            raise KeyboardInterrupt
        return real_send(self, text, ui)

    monkeypatch.setattr(cli.build.__globals__["Agent"], "send", send)
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert "model: " in out and "[model] budget [2J exhausted" in out and "[interrupted]" in out
    monkeypatch.setattr("builtins.input", lambda *a: (_ for _ in ()).throw(EOFError()))
    assert cli.main(args) == 0  # end of input ends the REPL


def test_headless_model_error_exits_cleanly(connect_ws, mock, monkeypatch, capsys):
    class Broken:
        def query(self, messages, on_token=None):
            raise ModelError("budget\x1b[2J exhausted")

    real = cli.build
    monkeypatch.setattr(cli, "build", lambda *a, **k: real(*a, **{**k, "model": Broken()}))
    assert cli.main(["--dir", str(connect_ws), "--sandbox", "none", "-p", "hi"]) == 1
    assert "[model] budget [2J exhausted" in capsys.readouterr().err


def test_litellm_model_prefers_what_openrouter_billed(monkeypatch):
    from olas_ocb_agent.model import billed_cost

    mod, calls = _fake_litellm(reject_stop=False)
    billed = types.SimpleNamespace(choices=[], usage=types.SimpleNamespace(cost=0.0042, prompt_tokens=3))
    mod.completion = lambda **kw: (calls.append(kw), [billed])[1]
    monkeypatch.setitem(sys.modules, "litellm", mod)
    out = LitellmModel.from_spec("openrouter/x?provider=fireworks").query([{"role": "user", "content": "hi"}])
    assert out["cost"] == 0.0042 and out["cost_source"] == "billed"
    assert calls[-1]["extra_body"] == {
        "provider": {"only": ["fireworks"], "allow_fallbacks": False},
        "usage": {"include": True},
    }
    mod2, _ = _fake_litellm(reject_stop=False)  # no charge in the stream: the token estimate (here unpriced: 0)
    monkeypatch.setitem(sys.modules, "litellm", mod2)
    est = LitellmModel("anthropic/x").query([{"role": "user", "content": "hi"}])
    assert est["cost"] == 0.0 and est["cost_source"] == "estimate"
    extra = types.SimpleNamespace(usage=types.SimpleNamespace(model_extra={"cost": 0.5}))
    assert billed_cost([extra, types.SimpleNamespace(usage=None)]) == 0.5
    assert billed_cost([types.SimpleNamespace(usage=types.SimpleNamespace(model_extra=None))]) is None
