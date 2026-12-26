"""What the user sees and controls. Readable approvals and /cost, refusals on screen, nobody-answered vs
declined, resume recaps and session listings, one-line errors, the kept tail of a cut reply, the brief protected in
plain folders, and ~/.operate and the user's caches closed as a whole."""

import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
from mock_connect.server import USDC

from olas_ocb_agent import __version__, cli, sandbox
from olas_ocb_agent.agent import COST_LIMIT, Agent, AgentConfig, Session, count_turns
from olas_ocb_agent.caps import PROBE_TTL_S, auto_native_cap, session_tokens
from olas_ocb_agent.chains import fmt_amount, fmt_usd, native_symbol, parse_prices
from olas_ocb_agent.connect_client import ConnectClient
from olas_ocb_agent.model import LitellmModel, ModelError, ScriptedModel
from olas_ocb_agent.policy import Policy, SessionCaps, summarize
from olas_ocb_agent.runtime import SessionNotFound, build, list_sessions, session_started, token_lookup
from olas_ocb_agent.shell import PersistentShell
from olas_ocb_agent.workspace import Workspace, build_system_prompt

SEATBELT = shutil.which("sandbox-exec") is not None
BWRAP = shutil.which("bwrap") is not None and platform.system() == "Linux"


# ---- the cut tail of a reply is kept on the record, not in the model's context --------------------------------


def test_the_dropped_tail_is_saved_on_the_message_but_never_sent_to_the_model(tmp_path):
    seen = []

    class Record(ScriptedModel):
        def query(self, messages, on_token=None):
            seen.append(messages)
            return super().query(messages, on_token)

    sh = PersistentShell(str(tmp_path), timeout=10)
    sess = Session.new(tmp_path / "s")
    reply = "```bash\necho a\n```\n<output>made up</output>\nrm -rf build"
    a = Agent(model=Record([reply, "done"]), shell=sh, system_prompt="s", session=sess)
    assert a.send("go") == "done"
    saved = [json.loads(x)["message"] for x in sess.path.read_text().splitlines() if '"message"' in x]
    cut = next(m for m in saved if m.get("dropped"))
    assert cut["content"] == "```bash\necho a\n```" and cut["dropped"] == "\n<output>made up</output>\nrm -rf build"
    assert all("dropped" not in m for m in seen[-1])  # the model gets the cut reply only, as before
    assert any(m["content"] == "```bash\necho a\n```" for m in seen[-1])
    b = Agent.resume(sess, Record(["ok"]), sh, "s")  # resumed: still recorded, still not sent
    b.send("again")
    assert all("dropped" not in m for m in seen[-1]) and any(m.get("dropped") for m in b.messages)
    sh.close()


# ---- session limit, turns, recap, listing ---------------------------------------------------------------------


def test_the_cost_limit_says_the_session_has_ended_and_what_to_do():
    class Paid(ScriptedModel):
        def query(self, messages, on_token=None):
            return {**super().query(messages, on_token), "cost": 0.5}

    shell = type("Sh", (), {"run": lambda self, c: {"output": "", "returncode": 0}, "cwd": "/"})()
    a = Agent(
        model=Paid(["```bash\ntrue\n```"] * 5), shell=shell, system_prompt="s", config=AgentConfig(cost_limit=1.0)
    )
    out = a.send("go")
    assert out == COST_LIMIT.format(limit=1.0, cost=1.0) and a.n_calls == 2  # the crossing call's command ran
    assert "can't go on at this limit" in out and "Start a new session" in out and "higher --cost-limit" in out


def test_turns_and_the_last_request_survive_resume_and_old_sessions_are_counted(tmp_path):
    sh = PersistentShell(str(tmp_path), timeout=10)
    sess = Session.new(tmp_path / "s")
    a = Agent(model=ScriptedModel(["```bash\ntrue\n```", "one", "two"]), shell=sh, system_prompt="s", session=sess)
    a.send("first")
    a.send("second\nrequest")
    b = Agent.resume(sess, ScriptedModel([]), sh, "s")
    assert (b.n_turns, b.last_request) == (2, "second\nrequest")
    msgs = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "q"},
        {"role": "user", "content": "<returncode>0</returncode>"},
        {"role": "user", "content": "[Summary of the earlier conversation]\nx"},
    ]
    assert count_turns(msgs) == 1  # an older saved session has no turn count: counted from its messages
    sh.close()


def test_list_sessions_and_their_start_times(tmp_path):
    sdir = tmp_path / "sessions"
    sess = Session.new(sdir)
    sess.append({"type": "message", "message": {"role": "user", "content": "hello"}})
    sess.append({"type": "state", "state": {"cost": 0.25, "model_usd": 0.05, "n_calls": 3, "last_request": "hi"}})
    (sdir / "broken.jsonl").write_text("{not json\n")  # unreadable: left out, not a crash
    rows = list_sessions(tmp_path, sdir)
    assert len(rows) == 1 and rows[0]["id"] == sess.id
    assert rows[0]["turns"] == 1 and rows[0]["model_calls"] == 3 and rows[0]["usd"] == pytest.approx(0.30)
    assert session_started("20261116-101500-ab12cd") == "2026-11-16 10:15"
    assert session_started("odd") == "?" and session_started("2026111x-101500-ab") == "?"


# ---- readable approvals ---------------------------------------------------------------------------------------


def test_amounts_read_like_money():
    assert fmt_amount(5 * 10**17, 18, "xDAI", 1.0) == "0.5 xDAI (about $0.50)"
    assert fmt_amount(10**18, 18, "ETH", 3000.0) == "1 ETH (about $3,000.00)"
    assert fmt_amount(0, 18, "ETH") == "0 ETH" and fmt_amount(2**256 - 1, 0, "X").startswith("1157920892373161954")
    assert fmt_usd(0.001) == "$0.0010" and fmt_usd(1e-9) == "<$0.0001" and fmt_usd(-0.5) == "-$0.50"
    assert native_symbol("gnosis") == "xDAI" and native_symbol("mychain") == "native"
    with pytest.raises(ValueError, match=r"like gnosis=1\.0"):
        parse_prices(["gnosis=cheap"])


def test_the_agents_reason_is_one_bounded_line_without_terminal_escapes():
    from olas_ocb_agent.policy import REASON_MAX, clean_reason

    assert clean_reason(None) == "" and clean_reason("  ") == ""
    assert clean_reason("pay\nthe\tmech\x07 \x1b[2J\x1b[31mnow\x1b[0m") == "pay the mech now"
    assert clean_reason("a\x1b]0;title\x07b \x9b31mc ‮evil") == "ab c evil"  # OSC, C1 CSI, bidi override
    long = clean_reason("x" * 500)
    assert len(long) == REASON_MAX and long.endswith("...")


def test_the_approval_prompt_shows_the_reason_pearl_sends(connect_ws, mock, monkeypatch, capsys):
    from mock_connect.server import EOA

    from olas_ocb_agent import pearl_cli

    asked = []
    rt = build(
        connect_ws, model=ScriptedModel([]), approval="ask", approver=lambda s: asked.append(s) or True, sandbox="none"
    )
    sent = []
    real = rt.broker.upstream.call_tool_raw
    monkeypatch.setattr(rt.broker.upstream, "call_tool_raw", lambda *a, **k: sent.append((a, k)) or real(*a, **k))
    try:
        monkeypatch.chdir(rt.workspace.agent_dir)  # the agent's shim .mcp.json: through the broker
        call = ["safe_transaction", "chain=gnosis", f"target={EOA}", "value=1"]
        assert pearl_cli.main([*call, "--reason", "top up\nthe EOA \x1b[31mfor gas"]) == 0
        assert asked[-1].endswith('\n  agent\'s note (unverified): "top up the EOA for gas"')  # its own line, quoted
        assert pearl_cli.main([*call[:-1], "value=2", "--reason=refill"]) == 0
        assert asked[-1].endswith('\n  agent\'s note (unverified): "refill"') and asked[-1].count("\n") == 1
        assert pearl_cli.main([*call[:-1], "value=3"]) == 0  # no reason given: none shown
        assert "agent's note" not in asked[-1] and "\n" not in asked[-1]
        assert [k for _, k in sent] == [{}, {}, {}] and all("reason" not in json.dumps(a) for a, _ in sent)
    finally:
        rt.close()
    assert pearl_cli.pop_flag(["a=1", "--reason"], "--reason") == (["a=1", "--reason"], None)  # no text: refused later
    assert "--reason '<why>'" in build_system_prompt(Workspace.open(connect_ws), sandbox.SEATBELT, 120)  # the brief


def test_the_approval_prompt_shows_tokens_usd_and_the_session_caps():
    asked = []
    caps = SessionCaps(native_per_session=10**17, tokens_per_session={USDC: 5_000_000}, mech_per_request=10**4)
    p = Policy(
        mode="ask",
        caps=caps,
        token_capped=True,
        approver=lambda s: asked.append(s) or True,
        default_chain="gnosis",
        token_lookup=lambda chain, token: (6, "USDC", 1.0),
        mech_asset_lookup=lambda chain, mech: (6, 1.0, "USDC"),
    )
    target = "0x" + "ab" * 20
    assert p.check("safe_transaction", {"target": target, "value": 10**16}).allowed
    assert "on gnosis: to 0x" in asked[-1] and "value 0.01 xDAI (about $0.01)" in asked[-1]
    assert (
        f"session caps (Connect enforces them): native 0.1 xDAI per session, {USDC} 5000000 base units per session, "
        "other ERC-20s 0, mech 10000 base units per request, mech 1000000 base units per session" in asked[-1]
    )
    rcpt = "cd" * 20
    tr = "0xa9059cbb" + rcpt.rjust(64, "0") + hex(3_500_000)[2:].rjust(64, "0")
    assert p.check("safe_transaction", {"target": USDC, "data": tr}).allowed
    assert f"recipient 0x{rcpt}, amount 3.5 USDC (about $3.50)" in asked[-1]
    ap = "0x095ea7b3" + rcpt.rjust(64, "0") + "f" * 64
    assert p.check("safe_transaction", {"target": USDC, "data": ap}).allowed
    assert f"spender 0x{rcpt}, amount unlimited USDC" in asked[-1] and "selector 0x095ea7b3" in asked[-1]
    mech = {"prompt": "q", "tool": "t", "max_payment": 10**4, "priority_mech": "0x1"}
    assert p.check("mech_request", mech).allowed
    assert "max_payment 0.01 USDC (about $0.01)" in asked[-1]

    def broken(chain, token):
        raise OSError("rpc down")

    q = Policy(mode="ask", approver=lambda s: asked.append(s) or True, default_chain="gnosis", token_lookup=broken)
    assert q.check("safe_transaction", {"target": USDC, "data": tr}).allowed
    assert "amount 3500000 base units" in asked[-1] and asked[-1].endswith("; no session caps")
    assert "value junk wei" in summarize("safe_transaction", {"value": "junk"}, native=("xDAI", 1.0))
    assert "max_payment x" in summarize("mech_request", {"max_payment": "x"}, mech=(6, 1.0))


def test_token_lookup_reads_decimals_and_symbol_through_the_chain_rpc(mock):
    c = ConnectClient(mock.url, mock.token)
    chains = c.rest("GET", "/wallet")["chains"]
    look = token_lookup(chains)
    assert look("gnosis", USDC) == (6, "USDC", 1.0) and look("gnosis", USDC.upper().replace("X", "x"))
    assert look("gnosis", "0x" + "99" * 20) is None and token_lookup({})("gnosis", USDC) is None


# ---- the CLI ---------------------------------------------------------------------------------------------------


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["--version"])
    assert e.value.code == 0 and capsys.readouterr().out == f"ocb-agent {__version__}\n"


def test_help_shows_the_defaults_and_explains_approval_and_sandbox(monkeypatch, capsys):
    monkeypatch.setenv("COLUMNS", "400")  # one line per flag, so the phrases below aren't wrapped
    with pytest.raises(SystemExit) as e:
        cli.main(["--help"])
    out = capsys.readouterr().out
    assert e.value.code == 0
    flat = " ".join(out.split())  # a group's description wraps even at 400 columns
    assert "no ERC-721 or ERC-1155 position (a staked service NFT, a Uniswap v3 LP position)" in flat
    assert "(default: connect:chat," in out and "default: 0.05)" in out  # --model, --model-budget
    assert "ask = prompt for each one (default; no session caps unless a --max-* flag with a bound is given)" in out
    assert "auto = allow them within the session caps (on by default); deny = refuse them all" in out
    # what a value cap brings, and the caps' scope: one native figure, ERC-20s by address, mech across assets
    assert "undeclared outflows and EOA sends are refused by its intent gate" in flat
    assert "one figure shared by every chain" in out and "shares one cap across them" in out
    assert "one figure across payment assets" in out and "18-decimal asset such as xDAI or OLAS" in out
    assert "auto = Seatbelt on macOS, bubblewrap on Linux" in out and "none = no sandbox" in out
    assert "a launcher such as Pearl passes one for each skill it ships" in out  # --trusted-skill-hash
    # the launcher's flags apply to the REPL too: their own group, not the headless (-p) one
    launcher = out.index("launcher settings (a launcher such as Pearl passes these; REPL and -p alike)")
    headless = out.index("headless turns (-p)")
    groups = sorted(i for i in (out.find("\n\n", launcher + 1), headless) if i > launcher)
    section = out[launcher : groups[0]] if groups else out[launcher:]  # the launcher group, to the next one
    for flag in ("--trusted-skill-hash SHA256", "--session-id ID", "--log-dir DIR"):
        assert f"\n  {flag}" in section and f"\n  {flag}" not in out[headless:launcher]


def test_counts_are_singular_for_one():
    assert [cli.count(n, "turn") for n in (0, 1, 2)] == ["0 turns", "1 turn", "2 turns"]


def _litellm_absent(monkeypatch):
    monkeypatch.setitem(sys.modules, "litellm", None)  # `import litellm` fails as when the extra isn't installed


def test_litellm_without_its_extra_is_one_friendly_line(tmp_path, monkeypatch, capsys):
    _litellm_absent(monkeypatch)
    d = ["--dir", str(tmp_path), "--sandbox", "none", "--model", "litellm:anthropic/x"]
    assert cli.main([*d, "-p", "hi"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("ocb-agent: error: the litellm backend needs olas-ocb-agent[litellm]: ")
    assert len(err.strip().splitlines()) == 1 and "Traceback" not in err
    price = '{"input_cost_per_token": 0, "output_cost_per_token": 0}'
    assert cli.main([*d, "--model-price", price, "-p", "hi"]) == 2  # registering a price needs litellm too
    assert capsys.readouterr().err.startswith("ocb-agent: error: the litellm backend needs olas-ocb-agent[litellm]: ")
    with pytest.raises(ModelError, match=r"needs olas-ocb-agent\[litellm\]: .*litellm"):
        LitellmModel("anthropic/x").query([{"role": "user", "content": "hi"}])  # a model built before it went


@pytest.mark.parametrize("extra", [[], ["--turn-seconds", "60"]])  # in this thread, and in a worker thread
@pytest.mark.parametrize(
    "exc",
    [
        RuntimeError("APIConnectionError: openrouter 502"),
        ConnectionResetError("reset by peer"),
        type("RateLimitError", (Exception,), {"__module__": "litellm.exceptions"})("slow down"),
    ],
)
def test_a_provider_error_in_a_text_turn_is_one_line_not_a_traceback(tmp_path, monkeypatch, capsys, exc, extra):
    class Broken:
        def query(self, messages, on_token=None):
            raise exc

    real = cli.build
    monkeypatch.setattr(cli, "build", lambda *a, **k: real(*a, **{**k, "model": Broken()}))
    d = ["--dir", str(tmp_path), "--sandbox", "none", "--model", "litellm:x", *extra]
    assert cli.main([*d, "-p", "hi"]) == 1
    out, err = capsys.readouterr()
    lines = [ln for ln in err.splitlines() if ln.startswith("ocb-agent: error: ")]
    assert lines == [f"ocb-agent: error: {type(exc).__name__}: {exc}"] and "Traceback" not in err + out


def test_the_default_model_without_connect_says_it_needs_a_connect_workspace(tmp_path, capsys):
    d = ["--dir", str(tmp_path), "--sandbox", "none"]
    assert cli.main([*d, "-p", "hi"]) == 2  # the default model: the chat mech
    err = capsys.readouterr().err
    assert err.startswith("ocb-agent: error: a connect model needs a Connect workspace")
    assert "--model litellm:<model>" in err and len(err.strip().splitlines()) == 1


def test_no_ansi_colours_unless_stdout_is_a_terminal(tmp_path, monkeypatch, capsys):
    real = cli.build
    monkeypatch.setattr(cli, "build", lambda *a, **k: real(*a, **{**k, "model": ScriptedModel(["DONE: ok"] * 4)}))
    monkeypatch.setattr("builtins.input", lambda *a: (_ for _ in ()).throw(EOFError()))
    d = ["--dir", str(tmp_path), "--sandbox", "none", "--model", "litellm:x"]
    assert cli.main([*d, "-p", "hi"]) == 0
    out, err = capsys.readouterr()
    assert "olas-ocb-agent · workspace" in out and "\033" not in out + err  # stdout is a pipe here
    assert cli.main(d) == 0  # the REPL, ended at once by end of input
    assert "\033" not in capsys.readouterr().out
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    assert cli.main([*d, "-p", "hi"]) == 0
    assert f"{cli.DIM}olas-ocb-agent · workspace" in capsys.readouterr().out  # a terminal: colours
    assert cli.palette(False) == ("",) * 5 and cli.palette(True) == (cli.DIM, cli.BOLD, cli.YEL, cli.RED, cli.RST)


def test_the_approval_prompt_has_no_colours_in_a_pipe(capsys):
    cli.new_turn()
    assert cli.approver("pay 1 xDAI") == cli.NO_APPROVER  # stdin isn't a terminal under pytest
    assert "\033" not in capsys.readouterr().out


def test_simple_mistakes_print_one_line_not_a_traceback(tmp_path, monkeypatch, capsys):
    d = ["--dir", str(tmp_path), "--sandbox", "none"]
    assert cli.main([*d, "--model", "gpt-5"]) == 2
    assert capsys.readouterr().err.strip() == "ocb-agent: error: unknown model spec 'gpt-5'"
    assert cli.main([*d, "--native-usd", "gnosis=cheap"]) == 2
    assert "expected <chain>=<USD price>" in capsys.readouterr().err
    other = "seatbelt" if platform.system() != "Darwin" else "bwrap"
    assert cli.main(["--dir", str(tmp_path), "--sandbox", other, "--model", "litellm:x"]) == 2
    assert "not available on this machine" in capsys.readouterr().err
    assert cli.main([*d, "--model", "litellm:x", "--resume", "last"]) == 2  # nothing to resume yet
    err = capsys.readouterr().err
    assert "no saved session to resume" in err and "no saved sessions for" in err
    with pytest.raises(SessionNotFound):
        build(tmp_path, model=ScriptedModel([]), sandbox="none", resume="nope")


def test_sandbox_auto_refuses_to_start_on_linux_without_bubblewrap(tmp_path, monkeypatch, capsys):
    """The CLI's default --sandbox auto fails closed: one line on stderr in text mode, the JSON error report in
    --output json (as a benchmark reads it), never a traceback. An explicit --sandbox none still runs."""
    monkeypatch.setattr(sandbox.platform, "system", lambda: "Linux")
    which = shutil.which  # the same module object the shell uses to find bash: only the sandbox tools go missing
    tools = ("bwrap", "sandbox-exec")
    monkeypatch.setattr(sandbox.shutil, "which", lambda name, *a, **k: None if name in tools else which(name, *a, **k))
    real = cli.build
    monkeypatch.setattr(cli, "build", lambda *a, **k: real(*a, **{**k, "model": ScriptedModel(["DONE: ok"])}))
    d = ["--dir", str(tmp_path), "--model", "litellm:x", "-p", "hi"]
    assert cli.main(d) == 2  # --sandbox auto is the default
    err = capsys.readouterr().err.strip()
    assert err == f"ocb-agent: error: {sandbox.unavailable_message()}" and "\n" not in err
    assert "install bubblewrap" in err and "--sandbox none" in err and "Traceback" not in err
    assert cli.main([*d, "--sandbox", "auto", "--output", "json"]) == 1
    out, err = capsys.readouterr()
    report = json.loads(out.strip().splitlines()[-1])
    assert report["error"] == "harness" and "bubblewrap (bwrap) is not installed" in report["error_detail"]
    assert "Traceback" not in err
    assert cli.main([*d, "--sandbox", "none"]) == 0  # the explicit opt-out still runs
    assert "sandbox: no sandbox (requested)" in capsys.readouterr().out


def test_list_sessions_and_the_recap_on_resume(tmp_path, monkeypatch, capsys):
    d = ["--dir", str(tmp_path), "--sandbox", "none", "--model", "litellm:x"]
    assert cli.main([*d, "--list-sessions"]) == 0 and "no saved sessions" in capsys.readouterr().out
    real = cli.build
    monkeypatch.setattr(
        cli, "build", lambda *a, **k: real(*a, **{**k, "model": ScriptedModel(["DONE: The answer."] * 3)})
    )
    monkeypatch.setattr("builtins.input", lambda *a: (_ for _ in ()).throw(EOFError()))
    assert cli.main([*d, "-p", "what is in my\nsafe?"]) == 0
    capsys.readouterr()
    assert cli.main([*d, "--list-sessions"]) == 0
    out = capsys.readouterr().out
    assert "1 turn " in out and "1 model call " in out and "what is in my safe?" in out  # singular for one
    assert cli.main([*d, "--resume", "last"]) == 0
    err = capsys.readouterr().err  # the recap is a status line: stderr
    assert "resumed session" in err and "1 turn, 1 model call," in err and "last request: what is in my safe?" in err
    assert cli.main([*d, "--resume", "nope"]) == 2
    err = capsys.readouterr().err
    assert "no session 'nope'" in err and "resume one with --resume <id>" in err


def test_cli_flags_reach_the_runtime(tmp_path, monkeypatch):
    got = {}

    def fake(*a, **k):
        got.update(k)
        raise ValueError("stop here")

    monkeypatch.setattr(cli, "build", fake)
    cli.main(["--dir", str(tmp_path), "--allow-sign-message", "--allow-brief-edits"])
    assert got["caps"].allow_sign_message is True and got["allow_brief_edits"] is True
    cli.main(["--dir", str(tmp_path)])
    assert got["caps"].allow_sign_message is False and got["allow_brief_edits"] is False
    monkeypatch.setattr(cli, "build", lambda *a, **k: {}["a harness bug"])  # not a user's mistake: a traceback
    with pytest.raises(KeyError):
        cli.main(["--dir", str(tmp_path)])


def test_blocked_calls_show_on_screen_and_in_cost_with_the_start_up_line(connect_ws, mock, monkeypatch, capsys):
    """The start says what the session's token caps; a call Connect refuses under them is one line on screen and
    counted in /cost."""
    send = "```bash\npearl safe_transaction chain=gnosis target=0x" + "ab" * 20 + " value=1000000000000000000\n```"
    real = cli.build
    monkeypatch.setattr(cli, "build", lambda *a, **k: real(*a, **{**k, "model": ScriptedModel([send, "Blocked."])}))
    replies = iter(["send it", "/cost", "/exit"])
    monkeypatch.setattr("builtins.input", lambda *a: next(replies))
    assert cli.main(["--dir", str(connect_ws), "--sandbox", "none", "--approval", "auto"]) == 0
    cap = capsys.readouterr()
    out, err = cap.out, cap.err
    caps = (
        "caps (Connect enforces them on this session's token): native 0.000033333333333333 xDAI per session, other "
        "ERC-20s 0, mech 1000000 base units per session"
    )
    assert caps in err and "nothing caps what they spend" not in err
    assert "the native cap is one figure shared by every chain (a Gnosis-only session can raise it" in err
    assert "no NFT position may leave the safe" in err
    assert "[blocked] safe_transaction: Connect: tools/call: rule 'token-cap-per-session'" in err
    assert "blocked calls: 1 (last: Connect: tools/call: rule 'token-cap-per-session'" in out
    assert caps in out and "(session cost limit)" in out
    assert [e["kind"] for e in mock.s.ledger if e["kind"] == "tx"] == []  # nothing sent


def test_ask_mode_without_a_terminal_warns_at_start(connect_ws, mock, monkeypatch, capsys):
    real = cli.build
    monkeypatch.setattr(cli, "build", lambda *a, **k: real(*a, **{**k, "model": ScriptedModel(["DONE: ok"])}))
    monkeypatch.setattr(cli.sys, "stdin", __import__("io").StringIO(""))
    assert cli.main(["--dir", str(connect_ws), "--sandbox", "none", "-p", "hi"]) == 0
    assert "stdin is not a terminal, so nobody can approve" in capsys.readouterr().err


def test_windows_reads_with_a_thread(monkeypatch):
    monkeypatch.setattr(cli.os, "name", "nt")
    monkeypatch.setattr(cli, "_read_line_thread", lambda end, tick: "y\n")
    assert cli._read_line("> ", 1) == "y\n"


def test_an_unexpected_error_in_the_repl_is_one_line(tmp_path, monkeypatch, capsys):
    """The REPL reports it and goes on; a text-mode -p turn raises as in 0.3.10, and --output json reports it."""

    class Bad:
        def query(self, messages, on_token=None):
            raise LookupError("model 'x' not found at the provider")

    real = cli.build
    monkeypatch.setattr(cli, "build", lambda *a, **k: real(*a, **{**k, "model": Bad()}))
    d = ["--dir", str(tmp_path), "--sandbox", "none", "--model", "litellm:x"]
    with pytest.raises(LookupError):
        cli.main([*d, "-p", "hi"])
    replies = iter(["hi", "/exit"])
    monkeypatch.setattr("builtins.input", lambda *a: next(replies))
    assert cli.main(d) == 0 and "[error] LookupError" in capsys.readouterr().out


def test_cost_report_with_no_caps(tmp_path, connect_ws, mock):
    rt = build(connect_ws, model=ScriptedModel([]), sandbox="none", caps=SessionCaps(enabled=False))
    try:
        assert "caps: off (each value call is approved by you" in cli.cost_report(rt) and mock.minted == []
    finally:
        rt.close()
    rt = build(connect_ws, model=ScriptedModel([]), sandbox="none", approval="deny")
    try:  # deny: nothing is sent, so nothing is minted
        assert "caps: off (value calls are refused)" in cli.cost_report(rt) and mock.minted == []
    finally:
        rt.close()
    rt = build(tmp_path, model=ScriptedModel([]), sandbox="none", caps=SessionCaps(None, None))
    try:
        report = cli.cost_report(rt)
        assert "session caps" not in report and "blocked calls: 0" in report  # no Connect: no caps to state
        assert "tokens: 0 prompt, 0 completion\n" in report  # nothing in brackets the provider didn't report
        a = rt.agent
        a.prompt_tokens, a.cached_tokens, a.completion_tokens, a.reasoning_tokens = 120, 40, 30, 12
        assert "tokens: 120 prompt (40 cached), 30 completion (12 reasoning)\n" in cli.cost_report(rt)
    finally:
        rt.close()


# ---- the brief in a plain folder ------------------------------------------------------------------------------


def test_the_brief_sets_retry_sleep_and_refusal_rules(tmp_path):
    prompt = " ".join(build_system_prompt(Workspace.open(tmp_path), sandbox.SEATBELT, 120).split())
    assert "retry it at most once" in prompt and "Don't sleep or poll for long" in prompt
    assert "A refusal, by the user, the broker's policy or Connect, is final" in prompt
    assert "don't retry the call or route around it" in prompt
    assert "A tool that fails for an upstream reason (an indexer or subgraph down, a remote service error)" in prompt
    flat = " ".join(prompt.split())
    assert "don't route around it, and don't retry it unless a skill listed under Skills says to." in flat
    assert "unless a skill listed under Skills says to. This takes precedence over the retry-once rule." in flat
    assert "trusted skill" not in prompt  # the prompt names its sections, not the harness's trust flag
    assert "won't recover" not in prompt  # an instruction, not a claim about the failure


def test_the_brief_states_the_safety_defaults(tmp_path, connect_ws):
    prompt = " ".join(build_system_prompt(Workspace.open(connect_ws), sandbox.SEATBELT, 120).split())
    assert "The OS sandbox fails closed" in prompt and "--sandbox none" in prompt
    assert "Session caps, when this session has them, are Connect's, on this session's token" in prompt
    assert "ERC-20 amounts (spend and approvals, as the call's intent declares them)" in prompt
    assert "no NFT position (a staked service, an LP position) may leave the safe" in prompt
    assert "a grant rule such as 'token-cap-per-session'" in prompt and "'undeclared-recipient'" in prompt
    assert "a rule starting 'token-'" not in prompt  # gate refusals don't
    plain = " ".join(build_system_prompt(Workspace.open(tmp_path), sandbox.SEATBELT, 120).split())
    assert "session caps" not in plain and "The OS sandbox fails closed" in plain  # no Connect: no caps to state


def test_a_plain_folders_brief_is_read_only_unless_the_user_allows_it(tmp_path, connect_ws):
    plain = tmp_path / "proj"
    plain.mkdir()
    w = Workspace.open(plain)
    assert w.deny_write == [plain.resolve() / "AGENTS.md", plain.resolve() / "CLAUDE.md"]
    assert Workspace.open(plain, allow_brief_edits=True).deny_write == []
    c = Workspace.open(connect_ws, allow_brief_edits=True)  # a Connect workspace's brief: always protected
    assert {p.name for p in c.deny_write} == {"AGENTS.md", "CLAUDE.md", ".agents", ".claude"}
    note = "AGENTS.md and CLAUDE.md here are read-only"
    assert note in build_system_prompt(w, sandbox.SEATBELT, 120)
    assert note not in build_system_prompt(w, "no sandbox (requested)", 120)  # nothing enforces it: not claimed
    assert note not in build_system_prompt(Workspace.open(plain, allow_brief_edits=True), sandbox.BWRAP, 120)
    assert note not in build_system_prompt(c, sandbox.SEATBELT, 120)


@pytest.mark.skipif(not (SEATBELT or BWRAP), reason="needs Seatbelt or bubblewrap")
def test_the_sandbox_keeps_a_plain_folders_brief(tmp_path):  # pragma: no cover - needs a sandbox
    (tmp_path / "AGENTS.md").write_text("brief")
    rt = build(tmp_path, model=ScriptedModel([]), sandbox="auto")
    try:
        assert rt.shell.run("echo x > AGENTS.md")["returncode"] != 0
        assert rt.shell.run("echo x > notes.md && cat notes.md")["output"].strip() == "x"
    finally:
        rt.close()
    assert (tmp_path / "AGENTS.md").read_text() == "brief"
    rt = build(tmp_path, model=ScriptedModel([]), sandbox="auto", allow_brief_edits=True)
    try:
        assert rt.shell.run("echo edited > AGENTS.md")["returncode"] == 0
    finally:
        rt.close()
    assert (tmp_path / "AGENTS.md").read_text().strip() == "edited"


# ---- ~/.operate as a whole, the workspace inside it read again ------------------------------------------------


def _operate(tmp_path):
    op = tmp_path / "home" / ".operate"
    root = op / "services" / "sc-1" / "persistent_data"
    ws = root / "ocb-agent"
    ws.mkdir(parents=True)
    (root / ".mcp.json").write_text("secret")
    (root / "AGENTS.md").write_text("brief")
    (op / "keys").mkdir()
    (op / "keys" / "k").write_text("key")
    (op / "services" / "sc-2").mkdir()
    (op / "services" / "sc-2" / "config.json").write_text("cfg")
    return op, root, ws


def test_operate_is_denied_as_a_whole_with_the_workspace_read_again(tmp_path, monkeypatch):
    from olas_ocb_agent import runtime

    assert sandbox.HOME / ".operate" in sandbox.DEFAULT_DENY_READ
    op, root, ws = _operate(tmp_path)
    r = os.path.realpath
    prof = sandbox.seatbelt_profile(ws, [op, root / ".mcp.json"], [], [root / "AGENTS.md"], [root], [root])
    assert f"(allow file-read* (subpath {sandbox._sb_str(r(root))}))" in prof
    mcp = sandbox._sb_str(r(root / ".mcp.json"))
    assert prof.rindex(f"(deny file-read* (literal {mcp}))") > prof.index("(allow file-read*")
    allow_ws = f"(allow file-write* (subpath {sandbox._sb_str(r(ws))}))"
    assert prof.rindex(allow_ws) > prof.rindex(f"(deny file-write* (subpath {sandbox._sb_str(r(op))}))")
    assert prof.endswith(f"(deny file-write* (literal {sandbox._sb_str(r(ws))}))")  # and the directory itself stays
    inner = ws / ".secret"  # denied inside the agent's own directory: still unwritable after it is re-allowed
    prof = sandbox.seatbelt_profile(ws, [op, inner], [], [ws / "brief"], [root], [root])
    assert prof.rindex(f"(deny file-write* (literal {sandbox._sb_str(r(inner))}))") > prof.rindex(allow_ws)
    assert prof.rindex(f"(deny file-write* (subpath {sandbox._sb_str(r(ws / 'brief'))}))") > prof.rindex(allow_ws)
    plain = sandbox.seatbelt_profile(ws, [op], [], allow_read=[tmp_path])  # not inside a denied dir: no rule
    assert "allow file-read*" not in plain
    (ws / "x").write_text("")
    keys = op / "keys"  # denied inside a denied dir: already under its tmpfs, so no mount point is made there
    args = sandbox.bwrap_args(ws, [keys, root / ".mcp.json", op], [], [root / "AGENTS.md", ws / "x"], [root], [root])
    assert r(keys) not in args
    i = args.index("--tmpfs")
    assert args[i : i + 2] == ["--tmpfs", r(op)]
    assert args[i + 2 : i + 5] == ["--ro-bind", r(root), r(root)] and args[i + 5 : i + 8] == ["--bind", r(ws), r(ws)]
    assert args[i + 8 : i + 11] == ["--ro-bind", r(ws / "x"), r(ws / "x")]  # deny_write in it, read-only again
    assert args.index("--remount-ro") > i and args.index(r(root / ".mcp.json")) > args.index("--remount-ro")
    seen = {}
    real = runtime.wrapper_for
    monkeypatch.setattr(runtime, "wrapper_for", lambda *a, **k: (seen.update(k), real(*a, **k))[1])
    build(tmp_path, model=ScriptedModel([]), sandbox="none").close()
    assert seen["allow_read"] == [tmp_path.resolve()]


@pytest.mark.skipif(not SEATBELT, reason="macOS only")
def test_seatbelt_reads_the_workspace_but_nothing_else_in_operate(tmp_path):  # pragma: no cover - macOS
    op, root, ws = _operate(tmp_path)
    wrap, _ = sandbox.wrapper_for(
        ws, deny_read=[op, root / ".mcp.json"], deny_write=[root / "AGENTS.md"], protect=[root], allow_read=[root]
    )
    _check_operate(wrap, op, ws)


@pytest.mark.skipif(not BWRAP, reason="Linux bubblewrap only")
def test_bwrap_reads_the_workspace_but_nothing_else_in_operate(tmp_path):  # pragma: no cover - Linux
    op, root, ws = _operate(tmp_path)
    wrap, _ = sandbox.wrapper_for(
        ws,
        deny_read=[op, root / ".mcp.json"],
        deny_write=[root / "AGENTS.md"],
        protect=[root],
        allow_read=[root],
        mode="bwrap",
    )
    _check_operate(wrap, op, ws)


def _check_operate(wrap, op: Path, ws: Path):  # pragma: no cover - needs a sandbox
    def run(cmd):
        return subprocess.run([*wrap, "bash", "-c", cmd], cwd=ws, capture_output=True, text=True, check=False)

    assert run("cat ../AGENTS.md").stdout == "brief"  # the workspace is readable
    assert run("echo x > f && cat f").stdout.strip() == "x"  # and the agent's directory writable
    for cmd in (
        "cat ../.mcp.json",  # still denied inside the re-allowed workspace
        f"cat {op}/keys/k",
        f"cat {op}/services/sc-2/config.json",  # another service's config
        "echo x > ../AGENTS.md",
        "echo x > ../new",
    ):
        r = run(cmd)
        assert r.returncode != 0 or r.stdout.strip() not in ("secret", "key", "cfg"), cmd
    assert (op / "keys" / "k").read_text() == "key" and not (ws.parent / "new").exists()


# A session in a fresh process whose HOME is a per-trial directory, as under the bench's isolation: the deny lists
# follow that HOME, a missing ~/.operate changes nothing, and the tools' caches are the agent's own.
TRIAL = r"""
import sys
from pathlib import Path
from olas_ocb_agent.model import ScriptedModel
from olas_ocb_agent.runtime import build
ws = Path(sys.argv[1])
rt = build(ws, model=ScriptedModel([]), sandbox="auto", sessions_dir=Path(sys.argv[2]))
print(rt.sandbox_desc)
for cmd in ("echo ok > f && cat f", 'echo c > "$XDG_CACHE_HOME/t" && cat "$XDG_CACHE_HOME/t"', "cat ~/.operate/k",
            'echo "$XDG_CACHE_HOME"'):
    r = rt.shell.run(cmd)
    print(f"{r['returncode']}|{r['output'].strip()}")
rt.close()
"""


@pytest.mark.skipif(not (SEATBELT or BWRAP), reason="needs Seatbelt or bubblewrap")
@pytest.mark.parametrize("operate", [False, True])
def test_a_per_trial_home_with_or_without_operate(tmp_path, operate):  # pragma: no cover - needs a sandbox
    home, ws = tmp_path / "home", tmp_path / "proj"
    (home / ".cache").mkdir(parents=True)
    ws.mkdir()
    if operate:
        (home / ".operate").mkdir()
        (home / ".operate" / "k").write_text("key")
    env = {**os.environ, "HOME": str(home), "XDG_STATE_HOME": str(tmp_path / "state")}
    r = subprocess.run(
        [sys.executable, "-c", TRIAL, str(ws), str(tmp_path / "sessions")],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        cwd=str(Path(__file__).resolve().parent.parent),
    )
    desc, *lines = r.stdout.strip().splitlines()
    assert desc in (sandbox.SEATBELT, sandbox.BWRAP), r.stderr
    ok, cache, key, xdg = lines
    assert ok == "0|ok" and cache == "0|c"  # the session works; its tools' cache is its own
    assert key.split("|")[0] != "0" and "key" not in key.split("|", 1)[1]  # absent or denied, never read
    # (a trial HOME under a temp dir is writable as part of that temp dir; tools cache in the agent's directory)
    assert Path(xdg.split("|", 1)[1]).resolve().is_relative_to(ws.resolve())


@pytest.mark.skipif(not BWRAP, reason="Linux bubblewrap only")
def test_bwrap_operate_outside_a_temp_dir(tmp_path):  # pragma: no cover - Linux
    """~/.operate where it really is: under HOME, outside every writable temp dir."""
    base = Path(tempfile.mkdtemp(prefix=".ocb-agent-test-", dir=Path.home()))
    try:
        op, root, ws = _operate(base)
        wrap, _ = sandbox.wrapper_for(
            ws,
            deny_read=[op, root / ".mcp.json"],
            deny_write=[root / "AGENTS.md"],
            protect=[root],
            allow_read=[root],
            mode="bwrap",
        )
        _check_operate(wrap, op, ws)
    finally:
        shutil.rmtree(base)


# ---- the review's fixes ---------------------------------------------------------------------------------------


def test_a_symlinked_brief_is_denied_as_named_and_bwrap_refuses_it(tmp_path, monkeypatch):
    from olas_ocb_agent import runtime

    (tmp_path / "CLAUDE.md").write_text("owner brief\n")
    (tmp_path / "AGENTS.md").symlink_to("CLAUDE.md")
    w = Workspace.open(tmp_path)
    prof = sandbox.seatbelt_profile(w.agent_dir, [], [], w.deny_write)
    link = Path(os.path.realpath(tmp_path)) / "AGENTS.md"  # the link itself, not only its target
    assert f"(deny file-write* (subpath {sandbox._sb_str(link)}))" in prof
    assert f"(deny file-write* (subpath {sandbox._sb_str(os.path.realpath(link))}))" in prof
    real = runtime.wrapper_for
    monkeypatch.setattr(runtime, "wrapper_for", lambda *a, **k: (real(*a, **{**k, "mode": "none"})[0], sandbox.BWRAP))
    monkeypatch.setattr(runtime, "resolve_sandbox", lambda mode: sandbox.BWRAP)  # as if bubblewrap ran here
    with pytest.raises(RuntimeError, match=r"AGENTS\.md .* is a symlink, which bubblewrap can't keep read-only"):
        build(tmp_path, model=ScriptedModel([]), sandbox="auto")
    build(tmp_path, model=ScriptedModel([]), sandbox="auto", allow_brief_edits=True).close()  # allowed: no refusal


@pytest.mark.skipif(not SEATBELT, reason="macOS only")
def test_seatbelt_keeps_a_symlinked_brief(tmp_path):  # pragma: no cover - macOS
    (tmp_path / "CLAUDE.md").write_text("owner brief\n")
    (tmp_path / "AGENTS.md").symlink_to("CLAUDE.md")
    rt = build(tmp_path, model=ScriptedModel([]), sandbox="auto", sessions_dir=tmp_path.parent / "s-link")
    try:
        assert rt.shell.run("echo inj >> AGENTS.md")["returncode"] != 0
        assert rt.shell.run("rm AGENTS.md && echo 'injected brief' > AGENTS.md")["returncode"] != 0
    finally:
        rt.close()
    assert (tmp_path / "AGENTS.md").is_symlink() and Workspace.open(tmp_path).brief == "owner brief\n"


def test_json_mode_keeps_new_status_lines_off_stdout(connect_ws, mock, monkeypatch, tmp_path, capsys):
    """A blocked call is in the report's broker_refusals and a [blocked] line on stderr; stdout is the JSON alone."""
    from test_headless_cli import MODEL, _args, _json, _litellm

    send = "```bash\npearl safe_transaction chain=gnosis target=0x" + "ab" * 20 + " value=1000000000000000000\n```"
    mod, _, _ = _litellm(lambda msgs: send if msgs[-1]["content"] == "pay" else "DONE: blocked")
    monkeypatch.setitem(sys.modules, "litellm", mod)
    assert MODEL.startswith("litellm:")
    assert cli.main([*_args(connect_ws, tmp_path, "--output", "json"), "-p", "pay"]) == 0
    out, err = _json(capsys)
    assert out["broker_refusals"] and "rule 'token-cap-per-session'" in out["broker_refusals"][0]["rule"]
    assert "[blocked] safe_transaction" in err and "caps (Connect enforces them on this" in err
    sid = out["session_id"]
    assert cli.main([*_args(connect_ws, tmp_path, "--output", "json", "--resume", sid), "-p", "again"]) == 0
    out, err = _json(capsys)
    assert out["session_id"] == sid and f"resumed session {sid}" in err
    assert "the session caps start over on this process's new session token" in err  # a new token: caps anew
    assert cli.main([*_args(connect_ws, tmp_path, "--output", "json", "--resume", "nope"), "-p", "x"]) == 1
    out, err = _json(capsys)  # the report as in 0.3.10, and the sessions in --sessions-dir on stderr
    assert out["error"] == "harness" and sid in err
    assert cli.main([*_args(connect_ws, tmp_path, "--list-sessions")]) == 0 and sid in capsys.readouterr().out


def test_unbounded_caps_mint_nothing_and_say_so(capsys, connect_ws, mock):
    """Every cap 'inf': no scoped token (as --no-caps), and auto mode says nothing caps the spend."""
    caps = SessionCaps(native_per_session=None, mech_per_session=None)
    assert not caps.active() and caps.grant(1)["max_mech_payment_per_session"] == 2**256 - 1
    rt = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none", caps=caps)
    try:
        assert mock.minted == [] and not rt.policy.token_capped
        assert rt.broker.upstream.token == mock.token  # caps off: the root token, as before
        cli._announce(rt, cli.argparse.Namespace(approval="auto", resume=None))
        err = capsys.readouterr().err
        assert "caps: off (no scoped token was minted)" in err and "nothing caps what they spend" in err
    finally:
        rt.close()


def test_caps_on_mint_a_scoped_token_and_drop_the_root_one(connect_ws, mock):
    """The broker, the setup reads and the model each call Connect with a token minted at start; none holds the
    root token. The grants are what the caps say, with an expiry."""
    import time

    from mock_connect.server import LLM_MECH

    caps = SessionCaps(native_per_tx=5, tokens_per_session={USDC: 7}, mech_per_request=3)
    rt = build(connect_ws, model=f"connect:chat@{LLM_MECH}", approval="auto", sandbox="none", caps=caps)
    native = auto_native_cap({}, {})  # $0.10 at the priciest native coin of any chain, not Gnosis's xDAI
    assert native == int(0.1 / 3000 * 10**18)
    try:
        probe_agent, probe_model, agent, model = mock.minted  # a short-lived pair first: no long-lived orphan
        assert probe_agent["expires_at"] == probe_model["expires_at"] <= time.time() + PROBE_TTL_S
        assert agent["scopes"] == ["read", "mech", "tx"]
        assert agent["max_value_per_tx"] == {"native": 5, USDC: 2**256 - 1}  # named per session only: no cap per tx
        assert agent["max_value_per_session"] == {"native": native, USDC: 7}
        assert (agent["max_mech_payment"], agent["max_mech_payment_per_session"]) == (3, 1_000_000)
        assert 3600 < agent["expires_at"] - time.time() <= 24 * 3600
        assert model == {"scopes": ["read", "mech"], "max_mech_payment_per_session": 2**256 - 1} | {
            "expires_at": agent["expires_at"]
        }
        tokens = {rt.broker.upstream.token, rt.agent.model.token}
        assert mock.token not in tokens and len(tokens) == 2 and all(t in mock.grants for t in tokens)
        assert rt.policy.token_capped and rt.policy.caps.native_per_session == native
    finally:
        rt.close()


@pytest.mark.parametrize("scoped", [False, True])
def test_a_connect_that_cant_mint_stops_the_start(connect_ws, monkeypatch, tmp_path, capsys, scoped):
    """Fail closed: Connect's switch off (or an older Connect: no POST /tokens) or a refused grant stops the start
    with one line saying how to go on, before the broker or the shim exist; --no-caps runs as before."""
    from mock_connect.server import MockConnect, MockState

    m = MockConnect(MockState(), scoped=scoped)
    try:
        (connect_ws / ".mcp.json").write_text(json.dumps(m.mcp_json()))
        if scoped:  # a Connect that answers without a token
            monkeypatch.setattr(m, "mint", lambda parent, body: {"grant": body})
        real = cli.build
        monkeypatch.setattr(cli, "build", lambda *a, **k: real(*a, **{**k, "model": ScriptedModel(["DONE: ok"])}))
        args = ["--dir", str(connect_ws), "--sandbox", "none", "--approval", "auto", "-p", "hi"]
        assert cli.main(args) == 2
        err = capsys.readouterr().err.strip().splitlines()
        assert len(err) == 1 and "caps are on, but Connect did not mint a scoped session token" in err[0]
        assert ("no token in its answer" if scoped else "HTTP 404") in err[0]
        assert "--no-caps" in err[0] and not (connect_ws / "ocb-agent" / ".mcp.json").exists()
        assert cli.main([*args, "--no-caps"]) == 0
    finally:
        m.stop()


def test_connect_refuses_a_grant_wider_than_the_root(connect_ws, mock):
    """The mock mirrors Connect's grant rules: expiry required, a mech session cap with 'mech', no widening."""
    from olas_ocb_agent.caps import mint

    c = ConnectClient(mock.url, mock.token)
    future = int(__import__("time").time()) + 60
    with pytest.raises(RuntimeError, match="token-expiry-required"):
        mint(c, {"scopes": ["read"]})
    with pytest.raises(RuntimeError, match="token-mech-cap-required"):
        mint(c, {"scopes": ["mech"], "expires_at": future})
    with pytest.raises(RuntimeError, match="HTTP 422"):
        mint(c, {"scopes": ["read"], "expires_at": future, "extra": 1})
    child = ConnectClient(mock.url, mint(c, {"scopes": ["read"], "expires_at": future, "max_value_per_tx": {}}))
    with pytest.raises(RuntimeError, match="token-scope"):
        mint(child, {"scopes": ["read", "tx"], "expires_at": future})  # wider than its parent
    with pytest.raises(Exception, match="token-scope"):
        child.call_tool("safe_transaction", {"chain": "gnosis", "target": "0x" + "ab" * 20})


@pytest.mark.parametrize(
    "approval, flags, minted, line",
    [
        ("ask", [], False, "caps: off (each value call is approved by you"),  # Pearl's default: as before
        ("ask", ["--max-native-per-session", "1e15"], True, "caps (Connect enforces them"),
        ("ask", ["--max-mech-per-session", "5"], True, "caps (Connect enforces them"),
        ("auto", [], True, "caps (Connect enforces them"),
        ("auto", ["--no-caps"], False, "caps: off (no scoped token was minted)"),
        ("deny", ["--max-native-per-session", "1e15"], False, "caps: off (value calls are refused)"),
    ],
)
def test_the_approval_mode_decides_whether_caps_are_on(
    connect_ws, mock, monkeypatch, capsys, approval, flags, minted, line
):
    """ask: no caps unless a cap flag is given (each value call is approved by the user), and then the defaults
    cover what isn't set; auto: caps on unless --no-caps; deny: nothing is sent, so nothing is minted."""
    real, got = cli.build, {}

    def build_(*a, **k):
        got["rt"] = real(*a, **{**k, "model": ScriptedModel(["DONE: ok"])})
        return got["rt"]

    monkeypatch.setattr(cli, "build", build_)
    args = ["--dir", str(connect_ws), "--sandbox", "none", "--approval", approval, *flags, "-p", "hi"]
    assert cli.main(args) == 0
    err = capsys.readouterr().err
    assert line in err and bool(mock.minted) is minted
    if minted:
        (agent,) = mock.minted  # no mech model: one token
        native = 10**15 if "--max-native-per-session" in flags else auto_native_cap({}, {})
        assert agent["max_value_per_session"] == {"native": native}  # unset caps take their defaults
        assert agent["max_mech_payment_per_session"] == (5 if "--max-mech-per-session" in flags else 1_000_000)
        assert agent["expires_at"] <= __import__("time").time() + cli.PRINT_TOKEN_TTL_S  # a -p turn: short lived
    else:
        assert got["rt"].broker.upstream.token == mock.token  # the workspace token, as in earlier releases


def test_pearls_launch_command_mints_nothing(connect_ws, mock, monkeypatch, capsys):
    """Pearl's launch (no cap flags, ask mode, the chat mech and a model budget): no scoped token, as in 0.1.2."""
    from mock_connect.server import LLM_MECH

    replies = iter(["/exit"])
    monkeypatch.setattr("builtins.input", lambda *a: next(replies))
    args = ["--dir", str(connect_ws), "--model", f"connect:chat@{LLM_MECH}", "--model-budget", "0.05"]
    assert cli.main([*args, "--trusted-skill-hash", "ab" * 32, "--sandbox", "none"]) == 0
    assert mock.minted == [] and "caps: off (each value call is approved by you" in capsys.readouterr().err


def test_a_turns_token_lives_for_its_deadline_and_a_margin():
    ns = cli.argparse.Namespace
    assert cli.token_ttl(ns(prompt=None, turn_seconds=None)) == 24 * 3600  # the REPL: a day
    assert cli.token_ttl(ns(prompt="hi", turn_seconds=None)) == cli.PRINT_TOKEN_TTL_S
    assert cli.token_ttl(ns(prompt="hi", turn_seconds=30.5)) == 31 + cli.PRINT_TOKEN_MARGIN_S


def test_a_failed_second_mint_leaves_only_a_short_lived_token(mock):
    """Connect can't revoke a token: a mech model's pair is first minted short-lived, so a refused second mint
    (here Connect's 'token-limit') leaves no day-long orphan; the error names the rule, the hint and the leftover."""
    c = ConnectClient(mock.url, mock.token)
    mock.max_children = 1
    with pytest.raises(RuntimeError) as e:
        session_tokens(c, SessionCaps(enabled=True).resolved(), model_token=True, now=1e10)
    text = str(e.value)
    assert "rule 'token-limit'" in text and "on 'token-limit' (too many live tokens) wait for" in text
    assert "the session token minted before it stays live until" in text
    (left,) = mock.minted
    assert left["expires_at"] == int(1e10) + PROBE_TTL_S
    mock.max_children = 64
    agent, model = session_tokens(c, SessionCaps(enabled=True).resolved(), model_token=True, ttl=60)
    assert len(mock.minted) == 3 and agent and model  # a pair no longer than the probe: minted once
    single = session_tokens(c, SessionCaps(enabled=True).resolved(), model_token=False, ttl=60, now=2e10)
    assert single.expires_at == int(2e10 + 60) and single[1] is None  # one token: its own expiry, as minted
    mock.max_live = len(mock.grants)
    with pytest.raises(RuntimeError, match="token-limit"):  # 1024 live tokens in all, the other limit
        session_tokens(c, SessionCaps(enabled=True).resolved(), model_token=False)


def test_the_mech_cap_hint_says_it_is_one_figure_across_assets():
    from olas_ocb_agent.caps import explain

    text = explain("rule 'token-mech-session-cap': this token pays mechs at most 1000000 base units in all")
    assert "one figure in each mech's payment-asset base units" in text and "18-decimal asset (xDAI, OLAS)" in text
    # Connect's other token-mech-session-cap refusal: the request named no max_payment, so raising the cap won't help
    missing = explain(
        "rule 'token-mech-session-cap': this token's mech payments draw on a session budget; pass a "
        "max_payment in base units"
    )
    assert "every mech request needs a max_payment" in missing and "--max-mech-per-session" not in missing
    missing = explain(
        "rule 'token-mech-payment-cap': this token pays a mech at most 5 base units; pass a max_payment "
        "no higher than that (got None)"
    )
    assert "every mech request needs a max_payment" in missing and "--max-mech-payment" not in missing


def test_the_start_up_line_says_value_calls_are_uncapped_on_a_mech_only_token():
    caps = SessionCaps(native_per_session=None, enabled=True)
    assert caps.active() and not caps.value_capped()
    assert caps.describe("gnosis") == "native and ERC-20: no cap, mech 1000000 base units per session"


@pytest.mark.parametrize(
    "kw",
    [
        {"resume": "nope"},  # a --resume id with no session
        {"model": "mech:chat@0x" + "12" * 20},  # a removed model kind
        {"model": "foo:bar"},  # an unknown model spec
        {"model": "connect:chat?reasoning_effort=high"},  # an option a connect model can't take
        {"model": "litellm:x?reasoning_effort=extreme"},  # a bad litellm option
        {"resume": "bad"},  # a session file that can't be replayed
    ],
)
def test_a_start_that_fails_after_the_checks_mints_nothing(connect_ws, mock, tmp_path, kw):
    """Connect can't revoke a token: every check that can stop the start runs before the mint, so a failed start
    leaves no live token behind."""
    sdir = tmp_path / "sessions"
    sdir.mkdir()
    (sdir / "bad.jsonl").write_text("not json\n")
    with pytest.raises((SessionNotFound, ValueError)) as e:
        build(connect_ws, **{"model": ScriptedModel([]), **kw}, approval="auto", sandbox="none", sessions_dir=sdir)
    assert mock.minted == []
    if kw.get("resume") == "bad":
        assert "can't be replayed (JSONDecodeError" in str(e.value)


def test_the_default_model_starts_with_no_extras_installed(connect_ws, mock, monkeypatch):
    """Pearl installs the package with no model extra: the default --model starts and answers without litellm."""
    from mock_connect.server import LLM_MECH

    import olas_ocb_agent.runtime as runtime

    monkeypatch.setitem(sys.modules, "litellm", None)  # import litellm fails, as with no extra installed
    with pytest.raises(ModelError, match=r"olas-ocb-agent\[litellm\]"):
        runtime.check_spec("litellm:x")  # litellm is unavailable here
    assert cli.DEFAULT_MODEL == "connect:chat"
    runtime.check_spec(cli.DEFAULT_MODEL)  # needs no extra
    monkeypatch.setitem(runtime.CHAT_MECHS, mock.s.chain, LLM_MECH)  # the safe chain's chat mech is the mock's
    mock.s.llm_backend = lambda messages: "THOUGHT: done"
    rt = build(connect_ws, model=cli.DEFAULT_MODEL, approval="auto", sandbox="none")
    try:
        assert rt.agent.model.query([{"role": "user", "content": "hi"}])["content"] == "THOUGHT: done"
    finally:
        rt.close()


def test_litellm_not_installed_stops_the_start_before_the_mint(connect_ws, mock, monkeypatch):
    monkeypatch.setitem(sys.modules, "litellm", None)  # import litellm fails
    with pytest.raises(ModelError, match=r"olas-ocb-agent\[litellm\]"):
        build(connect_ws, model="litellm:x", approval="auto", sandbox="none")
    assert mock.minted == []


@pytest.mark.parametrize("capped", [True, False])
def test_a_failure_after_the_mint_stops_cleanly_and_names_the_live_tokens(
    connect_ws, mock, monkeypatch, capsys, capped
):
    """What has to come after the mint (the broker, the shim, the shell, the model) can still fail: the broker and
    the shell are stopped, and with tokens minted, the user is told until when they stay live."""
    import olas_ocb_agent.runtime as runtime

    stopped = []
    real_stop = runtime.Broker.stop
    monkeypatch.setattr(runtime.Broker, "stop", lambda self: (stopped.append(self), real_stop(self))[1])
    monkeypatch.setattr(runtime, "make_model", lambda *a, **k: {}["the model"])
    with pytest.raises(KeyError):
        build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none", caps=SessionCaps(enabled=capped))
    err = capsys.readouterr().err
    assert len(stopped) == 1 and bool(mock.minted) is capped
    assert ("they stay live until" in err) is capped and ("Connect can't revoke a token" in err) is capped


def test_the_long_lived_pair_is_tried_again_once_the_short_lived_one_expires(mock, capsys):
    """The short-lived pair takes two of Connect's live-token slots itself: a 'token-limit' on the long-lived pair
    is tried once more after it expires; a second 'token-limit' stops the start."""
    c = ConnectClient(mock.url, mock.token)
    mock.max_children, waits = 2, []

    def sleep(s):  # the short-lived pair expires meanwhile
        waits.append(s)
        for t in list(mock.parents):
            mock.grants[t]["expires_at"] = 1

    agent, model = session_tokens(c, SessionCaps(enabled=True).resolved(), model_token=True, sleep=sleep)
    assert waits == [PROBE_TTL_S + 1] and len(mock.minted) == 4 and {agent, model} <= set(mock.grants)
    assert "ocb-agent: waiting 121 s for Connect's token slots to free up…" in capsys.readouterr().err  # not silent
    from olas_ocb_agent.connect_client import ConnectError

    class Refuses:  # mints the short-lived pair, then refuses for another reason: no wait, no retry
        n = 0

        def rest(self, method, path, body):
            self.n += 1
            if self.n > 2:
                raise ConnectError("HTTP 403: rule 'token-scope': wider than its parent")
            return {"token": f"t{self.n}"}

    with pytest.raises(RuntimeError, match="token-scope"):
        session_tokens(Refuses(), SessionCaps(enabled=True).resolved(), model_token=True, sleep=waits.append)
    assert waits == [PROBE_TTL_S + 1]
    mock.max_children = 0  # nothing frees up: the retry fails too
    with pytest.raises(RuntimeError, match="token-limit"):
        session_tokens(c, SessionCaps(enabled=True).resolved(), model_token=True, sleep=lambda s: None)


def test_a_native_faced_erc20_is_refused_as_a_token_cap(tmp_path, capsys):
    """Connect books Celo's CELO as the native coin: a token cap on it would be a second native cap, which Connect
    refuses at mint. The CLI refuses it up front and points at --max-native-*."""
    for flag in ("--max-token-per-session", "--max-token-per-tx"):
        with pytest.raises(SystemExit) as e:
            cli.main(["--dir", str(tmp_path), flag, "0x471EcE3750Da237f93B8E339c536989b8978a438=5"])
        assert e.value.code == 2
        err = capsys.readouterr().err
        assert "is celo's native coin, which Connect caps as native: use --max-native-per-session" in err


@pytest.mark.parametrize("n", ["5", "0"])
def test_a_finite_max_value_calls_stops_the_start(tmp_path, capsys, n):
    """A limit the user set isn't dropped silently: a number fails the start and says what bounds the total now."""
    assert cli.main(["--dir", str(tmp_path), "--max-value-calls", n, "-p", "hi"]) == 2
    err = capsys.readouterr().err
    assert f"--max-value-calls {n} is gone" in err and "--max-native-per-session" in err


def test_max_value_calls_takes_none_or_a_number(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["--dir", str(tmp_path), "--max-value-calls", "abc"])
    assert e.value.code == 2 and "expected a whole number, or none, got 'abc'" in capsys.readouterr().err


def test_no_caps_and_a_cap_flag_are_exclusive(connect_ws, mock, monkeypatch, capsys):
    """--no-caps with a --max-* flag is an error, not a silent win for either; the old 'inf' forms are no cap
    flags, so --no-caps with them still starts."""
    assert cli.main(["--dir", str(connect_ws), "--max-native-per-session", "5", "--no-caps", "-p", "hi"]) == 2
    assert "--no-caps can't be combined with a --max-* flag with a bound" in capsys.readouterr().err
    real = cli.build
    monkeypatch.setattr(cli, "build", lambda *a, **k: real(*a, **{**k, "model": ScriptedModel(["DONE: ok"])}))
    args = ["--dir", str(connect_ws), "--sandbox", "none", "--approval", "auto", "--max-native-usd", "inf"]
    assert cli.main([*args, "--no-caps", "-p", "hi"]) == 0 and mock.minted == []
    args = ["--dir", str(connect_ws), "--sandbox", "none", "--approval", "auto", "--max-mech-per-session", "inf"]
    assert cli.main([*args, "--no-caps", "-p", "hi"]) == 0 and mock.minted == []  # 'inf' alone: no cap flag


@pytest.mark.parametrize(
    "flags",
    [
        ["--max-mech-usd", "inf"],  # the deprecated flag
        ["--max-mech-per-session", "inf"],  # and the replacement its warning names: the same
        ["--max-native-usd", "inf"],
        ["--max-native-per-session", "inf"],
        ["--max-native-per-tx", "none", "--max-mech-payment", "inf"],
        [f"--max-token-per-tx={USDC}=inf", f"--max-token-per-session={USDC}=none"],
    ],
)
def test_a_cap_flag_set_to_inf_turns_nothing_on_in_ask(connect_ws, mock, monkeypatch, capsys, flags):
    """Only a bounded cap flag turns caps on in ask mode: one set to inf or none, like the old USD flags' inf,
    mints nothing, so --allow-sign-message still starts."""
    real = cli.build
    monkeypatch.setattr(cli, "build", lambda *a, **k: real(*a, **{**k, "model": ScriptedModel(["DONE: ok"])}))
    base = ["--dir", str(connect_ws), "--sandbox", "none", *flags]
    assert cli.main([*base, "--allow-sign-message", "-p", "hi"]) == 0  # ask: the default
    assert mock.minted == [] and "caps: off (each value call is approved by you" in capsys.readouterr().err
    assert cli.main([*base, "--approval", "auto", "--no-caps", "-p", "hi"]) == 0 and mock.minted == []


@pytest.mark.parametrize("model, error", [("connect:chat", "no chat mech on None")])
def test_a_failed_wallet_read_is_named_in_the_errors_that_need_the_chain(connect_ws, mock, monkeypatch, model, error):
    """The default chain comes from /wallet: when that read fails, the errors that need the chain say why."""
    from olas_ocb_agent.connect_client import ConnectError

    real = ConnectClient.rest

    def rest(self, method, path, body=None):
        if path == "/wallet":
            raise ConnectError("HTTP 401: unauthorized")
        return real(self, method, path, body)

    monkeypatch.setattr(ConnectClient, "rest", rest)
    with pytest.raises(ValueError) as e:
        build(connect_ws, model=model, approval="auto", sandbox="none")
    assert error in str(e.value)
    assert "(Connect's GET /wallet failed: ConnectError: HTTP 401: unauthorized)" in str(e.value)
    assert mock.minted == []


@pytest.mark.parametrize(
    "flags, grant",
    [
        (["--max-native-per-session", "7"], {"max_value_per_session": {"native": 7}}),
        (["--max-native-per-tx", "5"], {"max_value_per_tx": {"native": 5}}),
        ([f"--max-token-per-session={USDC}=5"], {"max_value_per_session": {"native": "auto", USDC: 5}}),
        ([f"--max-token-per-tx={USDC}=5"], {"max_value_per_tx": {"native": 2**256 - 1, USDC: 5}}),
        (["--max-mech-per-session", "5"], {"max_mech_payment_per_session": 5}),
        (["--max-mech-payment", "5"], {"max_mech_payment": 5}),
        # --max-mech-payment on its own: every other cap unbounded, and it still mints
        (
            ["--max-mech-payment", "5", "--max-mech-per-session", "inf", "--max-native-per-session", "inf"],
            {"max_mech_payment": 5, "max_mech_payment_per_session": 2**256 - 1},
        ),
    ],
)
def test_each_cap_flag_alone_turns_caps_on_in_ask(connect_ws, mock, monkeypatch, capsys, flags, grant):
    real = cli.build
    monkeypatch.setattr(cli, "build", lambda *a, **k: real(*a, **{**k, "model": ScriptedModel(["DONE: ok"])}))
    assert cli.main(["--dir", str(connect_ws), "--sandbox", "none", *flags, "-p", "hi"]) == 0  # ask: the default
    (agent,) = mock.minted
    for k, v in grant.items():
        auto = isinstance(v, dict) and v.get("native") == "auto"
        assert agent[k] == ({**v, "native": auto_native_cap({}, {})} if auto else v)
    assert "caps (Connect enforces them" in capsys.readouterr().err


def test_the_long_lived_pairs_partial_mint_is_not_retried(mock):
    """The long-lived agent token minted and the model token refused with 'token-limit': trying again would leave
    a second day-long agent token, so the start stops at once, naming the one left live."""
    c = ConnectClient(mock.url, mock.token)
    mock.max_children, waits = 3, []  # the short-lived pair, then the long-lived agent token; the model's: refused
    with pytest.raises(RuntimeError) as e:
        session_tokens(c, SessionCaps(enabled=True).resolved(), model_token=True, sleep=waits.append)
    assert "rule 'token-limit'" in str(e.value) and "minted before it stays live until" in str(e.value)
    assert waits == [] and len(mock.minted) == 3


def test_the_mock_reads_amounts_intents_and_grants_as_connect_does(connect_ws, mock):
    """Amounts as Connect's parse_amount (hex taken; negatives and junk refused), token symbols in an intent
    resolved, a native ERC-20 face keyed as native in a grant, and POST /tokens answering the normalised grant."""
    from mock_connect.server import PRED_MECH, GrantRefused, parse_amount, parse_intent, token_key

    assert parse_amount("0x10", "bad-value", "v") == 16 and parse_amount(7.0, "bad-value", "v") == 7
    for junk in ("-1", "abc", 1.5, True, "0x", 2**256):
        with pytest.raises(GrantRefused, match="bad-value"):
            parse_amount(junk, "bad-value", "v")
    assert parse_intent({"intent": '{"spend": {"usdc": "0x5"}}'})["spend"] == {USDC: 5}
    assert token_key("0x471ECE3750DA237F93B8E339C536989B8978A438") == "native"
    for bad in ({"intent": "not json"}, {"intent": "[1]"}, {"intent": {"spend": {"DOGE": 1}}}):
        with pytest.raises(GrantRefused, match="bad-intent"):
            parse_intent(bad)
    with pytest.raises(GrantRefused, match="bad-intent"):
        parse_intent({"intent": {"spend": {USDC: "-1"}}})
    c = ConnectClient(mock.url, mock.token)
    future = int(__import__("time").time()) + 60
    res = c.rest("POST", "/tokens", {"scopes": ["read"], "expires_at": future, "max_value_per_tx": {"NATIVE": 1}})
    assert res["grant"] == {
        "scopes": ["read"],
        "max_value_per_tx": {"native": 1},
        "max_value_per_session": None,
        "max_mech_payment": None,
        "max_mech_payment_per_session": None,
        "expires_at": future,
    }
    with pytest.raises(Exception, match="caps name native twice"):  # a face is native: naming both is refused
        c.rest(
            "POST",
            "/tokens",
            {
                "scopes": ["read"],
                "expires_at": future,
                "max_value_per_tx": {"native": 1, "0x471ece3750da237f93b8e339c536989b8978a438": 1},
            },
        )
    caps = SessionCaps(mech_per_session=10**18)  # an 18-decimal mech: room for one request
    rt = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none", caps=caps)
    try:
        b = ConnectClient(rt.broker.url, rt.broker.token)
        req = {"prompt": "q", "tool": "prediction-online", "priority_mech": PRED_MECH}
        res = b.call_tool_raw("mech_request", {**req, "max_payment": "-5"})
        assert res["isError"] and "rule 'bad-value'" in res["content"][0]["text"]  # a negative can't loosen a cap
        mock.s.prepaid = 10**18
        price = hex(mock.s.mechs[PRED_MECH]["price"])  # a hex max_payment is read as Connect reads it
        assert not b.call_tool_raw("mech_request", {**req, "max_payment": price, "request_id": "h"}).get("isError")
    finally:
        rt.close()


def test_an_expired_token_on_mcp_is_a_json_rpc_refusal_the_broker_explains(connect_ws, mock):
    """Connect's MCP mount answers an expired token with 200 and JSON-RPC -32001 naming 'token-expired'; the broker
    explains it."""
    rt = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none")
    try:
        mock.grants[rt.broker.upstream.token]["expires_at"] = 1
        b = ConnectClient(rt.broker.url, rt.broker.token)
        res = b.call_tool_raw("safe_transaction", {"chain": "gnosis", "target": "0x" + "ab" * 20, "value": 1})
        text = res["content"][0]["text"]
        assert res["isError"] and "rule 'token-expired'" in text and "the user can restart ocb-agent" in text
        raw = __import__("urllib.request").request.Request(
            mock.url,
            data=json.dumps({"jsonrpc": "2.0", "id": 9, "method": "tools/list"}).encode(),
            headers={"Authorization": f"Bearer {rt.broker.upstream.token}", "Content-Type": "application/json"},
        )
        with __import__("urllib.request").request.urlopen(raw) as r:
            body = json.loads(r.read())
        assert r.status == 200 and body["error"]["code"] == -32001 and body["id"] == 9
    finally:
        rt.close()


def test_a_top_up_draws_on_the_mech_session_cap(connect_ws, mock):
    """A prepaid top-up draws on --max-mech-per-session as it is sent, on top of the request's max_payment."""
    from mock_connect.server import PRED_MECH

    price = mock.s.mechs[PRED_MECH]["price"]
    caps = SessionCaps(mech_per_session=price + 1, native_per_session=None)
    rt = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none", caps=caps)
    try:
        mock.s.prepaid = 0  # the request needs a top-up
        b = ConnectClient(rt.broker.url, rt.broker.token)
        req = {"prompt": "q", "tool": "prediction-online", "priority_mech": PRED_MECH, "max_payment": price}
        res = b.call_tool_raw("mech_request", req)
        text = res["content"][0]["text"]
        assert res["isError"] and "rule 'token-mech-session-cap'" in text and "top-up deposits" in text
    finally:
        rt.close()


def test_the_other_start_checks_run_before_the_mint(connect_ws, mock, monkeypatch, tmp_path):
    """The sessions dir, the chat mech's chain and the bubblewrap symlink check each stop the start before anything
    is minted."""
    import olas_ocb_agent.runtime as runtime

    kw = {"model": ScriptedModel([]), "approval": "auto", "sandbox": "none"}
    with pytest.raises(ValueError, match="must be outside the agent's working directory"):
        build(connect_ws, **kw, sessions_dir=connect_ws / "ocb-agent" / "s")
    monkeypatch.setattr(runtime, "CHAT_MECHS", {})
    with pytest.raises(ValueError, match="no chat mech on gnosis"):
        build(connect_ws, **{**kw, "model": "connect:chat"})
    assert mock.minted == []
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "CLAUDE.md").write_text("brief\n")
    (plain / "AGENTS.md").symlink_to("CLAUDE.md")
    monkeypatch.setattr(runtime, "resolve_sandbox", lambda mode: runtime.BWRAP)
    with pytest.raises(RuntimeError, match="bubblewrap can't keep read-only"):
        build(plain, **kw)
    assert mock.minted == []


def test_a_failed_token_lookup_is_tried_again(mock):
    c = ConnectClient(mock.url, mock.token)
    chains = c.rest("GET", "/wallet")["chains"]
    broken = {k: {**v, "rpc": "http://127.0.0.1:9/"} for k, v in chains.items()}
    look = token_lookup(broken)
    assert look("gnosis", USDC) is None
    broken["gnosis"]["rpc"] = chains["gnosis"]["rpc"]  # the RPC is back: read now, not the cached failure
    assert look("gnosis", USDC) == (6, "USDC", 1.0)


def test_a_null_rpc_result_is_an_unknown_token(monkeypatch):
    """An RPC that answers {"result": null}: the token is unknown (None), not a TypeError up the pricer."""
    from olas_ocb_agent import runtime

    monkeypatch.setattr(runtime, "_eth_call", lambda rpc, to, data: None)
    assert token_lookup({"gnosis": {"rpc": "http://rpc"}})("gnosis", USDC) is None


def test_a_compaction_keeps_the_dropped_tail_on_the_record_only(tmp_path):
    seen = []

    class Record(ScriptedModel):
        def query(self, messages, on_token=None):
            seen.append(messages)
            return super().query(messages, on_token)

    sh = PersistentShell(str(tmp_path), timeout=10)
    sess = Session.new(tmp_path / "s")
    reply = "```bash\necho a\n```\n<output>made up</output>"
    a = Agent(model=Record([reply, "done", "SUMMARY"]), shell=sh, system_prompt="s", session=sess)
    a.send("go")
    a.compact()
    assert all("dropped" not in m for m in seen[-1])  # the summary request: no record-only field
    events = [json.loads(x) for x in sess.path.read_text().splitlines()]
    assert any(e["type"] == "compaction" for e in events)
    sh.close()


def test_the_harness_dir_is_git_ignored_and_its_caches_reserved(tmp_path):
    from olas_ocb_agent.workspace import CACHE_VARS

    env = Workspace.open(tmp_path).install_bin()
    assert (tmp_path / ".ocb-agent" / ".gitignore").read_text() == "*\n"
    for k in CACHE_VARS:
        assert Path(env[k]).is_dir() and k in cli.SHELL_ENV_RESERVED
    assert {"YARN_CACHE_FOLDER", "DENO_DIR", "PLAYWRIGHT_BROWSERS_PATH"} <= set(CACHE_VARS)
