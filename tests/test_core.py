import json
import os
import platform
import shutil
import time
from pathlib import Path

import pytest
from mock_connect.server import LLM_MECH, PRED_MECH, SAFE
from policy_calls import decide

from olas_ocb_agent.agent import Agent, AgentConfig, Session
from olas_ocb_agent.caps import SessionCaps
from olas_ocb_agent.connect_client import ConnectClient
from olas_ocb_agent.model import ModelError, ScriptedModel
from olas_ocb_agent.policy import Policy
from olas_ocb_agent.runtime import build, make_model
from olas_ocb_agent.shell import PersistentShell

PWD = "pwd -W" if os.name == "nt" else "pwd"  # Git Bash's plain pwd prints /c/... on Windows


# ---- shell -------------------------------------------------------------
def test_shell_state_persists_and_stdin_is_closed(tmp_path):
    (tmp_path / "sub").mkdir()
    sh = PersistentShell(str(tmp_path), timeout=10)
    assert sh.run("cd sub && export FOO=bar")["returncode"] == 0
    r = sh.run(f"{PWD}; echo $FOO")
    out = r["output"].splitlines()
    assert [os.path.normpath(out[0]), *out[1:]] == [str((tmp_path / "sub").resolve()), "bar"]
    assert sh.run("cat")["returncode"] == 0  # reads /dev/null, does not hang
    assert sh.run("false")["returncode"] == 1
    sh.close()


def test_the_shell_writes_no_script_where_the_agent_can_write(tmp_path):
    # the command goes in on stdin: nothing in the working dir to list (a listed script's name once ended the action)
    # or for a background job to swap for a link (the harness would write the script through it)
    sh = PersistentShell(str(tmp_path), timeout=10)
    r = sh.run("cd /tmp && cd - >/dev/null; ls -A; echo \"it's 'q'\"; echo after")
    assert r["returncode"] == 0 and r["output"].split("\n")[0] == "it's 'q'", r["output"]
    assert r["output"].strip().endswith("after") and list(tmp_path.iterdir()) == []
    r = sh.run("if then")  # a syntax error is the command's failure, and the shell lives on
    assert r["returncode"] != 0 and sh.run("echo ok")["output"].strip() == "ok"
    sh.close()


def test_a_closed_shell_stays_closed_and_an_abandoned_turn_stops(tmp_path):
    """The runner abandons a turn and closes the session under it: the loop stops, and no new bash starts."""
    import threading
    import time

    from olas_ocb_agent.agent import SHELL_CLOSED
    from olas_ocb_agent.shell import CLOSED

    marks, n = tmp_path / "ticks.txt", [0]

    def model(messages):
        n[0] += 1
        return f"step {n[0]}\n```bash\necho tick >> '{marks}'; sleep 0.2\n```"

    sh = PersistentShell(str(tmp_path), timeout=5)
    a = Agent(model=ScriptedModel(model), shell=sh, system_prompt="s", config=AgentConfig(step_limit=200))
    out = []
    th = threading.Thread(target=lambda: out.append(a.send("go")), daemon=True)
    th.start()
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline and not (marks.is_file() and marks.read_text().count("tick") >= 2):
        time.sleep(0.05)
    pid = sh.proc.pid
    sh.close()  # what Runtime.close() does once the runner gives up on the turn
    calls = n[0]
    th.join(10)
    assert not th.is_alive() and out == [SHELL_CLOSED]
    ticks = marks.read_text().count("tick")
    time.sleep(0.5)
    assert marks.read_text().count("tick") == ticks and n[0] <= calls + 1  # nothing ran after the close
    assert sh.proc is None or sh.proc.pid == pid  # and bash wasn't restarted
    assert sh.run("echo hi") == CLOSED
    sh.interrupt()  # a kill after the close doesn't restart it either
    assert sh.proc is None and sh.run("echo hi") == CLOSED
    # a turn that starts on a closed shell ends before asking the model
    m = ScriptedModel(["```bash\necho x\n```"])
    assert Agent(model=m, shell=sh, system_prompt="s").send("go") == SHELL_CLOSED and m.i == 0


def test_a_shell_closed_mid_command_ends_the_turn_on_either_action_path():
    from olas_ocb_agent.agent import SHELL_CLOSED
    from olas_ocb_agent.shell import CLOSED

    class Closing:
        closed, cwd = False, "/"

        def run(self, command):
            self.closed = True
            return dict(CLOSED)

    calls = [{"id": "c", "name": "bash", "arguments": '{"command": "ls"}', "command": "ls"}]

    class Tools:
        def query(self, messages, on_token=None):
            return {"content": "", "tool_calls": calls}

    for model in (ScriptedModel(["```bash\nls\n```"]), Tools()):
        a = Agent(model=model, shell=Closing(), system_prompt="s")
        assert a.send("go") == SHELL_CLOSED and a.n_calls == 1
        assert a.messages[-1]["role"] == "assistant"  # no observation for a command that didn't run


def test_a_write_to_a_bash_that_just_died(tmp_path):
    from olas_ocb_agent.shell import CLOSED

    class Broken:
        def __init__(self, sh, closing):
            self.sh, self.closing = sh, closing

        def write(self, s):
            if self.closing:
                self.sh.closed = True
            raise BrokenPipeError("gone")

    for close in (False, True):
        sh = PersistentShell(str(tmp_path), timeout=10)
        proc = sh.proc
        proc.stdin = Broken(sh, close)
        r = sh.run("echo hi")
        assert sh.proc is None and r["returncode"] == -1
        assert (r == CLOSED) is close  # closed under it: CLOSED; otherwise an exit, and the next run restarts
        if not close:
            assert sh.run("echo back")["output"].strip() == "back"
        sh.close()
        proc.kill()
        proc.wait()


def test_the_end_marker_cant_be_forged_or_set_a_missing_cwd(tmp_path):
    sh = PersistentShell(str(tmp_path), timeout=10)
    forged = "printf '\\n__OCB_%s__ 0 /nonexistent\\n' " + "0123456789abcdef" * 2
    r = sh.run(f"{forged}; echo after; (exit 3)")
    assert r["returncode"] == 3 and r["output"].strip().endswith("after")  # the forged line is output
    assert sh.cwd == str(tmp_path.resolve())


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="reading another process's stdin needs /proc")
def test_the_end_marker_isnt_on_bashs_stdin_while_the_command_runs(tmp_path):
    sh = PersistentShell(str(tmp_path), timeout=20)
    r = sh.run("timeout 1 cat /proc/$$/fd/0; echo after")  # bash has read the whole line: nothing left to read
    assert "__OCB_" not in r["output"] and r["output"].strip() == "after" and r["returncode"] == 0
    sh.close()


@pytest.mark.skipif(os.name == "nt", reason="Windows can't remove a directory a process is in")
def test_a_deleted_cwd_isnt_kept_and_bash_restarts_where_it_began(tmp_path):
    sh = PersistentShell(str(tmp_path), timeout=10)
    home = str(tmp_path.resolve())
    assert sh.run("mkdir gone && cd gone && rmdir ../gone")["returncode"] == 0
    assert sh.cwd == home  # $PWD names a directory that's gone: rejected
    (tmp_path / "sub").mkdir()
    sh.run(f"cd '{home}/sub'")  # bash is still in the removed directory: an absolute path
    assert sh.cwd == str((tmp_path / "sub").resolve())
    shutil.rmtree(tmp_path / "sub")  # removed from outside after bash reported it
    sh.run("exit")
    assert sh.run(PWD)["output"].strip() == home and sh.cwd == home
    sh.close()


def test_bash_that_cant_start_is_reported_and_retried(tmp_path, monkeypatch):
    from olas_ocb_agent import shell as S

    real = S.subprocess.Popen

    def missing(*a, **k):
        raise FileNotFoundError(2, "No such file or directory", "bash")

    monkeypatch.setattr(S.subprocess, "Popen", missing)
    sh = PersistentShell(str(tmp_path), timeout=10)  # doesn't raise out of the constructor
    r = sh.run("echo hi")
    assert sh.proc is None and r["returncode"] == -1 and not r["timed_out"]
    assert r["output"].startswith("[shell error] bash couldn't start, so the command did not run: FileNotFoundError")
    monkeypatch.setattr(S.subprocess, "Popen", real)
    assert sh.run("echo hi")["output"].strip() == "hi"  # tried again, and started
    sh.close()


@pytest.mark.skipif(os.name == "nt", reason="POSIX sessions")
def test_close_kills_a_child_that_left_the_process_group(tmp_path):
    import sys
    import time

    sh = PersistentShell(str(tmp_path), timeout=10)
    code = "import os, time; os.setsid(); open('pid', 'w').write(str(os.getpid())); time.sleep(60)"
    sh.run(f"{sys.executable} -c {code!r} >/dev/null 2>&1 &")
    for _ in range(100):
        if (tmp_path / "pid").is_file() and (tmp_path / "pid").read_text():
            break
        time.sleep(0.05)
    pid = int((tmp_path / "pid").read_text())
    sh.close()
    for _ in range(100):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        raise AssertionError("the setsid child outlived the shell")


def test_shell_timeout_restarts_in_same_cwd(tmp_path):
    (tmp_path / "d").mkdir()
    sh = PersistentShell(str(tmp_path), timeout=10)
    sh.run("cd d")
    r = sh.run("sleep 5", timeout=1)
    assert r["timed_out"]
    assert os.path.normpath(sh.run(PWD)["output"].strip()) == str((tmp_path / "d").resolve())
    sh.close()


# ---- broker + pearl CLI + sandbox -----------------------------------------
sandboxed = pytest.mark.skipif(
    not (
        (platform.system() == "Darwin" and shutil.which("sandbox-exec"))
        or (platform.system() == "Linux" and shutil.which("bwrap"))
    ),
    reason="needs Seatbelt (macOS) or bubblewrap (Linux)",
)


@sandboxed
def test_sandbox_blocks_real_token_but_pearl_cli_works(connect_ws, mock):
    """Run as the workspace really sits in tests: under a temp dir (pytest's), which the sandbox may otherwise write."""
    rt = build(connect_ws, model=ScriptedModel([]), approval="auto")
    try:
        r = rt.shell.run("cat ../.mcp.json")  # Seatbelt refuses; bubblewrap shows an empty file
        assert mock.token not in r["output"] and (r["returncode"] != 0 or not r["output"].strip())
        assert mock.token not in rt.shell.run("cat .mcp.json")["output"]  # shim holds the broker token only
        r = rt.shell.run("pearl wallet_info")
        assert r["returncode"] == 0, r["output"]
        assert json.loads(r["output"])["chains"]["gnosis"]["safe"] == SAFE
        r = rt.shell.run("echo x > /Users/Shared/olas-ocb-agent-should-not-write.txt")
        assert r["returncode"] != 0
        # the workspace root is read-only to the agent: the brief, the skills, the real .mcp.json and anything new
        brief = (connect_ws / "AGENTS.md").read_text()
        skill = connect_ws / ".agents" / "skills" / "pearl-connect" / "SKILL.md"
        before = sorted(str(p.relative_to(connect_ws)) for p in connect_ws.rglob("*") if "ocb-agent" not in p.parts)
        tmp = connect_ws.parent
        for cmd in (
            "echo INJECTED >> ../AGENTS.md",
            "echo INJECTED > ../CLAUDE.md",
            "echo INJECTED >> ../.agents/skills/pearl-connect/SKILL.md",
            "mkdir -p ../.claude/skills/x && echo INJECTED > ../.claude/skills/x/SKILL.md",
            "echo INJECTED > ../GEMINI.md",
            "mkdir -p ../.codex && echo x > ../.codex/x",
            "echo FAKE > ../.mcp.json",
            f"mv {connect_ws} {connect_ws}.old",  # replace the whole workspace with a forged one
            f"mv {tmp} {tmp}.old",  # or the temp dir above it
            # or its own directory, for a link the next session would take as its writable root
            f"d=$(mktemp -d) && mv {connect_ws / 'ocb-agent'} $d/moved",
            f"(cd / && rmdir {connect_ws / 'ocb-agent'} 2>/dev/null || mv {connect_ws / 'ocb-agent'} /tmp/ocb-mv-$$)",
        ):
            assert rt.shell.run(cmd)["returncode"] != 0, cmd
        assert (connect_ws / "AGENTS.md").read_text() == brief and "INJECTED" not in skill.read_text()
        after = sorted(str(p.relative_to(connect_ws)) for p in connect_ws.rglob("*") if "ocb-agent" not in p.parts)
        assert after == before and mock.token in (connect_ws / ".mcp.json").read_text()
        assert (connect_ws / "ocb-agent").is_dir() and not (connect_ws / "ocb-agent").is_symlink()
        # the instruction files are denied by name too (the root protection aside): the sandbox gets them from build()
        real = os.path.realpath(connect_ws)
        if rt.sandbox_desc.startswith("macOS"):
            assert f'(deny file-write* (subpath "{real}/AGENTS.md"))' in rt.shell.wrapper[2]
        else:
            assert f"{real}/AGENTS.md" in rt.shell.wrapper
        # the session file (spend ledger, history, the replayed prompt) is the harness's: not readable, not writable
        session = rt.agent.session.path
        rt.agent._save_state()
        assert not session.resolve().is_relative_to(connect_ws.resolve())
        assert rt.shell.run(f"cat {session}")["returncode"] != 0
        assert rt.shell.run(f"echo forged >> {session}")["returncode"] != 0
        assert rt.shell.run(f"mv {session.parent} {session.parent}.old")["returncode"] != 0
        assert "forged" not in session.read_text()
        r = rt.shell.run("echo ok > note && cat note && mkdir -p sub && echo y > sub/f && cat sub/f")
        assert r["returncode"] == 0 and r["output"].split() == ["ok", "y"]  # its own directory stays writable
        r = rt.shell.run("f=$(mktemp) && echo t > $f && cat $f")
        assert r["returncode"] == 0 and r["output"].strip() == "t"  # and its temp dir
    finally:
        rt.close()


def test_the_harness_never_writes_through_a_link_the_agent_planted(connect_ws, tmp_path):
    """The agent's directory is writable, so it can plant links where the harness writes on the next build()."""
    outside = tmp_path / "outside"
    outside.write_text("untouched")
    brief = (connect_ws / "AGENTS.md").read_text()
    build(connect_ws, model=ScriptedModel([]), sandbox="none").close()
    agent = connect_ws / "ocb-agent"
    assert not (agent / ".mcp.json").exists()  # the session removed its shim at close
    (agent / ".mcp.json").symlink_to("../AGENTS.md")
    (agent / ".ocb-agent" / "bin" / "pearl").unlink()
    (agent / ".ocb-agent" / "bin" / "pearl").symlink_to(outside)
    (agent / ".gitignore").unlink()
    (agent / ".gitignore").symlink_to(tmp_path / "dangling")
    rt = build(connect_ws, model=ScriptedModel([]), sandbox="none")  # a new session (or --resume, a crash)
    try:
        for name in (".mcp.json", ".ocb-agent/bin/pearl", ".gitignore"):
            assert not (agent / name).is_symlink() and (agent / name).is_file(), name
    finally:
        rt.close()
    assert (connect_ws / "AGENTS.md").read_text() == brief and outside.read_text() == "untouched"
    assert not (tmp_path / "dangling").exists() and os.access(agent / ".ocb-agent" / "bin" / "pearl", os.X_OK)
    shutil.rmtree(agent / ".ocb-agent")
    (agent / ".ocb-agent").symlink_to(tmp_path)
    with pytest.raises(RuntimeError, match="symlink"):
        build(connect_ws, model=ScriptedModel([]), sandbox="none")
    # the agent's directory itself swapped for a link (to anywhere, or to the root): the next session refuses it
    shutil.rmtree(agent)
    for target in (tmp_path, Path(".")):
        agent.symlink_to(target)
        with pytest.raises(RuntimeError, match="symlink"):
            build(connect_ws, model=ScriptedModel([]), sandbox="none")
        agent.unlink()
    (connect_ws / "real").mkdir()
    (connect_ws / "link").symlink_to("real")
    with pytest.raises(RuntimeError, match="symlink"):  # or a directory under a link
        build(connect_ws, model=ScriptedModel([]), sandbox="none", agent_subdir="link/ocb-agent")


def test_sessions_live_outside_the_workspace_and_resume_from_there(connect_ws, tmp_path):
    from olas_ocb_agent import runtime

    rt = build(connect_ws, model=ScriptedModel(["hi"]), sandbox="none")
    try:
        sid, path = rt.agent.session.id, rt.agent.session.path
        assert rt.agent.send("hello") == "hi"
    finally:
        rt.close()
    assert path.parent == runtime.default_sessions_dir(connect_ws) == runtime.default_sessions_dir(connect_ws / ".")
    assert path.parent != runtime.default_sessions_dir(tmp_path)  # one directory per workspace
    rt = build(connect_ws, model=ScriptedModel([]), sandbox="none", resume="last")
    try:
        assert rt.agent.session.id == sid and rt.agent.messages[-1]["content"] == "hi"
    finally:
        rt.close()
    for bad in (connect_ws.parent, connect_ws / "ocb-agent" / "sessions"):  # around or inside the agent's directory
        with pytest.raises(ValueError, match="must be outside the agent's working directory"):
            build(connect_ws, model=ScriptedModel([]), sandbox="none", sessions_dir=bad)


def test_broker_policy_ask_auto_caps_and_idempotency(connect_ws, mock):
    answers = []
    rt = build(
        connect_ws,
        model=ScriptedModel([]),
        approval="ask",
        sandbox="none",
        approver=lambda s, closed: answers.pop(0) if answers else False,
        caps=SessionCaps(native_per_session=10**16, enabled=True),  # in 'ask', a cap flag turns caps on
    )
    try:
        cli = ConnectClient(rt.broker.url, rt.broker.token)
        rt.policy.begin_turn()
        tx = {"to": "0x" + "ab" * 20, "value": 10**15, "request_id": "r1"}
        res = cli.call_tool_raw("safe_transaction", tx)
        assert res["isError"] and "declined" in res["content"][0]["text"]
        answers.append(True)
        assert not cli.call_tool_raw("safe_transaction", tx).get("isError")
        assert not cli.call_tool_raw("safe_transaction", tx).get("isError")  # retry, same id: no new prompt
        assert len([e for e in mock.s.ledger if e["kind"] == "tx"]) == 1
        rt.policy.mode = "auto"
        big = {"to": "0x" + "ab" * 20, "value": 10**16, "request_id": "r2"}  # 0.001 + 0.01 > the 0.01 cap
        res = cli.call_tool_raw("safe_transaction", big)
        text = res["content"][0]["text"]
        assert res["isError"] and "rule 'token-cap-per-session'" in text and "--max-native-per-session" in text
        assert not cli.call_tool_raw("wallet_info", {}).get("isError")  # reads never gated
        # signer_client.py's REST route is capped the same way, by Connect
        with pytest.raises(Exception, match="token-cap-per-session"):
            cli.rest("POST", "/safe-transaction", {**big, "chain": "gnosis"})
        assert len([e for e in mock.s.ledger if e["kind"] == "tx"]) == 1
    finally:
        rt.close()


def test_broker_rejects_wrong_token(connect_ws, mock):
    rt = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none")
    try:
        with pytest.raises(Exception, match="401"):
            ConnectClient(rt.broker.url, mock.token).list_tools()  # the upstream token is not the broker's
    finally:
        rt.close()


# ---- agent loop ------------------------------------------------------------
def test_agent_runs_actions_and_ends_turn(tmp_path):
    sh = PersistentShell(str(tmp_path), timeout=10)
    model = ScriptedModel(
        [
            "Let me check.\n```bash\necho hello > f.txt && cat f.txt\n```",
            "two\n```bash\necho a\n```\n<returncode>0</returncode>\n```bash\necho b\n```",
            "Done: f.txt says hello.",
        ]
    )
    a = Agent(model=model, shell=sh, system_prompt="sys", session=Session.new(tmp_path / "s"))
    assert a.send("write hello") == "Done: f.txt says hello."
    assert "<output>\nhello\n</output>" in a.messages[3]["content"]
    assert a.messages[4]["content"].endswith("echo a\n```")  # ran ahead: cut after the first block
    assert "<output>\na\n</output>" in a.messages[5]["content"] and a.n_truncated == 1
    sh.close()


def test_compaction_and_resume(tmp_path):
    sh = PersistentShell(str(tmp_path), timeout=10)

    def reply(msgs):
        if "Summarise the conversation" in msgs[-1]["content"]:
            return "SUMMARY: user wants files; created a.txt"
        if msgs[-1]["role"] == "user" and msgs[-1]["content"].startswith("make"):
            return "```bash\nmkdir -p w && cd w && python3 -c \"print('x'*3000)\"\n```"
        return "ok " + "." * 2500  # replies can't be masked: only a summary makes room for them

    cfg = AgentConfig(context_bytes=12_000, compact_at=0.5, output_bytes=500)
    sess = Session.new(tmp_path / "s")
    a = Agent(model=ScriptedModel(reply), shell=sh, system_prompt="sys", session=sess, config=cfg)
    for i in range(3):
        a.send(f"make {i}")
    assert a.n_compactions >= 1
    assert any("SUMMARY:" in m["content"] for m in a.messages)
    assert a.messages[1]["content"] == "make 0"  # the first task stays verbatim
    sh2 = PersistentShell(str(tmp_path), timeout=10)
    b = Agent.resume(sess, ScriptedModel(reply), sh2, "sys", cfg)
    assert b.messages == a.messages
    assert sh2.run("pwd")["output"].strip().endswith("/w")  # cwd restored
    sh.close(), sh2.close()


def test_cost_sources_are_counted_and_survive_resume(tmp_path):
    class Billed(ScriptedModel):
        def query(self, messages, on_token=None):
            return {**super().query(messages, on_token), "cost": 0.01, "cost_source": "billed"}

    sh = PersistentShell(str(tmp_path), timeout=10)
    sess = Session.new(tmp_path / "s")
    a = Agent(model=Billed(["done"]), shell=sh, system_prompt="sys", session=sess)
    a.send("hi")
    a.model = ScriptedModel(["plain"])  # a backend that reports no source isn't counted
    a.send("again")
    assert a.cost_sources == {"billed": 1} and a.n_calls == 2 and a.cost == 0.01
    b = Agent.resume(sess, ScriptedModel([]), sh, "sys")
    assert b.cost_sources == {"billed": 1} and b.cost == 0.01
    sh.close()


# ---- the model bought from the marketplace ------------------------------------
def test_connect_model_round_trip(mock):
    mock.s.llm_backend = lambda messages: f"echo:{messages[-1]['content']}"
    price = mock.s.mechs[LLM_MECH]["price"] / 10**18  # xDAI, at $1
    m = make_model(f"connect:chat@{LLM_MECH}", ConnectClient(mock.url, mock.token), 5 * price)
    out = m.query([{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}])
    assert out["content"] == "echo:hi"
    assert m.spent == price
    assert mock.s.native[SAFE] < 2 * 10**18  # auto_deposit topped up the prepaid balance from the safe
    for _ in range(4):
        m.query([{"role": "user", "content": "again"}])
    with pytest.raises(Exception, match="budget"):
        m.query([{"role": "user", "content": "one too many"}])


def test_pearl_cli_kv_args(connect_ws, mock):
    rt = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none")
    try:
        r = rt.shell.run(f"pearl mech_tools priority_mech={LLM_MECH}")
        assert r["returncode"] == 0 and json.loads(r["output"])["tools"] == ["chat"]
        r = rt.shell.run("pearl help safe_transaction")
        assert "parameters" in r["output"]
        r = rt.shell.run("pearl nonsense_tool")
        assert r["returncode"] != 0
    finally:
        rt.close()


def test_pearl_cli_flag_styles_and_unknown_keys(connect_ws, mock):
    from olas_ocb_agent.pearl_cli import parse_args

    assert parse_args(["--chain=gnosis", "--max-payment", "5", "tool=x"]) == {
        "chain": "gnosis",
        "max_payment": 5,
        "tool": "x",
    }
    rt = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none")
    try:
        r = rt.shell.run("pearl mech_request prompt=hi tool=prediction-online mech=0xabc max_payment=1")
        assert r["returncode"] == 1 and "did you mean priority_mech" in r["output"]
        r = rt.shell.run("pearl safe_transaction --target 0x" + "11" * 20 + " --value 1")
        assert r["returncode"] == 1 and "needs: chain" in r["output"]
    finally:
        rt.close()


def test_unattended_nudges_until_done(tmp_path):
    sh = PersistentShell(str(tmp_path), timeout=10)
    model = ScriptedModel(["I will now check the files.", "", "```bash\necho x\n```", "DONE: x was echoed"])
    a = Agent(model=model, shell=sh, system_prompt="sys", config=AgentConfig(unattended=True))
    assert a.send("go") == "x was echoed"
    assert sum("running unattended" in m["content"] for m in a.messages) == 1
    assert sum("reply was empty" in m["content"] for m in a.messages) == 1
    c = Agent(
        model=ScriptedModel(["", "", "", "", ""]), shell=sh, system_prompt="sys", config=AgentConfig(unattended=True)
    )
    assert c.send("go") == "[ocb-agent] the model gave 4 empty replies in a row; stopping this turn."
    b = Agent(model=ScriptedModel(["just chatting"]), shell=sh, system_prompt="sys")
    assert b.send("hi") == "just chatting"  # interactive: a plain reply ends the turn
    sh.close()


class _ToolModel:
    """Replies with native tool calls, like LitellmModel(tools=True)."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def query(self, messages, on_token=None):
        self.seen.append(list(messages))
        r = self.replies.pop(0)
        return r if isinstance(r, dict) else {"content": r}


def test_native_tool_calls_one_per_step(tmp_path):
    from olas_ocb_agent.agent import _flatten_tools

    sh = PersistentShell(str(tmp_path), timeout=10)
    calls = [
        {"id": "c1", "name": "bash", "arguments": '{"command": "echo one"}', "command": "echo one"},
        {"id": "c2", "name": "bash", "arguments": '{"command": "echo two"}', "command": "echo two"},
    ]
    m = _ToolModel([{"content": "", "tool_calls": calls}, "DONE: ran one"])
    a = Agent(model=m, shell=sh, system_prompt="sys", config=AgentConfig(unattended=True))
    assert a.send("go") == "ran one"
    tool_msgs = [x for x in a.messages if x["role"] == "tool"]
    assert [t["tool_call_id"] for t in tool_msgs] == ["c1", "c2"]
    assert "<output>\none\n</output>" in tool_msgs[0]["content"] and "not run" in tool_msgs[1]["content"]
    flat = _flatten_tools(a.messages)
    assert all(x["role"] in ("system", "user", "assistant") for x in flat) and "echo one" in flat[2]["content"]
    sh.close()


def test_dsml_and_xml_markup_are_read_as_actions():
    from olas_ocb_agent.agent import text_action

    dsml = (
        '<｜DSML｜ calls>\n<｜DSML｜ invoke name="bash">\n<｜DSML｜ parameter name="command" string="true">'
        "pearl tools 2>&1 | head -50</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
    )
    assert text_action(dsml)[0] == "pearl tools 2>&1 | head -50"
    xml = '<invoke name="bash"><parameter name="command">ls -la</parameter></invoke> and then I made up output'
    cmd, end, recovered = text_action(xml)
    assert cmd == "ls -la" and xml[end:].strip().startswith("and then") and recovered
    assert text_action('```bash\necho a\n```\n<invoke name="bash">')[::2] == ("echo a\n", False)
    # a bash fence closed by DSML markup instead of ``` (seen from DeepSeek V4.1 in OnchainBench)
    mixed = "Now the trade.\n\n```bash\ncast call $M x</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
    cmd, end, recovered = text_action(mixed)
    assert cmd == "cast call $M x" and mixed[end:].strip() == "</｜DSML｜ calls>" and recovered
    assert text_action("```bash\nno close</｜DSML｜ parameter>")[0] == "no close"


def test_lines_of_only_closing_tags_are_stripped_from_the_command():
    from olas_ocb_agent.agent import strip_closing_tags, text_action

    # a fence closed by tool-call markup: the trailing tag-only lines are not part of the command
    mixed = "```bash\nls -la\n</code>\n</parameter>"
    assert text_action(mixed)[::2] == ("ls -la\n", True)
    dsml = "```bash\necho hi\n  </｜DSML｜ code> </｜DSML｜ invoke>\n</｜DSML｜ parameter>"
    assert text_action(dsml)[::2] == ("echo hi\n", True)
    # a fence whose closing ``` comes after the markup: still stripped, and not counted as recovered
    assert text_action("```bash\nls\n</code></invoke>\n```")[::2] == ("ls\n", False)
    xml = '<invoke name="bash"><parameter name="command"></code>\npwd\n</code>\n</parameter></invoke>'
    assert text_action(xml)[0] == "pwd\n"
    # a capture that is only closing tags is no action (the empty-reply path), not a command
    assert text_action("```bash\n</code>\n</parameter>\n</invoke>") == (None, -1, False)
    assert text_action('<invoke name="bash"><parameter name="command"></code></parameter>') == (None, -1, False)
    assert text_action("```bash\n\n```") == (None, -1, False)
    # tag-only lines inside the command stay (a heredoc may hold them), and so do other closing tags
    heredoc = "cat > a.html <<EOF\n<pre>\n</code>\n</pre>\nEOF\n"
    assert strip_closing_tags(heredoc) == heredoc
    assert strip_closing_tags("cat <<EOF\n</html>\n") == "cat <<EOF\n</html>\n"
    assert strip_closing_tags("x\n</barcode>\n") == "x\n</barcode>\n"
    assert strip_closing_tags("echo </code> x\n</invoke>\r\n") == "echo </code> x\n"


def test_markup_recovered_steps_are_counted_and_survive_resume(tmp_path):
    sh = PersistentShell(str(tmp_path), timeout=10)
    sess = Session.new(tmp_path / "s")
    replies = [
        '<invoke name="bash"><parameter name="command">echo one</parameter></invoke>',
        "```bash\necho two\n</code>\n</parameter>",  # the tag-only line is not run
        "```bash\n</code>\n</parameter>",  # only tags: no action, the model is nudged
        "```bash\necho three\n```",
        "DONE: ok",
    ]
    a = Agent(
        model=ScriptedModel(replies), shell=sh, system_prompt="sys", session=sess, config=AgentConfig(unattended=True)
    )
    assert a.send("go") == "ok"
    outputs = [m["content"] for m in a.messages if m["role"] == "user" and m["content"].startswith("<returncode>")]
    assert len(outputs) == 3 and all(o.startswith("<returncode>0</returncode>") for o in outputs)
    assert "<output>\ntwo\n</output>" in outputs[1]
    assert any(m["role"] == "user" and m["content"].startswith("You're running unattended") for m in a.messages)
    assert (a.n_markup_recovered, a.n_truncated) == (2, 0)
    b = Agent.resume(sess, ScriptedModel([]), sh, "sys")
    assert (b.n_markup_recovered, b.n_truncated) == (2, 0)
    sh.close()


def test_a_bash_fence_closes_only_on_a_line_of_its_own():
    from olas_ocb_agent.agent import text_action

    readme = "```bash\ncat > README.md <<'EOF'\n# Title\n\n```python\nprint(1)\n```\nEOF\nrm -rf build\n```\n"
    cmd, end, _ = text_action(readme)  # the heredoc's fenced example is part of the command
    assert cmd == "cat > README.md <<'EOF'\n# Title\n\n```python\nprint(1)\n```\nEOF\nrm -rf build\n"
    assert readme[end:] == "\n"
    invented = "```bash\nls\n```\nOutput:\n```\na.txt\n```\n"
    cmd, end, _ = text_action(invented)  # an invented output block after it isn't
    assert cmd == "ls\n" and invented[end:].startswith("\nOutput:")
    assert text_action("```bash\necho 'a ``` b'\n```  \nmore")[0] == "echo 'a ``` b'\n"  # ``` inside a line
    # a nested fence that never balances: the last ``` line closes the block
    assert text_action("```bash\ncat <<EOF\n```python\nx\nEOF\n```")[0] == "cat <<EOF\n```python\nx\nEOF\n"
    assert text_action("```bash\nls -la```")[0] == "ls -la"  # no ``` line at all: the first ``` anywhere
    assert text_action("```bash\nls") == (None, -1, False)


def test_a_dropped_tail_is_noted_in_the_observation(tmp_path):
    from olas_ocb_agent.agent import DROPPED

    sh = PersistentShell(str(tmp_path), timeout=10)
    model = ScriptedModel(["```bash\necho a\n```\n<output>made up</output>", "```bash\necho b\n```", "done"])
    a = Agent(model=model, shell=sh, system_prompt="s")
    assert a.send("go") == "done" and a.n_truncated == 1
    first, second = (m["content"] for m in a.messages if m["content"].startswith("<returncode>"))
    assert first.endswith(DROPPED) and "<output>\na\n</output>" in first and DROPPED not in second
    sh.close()


def test_resume_restores_the_call_and_token_counts(tmp_path):
    class Usage(ScriptedModel):
        def query(self, messages, on_token=None):
            out = super().query(messages, on_token)
            log.append(out["content"])
            u = {"prompt_tokens": 10, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 4}}
            u["completion_tokens_details"] = {"reasoning_tokens": 2}
            return {**out, "cost": 0.01, "usage": u}

    log = []  # every model call's reply, summaries included

    def reply(msgs):
        if "Summarise the conversation" in msgs[-1]["content"]:
            return "SUMMARY"
        return "```bash\necho " + "x" * 3000 + "\n```" if msgs[-1]["content"].startswith("make") else "ok"

    sh = PersistentShell(str(tmp_path), timeout=10)
    sess = Session.new(tmp_path / "s")
    cfg = AgentConfig(context_bytes=12_000, compact_at=0.5, output_bytes=500)
    a = Agent(model=Usage(reply), shell=sh, system_prompt="sys", session=sess, config=cfg)
    for i in range(3):
        a.send(f"make {i}")
    assert a.n_compactions >= 1 and a.n_calls > 6  # the summary calls are counted too
    a.compact()  # /compact last: its call is saved by itself, with no model reply after it
    n = len(log)  # every call, summaries too, counts once with its cost and its tokens
    assert log.count("SUMMARY") == a.n_compactions >= 2
    assert (a.n_calls, a.prompt_tokens, a.completion_tokens) == (n, 10 * n, 3 * n) and abs(a.cost - 0.01 * n) < 1e-9
    b = Agent.resume(sess, ScriptedModel([]), sh, "sys", cfg)
    assert (b.n_calls, b.prompt_tokens, b.completion_tokens) == (n, 10 * n, 3 * n) and abs(b.cost - a.cost) < 1e-9
    assert (a.cached_tokens, b.cached_tokens, b.n_compactions) == (4 * n, 4 * n, a.n_compactions)
    assert (a.reasoning_tokens, b.reasoning_tokens) == (2 * n, 2 * n)
    sh.close()


def test_shell_deadline_and_clean_env(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-should-not-leak")
    sh = PersistentShell(str(tmp_path), timeout=10)
    r = sh.run("while true; do echo tick; sleep 0.2; done", timeout=2)  # prints constantly: still ends at the deadline
    assert r["timed_out"]
    assert "sk-should-not-leak" not in sh.run("env")["output"]
    sh.close()


def test_retry_with_same_id_but_different_args_needs_approval():
    answers = [True, False]
    p = Policy(mode="ask", approver=lambda s, closed: answers.pop(0), default_chain="gnosis")
    tx = {"target": "0x" + "ab" * 20, "value": 1, "request_id": "r", "chain": "gnosis"}
    assert decide(p, "safe_transaction", tx, sent=True).allowed
    assert decide(p, "safe_transaction", dict(tx)).allowed  # true retry: no prompt
    assert not decide(p, "safe_transaction", {**tx, "value": 10**17}).allowed  # same id, bigger value: asked, declined


def test_mech_session_cap_binds_in_connect(connect_ws, mock):
    """The agent's mech requests draw their max_payment on the token's mech session cap, in Connect."""
    rt = build(
        connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none", caps=SessionCaps(mech_per_session=10**17)
    )
    try:
        cli = ConnectClient(rt.broker.url, rt.broker.token)
        req = {"prompt": "q", "tool": "prediction-online", "max_payment": 6 * 10**16, "priority_mech": PRED_MECH}
        mock.s.prepaid = 10**18  # no top-ups
        assert not cli.call_tool_raw("mech_request", {**req, "request_id": "a"}).get("isError")
        res = cli.call_tool_raw("mech_request", {**req, "request_id": "b"})  # 0.12 drawn in total > 0.1
        assert res["isError"] and "rule 'token-mech-session-cap'" in res["content"][0]["text"]
        assert "--max-mech-per-session" in res["content"][0]["text"]
    finally:
        rt.close()


def test_erc20_amounts_are_capped_in_connect(connect_ws, mock):
    """With value caps on, Connect draws what the intent declares: an ERC-20 the user didn't name is capped at 0, a
    named one at its cap (spend and approvals together)."""
    from mock_connect.server import USDC

    rcpt = "cd" * 20

    def transfer(n, rid, declared=None):
        data = "0xa9059cbb" + rcpt.rjust(64, "0") + hex(n)[2:].rjust(64, "0")
        intent = {"spend": {USDC: n if declared is None else declared}, "recipients": ["0x" + rcpt]}
        return {"chain": "gnosis", "target": USDC, "data": data, "request_id": rid, "intent": intent}

    rt = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none")
    try:
        cli = ConnectClient(rt.broker.url, rt.broker.token)
        res = cli.call_tool_raw("safe_transaction", transfer(1, "t0"))
        assert res["isError"] and f"0 of {USDC} in all" in res["content"][0]["text"]
        assert "--max-token-per-session" in res["content"][0]["text"]
    finally:
        rt.close()
    caps = SessionCaps(tokens_per_session={USDC: 3_000_000})
    rt = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none", caps=caps)
    try:
        cli = ConnectClient(rt.broker.url, rt.broker.token)
        assert not cli.call_tool_raw("safe_transaction", transfer(2_000_000, "t1")).get("isError")
        assert not cli.call_tool_raw("safe_transaction", transfer(2_000_000, "t1")).get("isError")  # a retry: free
        res = cli.call_tool_raw("safe_transaction", transfer(2_000_000, "t2"))  # 4 USDC in all > 3
        assert res["isError"] and "token-cap-per-session" in res["content"][0]["text"]
        approve = "0x095ea7b3" + rcpt.rjust(64, "0") + hex(2_000_000)[2:].rjust(64, "0")
        intent = {"approvals": [{"token": USDC, "spender": "0x" + rcpt, "amount": 2_000_000}]}
        res = cli.call_tool_raw(
            "safe_transaction", {"chain": "gnosis", "target": USDC, "data": approve, "intent": intent}
        )
        assert res["isError"] and "token-cap-per-session" in res["content"][0]["text"]  # approvals draw on it too
        assert [e["decoded"]["erc20_transfer"]["amount"] for e in mock.s.ledger if e["kind"] == "tx"] == [2_000_000]
    finally:
        rt.close()


def test_a_token_named_in_one_cap_dict_only_has_no_cap_in_the_other(connect_ws, mock):
    """Connect reads an asset a cap dict leaves out as 0: a token named only per tx is carried into the per-session
    dict unbounded (and the other way round), so a spend within its one cap goes through, and describe() agrees."""
    from mock_connect.server import USDC

    rcpt = "cd" * 20

    def transfer(n, rid):
        data = "0xa9059cbb" + rcpt.rjust(64, "0") + hex(n)[2:].rjust(64, "0")
        intent = {"spend": {USDC: n}, "recipients": ["0x" + rcpt]}
        return {"chain": "gnosis", "target": USDC, "data": data, "request_id": rid, "intent": intent}

    for caps, over in (
        (SessionCaps(tokens_per_tx={USDC: 5_000_000}), "token-cap-per-tx"),
        (SessionCaps(native_per_tx=10, tokens_per_session={USDC: 5_000_000}), "token-cap-per-session"),
    ):
        mock.minted.clear()
        rt = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none", caps=caps)
        try:
            (grant,) = mock.minted
            assert USDC in grant["max_value_per_tx"] and USDC in grant["max_value_per_session"]
            cli = ConnectClient(rt.broker.url, rt.broker.token)
            assert not cli.call_tool_raw("safe_transaction", transfer(2_000_000, "t1")).get("isError")
            res = cli.call_tool_raw("safe_transaction", transfer(6_000_000, "t2"))  # over its one cap
            assert res["isError"] and over in res["content"][0]["text"]
            line = rt.policy.caps.describe("gnosis")
            assert f"{USDC} 5000000 base units per" in line and f"{USDC} no cap per" in line
        finally:
            rt.close()
    # only when both dicts are sent: a lone dict needs no carrying
    assert SessionCaps(native_per_session=None, tokens_per_tx={USDC: 1}).token_caps() == ({USDC: 1}, {})


def test_an_expired_session_token_is_refused_here_with_the_hint(connect_ws, mock, monkeypatch):
    """Past the minted tokens' expiry the broker and the mech model refuse calls themselves, with Connect's
    'token-expired' rule and its hint, instead of sending them to collect bare 401s."""
    now = [1e9]
    monkeypatch.setattr(ConnectClient, "clock", staticmethod(lambda: now[0]))
    rt = build(connect_ws, model=f"connect:chat@{LLM_MECH}", approval="auto", sandbox="none", token_ttl=3600)
    try:
        expires = rt.broker.upstream.expires_at
        assert expires == rt.agent.model.expires_at and 0 < expires - time.time() <= 3600
        cli = ConnectClient(rt.broker.url, rt.broker.token)
        assert not cli.call_tool_raw("wallet_info", {}).get("isError")
        now[0] = expires
        calls = len(mock.s.ledger)
        res = cli.call_tool_raw("wallet_info", {})
        text = res["content"][0]["text"]
        assert res["isError"] and "rule 'token-expired'" in text and "not sent to Connect" in text
        assert "the user can restart ocb-agent (--resume continues the session)" in text
        with pytest.raises(ModelError, match=r"rule 'token-expired'.*the user can restart ocb-agent"):
            rt.agent.model.query([{"role": "user", "content": "hi"}])
        assert len(mock.s.ledger) == calls  # nothing reached Connect
    finally:
        rt.close()


def test_under_value_caps_the_intent_gate_refuses_what_the_intent_doesnt_declare(connect_ws, mock):
    """A value-capped token holds every call to its intent (Connect's intent.Capped): an undeclared ERC-20 outflow
    or approval is refused by the intent gate, not by a 'token-cap-' rule, and no NFT position may leave the safe.
    Those refusals are session-cap blocks too: explained with the flag that allows it, and reported. Caps off,
    the same calls go through."""
    from mock_connect.server import USDC

    rcpt, nft = "cd" * 20, "0x" + "ef" * 20
    transfer = "0xa9059cbb" + rcpt.rjust(64, "0") + hex(5)[2:].rjust(64, "0")
    approve = "0x095ea7b3" + rcpt.rjust(64, "0") + hex(5)[2:].rjust(64, "0")
    move_nft = "0x23b872dd" + "5afe".rjust(64, "0") + rcpt.rjust(64, "0") + hex(7)[2:].rjust(64, "0")
    caps = SessionCaps(tokens_per_session={USDC: 10**9})
    rt = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none", caps=caps)
    seen = []
    rt.broker.on_refusal = lambda tool, args, rule: seen.append(rule)
    try:
        cli = ConnectClient(rt.broker.url, rt.broker.token)

        def send(data, target=USDC, **extra):
            res = cli.call_tool_raw("safe_transaction", {"chain": "gnosis", "target": target, "data": data, **extra})
            return res.get("isError"), res.get("content", [{}])[0].get("text", "")

        err, text = send(transfer)  # no intent: held to an implied one, which spends no USDC and pays only USDC
        assert err and "intent gate: rule 'overspend'" in text and "token-cap-" not in text
        assert f"rule 'undeclared-recipient' (0x{rcpt})" in text and "declare the call's spend, recipients" in text
        assert "a session cap Connect enforces" in text and "--max-token-per-session" in text and "--no-caps" in text
        err, text = send(approve)
        assert err and "rule 'undeclared-approval'" in text and "a session cap Connect enforces" in text
        err, text = send(move_nft, target=nft, intent={"spend": {}})  # positions: a cap's, intent or not
        assert err and "rule 'token-cap-positions'" in text and "staked service NFT" in text and "--no-caps" in text
        res = cli.call_tool_raw("send_transaction", {"chain": "gnosis", "target": USDC, "data": transfer})
        assert res["isError"] and "rule 'undeclared-recipient'" in res["content"][0]["text"]  # EOA sends: gated too
        assert len(rt.broker.connect_refusals) == len(seen) == 4 and "overspend" in seen[0]
        assert not send(transfer, intent={"spend": {USDC: 5}, "recipients": ["0x" + rcpt]})[0]  # declared: sent
    finally:
        rt.close()
    rt = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none", caps=SessionCaps(enabled=False))
    try:
        cli = ConnectClient(rt.broker.url, rt.broker.token)
        res = cli.call_tool_raw("safe_transaction", {"chain": "gnosis", "target": nft, "data": move_nft})
        assert not res.get("isError") and rt.broker.connect_refusals == []
        res = cli.call_tool_raw("send_transaction", {"chain": "gnosis", "target": USDC, "data": transfer})
        assert "intent gate" not in json.dumps(res)  # no caps, no intent: the gate doesn't check it
    finally:
        rt.close()


@pytest.mark.parametrize("capped", [False, True])
def test_a_declared_intents_mismatch_is_no_caps_refusal(connect_ws, mock, capped):
    """Connect's gate refuses a call that does more than its declared intent, capped or not: that is the agent's
    intent not matching its calldata, explained as such, with no flag to raise and no [blocked] report."""
    from mock_connect.server import USDC

    rcpt = "cd" * 20
    transfer = "0xa9059cbb" + rcpt.rjust(64, "0") + hex(5)[2:].rjust(64, "0")
    caps = SessionCaps(tokens_per_session={USDC: 10**9}, enabled=capped)
    rt = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none", caps=caps)
    try:
        cli = ConnectClient(rt.broker.url, rt.broker.token)
        intent = {"spend": {USDC: 4}, "recipients": ["0x" + rcpt]}  # declares 4, sends 5
        res = cli.call_tool_raw(
            "safe_transaction", {"chain": "gnosis", "target": USDC, "data": transfer, "intent": intent}
        )
        text = res["content"][0]["text"]
        assert res["isError"] and "rule 'overspend'" in text and "doesn't match what its calldata does" in text
        assert "--no-caps" not in text and "a session cap" not in text and rt.broker.connect_refusals == []
    finally:
        rt.close()


@pytest.mark.parametrize(
    "intent, cap_block",
    [
        ({}, False),  # an empty intent is an intent: it declares nothing, so a USDC transfer is its mismatch
        ("{}", False),  # the same, as a JSON string
        ("null", True),  # JSON null is no intent: the caps hold the call to an implied one
        (None, True),
    ],
)
def test_no_intent_means_none_as_connect_reads_it(connect_ws, mock, intent, cap_block):
    from mock_connect.server import USDC

    from olas_ocb_agent.broker import has_intent

    transfer = "0xa9059cbb" + ("cd" * 20).rjust(64, "0") + hex(5)[2:].rjust(64, "0")
    caps = SessionCaps(tokens_per_session={USDC: 10**9})
    rt = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none", caps=caps)
    try:
        cli = ConnectClient(rt.broker.url, rt.broker.token)
        args = {"chain": "gnosis", "target": USDC, "data": transfer} | ({} if intent is None else {"intent": intent})
        res = cli.call_tool_raw("safe_transaction", args)
        text = res["content"][0]["text"]
        assert res["isError"] and "intent gate: rule 'overspend'" in text
        assert ("--no-caps" in text) is cap_block and ("doesn't match what its calldata does" in text) is not cap_block
        assert len(rt.broker.connect_refusals) == int(cap_block)
    finally:
        rt.close()
    assert has_intent({"intent": "not json"}) and not has_intent({}) and not has_intent(None)  # a bad string: one


def test_a_gate_refusal_is_a_cap_block_only_for_a_call_without_an_intent_under_value_caps():
    from olas_ocb_agent.caps import INTENT_MISMATCH, cap_rule, explain

    gate = "intent gate: rule 'undeclared-recipient' (0x" + "ab" * 20 + "). Nothing was sent."
    assert cap_rule(gate) is None and explain(gate) == f"{gate} ({INTENT_MISMATCH})"  # caps off: a declared intent's
    assert cap_rule(gate, capped=True) == "undeclared-recipient" and "--no-caps" in explain(gate, capped=True)
    assert cap_rule(gate, capped=True, intent=True) is None  # the call's own intent: no cap's
    assert "--no-caps" not in explain(gate, capped=True, intent=True)
    positions = "intent gate: rule 'token-cap-positions' (0x" + "ef" * 20 + ")"
    assert cap_rule(positions, capped=True, intent=True) == "token-cap-positions"  # always a cap's
    assert cap_rule("intent gate: rule 'reverts' (x)", capped=True) is None  # not one the caps bring
    assert explain("intent gate: rule 'reverts' (x)") == "intent gate: rule 'reverts' (x)"


def test_the_default_native_cap_is_never_looser_than_ten_cents_on_any_chain():
    from olas_ocb_agent.caps import AUTO, auto_native_cap

    # Connect's "native" cap is one figure for every chain, and a chain may become actionable while the token lives:
    # the cap is $0.10 at the priciest native coin of any chain, never looser than $0.10 anywhere
    top = int(0.1 / 3000 * 10**18)
    assert auto_native_cap({"gnosis": {"actionable": True}, "base": {"actionable": False}}, {}) == top
    assert auto_native_cap({"gnosis": {"actionable": True}}, {}) == top  # Gnosis-only too: not 0.1 xDAI
    assert auto_native_cap({"gnosis": {"actionable": True}}, {"gnosis": 2.0}) == top  # a cheap price can't loosen it
    assert auto_native_cap({"mychain": {"actionable": True}}, {}) == top  # unknown: the priciest
    assert auto_native_cap({}, {"mychain": 10_000.0}) == 10**13  # a pricier coin, by the user's price: tighter
    assert auto_native_cap({"gnosis": {"actionable": True}}, {"gnosis": -1.0}) == top  # a nonsense price: no change
    caps = SessionCaps(tokens_per_tx={"0x" + "aa" * 20: None})
    assert caps.resolved({}, {}).native_per_session == int(0.1 / 3000 * 10**18) and caps.native_per_session == AUTO
    assert SessionCaps(native_per_session=1).resolved().native_per_session == 1
    assert "0x" + "aa" * 20 + " no cap per tx" in caps.describe("gnosis")
    assert caps.grant(9)["max_value_per_tx"] == {"native": 2**256 - 1, "0x" + "aa" * 20: 2**256 - 1}


def test_an_unanswered_approval_is_refused_by_its_own_rule_not_declined():
    """Nobody there, the timeout, a Ctrl-C at the prompt: each its own rule; only a no is 'the user declined'."""
    from olas_ocb_agent.policy import APPROVAL_CANCELLED, APPROVAL_TIMEOUT, DECLINED, NO_APPROVER, UNANSWERED

    tx = {"chain": "gnosis", "target": "0x" + "ab" * 20, "value": 1}
    for answer in (NO_APPROVER, APPROVAL_TIMEOUT, APPROVAL_CANCELLED):
        p = Policy(mode="ask", approver=lambda s, closed, a=answer: a)
        d = decide(p, "safe_transaction", tx)
        assert not d.allowed and d.rule == UNANSWERED[answer] and f"rule '{answer}'" in d.rule
        assert p.approved == set()
    for answer in (False, "y", None):  # a no, or anything that isn't a yes
        assert (
            decide(Policy(mode="ask", approver=lambda s, closed, a=answer: a), "safe_transaction", tx).rule == DECLINED
        )
    assert decide(Policy(mode="ask"), "safe_transaction", tx).rule == UNANSWERED[NO_APPROVER]  # no approver at all


# ---- one session per workspace, the shim, the shell's holds -------------------------------------------------------
def test_an_approval_longer_than_the_timeout_then_script_work_is_not_killed(connect_ws, mock):
    """The agent never sees a timeout for a call that is then sent: the approval's wait doesn't count against the
    command, and the script's work after it still has its budget."""

    def slow_yes(summary, closed):
        time.sleep(4)
        return True

    rt = build(connect_ws, model=ScriptedModel([]), approval="ask", approver=slow_yes, sandbox="none", timeout=3)
    try:
        rt.policy.begin_turn()
        tx = f"pearl safe_transaction target=0x{'11' * 20} value=1 chain=gnosis"
        # a 4 s approval (over the 3 s timeout), then about 1.5 s of the command's own work: within its budget
        r = rt.shell.run(f"{tx} && sleep 1 && echo after")
        assert not r["timed_out"] and r["output"].strip().endswith("after"), r["output"]
        assert len([e for e in mock.s.ledger if e["kind"] == "tx"]) == 1
    finally:
        rt.close()


def test_a_second_session_in_the_same_workspace_refuses_to_start(connect_ws, mock):
    from olas_ocb_agent.runtime import WorkspaceBusy, lock_path

    a = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none")
    shim = a.workspace.shim_path
    try:
        with pytest.raises(WorkspaceBusy, match=r"another ocb-agent session is running in .*--agent-subdir"):
            build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none")
        assert shim.exists()  # the refused start left the running session's shim alone
        b = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none", agent_subdir="other")
        b.close()  # another agent directory: its own lock and shim
        assert not b.workspace.shim_path.exists()
    finally:
        a.close()
    assert not shim.exists()  # removed at close: it was still this session's
    assert lock_path(a.workspace.agent_dir).exists()
    c = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none")  # free again once closed
    c.workspace.shim_path.write_text('{"another": "session"}')  # another session's shim since
    c.close()
    assert c.workspace.shim_path.read_text() == '{"another": "session"}'  # left alone
    c.close()  # closing twice is harmless
    c.workspace.shim_path.unlink()
    c.workspace.shim_path.symlink_to(connect_ws / "AGENTS.md")  # a link in its place is never followed or removed
    c.workspace.remove_shim()
    assert c.workspace.shim_path.is_symlink() and (connect_ws / "AGENTS.md").exists()


def test_removing_the_shim_never_hangs_follows_or_reads_a_planted_file(connect_ws, mock):
    """What the agent may leave at the shim's path by exit (a FIFO, a big file, a link) is left alone, at once."""
    from olas_ocb_agent.workspace import Workspace

    ws = Workspace.open(connect_ws)
    ws.remove_shim()  # this session wrote none: nothing to remove
    ws.install_shim({"mcpServers": {}})
    shim = ws.shim_path
    big = "x" * 10_000_000
    planted = [("big", lambda: shim.write_text(big)), ("link", lambda: shim.symlink_to(connect_ws / "AGENTS.md"))]
    if hasattr(os, "mkfifo"):
        planted.append(("fifo", lambda: os.mkfifo(shim)))
    for name, plant in planted:
        shim.unlink()
        plant()
        t = time.monotonic()
        ws.remove_shim()  # a FIFO opened for reading would block here without O_NONBLOCK
        assert time.monotonic() - t < 2 and (shim.exists() or shim.is_symlink()), name
    shim.unlink()
    ws.remove_shim()  # gone already: nothing to do
    ws.install_shim({"mcpServers": {}})
    ws.remove_shim()
    assert not shim.exists()  # still ours: removed


def test_close_releases_the_lock_even_if_stopping_fails(connect_ws, mock):
    rt = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none")
    real_stop = rt.broker.stop

    def broken():
        real_stop()
        raise OSError("stop failed")

    rt.broker.stop = broken
    with pytest.raises(OSError, match="stop failed"):
        rt.close()
    build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none").close()  # not left locked


def test_a_plain_directory_session_is_locked_too(tmp_path):
    from olas_ocb_agent.runtime import WorkspaceBusy

    a = build(tmp_path, model=ScriptedModel([]), sandbox="none")
    try:
        with pytest.raises(WorkspaceBusy, match="run it in another directory"):
            build(tmp_path, model=ScriptedModel([]), sandbox="none")
    finally:
        a.close()


def test_a_lock_that_fails_for_another_reason_is_not_reported_as_a_busy_directory(tmp_path, monkeypatch):
    """Only the "held" errnos mean another session; ENOLCK (a filesystem without flock, say) is raised as it is."""
    import errno

    from olas_ocb_agent import runtime

    def no_flock(fd):
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(runtime, "_try_lock", no_flock)
    with pytest.raises(OSError, match="No locks available") as e:
        build(tmp_path, model=ScriptedModel([]), sandbox="none")
    assert not isinstance(e.value, runtime.WorkspaceBusy) and e.value.errno == errno.ENOLCK


def test_a_start_that_fails_releases_the_lock(connect_ws, mock, monkeypatch):
    from olas_ocb_agent import runtime

    monkeypatch.setattr(runtime, "session_tokens", lambda *a, **k: (_ for _ in ()).throw(ValueError("no mint")))
    with pytest.raises(ValueError, match="no mint"):
        build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none")
    monkeypatch.undo()
    monkeypatch.setattr(runtime, "PersistentShell", lambda *a, **k: (_ for _ in ()).throw(OSError("no shell")))
    with pytest.raises(OSError, match="no shell"):
        build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none")
    assert not (connect_ws / "ocb-agent" / ".mcp.json").exists()  # the failed start's shim is gone
    monkeypatch.undo()
    build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none").close()  # not left locked


def test_pearl_finds_its_shim_from_any_cwd_and_the_shell_env(connect_ws, mock, monkeypatch):
    """$OCB_MCP_CONFIG names the session's shim in the shell and in the `pearl` wrapper; CONNECT_PYTHON is the
    agent's own Python unless already set."""
    import sys

    monkeypatch.delenv("CONNECT_PYTHON", raising=False)
    rt = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none")
    try:
        out = rt.shell.run('echo "$OCB_MCP_CONFIG"; echo "$CONNECT_PYTHON"')["output"].splitlines()
        assert out == [str(rt.workspace.shim_path), sys.executable]
        outside = connect_ws.parent / "elsewhere"
        outside.mkdir()
        r = rt.shell.run(f"cd {json.dumps(str(outside))} && pearl wallet_info")  # no .mcp.json above this cwd
        assert r["returncode"] == 0 and json.loads(r["output"])["chains"]["gnosis"]["safe"] == SAFE, r["output"]
        r = rt.shell.run("unset OCB_MCP_CONFIG; pearl wallet_info")  # the wrapper sets it too
        assert r["returncode"] == 0, r["output"]
    finally:
        rt.close()
    monkeypatch.setenv("CONNECT_PYTHON", "/opt/py/bin/python3")
    rt = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none")
    try:
        assert rt.shell.run('echo "$CONNECT_PYTHON"')["output"].strip() == "/opt/py/bin/python3"
    finally:
        rt.close()
    rt = build(connect_ws, model=ScriptedModel([]), sandbox="none", shell_env={"CONNECT_PYTHON": "/x/python"})
    try:
        assert rt.shell.run('echo "$CONNECT_PYTHON"')["output"].strip() == "/x/python"
    finally:
        rt.close()


@sandboxed
def test_pearl_works_from_the_workspace_root_whose_config_the_sandbox_denies(connect_ws, mock):
    """The walk up from the workspace root meets the real .mcp.json, which the sandbox denies (EPERM under
    Seatbelt): `pearl` still finds its shim, and the root config stays unreadable."""
    rt = build(connect_ws, model=ScriptedModel([]), approval="auto")
    try:
        r = rt.shell.run("cd .. && pearl wallet_info")
        assert r["returncode"] == 0 and json.loads(r["output"])["chains"]["gnosis"]["safe"] == SAFE, r["output"]
        assert mock.token not in rt.shell.run("cat .mcp.json 2>&1")["output"]
    finally:
        rt.close()


def test_every_decision_on_a_call_is_an_approval_event_in_the_session(connect_ws, mock):
    """Approvals, declines, nobody answering, retries and calls without a request_id: each an `approval` event with
    the tool, request_id, a short summary, what decided it and the wait. Read-only passes and secrets are not
    logged, and resume replays around the events."""
    from olas_ocb_agent.policy import NO_APPROVER

    answers = [True, False, NO_APPROVER, True]
    rt = build(
        connect_ws, model=ScriptedModel([]), approval="ask", approver=lambda s, closed: answers.pop(0), sandbox="none"
    )
    try:
        cli = ConnectClient(rt.broker.url, rt.broker.token)
        rt.policy.begin_turn()
        tx = {"chain": "gnosis", "target": "0x" + "ab" * 20, "value": 1, "data": "0x"}
        cli.call_tool_raw("safe_transaction", {**tx, "request_id": "r1"}, {"reason": "pay the invoice"})
        cli.call_tool_raw("safe_transaction", {**tx, "request_id": "r1"})  # retry: no prompt
        cli.call_tool_raw("safe_transaction", {**tx, "request_id": "r2"})  # declined
        cli.call_tool_raw("safe_transaction", {**tx, "request_id": "r3"})  # nobody to answer
        cli.call_tool_raw("safe_transaction", tx)  # no request_id
        cli.call_tool_raw("wallet_info", {})  # read-only: not logged
        events = [e for e in rt.agent.session.events() if e["type"] == "approval"]
        got = [(e["tool"], e["request_id"], e["allowed"], e["by"]) for e in events]
        assert got == [
            ("safe_transaction", "r1", True, "user"),
            ("safe_transaction", "r1", True, "approved-before"),
            ("safe_transaction", "r2", False, "declined"),
            ("safe_transaction", "r3", False, NO_APPROVER),
            ("safe_transaction", None, True, "user"),
        ]
        assert "0x" + "ab" * 20 in events[0]["summary"] and "gnosis" in events[0]["summary"]
        assert all(isinstance(e["wait_s"], float) and "t" in e for e in events)
        # the prompt as shown, the agent's note included; None when nobody was asked
        assert events[0]["prompt"].startswith("Send native coin from the agent's Safe\n    chain      gnosis\n")
        assert "pay the invoice" in events[0]["prompt"] and "pay the invoice" not in events[0]["summary"]
        assert [e["prompt"] is None for e in events] == [False, True, False, True, False]
        assert "declined" in events[2]["rule"] and "no-approver" in events[3]["rule"]
        text = rt.agent.session.path.read_text()
        assert rt.broker.token not in text and mock.token not in text
        rt.agent.session.replay()  # unknown to replay: skipped
    finally:
        rt.close()
    p = Policy(mode="deny")
    seen = []
    p.on_decision = seen.append
    decide(p, "safe_transaction", {"chain": "gnosis", "data": "0xa9059cbb" + "zz" * 68})
    assert "calldata that isn't hex" in seen[0]["summary"] and seen[0]["by"] == "mode-deny"
    p.on_decision = lambda e: 1 / 0  # a broken logger never changes the decision
    assert not decide(p, "safe_transaction", {}).allowed


def test_the_prompt_names_the_agent_safe_and_its_actionable_chains(connect_ws, mock):
    from olas_ocb_agent.workspace import wallet_line

    rt = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none")
    try:
        system = rt.agent.messages[0]["content"]
        assert f"Your agent Safe: {SAFE} on gnosis" in system and "balance" not in wallet_line(
            mock.rest_wallet()["chains"]
        )
        # every permitted preflight prints a payload id now (a local one when Connect issues none): no other path
        assert "without `--payload`" not in system and "--payload <payload_id>" in system
    finally:
        rt.close()
    chains = {
        "gnosis": {"safe": "0xA", "actionable": True},
        "base": {"safe": "0xA", "actionable": True},
        "celo": {"safe": "0xB", "actionable": True},
        "mode": {"safe": "0xC", "actionable": False},
        "bad": "not a dict",
    }
    assert wallet_line(chains) == (
        "Your agent Safe: 0xA on gnosis, base; 0xB on celo (its actionable chains, as Connect reported them at the "
        "session's start).\n"
    )
    assert wallet_line({}) == "" and wallet_line({"x": {"safe": "0xA"}}) == ""
    assert wallet_line(["not", "a", "dict"]) == "" and wallet_line(None) == ""  # a malformed /wallet: no line
