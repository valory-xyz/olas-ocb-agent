"""The approval prompt at a real terminal (a pty): which keys answer it, and when it stops reading them."""

import contextlib
import http.client
import io
import json
import os
import re
import signal
import socket
import sys
import threading
import time
import urllib.error
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest
from mock_connect.server import LLM_MECH
from policy_calls import decide

from olas_ocb_agent import cli, connect_client
from olas_ocb_agent.call_view import TokenName
from olas_ocb_agent.connect_client import ConnectClient, ConnectError
from olas_ocb_agent.policy import (
    APPROVAL_CANCELLED,
    APPROVAL_TIMEOUT,
    INPUT_CLOSED,
    NO_APPROVER,
    TURN_ENDED,
    UNANSWERED,
    Policy,
)
from olas_ocb_agent.runtime import build

TX = {"chain": "gnosis", "target": "0x" + "ab" * 20, "value": 1, "request_id": "r1"}
CLOSED_NOTICE = "[approval closed: the turn ended, nothing was sent]"


class Terminal:
    """The user's side of a pty that is the process's stdin; what the harness prints is captured by capsys."""

    def __init__(self, monkeypatch, capsys):
        self.keys, fd = os.openpty()
        self.stdin = os.fdopen(fd, "r")
        self._capsys, self._out, self._drops = capsys, "", 0
        monkeypatch.setattr(sys, "stdin", self.stdin)
        drop = cli._drop_typed

        def counted():
            drop()
            self._drops += 1

        monkeypatch.setattr(cli, "_drop_typed", counted)

    def type(self, text: str) -> None:
        os.write(self.keys, text.encode())
        time.sleep(0.05)  # the line discipline has it

    def out(self) -> str:
        self._out += self._capsys.readouterr().out
        return self._out

    def wait_for(self, text: str, times: int = 1) -> None:
        end = time.monotonic() + 10
        while self.out().count(text) < times:
            assert time.monotonic() < end, f"never printed {text!r} {times} times: {self._out!r}"
            time.sleep(0.01)
        while text == "[y/N" and self._drops < times:  # what was typed before the question is gone, only then type
            assert time.monotonic() < end, "never dropped what was typed before the question"
            time.sleep(0.01)

    def next_line(self) -> str:
        """What the REPL's next input() would get."""
        return self.stdin.readline()

    def close(self) -> None:
        os.close(self.keys)
        self.stdin.close()


@pytest.fixture
def terminal(monkeypatch, capsys):
    if os.name != "posix":
        pytest.skip("a pty: POSIX")
    t = Terminal(monkeypatch, capsys)
    yield t
    t.close()


class Asking:
    """A call the policy decides in a thread, as the broker's handler does."""

    def __init__(self, policy: Policy, args=TX, turn=None, timeout=30.0):
        policy.approver = lambda prompt, closed: cli.approver(prompt, closed, timeout)
        turn = turn or policy.current_turn() or policy.begin_turn()
        self.decision = None
        self.thread = threading.Thread(target=self._run, args=(policy, args, turn), daemon=True)
        self.thread.start()

    def _run(self, policy, args, turn):
        self.decision = policy.check("safe_transaction", args, turn=turn, surface="mcp")

    def result(self):
        self.thread.join(10)
        assert not self.thread.is_alive()
        return self.decision


@pytest.mark.parametrize(
    ("typed", "allowed"), [("y\n", True), ("YES\n", True), ("n\n", False), ("no\n", False), ("\n", False)]
)
def test_what_answers_the_prompt(terminal, typed, allowed):
    asking = Asking(Policy())
    terminal.wait_for("[y/N")
    terminal.type(typed)
    d = asking.result()
    assert (d.allowed, d.by) == (allowed, "user" if allowed else "declined")


def test_type_ahead_is_dropped(terminal):
    terminal.type("y\ny")  # a whole line, and half of another
    asking = Asking(Policy())
    terminal.wait_for("[y/N")
    time.sleep(0.3)
    assert asking.thread.is_alive()
    terminal.type("n\n")
    assert asking.result().by == "declined"


def test_other_text_asks_again(terminal, monkeypatch):
    asking = Asking(Policy())
    terminal.wait_for("[y/N")
    terminal.type("what is this?\n")
    terminal.wait_for("[y/N", times=2)
    assert "[not an answer: type y or n]" in terminal.out()
    terminal.type("y\n")
    assert asking.result().allowed
    ends, answers = [], ["hm\n", None]
    monkeypatch.setattr(cli, "_read_line", lambda question, end, closed: ends.append(end) or answers.pop(0))
    assert Asking(Policy()).result().by == APPROVAL_TIMEOUT
    assert len(ends) == 2 and ends[0] == ends[1]  # the time didn't start again


def test_pasted_lines_do_not_approve(terminal):
    asking = Asking(Policy())
    terminal.wait_for("[y/N")
    terminal.type("see this:\ny\ny\n")
    terminal.wait_for("[y/N", times=2)
    time.sleep(0.3)
    assert asking.thread.is_alive()
    terminal.type("n\n")
    assert asking.result().by == "declined"


def test_end_of_input_is_not_a_decline(terminal):
    asking = Asking(Policy())
    terminal.wait_for("[y/N")
    terminal.type("\x04")  # Ctrl-D
    d = asking.result()
    assert d.by == INPUT_CLOSED and d.rule == UNANSWERED[INPUT_CLOSED] and "Ctrl-D" in d.rule
    assert "end of input: refused, not declined" in terminal.out()


def test_a_line_sent_in_parts_is_read_whole(terminal):
    asking = Asking(Policy())
    terminal.wait_for("[y/N")
    terminal.type("ye\x04")  # Ctrl-D hands over half a line
    assert asking.thread.is_alive()
    terminal.type("s\n")
    assert asking.result().allowed


def test_no_answer_in_time_is_not_a_decline(terminal, monkeypatch):
    now = [0.0]
    monkeypatch.setattr(cli, "time", SimpleNamespace(monotonic=lambda: now[0]))
    asking = Asking(Policy(), timeout=1.0)
    terminal.wait_for("[y/N")
    terminal.type("half a li")
    now[0] = 2.0  # the time is up
    d = asking.result()
    assert d.by == APPROVAL_TIMEOUT and "nobody answered" in d.rule and "10 minutes" in d.rule
    assert "no answer in time: refused, not declined" in terminal.out()
    terminal.type("hello\n")
    assert terminal.next_line() == "hello\n"  # the half line is gone


def test_without_a_terminal_nobody_can_answer(monkeypatch, capsys):
    """stdin isn't a terminal (`-p ... < /dev/null`, a pipe): refused as 'no-approver' at once, never 'declined'."""
    monkeypatch.setattr(sys, "stdin", io.StringIO("y\n"))
    d = decide(Policy(approver=cli.approver), "safe_transaction", TX)
    assert not d.allowed and d.rule == UNANSWERED[NO_APPROVER] and d.prompt is None
    assert "stdin is not a terminal" in capsys.readouterr().out


# ---- the end of a turn ------------------------------------------------------------------------------------------


def test_turn_end_closes_prompt(terminal):
    p = Policy()
    asking = Asking(p)
    terminal.wait_for("[y/N")
    p.end_turn()
    assert not p._asking  # it has stopped reading when end_turn returns
    terminal.type("the next message\n")
    assert terminal.next_line() == "the next message\n"
    d = asking.result()
    assert d.by == TURN_ENDED and d.rule == UNANSWERED[TURN_ENDED] and CLOSED_NOTICE in terminal.out()
    assert d.prompt and d.prompt in terminal.out()


def test_partial_line_is_dropped(terminal):
    p = Policy()
    asking = Asking(p)
    terminal.wait_for("[y/N")
    terminal.type("half a li")
    p.end_turn()
    asking.result()
    terminal.type("hello\n")
    assert terminal.next_line() == "hello\n"


def test_ctrl_c_keeps_its_own_rule(terminal):
    p = Policy()
    with pytest.raises(KeyboardInterrupt), p.turn():
        asking = Asking(p)
        terminal.wait_for("[y/N")
        raise KeyboardInterrupt
    d = asking.result()
    assert d.by == APPROVAL_CANCELLED and "Ctrl-C" in d.rule
    assert "[approval cancelled]" in terminal.out() and CLOSED_NOTICE not in terminal.out()
    p.end_turn()  # ending it again changes nothing, and returns at once
    assert p.current_turn() is None


def test_an_answer_after_the_turn_ended_does_not_count():
    p = Policy()

    def answer(prompt, closed):
        threading.Thread(target=p.end_turn).start()
        while closed() is None:
            time.sleep(0.01)
        return True  # a yes that came a moment before the end was seen

    p.approver = answer
    d = decide(p, "safe_transaction", TX)
    assert not d.allowed and d.by == TURN_ENDED


def test_call_of_an_old_turn(terminal):
    """A call whose lookups outlast its turn is refused in the next one, and nothing is asked."""
    p = Policy(token_name=lambda chain, address: (time.sleep(0.4), TokenName("unlisted", address))[1])
    first = p.begin_turn()
    usdc = {**TX, "data": "0xa9059cbb" + ("cd" * 20).rjust(64, "0") + "1".rjust(64, "0")}
    asking = Asking(p, usdc, turn=first)
    time.sleep(0.1)
    p.end_turn()
    p.begin_turn()
    d = asking.result()
    assert d.by == TURN_ENDED and d.prompt is None and "approve?" not in terminal.out()
    p.end_turn(APPROVAL_CANCELLED)
    late = Asking(p, turn=p._turn)  # after a Ctrl-C: too late, not cancelled itself
    assert late.result().by == TURN_ENDED
    p.begin_turn()
    late = Asking(p, turn=first)  # one that only gets its place in the queue now
    assert late.result().by == TURN_ENDED and "approve?" not in terminal.out()


def test_a_call_after_a_ctrl_c_came_too_late():
    """Also when its lookups were running at the Ctrl-C: it was never asked about."""
    p = Policy(approver=lambda prompt, closed: True)
    p.token_name = lambda chain, address: p.end_turn(APPROVAL_CANCELLED) or TokenName("unlisted", address)
    d = decide(p, "safe_transaction", {**TX, "data": "0x095ea7b3" + "0" * 24 + "cd" * 20 + "1".rjust(64, "0")})
    assert d.by == TURN_ENDED and d.prompt is None


def test_an_approver_that_fails_leaves_no_prompt_open():
    def broken(prompt, closed):
        raise OSError("the terminal is gone")

    p = Policy(approver=broken)
    d = decide(p, "safe_transaction", TX)
    assert (
        not d.allowed
        and d.by == "undecided-call"
        and "OSError in _ask, policy.py:" in d.rule
        and p.log[-1]["allowed"] is False
    )
    ending = threading.Thread(target=p.end_turn, daemon=True)
    ending.start()
    ending.join(5)
    assert not ending.is_alive()


def _broker_call(rt, args):
    return ConnectClient(rt.broker.url, rt.broker.token).call_tool_raw("safe_transaction", args)


def test_a_calls_turn_is_noted_when_it_arrives(asked_ws):
    """Its body, still on the way when its turn ends, doesn't make it the next turn's."""
    rt, asked = asked_ws
    params = {"name": "safe_transaction", "arguments": TX}
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": params}).encode()
    host = urlsplit(rt.broker.url)
    with socket.create_connection((host.hostname, host.port), timeout=10) as s:
        head = f"POST /mcp HTTP/1.0\r\nAuthorization: Bearer {rt.broker.token}\r\nContent-Length: {len(body)}\r\n\r\n"
        s.sendall(head.encode())
        end = time.monotonic() + 10
        while not rt.broker.in_flight and time.monotonic() < end:
            time.sleep(0.01)
        rt.policy.end_turn()
        rt.policy.begin_turn()
        s.sendall(body)
        answer = b"".join(iter(lambda: s.recv(4096), b""))
    assert b"rule 'turn-ended'" in answer and not asked


def test_the_turn_a_call_arrived_in_is_the_one_it_is_judged_by(asked_ws, monkeypatch):
    rt, asked = asked_ws
    ticket = rt.broker.ticket

    def slow():
        t = ticket()
        rt.policy.end_turn()
        rt.policy.begin_turn()
        return t

    monkeypatch.setattr(rt.broker, "ticket", slow)
    assert "rule 'turn-ended'" in _broker_call(rt, TX)["content"][0]["text"] and not asked


def test_the_order_of_the_rules():
    """A call that meets two rules gets the first one's answer."""
    looked = []
    p = Policy(token_name=lambda chain, address: looked.append(address) or TokenName("unlisted", address))
    p.sent("safe_transaction", TX)
    two = {**TX, "to": "0x" + "cd" * 20, "data": "0x095ea7b3" + ("cd" * 20).rjust(64, "0") + "1".rjust(64, "0")}

    def by(policy, tool, args):
        return policy.check(tool, args, turn=None, surface="mcp").by

    assert by(p, "safe_transaction", TX) == "approved-before"  # a repeat, between turns
    assert by(p, "safe_transaction", two) == TURN_ENDED and not looked  # a second address, between turns
    assert by(p, "sign_message", {"digest": "0x11"}) == "signing-off"
    assert by(Policy(mode="deny"), "sign_message", {"digest": "0x11"}) == "mode-deny"
    assert by(Policy(mode="deny", read_only={"wallet_info"}), "wallet_info", {}) == "read-only"


def test_call_between_turns(connect_ws, mock):
    asked = []
    approver = lambda prompt, closed: asked.append(prompt) or True  # noqa: E731 - one expression
    rt = build(connect_ws, model=object(), approval="ask", approver=approver, sandbox="none")
    try:
        res = _broker_call(rt, TX)
        assert res["isError"] and "rule 'turn-ended'" in res["content"][0]["text"] and not asked
        with rt.agent.turn():
            assert not _broker_call(rt, TX).get("isError") and len(asked) == 1
        assert not _broker_call(rt, TX).get("isError") and len(asked) == 1  # a repeat needs no question
        assert _broker_call(rt, {**TX, "request_id": "r2"})["isError"] and len(asked) == 1
        assert len([e for e in mock.s.ledger if e["kind"] == "tx"]) == 1
    finally:
        rt.close()


def test_background_call_in_a_new_turn(connect_ws, mock):
    """A command left running by turn 1 that makes a new call during turn 2 is asked about as usual."""
    asked = []
    approver = lambda prompt, closed: asked.append(prompt) or True  # noqa: E731 - one expression
    rt = build(connect_ws, model=object(), approval="ask", approver=approver, sandbox="none")
    try:
        with rt.agent.turn():
            call = f"pearl safe_transaction chain=gnosis target={TX['target']} value=1"
            rt.shell.run(f"(sleep 1.5; {call}) > out.txt 2>&1 &")
        with rt.agent.turn():
            end = time.monotonic() + 15
            while not asked and time.monotonic() < end:
                time.sleep(0.05)
        assert len(asked) == 1
    finally:
        rt.close()


def test_an_approved_call_still_queued_when_its_turn_ends_is_not_sent(connect_ws, mock):
    rt = build(connect_ws, model=object(), approval="ask", approver=lambda prompt, closed: True, sandbox="none")
    try:
        rt.policy.begin_turn()
        got, told = [], []
        rt.broker.on_refusal = lambda tool, args, rule: told.append(rule)
        with rt.broker._lock:  # a slow send ahead of it
            t = threading.Thread(target=lambda: got.append(_broker_call(rt, TX)))
            t.start()
            end = time.monotonic() + 10
            while not rt.policy.log and time.monotonic() < end:
                time.sleep(0.01)
            rt.policy.end_turn()
        t.join(10)
        assert "rule 'turn-ended'" in got[0]["content"][0]["text"] and told == [UNANSWERED[TURN_ENDED]]
        events = [e for e in rt.agent.session.events() if e["type"] == "approval"]
        assert [(e["allowed"], e["by"]) for e in events] == [(True, "user"), (False, TURN_ENDED)]
        assert not [e for e in mock.s.ledger if e["kind"] == "tx"]
    finally:
        rt.close()


# ---- through the CLI --------------------------------------------------------------------------------------------


class _Calls:
    """A model whose first reply leaves a call waiting in the background, and whose next ones end the turn."""

    def __init__(self, terminal, then):
        self.terminal, self.then, self.n = terminal, then, 0

    def query(self, messages, on_token=None):
        self.n += 1
        if self.n > 1:
            self.terminal.wait_for("[y/N")
            return self.then()
        call = f"pearl safe_transaction chain=gnosis target={TX['target']} value=1"
        return {"content": f"```bash\n{call} > out.txt 2>&1 &\n```", "cost": 0.0}


def _use_model(monkeypatch, model):
    real = cli.build
    monkeypatch.setattr(cli, "build", lambda *a, **k: real(*a, **{**k, "model": model}))


def _boom():
    raise RuntimeError("boom")


def _interrupt():
    raise KeyboardInterrupt


@pytest.mark.parametrize(
    ("then", "notice"),
    [
        (lambda: {"content": "All done.", "cost": 0.0}, CLOSED_NOTICE),
        (lambda: {"content": "```bash\ntrue\n```", "cost": 1e9}, CLOSED_NOTICE),  # stopped at the cost limit
        (_boom, CLOSED_NOTICE),
        (_interrupt, "[approval cancelled]"),
    ],
    ids=["reply", "limit", "error", "ctrl-c"],
)
def test_the_next_line_goes_to_the_chat_however_a_turn_ends(connect_ws, mock, monkeypatch, terminal, then, notice):
    _use_model(monkeypatch, _Calls(terminal, then))
    typed = iter(["pay", "/exit"])

    def read(prompt=""):  # the REPL's input(): the turn's prompt no longer reads when it runs
        line = next(typed)
        terminal.type(line + "\n")
        return terminal.next_line().rstrip("\n")

    monkeypatch.setattr("builtins.input", read)
    assert cli.main(["--dir", str(connect_ws), "--sandbox", "none", "--model", f"connect:chat@{LLM_MECH}"]) == 0
    assert notice in terminal.out() and next(typed, None) is None
    assert not [e for e in mock.s.ledger if e["kind"] == "tx"]


@pytest.mark.parametrize("how", ["--turn-seconds", "SIGTERM"])
def test_abandoned_turn_closes_prompt(connect_ws, mock, monkeypatch, terminal, tmp_path, how):
    def hang():
        if how == "SIGTERM":
            os.kill(os.getpid(), 15)
        time.sleep(6)
        return {"content": "late", "cost": 0.0}

    _use_model(monkeypatch, _Calls(terminal, hang))
    open_at_close = []
    from olas_ocb_agent import runtime

    real_close = runtime.Runtime.close

    def close(self):
        open_at_close.append((self.policy._asking, self.policy.current_turn()))
        real_close(self)

    monkeypatch.setattr(runtime.Runtime, "close", close)
    args = ["--dir", str(connect_ws), "--sandbox", "none", "--model", f"connect:chat@{LLM_MECH}", "-p", "go"]
    assert cli.main([*args, "--turn-seconds", "4" if how == "--turn-seconds" else "60"]) == 1
    assert open_at_close == [(False, None)] and CLOSED_NOTICE in terminal.out()


# ---- what is remembered -----------------------------------------------------------------------------------------


@pytest.fixture
def asked_ws(connect_ws, mock):
    """A session in a turn, with an approver that says yes and counts the questions."""
    asked = []
    approver = lambda prompt, closed: asked.append(prompt) or True  # noqa: E731 - one expression
    rt = build(connect_ws, model=object(), approval="ask", approver=approver, sandbox="none")
    rt.policy.begin_turn()
    yield rt, asked
    rt.close()


def test_unsent_approval_is_forgotten(asked_ws):
    rt, asked = asked_ws
    say_yes = rt.policy.approver

    def killed_meanwhile(prompt, closed):
        rt.broker.command_killed()
        return say_yes(prompt, closed)

    rt.policy.approver = killed_meanwhile
    assert "stopped (timed out) before it was sent" in _broker_call(rt, TX)["content"][0]["text"]
    rt.policy.approver = say_yes
    assert not _broker_call(rt, TX).get("isError") and len(asked) == 2
    assert not _broker_call(rt, TX).get("isError") and len(asked) == 2  # sent now: not asked again


@pytest.mark.parametrize(
    ("answer", "questions"),
    [
        ({"isError": True, "content": [{"type": "text", "text": "guard: refused"}]}, 2),
        ({"isError": True, "content": [{"type": "text", "text": "the transaction may have been sent"}]}, 1),
        (OSError("connection reset"), 1),
        (ConnectError("connect server unreachable", unsent=True), 2),
    ],
    ids=["test_refused_send_is_forgotten", "said_unknown", "test_unknown_outcome_is_remembered", "never_left"],
)
def test_only_a_clear_refusal_is_forgotten(asked_ws, monkeypatch, answer, questions):
    rt, asked = asked_ws

    def upstream(name, args):
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(rt.broker.upstream, "call_tool_raw", upstream)
    for _ in range(2):
        assert _broker_call(rt, TX)["isError"]
    assert len(asked) == questions


def test_a_call_that_never_left_is_marked(mock, monkeypatch):
    """No connection, or a session that couldn't be opened: the call itself wasn't sent."""
    closed = socket.create_server(("127.0.0.1", 0))
    url = f"http://127.0.0.1:{closed.getsockname()[1]}/mcp/"
    closed.close()
    with pytest.raises(ConnectError) as e:
        ConnectClient(url, "t").call_tool_raw("safe_transaction", TX)
    assert e.value.unsent
    client = ConnectClient(mock.url, mock.token)
    for error in (ConnectError("HTTP 500: x"), ValueError("not JSON"), http.client.IncompleteRead(b""), KeyError("r")):
        monkeypatch.setattr(client, "_rpc", lambda *a, error=error, **k: (_ for _ in ()).throw(error))
        with pytest.raises(ConnectError) as e:
            client.call_tool_raw("safe_transaction", TX)
        assert e.value.unsent


def _calls_fail(monkeypatch, client, error):
    """Every request of that client's fails so; others still work."""
    real = connect_client.NO_REDIRECTS.open

    def fail(req, timeout):
        if req.full_url == client.mcp_url:
            raise error
        return real(req, timeout=timeout)

    monkeypatch.setattr(connect_client.NO_REDIRECTS, "open", fail)


@pytest.mark.parametrize("why", ["refused", "expired"])
def test_a_call_that_never_left_an_open_session_is_asked_about_again(asked_ws, monkeypatch, why):
    rt, asked = asked_ws
    client = rt.broker.upstream
    client.initialize()
    if why == "expired":
        client.expires_at = client.clock() - 1
    else:
        _calls_fail(monkeypatch, client, urllib.error.URLError(ConnectionRefusedError()))
    for _ in range(2):
        assert _broker_call(rt, TX)["isError"]
    assert len(asked) == 2


@pytest.mark.parametrize("error", [TimeoutError(), ConnectionResetError(), urllib.error.URLError(TimeoutError())])
def test_a_call_that_may_have_left_is_not_asked_about_again(asked_ws, monkeypatch, error):
    rt, asked = asked_ws
    rt.broker.upstream.initialize()
    _calls_fail(monkeypatch, rt.broker.upstream, error)
    with pytest.raises(ConnectError) as e:
        rt.broker.upstream.call_tool_raw("safe_transaction", TX)
    assert not e.value.unsent
    for _ in range(2):
        assert _broker_call(rt, TX)["isError"]
    assert len(asked) == 1


@pytest.mark.parametrize("tool", ["safe_transaction", "wallet_info"])
def test_a_killed_commands_call_is_reported_unless_it_only_reads(asked_ws, tool):
    rt, _ = asked_ws
    told, got = [], []
    rt.broker.on_refusal = lambda tool, args, rule: told.append(rule)
    client = ConnectClient(rt.broker.url, rt.broker.token)
    client.initialize()
    args = TX if tool == "safe_transaction" else {}
    with rt.broker._lock:  # a slow send ahead of it
        t = threading.Thread(target=lambda: got.append(client.call_tool_raw(tool, args)))
        t.start()
        end = time.monotonic() + 10
        while not rt.policy.log and time.monotonic() < end:
            time.sleep(0.01)
        rt.broker.command_killed()
    t.join(10)
    assert "was stopped (timed out) before it was sent" in got[0]["content"][0]["text"]
    events = [(e["allowed"], e["by"]) for e in rt.agent.session.events() if e["type"] == "approval"]
    if tool == "safe_transaction":
        assert events == [(True, "user"), (False, "command-killed")] and len(told) == 1
    else:
        assert events == [] and told == []


def test_the_prompt_shows_the_session_id_connect_gets(asked_ws):
    rt, asked = asked_ws
    rt.broker.session_id = "connect-launch"
    args = {"chain": "gnosis", "priority_mech": LLM_MECH, "tool": "t", "prompt": "p", "session_id": "agent-one"}
    ConnectClient(rt.broker.url, rt.broker.token).call_tool_raw("mech_request", {**args, "request_id": "m1"})
    assert "session_id connect-launch\n" in asked[0] and "agent-one" not in asked[0]


def test_deny_refuses_repeats(asked_ws):
    rt, asked = asked_ws
    assert not _broker_call(rt, TX).get("isError")
    rt.policy.mode = "deny"
    assert "approval mode 'deny'" in _broker_call(rt, TX)["content"][0]["text"] and len(asked) == 1


def test_numeric_request_id(asked_ws):
    rt, asked = asked_ws
    _broker_call(rt, {**TX, "request_id": 7})
    _broker_call(rt, {**TX, "request_id": ["odd"]})
    rt.agent._save_state()
    assert "request_id 7\n" in asked[0]
    events = [e for e in rt.agent.session.events() if e["type"] == "approval"]
    assert [e["request_id"] for e in events] == [7, None]
    json.dumps(rt.agent.session.replay()[1])


def test_a_prompt_starts_with_plain_colours(terminal, monkeypatch):
    """Whatever attributes a command's output left on (concealed text, say) are off before the question."""
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
    asking = Asking(Policy())
    terminal.wait_for("approve?")
    with contextlib.suppress(OSError):
        terminal.type("n\n")
    asking.result()
    assert re.search(r"\x1b\[0m\n\x1b\[33m\x1b\[1mapprove\?", terminal.out())


@pytest.mark.skipif(os.name != "posix", reason="SIGINT to the own process: POSIX")
def test_ctrl_c_in_a_timed_turn_closes_its_prompt():
    """With --turn-seconds the turn runs in a worker thread, and Ctrl-C lands in the main one."""
    p = Policy()

    def send(text, ui):
        with p.turn():
            os.kill(os.getpid(), signal.SIGINT)
            while p.closed(1) is None:
                time.sleep(0.01)

    rt = SimpleNamespace(policy=p, agent=SimpleNamespace(send=send))
    args = SimpleNamespace(output="text", turn_seconds=20, prompt="go")
    with pytest.raises(KeyboardInterrupt):
        cli._turn(rt, args, cli.UI())
    assert p.closed(1) == APPROVAL_CANCELLED


def test_the_blocked_note_is_one_clean_line(asked_ws, capsys):
    rt, _ = asked_ws
    args = SimpleNamespace(approval="ask", resume=None)
    cli._announce(rt, args)
    capsys.readouterr()
    rt.broker.refused("x\n[ok]\x1b[2J", {}, "a\nrule")
    assert capsys.readouterr().err.count("\n") == 1
