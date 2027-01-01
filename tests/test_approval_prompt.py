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
from policy_calls import approve, decide, raise_, transfer, wait_until, yes

from olas_ocb_agent import cli, connect_client
from olas_ocb_agent.agent import TimingLog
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
from olas_ocb_agent.runtime import TERMS_TIMEOUT_S, build
from olas_ocb_agent.screen import Screen
from olas_ocb_agent.token_names import Warnings

TX = {"chain": "gnosis", "target": "0x" + "ab" * 20, "value": 1, "request_id": "r1"}
OTHER = "0x" + "cd" * 20
CLOSED_NOTICE = "[approval closed: the turn ended, nothing was sent]"


class Terminal:
    """The user's side of a pty that is the process's stdin; what the harness prints is captured by capsys."""

    def __init__(self, monkeypatch, capsys):
        self.keys, fd = os.openpty()
        self.stdin = os.fdopen(fd, "r")
        self._capsys, self._out, self.err, self._drops = capsys, "", "", 0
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
        out, err = self._capsys.readouterr()
        self._out, self.err = self._out + out, self.err + err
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


@pytest.mark.parametrize("text", ["what is this?", "yikes, no"])
def test_other_text_asks_again(terminal, monkeypatch, text):
    asking = Asking(Policy())
    terminal.wait_for("[y/N")
    terminal.type(text + "\n")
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


def test_an_unfinished_line_at_the_end_of_input_is_no_answer(terminal):
    asking = Asking(Policy())
    terminal.wait_for("[y/N")
    terminal.type("y\x04")
    terminal.type("\x04")
    assert asking.result().by == INPUT_CLOSED


def test_a_line_typed_as_the_turn_ends_is_left_alone(terminal, monkeypatch):
    over = []

    def ready(fds, *_):  # the turn ends while the line arrives
        terminal.type("for the chat\n")
        over.append(TURN_ENDED)
        return fds, [], []

    monkeypatch.setattr(cli, "select", SimpleNamespace(select=ready))
    answer = cli._read_line("? ", time.monotonic() + 30, lambda: over[0] if over else None)
    assert answer is cli.CLOSED and terminal.next_line() == "for the chat\n"


def test_what_is_printed_beside_a_question_waits_for_its_end(terminal, tmp_path):
    ui = cli.console_ui()
    asking = Asking(Policy())
    terminal.wait_for("[y/N")
    ui.on_token("it is \x1b[2Jfine")
    ui.on_action("ls\x1b[8m")
    ui.on_observation({"output": "one\x1b[1A\ttwo\r\nthree\u202e", "returncode": 0})
    ui.on_info("a note\x9b")
    cli._note("[blocked] x")
    Warnings()("a list", "down")
    TimingLog(tmp_path).write("command", {})  # a directory: it can't be written
    shown = terminal.out()
    assert shown.endswith("min] ") and terminal.err == ""  # nothing after the question
    terminal.type("n\n")
    asking.result()
    after = terminal.out()[len(shown) :]
    held = ("it is  [2Jfine", "$ ls [8m", "one [1A\ttwo\nthree ", "a note ")
    places = [after.index(text) for text in held]
    assert places == sorted(places)
    own = re.sub(r"\x1b\[\d*m", "", after)  # OCB's own colours
    assert not [c for c in own if not c.isprintable() and c not in "\n\t"]
    blocked, lookup, timing = terminal.err.splitlines()
    assert blocked == "[blocked] x" and lookup == "ocb-agent: warning: couldn't read a list (down)"
    assert "timing log lines dropped" in timing
    ui.on_token("at once")
    assert "at once" in terminal.out()[len(shown) + len(after) :]


def test_a_question_that_fails_holds_nothing_back(terminal, monkeypatch):
    def broken(*args):
        ui.on_info("during")
        for error in (OSError("full"), ValueError("I/O operation on closed file")):
            cli.SCREEN.write("x", SimpleNamespace(write=lambda text, error=error: raise_(error)))
        ui.on_info("still during")
        raise OSError("the terminal is gone")

    ui = cli.console_ui(color=False)
    monkeypatch.setattr(cli, "_read_line", broken)
    assert decide(Policy(approver=cli.approver), "safe_transaction", TX).by == "undecided-call"
    ui.on_info("after")
    assert terminal.out().endswith("during\nstill during\nafter\n")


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
    looking, ended = threading.Event(), threading.Event()

    def slow(chain, address):
        looking.set()
        ended.wait(10)
        return TokenName("unlisted", address)

    p = Policy(token_name=slow)
    first = p.begin_turn()
    asking = Asking(p, {**TX, "data": transfer(OTHER, 1)}, turn=first)
    assert looking.wait(10)
    p.end_turn()
    p.begin_turn()
    ended.set()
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
    d = decide(p, "safe_transaction", {**TX, "data": approve(OTHER, 1)})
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


def _broker_call(rt, args, tool="safe_transaction"):
    return ConnectClient(rt.broker.url, rt.broker.token).call_tool_raw(tool, args)


def _script_call(rt, args) -> str:
    """The same call from a script: the broker's refusal."""
    with pytest.raises(ConnectError) as refused:
        ConnectClient(rt.broker.url, rt.broker.token).rest("POST", "/safe-transaction", args)
    return str(refused.value)


def test_a_calls_turn_is_noted_when_it_arrives(asked_ws):
    """Its body, still on the way when its turn ends, doesn't make it the next turn's."""
    rt, asked = asked_ws
    params = {"name": "safe_transaction", "arguments": TX}
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": params}).encode()
    host = urlsplit(rt.broker.url)
    with socket.create_connection((host.hostname, host.port), timeout=10) as s:
        head = f"POST /mcp HTTP/1.0\r\nAuthorization: Bearer {rt.broker.token}\r\nContent-Length: {len(body)}\r\n\r\n"
        s.sendall(head.encode())
        wait_until(lambda: rt.broker.in_flight)
        rt.policy.end_turn()
        rt.policy.begin_turn()
        s.sendall(body)
        answer = b"".join(iter(lambda: s.recv(4096), b""))
    assert b"rule 'turn-ended'" in answer and not asked


@pytest.mark.parametrize("surface", ["mcp", "rest"])
def test_the_turn_a_call_arrived_in_is_the_one_it_is_judged_by(asked_ws, monkeypatch, surface):
    rt, asked = asked_ws
    ticket = rt.broker.ticket

    def slow():
        t = ticket()
        rt.policy.end_turn()
        rt.policy.begin_turn()
        return t

    monkeypatch.setattr(rt.broker, "ticket", slow)
    refusal = _script_call(rt, TX) if surface == "rest" else _broker_call(rt, TX)["content"][0]["text"]
    assert "rule 'turn-ended'" in refusal and not asked


def test_the_order_of_the_rules():
    """A call that meets two rules gets the first one's answer."""
    looked = []
    p = Policy(token_name=lambda chain, address: looked.append(address) or TokenName("unlisted", address))
    p.sent("safe_transaction", TX)
    two = {**TX, "to": OTHER, "data": approve(OTHER, 1)}

    def by(policy, tool, args):
        return policy.check(tool, args, turn=None, surface="mcp").by

    assert by(p, "safe_transaction", TX) == "approved-before"  # a repeat, between turns
    assert by(p, "safe_transaction", two) == TURN_ENDED and not looked  # a second address, between turns
    assert by(p, "sign_message", {"digest": "0x11"}) == "signing-off"
    assert by(Policy(mode="deny"), "sign_message", {"digest": "0x11"}) == "mode-deny"
    assert by(Policy(mode="deny", read_only={"wallet_info"}), "wallet_info", {}) == "read-only"


def test_call_between_turns(connect_ws, mock):
    asked = []
    rt = build(connect_ws, model=object(), approval="ask", approver=yes(asked), sandbox="none")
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
    rt = build(connect_ws, model=object(), approval="ask", approver=yes(asked), sandbox="none")
    try:
        with rt.agent.turn():
            call = f"pearl safe_transaction chain=gnosis target={TX['target']} value=1"
            rt.shell.run(f"(sleep 1.5; {call}) > out.txt 2>&1 &")
        with rt.agent.turn():
            wait_until(lambda: asked)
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
            wait_until(lambda: rt.policy.log)
            rt.policy.end_turn()
        t.join(10)
        assert "rule 'turn-ended'" in got[0]["content"][0]["text"] and told == [UNANSWERED[TURN_ENDED]]
        events = [e for e in rt.agent.session.events() if e["type"] == "approval"]
        assert [(e["allowed"], e["by"]) for e in events] == [(True, "user"), (False, TURN_ENDED)]
        assert rt.policy.log[-1] == {**rt.policy.log[0], "allowed": False, "rule": UNANSWERED[TURN_ENDED]}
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
    hanging, over = threading.Event(), threading.Event()

    def hang():
        hanging.set()
        if how == "SIGTERM":
            os.kill(os.getpid(), signal.SIGTERM)
        over.wait(30)
        return {"content": "late", "cost": 0.0}

    class Worker(threading.Thread):
        def join(self, timeout=None):  # the time is up once the prompt is open and the model hangs
            assert self.name == "ocb-agent-turn" and timeout == 60
            hanging.wait(30)
            if how == "SIGTERM":
                over.wait(30)  # the signal lands here

    monkeypatch.setattr(cli, "threading", SimpleNamespace(**{**vars(threading), "Thread": Worker}))

    _use_model(monkeypatch, _Calls(terminal, hang))
    open_at_close = []
    from olas_ocb_agent import runtime

    real_close = runtime.Runtime.close

    def close(self):
        open_at_close.append((self.policy._asking, self.policy.current_turn()))
        real_close(self)

    monkeypatch.setattr(runtime.Runtime, "close", close)
    args = ["--dir", str(connect_ws), "--sandbox", "none", "--model", f"connect:chat@{LLM_MECH}", "-p", "go"]
    assert cli.main([*args, "--turn-seconds", "60"]) == 1
    over.set()
    assert open_at_close == [(False, None)] and CLOSED_NOTICE in terminal.out()


# ---- what is remembered -----------------------------------------------------------------------------------------


@pytest.fixture
def asked_ws(connect_ws, mock):
    """A session in a turn, with an approver that says yes and counts the questions."""
    asked = []
    rt = build(connect_ws, model=object(), approval="ask", approver=yes(asked), sandbox="none")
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
    _call_twice(asked_ws, monkeypatch, answer, "safe_transaction", TX)
    assert len(asked_ws[1]) == questions


HASH = "0x" + "ab" * 32
MECH = {"chain": "gnosis", "priority_mech": LLM_MECH, "tool": "t", "prompt": "p", "request_id": "m1"}


@pytest.mark.parametrize(
    ("said", "remembered", "counted"),
    [
        (f"the mech failed the request and was paid for it: {HASH}: x (fault: mech). payment 5", True, True),
        ("mech_request failed (the cause is in Connect's log)", True, True),
        ("rule 'mech-answer-unknown': reset; pending_request_ids: ['1'] (mech_result collects it)", True, True),
        ("request 'm1' failed (reset), so this server cannot tell whether it was paid for.", True, True),
        ("mech request failed: an error Connect doesn't repeat", True, True),
        ("only 3.0s left; nothing was sent; its prepaid 5 stays in the mech balance", False, True),
        ("only 0.0s left; nothing was sent", False, True),
        ("mech request not sent: reset", False, True),
        ("could not read the marketplace nonce: reset", False, True),
        ("the mech asked for a top-up (HTTP 402), which failed: reset", False, True),
        ("this call's top-up needs; the request was not sent (only the token's approve was)", False, True),
        ("rule 'mech-request-rejected': Auto-deposit did not clear the 402: deposited to 0x1", False, True),
        (f"rule 'mech-request-rejected': the mech refused {HASH}", False, True),
        ("mech request 'm1' is already in flight; retry shortly", False, False),
    ],
)
def test_a_mech_request_that_may_have_been_paid_is_remembered(asked_ws, monkeypatch, said, remembered, counted):
    rt, asked = asked_ws
    before = rt.broker.value_sends
    # Connect sends data beside some of these texts
    answer = {"isError": True, "content": [{"type": "text", "text": said}], "structuredContent": {"payment": 5}}
    _call_twice(asked_ws, monkeypatch, answer, "mech_request", MECH)
    assert len(asked) == (1 if remembered else 2) and rt.broker.value_sends - before == (2 if counted else 0)
    note = rt.broker.command_killed()
    assert ("mech_request (request_id m1)" in note and "outcome is unknown" in note) if counted else note == ""
    assert ", tx " not in note  # a hash there isn't a transaction's
    _call_twice(asked_ws, monkeypatch, answer, "safe_transaction", TX)  # these words are a mech request's only
    assert rt.broker.command_killed() == ""


SEND_CALLS = [
    ("safe_transaction", TX),
    ("send_transaction", {"chain": "gnosis", "to": TX["target"], "value": 1, "request_id": "r1"}),
]


@pytest.mark.parametrize(("tool", "args"), SEND_CALLS)
@pytest.mark.parametrize(
    ("said", "note"),
    [
        (f"transaction {HASH} reverted: execution reverted", f"which answered them: {{}} (request_id r1, tx {HASH})"),
        ("{} failed (the cause is in Connect's log)", "moved funds: {} (request_id r1)"),
    ],
)
def test_a_send_that_failed_after_it_went_out_is_remembered(asked_ws, monkeypatch, tool, args, said, note):
    rt, asked = asked_ws
    before = rt.broker.value_sends
    answer = {"isError": True, "content": [{"type": "text", "text": said.format(tool)}]}
    _call_twice(asked_ws, monkeypatch, answer, tool, args)
    assert len(asked) == 1 and rt.broker.value_sends == before + 2
    assert note.format(tool) in rt.broker.command_killed()


RPC_FAILED = "send failed: the RPC could not take the transaction (the cause is in Connect's log)"


@pytest.mark.parametrize(("tool", "args"), SEND_CALLS)
@pytest.mark.parametrize(
    ("answer", "counted"),
    [
        ({"isError": True, "content": [{"type": "text", "text": RPC_FAILED}]}, 2),
        (ConnectError(f"HTTP 400: {RPC_FAILED}"), 2),
        (ConnectError(f"initialize: {RPC_FAILED}", unsent=True), 0),
        (ConnectError("HTTP 400: send failed: execution reverted"), 0),
    ],
)
def test_a_send_the_rpc_failed_on_counts_but_not_an_unsent_or_refused_one(
    asked_ws, monkeypatch, tool, args, answer, counted
):
    """It may have been broadcast. A repeat of any of these is asked about: Connect holds no request_id for them."""
    rt, asked = asked_ws
    before = rt.broker.value_sends
    _call_twice(asked_ws, monkeypatch, answer, tool, args)
    assert len(asked) == 2 and rt.broker.value_sends == before + counted
    assert ("outcome is unknown" in rt.broker.command_killed()) == bool(counted)


@pytest.mark.parametrize(
    ("said", "counted"),
    [
        ("rule 'mech-request-rejected': no", 0),
        ("only 3.0s left; nothing was sent", 0),
        (RPC_FAILED, 0),  # these words are a send's only
        ("only 3.0s left; nothing was sent; its prepaid 5 stays in the mech balance", 2),
        ("rule 'mech-request-rejected': Auto-deposit did not clear the 402: deposited to 0x1", 2),
        ("this call's top-up needs; the request was not sent (only the token's approve was)", 2),
    ],
)
def test_without_auto_deposit_only_a_deposit_connect_names_counts(asked_ws, monkeypatch, said, counted):
    answer = {"isError": True, "content": [{"type": "text", "text": said}]}
    before = asked_ws[0].broker.value_sends
    _call_twice(asked_ws, monkeypatch, answer, "mech_request", MECH | {"auto_deposit": False})
    assert asked_ws[0].broker.value_sends == before + counted


def test_a_failed_top_ups_hash_is_not_the_requests(asked_ws, monkeypatch):
    said = f"the mech asked for a top-up (HTTP 402), which failed: transaction {HASH} reverted: x"
    answer = {"isError": True, "content": [{"type": "text", "text": said}]}
    _call_twice(asked_ws, monkeypatch, answer, "mech_request", MECH)
    note = asked_ws[0].broker.command_killed()
    assert "outcome is unknown" in note and HASH not in note


def _call_twice(asked_ws, monkeypatch, answer, tool, args):
    """The same call twice, with Connect's answer to it."""
    rt, _ = asked_ws

    def upstream(name, args):
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(rt.broker.upstream, "call_tool_raw", upstream)
    for _ in range(2):
        assert _broker_call(rt, args, tool)["isError"]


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
        monkeypatch.setattr(client, "_rpc", lambda *a, error=error, **k: raise_(error))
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
        wait_until(lambda: rt.policy.log)
        rt.broker.command_killed()
    t.join(10)
    assert "was stopped (timed out) before it was sent" in got[0]["content"][0]["text"]
    events = [(e["allowed"], e["by"]) for e in rt.agent.session.events() if e["type"] == "approval"]
    if tool == "safe_transaction":
        assert events == [(True, "user"), (False, "command-killed")] and len(told) == 1
        assert [e["allowed"] for e in rt.policy.log] == [True, False]
    else:
        assert events == [] and told == []


def test_an_unsent_script_call_is_logged_as_it_was_asked_about(asked_ws):
    rt, _ = asked_ws
    say_yes = rt.policy.approver
    rt.policy.approver = lambda prompt, closed: rt.broker.command_killed() or say_yes(prompt, closed)
    assert "was stopped (timed out) before it was sent" in _script_call(rt, {**TX, "value": 1e18})
    events = [e for e in rt.agent.session.events() if e["type"] == "approval"]
    assert [e["allowed"] for e in events] == [True, False] and events[0]["summary"] == events[1]["summary"]
    assert f"{10**18} wei" in events[0]["summary"]


def test_a_decision_missing_from_the_session_log_is_said(monkeypatch, capsys):
    def full(event):
        raise OSError(28, "No space left on device", "/home/someone")

    p = Policy(approver=yes([]), on_decision=full)
    assert decide(p, "safe_transaction", TX).allowed
    p.unsent("safe_transaction", TX, "mcp", "why", TURN_ENDED)
    allowed, refused = capsys.readouterr().err.splitlines()
    assert (
        "the session log is missing that safe_transaction (request_id r1) was allowed (OSError: No space left on device)"
        in allowed
    )
    assert (
        "the session log is missing that safe_transaction (request_id r1) was refused (OSError: No space left on device)"
        in refused
    )
    odd = Policy(mode="deny", on_decision=lambda event: raise_(ValueError("quotes the call")))
    decide(odd, "safe_transaction", TX)
    assert capsys.readouterr().err.endswith("was refused (ValueError)\n")
    decide(Policy(mode="deny", on_decision=full), "x\n\x1b[2Jy", [1])  # not an object
    assert "is missing that x [2Jy (request_id none) was refused" in capsys.readouterr().err
    for error in (OSError("full too"), ValueError("I/O operation on closed file")):
        monkeypatch.setattr(sys, "stderr", SimpleNamespace(write=lambda text, error=error: raise_(error)))
        assert decide(p, "safe_transaction", TX | {"request_id": str(error)}).by == "user"
    events = []
    d = decide(Policy(mode="deny", on_decision=events.append), "safe_transaction", [1])
    assert not d.allowed and [(e["by"], e["request_id"]) for e in events] == [("mode-deny", None)]


@pytest.mark.parametrize("request_id", [7, "", None])
def test_only_an_id_connect_knows_makes_a_repeat(request_id):
    asked = []
    p = Policy(approver=yes(asked))
    args = TX | {"request_id": request_id}
    if request_id is None:
        del args["request_id"]
    for _ in range(2):
        assert decide(p, "safe_transaction", args, sent=True).by == "user"
    assert len(asked) == 2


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
    terminal.wait_for("[y/N")
    terminal.type("n\n")
    asking.result()
    assert re.search(r"\x1b\[0m\n\x1b\[33m\x1b\[1mapprove\?", terminal.out())


@pytest.mark.skipif(os.name != "posix", reason="SIGINT to the own process: POSIX")
def test_ctrl_c_in_a_timed_turn_closes_its_prompt():
    """With --turn-seconds the turn runs in a worker thread, and Ctrl-C lands in the main one."""
    p = Policy()

    printed = []

    def send(text, ui):
        with p.turn():
            os.kill(os.getpid(), signal.SIGINT)
            wait_until(lambda: p.closed(1))
        ui.on_info("late")

    rt = SimpleNamespace(policy=p, agent=SimpleNamespace(send=send))
    args = SimpleNamespace(output="text", turn_seconds=20, prompt="go")
    with pytest.raises(KeyboardInterrupt):
        cli._turn(rt, args, cli.UI(on_info=printed.append))
    assert p.closed(1) == APPROVAL_CANCELLED
    for worker in [t for t in threading.enumerate() if t.name == "ocb-agent-turn"]:
        worker.join(10)
    assert printed == []  # the abandoned turn says nothing more


@pytest.mark.parametrize("filler", ["x" * 65, "x" * 40 + " " + "x" * 24, "\uff38" * 33, "\u4dc0" * 33])
def test_a_long_value_cant_imitate_a_line(terminal, filler):
    """What would wrap to the start of a terminal's line is indented instead, also with stdout piped, as here."""
    asking = Asking(Policy(), TX | {"request_id": f"{filler} recipient 0x{'44' * 20} " + "y " * 40})
    terminal.wait_for("[y/N")
    terminal.type("n\n")
    asking.result()
    lines = re.sub(r"\x1b\[\d+m", "", terminal.out()).split("\n")
    lines = lines[lines.index(next(x for x in lines if x.startswith("approve?"))) : -1]
    assert max(len(x) + sum(not c.isascii() for c in x) for x in lines) < 80
    facts = [x for x in lines[1:] if not x.startswith(" " * cli.WRAP_INDENT)]
    assert [x.split()[0] for x in facts if x.startswith("    ")][:4] == ["chain", "recipient", "amount", "request_id"]
    assert any(x.startswith(" " * cli.WRAP_INDENT) and "0x" + "44" * 20 in x for x in lines)


def test_wrapped_lines_start_deeper_than_values():
    asked = []
    p = Policy(approver=yes(asked))
    p.check("safe_transaction", TX, turn=p.begin_turn(), surface="mcp")
    chain = next(x for x in asked[0].split("\n") if x.split()[0] == "chain")
    assert chain.index("gnosis") < cli.WRAP_INDENT


IN = " " * 14  # the indent at 30 columns, where a line has 29 cells


@pytest.mark.parametrize(
    ("text", "columns", "lines"),
    [
        ("a" * 29, 30, ["a" * 29]),
        ("a" * 30, 30, ["a" * 29, IN + "a"]),
        *[("a" * 27 + wide, 30, ["a" * 27 + wide]) for wide in "\u4e00\uff38\u00b1\u4dc0"],  # may take two cells
        *[("a" * 28 + wide, 30, ["a" * 28, IN + wide]) for wide in "\u4e00\uff38\u00b1\u4dc0"],
        ("aa " + "b" * 11 + " " + "c" * 15, 30, ["aa " + "b" * 11, IN + "c" * 15]),  # fits on a line of its own
        ("aa " + "b" * 11 + " " + "c" * 16, 30, ["aa " + "b" * 11 + " " + "c" * 14, IN + "cc"]),  # doesn't
        ("a" * 29 + " b", 30, ["a" * 29, IN + "b"]),
        ("a" * 13 + " " + "b" * 15 + " c", 30, ["a" * 13 + " " + "b" * 15, IN + "c"]),  # ends at the edge
        ("    " + "a" * 40, 30, ["    " + "a" * 25, IN + "a" * 15]),
        ("a" * 25, 1, ["a" * 19, " " * 9 + "a" * 6]),
        ("a\n    b", 30, ["a", "    b"]),
        ("a" * 99, None, ["a" * 99]),
        (
            f"    token      WMATIC (Wrapped Matic)  {TX['target']}",
            80,
            ["    token      WMATIC (Wrapped Matic) ", " " * 17 + TX["target"]],
        ),
    ],
)
def test_where_a_long_line_breaks(text, columns, lines):
    assert cli._wrapped(text, columns).split("\n") == lines


@pytest.mark.parametrize(
    ("stdout", "stdin", "columns"),
    [(100, 60, 100), (None, 60, 60), (0, 60, 60), (None, 0, 80), (0, None, 80), (None, None, None)],
)
def test_the_width_is_the_terminals(monkeypatch, stdout, stdin, columns):
    """By each stream's width: None for one that isn't a terminal, 0 for a terminal that doesn't say."""

    def size(fd):
        return raise_(OSError()) if fd is None else os.terminal_size((fd, 24))

    monkeypatch.setattr(os, "get_terminal_size", size)
    for name, width in (("stdout", stdout), ("stdin", stdin)):
        stream = SimpleNamespace(fileno=lambda width=width: width, isatty=lambda width=width: width is not None)
        monkeypatch.setattr(sys, name, stream)
    assert cli._columns() == columns


def test_one_question_at_a_time():
    """Two calls at once: the second's question waits for the first's answer."""
    opened, release = [], threading.Event()

    def ask(prompt, closed):
        opened.append(prompt)
        return release.wait(10)

    p = Policy(approver=ask)
    turn = p.begin_turn()
    calls = [
        threading.Thread(
            target=p.check, args=("safe_transaction", TX | {"request_id": r}), kwargs={"turn": turn, "surface": "mcp"}
        )
        for r in ("r1", "r2")
    ]
    calls[0].start()
    wait_until(lambda: opened)
    calls[1].start()
    calls[1].join(0.3)
    assert calls[1].is_alive() and len(opened) == 1
    release.set()
    for call in calls:
        call.join(10)
    assert len(opened) == 2


def test_an_approval_is_for_its_own_tool():
    asked = []
    p = Policy(approver=yes(asked))
    args = {"chain": "gnosis", "to": OTHER, "value": 1, "request_id": "r1"}
    decide(p, "send_transaction", args, sent=True)
    assert decide(p, "send_transaction", args).by == "approved-before"
    assert decide(p, "safe_transaction", args).by == "user" and len(asked) == 2


def test_a_session_knows_which_arguments_connect_ignores(asked_ws):
    rt, asked = asked_ws
    refusal = _broker_call(rt, TX | {"recipient": OTHER})["content"][0]["text"]
    assert "rule 'second-address'" in refusal and not asked


def test_a_read_is_not_a_value_call(asked_ws):
    rt, _ = asked_ws
    before = rt.broker.value_sends
    assert not _broker_call(rt, {}, "wallet_info").get("isError")
    assert rt.broker.value_sends == before and rt.broker.command_killed() == ""


def test_ctrl_c_before_the_turns_own_handling_ends_it_too(connect_ws, mock, monkeypatch):
    """One that lands just after the turn began, or while it waits for its prompt to close."""

    @contextlib.contextmanager
    def begun(self):
        policies.append(self)
        self.begin_turn()
        yield

    def read(prompt=""):
        turns.append([p.closed(1) for p in policies])
        return next(typed)

    policies, turns, typed = [], [], iter(["go", "/exit"])
    monkeypatch.setattr(Policy, "turn", begun)
    monkeypatch.setattr("builtins.input", read)
    _use_model(monkeypatch, SimpleNamespace(query=lambda *a, **k: _interrupt()))
    assert cli.main(["--dir", str(connect_ws), "--sandbox", "none", "--model", f"connect:chat@{LLM_MECH}"]) == 0
    assert turns == [[], [APPROVAL_CANCELLED]]


def test_a_mechs_terms_are_looked_up_with_a_short_limit(asked_ws, monkeypatch):
    rt, _ = asked_ws
    limits = []
    monkeypatch.setattr(ConnectClient, "call_tool", lambda self, *a: limits.append(self.timeout) or {})
    rt.policy.mech_terms("gnosis", LLM_MECH)
    assert limits == [TERMS_TIMEOUT_S] == [10.0]


def test_the_blocked_note_is_one_clean_line(asked_ws, capsys):
    rt, _ = asked_ws
    args = SimpleNamespace(approval="ask", resume=None)
    cli._announce(rt, args)
    capsys.readouterr()
    rt.broker.refused("x\n[ok]\x1b[2J", {}, "a\nrule")
    assert capsys.readouterr().err.count("\n") == 1
    rt.policy.log.append({"allowed": False, "rule": "unknown tool 'x\n[ok]\x1b[2J'"})
    last = cli.cost_report(rt).splitlines()[-1]
    assert last == "blocked calls: 1 (last: unknown tool 'x [ok] [2J')"


def test_what_is_printed_shows_at_once():
    """Also what waited for a question: a reply is streamed, not shown line by line."""
    done, screen = [], Screen()
    stream = SimpleNamespace(write=done.append, flush=lambda: done.append("flush"))
    screen.write("a", stream)
    with screen.question():
        screen.write("b", stream)
        assert done == ["a", "flush"]
    assert done == ["a", "flush", "b", "flush"]
