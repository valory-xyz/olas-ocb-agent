"""What a launcher hands the agent: --session-id (recorded, and sent to Connect with each mech_request) and --log-dir
(the timing log, ocb.log). Both are optional: without them nothing changes."""

import datetime
import json
import os
import re
import time
import uuid

import pytest

from olas_ocb_agent.agent import Agent, Session, TimingLog, append_nofollow
from olas_ocb_agent.caps import SessionCaps
from olas_ocb_agent.connect_client import ConnectClient
from olas_ocb_agent.model import ModelError, ScriptedModel
from olas_ocb_agent.runtime import build, timing_log

NO_CAPS = SessionCaps(enabled=False)  # no scoped token: the mock's mech answers without a max_payment

LINE = re.compile(r"^\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}\] \[INFO\] \[ocb\] (\w+) (\{.*\})( \[session=(\S+)\])?$")


def _lines(path):
    out = []
    for line in path.read_text().splitlines():
        m = LINE.match(line)
        assert m, line
        out.append((m.group(1), json.loads(m.group(2)), m.group(4)))
    return out


def test_the_session_id_is_recorded_sent_with_mech_requests_and_logged(connect_ws, mock, tmp_path):
    sid = f"connect-{uuid.uuid4()}"
    logs = tmp_path / "agent" / "ocb"  # missing: created
    model = ScriptedModel(["```bash\necho hi\n```", "Done."])
    rt = build(
        connect_ws,
        model=model,
        approval="auto",
        sandbox="none",
        caps=NO_CAPS,
        sessions_dir=tmp_path / "sessions",
        launch_session_id=sid,
        log_dir=logs,
    )
    sent = []
    real = rt.broker.upstream.call_tool_raw
    rt.broker.upstream.call_tool_raw = lambda name, args, meta=None: (sent.append((name, args)), real(name, args))[1]
    try:
        r = rt.shell.run("pearl mech_request prompt=hi tool=prediction-online request_id=r1")
        assert r["returncode"] == 0, r["output"]
        assert rt.shell.run("pearl wallet_info")["returncode"] == 0
        assert rt.agent.send("go") == "Done."
    finally:
        rt.close()
    (mech,) = [args for name, args in sent if name == "mech_request"]
    assert mech["session_id"] == sid and mech["request_id"] == "r1"  # the launch's id, added by the broker
    assert all("session_id" not in args for name, args in sent if name != "mech_request")
    agent = rt.agent
    (launch,) = [e for e in agent.session.events() if e["type"] == "launch"]
    assert launch["session_id"] == sid and launch["log_dir"] == str(logs) and launch["resumed"] is False
    assert Session(agent.session.path).replay()[1]["launch_session_id"] == sid
    lines = _lines(logs / "ocb.log")
    assert [event for event, _, _ in lines] == ["session_start", "model_call", "command", "model_call"]
    assert all(fields["session_id"] == sid and tag == sid for _, fields, tag in lines)
    assert all(fields["agent_session"] == agent.session.id for _, fields, _ in lines)
    calls = [fields for event, fields, _ in lines if event == "model_call"]
    assert len(calls) == 2 and all(c["outcome"] == "answered" and c["dur_s"] >= 0 for c in calls)
    (cmd,) = [fields for event, fields, _ in lines if event == "command"]
    assert cmd["returncode"] == 0 and cmd["timed_out"] is False and "idempotency_key" not in calls[0]


def test_the_launch_id_wins_over_a_session_id_in_the_call(connect_ws, mock, tmp_path):
    """A mech_request that reaches the broker with a session_id of its own (`pearl` refuses one; a raw MCP client
    could send it) is forwarded with the launch's id."""
    sid = f"connect-{uuid.uuid4()}"
    rt = build(
        connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none", caps=NO_CAPS, launch_session_id=sid
    )
    sent = []
    real = rt.broker.upstream.call_tool_raw
    rt.broker.upstream.call_tool_raw = lambda name, args, meta=None: (sent.append((name, args)), real(name, args))[1]
    try:
        args = {"prompt": "hi", "tool": "prediction-online", "request_id": "r3", "session_id": "spoofed"}
        res = ConnectClient(rt.broker.url, rt.broker.token).call_tool_raw("mech_request", args)
        assert not res.get("isError"), res
    finally:
        rt.close()
    assert sent == [("mech_request", {**args, "session_id": sid})]


def test_without_the_flags_nothing_is_logged_or_sent(connect_ws, mock, tmp_path):
    rt = build(connect_ws, model=ScriptedModel(["Done."]), approval="auto", sandbox="none", caps=NO_CAPS)
    sent = []
    real = rt.broker.upstream.call_tool_raw
    rt.broker.upstream.call_tool_raw = lambda name, args, meta=None: (sent.append((name, args)), real(name, args))[1]
    try:
        r = rt.shell.run("pearl mech_request prompt=hi tool=prediction-online request_id=r2")
        assert r["returncode"] == 0, r["output"]
        assert rt.agent.send("go") == "Done."
    finally:
        rt.close()
    assert "session_id" not in sent[0][1] and rt.broker.session_id is None
    assert rt.agent.timing_log is None and rt.agent.launch_session_id is None
    assert not [e for e in rt.agent.session.events() if e["type"] == "launch"]
    assert Session(rt.agent.session.path).replay()[1]["launch_session_id"] is None


def test_a_resume_without_a_session_id_drops_the_earlier_launchs(connect_ws, mock, tmp_path):
    sid, sessions = f"connect-{uuid.uuid4()}", tmp_path / "sessions"
    common = {"approval": "auto", "sandbox": "none", "caps": NO_CAPS, "sessions_dir": sessions}
    rt = build(connect_ws, model=ScriptedModel(["Done."]), launch_session_id=sid, **common)
    try:
        rt.agent.send("go")
    finally:
        rt.close()
    path = rt.agent.session.path
    assert Session(path).replay()[1]["launch_session_id"] == sid
    rt = build(connect_ws, model=ScriptedModel(["Done again."]), resume=path.stem, **common)
    try:
        rt.agent.send("again")
    finally:
        rt.close()
    assert Session(path).replay()[1]["launch_session_id"] is None  # this process had no launch id


def test_a_log_dir_alone_logs_without_a_session_tag(connect_ws, mock, tmp_path):
    rt = build(connect_ws, model=ScriptedModel(["Done."]), approval="auto", sandbox="none", log_dir=tmp_path)
    try:
        rt.agent.send("go")
    finally:
        rt.close()
    lines = _lines(tmp_path / "ocb.log")
    assert [e for e, _, _ in lines] == ["session_start", "model_call"]
    assert all(fields["session_id"] is None and tag is None for _, fields, tag in lines)


def test_a_log_dir_that_cant_be_written_is_said_once_and_the_session_goes_on(tmp_path, capsys):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    assert timing_log(blocker / "ocb", "s") is None  # under a file: can't be made
    assert "no timing log" in capsys.readouterr().err
    assert timing_log(None, "s") is None
    log = TimingLog(tmp_path / "gone" / "ocb.log", "s")
    log.write("command", {})  # its folder went away: the line is dropped, nothing raised, said once
    log.write("command", {})
    err = capsys.readouterr().err
    assert err.count("timing log lines dropped") == 1 and "gone" in err


@pytest.mark.skipif(not hasattr(os, "O_NOFOLLOW"), reason="no O_NOFOLLOW (Windows): links aren't refused there")
def test_a_symlinked_ocb_log_is_never_written_through(tmp_path, capsys):
    """The harness writes ocb.log outside the sandbox: a link planted in its place is refused, at start (said once)
    and on every line, and the file it points to is left alone."""
    target = tmp_path / "victim"
    target.write_text("keep\n")
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "ocb.log").symlink_to(target)
    assert timing_log(logs, "s") is None and "no timing log" in capsys.readouterr().err
    TimingLog(logs / "ocb.log", "s").write("command", {})  # swapped in later: the line is dropped
    assert target.read_text() == "keep\n"


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no FIFOs (Windows)")
def test_a_fifo_in_place_of_ocb_log_never_blocks(tmp_path, capsys):
    """A FIFO with no reader, planted where ocb.log goes: the open fails at once (O_NONBLOCK) rather than blocking
    the harness, at start and on a later line."""
    os.mkfifo(tmp_path / "ocb.log")
    assert timing_log(tmp_path, "s") is None and "no timing log" in capsys.readouterr().err
    TimingLog(tmp_path / "ocb.log", "s").write("command", {})
    assert "timing log lines dropped" in capsys.readouterr().err


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no FIFOs (Windows)")
def test_a_fifo_with_a_reader_in_place_of_ocb_log_gets_nothing(tmp_path, capsys):
    """With a reader attached, opening the FIFO succeeds: the line is still refused (not a regular file), so nothing
    goes into the FIFO."""
    fifo = tmp_path / "ocb.log"
    os.mkfifo(fifo)
    reader = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
    try:
        assert timing_log(tmp_path, "s") is None and "not a regular file" in capsys.readouterr().err
        TimingLog(fifo, "s").write("command", {})
        assert "timing log lines dropped" in capsys.readouterr().err
        assert os.read(reader, 100) == b""  # no writer left and nothing in it: no line went in
    finally:
        os.close(reader)


@pytest.mark.parametrize("where", ["ocb-agent/logs", "ocb-agent"])
def test_a_log_dir_in_the_agents_directory_is_refused(connect_ws, mock, where):
    """As for --sessions-dir: a log dir inside the agent's working directory, where it could plant a FIFO or a link
    in place of ocb.log, stops the start (one that holds it is fine: the agent can't write there)."""
    with pytest.raises(ValueError, match=r"the log dir .* must be outside the agent's working directory"):
        build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none", log_dir=connect_ws / where)


def _case_insensitive(folder) -> bool:
    (folder / "case-probe").mkdir()
    try:
        return (folder / "CASE-PROBE").exists()
    finally:
        (folder / "case-probe").rmdir()


@pytest.mark.parametrize("flag", ["log_dir", "sessions_dir"])
def test_another_spelling_of_the_agents_directory_is_refused_too(connect_ws, mock, flag):
    """On a filesystem that ignores case (macOS, Windows by default), <ws>/OCB-AGENT is the agent's directory
    <ws>/ocb-agent: a log or sessions dir under it stops the start, as under the usual spelling."""
    if not _case_insensitive(connect_ws):
        pytest.skip("case-sensitive filesystem: OCB-AGENT is another folder")
    spelled = {flag: connect_ws / "OCB-AGENT" / "x"}
    with pytest.raises(ValueError, match=r"must be outside the agent's working directory"):
        build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none", **spelled)


def test_a_hard_linked_ocb_log_is_never_appended_to(tmp_path, capsys):
    """An ocb.log hard-linked to another file (O_NOFOLLOW doesn't see it): refused, the other file left alone."""
    victim = tmp_path / "victim"
    victim.write_text("keep\n")
    logs = tmp_path / "logs"
    logs.mkdir()
    os.link(victim, logs / "ocb.log")
    assert timing_log(logs, "s") is None and "not a regular file with one link" in capsys.readouterr().err
    TimingLog(logs / "ocb.log", "s").write("command", {})
    assert victim.read_text() == "keep\n"


@pytest.mark.skipif(not hasattr(time, "tzset"), reason="no tzset (Windows)")
def test_timestamps_are_local_time_in_connects_format(tmp_path, monkeypatch):
    """Connect's log.txt stamps local time with logging's asctime format and no zone marker: ocb.log does the same,
    so the logs join by time. Checked in a zone far from UTC (+05:45), a POSIX zone string (no tzdata needed)."""
    monkeypatch.setenv("TZ", "XST-05:45")
    time.tzset()
    try:
        assert time.localtime().tm_gmtoff == 20_700  # the zone took: UTC time would be 5 h 45 min off
        TimingLog(tmp_path / "ocb.log", "s").write("command", {})
        now = datetime.datetime.now()
    finally:
        monkeypatch.undo()
        time.tzset()
    stamp = re.match(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),(\d{3})\] ", (tmp_path / "ocb.log").read_text())
    assert stamp, "not logging's asctime format"
    logged = datetime.datetime.strptime(stamp.group(1), "%Y-%m-%d %H:%M:%S")
    assert abs((now - logged).total_seconds()) < 5  # local, not UTC (5 h 45 min away)


def test_a_short_write_writes_the_rest(tmp_path, monkeypatch):
    real = os.write
    monkeypatch.setattr(os, "write", lambda fd, data: real(fd, bytes(data[:3])))  # 3 bytes per call at most
    TimingLog(tmp_path / "ocb.log", "s").write("command", {"x": 1})
    monkeypatch.undo()
    line = (tmp_path / "ocb.log").read_text()
    assert line.endswith('"x": 1} [session=s]\n') and line.count("\n") == 1


def test_a_write_of_nothing_is_an_error_not_a_loop(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(os, "write", lambda fd, data: 0)  # a write that writes nothing, every time
    with pytest.raises(OSError, match="short write"):
        append_nofollow(tmp_path / "ocb.log", "x")
    TimingLog(tmp_path / "ocb.log", "s").write("command", {})  # dropped and said once, as any write error
    err = capsys.readouterr().err
    assert "timing log lines dropped" in err and "short write" in err


def test_lines_are_written_as_bytes_with_one_newline(tmp_path):
    log = TimingLog(tmp_path / "ocb.log", "s")
    log.write("command", {"x": "café"})
    log.write("command", {})
    raw = (tmp_path / "ocb.log").read_bytes()
    assert raw.count(b"\n") == 2 and b"\r" not in raw and raw.endswith(b"[session=s]\n")


class Keyed(ScriptedModel):
    last_key = "k1"


class Failing:
    last_key = "k2"

    def query(self, messages, on_token=None):
        e = ModelError("paid, no text")
        e.model_cost, e.model_cost_source = 0.002, "priced"
        raise e


def test_model_calls_log_their_key_cost_and_failure(tmp_path):
    agent = Agent(model=Keyed(["Done."]), shell=None, system_prompt="sys")
    agent.timing_log = TimingLog(tmp_path / "ocb.log", "s")
    agent.send("go")
    agent.model = Failing()
    with pytest.raises(ModelError):
        agent.send("again")
    (_, ok, _), (_, failed, _) = _lines(tmp_path / "ocb.log")
    assert ok["idempotency_key"] == "k1" and ok["outcome"] == "answered" and ok["agent_session"] is None
    assert failed["idempotency_key"] == "k2" and failed["outcome"] == "failed" and failed["error"] == "ModelError"
    assert (failed["cost"], failed["cost_source"]) == (0.002, "priced")
