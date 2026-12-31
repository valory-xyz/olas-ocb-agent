"""connect_client, broker, runtime and workspace edges, against the mock Connect server."""

import json
import os
import socket
import socketserver
import struct
import threading
import urllib.request
from pathlib import Path

import pytest

from olas_ocb_agent.connect_client import ConnectClient, ConnectError, decode_tool_result, find_mcp_config
from olas_ocb_agent.model import ScriptedModel
from olas_ocb_agent.runtime import build, make_model
from olas_ocb_agent.workspace import discover_connect_workspace

# ---- connect_client --------------------------------------------------------------


def test_find_mcp_config_and_from_mcp_json(connect_ws, mock, tmp_path):
    url, token = find_mcp_config(connect_ws)
    assert url == mock.url and token == mock.token
    assert ConnectClient.from_mcp_json(connect_ws).list_tools()
    with pytest.raises(FileNotFoundError):
        find_mcp_config(tmp_path / "nowhere")


def test_find_mcp_config_reads_the_shim_env_first_and_passes_over_a_denied_config(
    connect_ws, mock, tmp_path, monkeypatch
):
    from olas_ocb_agent.connect_client import SHIM_ENV

    shim = tmp_path / "shim.json"
    shim.write_text(json.dumps({"mcpServers": {"pearl-connect": {"url": "http://broker/mcp/", "headers": {}}}}))
    elsewhere = tmp_path / "cwd"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.setenv(SHIM_ENV, str(shim))
    assert find_mcp_config() == ("http://broker/mcp/", "")  # from any cwd
    assert find_mcp_config(connect_ws)[1] == mock.token  # an explicit start walks from it
    monkeypatch.chdir(connect_ws)  # a cwd whose walk would find the workspace's own config
    monkeypatch.setenv(SHIM_ENV, str(tmp_path / "gone.json"))  # named but missing: an error naming it, no walk
    with pytest.raises(FileNotFoundError, match=r"OCB_MCP_CONFIG names .*gone\.json"):
        find_mcp_config()
    monkeypatch.delenv(SHIM_ENV)
    # the sandbox denies the workspace root's config: stat() raises EPERM there, and the walk goes on (is_file()
    # would swallow it on Python 3.14)
    inner = connect_ws / "ocb-agent" / "deep"
    inner.mkdir(parents=True)
    denied = connect_ws / ".mcp.json"
    real_stat = Path.stat

    def stat(p, **kw):
        if p == denied:
            raise PermissionError(1, "Operation not permitted", str(p))
        return real_stat(p, **kw)

    monkeypatch.setattr(Path, "stat", stat)
    monkeypatch.setattr(Path, "is_file", lambda p: False)  # 3.14's is_file() on EPERM: never consulted
    monkeypatch.chdir(inner)
    with pytest.raises(FileNotFoundError, match="not readable here"):  # `pearl` (no start): passed over
        find_mcp_config()
    # the harness's own read (a start) fails closed: never a parent's config, another Connect's token
    with pytest.raises(PermissionError):
        find_mcp_config(connect_ws)
    (connect_ws / "ocb-agent" / ".mcp.json").write_text(shim.read_text())
    assert find_mcp_config()[0] == "http://broker/mcp/"  # the shim below it is found first anyway


def test_rpc_body_parsing_and_errors(mock):
    sse = 'event: message\ndata: {"jsonrpc":"2.0","id":1,"result":{"ok":true}}\n\ndata:\n'
    assert ConnectClient._parse_rpc_body({"Content-Type": "text/event-stream"}, sse) == {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {"ok": True},
    }
    assert ConnectClient._parse_rpc_body({}, "  ") is None
    c = ConnectClient(mock.url, mock.token)
    with pytest.raises(ConnectError, match="nope") as e:  # JSON-RPC error from the server, with its code
        c._rpc("no/such/method", {})
    assert e.value.code == -32601
    with pytest.raises(ConnectError, match="HTTP 401"):
        ConnectClient(mock.url, "wrong").list_tools()
    with pytest.raises(ConnectError, match="unknown tool"):
        c.call_tool("does_not_exist", {})


def test_http_error_with_non_json_body(monkeypatch):
    import urllib.error

    def boom(*a, **k):
        raise urllib.error.HTTPError("u", 500, "x", {}, __import__("io").BytesIO(b"<html>oops"))

    from olas_ocb_agent import connect_client

    monkeypatch.setattr(connect_client.NO_REDIRECTS, "open", boom)
    with pytest.raises(ConnectError, match="HTTP 500: <html>oops"):
        ConnectClient("http://127.0.0.1:1/mcp/", "t").rest("GET", "/wallet")


def test_empty_rpc_response(mock, monkeypatch):
    c = ConnectClient(mock.url, mock.token)
    monkeypatch.setattr(c, "_http", lambda *a, **k: (200, {}, ""))
    with pytest.raises(ConnectError, match="empty response"):
        c._rpc("tools/list", {})


def test_decode_tool_result_variants():
    assert decode_tool_result({"structuredContent": {"a": 1}}) == {"a": 1}
    assert decode_tool_result({"content": [{"type": "text", "text": '{"b": 2}'}]}) == {"b": 2}
    assert decode_tool_result({"content": [{"type": "text", "text": "plain"}]}) == "plain"


# ---- broker ------------------------------------------------------------------------


def _req(url, token, method="GET", body=None):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(url, data=data, method=method, headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(r, timeout=10) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def _idle(b, within: float = 5.0) -> bool:
    """Whether the broker is idle within `within` s: the client has the answer before the handler's hold ends."""
    import time

    end = time.monotonic() + within
    while b.busy() and time.monotonic() < end:
        time.sleep(0.005)
    return not b.busy()


def _get(broker, target: str) -> tuple[int, bytes]:
    """GET `target` as it is written, without a client that tidies it: the status and the whole answer."""
    host, port = broker.server.server_address[:2]
    with socket.create_connection((host, port), timeout=10) as s:
        s.sendall(f"GET {target} HTTP/1.0\r\nAuthorization: Bearer {broker.token}\r\n\r\n".encode())
        answer = b"".join(iter(lambda: s.recv(65536), b""))
    return int(answer.split()[1]), answer


@pytest.fixture
def reads(connect_ws, mock):
    """GET a target from a real broker: the status, the answer, and the URL of every request its client then made."""
    rt = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none")
    client, seen = rt.broker.upstream, []
    http = client._http
    client._http = lambda url, *a, **k: (seen.append(url), http(url, *a, **k))[1]

    def read(target):
        seen.clear()
        return *_get(rt.broker, target), list(seen)

    yield read
    rt.close()


def test_a_read_goes_to_connect_with_its_query(reads, mock):
    code, body, seen = reads("/wallet?chain=gnosis")
    assert code == 200 and b"chains" in body
    assert seen == [f"{mock.url.removesuffix('/mcp/')}/wallet?chain=gnosis"]


@pytest.mark.parametrize("form", ["http://{}/wallet", "x://{}/wallet", "@{}/wallet", ".{}/wallet", "wallet", "*"])
def test_a_read_target_starts_with_a_slash(reads, form):
    with socketserver.TCPServer(("127.0.0.1", 0), socketserver.BaseRequestHandler) as other:
        other.socket.setblocking(False)
        code, body, seen = reads(form.format(f"127.0.0.1:{other.server_address[1]}"))
        assert code == 400 and b"must start with /" in body and seen == []
        with pytest.raises(BlockingIOError):  # and nobody connected to the other server
            other.socket.accept()


@pytest.mark.parametrize("target", ["/wallet/", "//example.invalid/wallet", "/%77allet", "/wallet#x", "/wallet;x"])
def test_a_read_is_refused_or_goes_to_connect(reads, mock, target):
    code, _, seen = reads(target)
    assert code in (200, 404) and set(seen) <= {f"{mock.url.removesuffix('/mcp/')}/wallet"}


@pytest.mark.parametrize("target", ["/wallet?chain=gnosís", "/wallet?chain=\x01", "/wallet?chain=\x7f", "/wállet"])
def test_a_read_target_is_percent_encoded(reads, target):
    code, body, seen = reads(target)
    assert code == 400 and b"must be percent-encoded" in body and seen == []


@pytest.mark.parametrize(
    ("answer", "why"),
    [
        (b"HTTP/1.0 200 OK\r\nContent-Length: 99\r\n\r\n{}", b"IncompleteRead"),
        (b"HTTP/1.0 200 OK\r\n\r\n<html>", b"JSONDecodeError"),
        (b"HTTP/1.0 200 OK\r\n\r\n\xff\xfe", b"UnicodeDecodeError"),
        (b"nonsense\r\n\r\n", b"BadStatusLine"),
    ],
)
def test_a_read_answers_when_connects_answer_is_unusable(answer, why):
    from olas_ocb_agent.broker import Broker
    from olas_ocb_agent.policy import Policy

    class Unusable(socketserver.StreamRequestHandler):
        def handle(self):
            while self.rfile.readline().strip():
                pass
            self.wfile.write(answer)

    with socketserver.TCPServer(("127.0.0.1", 0), Unusable) as connect:
        threading.Thread(target=connect.handle_request, daemon=True).start()
        client = ConnectClient(f"http://127.0.0.1:{connect.server_address[1]}/mcp/", "t")
        b = Broker(client, Policy(mode="auto")).start()
        try:
            code, body = _get(b, "/wallet")
        finally:
            b.stop()
    assert code == 502 and body.endswith(b"could not read Connect's answer: " + why + b'"}')


def test_a_failed_request_isnt_quoted():
    from olas_ocb_agent.broker import Broker
    from olas_ocb_agent.policy import Policy

    b = Broker(ConnectClient("http://127.0.0.1:1/mcp/", "secret\n"), Policy(mode="auto")).start()
    try:
        read = _get(b, "/wallet")[1].decode()
        listed = json.dumps(_req(b.url, b.token, "POST", {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}))
    finally:
        b.stop()
    for answer in (read, listed):
        assert "the request to Connect failed: ValueError" in answer and "secret" not in answer


@pytest.mark.parametrize("refusal", [None, ConnectError("HTTP 403: no")])
def test_a_read_whose_client_is_gone_ends_quietly(refusal):
    from olas_ocb_agent.broker import Broker
    from olas_ocb_agent.policy import Policy

    asked, gone, done, errors = threading.Event(), threading.Event(), threading.Event(), []

    class Slow(_Up):
        def rest(self, method, path, body=None):
            asked.set()
            gone.wait(10)
            if refusal:
                raise refusal
            return {}

    b = Broker(Slow(), Policy(mode="auto")).start()
    close = b.server.shutdown_request
    b.server.handle_error = lambda *a: errors.append(a)
    b.server.shutdown_request = lambda request: (close(request), done.set())
    try:
        with socket.create_connection(b.server.server_address[:2], timeout=10) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))  # reset at close
            s.sendall(f"GET /wallet HTTP/1.0\r\nAuthorization: Bearer {b.token}\r\n\r\n".encode())
            assert asked.wait(10)
        gone.set()
        assert done.wait(10) and errors == []
    finally:
        b.stop()


def test_the_client_takes_only_a_path(mock):
    client = ConnectClient(mock.url, mock.token)
    client._http = lambda *a, **k: pytest.fail("sent")
    with pytest.raises(ConnectError, match="must start with /"):
        client.rest("GET", "@example.invalid/wallet")


def test_broker_routes(connect_ws, mock):
    rt = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none")
    try:
        base, tok = rt.broker.url.removesuffix("/mcp/"), rt.broker.token
        assert rt.shell.held == rt.broker.held and not rt.broker.busy()  # nothing in flight
        assert rt.shell.on_start == rt.broker.command_started and rt.broker.held() == 0.0
        assert _req(base + "/wallet", tok)[0] == 200
        assert _req(base + "/nope", tok)[0] == 404
        assert _req(base + "/wallet", tok, "POST", {})[0] == 404  # reads are GET-only
        code, body = _req(base + "/sign-message", tok, "POST", {"digest": "0x00"})
        assert code == 400 and "signing is off" in body["detail"]
        assert _req(rt.broker.url, tok, "POST", {"jsonrpc": "2.0", "id": 1, "method": "ping"})[1]["result"] == {}
        assert "error" in _req(rt.broker.url, tok, "POST", {"jsonrpc": "2.0", "id": 2, "method": "nope"})[1]
        rt.policy.caps.allow_sign_message = True  # the broker lets it through; Connect refuses a value-capped token
        code, body = _req(base + "/sign-message", tok, "POST", {"digest": "0x00"})
        assert code == 400 and "rule 'token-cap-sign'" in body["detail"] and "can't sign raw digests" in body["detail"]
        mock.stop()  # upstream gone: errors become refusals, not dropped connections
        assert _req(base + "/wallet", tok)[0] == 400
        assert _req(base + "/sign-message", tok, "POST", {"digest": "0x01"})[0] == 400
        r = _req(rt.broker.url, tok, "POST", {"jsonrpc": "2.0", "id": 3, "method": "tools/list"})[1]
        assert r["result"]["isError"]
    finally:
        rt.close()


class _Up:
    """An upstream that answers everything: what reaches it is never the point here."""

    mcp_url, token = "http://upstream/mcp/", "t"

    def call_tool_raw(self, name, args):
        return {"content": [{"type": "text", "text": "ok"}]}

    def list_tools(self):
        return []

    def rest(self, method, path, body=None):
        return {"ok": True}


@pytest.mark.parametrize(
    ("path", "body", "code"),
    [
        ("/safe-transaction", b"[1,2]", -32603),  # REST, a JSON list
        ("/safe-transaction", b"{bad", -32700),  # REST, not JSON
        ("/mcp", b"[]", -32603),  # MCP, a batch
    ],
)
def test_broker_answers_a_malformed_body_with_a_json_rpc_error(path, body, code):
    import http.client

    from olas_ocb_agent.broker import Broker
    from olas_ocb_agent.policy import Policy

    b = Broker(_Up(), Policy(mode="auto", default_chain="gnosis")).start()
    port = int(b.url.removesuffix("/mcp/").rsplit(":", 1)[1])
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        c.request("POST", path, body, {"Content-Type": "application/json", "Authorization": f"Bearer {b.token}"})
        r = c.getresponse()  # an answer, not a dropped connection
        err = json.loads(r.read())["error"]
        assert r.status == 200 and err["code"] == code
        assert err["message"].startswith("broker: could not handle the request: ")
        # a tools/call whose arguments are a list is refused as a tool error, as before
        args = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "safe_transaction", "arguments": [1]},
        }
        res = _req(b.url, b.token, "POST", args)[1]["result"]
        assert res["isError"] and res["content"][0]["text"].startswith("broker: AttributeError")
    finally:
        c.close()
        b.stop()


def test_a_cap_refusal_in_a_tool_result_is_explained_and_reported():
    """Connect may also answer a refused call as a tool error: one under the token's caps is explained and reported
    (with an unknown 'token-' rule too); any other tool error passes through as it is."""
    from olas_ocb_agent.broker import Broker
    from olas_ocb_agent.policy import Policy

    answers = iter(
        [
            "rule 'token-cap-per-tx': this token spends at most 5 of native per transaction",
            "rule 'token-new-rule': something new",
            "execution reverted",
        ]
    )

    class Refusing(_Up):
        def call_tool_raw(self, name, args):
            return {"content": [{"type": "text", "text": next(answers)}], "isError": True}

    b = Broker(Refusing(), Policy(mode="auto")).start()
    seen = []
    b.on_refusal = lambda tool, args, rule: seen.append(rule)
    try:
        call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "safe_transaction"}}
        texts = [_req(b.url, b.token, "POST", call)[1]["result"]["content"][0]["text"] for _ in range(3)]
        assert "--max-native-per-tx" in texts[0] and "a session cap Connect enforces" in texts[0]
        assert "the session token doesn't allow it" in texts[1]
        assert texts[2] == "execution reverted"
        assert [r.split(":")[0] for r in seen] == ["Connect", "Connect"] and len(b.connect_refusals) == 2
    finally:
        b.stop()


def test_an_approved_retry_after_a_resume_is_not_asked_again(connect_ws, mock):
    asked = []

    def yes(summary):
        asked.append(summary)
        return True

    rt = build(connect_ws, model=ScriptedModel([]), approval="ask", approver=yes, sandbox="none")
    tx = {"chain": "gnosis", "target": "0x" + "ab" * 20, "value": 10**15, "request_id": "r1"}
    assert rt.policy.check("safe_transaction", tx).allowed and len(asked) == 1
    sid = rt.agent.session.id
    rt.close()  # a crash right after the approval
    rt = build(connect_ws, model=ScriptedModel([]), approval="ask", approver=yes, sandbox="none", resume=sid)
    assert rt.policy.check("safe_transaction", tx).allowed and len(asked) == 1  # the same call retried: not asked
    assert rt.policy.check("safe_transaction", {**tx, "value": 2 * 10**15}).allowed  # same id, new arguments
    assert len(asked) == 2
    rt.close()


def test_broker_catch_all_turns_errors_into_refusals(connect_ws, mock, monkeypatch):
    rt = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none")
    try:

        def boom(name, args):
            raise RuntimeError("upstream crashed")

        monkeypatch.setattr(rt.broker.upstream, "call_tool_raw", boom)
        from mock_connect.server import PRED_MECH

        args = {"prompt": "q", "tool": "prediction-online", "max_payment": 10**16, "priority_mech": PRED_MECH}
        body = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "mech_request", "arguments": args},
        }
        r = _req(rt.broker.url, rt.broker.token, "POST", body)[1]["result"]
        assert r["isError"] and "upstream crashed" in r["content"][0]["text"]
    finally:
        rt.close()


# ---- runtime -----------------------------------------------------------------------


def test_make_model_errors_and_kinds(mock):
    up = ConnectClient(mock.url, mock.token)
    with pytest.raises(ValueError, match="connect model needs"):
        make_model("connect:chat", None)
    with pytest.raises(ValueError, match="unknown model spec"):
        make_model("facilitator:gemini-2.5-flash", up)  # removed: the chat mech serves the default model
    assert make_model("litellm:openrouter/x?tools=1&provider=fireworks", None).tools is True
    m = make_model("connect:chat@0xabc", up, model_budget=5)
    assert (m.model, m.budget, m.url) == ("chat@0xabc", 5, f"{up.base_url}/v1/chat/completions")
    for spec in ("mech:chat", "mech:chat@0xabc", "mech:chat?reasoning_effort=high", "mech:other"):
        with pytest.raises(ValueError, match=r"^mech: models are no longer supported: use --model connect:chat@"):
            make_model(spec, up)  # removed: one line that names its replacement


def test_build_budget_resume_and_wallet_failure(connect_ws, mock, monkeypatch):
    from mock_connect.server import LLM_MECH

    rt = build(connect_ws, model=f"connect:chat@{LLM_MECH}", approval="auto", sandbox="none", model_budget=0.05)
    assert rt.agent.model.budget == 0.05  # USD, as Connect bills it
    rt.close()
    minted = len(mock.minted)
    with pytest.raises(ValueError, match="mech: models are no longer supported"):  # before anything is minted
        build(connect_ws, model="mech:other", approval="auto", sandbox="none")
    assert len(mock.minted) == minted
    sess = build(connect_ws, model=ScriptedModel(["hi"]), approval="auto", sandbox="none")
    sess.policy.approved.add(("r1", "h"))  # a call the broker approved during the session
    sess.agent.model.spent = 7  # a model with its own budget
    sess.agent.send("x")
    sid = sess.agent.session.id
    sess.close()
    m = ScriptedModel([])
    m.spent = 0
    rt = build(connect_ws, model=m, approval="auto", sandbox="none", resume="last")
    assert rt.agent.session.id == sid
    assert (rt.policy.approved, m.spent) == ({("r1", "h")}, 7)  # approvals and the model budget continue
    rt.close()
    with pytest.raises(FileNotFoundError):
        build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none", resume="nope")
    real = ConnectClient.rest

    def no_wallet(self, method, path, payload=None):
        if path == "/wallet":
            raise OSError("down")
        return real(self, method, path, payload)

    monkeypatch.setattr(ConnectClient, "rest", no_wallet)
    rt = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none")
    assert rt.policy.default_chain is None
    # no chains known: the default native cap is $0.10 at the table's priciest native coin (ETH at $3000)
    assert rt.policy.caps.native_per_session == int(0.10 / 3000 * 10**18) and rt.policy.token_capped
    rt.close()


# ---- workspace ---------------------------------------------------------------------


def test_discover_connect_workspace(tmp_path):
    home = tmp_path / ".operate"
    (home / "services" / "a").mkdir(parents=True)
    (home / "services" / "a" / "config.json").write_text("{not json")
    (home / "services" / "b").mkdir()
    (home / "services" / "b" / "config.json").write_text(json.dumps({"service_public_id": "valory/trader:0.1.0"}))
    assert discover_connect_workspace(home) is None
    store = tmp_path / "store"
    store.mkdir()
    (home / "services" / "c").mkdir()
    (home / "services" / "c" / "config.json").write_text(
        json.dumps(
            {"service_public_id": "valory/connect:0.1.0", "env_variables": {"STORE_PATH": {"value": str(store)}}}
        )
    )
    assert discover_connect_workspace(home) == store


def test_runtime_reads_read_only_flags_from_connect(connect_ws, mock, monkeypatch, capsys):
    from mock_connect.server import READ_ONLY

    from olas_ocb_agent import runtime

    rt = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none")
    assert rt.policy.read_only == READ_ONLY  # taken from the mock's readOnlyHint flags
    rt.close()
    assert "warning" not in capsys.readouterr().err
    mock_tools = ConnectClient(mock.url, mock.token).list_tools()
    real = runtime.read_only_tools
    monkeypatch.setattr(runtime, "read_only_tools", lambda setup: real(setup, sleep=lambda s: None))  # no 1 s wait
    calls = []

    def down(self):
        calls.append(1)
        raise ConnectError("down")

    monkeypatch.setattr(ConnectClient, "list_tools", down)
    rt = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none")
    assert rt.policy.read_only == set()  # no list, no flags: every call goes through the policy
    rt.close()
    err = capsys.readouterr().err
    assert len(calls) == 2 and "warning: Connect's tool list failed (ConnectError: down)" in err  # tried twice, said
    flaky = iter([ConnectError("once")])

    def once(self):
        if (e := next(flaky, None)) is not None:
            raise e
        return mock_tools

    monkeypatch.setattr(ConnectClient, "list_tools", once)
    waits = []
    assert real(ConnectClient(mock.url, mock.token), waits.append) == READ_ONLY
    assert waits == [1.0] and "warning" not in capsys.readouterr().err  # the retry read it: nothing to say


def test_a_broker_approval_is_saved_at_once_and_survives_a_crash(connect_ws, mock):
    rt = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none")
    tx = {"chain": "gnosis", "target": "0x" + "ab" * 20, "value": 10**15, "request_id": "r9"}
    assert rt.policy.check("safe_transaction", tx).allowed  # mid-command, before any state event
    assert rt.policy.check("safe_transaction", {**tx, "request_id": None}).allowed  # no id: nothing to save
    sid = rt.agent.session.id
    rt.close()  # the process "crashes" here: no command end, no model reply
    rt = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none", resume=sid)
    assert [rid for rid, _ in rt.policy.approved] == ["r9"]
    rt.close()


def test_a_failed_paid_model_call_is_saved(connect_ws, mock):
    from olas_ocb_agent.model import ModelError

    class PaidThenFails:
        spent = 0

        def query(self, messages, on_token=None):
            self.spent += 7
            raise ModelError("follow-up failed")

    m = PaidThenFails()
    rt = build(connect_ws, model=m, approval="auto", sandbox="none")
    with pytest.raises(ModelError):
        rt.agent.send("hi")
    sid = rt.agent.session.id
    rt.close()
    m2 = PaidThenFails()
    rt = build(connect_ws, model=m2, approval="auto", sandbox="none", resume=sid)
    assert m2.spent == 7  # restored
    rt.close()


def test_calls_of_a_killed_command_are_not_sent(connect_ws, mock):
    from olas_ocb_agent.broker import KILLED

    rt = build(connect_ws, model=ScriptedModel([]), approval="ask", sandbox="none")
    try:

        def approve_after_kill(summary):
            rt.shell._kill()  # the shell times the command out while the user is deciding
            return True

        rt.policy.approver = approve_after_kill
        base, tok = rt.broker.url.removesuffix("/mcp/"), rt.broker.token
        tx = {"chain": "gnosis", "target": "0x" + "ab" * 20, "value": 10**15}
        body = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "safe_transaction", "arguments": tx},
        }
        r = _req(rt.broker.url, tok, "POST", body)[1]["result"]
        assert r["isError"] and r["content"][0]["text"] == KILLED
        code, out = _req(base + "/safe-transaction", tok, "POST", tx)
        assert code == 400 and out["detail"] == KILLED
        assert not [e for e in mock.s.ledger if e.get("kind") == "tx"]  # nothing reached Connect
    finally:
        rt.close()


@pytest.mark.parametrize("route", ["mcp", "rest"])
def test_a_call_queued_behind_a_slow_send_is_not_sent_after_the_kill(route):
    """A call queued behind a slow send: B passed the kill check and waits on the upstream lock while A is being sent; the shell kills the
    command. B must not be sent and gets KILLED; the kill's note names A's request id, so the agent can retry it.
    The same for the MCP tool call and signer_client.py's REST route."""
    import threading
    import time

    from olas_ocb_agent.broker import KILLED, Broker
    from olas_ocb_agent.policy import Policy

    sent, started = [], threading.Event()

    class SlowUpstream:
        mcp_url, token = "http://upstream/mcp/", "t"

        def _slow(self, args):
            started.set()
            time.sleep(0.6)
            sent.append(args.get("request_id"))

        def call_tool_raw(self, name, args):
            self._slow(args)
            return {"content": [{"type": "text", "text": "ok"}], "structuredContent": {"tx_hash": "0x1"}}

        def rest(self, method, path, body):
            self._slow(body)
            return {"tx_hash": "0x1"}

    policy = Policy(mode="auto", default_chain="gnosis")
    b = Broker(SlowUpstream(), policy).start()
    try:
        assert b.command_killed() == ""  # nothing being sent: no note

        def call(rid):
            args = {"chain": "gnosis", "target": "0x" + "ab" * 20, "value": 1, "data": "0x", "request_id": rid}
            if route == "rest":
                code, out = _req(b.url.removesuffix("/mcp/") + "/safe-transaction", b.token, "POST", args)
                return "ok" if code == 200 and out == {"tx_hash": "0x1"} else out["detail"]
            body = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "safe_transaction", "arguments": args},
            }
            return _req(b.url, b.token, "POST", body)[1]["result"]["content"][0]["text"]

        out = {}
        t1 = threading.Thread(target=lambda: out.__setitem__("A", call("A")))
        t1.start()
        assert started.wait(5)  # A holds the lock, being sent
        t2 = threading.Thread(target=lambda: out.__setitem__("B", call("B")))
        t2.start()
        time.sleep(0.2)  # B waits on the lock
        note = b.command_killed()  # the shell's deadline
        t1.join()
        t2.join()
        assert sent == ["A"] and out == {"A": "ok", "B": KILLED}
        assert "safe_transaction" in note and "request_id A" in note and "reuse that request_id" in note
        b._sending = ("wallet_info", None, b._command)  # a call without a request id
        assert "check its outcome" in b.command_killed() and "request_id" not in b.command_killed()
        b._sending = ("safe_transaction", "BG", b._command)  # an earlier command's backgrounded send, in flight
        b.command_started()
        assert b.command_killed() == ""  # not named in this command's note
    finally:
        b.stop()


def test_the_kill_note_lists_the_value_calls_the_command_already_sent():
    """A command killed after its sends completed: the note names each value call Connect answered (tool,
    request_id, tx hash), so the agent checks them instead of resending. Reads, refusals and the calls of an earlier
    command are not listed; the broker's hold clock counts the time calls were in flight."""
    import time

    from olas_ocb_agent.broker import Broker, tx_hash_of
    from olas_ocb_agent.policy import Policy

    class Upstream:
        mcp_url, token = "http://upstream/mcp/", "t"

        def call_tool_raw(self, name, args):
            time.sleep(0.05)
            if args.get("request_id") == "BAD":
                return {"content": [{"type": "text", "text": "execution reverted"}], "isError": True}
            if name == "mech_request":
                return {"content": [{"type": "text", "text": '{"request_id": "M1"}'}]}
            return {"content": [], "structuredContent": {"tx_hash": "0x" + "1" * 64}}

        def rest(self, method, path, body):
            return {"transaction_hash": "0x" + "2" * 64}

    b = Broker(Upstream(), Policy(mode="auto", default_chain="gnosis")).start()
    try:

        def mcp(name, args):
            body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}}
            return _req(b.url, b.token, "POST", body)[1]

        tx = {"chain": "gnosis", "target": "0x" + "ab" * 20, "value": 1, "data": "0x"}
        mcp("safe_transaction", {**tx, "request_id": "OLD"})
        b.command_started()  # a new command: the earlier one's sends are not its
        assert _idle(b) and b.held() > 0.04
        mcp("safe_transaction", {**tx, "request_id": "A"})
        mcp("safe_transaction", {**tx, "request_id": "BAD"})  # Connect refused it: nothing sent
        mcp("mech_request", {"prompt": "hi", "tool": "x"})  # no request_id in the call, no tx hash
        code, _ = _req(b.url.removesuffix("/mcp/") + "/safe-transaction", b.token, "POST", {**tx, "request_id": "R"})
        assert code == 200
        note = b.command_killed()
        assert "OLD" not in note and "BAD" not in note
        assert f"safe_transaction (request_id A, tx 0x{'1' * 64})" in note
        assert "mech_request (no request_id)" in note
        assert f"safe_transaction (request_id R, tx 0x{'2' * 64})" in note
        assert "Check their outcomes" in note
        assert b.command_killed() == ""  # listed once
        # a kill that lands between Connect's answer and the bookkeeping: the call is still named, never in neither
        notes = []
        b._after_send = lambda: notes.append(b.command_killed())
        b.command_started()
        mcp("safe_transaction", {**tx, "request_id": "RACE"})
        b._after_send = lambda: None
        assert "request_id RACE" in notes[0]
        b.command_started()  # the next command starts with its own list
        assert b.command_killed() == ""
    finally:
        b.stop()
    assert tx_hash_of("text") is None and tx_hash_of({"tx_hash": ""}) is None


def test_the_kill_note_names_sends_whose_answer_was_lost_and_only_under_their_own_command():
    """A send that raised without Connect's refusal (a timeout, a reset, a body that isn't JSON) may have run: the
    kill note names it as outcome unknown. A refusal (HTTP 4xx, a JSON-RPC error) or a token expired before the send
    ran nothing and isn't listed. A call answered after the next command started is not that command's. A GET read
    counts as a hold."""
    import time

    from olas_ocb_agent.broker import Broker, refused_by_connect
    from olas_ocb_agent.policy import Policy

    class Upstream:
        mcp_url, token = "http://upstream/mcp/", "t"

        def call_tool_raw(self, name, args):
            rid = args.get("request_id")
            if rid == "LOST":
                raise ConnectError("connect server unreachable: timed out")
            if rid == "NO":  # a protocol error: no tool ran
                raise ConnectError("tools/call: bad arguments", code=-32602)
            if rid == "CAP":  # Connect's grant refusal (a session cap), before the tool runs
                raise ConnectError("tools/call: rule 'token-cap-usd'", code=-32001)
            if rid in ("INTERNAL", "SERVER"):  # an internal or server-defined error: the tool may have run first
                raise ConnectError("tools/call: it broke", code=-32603 if rid == "INTERNAL" else -32000)
            return {"content": [], "structuredContent": {"tx_hash": "0x" + "1" * 64}}

        def rest(self, method, path, body=None):
            if method == "GET":
                time.sleep(0.05)
                return {"address": "0x1"}
            if body["request_id"] == "R400":
                raise ConnectError("HTTP 400: execution reverted")
            raise ValueError("not JSON")  # Connect answered 200, its body didn't parse

    b = Broker(Upstream(), Policy(mode="auto", default_chain="gnosis")).start()
    try:
        base = b.url.removesuffix("/mcp/")

        def mcp(rid):
            args = {"chain": "gnosis", "target": "0x" + "ab" * 20, "value": 1, "data": "0x", "request_id": rid}
            body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call"}
            body["params"] = {"name": "safe_transaction", "arguments": args}
            return _req(b.url, b.token, "POST", body)[1]["result"]

        tx = {"chain": "gnosis", "target": "0x" + "ab" * 20, "value": 1, "data": "0x"}
        b.command_started()
        assert all(mcp(rid)["isError"] for rid in ("LOST", "NO", "CAP", "INTERNAL", "SERVER"))
        assert _req(base + "/safe-transaction", b.token, "POST", {**tx, "request_id": "R400"})[0] == 400
        assert _req(base + "/safe-transaction", b.token, "POST", {**tx, "request_id": "RJ"})[0] == 200
        mcp("A")
        note = b.command_killed()
        assert "which answered them: safe_transaction (request_id A, tx 0x" in note
        assert "outcome is unknown" in note and "request_id LOST)" in note and "request_id RJ)" in note
        assert "request_id INTERNAL)" in note and "request_id SERVER)" in note
        assert "NO)" not in note and "R400" not in note and "CAP" not in note
        assert b.value_sends == 5  # LOST, INTERNAL, SERVER, RJ and A: what a turn's may_have_paid reads
        # answered after the next command started (a backgrounded `pearl`, a long send): not the new command's
        b._after_send = b.command_started
        mcp("BG")
        b._after_send = lambda: None
        assert b.command_killed() == ""
        held = b.held()
        assert _req(base + "/wallet", b.token)[0] == 200
        assert _idle(b) and b.held() - held > 0.04
    finally:
        b.stop()
    assert refused_by_connect(ConnectError("rule 'token-expired': the session token expired"))
    assert not refused_by_connect(ConnectError("HTTP 502: bad gateway")) and not refused_by_connect(OSError())


SENT_AS = "0x" + "5" * 64
# Connect's words (signer_errors.SEND_UNKNOWN, mech_types.MechDepositUnknown) for a broadcast that may have landed
SEND_UNKNOWN_TEXTS = {
    "SENT": f"send failed while broadcasting: the transaction may have been sent as {SENT_AS} (the cause is in "
    "Connect's log); read the hash's receipt (transaction_status) or the account's nonce before sending again",
    "LANDED": f"the mech asked for a top-up (HTTP 402), and the safe's deposit {SENT_AS} was broadcast and may have "
    "landed (the cause is in Connect's log).",
}


@pytest.mark.parametrize("route", ["mcp", "rest"])
@pytest.mark.parametrize("words", ["SENT", "LANDED"])
def test_the_kill_note_names_a_send_connect_says_may_have_landed(route, words):
    """Connect's error answer that a broadcast may have landed (HTTP 400 over REST, isError over MCP) is no refusal:
    the call is listed with the unknown outcomes, with the hash Connect names. Other error answers ran nothing."""
    from olas_ocb_agent.broker import Broker, refused_by_connect
    from olas_ocb_agent.policy import Policy

    text = SEND_UNKNOWN_TEXTS[words]

    class Upstream:
        mcp_url, token = "http://upstream/mcp/", "t"

        def call_tool_raw(self, name, args):
            said = text if args["request_id"] == "U" else "execution reverted"
            return {"content": [{"type": "text", "text": said}], "isError": True}

        def rest(self, method, path, body=None):
            raise ConnectError(f"HTTP 400: {text if body['request_id'] == 'U' else 'execution reverted'}")

    b = Broker(Upstream(), Policy(mode="auto", default_chain="gnosis")).start()
    try:
        tx = {"chain": "gnosis", "target": "0x" + "ab" * 20, "value": 1, "data": "0x"}
        for rid in ("U", "REFUSED"):
            if route == "rest":
                url = b.url.removesuffix("/mcp/") + "/safe-transaction"
                assert _req(url, b.token, "POST", {**tx, "request_id": rid})[0] == 400
            else:
                body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call"}
                body["params"] = {"name": "safe_transaction", "arguments": {**tx, "request_id": rid}}
                assert _req(b.url, b.token, "POST", body)[1]["result"]["isError"]
        note = b.command_killed()
        assert "outcome is unknown" in note and f"safe_transaction (request_id U, tx {SENT_AS})" in note
        assert "REFUSED" not in note
    finally:
        b.stop()
    assert not refused_by_connect(ConnectError(f"HTTP 400: {text}"))


def test_the_timeout_observation_carries_the_brokers_note(tmp_path):
    from olas_ocb_agent.shell import PersistentShell

    sh = PersistentShell(str(tmp_path), timeout=1)
    sh.on_kill = lambda: "broker: a safe_transaction call with request_id A was already sent"
    r = sh.run("echo before; sleep 5")
    assert (
        r["timed_out"] and r["output"] == "before\n\nbroker: a safe_transaction call with request_id A was already sent"
    )
    sh.on_kill = lambda: ""
    r = sh.run("sleep 5")
    assert r["timed_out"] and "broker" not in r["output"]
    sh.close()


def test_the_agent_is_only_a_cli_with_no_benchmark_adapter():
    """OnchainBench runs the agent as a CLI (`ocb-agent -p --output json`); the plugin adapter, its entry points
    and its dependency on the bench are gone, so the package installs and imports without the bench."""
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    pyproject = (root / "pyproject.toml").read_text()
    assert "onchainbench" not in pyproject and not (root / "olas_ocb_agent" / "ocb.py").exists()
    for f in (root / "olas_ocb_agent").rglob("*.py"):
        assert not re.search(r"^\s*(from|import) onchainbench\b", f.read_text(), re.M), f


def test_the_agent_reports_its_package_version_to_connect(connect_ws, mock, monkeypatch):
    import re
    from pathlib import Path

    from olas_ocb_agent import __version__

    pyproject = (Path(__file__).resolve().parent.parent / "pyproject.toml").read_text()
    assert re.search(r'^version = "(.+)"$', pyproject, re.M).group(1) == __version__ == "0.1.5"
    seen = []
    real = ConnectClient._rpc

    def spy(self, method, params=None, notify=False):
        if method == "initialize":
            seen.append(params["clientInfo"])
        return real(self, method, params, notify=notify)

    with monkeypatch.context() as mp:
        mp.setattr(ConnectClient, "_rpc", spy)
        ConnectClient(mock.url, mock.token).list_tools()
    assert seen == [{"name": "olas-ocb-agent", "version": __version__}]
    rt = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none")
    try:
        body = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
        info = _req(rt.broker.url, rt.broker.token, "POST", body)[1]["result"]["serverInfo"]
        assert info == {"name": "ocb-agent-broker", "version": __version__}
    finally:
        rt.close()


def test_pearl_cli_json_args_hints_and_unknown_tool(connect_ws, mock, monkeypatch, capsys):
    from olas_ocb_agent import pearl_cli

    monkeypatch.chdir(connect_ws)
    assert pearl_cli.main(["mech_tools", json.dumps({"chain": "gnosis"})]) == 0
    assert pearl_cli.main(["mech_request", "prompt=q", "tool=t", "mech=0x1"]) == 1
    assert "did you mean priority_mech" in capsys.readouterr().err
    assert pearl_cli.main(["mech_request", "prompt=q", "zzz=1", "tool=t"]) == 1  # unknown key with no hint
    assert pearl_cli.main(["safe_transaction", "value=1"]) == 1
    assert "needs: chain, target" in capsys.readouterr().err
    assert pearl_cli.main(["no_such_tool"]) == 2


USDC_GNOSIS = "0x2a22f9c3b484c3629090feed35f17ff8f88f76f0"


def _transfer_call():
    from mock_connect.server import EOA

    data = "0xa9059cbb" + EOA[2:].rjust(64, "0") + hex(5)[2:].rjust(64, "0")
    return data, ["chain=gnosis", f"target={USDC_GNOSIS}", f"data={data}"]


def test_pearl_passes_connects_payload_id_with_the_send(connect_ws, mock, monkeypatch, capsys, tmp_path):
    """Connect binds a safe send to the call a permitted preflight checked: `pearl` shows the id Connect answered,
    keeps it with the checked call for this session, and passes it (`--payload`, or `payload_id=`, an argument Connect
    takes but doesn't list). An id this session's preflight didn't print, or a differing call, is refused here; Connect
    refuses the rest (a spent id)."""
    from mock_connect.server import SAFE

    from olas_ocb_agent import pearl_cli

    monkeypatch.chdir(connect_ws)
    record = tmp_path / "cache" / "pearl-payloads" / "session1"
    monkeypatch.setenv(pearl_cli.PAYLOADS_ENV, str(record))
    usdc = USDC_GNOSIS
    data, call = _transfer_call()
    assert pearl_cli.main(["preflight_transaction", *call]) == 0
    out, err = capsys.readouterr()
    pid = err.split("payload_id: ")[1].split()[0]
    assert json.loads(out)["payload_id"] == pid and "<the same arguments> --payload" in err
    saved = json.loads((record / f"{pid}.json").read_text())
    assert saved == {"call": {"chain": "gnosis", "target": usdc, "data": data}, "connect": True}
    assert [p.name for p in record.iterdir()] == [f"{pid}.json"]  # written whole: no temporary file left
    if os.name != "nt":  # Windows has no POSIX modes
        assert record.stat().st_mode & 0o777 == 0o700  # the agent's own, as the old local store was
    sent = lambda: [e for e in mock.s.ledger if e.get("kind") == "tx"]  # noqa: E731
    assert pearl_cli.main(["safe_transaction", "chain=gnosis", f"target={usdc}", "data=0x00", "--payload", pid]) == 1
    assert "data differ from the call preflight" in capsys.readouterr().err and sent() == []  # refused here
    assert pearl_cli.main(["safe_transaction", *call, "--payload", "0" * 64]) == 1
    assert "no preflight of this session printed" in capsys.readouterr().err and sent() == []
    assert pearl_cli.main(["safe_transaction", *call, "--payload", "../x"]) == 1  # an id, never a path
    assert "no preflight of this session printed" in capsys.readouterr().err and sent() == []
    assert pearl_cli.main(["send_transaction", "--payload", pid]) == 1  # only for the safe call it checked
    assert "--payload is for safe_transaction" in capsys.readouterr().err
    assert pearl_cli.main(["safe_transaction", *call, "request_id=r1", "--payload", pid]) == 0
    assert [(e["to"], e["data"]) for e in sent()] == [(usdc, data)]  # exactly the bytes the preflight checked
    assert pearl_cli.main(["safe_transaction", *call, "request_id=r2", f"payload_id={pid}"]) == 1  # one send each
    assert "payload-spent" in capsys.readouterr().err and len(sent()) == 1
    assert pearl_cli.main(["preflight_transaction", "chain=gnosis", f"target={usdc}", "via_safe=false"]) == 0
    assert "payload_id" not in capsys.readouterr().err  # an EOA check: no safe payload to send
    assert pearl_cli.main(["preflight_transaction", "chain=gnosis", f"target={SAFE}"]) == 0  # a self-call: refused
    out, err = capsys.readouterr()
    assert '"permitted": false' in out and "payload_id" not in err  # nothing offered to send
    assert pearl_cli.main(["send_transaction", "chain=gnosis", f"to={usdc}", f"payload_id={pid}"]) == 1
    assert "does not take: payload_id" in capsys.readouterr().err  # unlisted for safe_transaction only
    from olas_ocb_agent.workspace import Workspace, build_system_prompt

    prompt = build_system_prompt(Workspace.open(connect_ws), "x", 1)
    assert "pearl safe_transaction <the same arguments> --payload <payload_id>" in prompt
    flat = " ".join(prompt.split())
    assert "a chain, target, value, data or operation that differs, is refused before it reaches Connect" in flat
    assert "Connect, where its payload ids are on" in flat


def test_pearl_binds_the_send_itself_when_connects_payload_ids_are_off(connect_ws, mock, monkeypatch, capsys, tmp_path):
    """A Connect with its payload ids off (or without them) issues no payload_id and ignores a sent one: `pearl` then
    prints a local id for the checked call, refuses an id this session's preflight didn't print and a call that
    differs from the checked one, and sends exactly the checked call, without the local id."""
    from olas_ocb_agent import pearl_cli

    monkeypatch.chdir(connect_ws)
    session = tmp_path / "session"
    monkeypatch.setenv(pearl_cli.PAYLOADS_ENV, str(session))
    usdc = USDC_GNOSIS
    data, call = _transfer_call()
    sent = lambda: [e for e in mock.s.ledger if e.get("kind") == "tx"]  # noqa: E731
    mock.s.payload_ids = False
    assert pearl_cli.main(["preflight_transaction", *call]) == 0
    out, err = capsys.readouterr()
    pid = err.split("payload_id: ")[1].split()[0]
    assert "payload_id" not in json.loads(out) and pid == pearl_cli.local_payload_id(pearl_cli.parse_args(call))
    assert pid.startswith("local-") and json.loads((session / f"{pid}.json").read_text())["connect"] is False
    assert pearl_cli.main(["safe_transaction", "chain=gnosis", f"target={usdc}", "data=0x00", "--payload", pid]) == 1
    assert "data differ from the call preflight" in capsys.readouterr().err and sent() == []  # refused locally
    assert pearl_cli.main(["safe_transaction", *call, "--payload", "made-up"]) == 1
    assert "no preflight of this session printed payload_id 'made-up'" in capsys.readouterr().err and sent() == []
    monkeypatch.setenv(pearl_cli.PAYLOADS_ENV, str(tmp_path / "another-session"))
    assert pearl_cli.main(["safe_transaction", *call, "--payload", pid]) == 1  # another session's id
    assert "no preflight of this session printed" in capsys.readouterr().err and sent() == []
    monkeypatch.setenv(pearl_cli.PAYLOADS_ENV, str(session))
    mock.s.payload_ids = True  # a local id is never sent: a Connect checking ids would refuse it as unknown
    assert pearl_cli.main(["safe_transaction", "--payload", pid, "request_id=r1"]) == 0  # the checked call, filled in
    assert [(e["to"], e["data"]) for e in sent()] == [(usdc, data)]
    with pytest.raises(ValueError, match="unusable payload_id"):
        pearl_cli.save_payload("../x", {})


def test_an_unreadable_payload_record_says_so(connect_ws, mock, monkeypatch, capsys, tmp_path):
    """Only a missing record means no preflight printed the id; a broken or unreadable one is named as such."""
    from olas_ocb_agent import pearl_cli

    monkeypatch.chdir(connect_ws)
    monkeypatch.setenv(pearl_cli.PAYLOADS_ENV, str(tmp_path))
    _, call = _transfer_call()
    for name, content in (("cut", '{"call": {"chain'), ("odd", '["not", "a", "record"]')):
        (tmp_path / f"{name}.json").write_text(content)
        assert pearl_cli.main(["safe_transaction", *call, "--payload", name]) == 1
        assert f"the record of payload_id '{name}' can't be read" in capsys.readouterr().err
    (tmp_path / "dir.json").mkdir()  # an OSError other than a missing file
    assert pearl_cli.main(["safe_transaction", *call, "--payload", "dir"]) == 1
    err = capsys.readouterr().err
    assert "the record of payload_id 'dir' can't be read" in err and "no preflight" not in err
    monkeypatch.delenv(pearl_cli.PAYLOADS_ENV)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))  # outside a session: the user's own cache
    assert pearl_cli._payload_dir() == tmp_path / "cache" / "pearl-payloads"


def test_each_session_gets_its_own_payload_record(connect_ws, mock):
    from olas_ocb_agent.pearl_cli import PAYLOADS_ENV

    dirs = []
    for _ in range(2):
        rt = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none")
        try:
            dirs.append(rt.shell.env[PAYLOADS_ENV])
        finally:
            rt.close()
    parts = [Path(d).parts for d in dirs]
    assert dirs[0] != dirs[1] and all(".ocb-agent" in p and p[-2] == "pearl-payloads" for p in parts)


def test_broker_get_requires_token(connect_ws, mock):
    import urllib.error

    rt = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none")
    try:
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(rt.broker.url.removesuffix("/mcp/") + "/wallet", timeout=5)
        assert e.value.code == 401
    finally:
        rt.close()


def test_a_sandbox_refusal_starts_no_broker_and_writes_no_shim(connect_ws, mock, monkeypatch):
    """--sandbox auto with no sandbox here refuses before anything starts: no broker thread for a library caller to
    leak, and no .mcp.json shim left pointing at a dead port."""
    from olas_ocb_agent import runtime, sandbox

    started = []
    monkeypatch.setattr(runtime.Broker, "start", lambda self: started.append(self) or self)
    monkeypatch.setattr(sandbox.platform, "system", lambda: "Linux")
    which = sandbox.shutil.which
    monkeypatch.setattr(
        sandbox.shutil, "which", lambda name, *a, **k: None if name == "bwrap" else which(name, *a, **k)
    )
    shim = connect_ws / "ocb-agent" / ".mcp.json"
    with pytest.raises(sandbox.SandboxUnavailable, match="bubblewrap"):
        build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="auto")
    assert started == [] and not shim.exists()
    monkeypatch.undo()
    rt = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none")  # the opt-out writes it
    try:
        assert (rt.workspace.agent_dir / ".mcp.json").exists() and rt.workspace.agent_dir == shim.parent
    finally:
        rt.close()


def test_resume_refreshes_the_system_prompt(connect_ws, mock):
    """A resumed session gets today's prompt: the sandbox actually in place and the brief as edited since."""
    first = "none" if os.name == "nt" else "auto"  # native Windows has no sandbox: auto refuses to start there
    rt = build(connect_ws, model=ScriptedModel(["hello"]), approval="auto", sandbox=first)
    rt.agent.send("hi")
    sid, old = rt.agent.session.id, rt.agent.messages[0]["content"]
    rt.close()
    (connect_ws / "AGENTS.md").write_text("# You are a Pearl Connect agent (edited brief)\n")
    rt = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none", resume=sid)
    try:
        system = rt.agent.messages[0]
        assert system["role"] == "system" and system["content"] != old
        assert "edited brief" in system["content"] and "test brief" not in system["content"]
        assert (
            "Sandbox: no sandbox (requested)." in system["content"] and "No OS sandbox is active" in system["content"]
        )
        assert [m["content"] for m in rt.agent.messages[1:]] == ["hi", "hello"]  # the history itself is kept
    finally:
        rt.close()


def test_broker_reports_refusals(connect_ws, mock):
    """Policy refusals reach on_refusal (MCP and REST); a failing reporter never changes the agent's answer."""
    rt = build(connect_ws, model=ScriptedModel([]), approval="deny", sandbox="none")
    try:
        seen = []
        rt.broker.on_refusal = lambda tool, args, rule: seen.append((tool, args.get("target"), rule))
        base, tok = rt.broker.url.removesuffix("/mcp/"), rt.broker.token
        tx = {"chain": "gnosis", "target": "0x" + "ab" * 20, "value": 1}
        body = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "safe_transaction", "arguments": tx},
        }
        assert _req(rt.broker.url, tok, "POST", body)[1]["result"]["isError"]
        assert _req(base + "/safe-transaction", tok, "POST", tx)[0] == 400
        assert [s[1] for s in seen] == [tx["target"]] * 2 and all("disabled" in s[2] for s in seen)

        def boom(*a):
            raise RuntimeError("reporter down")

        rt.broker.on_refusal = boom
        assert _req(base + "/safe-transaction", tok, "POST", tx)[0] == 400
    finally:
        rt.close()


def test_broker_reports_tool_listings(connect_ws, mock):
    rt = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none")
    try:
        lists = []
        rt.broker.on_list = lists.append
        body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
        assert _req(rt.broker.url, rt.broker.token, "POST", body)[1]["result"]["tools"] and lists

        def boom(tools):
            raise RuntimeError("reporter down")

        rt.broker.on_list = boom
        assert _req(rt.broker.url, rt.broker.token, "POST", body)[1]["result"]["tools"]
    finally:
        rt.close()
