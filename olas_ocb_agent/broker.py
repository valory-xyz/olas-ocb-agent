"""Local broker between the sandboxed agent and the connect server.

The harness process reads the real .mcp.json (as Claude Code does), mints the
session's scoped token from it when caps are on (olas_ocb_agent/caps.py), and
keeps the token it calls Connect with in memory. The agent only ever sees a
shim .mcp.json that points here with a broker token. The broker speaks the same
MCP and REST API as the connect server, so Connect's skills, signer_client.py
and the `pearl` CLI work unchanged; every value call passes the session Policy
(ask, auto or deny) first, and Connect enforces the caps on the token. A Connect
refusal under the token's caps is explained to the agent and reported to the user.
"""

from __future__ import annotations

import contextlib
import json
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from . import __version__
from .caps import cap_rule, explain
from .connect_client import ConnectClient, ConnectError, decode_tool_result
from .policy import REST_READ_ROUTES, REST_VALUE_ROUTES, VALUE_TOOLS, Policy

KILLED = "broker: the command that made this call was stopped (timed out) before it was sent; not sent"


def tx_hash_of(res) -> str | None:
    """The tx hash in Connect's answer to a value call (an MCP result or a REST body), if it names one."""
    value = decode_tool_result(res) if isinstance(res, dict) and "content" in res else res
    if not isinstance(value, dict):
        return None
    tx = value.get("tx_hash") or value.get("transaction_hash")
    return tx if isinstance(tx, str) and tx else None


def has_intent(args) -> bool:
    """Whether a call carries an intent, as Connect reads it: a JSON string is decoded first (one that isn't JSON
    stays the string, which Connect then refuses as a bad intent), and only None (or no `intent`) is no intent."""
    raw = args.get("intent") if isinstance(args, dict) else None
    if isinstance(raw, str):
        with contextlib.suppress(ValueError):
            raw = json.loads(raw)
    return raw is not None


def rpc_error(e: Exception) -> dict:
    """A JSON-RPC error for a request the broker couldn't handle: malformed JSON, or a crash."""
    code = -32700 if isinstance(e, json.JSONDecodeError) else -32603
    return {"code": code, "message": broker_error(e)}


def broker_error(e: Exception) -> str:
    return str(e) if isinstance(e, ConnectError) else f"broker: could not handle the request: {type(e).__name__}: {e}"


class Broker:
    def __init__(self, upstream: ConnectClient, policy: Policy, host: str = "127.0.0.1", port: int = 0):
        self.upstream = upstream
        self.policy = policy
        self.token = secrets.token_urlsafe(24)
        self._lock = threading.Lock()  # one upstream MCP session; serialize calls on it
        self.epoch = 0  # bumped when the shell kills a command: its calls not yet sent are refused
        self._sending = None  # (tool, request_id) of the MCP call being sent upstream, if any
        # the value calls sent upstream for the running command (tool, request_id, tx hash): named if it is killed
        self._sent: list[tuple[str, object, object]] = []
        self.in_flight = 0  # POSTs being handled (approvals, upstream calls); see busy()
        self._held, self._busy_since = 0.0, 0.0  # seconds with a POST in flight, summed; when the current run began
        self._count_lock = threading.Lock()
        self.on_refusal = None  # called (tool, args, rule) when policy refuses a call; the eval logs these
        self.on_list = None  # called (tools) when the agent lists tools: the eval records what it saw
        self.connect_refusals: list[dict] = []  # Connect's refusals under the session token's caps (for /cost)
        broker = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # quiet
                pass

            def _send(self, code: int, obj: dict | None, extra: dict | None = None):
                body = b"" if obj is None else json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                for k, v in (extra or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

            def _authed(self) -> bool:
                if self.headers.get("Authorization", "") != f"Bearer {broker.token}":
                    self._send(401, {"detail": "unauthorized"})
                    return False
                return True

            def _body(self) -> dict:
                n = int(self.headers.get("Content-Length") or 0)
                return json.loads(self.rfile.read(n) or b"{}")

            def do_GET(self):
                if not self._authed():
                    return
                path = urlsplit(self.path).path.rstrip("/")
                if path not in REST_READ_ROUTES:
                    return self._send(404, {"detail": f"broker: route {path} not exposed"})
                try:
                    with broker._lock:
                        self._send(200, broker.upstream.rest("GET", self.path))
                except ConnectError as e:
                    self._send(400, {"detail": explain(str(e))})

            def do_POST(self):
                with broker.counting():
                    try:
                        self._post()
                    except Exception as e:  # noqa: BLE001 - a malformed body or a crash: a JSON-RPC error back
                        with contextlib.suppress(OSError):  # unless the client is gone
                            self._send(200, {"jsonrpc": "2.0", "id": None, "error": rpc_error(e)})

            def _post(self):
                if not self._authed():
                    return
                path = urlsplit(self.path).path.rstrip("/")
                body = self._body()
                if path == "/mcp":
                    return self._mcp(body)
                if path in REST_VALUE_ROUTES:
                    tool, epoch = REST_VALUE_ROUTES[path], broker.epoch
                    d = broker.policy.check(tool, body)
                    if not d.allowed:
                        broker.refused(tool, body, d.rule)
                        return self._send(400, {"detail": d.rule})
                else:  # reads are GET-only (/wallet); nothing else is forwarded
                    return self._send(404, {"detail": f"broker: route {path} not exposed"})
                try:
                    forwarded, res = broker._forward(
                        epoch, tool, body, lambda: broker.upstream.rest("POST", path, body)
                    )
                    if not forwarded:
                        return self._send(400, {"detail": KILLED})
                    self._send(200, res)
                except ConnectError as e:
                    self._send(400, {"detail": broker.connect_refused(tool, body, str(e))})

            def _mcp(self, msg: dict):
                mid, method, params = msg.get("id"), msg.get("method"), msg.get("params") or {}
                sid = {"Mcp-Session-Id": "ocb-agent-broker"}
                if mid is None:  # notification
                    return self._send(202, None, sid)

                def ok(result):
                    self._send(200, {"jsonrpc": "2.0", "id": mid, "result": result}, sid)

                if method == "initialize":
                    return ok(
                        {
                            "protocolVersion": params.get("protocolVersion", "2025-06-18"),
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "ocb-agent-broker", "version": __version__},
                        }
                    )
                if method == "ping":
                    return ok({})
                try:
                    if method == "tools/list":
                        with broker._lock:
                            tools = broker.upstream.list_tools()
                        if broker.on_list is not None:
                            with contextlib.suppress(Exception):  # reporting must never change what the agent gets
                                broker.on_list(tools)
                        return ok({"tools": tools})
                    if method == "tools/call":
                        name, args = params.get("name", ""), params.get("arguments") or {}
                        epoch = broker.epoch
                        meta = params.get("_meta")  # the agent's reason, for the approval prompt; never forwarded
                        reason = meta.get("reason") if isinstance(meta, dict) else None
                        d = broker.policy.check(name, args, reason)
                        if not d.allowed:
                            broker.refused(name, args, d.rule)
                            return ok({"content": [{"type": "text", "text": d.rule}], "isError": True})
                        try:
                            forwarded, res = broker._forward(
                                epoch, name, args, lambda: broker.upstream.call_tool_raw(name, args)
                            )
                        except ConnectError as e:
                            text = broker.connect_refused(name, args, str(e))
                            return ok({"content": [{"type": "text", "text": text}], "isError": True})
                        if not forwarded:  # killed since it arrived: nothing was sent
                            return ok({"content": [{"type": "text", "text": KILLED}], "isError": True})
                        if isinstance(res, dict) and res.get("isError"):
                            text = decode_tool_result(res)
                            told = broker.connect_refused(name, args, text) if isinstance(text, str) else text
                            if told != text:  # a cap's refusal, or an intent gate's: explained
                                return ok({"content": [{"type": "text", "text": told}], "isError": True})
                        return ok(res)
                except ConnectError as e:
                    return ok({"content": [{"type": "text", "text": str(e)}], "isError": True})
                except Exception as e:  # noqa: BLE001 - refuse with a reason, don't drop the call
                    return ok(
                        {"content": [{"type": "text", "text": f"broker: {type(e).__name__}: {e}"}], "isError": True}
                    )
                self._send(
                    200, {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"{method} not supported"}}
                )

        self.server = ThreadingHTTPServer((host, port), Handler)
        self.server.daemon_threads = True
        self.url = f"http://{host}:{self.server.server_address[1]}/mcp/"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def refused(self, tool: str, args: dict, rule: str) -> None:
        if self.on_refusal is not None:
            with contextlib.suppress(Exception):  # reporting must never change what the agent gets back
                self.on_refusal(tool, args, rule)

    def connect_refused(self, tool: str, args: dict, text: str) -> str:
        """What the agent gets for Connect's refusal of a forwarded call. One under the session token's caps
        ('token-...', or an intent-gate rule the capped intent brings) is explained, and reported like the broker's
        own refusals (the user's [blocked] note, the eval's log). An intent gate's refusal of the call's own declared
        intent is no cap's: it is explained as a mismatch to fix, and not reported."""
        capped, intent = self.capped(), has_intent(args)
        if cap_rule(text, capped, intent) is None:
            return explain(text, capped, intent)
        rule = f"Connect: {text}"
        self.connect_refusals.append({"tool": tool, "args": args, "allowed": False, "rule": rule})
        self.refused(tool, args, rule)
        return explain(text, capped, intent)

    def capped(self) -> bool:
        """Whether the upstream token carries value caps, so Connect holds every call to its intent."""
        return bool(self.policy.token_capped and self.policy.caps.value_capped())

    @contextlib.contextmanager
    def counting(self):
        with self._count_lock:
            if self.in_flight == 0:
                self._busy_since = time.monotonic()
            self.in_flight += 1
        try:
            yield
        finally:
            with self._count_lock:
                self.in_flight -= 1
                if self.in_flight == 0:
                    self._held += time.monotonic() - self._busy_since

    def _forward(self, epoch: int, name: str, args: dict, call) -> tuple[bool, object]:
        """Send a value call upstream (MCP or REST): (True, call()) under the upstream lock, or (False, None) if the
        command that made it was killed since it arrived. The kill is checked here, right before the send: the call
        may have waited on an approval or a slow call ahead of it. While the call is being sent, a kill reports it
        (command_killed); once sent, a value call Connect didn't refuse is kept for the kill note too."""
        rid = args.get("request_id") if isinstance(args, dict) else None
        with self._lock:
            with self._count_lock:
                killed = self.epoch != epoch
                if not killed:
                    self._sending = (name, rid)
            if killed:
                return False, None
            res, ok = None, False
            try:
                res = call()
                ok = name in VALUE_TOOLS and not (isinstance(res, dict) and res.get("isError"))
            finally:
                self._after_send()  # a test's hook: between the answer and the bookkeeping below
                with self._count_lock:  # one step: the call is never in neither place for a kill to miss
                    self._sending = None
                    if ok:  # sent and answered: named in the kill note, even if the kill came while it was sent
                        self._sent.append((name, rid, tx_hash_of(res)))
            return True, res

    def _after_send(self) -> None:
        """Nothing; tests replace it to land a kill between Connect's answer and the bookkeeping."""

    def command_started(self) -> None:
        """A new shell command: the value calls sent for the one before it are no longer the running command's."""
        with self._count_lock:
            self._sent = []

    def command_killed(self) -> str:
        """Refuse the killed command's calls not yet sent. Returns a note for the agent naming the value calls it
        already sent and the call being sent at the kill (its result is lost with the command), or "" if none."""
        with self._count_lock:
            self.epoch += 1
            sending, sent, self._sent = self._sending, self._sent, []
        notes = []
        if sent:
            done = "; ".join(
                name
                + (f" (request_id {rid}" if rid is not None else " (no request_id")
                + (f", tx {tx})" if tx else ")")
                for name, rid, tx in sent
            )
            notes.append(
                f"broker: the killed command had already sent these calls to Connect, which answered them: {done}. "
                "Check their outcomes before doing any of them again"
            )
        if sending is not None:
            name, rid = sending
            if rid is None:
                notes.append(
                    f"broker: a {name} call was already sent to Connect when the command was killed; check its outcome"
                )
            else:
                notes.append(
                    f"broker: a {name} call with request_id {rid} was already sent to Connect when the command was "
                    "killed; check its outcome, and if you retry, reuse that request_id"
                )
        return "\n".join(notes)

    def busy(self) -> bool:
        """A call is waiting in the broker: the agent's shell command shouldn't time out under it."""
        return self.in_flight > 0

    def held(self) -> float:
        """Seconds the broker has held calls so far (any POST in flight: an approval, an upstream send). The shell
        adds the time held during a command to its deadline."""
        with self._count_lock:
            return self._held + (time.monotonic() - self._busy_since if self.in_flight else 0.0)

    def start(self) -> Broker:
        self._thread.start()
        return self

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def shim_mcp_json(self) -> dict:
        return {
            "mcpServers": {
                "pearl-connect": {
                    "type": "http",
                    "url": self.url,
                    "headers": {"Authorization": f"Bearer {self.token}"},
                }
            }
        }
