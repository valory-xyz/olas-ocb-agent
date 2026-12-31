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
import re
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import NamedTuple
from urllib.parse import urlsplit

from . import __version__
from .call_view import SENDS, Surface, may_deposit, read_argument
from .caps import cap_rule, explain
from .connect_client import ConnectClient, ConnectError, decode_tool_result, result_text
from .policy import (
    BY_READ_ONLY,
    BY_USER,
    REST_READ_ROUTES,
    REST_VALUE_ROUTES,
    TURN_ENDED,
    UNANSWERED,
    VALUE_TOOLS,
    Decision,
    Policy,
)

COMMAND_KILLED = "command-killed"
KILLED = "broker: the command that made this call was stopped (timed out) before it was sent; not sent"


class Ticket(NamedTuple):
    """What a call arrived under."""

    epoch: int  # the kill epoch
    command: int  # the shell command
    turn: int | None  # the turn; None between turns


class Sent(NamedTuple):
    """A value call that went out, or may have."""

    tool: str
    request_id: object
    tx: str | None
    settled: bool  # it succeeded, or was mined and reverted; else its outcome is listed as unknown


def tx_hash_of(res) -> str | None:
    """The tx hash in Connect's answer to a value call (an MCP result or a REST body), if it names one."""
    value = decode_tool_result(res) if isinstance(res, dict) and "content" in res else res
    if not isinstance(value, dict):
        return None
    tx = value.get("tx_hash") or value.get("transaction_hash")
    return tx if isinstance(tx, str) and tx else None


# JSON-RPC protocol errors: parse error, invalid request, method (or tool) not found, invalid params; and Connect's
# grant refusal (-32001, a session cap), answered before the tool runs. The call never reached a tool, so nothing
# ran. Any other code (-32603 internal error, another server-defined one) may come after it ran.
REFUSED_RPC_CODES = {-32700, -32600, -32601, -32602, -32001}


# Connect's words for a broadcast that may have landed (SendUnknown, and the mech deposit's MechDepositUnknown): an
# error answer (HTTP 400 over REST, isError over MCP) whose outcome is unknown, not a refusal.
SEND_UNKNOWN_WORDS = ("the transaction may have been sent", "was broadcast and may have landed")
# and for a mech request that was paid, or may have been, though no answer came of it
MECH_PAID_WORDS = (
    "the mech failed the request and was paid for it",
    "pending_request_ids: [",  # the mech's answer was lost
    "cannot tell whether it was paid for",
    "mech request failed: ",  # a failure after the request started, whose spend Connect doesn't know
)
# and for one refused after a deposit or its token approval went out: the request_id is freed, so a repeat can pay
MECH_DEPOSIT_WORDS = (
    "stays in the mech balance",
    "Auto-deposit did not clear the 402",
    "(only the token's approve was)",
)
# its refusals once it may have deposited, which don't say whether it did
MECH_LATE_REFUSALS = (
    "rule 'mech-",
    "mech request not sent: ",
    "could not read the marketplace nonce: ",
    "the mech asked for a top-up (HTTP 402), which failed: ",
    "s left; nothing was sent",
)
# and for a send its RPC failed on, before the broadcast or in it: this frees the request_id too
SEND_FAILED_WORDS = ("the RPC could not take the transaction",)
MINED_REVERT = re.compile(r"transaction (0x[0-9a-fA-F]{64}) reverted: ")
TX_HASH = re.compile(r"0x[0-9a-fA-F]{64}")


def send_unknown(text) -> bool:
    """Whether Connect's error answer says the call's transaction may have been sent."""
    return isinstance(text, str) and any(w in text for w in SEND_UNKNOWN_WORDS)


def unworded(tool: str, text: str) -> bool:
    """Whether Connect's error answer is its fixed one, which doesn't say whether anything was sent or paid."""
    return f"{tool} failed (the cause is in Connect's log)" in text


def send_failed(tool: str, text: str) -> bool:
    """Whether Connect's error answer says its RPC failed on a send, which doesn't say whether it was broadcast."""
    return tool in SENDS and any(w in text for w in SEND_FAILED_WORDS)


def reverted_tx(tool: str, text: str) -> str | None:
    """The hash of a send that Connect says was mined and reverted: it went out, and its gas was paid."""
    m = MINED_REVERT.search(text) if tool in SENDS else None
    return m.group(1) if m else None


def mech_paid(tool: str, text: str) -> bool:
    """Whether Connect's error answer to a mech request says it was paid for, or may have been."""
    return tool == "mech_request" and any(w in text for w in MECH_PAID_WORDS)


def mech_deposited(tool: str, args: dict, text: str) -> bool:
    """Whether Connect refused a mech request after a deposit, or its token approval, went out, or may have."""
    if tool != "mech_request":
        return False
    return any(w in text for w in MECH_DEPOSIT_WORDS + (MECH_LATE_REFUSALS if may_deposit(args) else ()))


def hash_in(text: str) -> str | None:
    """The first tx hash an error text names, if any."""
    m = TX_HASH.search(text)
    return m.group(0) if m else None


def ran_nothing(e: BaseException) -> bool:
    """Whether a send that raised surely ran nothing: it never left, or Connect refused it."""
    if not isinstance(e, ConnectError):
        return False
    if e.unsent:
        return True
    return not send_unknown(str(e)) and (e.code in REFUSED_RPC_CODES or str(e).startswith("HTTP 4"))


def has_intent(args) -> bool:
    """Whether a call carries an intent, as Connect reads it: only None (or no `intent`) is none."""
    return isinstance(args, dict) and read_argument("safe_transaction", "intent", args.get("intent")) is not None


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
        self._sending = None  # (tool, request_id, command) of the call being sent upstream, if any
        self.value_sends = 0  # value calls that sent, signed or paid something, or may have, since the start
        self._sent: list[Sent] = []  # the running command's value calls, for the kill note
        self._command = 0  # bumped when the shell starts a command: a call is listed only under the one it came in
        self.in_flight = 0  # requests being handled (approvals, upstream calls, reads); see busy()
        self._held, self._busy_since = 0.0, 0.0  # seconds with a request in flight, summed; when this run began
        self._count_lock = threading.Lock()
        self.on_refusal = None  # called (tool, args, rule) when policy refuses a call; the eval logs these
        self.on_list = None  # called (tools) when the agent lists tools: the eval records what it saw
        self.connect_refusals: list[dict] = []  # Connect's refusals under the session token's caps (for /cost)
        self.session_id: str | None = None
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
                with broker.counting():  # a read waits on the upstream lock too: a hold like any other
                    try:
                        with broker._lock:
                            self._send(200, broker.upstream.rest("GET", self.path))
                    except ConnectError as e:
                        self._send(400, {"detail": explain(str(e))})

            def do_POST(self):
                ticket = broker.ticket()  # before anything the call can wait for, its own body included
                with broker.counting():
                    try:
                        self._post(ticket)
                    except Exception as e:  # noqa: BLE001 - a malformed body or a crash: a JSON-RPC error back
                        with contextlib.suppress(OSError):  # unless the client is gone
                            self._send(200, {"jsonrpc": "2.0", "id": None, "error": rpc_error(e)})

            def _post(self, ticket: Ticket):
                if not self._authed():
                    return
                path = urlsplit(self.path).path.rstrip("/")
                body = self._body()
                if path == "/mcp":
                    return self._mcp(body, ticket)
                if path in REST_VALUE_ROUTES:
                    tool = REST_VALUE_ROUTES[path]
                    d = broker.policy.check(tool, body, turn=ticket.turn, surface="rest")
                    if not d.allowed:
                        broker.refused(tool, body, d.rule)
                        return self._send(400, {"detail": d.rule})
                else:  # reads are GET-only (/wallet); nothing else is forwarded
                    return self._send(404, {"detail": f"broker: route {path} not exposed"})
                try:
                    unsent, res = broker._forward(
                        ticket, d, tool, body, "rest", lambda: broker.upstream.rest("POST", path, body)
                    )
                    if unsent:
                        return self._send(400, {"detail": unsent})
                    self._send(200, res)
                except ConnectError as e:
                    self._send(400, {"detail": broker.connect_refused(tool, body, str(e))})

            def _mcp(self, msg: dict, ticket: Ticket):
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
                        name = params.get("name", "")
                        args = broker.tagged(name, params.get("arguments") or {})  # as Connect gets it
                        meta = params.get("_meta")  # the agent's reason, for the approval prompt; never forwarded
                        reason = meta.get("reason") if isinstance(meta, dict) else None
                        d = broker.policy.check(name, args, reason, turn=ticket.turn, surface="mcp")
                        if not d.allowed:
                            broker.refused(name, args, d.rule)
                            return ok({"content": [{"type": "text", "text": d.rule}], "isError": True})
                        try:
                            unsent, res = broker._forward(
                                ticket, d, name, args, "mcp", lambda: broker.upstream.call_tool_raw(name, args)
                            )
                        except ConnectError as e:
                            text = broker.connect_refused(name, args, str(e))
                            return ok({"content": [{"type": "text", "text": text}], "isError": True})
                        if unsent:  # killed, or its turn ended, since it was allowed
                            return ok({"content": [{"type": "text", "text": unsent}], "isError": True})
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

    def tagged(self, name: str, args) -> object:
        """The arguments a tool call is forwarded with: a `mech_request` carries the launch's session id as Connect's
        `session_id` (which Connect puts on its timing lines), whatever the agent sent in it; anything else as it
        came."""
        if name == "mech_request" and self.session_id and isinstance(args, dict):
            return {**args, "session_id": self.session_id}
        return args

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

    def ticket(self) -> Ticket:
        """Taken when a call arrives."""
        turn = self.policy.current_turn()
        with self._count_lock:
            return Ticket(self.epoch, self._command, turn)

    def _forward(
        self, ticket: Ticket, d: Decision, name: str, args: dict, surface: Surface, call
    ) -> tuple[str | None, object]:
        """(None, Connect's answer), or (why the call wasn't sent, None)."""
        rule, res = self._send_upstream(ticket, d, name, args, call)
        if rule is None:
            return None, res
        why = KILLED if rule == COMMAND_KILLED else UNANSWERED[rule]
        if d.by != BY_READ_ONLY:
            self.policy.unsent(name, args, surface, why, rule)  # outside the upstream lock: it writes the session log
            self.refused(name, args, why)
        return why, None

    def _send_upstream(self, ticket: Ticket, d: Decision, name: str, args: dict, call) -> tuple[str | None, object]:
        """(None, Connect's answer), or (the rule that kept the call from being sent, None): the kill, and the turn of
        a call the user approved, are checked under the upstream lock, right before the send."""
        epoch, command, turn = ticket
        rid = args.get("request_id") if isinstance(args, dict) else None
        with self._lock:
            if d.by == BY_USER and self.policy.closed(turn):
                return TURN_ENDED, None
            with self._count_lock:
                killed = self.epoch != epoch
                if not killed:
                    self._sending = (name, rid, command)
            if killed:
                return COMMAND_KILLED, None
            res, settled, lost, freed, tx = None, False, False, False, None
            try:
                res = call()
                failed = isinstance(res, dict) and res.get("isError")
                if name in VALUE_TOOLS and not failed:
                    settled, tx = True, tx_hash_of(res)
                elif name in VALUE_TOOLS:  # Connect's own answer may say that it was sent, or paid
                    text = result_text(res)
                    unknown, reverted = send_unknown(text), reverted_tx(name, text)
                    settled = reverted is not None
                    tx = hash_in(text) if unknown else reverted
                    lost = not settled and (unknown or unworded(name, text) or mech_paid(name, text))
                    freed = mech_deposited(name, args, text) or send_failed(name, text)  # a repeat is a new send
            except BaseException as e:
                lost = name in VALUE_TOOLS and not ran_nothing(e)  # it may have run: its outcome is unknown
                tx = hash_in(str(e)) if lost else None
                freed = isinstance(e, ConnectError) and not e.unsent and send_failed(name, str(e))
                raise
            finally:
                if settled or lost:
                    self.policy.sent(name, args)
                self._after_send()  # a test's hook: between the answer and the bookkeeping below
                with self._count_lock:  # one step: the call is never in neither place for a kill to miss
                    self._sending = None
                    went_out = settled or lost or freed  # recorded even if the kill came during the send
                    self.value_sends += went_out
                    if went_out and self._command == command:
                        self._sent.append(Sent(name, rid, tx, settled))
            return None, res

    def _after_send(self) -> None:
        """Nothing; tests replace it to land a kill between Connect's answer and the bookkeeping."""

    def command_started(self) -> None:
        """A new shell command: the value calls sent for the one before it are no longer the running command's."""
        with self._count_lock:
            self._command += 1
            self._sent = []

    def command_killed(self) -> str:
        """Refuse the killed command's calls not yet sent. Returns a note for the agent naming the value calls it
        already sent and the call being sent at the kill (its result is lost with the command), or "" if none."""
        with self._count_lock:
            self.epoch += 1
            sending, sent, self._sent = self._sending, self._sent, []
            if sending is not None and sending[2] != self._command:  # an earlier command's (backgrounded) call
                sending = None

        def listed(calls) -> str:
            return "; ".join(
                c.tool
                + (f" (request_id {c.request_id}" if c.request_id is not None else " (no request_id")
                + (f", tx {c.tx})" if c.tx else ")")
                for c in calls
            )

        notes = []
        if settled := [c for c in sent if c.settled]:
            notes.append(
                "broker: the killed command had already sent these calls to Connect, which answered them: "
                f"{listed(settled)}. Check their outcomes before doing any of them again"
            )
        if lost := [c for c in sent if not c.settled]:
            notes.append(
                "broker: the killed command sent these calls to Connect, but their outcome is unknown (no answer, an "
                "internal, server or RPC error, or Connect said that the transaction, or a payment, deposit or token "
                f"approval for the mech, went out or may have), so they may have moved funds: {listed(lost)}. Check "
                "their outcomes before doing any of them again"
            )
        if sending is not None:
            name, rid, _ = sending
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
        """Seconds the broker has held calls so far (any request in flight: an approval, an upstream send, a read).
        The shell adds the time held during a command to its deadline."""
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
