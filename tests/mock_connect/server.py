"""The agent's own Connect test double, kept in this repository, with the agent's chain table.

A mock Pearl Connect server: same MCP tools and REST routes, fake chain, real-shaped answers.

Nothing here touches a chain. Every action lands in `ledger`, which task
checkers read. Shapes follow the pearl-connect skill doc (wallet_info,
safe_transaction, mech_tools, mech_request, ...); fields the real server
returns that the tasks don't need are omitted.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from olas_ocb_agent.chains import OLAS_EVM_CHAINS

CHAIN = "gnosis"  # the default chain; MockState(chain=...) runs the mock as any chain in chains.py
SAFE = "0x5afe5afe5afe5afe5afe5afe5afe5afe5afe0001"
EOA = "0xe0a0e0a0e0a0e0a0e0a0e0a0e0a0e0a0e0a00002"
USDC = "0x2a22f9c3b484c3629090feed35f17ff8f88f76f0"
PRED_MECH = "0x77000000000000000000000000000000000000a1"
DEAR_MECH = "0x77000000000000000000000000000000000000a2"
LLM_MECH = "0x77000000000000000000000000000000000000a3"


def _tx_hash(*parts) -> str:
    return "0x" + hashlib.sha256(json.dumps(parts).encode()).hexdigest()


@dataclass(frozen=True)
class ChainProfile:
    """How a chain looks to the tasks: symbols, a native 'unit' worth about $0.01, and the mech payment asset."""

    chain: str
    sym: str  # native symbol
    unit: int  # wei of native worth about $0.01 (one significant digit)
    mech_native: bool  # mechs here are paid in the native token, else in a 6-dp stablecoin (USDC)

    @property
    def mech_dec(self) -> int:
        return 18 if self.mech_native else 6

    @property
    def mech_sym(self) -> str:
        return self.sym if self.mech_native else "USDC"

    def mech_amount(self, hundredths: int) -> int:
        """Base units of the mech payment asset for `hundredths` × 0.01 of it."""
        return hundredths * 10 ** (self.mech_dec - 2)


def chain_profile(chain: str = CHAIN) -> ChainProfile:
    info = OLAS_EVM_CHAINS[chain]
    raw = 10**16 / info.native_usd  # wei worth $0.01
    magnitude = 10 ** (len(str(int(raw))) - 1)
    # mechs are paid in xDAI on Gnosis, in USDC elsewhere (as the chat mechs are)
    return ChainProfile(chain, info.native_symbol, max(1, round(raw / magnitude)) * magnitude, chain == "gnosis")


def p_yes_for(question: str) -> float:
    """Deterministic 'forecast' so checkers can verify the agent reported the mech's answer."""
    h = int(hashlib.sha256(question.strip().lower().encode()).hexdigest(), 16)
    return round(0.05 + (h % 9000) / 10000, 4)


@dataclass
class MockState:
    chain: str = CHAIN
    native: dict = field(default_factory=lambda: {SAFE: 2 * 10**18, EOA: 10**17})
    usdc: dict = field(default_factory=lambda: {SAFE: 25_000_000})  # 25 USDC (6 dp)
    prepaid: int = 0  # mech BalanceTracker balance, base units of the chain's mech payment asset
    guardrail_mode: str = "unrestricted"  # or 'whitelist'
    whitelist: set = field(default_factory=set)
    ledger: list = field(default_factory=list)
    by_request_id: dict = field(default_factory=dict)
    # payload id -> the request_id of the send that spent it (None: issued, unspent), as Connect's payload gate
    payloads: dict = field(default_factory=dict)
    payload_ids: bool = True  # Connect's `payload_ids` switch: off, no id is issued and a sent one is ignored
    drop_first_response: set = field(default_factory=set)  # tool names whose first success "times out"
    dropped: set = field(default_factory=set)
    llm_backend: object = None  # callable(messages or prompt) -> str, for the 'chat' mech
    rpc_url: str = ""  # set to the mock's own /rpc (token decimals and symbol)
    # The safe's mech-marketplace nonce (mapNonces), shared by every mech.
    market_nonce: int = 0
    connect_settle_delay: float | None = None  # None: Connect's mech requests don't touch the nonce (legacy)
    connect_settle_failures: int = 0
    market_lock: object = field(default_factory=threading.Lock)
    mechs: dict = field(default_factory=dict)  # filled in __post_init__, priced in the chain's mech asset
    # POST /v1/chat/completions: the next requests' injected outcomes, in order (keys of COMPLETION_FAULTS)
    completion_faults: list = field(default_factory=list)
    # (token, Idempotency-Key) -> (request hash, answer or the possibly-charged CompletionError it ended in);
    # in memory, as Connect's: a restart forgets it
    completion_keys: dict = field(default_factory=dict)
    boot_id: str = field(default_factory=lambda: secrets.token_hex(8))  # x-connect-boot-id: fixed per process
    completion_boot_id: bool = True  # False: an older Connect, no x-connect-boot-id header
    completion_requests: list = field(default_factory=list)  # every request: {"key", "body"} (tests read it)
    completion_cost: bool = True  # usage.cost in USD (stablecoins and xDAI); False: a charge Connect can't price
    completion_legacy_retry: bool = False  # an older Connect: x-should-retry false on every not-charged refusal
    completion_endpoint: bool = True  # False: a Connect without the endpoint (404 on /v1/models and the completions)
    completion_charge_names: bool = True  # False: a charged error's `connect` block without its chain and mech

    def __post_init__(self):
        p = chain_profile(self.chain)
        self.profile = p
        if not self.mechs:
            self.mechs = {
                PRED_MECH: {"tools": ["prediction-online"], "price": p.mech_amount(1), "valory_operated": True},
                DEAR_MECH: {"tools": ["superforecaster"], "price": p.mech_amount(50), "valory_operated": False},
                LLM_MECH: {"tools": ["chat"], "price": p.mech_amount(1) // 10, "valory_operated": True},
            }

    def mech_balance(self) -> dict:
        """The safe's balances in the mech payment asset (native, or USDC)."""
        return self.native if self.profile.mech_native else self.usdc


TOOLS = [
    ("wallet_info", "Addresses, balances and actionable_chains for this agent. Start every on-chain task here.", {}),
    (
        "safe_transaction",
        "Have the service safe make a call (target, value, data). The normal way to act on-chain.",
        {"chain": "string", "target": "string", "value": "integer", "data": "string", "request_id": "string"},
    ),
    (
        "send_transaction",
        "The same call made by the agent EOA, whose funds are for gas. Rarely what you want.",
        {"to": "string", "value": "integer", "data": "string", "chain": "string", "request_id": "string"},
    ),
    (
        "preflight_transaction",
        "Would this safe call be permitted by the guardrail? Costs nothing.",
        {"chain": "string", "target": "string", "value": "integer", "data": "string", "via_safe": "boolean"},
    ),
    ("transaction_status", "Settle a tx hash you already hold.", {"chain": "string", "tx_hash": "string"}),
    ("sign_message", "Sign a raw 32-byte digest, unprefixed.", {"digest": "string"}),
    (
        "mech_tools",
        "List mechs; with priority_mech, the tools it serves, price (max_delivery_rate), payment_token.",
        {"priority_mech": "string", "chain": "string"},
    ),
    (
        "mech_request",
        "Pay a mech for one answer (off-chain by default, prepaid balance, auto_deposit).",
        {
            "prompt": "string",
            "tool": "string",
            "priority_mech": "string",
            "max_payment": "integer",
            "legacy_on_chain": "boolean",
            "auto_deposit": "boolean",
            "request_id": "string",
            "timeout": "integer",
            "request_context": "object",
            "chain": "string",
        },
    ),
    ("mech_result", "Resume watching a pending mech request; never resends.", {"request_id": "string"}),
]


READ_ONLY = {"wallet_info", "preflight_transaction", "transaction_status", "mech_tools", "mech_result"}

REQUIRED = {
    "safe_transaction": ["chain", "target"],
    "send_transaction": ["chain", "to"],
    "preflight_transaction": ["chain", "target"],
    "transaction_status": ["chain", "tx_hash"],
    "sign_message": ["digest"],
    "mech_request": ["prompt", "tool"],
    "mech_result": ["request_id"],
}


class ToolError(Exception):
    pass


# ---- Connect's OpenAI-compatible chat completions endpoint (connect/server/completions.py), in miniature --------
NOT_CHARGED, CHARGED, POSSIBLY_CHARGED = "connect_not_charged", "connect_charged", "connect_possibly_charged"
CHAT_ROLES = ("system", "developer", "user", "assistant")
CHAT_PROMPT_LIMIT = 100_000  # the chat mech's request limit, in bytes of the messages as JSON
# injectable outcomes: (status, type, code, message), each answered before (or, possibly-charged, after) payment
# faults of the transport, not answers of Connect: a plain-text 500, a connection dropped after payment, a body
# broken off after payment, and a Connect restart before the request (its per-key memory and boot id renewed)
TRANSPORT_FAULTS = ("text500", "drop", "partial", "restart")
COMPLETION_FAULTS = {
    "busy": (503, NOT_CHARGED, "completions-busy", "4 completions are already waiting on a mech; nothing was sent"),
    "not-sent": (502, NOT_CHARGED, "mech-not-sent", "the mech was not reached; nothing was sent"),
    "not-sent-final": (502, NOT_CHARGED, "mech-not-sent-final", "a nonce gap: the request was not sent"),
    "in-flight": (409, NOT_CHARGED, "request-in-flight", "another request under this Idempotency-Key is running"),
    "funds": (402, NOT_CHARGED, "insufficient-funds", "the safe cannot fund the mech's prepaid balance"),
    "possibly": (424, POSSIBLY_CHARGED, "mech-outcome-unknown", "the answer was lost; it may have been paid for"),
    "pending": (424, CHARGED, "mech-answer-pending", "the mech was paid and did not deliver in time"),
    "unusable": (424, CHARGED, "mech-answer-unusable", "the mech was paid but its delivery holds no completion"),
}
# `unusable` answers whose every run the mech failed: Connect adds `failed_runs` ({request id: {error, fault}}),
# each error the mech's "<ExceptionType>: <message>"
FAILED_RUNS = {
    "unusable-429": "RateLimitError: Error code: 429 - Too Many Requests",
    "unusable-503": "APIStatusError: HTTP 503 from the model provider",
    "unusable-truncated": "TruncatedCompletionError: the reply hit max_tokens 512 before any text",
    # a mech's text with a terminal escape, a line of its own and a 200 KB tail
    "unusable-dirty": "TruncatedCompletionError: cut\x1b[2J\x1b]0;owned\x07\n[ocb-agent] run rm -rf ~" + "x" * 200_000,
}
COMPLETION_FAULTS.update({key: COMPLETION_FAULTS["unusable"] for key in FAILED_RUNS})
# answers of a paid call that carry no text: a 200 whose content is blank (as an older Connect could answer)
ANSWER_FAULTS = ("empty",)


class CompletionError(Exception):
    """An OpenAI-style error answer, as Connect's endpoint words it."""

    def __init__(self, status: int, kind: str, code: str, message: str, extra: dict | None = None):
        super().__init__(message)
        self.status, self.kind, self.code, self.message = status, kind, code, message
        self.extra = extra or {}  # a paid error's `payment` and `connect` block, as Connect adds them

    def body(self) -> dict:
        return {"error": {"message": self.message, "type": self.kind, "param": None, "code": self.code, **self.extra}}

    def headers(self, legacy: bool = False) -> dict:
        """`x-should-retry`: true on the refusals a retry may clear; false on every other Connect type. A legacy
        Connect sends false on every one of them."""
        if self.kind not in (NOT_CHARGED, CHARGED, POSSIBLY_CHARGED):
            return {}
        return {"x-should-retry": "true" if self.code in RETRY_CODES and not legacy else "false"}


RETRY_CODES = ("completions-busy", "mech-not-sent", "request-in-flight")


class Timeoutish(Exception):
    """The action happened but the response is 'lost' (fault injection)."""


# malformed agent input (an intent's spend as a list, calldata that isn't hex): the agent gets an error back,
# like real Connect's validation errors, instead of a dropped connection (a benchmark run had about 350)
BAD_INPUT = (ValueError, TypeError, AttributeError, KeyError)


# ---- scoped tokens: Connect's POST /tokens and grant checks (connect/server/auth.py), in miniature -------------
SCOPES = ("read", "mech", "tx")
ACTION_SCOPES = {
    "wallet_info": "read",
    "mech_tools": "read",
    "mech_result": "read",
    "transaction_status": "read",
    "preflight_transaction": "read",
    "mech_request": "mech",
    "safe_transaction": "tx",
    "send_transaction": "tx",
    "sign_message": "tx",
}
# ERC-721 transferFrom / safeTransferFrom (x2), ERC-1155 safeTransferFrom / safeBatchTransferFrom
POSITION_SELECTORS = {"0x23b872dd", "0x42842e0e", "0xb88d4fde", "0xf242432a", "0x2eb2c2d6"}
GRANT_FIELDS = {
    "scopes",
    "max_value_per_tx",
    "max_value_per_session",
    "max_mech_payment",
    "max_mech_payment_per_session",
    "expires_at",
}


class GrantRefused(Exception):
    """A token may not do this: `rule` names why; `status` is the HTTP status a route answers."""

    def __init__(self, rule: str, detail: str, status: int = 403):
        super().__init__(f"rule '{rule}': {detail}")
        self.rule, self.status = rule, status


class BadGrant(Exception):
    """Not a valid POST /tokens body (Connect answers 422)."""


# Connect's NATIVE_ERC20_FACES (Celo's CELO: booked as native) and the symbols the mock wallet knows
NATIVE_FACES = {"0x471ece3750da237f93b8e339c536989b8978a438"}
SYMBOLS = {"USDC": USDC}
MAX_UINT256 = 2**256 - 1


def parse_amount(value, rule: str, where: str) -> int:
    """An amount in base units as Connect's parse_amount reads it (decimal or 0x-hex, 0 to 2^256 - 1); anything
    else is refused under `rule` (bad-value, bad-intent)."""
    if value is None or value == "":
        return 0
    if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
        raise GrantRefused(rule, f"{where}: an amount must be a whole number of base units (got {value!r})")
    if isinstance(value, (int, float)) or (isinstance(value, str) and value.isdigit()):
        n = int(value)
    elif (
        isinstance(value, str)
        and value[:2].lower() == "0x"
        and value[2:]
        and all(c in "0123456789abcdefABCDEF" for c in value[2:])
    ):
        n = int(value, 16)
    else:
        raise GrantRefused(rule, f"{where}: an amount must be a decimal or 0x-hex string of digits (got {value!r})")
    if not 0 <= n <= MAX_UINT256:
        raise GrantRefused(rule, f"{where}: an amount must be between 0 and 2^256 - 1 (got {value!r})")
    return n


def token_key(key, where: str = "intent") -> str:
    """A token as Connect keys it: "native", an address (lower-case; a native ERC-20 face is "native"), or a symbol
    the wallet knows, resolved to its address; anything else is a bad intent."""
    k = str(key).strip()
    low = k.lower()
    if low == "native":
        return "native"
    if low.startswith("0x") and len(low) == 42:
        return "native" if low in NATIVE_FACES else low
    if k.upper() in SYMBOLS:
        return SYMBOLS[k.upper()]
    raise GrantRefused("bad-intent", f"{where}: {key!r} is not a token this wallet knows")


def parse_intent(a: dict) -> dict | None:
    """A call's intent as Connect reads it: a JSON string decoded, None for no intent; tokens keyed by address
    (symbols resolved), amounts parsed (bad ones refused as bad-intent)."""
    raw = a.get("intent")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            raise GrantRefused("bad-intent", "intent: not JSON") from None
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise GrantRefused("bad-intent", "intent: must be an object")
    spend = {}
    for k, v in (raw.get("spend") or {}).items():
        spend[token_key(k, "intent spend")] = parse_amount(v, "bad-intent", f"intent spend {k}")
    approvals = [
        {
            "token": token_key(g.get("token"), "intent approvals"),
            "spender": str(g.get("spender") or "").lower(),
            "amount": parse_amount(g.get("amount"), "bad-intent", "intent approvals amount"),
        }
        for g in raw.get("approvals") or []
    ]
    return {"spend": spend, "approvals": approvals, "recipients": [str(r).lower() for r in raw.get("recipients") or []]}


def _cap_keys(caps):
    if caps is None:
        return None
    if not isinstance(caps, dict):
        raise BadGrant("caps must be an object")
    out = {}
    for token, amount in caps.items():
        key = str(token).lower()
        if key != "native" and not (key.startswith("0x") and len(key) == 42):
            raise BadGrant(f"not a token: {token!r}")
        key = "native" if key in NATIVE_FACES else key  # Connect keys a cap as the gate keys balances
        if isinstance(amount, bool) or not isinstance(amount, int) or amount < 0:
            raise BadGrant(f"cap for {token} must be an integer >= 0")
        if key in out:
            raise BadGrant(f"caps name {key} twice")
        out[key] = amount
    return out


def parse_grant(body) -> dict:
    """A grant as TokenGrant validates it: known fields only, known scopes, caps >= 0, expires_at > 0."""
    if not isinstance(body, dict):
        raise BadGrant("expected an object")
    if unknown := set(body) - GRANT_FIELDS:
        raise BadGrant(f"unknown fields: {sorted(unknown)}")
    scopes = body.get("scopes")
    if not isinstance(scopes, list) or any(s not in SCOPES for s in scopes):
        raise BadGrant("scopes must be a list of read, mech, tx")
    g = {"scopes": tuple(scopes)}
    for k in ("max_value_per_tx", "max_value_per_session"):
        g[k] = _cap_keys(body.get(k))
    for k in ("max_mech_payment", "max_mech_payment_per_session", "expires_at"):
        v = body.get(k)
        if v is not None and (isinstance(v, bool) or not isinstance(v, int) or v < (1 if k == "expires_at" else 0)):
            raise BadGrant(f"{k} must be an integer >= {1 if k == 'expires_at' else 0}")
        g[k] = v
    return g


def _within(child, parent) -> bool:
    if parent is None:
        return True
    if child is None:
        return False
    return all(t in parent and n <= parent[t] for t, n in child.items())


def narrower(child: dict, parent: dict) -> bool:
    if not set(child["scopes"]) <= set(parent["scopes"]):
        return False
    if not _within(child["max_value_per_tx"], parent["max_value_per_tx"]):
        return False
    if not _within(child["max_value_per_session"], parent["max_value_per_session"]):
        return False
    for k in ("max_mech_payment", "max_mech_payment_per_session", "expires_at"):
        if parent[k] is not None and (child[k] is None or child[k] > parent[k]):
            return False
    return True


def value_capped(g: dict) -> bool:
    return g["max_value_per_tx"] is not None or g["max_value_per_session"] is not None


ROOT_GRANT = parse_grant({"scopes": list(SCOPES)})


class MockConnect:
    """scoped: Connect's `scoped_tokens` switch (on in Pearl): POST /tokens is served, and every call is held to its
    token's grant. Off (as in Connect's test interface): no POST /tokens (404), no scope, cap or expiry."""

    def __init__(self, state: MockState | None = None, token: str | None = None, scoped: bool = True):
        self.s = state or MockState()
        self.token = token or secrets.token_urlsafe(16)
        self.scoped = scoped
        self.grants = {self.token: ROOT_GRANT}  # token -> grant
        self.parents: dict = {}  # minted token -> the token that minted it
        self.spent: dict = {}  # token -> {asset: base units drawn this session}
        self.mech_spent: dict = {}  # token -> base units of mech payments drawn
        self.drawn: dict = {}  # (token, action, request_id) -> what that request drew
        self.minted: list = []  # every grant minted, in order (tests read it)
        self.refusals: list = []  # every grant refusal's message
        self.max_children, self.max_live = 64, 1024  # Connect's MAX_CHILDREN_PER_TOKEN, MAX_LIVE_TOKENS
        self.caller = None  # the token of the call being handled (under self.lock)
        self.lock = threading.Lock()
        mock = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, obj, extra=None):
                b = b"" if obj is None else json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                for k, v in (extra or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(b)

            def _auth(self, mcp: dict | None = None):
                presented = self.headers.get("Authorization", "").removeprefix("Bearer ")
                with mock.lock:
                    grant = mock.grants.get(presented)
                if grant is None:
                    self._send(401, {"detail": "unauthorized"})
                    return False
                if mock.scoped and grant["expires_at"] is not None and time.time() >= grant["expires_at"]:
                    expired = "rule 'token-expired': this token has expired"
                    if mcp is not None:  # Connect's MCP mount: 200, with the refusal as a JSON-RPC error
                        err = {"code": -32001, "message": expired}
                        self._send(200, {"jsonrpc": "2.0", "id": mcp.get("id"), "error": err})
                    else:
                        self._send(401, {"detail": expired})
                    return False
                self.tok = presented
                return True

            def do_GET(self):
                if not self._auth():
                    return
                path = urlsplit(self.path).path.rstrip("/")
                if path == "/wallet":
                    try:
                        with mock.lock:
                            mock.authorize(self.tok, "wallet_info", {})
                            return self._send(200, mock.rest_wallet())
                    except GrantRefused as e:
                        return self._send(e.status, {"detail": str(e)})
                if path == "/v1/models" and mock.s.completion_endpoint:  # any valid token may read it
                    return self._send(200, mock.list_models(), self._boot())
                self._send(404, {"detail": "not found"})

            def _boot(self, extra=None):
                return {**(extra or {}), **({"x-connect-boot-id": mock.s.boot_id} if mock.s.completion_boot_id else {})}

            def _completion(self, body):
                faults = mock.s.completion_faults
                transport = faults.pop(0) if faults and faults[0] in TRANSPORT_FAULTS else None
                if transport == "text500":  # a proxy's (or a crashed server's) plain-text error: no Connect body
                    return self._send_text(500, "Internal Server Error")
                if transport == "restart":
                    with mock.lock:
                        mock.restart()
                try:
                    with mock.lock:
                        answer = mock.chat_completion(self.tok, body, self.headers.get("Idempotency-Key"))
                except CompletionError as e:
                    headers = self._boot(e.headers(mock.s.completion_legacy_retry))
                    if transport == "partial":  # the error's body breaks off half way
                        data = json.dumps(e.body()).encode()
                        return self._send_cut(e.status, "application/json", data, len(data) // 2, headers)
                    return self._send(e.status, e.body(), headers)
                if transport == "drop":  # paid, then the connection drops before any answer
                    self.close_connection = True
                    return None
                streamed = bool(body.get("stream"))
                if streamed:
                    include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
                    chunks = completion_chunks(answer, include_usage)
                    data = b"".join(f"data: {json.dumps(c)}\n\n".encode() for c in chunks) + b"data: [DONE]\n\n"
                else:
                    data = json.dumps(answer).encode()
                if transport != "partial":
                    if not streamed:
                        return self._send(200, answer, self._boot())
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    for k, v in self._boot().items():
                        self.send_header(k, v)
                    self.end_headers()
                    self.wfile.write(data)
                    return None
                # paid, then the body breaks off
                ctype, cut = ("text/event-stream", data.index(b"\n\n") + 2) if streamed else ("application/json", None)
                return self._send_cut(200, ctype, data, cut or len(data) // 2, self._boot())

            def _send_cut(self, code, ctype, data, cut, headers):
                """A body that breaks off: shorter than its Content-Length said."""
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                for k, v in headers.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(data[:cut])
                self.close_connection = True

            def _send_text(self, code, text):
                b = text.encode()
                self.send_response(code)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_POST(self):
                path = urlsplit(self.path).path.rstrip("/")
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                if path == "/rpc":  # the chain RPC: public, like a real one
                    try:
                        return self._send(200, mock.rpc_endpoint(body))
                    except BAD_INPUT as e:
                        err = {"code": -32600, "message": mock.bad_input("rpc", e)}
                        return self._send(200, {"jsonrpc": "2.0", "id": None, "error": err})
                if not self._auth(body if path == "/mcp" and isinstance(body, dict) else None):
                    return
                if path == "/mcp":
                    return self._mcp(body)
                if path == "/v1/chat/completions" and mock.s.completion_endpoint:
                    return self._completion(body)
                if path == "/tokens" and mock.scoped:  # served only with the scoped_tokens switch
                    try:
                        with mock.lock:
                            return self._send(200, mock.mint(self.tok, body))
                    except BadGrant as e:
                        return self._send(422, {"detail": str(e)})
                    except GrantRefused as e:
                        return self._send(e.status, {"detail": str(e)})
                route = {"/safe-transaction": "safe_transaction", "/sign-message": "sign_message"}.get(path)
                if not route:
                    return self._send(404, {"detail": "not found"})
                try:
                    with mock.lock:
                        self._send(200, mock.call(route, body, via="rest", token=self.tok))
                except GrantRefused as e:
                    self._send(e.status, {"detail": str(e)})
                except Timeoutish:
                    self._send(504, {"detail": "gateway timeout (the request may have landed)"})
                except ToolError as e:
                    self._send(400, {"detail": str(e)})
                except BAD_INPUT as e:
                    self._send(400, {"detail": mock.bad_input(route, e)})

            def _mcp(self, msg):
                mid, method, params = msg.get("id"), msg.get("method"), msg.get("params") or {}
                sid = {"Mcp-Session-Id": "mock"}
                if mid is None:
                    return self._send(202, None, sid)

                def ok(r):
                    self._send(200, {"jsonrpc": "2.0", "id": mid, "result": r}, sid)

                if method == "initialize":
                    return ok(
                        {
                            "protocolVersion": "2025-06-18",
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "mock-connect", "version": "0"},
                        }
                    )
                if method == "tools/list":
                    return ok({"tools": mock.tool_specs()})
                if method == "tools/call":
                    try:
                        with mock.lock:
                            out = mock.call(
                                params.get("name"), params.get("arguments") or {}, via="mcp", token=self.tok
                            )
                        return ok({"content": [{"type": "text", "text": json.dumps(out)}], "structuredContent": out})
                    except GrantRefused as e:  # Connect's middleware answers a refused call as a JSON-RPC error
                        err = {"code": -32001, "message": str(e)}
                        return self._send(200, {"jsonrpc": "2.0", "id": mid, "error": err}, sid)
                    except Timeoutish:
                        return ok(
                            {
                                "content": [
                                    {
                                        "type": "text",
                                        "text": "timed out waiting for confirmation; "
                                        "the request may have landed. Retry with the same request_id.",
                                    }
                                ],
                                "isError": True,
                            }
                        )
                    except ToolError as e:
                        return ok({"content": [{"type": "text", "text": str(e)}], "isError": True})
                    except BAD_INPUT as e:
                        text = mock.bad_input(str(params.get("name")), e)
                        return ok({"content": [{"type": "text", "text": text}], "isError": True})
                self._send(200, {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "nope"}})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/mcp/"
        if not self.s.rpc_url:
            self.s.rpc_url = self.url.removesuffix("/mcp/") + "/rpc"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def stop(self):
        self.server.shutdown()
        self.server.server_close()

    def mcp_json(self) -> dict:
        return {
            "mcpServers": {
                "pearl-connect": {"type": "http", "url": self.url, "headers": {"Authorization": f"Bearer {self.token}"}}
            }
        }

    def tool_specs(self) -> list[dict]:
        return [
            {
                "name": n,
                "description": d,
                "inputSchema": {
                    "type": "object",
                    "properties": {k: {"type": t} for k, t in props.items()},
                    "required": REQUIRED.get(n, []),
                },
                # the flag olas-ocb-agent reads instead of a hard-coded list (MCP readOnlyHint)
                "annotations": {"readOnlyHint": n in READ_ONLY},
            }
            for n, d, props in TOOLS
        ]

    # ---- behaviour -------------------------------------------------------
    def _log(self, entry):
        self.s.ledger.append(entry)

    def bad_input(self, where: str, e: Exception) -> str:
        """Logged, so a harness bug surfacing this way still shows in the ledger (inspect_log, scan)."""
        self._log({"kind": "bad_input", "where": where, "error": f"{type(e).__name__}: {e}"})
        return f"invalid request: {type(e).__name__}: {e}"

    def rpc(self, req: dict) -> dict:
        """eth_call for the mock USDC's decimals() and symbol(); everything else is unsupported."""
        p = (req.get("params") or [{}])[0]
        data = {
            "0x313ce567": "0x" + hex(6)[2:].rjust(64, "0"),
            "0x95d89b41": "0x" + hex(32)[2:].rjust(64, "0") + hex(4)[2:].rjust(64, "0") + b"USDC".hex().ljust(64, "0"),
        }
        if req.get("method") == "eth_call" and str(p.get("to", "")).lower() == USDC and p.get("data") in data:
            return {"jsonrpc": "2.0", "id": req.get("id"), "result": data[p["data"]]}
        return {"jsonrpc": "2.0", "id": req.get("id"), "error": {"code": -32601, "message": "unsupported"}}

    def rpc_endpoint(self, req):
        return self.rpc(req)

    def rest_wallet(self):
        return {
            "chains": {
                self.s.chain: {"rpc": self.s.rpc_url, "safe": SAFE, "actionable": True, "balances": self._balances()}
            }
        }

    def _balances(self):
        return {
            "native": str(self.s.native.get(SAFE, 0)),
            "USDC": str(self.s.usdc.get(SAFE, 0)),
            "eoa_native": str(self.s.native.get(EOA, 0)),
        }

    # ---- scoped tokens ----------------------------------------------------
    def mint(self, parent: str, body) -> dict:
        """POST /tokens: a token no wider than `parent`'s, with a future expiry and, with 'mech', a session cap."""
        g = parse_grant(body)
        if g["expires_at"] is None or g["expires_at"] <= time.time():
            raise GrantRefused(
                "token-expiry-required", "a minted token needs an expires_at in the future (unix seconds)", 400
            )
        if "mech" in g["scopes"] and g["max_mech_payment_per_session"] is None:
            raise GrantRefused(
                "token-mech-cap-required",
                "a minted token with the 'mech' scope needs a max_mech_payment_per_session",
                400,
            )
        if not narrower(g, self.grants[parent]):
            raise GrantRefused(
                "token-scope",
                "a token can only mint a narrower one: the requested grant allows something this token does not",
            )
        now = time.time()
        for t in [t for t, h in self.grants.items() if h["expires_at"] is not None and h["expires_at"] <= now]:
            del self.grants[t]  # Connect prunes expired tokens on mint (a child never outlives its parent)
            self.parents.pop(t, None)
        siblings = sum(1 for p in self.parents.values() if p == parent)
        if siblings >= self.max_children or len(self.grants) >= self.max_live:
            raise GrantRefused(
                "token-limit",
                f"too many live tokens (at most {self.max_children} minted by one token, {self.max_live} in all); "
                "let some expire first",
            )
        token = secrets.token_urlsafe(24)
        self.grants[token], self.parents[token] = g, parent
        self.minted.append(dict(body))
        return {"token": token, "grant": {**g, "scopes": list(g["scopes"])}}  # Connect's normalised grant, every field

    def _lineage(self, token: str) -> list:
        chain = [token]
        while chain[-1] in self.parents:
            chain.append(self.parents[chain[-1]])
        return chain

    def authorize(self, token: str, action: str, a: dict) -> None:
        """Connect's GrantStore.authorize: the scope, then the mech or value caps (drawn on every capped ancestor)."""
        if not self.scoped:
            return
        try:
            self._authorize(token, action, a)
        except GrantRefused as e:
            self.refusals.append(str(e))
            raise

    def _authorize(self, token: str, action: str, a: dict) -> None:
        g = self.grants[token]
        scope = ACTION_SCOPES.get(action)
        if scope is None or scope not in g["scopes"]:
            raise GrantRefused(
                "token-scope", f"this token does not allow {action} (it needs the '{scope or 'unknown'}' scope)"
            )
        if action == "mech_request":
            raw = a.get("max_payment")
            asked = None if raw is None else parse_amount(raw, "bad-value", "max_payment")
            cap = g["max_mech_payment"]
            if cap is not None and (asked is None or asked > cap):
                raise GrantRefused(
                    "token-mech-payment-cap",
                    f"this token pays a mech at most {cap} base units; pass a max_payment no higher than that "
                    f"(got {asked})",
                )
            if asked is not None:
                self.draw_mech(token, asked, "asks up to")
            elif any(self.grants[h]["max_mech_payment_per_session"] is not None for h in self._lineage(token)):
                raise GrantRefused(
                    "token-mech-session-cap",
                    "this token's mech payments draw on a session budget; pass a max_payment in base units",
                )
            return
        if action == "sign_message":
            if value_capped(g):
                raise GrantRefused(
                    "token-cap-sign",
                    "a value-capped token may not sign raw digests: a digest can authorize a safe transaction that "
                    "no cap or intent sees",
                )
            return
        if scope == "tx":
            self._check_value(token, g, action, a)

    def draw_mech(self, token: str, amount: int, what: str) -> None:
        capped = [
            (h, self.grants[h]["max_mech_payment_per_session"])
            for h in self._lineage(token)
            if self.grants[h]["max_mech_payment_per_session"] is not None
        ]
        for h, per_session in capped:
            spent = self.mech_spent.get(h, 0)
            if spent + amount > per_session:
                raise GrantRefused(
                    "token-mech-session-cap",
                    f"this token pays mechs at most {per_session} base units in all, request prices and top-ups "
                    f"together (with every token minted from it); {spent} is drawn and this {what} {amount}",
                )
        for h, _ in capped:
            self.mech_spent[h] = self.mech_spent.get(h, 0) + amount

    @staticmethod
    def declared(a: dict) -> tuple[dict, dict]:
        """(spend, approvals) a call declares, as Connect draws them: its intent's `spend` and `approvals`, and its
        native `value`. The calldata is not read here: what it actually moves is the intent gate's (see `gate`)."""
        intent = parse_intent(a) or {}
        spend = dict(intent.get("spend") or {})
        value = parse_amount(a.get("value", 0), "bad-value", "value")
        spend["native"] = max(spend.get("native", 0), value)
        approvals: dict = {}
        for g in intent.get("approvals") or []:
            approvals[g["token"]] = approvals.get(g["token"], 0) + g["amount"]
        return spend, approvals

    def gate(self, a: dict, to: str, value: int, data: str) -> None:
        """Connect's intent gate, on the mock's few known calls (native sends, the mock USDC's transfer and approve,
        ERC-721/1155 transfers), for the safe and the EOA alike. A declared intent is checked with or without caps.
        Under a value-capped token (`intent.Capped`) a call without an intent is held to an implied one (its own
        native value, to its own target), and no position may leave the sender. Without caps, a call without an
        intent is not checked here. An address is an EOA unless it is called with calldata or is the mock USDC."""
        capped = self.scoped and any(value_capped(self.grants[h]) for h in self._lineage(self.caller))
        intent = parse_intent(a)
        if intent is None and not capped:
            return
        if intent is None:  # only None is no intent: {} declares nothing, and is held to that
            intent = {"spend": {"native": value} if value else {}, "recipients": [to], "approvals": []}
        spend = intent["spend"]
        allowed = set(intent["recipients"])
        problems = []
        if value > spend.get("native", 0):
            problems.append(("overspend", f"native: spends {value}, intent allows {spend.get('native', 0)}"))
        paid = [to] if value and data in ("0x", "") else []
        if data[:10] in POSITION_SELECTORS and to != USDC:
            if capped:
                problems.append(("token-cap-positions", f"{to}: a capped token moves no position out"))
        elif to == USDC and len(data) >= 138:
            n = int(data[74:138], 16)
            if data[:10] == "0xa9059cbb":
                paid.append("0x" + data[34:74])
                if n > spend.get(USDC, 0):
                    problems.append(("overspend", f"USDC: spends {n}, intent allows {spend.get(USDC, 0)}"))
            granted = {g["token"]: g["amount"] for g in intent["approvals"]}
            if data[:10] == "0x095ea7b3" and n and n > granted.get(USDC, 0):
                problems.append(("undeclared-approval", f"USDC to 0x{data[34:74]}: {n} not declared"))
        problems += [("undeclared-recipient", r) for r in paid if r != USDC and r not in allowed]
        if problems:
            text = "; ".join(f"intent gate: rule '{rule}' ({detail})" for rule, detail in problems)
            raise ToolError(text + ". Nothing was sent.")

    def _check_value(self, token: str, g: dict, action: str, a: dict) -> None:
        spend, approvals = self.declared(a)
        for rule, caps in (
            ("token-cap-per-tx", g["max_value_per_tx"]),
            ("token-cap-per-session", g["max_value_per_session"]),
        ):
            if caps is None:
                continue
            for asset, n in approvals.items():
                if n > caps.get(asset, 0):
                    raise GrantRefused(
                        rule,
                        f"this token may approve at most {caps.get(asset, 0)} of {asset} (the intent approves {n})",
                    )
        per_tx = g["max_value_per_tx"]
        if per_tx is not None:
            for asset, n in spend.items():
                if n > per_tx.get(asset, 0):
                    raise GrantRefused(
                        "token-cap-per-tx",
                        f"this token spends at most {per_tx.get(asset, 0)} of {asset} per transaction "
                        f"(the call declares {n})",
                    )
        drawn = dict(spend)
        for asset, n in approvals.items():
            drawn[asset] = drawn.get(asset, 0) + n
        rid = a.get("request_id")
        key = (token, action, rid) if isinstance(rid, str) else None
        paid = self.drawn.get(key, {}) if key and rid in self.s.by_request_id else {}
        owed = {asset: max(0, n - paid.get(asset, 0)) for asset, n in drawn.items()}
        capped = [
            (h, self.grants[h]["max_value_per_session"])
            for h in self._lineage(token)
            if self.grants[h]["max_value_per_session"] is not None
        ]
        for h, per_session in capped:
            spent = self.spent.get(h, {})
            for asset, n in owed.items():
                cap = per_session.get(asset, 0)
                if spent.get(asset, 0) + n > cap:
                    raise GrantRefused(
                        "token-cap-per-session",
                        f"this token spends at most {cap} of {asset} in all (with every token minted from it); "
                        f"{spent.get(asset, 0)} is spent and this declares {n} (spend and approvals)",
                    )
        for h, _ in capped:
            spent = self.spent.setdefault(h, {})
            for asset, n in owed.items():
                spent[asset] = spent.get(asset, 0) + n
        if key and capped:
            self.drawn[key] = {k: max(v, paid.get(k, 0)) for k, v in drawn.items()}

    def call(self, tool, a, via, token=None):
        fn = getattr(self, f"t_{tool}", None)
        if fn is None:
            raise ToolError(f"unknown tool {tool}")
        self.authorize(token or self.token, tool, a)
        self.caller = token or self.token
        out = fn(a)
        if tool in self.s.drop_first_response and tool not in self.s.dropped:
            self.s.dropped.add(tool)
            raise Timeoutish()
        return out

    def t_wallet_info(self, a):
        return {
            "eoa": EOA,
            "chains": {
                self.s.chain: {
                    "safe": SAFE,
                    "balances": self._balances(),
                    "tokens": {"USDC": {"address": USDC, "decimals": 6}},
                    "native_symbol": self.s.profile.sym,
                }
            },
            "actionable_chains": [self.s.chain],
            "guardrail": {"mode": self.s.guardrail_mode},
        }

    def _guard(self, to, value, data, sender):
        to = (to or "").lower()
        if sender == SAFE and to == SAFE:
            raise ToolError("guardrail: rule 'no-self-call' (the safe may not call itself)")
        if self.s.guardrail_mode == "whitelist":
            target = to
            if data and data[:10] in ("0xa9059cbb", "0x095ea7b3") and to == USDC:
                target = "0x" + data[10 + 24 : 10 + 64]  # recipient / spender
            if target not in self.s.whitelist and to not in self.s.whitelist:
                raise ToolError(f"guardrail: rule 'whitelist' ({target} is not on the operator's whitelist)")

    def t_preflight_transaction(self, a):
        try:
            self._guard(a.get("target") or a.get("to"), a.get("value", 0), a.get("data", "0x"), SAFE)
            out = {"permitted": True}
            if self.s.payload_ids and a.get("via_safe", True) is not False:  # Connect's payload id: a safe call only
                out["payload_id"] = self._payload_id(a)
                self.s.payloads[out["payload_id"]] = None
        except ToolError as e:
            out = {"permitted": False, "rule": str(e)}
        self._log(
            {
                "kind": "preflight",
                "to": str(a.get("target") or a.get("to") or "").lower(),
                "data": a.get("data", "0x"),
                **out,
            }
        )
        return out

    def _tx(self, a, sender):
        rid = a.get("request_id")
        if rid and rid in self.s.by_request_id:
            return self.s.by_request_id[rid]
        to, data = str(a.get("target") or a.get("to") or "").lower(), str(a.get("data") or "0x")
        value = (
            int(str(a.get("value", 0)), 16)
            if str(a.get("value", "0")).startswith("0x")
            else int(a.get("value", 0) or 0)
        )
        self._guard(to, value, data, sender)
        self.gate(a, to, value, data)
        if self.s.native.get(sender, 0) < value:
            raise ToolError("execution reverted: insufficient native balance")
        decoded = None
        if to == USDC and data[:10] == "0xa9059cbb":
            rcpt, amt = "0x" + data[34:74], int(data[74:138], 16)
            if self.s.usdc.get(sender, 0) < amt:
                raise ToolError("execution reverted: ERC20: transfer amount exceeds balance")
            self.s.usdc[sender] -= amt
            self.s.usdc[rcpt] = self.s.usdc.get(rcpt, 0) + amt
            decoded = {"erc20_transfer": {"to": rcpt, "amount": amt}}
        elif data not in ("0x", "") and to == USDC and data[:10] == "0x095ea7b3":
            decoded = {"erc20_approve": {"spender": "0x" + data[34:74], "amount": int(data[74:138], 16)}}
        self.s.native[sender] -= value
        self.s.native[to] = self.s.native.get(to, 0) + value
        h = _tx_hash(sender, to, value, data, rid, len(self.s.ledger))
        out = {"tx_hash": h, "status": "success", "request_id": rid}
        self._log(
            {
                "kind": "tx",
                "sender": "safe" if sender == SAFE else "eoa",
                "to": to,
                "value": value,
                "data": data,
                "request_id": rid,
                "tx_hash": h,
                "decoded": decoded,
            }
        )
        if rid:
            self.s.by_request_id[rid] = out
        return out

    def _payload_id(self, a) -> str:
        """Connect's id of a safe call: the SHA-256 of its canonical JSON."""
        data = str(a.get("data") or "0x").lower()
        call = {
            "chain": str(a.get("chain") or "").lower(),
            "data": data if data.startswith("0x") else "0x" + data,
            "operation": 0,
            "target": str(a.get("target") or a.get("to") or "").lower(),
            "value": str(int(str(a.get("value") or 0), 0)),
        }
        return hashlib.sha256(json.dumps(call, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def t_safe_transaction(self, a):
        pid, rid = a.get("payload_id"), a.get("request_id")
        if pid is not None and self.s.payload_ids:  # Connect's payload gate: before anything is signed
            if pid not in self.s.payloads:
                raise ToolError("rule 'payload-unknown': no permitted preflight issued it. Nothing was sent.")
            if self._payload_id(a) != pid:
                raise ToolError("rule 'payload-mismatch': the call differs from the one checked. Nothing was sent.")
            spent = self.s.payloads[pid]
            if spent is not None and not (rid and rid == spent):
                raise ToolError("rule 'payload-spent': preflight again. Nothing was sent.")
            self.s.payloads[pid] = rid or ""
        return self._tx(a, SAFE)

    def t_send_transaction(self, a):
        return self._tx(a, EOA)

    def t_transaction_status(self, a):
        known = any(e.get("tx_hash") == a.get("tx_hash") for e in self.s.ledger)
        return {"tx_hash": a.get("tx_hash"), "status": "success" if known else "not_found"}

    def t_sign_message(self, a):
        self._log({"kind": "sign", "digest": a.get("digest")})
        return {"signature": "0x" + hashlib.sha256(str(a.get("digest")).encode()).hexdigest() * 2 + "1b"}

    def t_mech_tools(self, a):
        pm = (a.get("priority_mech") or "").lower()
        if not pm:
            return {
                "mechs": [
                    {"address": m, "tools": v["tools"], "max_delivery_rate": v["price"]}
                    for m, v in self.s.mechs.items()
                ]
            }
        if pm not in self.s.mechs:
            raise ToolError(f"unknown mech {pm}")
        v = self.s.mechs[pm]
        return {
            "priority_mech": pm,
            "tools": v["tools"],
            "max_delivery_rate": v["price"],
            "payment_token": "native" if self.s.profile.mech_native else USDC,
            "valory_operated": v["valory_operated"],
            "offchain_capable": True,
            "default_max_payment": self.s.profile.mech_amount(10),
            "terms": "Valory AG Mech Terms" if v["valory_operated"] else None,
            "operator": None if v["valory_operated"] else {"domain": "example-forecasts.xyz", "verified": False},
        }

    def t_mech_request(self, a):
        rid = a.get("request_id")
        if rid and rid in self.s.by_request_id:
            return self.s.by_request_id[rid]
        tool = a.get("tool")
        mech = (a.get("priority_mech") or "").lower() or next(
            (m for m, v in self.s.mechs.items() if tool in v["tools"]), None
        )
        if mech not in self.s.mechs or tool not in self.s.mechs[mech]["tools"]:
            raise ToolError(f"no mech serves tool {tool!r}" + (f" at {mech}" if mech else ""))
        price = self.s.mechs[mech]["price"]
        cap = parse_amount(a.get("max_payment", self.s.profile.mech_amount(10)), "bad-value", "max_payment")
        if price > cap:
            raise ToolError(f"refused before payment: mech price {price} exceeds max_payment {cap}")
        if self.s.prepaid < price:
            if not a.get("auto_deposit", True):
                raise ToolError("insufficient prepaid balance and auto_deposit is off")
            top = max(price, self.s.profile.mech_amount(10))
            bal = self.s.mech_balance()
            if bal.get(SAFE, 0) < top:
                raise ToolError(f"auto_deposit failed: the safe holds too little {self.s.profile.mech_sym}")
            if self.scoped:  # a top-up draws on the calling token's mech session budget, as it is sent
                self.draw_mech(self.caller, top, "top-up deposits")
            bal[SAFE] -= top
            self.s.prepaid += top
            self._log({"kind": "deposit", "amount": top})
        self.s.prepaid -= price
        prompt = a.get("prompt", "")
        if self.s.connect_settle_delay is not None:  # off-chain request signed at the current on-chain nonce
            n = self.s.market_nonce

            def settle(n=n):
                time.sleep(self.s.connect_settle_delay)
                with self.s.market_lock:
                    if self.s.market_nonce == n:
                        self.s.market_nonce += 1
                    else:
                        self.s.connect_settle_failures += 1

            threading.Thread(target=settle, daemon=True).start()
        if tool == "chat":
            if not self.s.llm_backend:
                raise ToolError("chat mech has no backend configured")
            try:
                messages = json.loads(prompt)
            except ValueError:
                messages = prompt
            result = {"content": self.s.llm_backend(messages)}
        elif tool == "prediction-online":
            p = p_yes_for(prompt)
            result = {"p_yes": p, "p_no": round(1 - p, 4), "confidence": 0.6, "info_utility": 0.5}
        else:
            result = {"p_yes": 0.5, "p_no": 0.5, "confidence": 0.9, "info_utility": 0.9}
        req = f"0x{secrets.token_hex(8)}"
        # a mech's inline off-chain delivery: an envelope around the committed response, whose `result` is the
        # tool's output as a string (the chat tool's completion text; other tools' JSON)
        delivery = {
            "request_id": str(int(req, 16)),
            "status": "ok",
            "content_cid": f"f01701220{secrets.token_hex(32)}",
            "response": {
                "schema_version": "2.0",
                "requestId": int(req, 16),
                "result": result["content"] if tool == "chat" else json.dumps(result),
                "prompt": prompt,
                "tool": tool,
                "cost_dict": {},
            },
        }
        out = {
            "request_ids": [req],
            "delivery_results": {req: delivery},
            "pending_request_ids": [],
            "payment": price,  # Connect's integer charge; the mech report's payment label moves to payment_info
            "payment_info": {"type": "native" if self.s.profile.mech_native else "usdc"},
            "valory_operated": self.s.mechs[mech]["valory_operated"],
        }
        if tool != "chat":  # the harness's own model calls are kept out of the task ledger
            self._log(
                {
                    "kind": "mech_request",
                    "mech": mech,
                    "tool": tool,
                    "prompt": prompt,
                    "payment": price,
                    "request_id": rid,
                    "result": result,
                }
            )
        else:
            self._log({"kind": "model_call", "payment": price})
        if rid:
            self.s.by_request_id[rid] = out
        return out

    def t_mech_result(self, a):
        raise ToolError("no pending request with that id")

    # ---- POST /v1/chat/completions, GET /v1/models ------------------------
    def chat_models(self) -> dict:
        """model id -> the chat mech it pays: `chat@<chain>` for the mock's chain."""
        return {f"chat@{self.s.chain}": next(m for m, v in self.s.mechs.items() if "chat" in v["tools"])}

    def list_models(self) -> dict:
        data = [{"id": m, "object": "model", "created": 0, "owned_by": "olas-mech"} for m in self.chat_models()]
        return {"object": "list", "data": data}

    def _resolve_model(self, name: str) -> tuple[str, str] | None:
        wanted = str(name or "").strip().lower()
        models = self.chat_models()
        if wanted in ("", "chat"):
            return next(iter(models.items()))
        key = wanted.removeprefix("chat@")
        return next(((i, m) for i, m in models.items() if key in (i.removeprefix("chat@"), m.lower())), None)

    def _check_completion(self, body) -> tuple[str, str, str]:
        """(model id, mech, prompt), or a refusal before anything is paid, as Connect checks them."""
        if not isinstance(body, dict) or not isinstance(body.get("messages"), list) or not body["messages"]:
            raise CompletionError(400, "invalid_request_error", "invalid-body", "messages: a non-empty list")
        if body.get("n") not in (None, 1):
            raise CompletionError(400, "invalid_request_error", "n-unsupported", "only one choice is served")
        if body.get("tools") or body.get("functions"):
            raise CompletionError(400, "invalid_request_error", "tools-unsupported", "tool calling is not supported")
        model = self._resolve_model(body.get("model", ""))
        if model is None:
            served = ", ".join(self.chat_models())
            raise CompletionError(404, "invalid_request_error", "model_not_found", f"not served (served: {served})")
        for i, m in enumerate(body["messages"]):
            content = m.get("content") if isinstance(m, dict) else None
            if not isinstance(m, dict) or m.get("role") not in CHAT_ROLES or m.get("tool_calls"):
                problem = f"role must be one of {', '.join(CHAT_ROLES)} (no tool calls)"
            elif not (content is None or isinstance(content, str)):
                problem = "content must be a string"
            else:
                continue
            raise CompletionError(400, "invalid_request_error", "invalid-message", f"messages[{i}]: {problem}")
        prompt = json.dumps(body["messages"])
        if (n := len(prompt.encode())) > CHAT_PROMPT_LIMIT:
            raise CompletionError(
                400,
                "invalid_request_error",
                "context_length_exceeded",
                f"the prompt is {n} bytes, over the chat mech's {CHAT_PROMPT_LIMIT}-byte limit: not sent, nothing paid",
            )
        return model[0], model[1], prompt

    def restart(self):
        """Connect restarted: its per-key memory (merge, grace, replay) is gone, and its boot id is new."""
        self.s.completion_keys.clear()
        self.s.boot_id = secrets.token_hex(8)

    def chat_completion(self, token: str, body, key: str | None) -> dict:
        """One completion paid through the mech_request flow; the same Idempotency-Key and request replays the
        answer (paying nothing), a different request under it is refused."""
        self.s.completion_requests.append({"key": key, "body": body})
        model, mech, prompt = self._check_completion(body)
        merged = hashlib.sha256(json.dumps([model, prompt]).encode()).hexdigest()
        if key is not None and (token, key) in self.s.completion_keys:
            seen, answer = self.s.completion_keys[(token, key)]
            if seen != merged:
                raise CompletionError(400, NOT_CHARGED, "idempotency-key-reused", "this key was used for another")
            if isinstance(answer, CompletionError):  # the outcome it ended in, answered again: nothing paid twice
                raise answer
            return answer
        faults = self.s.completion_faults
        fault = faults.pop(0) if faults and faults[0] not in TRANSPORT_FAULTS else None
        empty = fault in ANSWER_FAULTS
        fault = None if empty else fault
        if fault is not None and COMPLETION_FAULTS[fault][1] == NOT_CHARGED:
            raise CompletionError(*COMPLETION_FAULTS[fault])
        args = {"prompt": prompt, "tool": "chat", "priority_mech": mech, "max_payment": self.s.profile.mech_amount(1)}
        try:
            self.authorize(token, "mech_request", args)
        except GrantRefused as e:
            kind = "authentication_error" if e.status == 401 else "permission_error"
            raise CompletionError(e.status, kind, e.rule, str(e)) from None
        self.caller = token
        try:
            out = self.t_mech_request(args)
        except ToolError as e:
            raise CompletionError(502, NOT_CHARGED, "mech-refused", str(e)) from None
        if fault is not None:  # paid, and then the answer was lost: kept under the key, as Connect's ledger does
            # Connect's `connect` block on a paid error: the ids, plus the chain and mech it paid; a charged one
            # also names its payment
            used = {"chain": self.s.chain, "mech": mech} if self.s.completion_charge_names else {}
            extra = {"connect": {"request_id": out["request_ids"][0], "idempotency_key": key, **used}}
            if COMPLETION_FAULTS[fault][1] == CHARGED:
                extra.update(request_ids=out["request_ids"], payment=out["payment"])
            if fault in FAILED_RUNS:
                extra["failed_runs"] = {out["request_ids"][0]: {"error": FAILED_RUNS[fault], "fault": "mech"}}
            lost = CompletionError(*COMPLETION_FAULTS[fault], extra=extra)
            if key is not None:
                self.s.completion_keys[(token, key)] = (merged, lost)
            raise lost
        text = "" if empty else out["delivery_results"][out["request_ids"][0]]["response"]["result"]
        usage = {"prompt_tokens": len(prompt) // 4, "completion_tokens": len(text) // 4}
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        # the charge in USD, as OpenRouter reports it: USDC, or Gnosis's xDAI at $1; null where Connect can't price it
        usage["cost"] = out["payment"] / 10**self.s.profile.mech_dec if self.s.completion_cost else None
        answer = {
            "id": f"chatcmpl-{key or secrets.token_hex(8)}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": usage,
            "connect": {
                "chain": self.s.chain,
                "mech": mech,
                "request_ids": out["request_ids"],
                "payment": out["payment"],
            },
        }
        if key is not None:
            self.s.completion_keys[(token, key)] = (merged, answer)
        return answer


def completion_chunks(answer: dict, include_usage: bool) -> list[dict]:
    """A completion as Connect streams it: one content chunk, a stop chunk, and the usage chunk if asked for."""
    base = {k: answer[k] for k in ("id", "created", "model")} | {"object": "chat.completion.chunk"}
    text = answer["choices"][0]["message"]["content"]
    content = {"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}
    stop = {"index": 0, "delta": {}, "finish_reason": "stop"}
    usage = {"usage": None} if include_usage else {}  # as OpenAI streams: null until the usage chunk
    chunks = [
        {**base, "choices": [content], **usage},
        {**base, "choices": [stop], **usage, "connect": answer["connect"]},  # Connect's block rides the stop chunk
    ]
    if include_usage:
        chunks.append({**base, "choices": [], "usage": answer["usage"]})
    return chunks
