"""What the broker lets the agent do without asking, what it asks about, and what it refuses.

This sits *in front of* Connect's own checks, never instead of them: a call
the broker allows still has to pass the connect server's rules. The broker's
job is the part Connect can't know about: this session's user, right now.

The session caps are Connect's: the harness mints the session's scoped token with them (olas_ocb_agent/caps.py),
and Connect refuses an over-cap call itself. The policy asks the user (or allows, or denies) before a call is sent.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from .caps import SessionCaps
from .chains import fmt_amount, native_symbol, native_usd

# One deadline for a broker call: an unanswered approval is refused when it passes; the agent's shell
# command waits for the broker meanwhile (shell.py `hold`).
CALL_DEADLINE_S = 600

# What an approver returns besides True (approved) and False (the user said no): nobody answered. Each is its own
# rule, so neither the agent nor the user is told that someone declined a call nobody saw.
NO_APPROVER = "no-approver"  # nobody can answer here (stdin is not a terminal, or no approver at all)
APPROVAL_TIMEOUT = "approval-timeout"  # the prompt was up, and nobody answered in time
APPROVAL_CANCELLED = "approval-cancelled"  # the user stopped the command (Ctrl-C) while its prompt was up
INPUT_CLOSED = "input-closed"  # at a terminal, the user ended input (Ctrl-D) instead of answering
DECLINED = "broker: the user declined this call"
UNANSWERED = {
    INPUT_CLOSED: (
        "broker: rule 'input-closed': the user ended the approval prompt's input (Ctrl-D) without answering, so it "
        "was not sent; nobody declined it"
    ),
    NO_APPROVER: (
        "broker: rule 'no-approver': nobody can approve calls in this session (no terminal to ask), so it was not "
        "sent; nobody declined it. The user can run interactively, or choose --approval auto with caps"
    ),
    APPROVAL_TIMEOUT: (
        f"broker: rule 'approval-timeout': nobody answered the approval prompt within {CALL_DEADLINE_S // 60} "
        "minutes, so it was not sent; nobody declined it"
    ),
    APPROVAL_CANCELLED: (
        "broker: rule 'approval-cancelled': the user stopped the command (Ctrl-C) while its approval prompt was up; "
        "not sent"
    ),
}

# Calls that move funds or produce a signature someone could use to move funds.
VALUE_TOOLS = {"safe_transaction", "send_transaction", "mech_request", "sign_message"}
REST_VALUE_ROUTES = {
    "/safe-transaction": "safe_transaction",
    "/sign-message": "sign_message",
}  # signer_client.py's routes
REST_READ_ROUTES = {"/wallet"}


@dataclass
class Decision:
    allowed: bool
    rule: str = ""  # named rule when refused, Connect-style
    # what decided it: 'read-only', 'approved-before' (a retry), 'auto', 'user' (the user's answer), or the refusal's
    # own rule ('mode-deny', 'signing-off', 'unknown-tool', 'declined', or an unanswered rule such as 'no-approver')
    by: str = ""


@dataclass
class Policy:
    """mode: 'ask' (default: prompt for every value call), 'auto' (allow; Connect enforces the caps), 'deny'.

    caps: the session's caps, as minted into its token (shown in the prompt; `token_capped` when one was minted)."""

    mode: str = "ask"
    caps: SessionCaps = field(default_factory=SessionCaps)
    approver: object = None  # callable(summary: str) -> bool, used in 'ask' mode
    token_capped: bool = False  # the broker's upstream token carries `caps` (set by the runtime once minted)
    default_chain: str | None = None  # for calls that omit `chain` (set by the runtime from wallet_info)
    native_prices: dict = field(default_factory=dict)  # user overrides: chain -> native USD price (any EVM chain)
    # (chain, mech address) -> (decimals, USD price[, symbol]) of that mech's payment asset, or None (by the runtime)
    mech_asset_lookup: Callable | None = None
    # (chain, token address) -> (decimals, symbol, USD price or None) of an ERC-20, or None: only for the approval
    # prompt's amounts (set by the runtime)
    token_lookup: Callable | None = None
    # the tools Connect flags read-only (set by the runtime from its tool list); never includes VALUE_TOOLS
    read_only: set = field(default_factory=set)
    approved: set = field(default_factory=set)  # (request_id, hash of the arguments) of every approved call
    log: list = field(default_factory=list)
    on_record: Callable | None = None  # called after an approval is recorded, so it is saved at once (the runtime)
    # called with an `approval` event for every call that isn't a read-only pass (the runtime logs it in the session)
    on_decision: Callable | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def check(self, tool: str, args: dict, reason: str | None = None) -> Decision:
        """reason: the agent's one-line reason for the call, shown (sanitised) in the approval prompt."""
        with self._lock:
            start = time.monotonic()
            d = self._check(tool, args, reason)
            self.log.append({"tool": tool, "args": args, "allowed": d.allowed, "rule": d.rule})
            if d.by != "read-only" and self.on_decision is not None:
                with contextlib.suppress(Exception):  # logging must never change the decision
                    self.on_decision(self.event(tool, args, d, time.monotonic() - start))
            return d

    def event(self, tool: str, args: dict, d: Decision, wait_s: float) -> dict:
        """The session log's record of a decision: the tool, its request_id, a short summary (in base units: no
        lookups, and never the agent's note), who or what decided, the refusal's rule, and the wait in seconds."""
        chain = args.get("chain") or self.default_chain
        try:
            summary = summarize(tool, {**args, "chain": chain} if chain else args)
        except Exception:  # noqa: BLE001 - arguments of an unexpected shape: the tool alone
            summary = tool
        rid = args.get("request_id")
        return {
            "tool": tool,
            "request_id": rid if isinstance(rid, str | int) else None,
            "summary": clean_reason(summary),
            "allowed": d.allowed,
            "by": d.by,
            "rule": d.rule,
            "wait_s": round(wait_s, 3),
        }

    def _check(self, tool: str, args: dict, reason: str | None = None) -> Decision:
        if tool in self.read_only and tool not in VALUE_TOOLS:
            return Decision(True, by="read-only")
        rid = args.get("request_id")
        if rid and (rid, _args_hash(tool, args)) in self.approved:
            # idempotent retry of something already approved: Connect draws no new spend
            return Decision(True, by="approved-before")
        if self.mode == "deny":
            return Decision(False, "broker: value calls disabled for this session (approval mode 'deny')", "mode-deny")
        if tool == "sign_message" and not self.caps.allow_sign_message:
            return Decision(False, "broker: raw digest signing is off for this session", "signing-off")
        if tool not in VALUE_TOOLS and self.mode != "ask":
            return Decision(False, f"broker: unknown tool '{tool}' is not allowed without asking", "unknown-tool")
        if self.mode == "ask":
            summary = self._summary(tool, args, args.get("chain") or self.default_chain)
            if why := clean_reason(reason):
                summary += f'\n  agent\'s note (unverified): "{why}"'  # its own line: never read as the prompt's
            answer = self.approver(summary) if self.approver else NO_APPROVER
            if isinstance(answer, str) and answer in UNANSWERED:  # nobody answered: not the same as a no
                return Decision(False, UNANSWERED[answer], answer)
            if isinstance(answer, str) or not answer:
                return Decision(False, DECLINED, "declined")
        if rid:
            self.approved.add((rid, _args_hash(tool, args)))
            if self.on_record:
                self.on_record()
        return Decision(True, by="user" if self.mode == "ask" else "auto")

    def _summary(self, tool: str, args: dict, chain: str | None) -> str:
        """What the approval prompt shows: amounts in the token's own units and USD, and the session's caps."""
        price = native_usd(chain, self.native_prices)
        token = None
        data = str(args.get("data") or "")
        if tool in ("safe_transaction", "send_transaction") and data[:10].lower() in ERC20 and self.token_lookup:
            target = args.get("target") or args.get("to")
            with contextlib.suppress(Exception):  # best effort: without it, the prompt shows base units
                token = self.token_lookup(chain, target) if target else None
        asset = None
        if tool == "mech_request" and self.mech_asset_lookup and args.get("priority_mech"):
            with contextlib.suppress(Exception):
                asset = self.mech_asset_lookup(chain, args["priority_mech"])
        out = summarize(
            tool,
            {**args, "chain": chain} if chain else args,
            native=(native_symbol(chain), price) if price is not None else None,
            token=token,
            mech=asset,
        )
        caps = self.caps.describe(chain) if self.token_capped else ""
        return out + (f"; session caps (Connect enforces them): {caps}" if caps else "; no session caps")


REASON_MAX = 200  # characters of the agent's reason shown in the approval prompt
# terminal escape sequences (CSI such as colours and cursor moves, OSC such as titles and links), removed whole
_ESCAPES = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]?|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)?|\x9b[0-?]*[ -/]*[@-~]?")


def clean_reason(text) -> str:
    """The agent's reason as one line that is safe in the user's terminal: escape sequences removed, every other
    unprintable character (controls, newlines, bidi overrides) a space, whitespace collapsed, at most REASON_MAX
    characters."""
    s = _ESCAPES.sub("", str(text or ""))
    s = " ".join("".join(c if c.isprintable() else " " for c in s).split())
    return s if len(s) <= REASON_MAX else s[: REASON_MAX - 3] + "..."


def _args_hash(tool: str, args: dict) -> str:
    """A retry is the same call only if its arguments match what was approved."""
    return hashlib.sha256(json.dumps([tool, args], sort_keys=True, default=str).encode()).hexdigest()


_AMOUNT = re.compile(r"(?P<neg>-)?(?:0[xX](?P<hex>[0-9a-fA-F]+)|(?P<dec>[0-9]+))", re.ASCII)


def _int(v) -> int:
    """A non-negative amount below 2**256 (a uint256) from an int, a decimal string or a 0x hex string; None and ""
    are 0. ValueError for anything else: negative, not an integer, or too large for a uint256."""
    if v is None:
        return 0
    if isinstance(v, int):
        n = int(v)
    else:
        s = str(v).strip() or "0"
        m = _AMOUNT.fullmatch(s)
        if m is None:  # ASCII only: no "1_000", "+5" or other scripts' digits, which int() would take
            raise ValueError(f"not an amount: {s[:40]!r}")
        n = (int(m["hex"], 16) if m["hex"] else int(m["dec"])) * (-1 if m["neg"] else 1)
    if n < 0:
        raise ValueError(f"negative amount: {n}")
    if n >= 2**256:
        raise ValueError("amount too large for a uint256")
    return n


ERC20 = {"0xa9059cbb": "ERC-20 transfer", "0x095ea7b3": "ERC-20 approve"}


def summarize(
    tool: str,
    args: dict,
    *,
    native: tuple[str, float | None] | None = None,
    token: tuple[int, str, float | None] | None = None,
    mech: tuple | None = None,
) -> str:
    """One line a person can approve. native: (symbol, USD price) of the chain's native token; token: (decimals,
    symbol, USD price or None) of the ERC-20 at the target; mech: (decimals, USD price[, symbol]) of the mech's payment
    asset. Without them, amounts are shown in base units."""
    if tool in ("safe_transaction", "send_transaction"):
        who = "safe" if tool == "safe_transaction" else "agent EOA"
        data = str(args.get("data", "0x"))
        sel = data[:10] if len(data) >= 10 else "(plain transfer)"
        try:
            wei = _int(args.get("value"))
        except ValueError:
            wei = None
        value = fmt_amount(wei, 18, *native) if native and wei is not None else f"{args.get('value', 0)} wei"
        out = (
            f"{who} call on {args.get('chain', 'default chain')}: to {args.get('target') or args.get('to')} "
            f"value {value}, selector {sel}, {max(0, (len(data) - 2) // 2)} bytes of calldata"
        )
        erc20 = ERC20.get(sel.lower())
        if erc20 and len(data) >= 138:  # say who gets what: a user can't approve what they can't read
            party = "0x" + data[34:74].lower()
            role = "recipient" if erc20.endswith("transfer") else "spender"
            n = int(data[74:138], 16)
            if erc20.endswith("approve") and n == 2**256 - 1:  # unlimited, whether or not the token could be read
                amount = f"unlimited {token[1]}" if token else "unlimited (2**256-1) of the token at the target"
            elif token:
                amount = fmt_amount(n, token[0], token[1], token[2])
            else:
                amount = f"{n} base units of the token at the target"
            out += f" ({erc20}: {role} {party}, amount {amount})"
        return out
    if tool == "mech_request":
        pay = args.get("max_payment", "default")
        if mech and mech[1] is not None:
            with contextlib.suppress(ValueError):
                pay = fmt_amount(_int(pay), mech[0], mech[2] if len(mech) > 2 else "of the payment asset", mech[1])
        return (
            f"pay mech {args.get('priority_mech', '(marketplace picks)')} for tool {args.get('tool')}, "
            f"max_payment {pay}: {str(args.get('prompt', ''))[:120]!r}"
        )
    if tool == "sign_message":
        return f"sign raw digest {args.get('digest')}"
    return f"{tool}({args})"


def read_only_from(tools: list[dict]) -> set:
    """The tools Connect flags read-only (MCP `readOnlyHint`), never a value tool. An unflagged tool needs asking."""
    flagged = {t["name"] for t in tools if (t.get("annotations") or {}).get("readOnlyHint")}
    return flagged - VALUE_TOOLS
