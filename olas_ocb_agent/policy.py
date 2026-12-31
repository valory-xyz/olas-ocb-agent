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
import threading
import time
import traceback
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from .call_view import (
    CallView,
    MechTerms,
    Surface,
    TokenName,
    chain_of,
    clean_cut,
    one_line,
    read_argument,
    refusal,
    refusal_text,
    render,
    view_call,
)
from .caps import SessionCaps
from .screen import SCREEN

# One deadline for a broker call: an unanswered approval is refused when it passes; the agent's shell
# command waits for the broker meanwhile (shell.py `hold`).
CALL_DEADLINE_S = 600

# What an approver returns besides True (approved) and False (the user said no): nobody answered. Each is its own
# rule, so neither the agent nor the user is told that someone declined a call nobody saw.
NO_APPROVER = "no-approver"  # nobody can answer here (stdin is not a terminal, or no approver at all)
APPROVAL_TIMEOUT = "approval-timeout"  # the prompt was up, and nobody answered in time
APPROVAL_CANCELLED = "approval-cancelled"  # the user stopped the command (Ctrl-C) while its prompt was up
INPUT_CLOSED = "input-closed"  # at a terminal, the user ended input (Ctrl-D) instead of answering
TURN_ENDED = "turn-ended"  # the turn the call was made in is over (or none was running)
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
    TURN_ENDED: (
        "broker: rule 'turn-ended': the turn this call was made in has ended, so nothing was sent; nobody declined it. "
        "It can be made again in a new turn"
    ),
}

UNDECIDED = "undecided-call"  # the policy's own rule: reading the call or asking about it failed
BY_USER = "user"  # `Decision.by`, as is the next
BY_READ_ONLY = "read-only"

Closed = Callable[[], "str | None"]  # None while the question may stay open, else the refusal's rule
Approver = Callable[[str, Closed], "bool | str"]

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
    # what decided it: 'read-only', 'approved-before' (a retry), 'auto', 'user' (the user's answer), or the name of
    # the rule that refused it
    by: str = ""
    view: CallView | None = None  # the call as it was read for the question
    prompt: str | None = None  # what the user was shown, when asked


@dataclass
class Policy:
    """mode: 'ask' (default: prompt for every value call), 'auto' (allow; Connect enforces the caps), 'deny'.

    caps: the session's caps, as minted into its token (shown in the prompt; `token_capped` when one was minted)."""

    mode: str = "ask"
    caps: SessionCaps = field(default_factory=SessionCaps)
    approver: Approver | None = None  # used in 'ask' mode; it stops reading as soon as `closed` names a rule
    token_capped: bool = False  # the broker's upstream token carries `caps` (set by the runtime once minted)
    default_chain: str | None = None  # the first actionable chain (set by the runtime from GET /wallet)
    native_prices: dict = field(default_factory=dict)  # user overrides: chain -> native USD price (any EVM chain)
    # (chain, mech address) -> (decimals, USD price[, symbol]) of that mech's payment asset, or None: prices a
    # connect: model's payments (set by the runtime)
    mech_asset_lookup: Callable | None = None
    # what the prompt looks up (set by the runtime): a token's name, a mech's terms, and each tool's arguments in
    # Connect's live list (None: it couldn't be read; a tool may be missing)
    token_name: Callable[[str, str], TokenName] | None = None
    mech_terms: Callable[[str, str], MechTerms | None] | None = None
    arguments: Mapping[str, frozenset[str]] | None = None
    lookup_failed: Callable[[str, Exception], None] = lambda what, e: None  # told of a lookup that raised
    # the tools Connect flags read-only (set by the runtime from its tool list); never includes VALUE_TOOLS
    read_only: set = field(default_factory=set)
    # hashes of the calls Connect sent, or may have sent, by tool and arguments (the request_id among them); in
    # memory only, so a resumed session asks again
    approved: set[str] = field(default_factory=set)
    log: list = field(default_factory=list)
    # called with an `approval` event for every call that isn't a read-only pass (the runtime logs it in the session)
    on_decision: Callable | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)  # one decision at a time
    # the turn's state, under its own lock: _lock is held while a question is open
    _turns: threading.Condition = field(default_factory=threading.Condition, repr=False)
    _turn: int = 0
    _end_rule: str | None = TURN_ENDED  # None while turn `_turn` runs, else the rule its open question closed with
    _asking: bool = False  # an approver may be reading the keyboard

    # ---- turns ---------------------------------------------------------------------------------------------------
    def begin_turn(self) -> int:
        with self._turns:
            self._turn += 1
            self._end_rule = None
            return self._turn

    def end_turn(self, rule: str = TURN_ENDED) -> None:
        """End the turn, refusing its open question by `rule`; returns once no prompt is up."""
        with self._turns:
            if self._end_rule is None:
                self._end_rule = rule
            self._turns.wait_for(lambda: not self._asking)

    def current_turn(self) -> int | None:
        with self._turns:
            return self._turn if self._end_rule is None else None

    @contextlib.contextmanager
    def turn(self) -> Iterator[None]:
        """One turn, ended however its body ends."""
        self.begin_turn()
        try:
            yield
        except KeyboardInterrupt:
            self.end_turn(APPROVAL_CANCELLED)
            raise
        finally:
            self.end_turn()

    def closed(self, turn: int | None) -> str | None:
        """The rule that turn's open question is refused by; None while the turn runs."""
        with self._turns:
            if turn is None or turn != self._turn:
                return TURN_ENDED
            return self._end_rule

    def _ask(self, prompt: str, turn: int | None) -> tuple[bool | str, bool]:
        """(the approver's answer, or the rule that closed the question: before it was asked, while it was open, or
        after the answer but before it could count; whether it was asked)."""
        with self._turns:
            if self.closed(turn):  # never asked: whatever ended the turn, this call only came too late
                return TURN_ENDED, False
            self._asking = True  # in one step with the check: end_turn sees the question, or the question its end
        try:
            answer = self.approver(prompt, lambda: self.closed(turn)) if self.approver else NO_APPROVER
        finally:
            with self._turns:
                self._asking = False
                self._turns.notify_all()
        return self.closed(turn) or answer, answer != NO_APPROVER

    # ---- decisions -----------------------------------------------------------------------------------------------
    def check(
        self, tool: str, args: dict, reason: str | None = None, *, turn: int | None, surface: Surface
    ) -> Decision:
        """reason: the agent's one-line reason for the call, shown (cleaned) in the approval prompt. turn: the turn
        the call arrived in (current_turn() then), None if none was running."""
        with self._lock:
            start = time.monotonic()
            try:
                d = self._check(tool, args, reason, turn, surface)
            except Exception as e:
                if not isinstance(args, dict):  # a malformed request, which the broker answers as one
                    raise
                # without the exception's text, which may quote anything
                why = f"OCB couldn't decide on this call ({type(e).__name__} in {_raised_in(e)})"
                d = Decision(False, f"broker: rule '{UNDECIDED}': {why}; not sent", UNDECIDED)
            self._record(tool, args, surface, d, time.monotonic() - start)
            return d

    def _record(self, tool: str, args: dict, surface: Surface, d: Decision, wait_s: float) -> None:
        """The decision in `log`, and in the session log unless it is a read. A failed write never changes it."""
        self.log.append({"tool": tool, "args": args, "allowed": d.allowed, "rule": d.rule})
        if d.by == BY_READ_ONLY or self.on_decision is None:
            return
        try:
            self.on_decision(self.event(tool, args, surface, d, wait_s))
        except Exception as e:  # noqa: BLE001 - a full disk, say
            rid = args.get("request_id") if isinstance(args, dict) else None
            call = f"{clean_cut(tool)} (request_id {clean_cut(rid) or 'none'})"
            outcome = "allowed" if d.allowed else "refused"
            why = type(e).__name__  # and the system's words, but not the path; any other text may quote the call
            why += f": {e.strerror}" if isinstance(e, OSError) and e.strerror else ""
            SCREEN.warn(f"the session log is missing that {call} was {outcome} ({why})")

    def event(self, tool: str, args: dict, surface: Surface, d: Decision, wait_s: float) -> dict:
        """The session log's record of a decision: the tool, its request_id, a one-line summary in base units, the
        prompt as the user saw it (None when nobody was asked), who or what decided, the refusal's rule, and the wait
        in seconds."""
        rid = args.get("request_id") if isinstance(args, dict) else None
        try:
            summary = one_line(d.view or self._view(tool, args, surface))
        except Exception:  # noqa: BLE001 - the decision is logged all the same
            summary = "a call OCB can't read"
        return {
            "tool": tool,
            "request_id": rid if isinstance(rid, str | int) else None,
            "summary": summary,
            "prompt": d.prompt,
            "allowed": d.allowed,
            "by": d.by,
            "rule": d.rule,
            "wait_s": round(wait_s, 3),
        }

    def _check(self, tool: str, args: dict, reason: str | None, turn: int | None, surface: Surface) -> Decision:
        if tool in self.read_only and tool not in VALUE_TOOLS:
            return Decision(True, by=BY_READ_ONLY)
        if self.mode == "deny":
            return Decision(False, "broker: value calls disabled for this session (approval mode 'deny')", "mode-deny")
        if tool == "sign_message" and not self.caps.allow_sign_message:
            return Decision(False, "broker: raw digest signing is off for this session", "signing-off")
        if _repeatable(tool, args) and _args_hash(tool, args) in self.approved:
            # idempotent retry of something Connect was already sent: it draws no new spend
            return Decision(True, by="approved-before")
        if self.mode != "ask":
            if tool not in VALUE_TOOLS:
                return Decision(False, f"broker: unknown tool '{tool}' is not allowed without asking", "unknown-tool")
            return Decision(True, by="auto")
        if self.closed(turn):  # before the lookups below, which can take seconds
            return Decision(False, UNANSWERED[TURN_ENDED], TURN_ENDED)
        view = self._view(tool, args, surface)
        if rule := refusal(view):
            return Decision(False, refusal_text(rule, view), rule, view)
        lookups = {"token": self.token_name, "mech": self.mech_terms, "failed": self.lookup_failed}
        view = self._view(tool, args, surface, **lookups)
        caps = self.caps.describe(chain_of(view.used) or self.default_chain) if self.token_capped else ""
        prompt = render(view, f"{caps} (Connect enforces them)" if caps else "no session caps", reason)
        answer, asked = self._ask(prompt, turn)
        shown = prompt if asked else None
        if isinstance(answer, str) and answer in UNANSWERED:  # nobody answered: not the same as a no
            return Decision(False, UNANSWERED[answer], answer, view, shown)
        if isinstance(answer, str) or not answer:
            return Decision(False, DECLINED, "declined", view, shown)
        return Decision(True, "", BY_USER, view, shown)

    def unsent(self, tool: str, args: dict, surface: Surface, rule: str, by: str) -> None:
        """An allowed call that wasn't sent after all: a refusal of its own in the log, after the approval. Without
        the lock, which another call's open question may hold."""
        self._record(tool, args, surface, Decision(False, rule, by), 0.0)

    def _view(self, tool: str, args: dict, surface: Surface, **lookups) -> CallView:
        prices = self.native_prices
        return view_call(tool, args, surface, arguments=self.arguments, native_prices=prices, **lookups)

    def sent(self, tool: str, args: dict) -> None:
        """Connect sent an allowed call, or may have: a repeat with the same request_id and arguments isn't asked
        about."""
        if _repeatable(tool, args):
            self.approved.add(_args_hash(tool, args))


def _raised_in(e: Exception) -> str:
    """The last place in OCB's own code that an exception came through."""
    ours = Path(__file__).parent
    at = [f for f in traceback.extract_tb(e.__traceback__) if Path(f.filename).parent == ours][-1]
    return f"{at.name}, {Path(at.filename).name}:{at.lineno}"


def _repeatable(tool: str, args: dict) -> bool:
    """Whether Connect will know a repeat of the call by its request_id."""
    rid = read_argument(tool, "request_id", args.get("request_id"))
    return isinstance(rid, str) and rid != ""


def _args_hash(tool: str, args: dict) -> str:
    """A retry is the same call only if its arguments match what was sent."""
    return hashlib.sha256(json.dumps([tool, args], sort_keys=True, default=str).encode()).hexdigest()


def read_only_from(tools: list[dict]) -> set:
    """The tools Connect flags read-only (MCP `readOnlyHint`), never a value tool. An unflagged tool needs asking."""
    flagged = {t["name"] for t in tools if (t.get("annotations") or {}).get("readOnlyHint")}
    return flagged - VALUE_TOOLS


def arguments_from(tools: list[dict]) -> dict[str, frozenset[str]]:
    """Each tool's arguments, as Connect's live list names them; a tool whose entry doesn't say is left out."""
    schemas = {t["name"]: t.get("inputSchema") for t in tools}
    named = {tool: s.get("properties") for tool, s in schemas.items() if isinstance(s, dict)}
    return {tool: frozenset(p) for tool, p in named.items() if isinstance(p, dict)}
