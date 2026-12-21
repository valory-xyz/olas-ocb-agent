"""Session caps, enforced by Connect on a scoped session token.

Whether a session is capped depends on who approves its value calls:

- `--approval ask` (the default): the user approves each value call, so no token is minted unless the user passes a
  --max-* flag with a bound (`inf` or `none` alone turns nothing on); the broker then calls Connect with the workspace
  token, as in earlier releases;
- `--approval auto`: nobody approves, so caps are on by default (`--no-caps` turns them off);
- `--approval deny`: nothing is sent, so nothing is minted.

With caps on, the harness mints a token from the workspace's root token through Connect's `POST /tokens` and the
broker calls Connect with that token only. Connect then refuses an over-cap call itself and names the rule
(`token-cap-per-session`, `token-mech-session-cap`, ...). The caps are Connect's, per token:

- value caps per transaction and per session, per asset: "native" (one figure shared by every chain's native coin)
  or an ERC-20 address (shared by every chain where that address exists), in base units. Once any value cap is set,
  an asset the caps don't name is capped at 0, and the token may not sign raw digests (`sign_message`);
- under any value cap Connect also holds every call to its intent (`intent.Capped`): spend and approvals the intent
  doesn't declare are refused by the intent gate (a call without an intent is held to an implied one: its own native
  value, to its own target), no ERC-721/1155 position may leave the safe (`token-cap-positions`), and EOA sends are
  gated too;
- mech payment caps per request and per session: one figure in base units of whatever asset each mech is paid in.
  Connect draws each request's declared `max_payment` (and any prepaid top-up) when it is sent; older Connects keep
  that whole draw, newer ones refund it down to the charge the mech reports;
- an expiry.

Connect can't revoke a token, and it keeps at most 64 live tokens per parent (`token-limit`), so tokens are short
lived where they can be: a `-p` turn's last its deadline plus a margin.
"""

from __future__ import annotations

import re
import sys
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone

from .chains import OLAS_EVM_CHAINS, fmt_amount, native_symbol, native_usd
from .connect_client import ConnectClient, ConnectError

MAX_UINT = 2**256 - 1  # an unbounded entry in a grant that needs one (Connect reads a missing asset as 0)
AUTO = "auto"  # the native session cap's default: DEFAULT_NATIVE_USD at the priciest native coin Connect may move
DEFAULT_NATIVE_USD = 0.10
DEFAULT_MECH_PER_SESSION = 1_000_000  # $1.00 of a 6-decimal stablecoin; far less of an 18-decimal asset
SESSION_TOKEN_TTL_S = 24 * 3600  # a REPL session token's expiry; tokens are never written to disk
PROBE_TTL_S = 120  # the first, short-lived pair minted before a long-lived pair (see session_tokens)


@dataclass
class SessionCaps:
    """What the session's token may spend, in base units; None = no cap. native_per_session may be AUTO.

    enabled: True (a --max-* flag with a bound was given), False (--no-caps) or None (by approval mode: on in 'auto'
    only)."""

    native_per_tx: int | None = None
    native_per_session: int | str | None = AUTO
    tokens_per_tx: dict = field(default_factory=dict)  # ERC-20 address -> base units (None: no cap)
    tokens_per_session: dict = field(default_factory=dict)
    mech_per_request: int | None = None
    mech_per_session: int | None = DEFAULT_MECH_PER_SESSION
    allow_sign_message: bool = False  # raw digests are opaque: off unless the user turns it on (caps off only)
    enabled: bool | None = None

    def for_mode(self, approval: str) -> SessionCaps:
        """These caps with `enabled` decided: never in 'deny' (nothing is sent), by default in 'auto' only."""
        on = False if approval == "deny" else (approval == "auto" if self.enabled is None else self.enabled)
        return replace(self, enabled=on)

    def resolved(self, chains: dict | None = None, prices: dict | None = None) -> SessionCaps:
        """These caps with AUTO replaced by its amount."""
        if self.native_per_session != AUTO:
            return self
        return replace(self, native_per_session=auto_native_cap(chains or {}, prices or {}))

    def value_capped(self) -> bool:
        return bool(
            self.native_per_tx is not None
            or self.native_per_session is not None
            or self.tokens_per_tx
            or self.tokens_per_session
        )

    def active(self) -> bool:
        """Whether a scoped token is minted: caps on, and at least one cap bounded."""
        bounded = self.value_capped() or self.mech_per_request is not None or self.mech_per_session is not None
        return bool(self.enabled) and bounded

    def token_caps(self) -> tuple[dict, dict]:
        """(per tx, per session) ERC-20 caps as the token carries them. Connect reads an asset a cap dict leaves
        out as 0, so when both dicts are sent, a token named in only one is unbounded (None) in the other. Native
        needs no such step: a sent dict always names it."""
        per_tx, per_session = dict(self.tokens_per_tx), dict(self.tokens_per_session)
        if (self.native_per_tx is not None or per_tx) and (self.native_per_session is not None or per_session):
            for named, other in ((per_tx, per_session), (per_session, per_tx)):
                for token in named:
                    other.setdefault(token, None)
        return per_tx, per_session

    def grant(self, expires_at: int) -> dict:
        """The `POST /tokens` body for the agent's calls (resolved caps only)."""
        g: dict = {"scopes": ["read", "mech", "tx"], "expires_at": expires_at}
        tokens_per_tx, tokens_per_session = self.token_caps()
        if (per_tx := _value_caps(self.native_per_tx, tokens_per_tx)) is not None:
            g["max_value_per_tx"] = per_tx
        if (per_session := _value_caps(self.native_per_session, tokens_per_session)) is not None:
            g["max_value_per_session"] = per_session
        if self.mech_per_request is not None:
            g["max_mech_payment"] = self.mech_per_request
        g["max_mech_payment_per_session"] = MAX_UINT if self.mech_per_session is None else self.mech_per_session
        return g

    def describe(self, chain: str | None = None) -> str:
        """The caps in one line, for the approval prompt and the start-up note."""
        sym = native_symbol(chain)
        out = []
        tokens_per_tx, tokens_per_session = self.token_caps()
        for what, native, tokens in (
            ("per tx", self.native_per_tx, tokens_per_tx),
            ("per session", self.native_per_session, tokens_per_session),
        ):
            if native is not None:
                amount = native if native == AUTO else fmt_amount(native, 18, sym)  # AUTO: not resolved yet
                out.append(f"native {amount} {what}")
            out += [f"{t} {'no cap' if n is None else f'{n} base units'} {what}" for t, n in tokens.items()]
        out.append("other ERC-20s 0" if self.value_capped() else "native and ERC-20: no cap")
        if self.mech_per_request is not None:
            out.append(f"mech {self.mech_per_request} base units per request")
        if self.mech_per_session is not None:
            out.append(f"mech {self.mech_per_session} base units per session")
        return ", ".join(out)


def model_grant(expires_at: int) -> dict:
    """The model's own calls: reads and mech requests, its spend governed by --model-budget. Older Connects keep each
    request's whole max_payment drawn on a mech cap, so a Connect mech cap at the budget could be spent after one
    call; newer ones refund the draw down to the reported charge."""
    return {"scopes": ["read", "mech"], "max_mech_payment_per_session": MAX_UINT, "expires_at": expires_at}


def _value_caps(native: int | None, tokens: dict) -> dict | None:
    if native is None and not tokens:
        return None
    out = {"native": MAX_UINT if native is None else native}
    out.update({t: MAX_UINT if n is None else n for t, n in tokens.items()})
    return out


def auto_native_cap(chains: dict, prices: dict) -> int:
    """DEFAULT_NATIVE_USD in wei at the highest native price of any chain: Connect's "native" cap is one figure for
    every chain's coin, and a chain may become actionable while the token lives, so the cap is never looser than
    DEFAULT_NATIVE_USD anywhere. Every chain in the table counts, and every chain in /wallet (at the user's price, or
    the table's top price if it has none)."""
    top = max(i.native_usd for i in OLAS_EVM_CHAINS.values())
    names = set(OLAS_EVM_CHAINS) | set(chains) | set(prices)
    price = max(top, *(native_usd(c, prices) or top for c in names))  # a user's price can tighten it, never loosen
    return int(DEFAULT_NATIVE_USD / price * 10**18)


NOT_MINTED = (
    "caps are on, but Connect did not mint a scoped session token ({e}), so it could not enforce them: use a "
    "Connect with scoped tokens (Pearl's); on 'token-limit' (too many live tokens) wait for earlier sessions' "
    "tokens to expire; or start with --no-caps to run without session caps"
)


def mint(client: ConnectClient, grant: dict) -> str:
    """A token for `grant`, minted from the client's token; RuntimeError (one line) if Connect can't mint one."""
    try:
        res = client.rest("POST", "/tokens", grant)
    except ConnectError as e:
        raise RuntimeError(NOT_MINTED.format(e=e)) from None
    token = res.get("token") if isinstance(res, dict) else None
    if not isinstance(token, str) or not token:
        raise RuntimeError(NOT_MINTED.format(e="no token in its answer"))
    return token


class SessionTokens(tuple):
    """(agent token, model token or None), with `expires_at`: the unix second from which Connect refuses both."""

    expires_at: int

    def __new__(cls, agent: str, model: str | None, expires_at: int):
        tokens = super().__new__(cls, (agent, model))
        tokens.expires_at = expires_at
        return tokens


def session_tokens(
    client: ConnectClient,
    caps: SessionCaps,
    model_token: bool,
    ttl: int = SESSION_TOKEN_TTL_S,
    now: float | None = None,
    sleep=time.sleep,
) -> SessionTokens | None:
    """(agent token, model token or None) with their expiry, minted from the client's (root) token; None if caps
    are off.

    Connect can't revoke a token, so a pair minted for `ttl` must not leave a long-lived orphan when its second mint
    fails: a pair is first minted for PROBE_TTL_S, and the long-lived pair only once both succeed. A mint that still
    fails after an earlier one names the token left live and until when.

    The short-lived pair takes two of Connect's live-token slots itself: if the long-lived pair then meets
    'token-limit' before minting anything, it is tried once more after the short-lived pair has expired."""
    if not caps.active():
        return None
    t0 = now if now is not None else time.time()

    def pair(life: int, start: float) -> tuple[list[str], int]:
        expires = int(start + life)
        grants = [caps.grant(expires)] + ([model_grant(expires)] if model_token else [])
        minted: list[str] = []
        for g in grants:
            try:
                minted.append(mint(client, g))
            except RuntimeError as e:
                if not minted:
                    raise
                until = datetime.fromtimestamp(expires, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
                raise RuntimeError(f"{e} (the session token minted before it stays live until {until})") from None
        return minted, expires

    if not (model_token and ttl > PROBE_TTL_S):
        minted, expires = pair(ttl, t0)
    else:
        pair(PROBE_TTL_S, t0)
        try:
            minted, expires = pair(ttl, t0)
        except RuntimeError as e:
            if "rule 'token-limit'" not in str(e) or "minted before it" in str(e):
                raise
            print(f"ocb-agent: waiting {PROBE_TTL_S + 1} s for Connect's token slots to free up…", file=sys.stderr)
            sleep(PROBE_TTL_S + 1)  # the short-lived pair's slots free up when it expires, then once more
            minted, expires = pair(ttl, t0 + PROBE_TTL_S + 1 if now is not None else time.time())
    return SessionTokens(minted[0], minted[1] if model_token else None, expires)


_RULE = re.compile(r"rule '(token-[a-z-]+)'")
_GATE = re.compile(r"intent gate: rule '(overspend|undeclared-recipient|undeclared-approval)'")
GATE_HINT = (
    "under the session's value caps Connect holds every call to its declared intent (a call without one: its own "
    "native value, to its own target): declare the call's spend, recipients and approvals in its intent; an ERC-20 "
    "the user didn't name is capped at 0 (--max-token-per-session <token>=<base units>), or the user can start "
    "with --no-caps"
)
HINTS = {
    "token-cap-per-tx": "the user can raise it with --max-native-per-tx or --max-token-per-tx <token>=<base units>",
    "token-cap-per-session": (
        "the user can raise it with --max-native-per-session or --max-token-per-session <token>=<base units>"
    ),
    "token-mech-payment-cap": "the user can raise it with --max-mech-payment",
    "token-mech-session-cap": (
        "the user can raise it with --max-mech-per-session; it is one figure in each mech's payment-asset base units, "
        "so a mech paid in an 18-decimal asset (xDAI, OLAS) needs a much larger one"
    ),
    "token-cap-sign": "a session with value caps can't sign raw digests (the user can start with --no-caps)",
    "token-cap-positions": (
        "under the session's value caps no ERC-721/1155 position (a staked service NFT, an LP position) may leave "
        "the safe; the user can start with --no-caps"
    ),
    "token-expired": "the session token expired: the user can restart ocb-agent (--resume continues the session)",
}


NO_MAX_PAYMENT = re.compile(r"pass\s+a\s+max_payment\s+in\s+base\s+units|\(got None\)")
NO_MAX_PAYMENT_HINT = (
    "under the session's mech caps every mech request needs a max_payment (in the mech's payment-asset base "
    "units): pass one with the request"
)
INTENT_MISMATCH = (
    "the call's declared intent doesn't match what its calldata does: Connect's intent gate refuses any call that "
    "spends, pays or approves more than its intent declares; fix the intent or the call"
)


def cap_rule(text: str, capped: bool = False, intent: bool = False) -> str | None:
    """The rule of a Connect refusal under the session token's caps: a 'token-...' grant rule (token-cap-positions
    among them), or an intent-gate rule the caps bring, which is one only for a call with no intent of its own under
    value caps (Connect holds it to an implied intent). A declared intent's mismatch is refused with or without
    caps, so it is no cap's. None otherwise."""
    m = _RULE.search(text) or (_GATE.search(text) if capped and not intent else None)
    return m.group(1) if m else None


def explain(text: str, capped: bool = False, intent: bool = False) -> str:
    """A Connect refusal, with what a session-cap refusal means and how the user can change it, or what an intent
    gate's refusal of a declared intent means."""
    rule = cap_rule(text, capped, intent)
    if rule is None:
        return f"{text} ({INTENT_MISMATCH})" if _GATE.search(text) else text
    if rule in ("token-mech-session-cap", "token-mech-payment-cap") and NO_MAX_PAYMENT.search(text):
        hint = NO_MAX_PAYMENT_HINT
    else:
        hint = HINTS.get(rule, GATE_HINT if _GATE.search(text) else "the session token doesn't allow it")
    return f"{text} (a session cap Connect enforces: {hint}; don't work around it, tell the user)"
