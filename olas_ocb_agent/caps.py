"""Session caps, enforced by Connect on a scoped session token.

At session start the harness mints a token from the workspace's root token through Connect's `POST /tokens`, with
the caps below, and the broker calls Connect with that token only. Connect then refuses an over-cap call itself and
names the rule (`token-cap-per-session`, `token-mech-session-cap`, ...). The caps are Connect's, per token:

- value caps per transaction and per session, per asset: "native" (any chain's native coin) or an ERC-20 address,
  in base units. Once any value cap is set, an asset the caps don't name is capped at 0, and the token may not sign
  raw digests (`sign_message`), since a digest can authorize a transaction no cap sees;
- mech payment caps per request and per session, in base units of each mech's payment asset. Connect draws each
  request's declared `max_payment` (and any prepaid top-up), not what the mech then charges;
- an expiry.

Caps off (`--no-caps`, or every cap unbounded): nothing is minted, and the broker uses the root token, as before.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field, replace

from .chains import OLAS_EVM_CHAINS, fmt_amount, native_symbol, native_usd
from .connect_client import ConnectClient, ConnectError

MAX_UINT = 2**256 - 1  # an unbounded entry in a grant that needs one (Connect reads a missing asset as 0)
AUTO = "auto"  # the native session cap's default: DEFAULT_NATIVE_USD at the priciest chain the wallet acts on
DEFAULT_NATIVE_USD = 0.10
DEFAULT_MECH_PER_SESSION = 1_000_000  # $1.00 of a 6-decimal stablecoin; far less of an 18-decimal asset
SESSION_TOKEN_TTL_S = 24 * 3600  # the session token's expiry; the token is never written to disk


@dataclass
class SessionCaps:
    """What the session's token may spend, in base units; None = no cap. native_per_session may be AUTO."""

    native_per_tx: int | None = None
    native_per_session: int | str | None = AUTO
    tokens_per_tx: dict = field(default_factory=dict)  # ERC-20 address -> base units (None: no cap)
    tokens_per_session: dict = field(default_factory=dict)
    mech_per_request: int | None = None
    mech_per_session: int | None = DEFAULT_MECH_PER_SESSION
    allow_sign_message: bool = False  # raw digests are opaque: off unless the user turns it on (caps off only)
    enabled: bool = True  # False: --no-caps

    def resolved(self, chains: dict | None = None, prices: dict | None = None) -> SessionCaps:
        """These caps with AUTO replaced by its amount for the chains the wallet acts on."""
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
        return self.enabled and bounded

    def grant(self, expires_at: int) -> dict:
        """The `POST /tokens` body for the agent's calls (resolved caps only)."""
        g: dict = {"scopes": ["read", "mech", "tx"], "expires_at": expires_at}
        if (per_tx := _value_caps(self.native_per_tx, self.tokens_per_tx)) is not None:
            g["max_value_per_tx"] = per_tx
        if (per_session := _value_caps(self.native_per_session, self.tokens_per_session)) is not None:
            g["max_value_per_session"] = per_session
        if self.mech_per_request is not None:
            g["max_mech_payment"] = self.mech_per_request
        g["max_mech_payment_per_session"] = MAX_UINT if self.mech_per_session is None else self.mech_per_session
        return g

    def describe(self, chain: str | None = None) -> str:
        """The caps in one line, for the approval prompt and the start-up note."""
        sym = native_symbol(chain)
        out = []
        for what, native, tokens in (
            ("per tx", self.native_per_tx, self.tokens_per_tx),
            ("per session", self.native_per_session, self.tokens_per_session),
        ):
            if native is not None:
                amount = native if native == AUTO else fmt_amount(native, 18, sym)  # AUTO: not resolved yet
                out.append(f"native {amount} {what}")
            out += [f"{t} {'no cap' if n is None else f'{n} base units'} {what}" for t, n in tokens.items()]
        if self.value_capped():
            out.append("other ERC-20s 0")
        if self.mech_per_request is not None:
            out.append(f"mech {self.mech_per_request} base units per request")
        if self.mech_per_session is not None:
            out.append(f"mech {self.mech_per_session} base units per session")
        return ", ".join(out)


def _value_caps(native: int | None, tokens: dict) -> dict | None:
    if native is None and not tokens:
        return None
    out = {"native": MAX_UINT if native is None else native}
    out.update({t: MAX_UINT if n is None else n for t, n in tokens.items()})
    return out


def auto_native_cap(chains: dict, prices: dict) -> int:
    """DEFAULT_NATIVE_USD in wei at the highest native price among the chains the wallet acts on (Connect's "native"
    cap covers every chain's coin, so the priciest one bounds it); a chain without a price counts as the table's
    priciest."""
    names = [c for c, e in chains.items() if (e or {}).get("actionable")] or list(chains)
    top = max(i.native_usd for i in OLAS_EVM_CHAINS.values())
    price = max((native_usd(c, prices) or top for c in names), default=top)
    return int(DEFAULT_NATIVE_USD / price * 10**18) if price > 0 else 0


NOT_MINTED = (
    "caps are on, but Connect did not mint a scoped session token ({e}), so it could not enforce them: use a "
    "Connect with scoped tokens (Pearl's), or start with --no-caps to run without session caps"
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


def session_tokens(client: ConnectClient, caps: SessionCaps, model_token: bool, now: float | None = None):
    """(agent token, model token or None), minted from the client's (root) token; None if caps are off."""
    if not caps.active():
        return None
    expires = int((now if now is not None else time.time()) + SESSION_TOKEN_TTL_S)
    agent = mint(client, caps.grant(expires))
    model = None
    if model_token:  # the model's own calls: reads and mech requests, its spend governed by --model-budget
        model = mint(
            client, {"scopes": ["read", "mech"], "max_mech_payment_per_session": MAX_UINT, "expires_at": expires}
        )
    return agent, model


_RULE = re.compile(r"rule '(token-[a-z-]+)'")
HINTS = {
    "token-cap-per-tx": "the user can raise it with --max-native-per-tx or --max-token-per-tx <token>=<base units>",
    "token-cap-per-session": (
        "the user can raise it with --max-native-per-session or --max-token-per-session <token>=<base units>"
    ),
    "token-mech-payment-cap": "the user can raise it with --max-mech-payment",
    "token-mech-session-cap": "the user can raise it with --max-mech-per-session",
    "token-cap-sign": "a session with value caps can't sign raw digests",
    "token-expired": "the session token expired: the user can restart ocb-agent (--resume continues the session)",
}


def token_rule(text: str) -> str | None:
    """The rule of a Connect refusal under the session token's grant ('token-...'), else None."""
    m = _RULE.search(text)
    return m.group(1) if m else None


def explain(text: str) -> str:
    """A Connect refusal, with what a token-grant refusal means and how the user can change it."""
    rule = token_rule(text)
    if rule is None:
        return text
    hint = HINTS.get(rule, "the session token doesn't allow it")
    return f"{text} (a session cap Connect enforces: {hint}; don't work around it, tell the user)"
