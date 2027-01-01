"""One structured view of a value call, read by the rules Connect uses. Nothing else reads a call for the user."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Literal, NamedTuple

from .caps import MAX_UINT
from .chains import NATIVE, fmt_amount, native_symbol, native_usd
from .pearl_cli import UNLISTED

Surface = Literal["mcp", "rest"]  # the tool call, or the route scripts use
Kind = Literal["coin", "transfer", "approve", "transferFrom", "unread", "mech", "digest", "other"]

SENDS = {"safe_transaction": "target", "send_transaction": "to"}  # each send tool's argument for the address called
# arguments Connect's tools take but don't publish in their list
HIDDEN = {
    "safe_transaction": {*UNLISTED["safe_transaction"], "operation", "to"},
    "mech_request": {"session_id"},
}
# what the script routes take in the Connect releases OCB knows
REST_ARGUMENTS = {
    "safe_transaction": {
        *("chain", "target", "value", "data", "intent", "request_id", "payload_id"),
        *("gas", "wait_for_receipt", "timeout", "action_id"),
    },
    "sign_message": {"digest"},
}
# arguments shown under their own name, in this order; then any other one the prompt has no line for, as an `argument`
LABELLED = (
    *("intent", "request_id", "payload_id", "operation", "gas", "wait_for_receipt", "timeout", "action_id"),
    *("auto_deposit", "session_id"),
)


@dataclass(frozen=True)
class TokenName:
    status: Literal["listed", "unlisted", "unchecked"]  # unchecked: the chain's list isn't here (none, loading, failed)
    address: str
    symbol: str | None = None  # None unless listed
    name: str | None = None
    decimals: int | None = None  # unlisted or unchecked: read from the token, None if unreadable
    usd_stable: bool = False


class MechTerms(NamedTuple):
    """What Connect's `mech_tools` says of a mech's payments."""

    payment_token: str | None  # "native", a token address, or None when unknown
    default_max_payment: int | None


@dataclass(frozen=True)
class CallView:
    """A value call as Connect will read it."""

    tool: str
    surface: Surface
    used: dict[str, object]  # the arguments Connect acts on, under Connect's names
    ignored: dict[str, object]  # the arguments Connect's tools drop
    unknown: dict[str, object]  # a script's arguments OCB doesn't know: Connect may refuse or use them
    args_checked: bool  # False: Connect's live list couldn't be read, or doesn't say what the tool takes
    # who is paid (not a token's contract); an approve's spender; an unread call's contract
    recipient: str | None = None
    token: TokenName | None = None
    amount: int | None = None  # base units
    max_price: int | None = None  # mech requests only
    max_deposit: int | None = None  # mech requests only; None: unknown, or auto_deposit is false
    kind: Kind = "other"
    coin: int | None = 0  # native coin a send carries, in wei; None: not a valid amount
    owner: str | None = None  # transferFrom: whose tokens move
    calldata: str | None = ""  # a send's calldata as bare hex; None: not plain hex
    native_usd: float | None = None  # the chain's rough native price
    warnings: tuple[str, ...] = ()  # what is odd about a token call's calldata


# ---- text that is safe in the user's terminal --------------------------------------------------------------------

TEXT_MAX = 200  # characters shown of any one value; a valid address, amount or digest is shorter
# printable by Unicode, drawn as empty space or not at all (variation selectors, say)
_BLANKS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u180b\u180c\u180d\u180f\u2800\u3164\uffa0\U00013441\U00013442\U00016fe4\U0001d159"
) | {chr(c) for r in (range(0xFE00, 0xFE10), range(0xE0100, 0xE01F0)) for c in r}
_CUT_ADDRESS = re.compile(r"0x[0-9a-fA-F]{0,39}$")


def clean(text) -> str:
    """Text as one line that is safe in the user's terminal; every character that can be seen stays."""
    return " ".join("".join(c if _visible(c) else " " for c in str(text or "")).split())


def printable(text: str) -> str:
    """Text that is safe in the user's terminal, with its line breaks and tabs kept."""
    return "".join(c if c.isprintable() or c in "\n\t" else " " for c in text)


def _visible(c: str) -> bool:
    return c.isprintable() and c not in _BLANKS


def clean_cut(text) -> str:
    """Text as one safe line, cut when long."""
    return _cut(clean(text), len(str(text or "")))


def _cut(s: str, full_length: int) -> str:
    """At most TEXT_MAX characters, never ending inside an address, then the full length."""
    if len(s) <= TEXT_MAX:
        return s
    return f"{_CUT_ADDRESS.sub('', s[:TEXT_MAX])}... ({full_length} characters)"


def shown(value) -> str:
    """An argument's value on one line, cut when long; the unseen is spelled out, except tabs and line breaks."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    s = " ".join("".join(c if _visible(c) or c in "\t\n\r" else _spelled(c) for c in text).split())
    return _cut(s, len(text)) or '""'


def _spelled(c: str) -> str:
    return c.encode("unicode_escape").decode()


# ---- reading arguments as Connect does ---------------------------------------------------------------------------

_ADDRESS = re.compile(r"0x[0-9a-fA-F]{40}", re.ASCII)
_BARE_ADDRESS = re.compile(r"(?:0[xX])?([0-9a-fA-F]{40})", re.ASCII)
_HEX_DATA = re.compile(r"(?:0[xX])?((?:[0-9a-fA-F]{2})*)", re.ASCII)
_DECIMAL = re.compile(r"[0-9]+", re.ASCII)
_HEX_AMOUNT = re.compile(r"0x[0-9a-fA-F]+", re.ASCII)
MAX_EXACT_FLOAT = 2**53  # the largest whole float Connect's tools take as an amount
MAX_REST_FLOAT = 2**63  # its script routes take whole floats below this
ERC20 = {"a9059cbb": ("transfer", 2), "095ea7b3": ("approve", 2), "23b872dd": ("transferFrom", 3)}


# arguments Connect's tools don't declare as plain text: a string in them that holds JSON null, an object or a list is
# taken as that value (so a request_id of "null" is no request_id)
_JSON_READ = {"request_id", "intent", "payload_id", "session_id"}


def read_argument(tool: str, name: str, value):
    """An argument's value as Connect's tools take it."""
    if not isinstance(value, str) or not (name in _JSON_READ or (tool, name) == ("mech_request", "chain")):
        return value
    try:
        parsed = json.loads(value)
    except (ValueError, RecursionError):
        return value
    return parsed if parsed is None or isinstance(parsed, dict | list) else value


def is_address(value) -> bool:
    return isinstance(value, str) and _ADDRESS.fullmatch(value) is not None


def _loose_address(value) -> str | None:
    """An address as Connect's script routes read it: its 0x is optional."""
    m = _BARE_ADDRESS.fullmatch(value) if isinstance(value, str) else None
    return f"0x{m[1]}" if m else None


def read_amount(value, surface: Surface = "mcp") -> int | None:
    """An amount in base units as Connect reads it on that surface; None for one it refuses."""
    try:
        n = _mcp_amount(value) if surface == "mcp" else _rest_amount(value)
    except ValueError:
        return None
    return n if n is not None and 0 <= n <= MAX_UINT else None


def _mcp_amount(v) -> int | None:
    if v is None or v == "":
        return 0
    if isinstance(v, int) and not isinstance(v, bool):
        return v
    if isinstance(v, float):
        return int(v) if v.is_integer() and v <= MAX_EXACT_FLOAT else None
    if isinstance(v, str) and _DECIMAL.fullmatch(v):
        return int(v)
    return int(v, 16) if isinstance(v, str) and _HEX_AMOUNT.fullmatch(v) else None


def _rest_amount(v) -> int | None:
    if isinstance(v, int):  # true and false too: the route takes them as 1 and 0
        return int(v)
    if isinstance(v, float):
        return int(v) if v.is_integer() and v < MAX_REST_FLOAT else None
    if isinstance(v, str):
        return int(v, 16) if v.startswith("0x") else int(v)
    return None


def _calldata(value) -> str | None:
    """Calldata as bare lowercase hex (its 0x is optional), or None if it isn't plain hex of whole bytes."""
    m = _HEX_DATA.fullmatch(value) if isinstance(value, str) else None
    return m[1].lower() if m else None


def _token_call(data: str) -> tuple[Kind, list[str], int, tuple[str, ...]] | None:
    """An ERC-20 transfer, approve or transferFrom as (kind, its addresses, the amount, warnings)."""
    kind, words = ERC20.get(data[:8], ("", 0))
    if not words:
        return None
    size = 8 + 64 * words
    extra, missing = (len(data) - size) // 2, (size - len(data)) // 2
    data = data.ljust(size, "0")  # as the EVM reads it
    parts = [data[8 + 64 * i : 72 + 64 * i] for i in range(words)]
    warnings = []
    if extra > 0:
        warnings.append(f"{extra} extra byte{'s' * (extra > 1)} after the call's arguments")
    if missing > 0:  # many tokens accept it
        warnings.append(f"{missing} byte{'s' * (missing > 1)} missing at the end, read as zeros")
    if any(p[:24] != "0" * 24 for p in parts[:-1]):  # many tokens ignore it and pay the address all the same
        warnings.append("an address in the calldata has non-zero padding")
    return kind, ["0x" + p[24:] for p in parts[:-1]], int(parts[-1], 16), tuple(warnings)


def _split(tool: str, args: dict, surface: Surface, arguments: Mapping | None) -> tuple[dict, dict, dict, bool]:
    """(the arguments Connect acts on, those it ignores, those OCB doesn't know, whether that could be checked)."""
    if surface == "rest":
        known = REST_ARGUMENTS.get(tool, set())
        used = {k: v for k, v in args.items() if k in known}
        return used, {}, {k: v for k, v in args.items() if k not in known}, True
    live = None if arguments is None else arguments.get(tool)
    known, checked = {*(live or ()), *HIDDEN.get(tool, ())}, live is not None
    args = {k: read_argument(tool, k, v) for k, v in args.items()}
    used = {k: v for k, v in args.items() if k in known or not checked}
    ignored = {k: v for k, v in args.items() if k not in used}
    if tool == "safe_transaction" and "to" in used:  # another name for `target`, which wins when both are given
        to = used.pop("to")
        if used.get("target"):
            ignored["to"] = to
        else:
            used["target"] = to
    return used, ignored, {}, checked


def chain_of(args: Mapping) -> str:
    """The chain a call names, as the tables here key it; "" for none."""
    chain = args.get("chain")
    return chain.lower() if isinstance(chain, str) else ""


def view_call(
    tool: str,
    args: dict,
    surface: Surface,
    *,
    arguments: Mapping[str, frozenset[str]] | None = None,
    token: Callable[[str, str], TokenName] | None = None,
    mech: Callable[[str, str], MechTerms | None] | None = None,
    native_prices: dict | None = None,
    failed: Callable[[str, Exception], None] = lambda what, e: None,
) -> CallView:
    """arguments: each tool's arguments in Connect's live list, None if it couldn't be read. token: (chain, address)
    -> its name. mech: (chain, mech) -> its terms. native_prices: the user's prices, by chain. failed: told of a lookup
    that raised."""
    used, ignored, unknown, checked = _split(tool, args, surface, arguments)
    chain = chain_of(used)
    base = {"tool": tool, "surface": surface, "used": used, "ignored": ignored, "unknown": unknown}
    base["args_checked"] = checked
    base["native_usd"] = native_usd(chain, native_prices)

    def looked_up(what: str, lookup: Callable | None, address: str):
        if lookup is None or not chain:
            return None
        try:
            return lookup(chain, address)
        except Exception as e:  # noqa: BLE001 - must not stop the question: what was looked up is unknown
            failed(what, e)
            return None

    def named(address: str) -> TokenName:
        return looked_up("a token's name", token, address) or TokenName("unchecked", address)

    if tool in SENDS:
        return CallView(**base | _read_send(used, SENDS[tool], surface, named))
    if tool == "mech_request":
        address = used.get("priority_mech")
        terms = looked_up("the mech's terms", mech, address) if is_address(address) else None
        return CallView(**base | _read_mech(used, chain, terms, named))
    return CallView(**base | {"kind": "digest" if tool == "sign_message" else "other"})


def _read_send(used: dict, address_key: str, surface: Surface, named: Callable[[str], TokenName]) -> dict:
    to = used.get(address_key)
    coin = read_amount(used["value"], surface) if "value" in used else 0
    data = _calldata(used["data"]) if "data" in used else ""
    out = {"recipient": to if isinstance(to, str) else None, "coin": coin, "calldata": data, "kind": "unread"}
    if used.get("operation", 0) != 0 or data is None:  # a delegatecall runs the contract's code as the Safe itself
        return out
    if not data:
        return out | {"kind": "coin", "amount": coin}
    contract = _loose_address(to) if surface == "rest" or is_address(to) else None
    if contract and (call := _token_call(data)):
        kind, parties, amount, warnings = call
        owner = parties[0] if kind == "transferFrom" else None
        out |= {"kind": kind, "recipient": parties[-1], "owner": owner, "token": named(contract), "amount": amount}
        return out | {"warnings": warnings}
    return out


def _read_mech(used: dict, chain: str, terms: MechTerms | None, named: Callable[[str], TokenName]) -> dict:
    mech = used.get("priority_mech")
    out = {"kind": "mech", "recipient": mech if isinstance(mech, str) else None}
    default = terms.default_max_payment if terms else None
    price = default if no_max_payment(used) else read_amount(used["max_payment"])
    if terms and terms.payment_token == NATIVE:
        out["token"] = TokenName("listed", NATIVE, native_symbol(chain), decimals=18)
    elif terms and is_address(terms.payment_token):
        out["token"] = named(terms.payment_token)
    # Connect deposits at most one call's price (within max_payment) or its default budget, whichever is more
    bound = max(default, price) if may_deposit(used) and default is not None and price is not None else None
    return out | {"max_price": price, "max_deposit": bound}


def no_max_payment(used: dict) -> bool:
    return used.get("max_payment") in (None, "")


def may_deposit(used: dict) -> bool:
    """Whether Connect may also deposit for later requests: unless `auto_deposit` is exactly false."""
    return used.get("auto_deposit") is not False


# ---- refusals that need no question ------------------------------------------------------------------------------

REFUSALS = {
    "second-address": "Connect would ignore {names}, which holds a second, different address. Remove it, so that the "
    "call names one address only",
    "missing-chain": "the mech request names no chain. Name it in `chain`",
    "missing-mech": "the mech request names no mech. Name it in `priority_mech` (`pearl mech_tools` lists them)",
}


def refusal(view: CallView) -> str | None:
    """The rule a call is refused by before anyone is asked, or None."""
    if _second_addresses(view):
        return "second-address"
    if view.kind == "mech" and not view.used.get("chain"):
        return "missing-chain"
    if view.kind == "mech" and not view.used.get("priority_mech"):
        return "missing-mech"
    return None


def refusal_text(rule: str, view: CallView) -> str:
    """What the agent is told, naming the arguments to remove or add."""
    names = _second_addresses(view)
    return f"broker: rule '{rule}': {REFUSALS[rule].format(names=shown(', '.join(map(str, names))))}; not sent"


def _second_addresses(view: CallView) -> list[str]:
    """The ignored arguments that hold an address other than those the call acts on."""
    acts_on = [view.used.get(k) for k in (SENDS.get(view.tool), "priority_mech")]
    used = {a.lower() for a in _addresses([*acts_on, view.recipient, view.owner])}
    return [k for k, v in view.ignored.items() if used and any(a.lower() not in used for a in _addresses(v))]


def _addresses(value) -> Iterator[str]:
    if address := _loose_address(value):
        yield address
    elif isinstance(value, list | dict):
        for v in [*value, *value.values()] if isinstance(value, dict) else value:
            yield from _addresses(v)


# ---- the prompt and the log's line -------------------------------------------------------------------------------

TITLES = {
    "coin": "Send native coin from {who}",
    "transfer": "Send a token from {who}",
    "approve": "Let another address spend a token of {who}",
    "transferFrom": "Move a token with transferFrom, called by {who}",
    "unread": "Call a contract from {who}",
    "mech": "Pay a mech from the agent's Safe",
    "digest": "Sign a raw digest with the agent's key",
    "other": "Call the tool {tool}",
}
UNREAD = "OCB can't read the details of this call"
UNCHECKED_ARGS = "couldn't check which of these Connect uses"
UNKNOWN_ARGS = "OCB doesn't know these, Connect may refuse or use them"
UNLISTED_TOKEN = "unlisted token"
UNCHECKED_NAME = "name couldn't be checked"
INVALID = "not a valid amount"
NOT_GIVEN = "not given"
LISTED_MAX = 10  # ignored or unknown arguments listed one by one


def _who(view: CallView) -> str:
    return "the agent's EOA" if view.tool == "send_transaction" else "the agent's Safe"


def _field(label: str, text: str) -> str:
    return f"{label:<10} {text}"


def _line_if_given(view: CallView, label: str, key: str) -> list[str]:
    return [_field(label, shown(view.used[key]))] if key in view.used else []


def _given(view: CallView, key: str) -> str:
    return shown(view.used[key]) if view.used.get(key) not in (None, "") else NOT_GIVEN


def render(view: CallView, caps: str, note: str | None) -> str:
    """The approval prompt: what is done, then one fact per line. caps: the session's caps in words. note: the
    agent's own reason for the call."""
    body = {"unread": _unread_lines, "mech": _mech_lines, "digest": _digest_lines, "other": lambda v: []}
    lines = body.get(view.kind, _transfer_lines)(view)
    lines += _other_lines(view)
    if not view.args_checked:
        lines.append(UNCHECKED_ARGS)
    lines += [*_listed_line("ignored by Connect", view.ignored), *_listed_line(UNKNOWN_ARGS, view.unknown)]
    lines.append(_field("caps", caps))
    if why := clean_cut(note):
        lines.append(f'agent\'s note (unverified): "{why}"')
    title = TITLES[view.kind].format(who=_who(view), tool=shown(view.tool))
    return "\n    ".join([title, *lines])


def _listed_line(what: str, args: dict) -> list[str]:
    listed = [f"{shown(str(k))} {shown(v)}" for k, v in sorted(args.items())[:LISTED_MAX]]
    more = len(args) - len(listed)
    return [f"{what}: " + ", ".join(listed) + (f", and {more} more" if more else "")] if args else []


def _transfer_lines(view: CallView) -> list[str]:
    lines = _line_if_given(view, "chain", "chain")
    if view.kind == "coin":
        lines += [*_line_if_given(view, "recipient", SENDS[view.tool]), _field("amount", _coin(view))]
        return lines + ([_field("calldata", "none")] if "data" in view.used else [])
    lines.append(_field("token", _token(view.token)))
    if view.owner:
        lines.append(_field("from", view.owner))
    lines.append(_field("spender" if view.kind == "approve" else "recipient", view.recipient))
    if view.kind == "approve" and view.amount == MAX_UINT:
        lines.append(_field("amount", f"unlimited {shown(view.token.symbol) if view.token.symbol else ''}".strip()))
    elif view.kind != "transfer" and view.token.decimals is None:
        lines.append(f"amount or NFT id: {view.amount}")
    else:
        lines.append(_field("amount", _units(view.amount, view.token)))
    if "value" in view.used:
        lines.append(_field("value", _coin(view)))
    return lines + [_field("warning", w) for w in view.warnings]


def _unread_lines(view: CallView) -> list[str]:
    lines = [*_line_if_given(view, "chain", "chain"), *_line_if_given(view, "contract", SENDS[view.tool]), UNREAD]
    lines.append(_field("value", _coin(view, usd=False)))
    if view.calldata is None:
        return [*lines, _field("calldata", f"{shown(view.used['data'])} (not plain hex)")]
    lines.append(_field("selector", f"0x{view.calldata[:8]}" if len(view.calldata) >= 8 else "none"))
    return [*lines, _field("size", f"{len(view.calldata) // 2} bytes of calldata")]


def _mech_lines(view: CallView) -> list[str]:
    used = view.used
    lines = [*_line_if_given(view, "chain", "chain"), *_line_if_given(view, "mech", "priority_mech")]
    lines += [*_line_if_given(view, "tool", "tool"), *_line_if_given(view, "prompt", "prompt")]
    if view.token and view.token.address != NATIVE:
        lines.append(_field("paid in", _token(view.token)))
    if view.max_price is not None:
        price = f"at most {_mech_units(view.max_price, view)}"
        lines.append(_field("price", price + (", Connect's default" if no_max_payment(used) else "")))
    elif no_max_payment(used):
        lines.append(_field("price", "Connect's default for this mech, amount unknown"))
    else:
        lines.append(_field("price", f"{shown(used['max_payment'])} ({INVALID})"))
    if may_deposit(used):
        known = view.max_deposit is not None
        bound = f"may also deposit up to {_mech_units(view.max_deposit, view)} for later requests" if known else ""
        lines.append(_field("deposit", bound or "deposit amount unknown"))
    return lines


def _digest_lines(view: CallView) -> list[str]:
    return _line_if_given(view, "digest", "digest")


def _other_lines(view: CallView) -> list[str]:
    """Every argument Connect acts on that has no line of its own yet, always in the same order."""
    own = {
        "digest": {"digest"},
        "mech": {"chain", "priority_mech", "tool", "prompt", "max_payment"},
        "other": set(),
    }.get(view.kind, {"chain", "value", "data", SENDS.get(view.tool)})
    lines = []
    for k in [*LABELLED, *sorted(view.used.keys() - set(LABELLED))]:
        if k in own or k not in view.used:
            continue
        text = shown(view.used[k])
        if k == "operation" and view.used[k] == 1:
            text += " (delegatecall: the contract's code runs as the Safe itself)"
        labelled = k in LABELLED and view.kind != "other"
        # any other name may be the agent's own text, so it doesn't start a line
        lines.append(_field(k, text) if labelled else _field("argument", f"{shown(str(k))}: {text}"))
    return lines


def _token(token: TokenName) -> str:
    if token.status == "listed":
        return f"{shown(token.symbol)} ({shown(token.name)})  {token.address}"
    return f"{UNLISTED_TOKEN if token.status == 'unlisted' else UNCHECKED_NAME}  {token.address}"


def _units(n: int, token: TokenName) -> str:
    if token.decimals is None:
        return f"{n} base units"
    if token.status == "listed":
        return fmt_amount(n, token.decimals, shown(token.symbol), 1.0 if token.usd_stable else None)
    return f"{fmt_amount(n, token.decimals, '').strip()} ({n} base units)"


def _coin(view: CallView, usd: bool = True) -> str:
    """The native coin a send carries."""
    if view.coin is None:
        return f"{shown(view.used['value'])} ({INVALID})"
    return _native(view.coin, view, usd)


def _native(n: int, view: CallView, usd: bool = True) -> str:
    return fmt_amount(n, 18, native_symbol(chain_of(view.used)), view.native_usd if usd else None)


def _mech_units(n: int, view: CallView) -> str:
    if view.token is None:
        return f"{n} base units of what the mech is paid in"
    return _native(n, view) if view.token.address == NATIVE else _units(n, view.token)


def one_line(view: CallView) -> str:
    """The session log's summary of a call: who is paid what, in base units."""
    where = f"on {_given(view, 'chain')}"
    if view.kind == "mech":
        price = view.max_price if view.max_price is not None else _given(view, "max_payment")
        bound = "unknown" if view.max_deposit is None else view.max_deposit
        deposit = bound if may_deposit(view.used) else "none"
        what = f"mech {_given(view, 'priority_mech')} {where}: tool {_given(view, 'tool')}, "
        return what + f"max price {price}, max deposit {deposit}"
    if view.kind == "digest":
        return f"sign {_given(view, 'digest')}"
    if view.kind == "other":
        return f"{shown(view.tool)} {shown(view.used)}"
    coin = f"{view.coin} wei" if view.coin is not None else f"{shown(view.used['value'])} ({INVALID})"
    if view.kind == "coin":
        return f"{_who(view)} {where}: {coin} to {_given(view, SENDS[view.tool])}"
    if view.kind == "unread":
        size = "calldata that isn't hex" if view.calldata is None else f"{len(view.calldata) // 2} bytes of calldata"
        selector = f", selector 0x{view.calldata[:8]}" if view.calldata else ""
        return f"{_who(view)} {where}: call {_given(view, SENDS[view.tool])}, value {coin}{selector}, {size}"
    owner = f" from {view.owner}" if view.owner else ""
    what = f"{view.kind}{owner} to {view.recipient}, {view.amount} base units of {view.token.address}"
    odd = "".join(f", warning: {w}" for w in view.warnings)
    return f"{_who(view)} {where}: {what}, value {coin}{odd}"
