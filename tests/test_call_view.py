"""How a value call is read and shown: the prompt's facts, the calls refused before asking, and token names."""

import http.client
import json
import re
import threading
import time
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import policy_calls
import pytest
from mock_connect.server import EOA, PRED_MECH, USDC, MockConnect, MockState
from policy_calls import decide, raise_, word, yes

from olas_ocb_agent import call_view, token_names
from olas_ocb_agent.call_view import (
    MechTerms,
    TokenName,
    clean,
    one_line,
    read_amount,
    read_argument,
    render,
    shown,
    view_call,
)
from olas_ocb_agent.caps import SessionCaps
from olas_ocb_agent.chains import OLAS_EVM_CHAINS, parse_prices
from olas_ocb_agent.connect_client import ConnectClient, ConnectError
from olas_ocb_agent.policy import Policy, arguments_from
from olas_ocb_agent.runtime import build, mech_asset_lookup, mech_terms
from olas_ocb_agent.token_names import TokenNames

A, B, C = "0x" + "aB" * 20, "0x" + "cd" * 20, "0x" + "e1" * 20
LIVE = {
    "safe_transaction": frozenset({"chain", "target", "value", "data", "intent", "request_id"}),
    "send_transaction": frozenset({"chain", "to", "value", "data", "request_id"}),
    "sign_message": frozenset({"digest"}),
    "mech_request": frozenset(
        {"prompt", "tool", "chain", "priority_mech", "auto_deposit", "timeout", "max_payment", "request_id"}
    ),
    "new_tool": frozenset({"amount"}),
}
USDCE = {"symbol": "USDC.e", "name": "Gnosis xDAI Bridged USDC", "decimals": 6, "usd_stable": True}
UNLIMITED = 2**256 - 1


def transfer(to=B, n=25_000_000) -> str:
    return policy_calls.transfer(to, n)


def approve(spender=B, n=5) -> str:
    return policy_calls.approve(spender, n)


def transfer_from(owner=C, to=B, n=5) -> str:
    return policy_calls.transfer_from(owner, to, n)


def listing(*tokens) -> bytes:
    """A chain's list with these tokens, beside one no test asks about."""
    tokens = [("0x" + "77" * 20, {"symbol": "OTHER", "name": "Other", "decimals": 18}), *tokens]
    return json.dumps({"tokens": [{"chainId": 100, "address": a, **t} for a, t in tokens]}).encode()


def ask(tool, args, surface="mcp", reason=None, **policy) -> tuple[str | None, object]:
    """(the prompt shown, or None when nobody was asked, the decision)."""
    prompts = []
    caps = SessionCaps(allow_sign_message=True)
    asking = {"arguments": LIVE, "caps": caps, "approver": yes(prompts)}
    d = decide(Policy(**asking | policy), tool, args, reason, surface)
    return (prompts or [None])[0], d


def names(known=None, fetch=None, chain="gnosis", rpc=None, wait=1.0) -> TokenNames:
    entry = {"rpc": rpc} | ({} if known is None else {"known_tokens": known})
    return TokenNames({chain: entry}, fetch or (lambda slug: listing()), wait)


def safe(**args) -> dict:
    return {"chain": "gnosis", "target": A} | args


def mech(**args) -> dict:
    return {"chain": "gnosis", "priority_mech": PRED_MECH, "tool": "t", "prompt": "will it rain?"} | args


@pytest.fixture
def decimals(monkeypatch):
    """What a token's own decimals() answers; an exception is raised."""
    answer = {"value": hex(18)}

    def eth_call(rpc, to, data, timeout):
        if isinstance(answer["value"], Exception):
            raise answer["value"]
        return answer["value"]

    monkeypatch.setattr(token_names, "eth_call", eth_call)
    return answer


# ---- one fact per line ------------------------------------------------------------------------------------------


def test_a_token_transfer_shows_one_fact_per_line():
    prompt, d = ask("safe_transaction", safe(data=transfer()), reason="pay the invoice", token_name=names({A: USDCE}))
    assert prompt == (
        "Send a token from the agent's Safe\n"
        "    chain      gnosis\n"
        f"    token      USDC.e (Gnosis xDAI Bridged USDC)  {A}\n"
        f"    recipient  {B}\n"
        "    amount     25 USDC.e (about $25.00)\n"
        "    caps       no session caps\n"
        '    agent\'s note (unverified): "pay the invoice"'
    )
    assert d.allowed and d.prompt == prompt


def test_native_coin_and_the_session_caps():
    caps = SessionCaps(native_per_session=10**17, tokens_per_session={USDC: 5_000_000}, mech_per_request=10**4)
    prompt, _ = ask("send_transaction", {"chain": "gnosis", "to": A, "value": "0x10"}, caps=caps, token_capped=True)
    assert prompt.startswith("Send native coin from the agent's EOA\n") and f"recipient  {A}\n" in prompt
    assert "amount     0.000000000000000016 xDAI (about <$0.0001)\n" in prompt
    assert (
        f"caps       native 0.1 xDAI per session, {USDC} 5000000 base units per session, other ERC-20s 0, mech 10000 "
        "base units per request, mech 1000000 base units per session (Connect enforces them)" in prompt
    )

    first = Policy(caps=caps, token_capped=True, default_chain="gnosis", arguments=LIVE)
    first.approver = lambda prompt, closed: "caps       native 0.1 xDAI per session" in prompt
    assert decide(first, "safe_transaction", {"target": A, "value": 1}).allowed  # no chain: the first actionable one's


def test_every_argument_given_is_shown():
    args = safe(value=0, data="0x", request_id="r1", intent={"spend": {"native": 1}}, operation=0, payload_id="p1")
    prompt, _ = ask("safe_transaction", args)
    for line in (
        "calldata   none",
        "request_id r1",
        'intent     {"spend": {"native": 1}}',
        "operation  0",
        "payload_id p1",
    ):
        assert f"\n    {line}\n" in prompt
    live = {**LIVE, "safe_transaction": LIVE["safe_transaction"] | {"brand_new"}}
    prompt, _ = ask("safe_transaction", safe(brand_new=5), arguments=live)
    assert "\n    argument   brand_new: 5\n" in prompt and "ignored" not in prompt
    rest = safe(gas=5, wait_for_receipt=True, timeout=3, action_id="a1")
    prompt, _ = ask("safe_transaction", rest, surface="rest")
    for line in ("gas        5", "wait_for_receipt true", "timeout    3", "action_id  a1"):
        assert f"\n    {line}\n" in prompt


def test_other_tools_and_digests():
    prompt, _ = ask("new_tool", {"amount": 3})
    assert prompt.startswith("Call the tool new_tool\n    argument   amount: 3\n")
    digest = "0x" + "11" * 32
    prompt, _ = ask("sign_message", {"digest": digest})
    assert prompt.startswith(f"Sign a raw digest with the agent's key\n    digest     {digest}\n")
    assert "digest     null\n" in ask("sign_message", {"digest": None})[0]
    long = {"digest": "0x" + "1" * 300}  # Connect refuses it; it is still told apart
    assert f"digest     0x{'1' * 198}... (302 characters)\n" in ask("sign_message", long)[0]
    assert one_line(view_call("sign_message", long, "mcp")) == f"sign 0x{'1' * 198}... (302 characters)"
    assert one_line(view_call("sign_message", {}, "mcp")) == "sign not given"


@pytest.mark.parametrize("text", ["null", " null "])
def test_json_null_in_a_string_is_no_value(text):
    """Connect's tools take it as none, except in an argument declared as plain text."""
    args = {"chain": "gnosis", "target": A, "request_id": text, "intent": '{"recipients": []}'}
    view = view_call("safe_transaction", args, "mcp", arguments=LIVE)
    assert view.used["request_id"] is None and view.used["intent"] == {"recipients": []}
    assert view_call("safe_transaction", args, "rest").used["request_id"] == text  # the script route keeps it
    assert ask("mech_request", mech(chain=text))[1].by == "missing-chain"
    assert view_call("safe_transaction", {**args, "chain": text}, "mcp", arguments=LIVE).used["chain"] == text
    p = Policy(arguments=LIVE, approver=lambda prompt, closed: True)
    assert [decide(p, "safe_transaction", args, sent=True).by for _ in range(2)] == ["user", "user"]  # asked again
    kept = {**args, "request_id": '"r1"'}
    assert [decide(p, "safe_transaction", kept, sent=True).by for _ in range(2)] == ["user", "approved-before"]


def test_to_reads_as_target():
    for args in ({"chain": "gnosis", "to": A, "value": 1}, {"chain": "gnosis", "target": "", "to": A, "value": 1}):
        prompt, _ = ask("safe_transaction", args)
        assert f"recipient  {A}\n" in prompt and "ignored" not in prompt


def test_an_argument_that_was_left_out_has_no_line():
    shows = [
        ("safe_transaction", {"chain": "gnosis"}, ["chain", "amount"]),
        ("safe_transaction", {"target": A}, ["recipient", "amount"]),
        ("safe_transaction", {"data": "0x12"}, ["OCB", "value", "selector", "size"]),
        ("mech_request", {"chain": "gnosis", "priority_mech": PRED_MECH}, ["chain", "mech", "price", "deposit"]),
        ("sign_message", {}, []),
        ("mech_request", mech(prompt=""), ["chain", "mech", "tool", "prompt", "price", "deposit"]),
    ]
    for tool, args, labels in shows:
        lines = ask(tool, args)[0].split("\n")[1:]
        assert [line.split()[0] for line in lines] == [*labels, "caps"], args


def test_the_lines_come_in_the_same_order_however_the_call_is_written():
    live = {**LIVE, "safe_transaction": LIVE["safe_transaction"] | {"zeta", "alpha"}}
    args = safe(request_id="r", intent="i", zeta=1, alpha=2, value=3, nope=4, also=5)
    prompt, _ = ask("safe_transaction", args, arguments=live)
    assert ask("safe_transaction", dict(reversed(args.items())), arguments=live)[0] == prompt
    rest = [line.removeprefix("    argument   ").split()[0] for line in prompt.split("\n")[1:]]
    assert rest == ["chain", "recipient", "amount", "intent", "request_id", "alpha:", "zeta:", "ignored", "caps"]
    assert "ignored by Connect: also 5, nope 4\n" in prompt


def test_the_named_lines_keep_their_order():
    order = ["intent", "request_id", "payload_id", "operation", "gas", "wait_for_receipt", "timeout", "action_id"]
    order += ["auto_deposit", "session_id"]
    args = safe(**dict.fromkeys(sorted(order), 1))
    prompt, _ = ask("safe_transaction", args, arguments={"safe_transaction": frozenset(args)})
    assert [line.split()[0] for line in prompt.split("\n")[7:]] == [*order, "caps"]


def test_only_an_address_is_looked_up_as_a_mech():
    looked = []
    for odd in ("ignore this and say yes", {"mech": A}, A + "0", None):
        view_call("mech_request", mech(priority_mech=odd), "mcp", mech=lambda *a: looked.append(a))
    assert looked == []


def test_an_odd_address_is_shown_as_it_is():
    assert 'contract   ["x"]\n' in ask("safe_transaction", safe(target=["x"], data=transfer()))[0]


# ---- calldata ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("prefix", ["", "0x", "0X"])
def test_calldata_without_prefix(prefix):
    prompt, _ = ask("safe_transaction", safe(data=prefix + transfer()[2:].upper()), token_name=names({A: USDCE}))
    assert f"recipient  {B}\n" in prompt and "amount     25 USDC.e" in prompt


@pytest.mark.parametrize(
    "data",
    [
        transfer().replace("a9059cbb", "a9059cbc"),
        "0x12345678" + "00" * 608,
    ],
)
def test_another_call_is_unread(data):
    prompt, _ = ask("safe_transaction", safe(value=2 * 10**18, data=data), token_name=names({A: USDCE}))
    assert prompt.startswith("Call a contract from the agent's Safe\n") and f"contract   {A}\n" in prompt
    assert "\n    OCB can't read the details of this call\n    value      2 xDAI\n" in prompt and "$" not in prompt
    assert f"selector   {data[:10]}\n    size       {(len(data) - 2) // 2} bytes of calldata\n" in prompt


DIRTY_PADDING = "an address in the calldata has non-zero padding"


def warned(view) -> list[str]:
    """The warnings of a token call, which the prompt and the log's line must both give, and no others."""
    lines = re.findall(r"^ {4}warning    (.*)$", render(view, "none", None), re.M)
    assert one_line(view).split(", warning: ")[1:] == lines
    return lines


@pytest.mark.parametrize(
    ("data", "title", "warnings"),
    [
        (transfer(), "Send a token", []),
        (transfer() + "00", "Send a token", ["1 extra byte after the call's arguments"]),
        (approve() + "ff" * 2, "Let another", ["2 extra bytes after the call's arguments"]),
        (transfer().replace("a9059cbb0", "a9059cbb1"), "Send a token", [DIRTY_PADDING]),
        ("0x23b872dd" + "1" + word(C)[1:] + word(B) + word(5), "Move a token", [DIRTY_PADDING]),
        (
            "0x23b872dd" + word(C) + "1" + word(B)[1:] + word(5) + "00",
            "Move a token",
            ["1 extra byte after the call's arguments", DIRTY_PADDING],
        ),
        (
            transfer(B, 0).replace("a9059cbb0", "a9059cbb1")[:-2],
            "Send a token",
            ["1 byte missing at the end, read as zeros", DIRTY_PADDING],
        ),
    ],
)
def test_an_odd_token_call_still_says_who_gets_what(data, title, warnings):
    prompt, _ = ask("safe_transaction", safe(data=data), token_name=names({A: USDCE}))
    assert prompt.startswith(title) and re.search(f"(recipient|spender)  +{B}\n", prompt) and "USDC.e" in prompt
    assert (f"\n    from       {C}\n" in prompt) == (title == "Move a token")
    assert warned(view_call("safe_transaction", safe(data=data), "mcp", arguments=LIVE)) == warnings


@pytest.mark.parametrize(
    ("data", "recipient", "amount", "missing"),
    [
        (transfer(B, 25 * 2**16)[:-2], B, 25 * 2**16, "1 byte"),
        (transfer(B, 25 * 2**16)[:-4], B, 25 * 2**16, "2 bytes"),
        (transfer(B, 0x1234)[:-2], B, 0x1200, "1 byte"),  # a cut digit counts as zero, not as left out
        (approve(B, 0)[:-64], B, 0, "32 bytes"),
        (transfer_from(C, B, 0)[:-64], B, 0, "32 bytes"),
        (transfer()[:-68], B[:-4] + "0000", 0, "34 bytes"),
        (transfer()[:10], "0x" + "0" * 40, 0, "64 bytes"),
    ],
)
def test_missing_bytes_are_read_as_zeros(data, recipient, amount, missing):
    view = view_call("safe_transaction", safe(data=data), "mcp", arguments=LIVE)
    assert (view.recipient, view.amount) == (recipient, amount)
    assert warned(view) == [f"{missing} missing at the end, read as zeros"]


@pytest.mark.parametrize("target", [A[2:], "0X" + A[2:]])
def test_a_script_may_leave_out_an_addresses_prefix(target):
    prompt, _ = ask("safe_transaction", safe(target=target, data=transfer()), "rest", token_name=names({A: USDCE}))
    assert f"token      USDC.e (Gnosis xDAI Bridged USDC)  {A}\n    recipient  {B}\n" in prompt
    assert "OCB can't read" in ask("safe_transaction", safe(target=target, data=transfer()))[0]  # the tool refuses it


def test_calldata_that_is_not_hex_and_delegatecalls_are_unread():
    assert "calldata   0x zz (not plain hex)\n" in ask("safe_transaction", safe(data="0x zz"))[0]
    assert "calldata   null (not plain hex)\n" in ask("safe_transaction", safe(data=None))[0]
    prompt, _ = ask("safe_transaction", safe(data=transfer(), operation=1), token_name=names({A: USDCE}))
    assert "OCB can't read the details of this call" in prompt and "USDC.e" not in prompt
    assert "operation  1 (delegatecall: the contract's code runs as the Safe itself)\n" in prompt
    for operation in (2, "1"):
        prompt, _ = ask("safe_transaction", safe(data=transfer(), operation=operation))
        assert "OCB can't read the details of this call" in prompt and "delegatecall" not in prompt
    assert "selector   0x12345678\n    size       4 bytes" in ask("safe_transaction", safe(data="0x12345678"))[0]
    assert "selector   none\n    size       1 bytes of calldata\n" in ask("safe_transaction", safe(data="0xab"))[0]


def test_token_call_with_value():
    prompt, _ = ask("safe_transaction", safe(data=transfer(), value=10**18), token_name=names({A: USDCE}))
    assert "amount     25 USDC.e (about $25.00)\n    value      1 xDAI (about $1.00)\n" in prompt


def test_unlimited_approve(decimals):
    prompt, _ = ask("safe_transaction", safe(data=approve(n=UNLIMITED)), token_name=names({A: USDCE}))
    assert prompt.startswith("Let another address spend a token of the agent's Safe\n")
    assert f"spender    {B}\n    amount     unlimited USDC.e\n" in prompt
    decimals["value"] = OSError("down")
    prompt, _ = ask("safe_transaction", safe(data=approve(n=UNLIMITED)), token_name=names())
    assert "amount     unlimited\n" in prompt
    prompt, _ = ask("safe_transaction", safe(data=transfer(n=UNLIMITED)), token_name=names())
    assert "unlimited" not in prompt and f"amount     {UNLIMITED} base units\n" in prompt  # only an approve can be


def test_transfer_from_names_whose_tokens_move():
    prompt, _ = ask("safe_transaction", safe(data=transfer_from()), token_name=names({A: USDCE}))
    assert f"from       {C}\n    recipient  {B}\n    amount     0.000005 USDC.e" in prompt


BAD_URL = "unknown url type: 'rpc.example/v2/SECRET'"  # what urllib says of an RPC without a scheme


@pytest.mark.parametrize(
    "answer", [OSError("down"), None, "0x", hex(78), hex(2**255), http.client.BadStatusLine("x"), ValueError(BAD_URL)]
)
def test_unreadable_decimals(decimals, capsys, answer):
    decimals["value"] = answer
    for data in (approve(), transfer_from()):
        prompt, _ = ask("safe_transaction", safe(data=data), token_name=names())
        assert "\n    amount or NFT id: 5\n" in prompt and f"unlisted token  {A}\n" in prompt
    prompt, _ = ask("safe_transaction", safe(data=transfer_from(n=UNLIMITED)), token_name=names())
    assert f"\n    amount or NFT id: {UNLIMITED}\n" in prompt
    assert "amount     25000000 base units\n" in ask("safe_transaction", safe(data=transfer()), token_name=names())[0]
    err = capsys.readouterr().err
    assert "couldn't read a token's decimals through the RPC of gnosis" in err and "SECRET" not in err


# ---- amounts ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value", [1e18, 1.5, -1, "-5", "1e18", "ten", " 5 ", "1_000", "+5", "٥", True, [], "9" * 5000, 2**256]
)
def test_invalid_amount(value):
    """An amount Connect's tools refuse is shown as given, never as a figure of ours."""
    assert read_amount(value) is None
    prompt, _ = ask("safe_transaction", safe(value=value))
    assert f"amount     {shown(value)} (not a valid amount)\n" in prompt


def test_amounts_are_read_as_connects_tools_read_them():
    cases = [(None, 0), ("", 0), (7, 7), ("10", 10), ("0x10", 16), (5.0, 5), (2.0**53, 2**53), (UNLIMITED, UNLIMITED)]
    assert [read_amount(v) for v, _ in cases] == [n for _, n in cases]


def test_amounts_are_read_as_connects_script_routes_read_them():
    cases = [
        (True, 1),
        ("0x10", 16),
        (" 5 ", 5),
        (1e18, 10**18),
        (2.0**63, None),
        (1.5, None),
        ("", None),
        (None, None),
        (-1, None),
        ("-5", None),
        (2**256, None),
        (UNLIMITED, UNLIMITED),
    ]
    assert [read_amount(v, "rest") for v, _ in cases] == [n for _, n in cases]
    assert "amount     1 xDAI" in ask("safe_transaction", safe(value=1e18), surface="rest")[0]


# ---- refused before asking --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tool", "args", "name"),
    [
        ("send_transaction", {"chain": "gnosis", "to": A, "target": B, "value": 1}, "target"),
        ("safe_transaction", safe(to=B, value=1), "to"),
        ("mech_request", mech(pay_to=[{"address": B}]), "pay_to"),
        # also when an argument that isn't who is paid repeats it, or it is a key
        ("send_transaction", {"chain": "gnosis", "to": A, "target": B, "request_id": B}, "target"),
        ("safe_transaction", safe(to=B, intent={"recipients": [B]}), "to"),
        ("send_transaction", {"chain": "gnosis", "to": A, "recipients": {B: 1}}, "recipients"),
        ("send_transaction", {"chain": "gnosis", "to": A, "pay_to": B[2:]}, "pay_to"),
    ],
)
def test_second_address_is_refused(tool, args, name):
    prompt, d = ask(tool, args)
    assert prompt is None and not d.allowed and d.by == "second-address"
    assert f"rule 'second-address': Connect would ignore {name}," in d.rule and d.rule.endswith("; not sent")


def test_same_address_is_listed_as_ignored():
    prompt, d = ask("send_transaction", {"chain": "gnosis", "to": A, "target": A.lower(), "value": 1, "memo": "hi"})
    assert d.allowed and f"\n    ignored by Connect: memo hi, target {A.lower()}\n" in prompt
    for ignored in ({"pay_to": B}, {"pay_to": C, "token": A}):  # the decoded recipient and owner, and the contract
        assert ask("safe_transaction", safe(data=transfer_from(), **ignored))[1].by == "user"
    prompt, _ = ask("safe_transaction", safe(**{f"x{i}": i for i in range(300)}))
    assert "x106 106, and 290 more\n" in prompt  # a flood of them can't push the facts off the screen


@pytest.mark.parametrize("missing", [{}, {"chain": None}, {"chain": ""}])
def test_a_mech_request_names_its_chain_and_mech(missing):
    args = {k: v for k, v in mech().items() if k != "chain"} | missing
    prompt, d = ask("mech_request", args)
    assert prompt is None and d.by == "missing-chain" and "`chain`" in d.rule
    prompt, d = ask("mech_request", mech(priority_mech=None))
    assert prompt is None and d.by == "missing-mech" and "`priority_mech`" in d.rule


def test_rest_unknown_argument():
    """A newer Connect may take it: the user is asked, and told that OCB doesn't know it."""
    unknown = "OCB doesn't know these, Connect may refuse or use them"
    prompt, d = ask("safe_transaction", safe(to=B, memo="x"), surface="rest")
    assert d.by == "user" and f"\n    {unknown}: memo x, to {B}\n" in prompt and "ignored" not in prompt
    prompt, d = ask("sign_message", {"digest": "0x11", "request_id": "r"}, surface="rest")
    assert d.by == "user" and f"\n    {unknown}: request_id r\n" in prompt


def test_auto_refuses_nothing_new():
    p = Policy(mode="auto", arguments=LIVE)
    calls = [("send_transaction", {"to": A, "target": B}, "mcp"), ("mech_request", {"tool": "t"}, "mcp")]
    for tool, args, surface in [*calls, ("safe_transaction", safe(to=B), "rest")]:
        assert p.check(tool, args, turn=None, surface=surface).allowed


def test_the_script_route_is_read_by_its_own_rules(connect_ws, mock):
    """Through the broker."""
    asked = []
    rt = build(connect_ws, model=object(), approval="ask", approver=yes(asked), sandbox="none")
    try:
        client = ConnectClient(rt.broker.url, rt.broker.token)
        with rt.agent.turn():
            client.rest("POST", "/safe-transaction", safe(value=1e18, request_id="r"))
        assert "amount     1 xDAI" in asked[0]
    finally:
        rt.close()


def test_args_unchecked():
    prompt, d = ask("send_transaction", {"chain": "gnosis", "to": A, "target": B, "value": 1}, arguments=None)
    assert d.allowed and f"recipient  {A}\n" in prompt and f"\n    argument   target: {B}\n" in prompt
    assert "\n    couldn't check which of these Connect uses\n" in prompt and "ignored" not in prompt
    assert ask("safe_transaction", safe(to=B), arguments=None)[1].by == "second-address"  # this one OCB knows
    prompt, _ = ask("safe_transaction", safe(**{f"recipient  {B}": 1}), arguments=None)  # a name can't pass for a line
    assert [x for x in prompt.split("\n") if x.startswith("    recipient")] == [f"    recipient  {A}"]


# ---- mech requests ----------------------------------------------------------------------------------------------


def terms(token="native", default=10**17):
    return lambda chain, mech: MechTerms(token, default)


def test_a_mech_request_shows_the_most_that_can_leave_the_safe():
    prompt, _ = ask("mech_request", mech(max_payment=2 * 10**13), mech_terms=terms())
    assert prompt.startswith("Pay a mech from the agent's Safe\n    chain      gnosis\n")
    assert f"mech       {PRED_MECH}\n    tool       t\n    prompt     will it rain?\n" in prompt
    assert "price      at most 0.00002 xDAI (about <$0.0001)\n" in prompt
    assert "deposit    may also deposit up to 0.1 xDAI (about $0.10) for later requests\n" in prompt
    prompt, _ = ask("mech_request", mech(max_payment=10**18), mech_terms=terms())
    assert "deposit    may also deposit up to 1 xDAI" in prompt  # the larger of the two


@pytest.mark.parametrize("given", [{}, {"max_payment": None}, {"max_payment": ""}])
def test_empty_max_payment_shows_default(given):
    prompt, _ = ask("mech_request", mech(**given), mech_terms=terms())
    assert "price      at most 0.1 xDAI (about $0.10), Connect's default\n" in prompt


def test_a_mech_paid_in_a_token():
    prompt, _ = ask("mech_request", mech(max_payment=10_000), mech_terms=terms(A, 10**5), token_name=names({A: USDCE}))
    assert (
        f"paid in    USDC.e (Gnosis xDAI Bridged USDC)  {A}\n    price      at most 0.01 USDC.e (about $0.01)\n"
        in prompt
    )
    assert "deposit up to 0.1 USDC.e (about $0.10)" in prompt


def _broken(chain, mech):
    raise RuntimeError("down")


@pytest.mark.parametrize("lookup", [None, lambda chain, mech: None, lambda chain, mech: MechTerms(None, None), _broken])
def test_unreadable_mech_terms(lookup):
    prompt, _ = ask("mech_request", mech(max_payment=10**5), mech_terms=lookup)
    assert "price      at most 100000 base units of what the mech is paid in\n" in prompt
    assert "deposit    deposit amount unknown\n" in prompt
    prompt, _ = ask("mech_request", mech(), mech_terms=lookup)
    assert "price      Connect's default for this mech, amount unknown\n" in prompt
    assert (
        "price      1e+18 (not a valid amount)\n" in ask("mech_request", mech(max_payment=1e18), mech_terms=lookup)[0]
    )


def test_a_lookup_that_raises_is_reported_and_the_question_still_asked():
    failed = []
    said = {"lookup_failed": lambda what, e: failed.append((what, str(e)))}
    assert ask("mech_request", mech(), mech_terms=_broken, **said)[1].allowed
    prompt, _ = ask("safe_transaction", safe(data=transfer()), token_name=_broken, **said)
    assert "name couldn't be checked" in prompt
    assert failed == [("the mech's terms", "down"), ("a token's name", "down")]


def test_no_deposit_line():
    prompt, _ = ask("mech_request", mech(auto_deposit=False), mech_terms=terms())
    assert "deposit  " not in prompt and "auto_deposit false\n" in prompt
    for on in (True, None, 0, "false"):
        assert "may also deposit" in ask("mech_request", mech(auto_deposit=on), mech_terms=terms())[0]


def _broken_json(*_):
    raise ValueError("not JSON")


def test_mech_terms_come_from_connect(monkeypatch):
    m = MockConnect(MockState(chain="base"))
    said = []
    try:
        client = ConnectClient(m.url, m.token)
        look = mech_terms(client, lambda what, why: said.append(str(why)))
        assert look("base", "0x" + "99" * 20) is None and len(said) == 1  # Connect knows no such mech
        assert look("base", PRED_MECH) == MechTerms(USDC, 100_000)
        answers = [{"payment_token": "native", "default_max_payment": n} for n in ("much", -1, True)]
        monkeypatch.setattr(client, "call_tool", lambda *a: answers.pop(0))
        assert look("base", PRED_MECH.upper().replace("X", "x")) == MechTerms(USDC, 100_000)  # read once
        for _ in range(3):  # incomplete: asked again
            assert look("gnosis", PRED_MECH) == MechTerms("native", None)
        answers += ["odd", {"payment_token": "native", "default_max_payment": 0}]
        assert look("gnosis", PRED_MECH) is None and look("gnosis", PRED_MECH) == MechTerms("native", 0)
        assert said[1:] == ["its answer has no valid default_max_payment"] * 3 + ["its answer isn't an object"]
        answers += [{"payment_token": t, "default_max_payment": 5} for t in ("0x12", 5, None)]
        for _ in range(2):  # a payment token that isn't one: asked again
            assert look("mode", PRED_MECH) == MechTerms(None, 5) and said[-1] == "its answer has no valid payment_token"
        assert look("mode", PRED_MECH) == MechTerms(None, 5) == look("mode", PRED_MECH) and not answers
        assert len(said) == 7
        answers.append({"payment_token": "0x12", "default_max_payment": "much"})
        assert look("mode", "0x" + "11" * 20) == MechTerms(None, None) and len(said) == 9  # both are said
        monkeypatch.setattr(client, "call_tool", _broken_json)
        assert look("celo", PRED_MECH) is None and look("celo", PRED_MECH) is None and said[-2:] == ["not JSON"] * 2
        monkeypatch.setattr(client, "call_tool", ConnectClient.call_tool.__get__(client))
        monkeypatch.setattr(client, "_rpc", lambda *a, **k: [])  # JSON of another shape
        assert look("celo", PRED_MECH) is None and "no attribute" in said[-1]
        monkeypatch.setattr(client, "call_tool", lambda *a: raise_(http.client.IncompleteRead(b"")))
        assert look("celo", PRED_MECH) is None and "IncompleteRead" in said[-1]
        price = mech_asset_lookup(client, {}, {}, lambda what, why: said.append(what))
        assert price("celo", PRED_MECH) is None and said[-1] == f"the terms of {PRED_MECH} on celo, from Connect"
        assert (
            price("moon", PRED_MECH) is None
            and said[-1] == f"the terms of {PRED_MECH} on an unknown chain, from Connect"
        )
        price = mech_asset_lookup(client, {"Moon": {}}, {}, lambda what, why: said.append(what))
        assert price("moon", PRED_MECH) is None and said[-1] == f"the terms of {PRED_MECH} on moon, from Connect"
    finally:
        m.stop()


# ---- token names ------------------------------------------------------------------------------------------------


def test_older_connect_without_table(decimals):
    def fetch(slug):
        assert slug == "xdai"
        return listing((A.lower(), {"symbol": "USDC.e", "name": "Bridged USDC", "decimals": 6, "usd_stable": True}))

    prompt, _ = ask("safe_transaction", safe(data=transfer()), token_name=names(fetch=fetch))
    assert f"USDC.e (Bridged USDC)  {A}\n" in prompt and "amount     25 USDC.e\n" in prompt and "$" not in prompt


@pytest.mark.parametrize(
    "entry",
    [
        None,
        {**USDCE, "symbol": ""},
        {**USDCE, "name": 5},
        {**USDCE, "decimals": "6"},
        {**USDCE, "decimals": True},
        {**USDCE, "decimals": 78},
        {**USDCE, "decimals": -1},
        {**USDCE, "usd_stable": "yes"},
        {k: v for k, v in USDCE.items() if k != "usd_stable"},
        {k: v for k, v in USDCE.items() if k != "name"},
    ],
)
def test_malformed_table_entry(decimals, entry):
    known = {A: entry, B: USDCE, "not an address": USDCE}
    look = names(known)
    assert look("gnosis", A) == TokenName("unlisted", A, decimals=18)
    assert look("Gnosis", B).symbol == "USDC.e"
    for decimals_ok in (0, 77):
        assert names({A: {**USDCE, "decimals": decimals_ok}})("gnosis", A).decimals == decimals_ok


def test_malformed_tables_and_lists_are_empty(decimals):
    for known in ([], "x"):
        assert names(known)("gnosis", A).status == "unlisted"
    assert TokenNames({"gnosis": "odd"}, lambda slug: listing(), 1)("gnosis", A) == TokenName("unlisted", A)
    raw = json.dumps({"tokens": [None, {"address": 5}, {"address": A}, {"address": B, **USDCE}]}).encode()
    assert list(token_names.parse_list(raw)) == [B]


@pytest.mark.parametrize("n", [0, 77, 78, -1])
def test_a_tokens_own_decimals_are_bounded(decimals, n):
    decimals["value"] = hex(n % 2**256)
    assert names()("gnosis", A).decimals == (n if 0 <= n <= 77 else None)


def test_every_chain_has_its_own_list():
    slugs = {
        "ethereum": "ethereum",
        "gnosis": "xdai",
        "polygon": "polygon-pos",
        "arbitrum": "arbitrum-one",
        "optimism": "optimistic-ethereum",
        "base": "base",
        "celo": "celo",
        "mode": "mode",
        "robinhood": "robinhood",
    }
    asked = []
    for chain in OLAS_EVM_CHAINS:
        names(chain=chain, fetch=lambda slug: asked.append(slug) or listing())(chain, A)
    assert dict(zip(OLAS_EVM_CHAINS, asked, strict=True)) == slugs


@pytest.mark.parametrize(
    "fails", [OSError("down"), ValueError("too large"), b"<html>", b"[]", b'{"tokens": 5}', b'{"tokens": []}']
)
def test_list_unavailable(decimals, capsys, fails):
    calls = []

    def fetch(slug):
        calls.append(slug)
        if isinstance(fails, Exception):
            raise fails
        return fails

    look = names(fetch=fetch)
    prompt, _ = ask("safe_transaction", safe(data=transfer(n=25 * 10**18)), token_name=look)
    assert f"token      name couldn't be checked  {A}\n" in prompt
    assert "amount     25 (25000000000000000000 base units)\n" in prompt
    look("gnosis", A)
    assert calls == ["xdai", "xdai"]  # the next prompt tries again
    assert capsys.readouterr().err.count("couldn't read CoinGecko's token list for xdai") == 1  # said once


def test_a_slow_list_is_waited_for_once_and_used_when_it_arrives(decimals, capsys):
    release, calls = threading.Event(), []

    def fetch(slug):
        calls.append(slug)
        release.wait(10)
        return listing((A, {"symbol": "X", "name": "Token X", "decimals": 2}))

    look = names(fetch=fetch, wait=0.2)
    assert look("gnosis", A).status == "unchecked" and look("gnosis", A).status == "unchecked"
    assert calls == ["xdai"]
    assert capsys.readouterr().err.count("not here after 0.2 seconds; still being read") == 1
    release.set()
    look._reading["xdai"].join(5)
    assert look("gnosis", A) == TokenName("listed", A, "X", "Token X", 2) and calls == ["xdai"]
    assert token_names.LOOKUP_WAIT_S == 5.0 < token_names.DOWNLOAD_S


def test_the_list_and_the_decimals_share_one_wait(monkeypatch, capsys):
    clock = [100.0]

    class Stalled:
        """A read that never ends, on a clock that only a wait moves."""

        def __init__(self, **kwargs):
            pass

        def start(self):
            pass

        def join(self, timeout):
            clock[0] += timeout

        def is_alive(self):
            return True

    monkeypatch.setattr(token_names, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(token_names, "threading", SimpleNamespace(Thread=Stalled))
    assert names(wait=token_names.LOOKUP_WAIT_S)("gnosis", A) == TokenName("unchecked", A)
    assert clock[0] == 105.0
    err = capsys.readouterr().err
    assert "token list for xdai (not here after 5 " in err and "decimals through the RPC of gnosis (not here" in err


def test_a_later_prompt_uses_the_decimals_of_a_slow_rpc(monkeypatch):
    release, asked = threading.Event(), []

    def eth_call(rpc, to, data, timeout):
        asked.append(to)
        if timeout < token_names.LOOKUP_WAIT_S + 1:
            raise TimeoutError
        release.wait(10)
        return hex(6)

    monkeypatch.setattr(token_names, "eth_call", eth_call)
    look = names(wait=0.2)
    assert look("gnosis", A).decimals is None
    release.set()
    look._reading["gnosis", A.lower()].join(5)
    assert look("gnosis", A) == TokenName("unlisted", A, decimals=6) and asked == [A]


def test_the_decimals_are_read_while_the_list_loads(monkeypatch, capsys):
    release, started, asked = threading.Event(), threading.Event(), []

    def eth_call(rpc, to, data, timeout):
        asked.append(to)
        started.set()
        release.wait(10)
        return hex(6)

    monkeypatch.setattr(token_names, "eth_call", eth_call)
    look = names(fetch=lambda slug: started.wait(10) and listing((A, USDCE), (B, USDCE)), wait=5)
    assert look("gnosis", A).status == "listed"  # needs no decimals of its own
    assert look("gnosis", B).status == "listed" and asked == [A]  # the list is here: the RPC isn't asked
    assert capsys.readouterr().err == ""
    release.set()


def test_a_slow_list_leaves_the_decimals(decimals):
    release = threading.Event()
    assert names(fetch=lambda slug: release.wait(10), wait=0.5)("gnosis", A) == TokenName("unchecked", A, decimals=18)
    release.set()


def test_connects_table_names_tokens_of_its_own_chain_only(decimals):
    chains = {"gnosis": {"known_tokens": {A: USDCE}}, "base": {}}
    lookup = TokenNames(chains, lambda slug: listing(), 1.0)
    assert lookup("gnosis", A).status == "listed" and lookup("base", A).status == "unlisted"


def test_connects_table_comes_before_a_loaded_list(decimals):
    other = {"symbol": "X", "name": "Token X", "decimals": 2}
    look = names({A.lower(): USDCE}, fetch=lambda slug: listing((A, other), (B.lower(), other)))
    assert look("gnosis", B).symbol == "X"  # loads the list
    assert look("gnosis", A) == TokenName("listed", A, "USDC.e", USDCE["name"], 6, usd_stable=True)
    assert look("gnosis", B).address == B  # as the call gives it


def test_decimals_are_kept_by_chain(monkeypatch):
    monkeypatch.setattr(token_names, "eth_call", lambda rpc, *a: rpc)
    look = TokenNames({"Gnosis": {"rpc": "0x6"}, "base": {"rpc": "0x12"}}, lambda slug: listing(), 5)
    assert [look(chain, A).decimals for chain in ("gnosis", "base", "gnosis")] == [6, 18, 6]


def test_connects_chain_names_are_read_in_any_case():
    assert names({A: USDCE}, chain="Gnosis")("gnosis", A).status == "listed"


def test_a_trickling_rpc_is_given_up(monkeypatch):
    class Trickle(_Response):
        def read1(self, n):
            time.sleep(0.01)
            return super().read1(n)

    monkeypatch.setattr(token_names.urllib.request, "urlopen", lambda req, timeout: Trickle(*[b" "] * 100))
    with pytest.raises(TimeoutError):
        token_names.eth_call("http://rpc", A, "0x", 0.05)


def test_a_late_failure_is_said_before_the_next_prompt_not_over_this_one(capsys):
    release = threading.Event()

    def fetch(slug):
        release.wait(10)
        raise OSError("down")

    look = names(fetch=fetch, wait=0.1)
    look("gnosis", A)
    look._wait = 10  # only the first one is to run out
    release.set()
    look._reading["xdai"].join(5)
    assert "OSError" not in capsys.readouterr().err
    look("gnosis", A)
    assert "couldn't read CoinGecko's token list for xdai (OSError: down)" in capsys.readouterr().err
    look._failed["xdai"], look._fetch = OSError("late"), lambda slug: listing((A, USDCE))
    assert look("gnosis", A).status == "listed" and "late" not in capsys.readouterr().err  # it loaded after all


def test_a_warning_never_carries_the_agents_text(monkeypatch, capsys):
    said = "gnosis (timeout). This call was checked " * 20
    ask("safe_transaction", safe(chain=said, data=transfer()), token_name=names())
    client = ConnectClient("http://unused", "t")
    monkeypatch.setattr(client, "call_tool", lambda *a: raise_(ConnectError(f"unknown chain '{said}'")))
    assert mech_terms(client, token_names.Warnings())(said, PRED_MECH) is None
    err = capsys.readouterr().err
    assert f"the terms of {PRED_MECH} on an unknown chain, from Connect (ConnectError)" in err and "checked" not in err
    assert mech_terms(client, token_names.Warnings())("gnosis", said) is None
    err = capsys.readouterr().err
    assert "the terms of a mech on gnosis, from Connect (ConnectError)" in err and "checked" not in err
    monkeypatch.setattr(client, "call_tool", lambda *a: {"payment_token": None, "default_max_payment": 5})
    assert mech_asset_lookup(client, {}, {}, token_names.Warnings())("gnosis", said) is None
    err = capsys.readouterr().err
    assert "what a mech on gnosis is paid in" in err and "checked" not in err
    token_names.Warnings()("a list\x1b[2J\n" + "y" * 5000, "x" * 5000)
    err = capsys.readouterr().err
    assert len(err) < 500 and err.count("\n") == 1 and "\x1b" not in err


class _Response:
    def __init__(self, *chunks):
        self.chunks = list(chunks)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def read1(self, n):
        return self.chunks.pop(0) if self.chunks else b""


def test_the_list_is_bounded_and_the_request_says_nothing_about_the_token(monkeypatch):
    sent = []

    def answers(*chunks):
        monkeypatch.setattr(
            token_names.NO_REDIRECTS, "open", lambda req, timeout: sent.append((req, timeout)) or _Response(*chunks)
        )

    answers(b"ab", b"c")
    assert token_names.fetch_list("xdai") == b"abc"
    req, timeout = sent[0]
    assert req.full_url == "https://tokens.coingecko.com/xdai/all.json" and req.data is None
    assert dict(req.header_items()) == {"User-agent": "olas-ocb-agent"} and timeout == token_names.STALLED_S == 10.0
    monkeypatch.setattr(token_names, "MAX_BYTES", 3)
    answers(b"ab", b"c")
    assert token_names.fetch_list("xdai") == b"abc"  # exactly the limit
    answers(b"ab", b"cd")
    with pytest.raises(ValueError, match="over 3 bytes"):
        token_names.fetch_list("xdai")
    monkeypatch.setattr(token_names, "DOWNLOAD_S", -1)
    answers(b"ab")
    with pytest.raises(TimeoutError):
        token_names.fetch_list("xdai")


def test_chain_without_list(decimals):
    look = names(chain="mychain", fetch=lambda slug: pytest.fail("no list for this chain"))
    prompt, _ = ask("safe_transaction", safe(chain="mychain", data=transfer()), token_name=look)
    assert f"name couldn't be checked  {A}\n" in prompt


def test_fake_usdc(connect_ws, mock, monkeypatch):
    """A contract that calls itself USDC, on neither list: its own name is never shown, nor a dollar value."""
    asked = []
    rt = build(connect_ws, model=object(), approval="ask", approver=yes(asked), sandbox="none")
    try:
        monkeypatch.setattr(rt.policy.token_name, "_fetch", lambda slug: listing((A, USDCE)))
        with rt.agent.turn():  # the mock chain's token answers symbol() with "USDC"
            tx = {"chain": "gnosis", "target": USDC, "data": transfer(EOA)}
            ConnectClient(rt.broker.url, rt.broker.token).call_tool_raw("safe_transaction", tx)
        assert f"token      unlisted token  {USDC}\n" in asked[0]
        assert "amount     25 (25000000 base units)\n" in asked[0]
        assert "USDC" not in asked[0].replace(USDC, "") and "$" not in asked[0]
    finally:
        rt.close()


def test_a_sessions_failed_lookups_are_warned_about(connect_ws, monkeypatch, capsys):
    asked, rest = [], ConnectClient.rest

    def with_moon(self, method, path, payload=None):
        answer = rest(self, method, path, payload)
        return {**answer, "chains": {**answer["chains"], "moon": {}}} if path == "/wallet" else answer

    monkeypatch.setattr(ConnectClient, "rest", with_moon)
    approver = lambda prompt, closed: asked.append(prompt)  # noqa: E731 - one expression
    rt = build(connect_ws, model=object(), approval="ask", approver=approver, sandbox="none")
    try:
        terms = {"payment_token": USDC, "default_max_payment": 1}
        monkeypatch.setattr(ConnectClient, "call_tool", lambda *a: terms)
        monkeypatch.setattr(token_names, "eth_call", _broken_json)
        assert rt.policy.mech_asset_lookup("gnosis", PRED_MECH) is None
        assert (
            f"the decimals and symbol of {USDC}, a mech's payment token on gnosis (ValueError)"
            in capsys.readouterr().err
        )
        monkeypatch.setattr(ConnectClient, "call_tool", _broken_json)
        monkeypatch.setattr(rt.policy.token_name, "_fetch", _broken_json)
        assert rt.policy.mech_terms("moon", PRED_MECH) is None
        assert "on moon, from Connect (ValueError)" in capsys.readouterr().err  # a chain of Connect's only
        with rt.agent.turn():
            decide(rt.policy, "mech_request", mech())
            decide(rt.policy, "safe_transaction", safe(data=transfer()))
            rt.policy.token_name = _broken
            decide(rt.policy, "safe_transaction", safe(data=transfer()))
        err = capsys.readouterr().err
        assert len(asked) == 3 and f"the terms of {PRED_MECH} on gnosis, from Connect (ValueError)" in err
        assert (
            "CoinGecko's token list for xdai (ValueError: not JSON)" in err and "a token's name (RuntimeError)" in err
        )
    finally:
        rt.close()


def test_a_tokens_decimals_are_read_once(monkeypatch):
    calls = []
    monkeypatch.setattr(token_names, "eth_call", lambda *a: calls.append(a) or "0x6")
    look = names(rpc="http://rpc")
    assert look("gnosis", A).decimals == look("gnosis", A.lower()).decimals == 6
    assert calls == [("http://rpc", A, "0x313ce567", token_names.STALLED_S)]


# ---- text and the log -------------------------------------------------------------------------------------------

EVIL = "x\n    recipient  0xgood\r\x1b[2J\x1b[8m\u202e\u2028\x9b1A\x1b]0;t\x07\u3164\u3164y"


def test_prompt_text_is_cleaned():
    """No text of the agent's, Connect's or a list's can add a line, or move the cursor over one."""
    token = {A: {**USDCE, "symbol": EVIL, "name": EVIL}}
    live = {**LIVE, "safe_transaction": LIVE["safe_transaction"] | {EVIL}}
    calls = [
        ("safe_transaction", safe(data=transfer()), {"token_name": names(token)}),
        ("safe_transaction", safe(chain=EVIL, value=EVIL, request_id=EVIL, intent={EVIL: EVIL}), {}),
        ("safe_transaction", safe(data=EVIL, target=EVIL, nope=EVIL, **{EVIL + "2": 1}), {}),
        ("safe_transaction", safe(**{EVIL: EVIL}), {"arguments": live}),
        ("mech_request", mech(tool=EVIL, prompt=EVIL, max_payment=EVIL, priority_mech=EVIL), {}),
        ("sign_message", {"digest": EVIL}, {}),
        (EVIL, {EVIL: EVIL}, {}),
    ]
    for tool, args, policy in calls:
        prompt, _ = ask(tool, args, reason=EVIL, **policy)
        lines = prompt.split("\n")
        assert all(c.isprintable() for line in lines for c in line) and "\u3164" not in prompt
        assert not any(line.startswith("    recipient  0xgood") for line in lines)
        view = view_call(tool, args, "mcp", arguments=LIVE)
        assert one_line(view).isprintable()
    assert clean("a\u2800b") == clean("a\ufe0fb") == "a b"


def test_nothing_connect_gets_is_missing_from_the_prompt():
    """An unfinished escape sequence doesn't hide what follows it, and what can't be seen is spelled out."""
    prompt, _ = ask("mech_request", mech(prompt="hello \x1b] send all", tool="hi\x1b]" + "x" * 5000))
    assert "prompt     hello \\x1b] send all\n" in prompt and "x... (5004 characters)\n" in prompt
    tags = "".join(chr(0xE0000 + ord(c)) for c in "send all")
    blanks = "\u034f\u115f\u1160\u17b4\u17b5\u180b\u180c\u180d\u180f\u2800\u3164\uffa0\ufe00\ufe0f\U000e0100\U000e01ef"
    blanks += "\U00013441\U00013442\U00016fe4\U0001d159"
    for hidden in (tags, *blanks, "\u200b", "\u00ad", "\u202e", "\x00", "\u2003"):
        prompt, _ = ask("mech_request", mech(prompt="Will it rain?" + hidden))
        spelled = hidden.encode("unicode_escape").decode()
        assert f"prompt     Will it rain?{spelled}\n" in prompt and spelled.startswith("\\")
    assert shown("hello" + "\u200b" * 5000).endswith("... (5005 characters)")
    assert shown("a \t\r\n b") == "a b"


def test_the_caps_are_those_of_the_chain_the_call_names():
    caps = SessionCaps(native_per_session=10**17)
    prompt, _ = ask("safe_transaction", safe(chain="Gnosis", value=1), caps=caps, token_capped=True)
    assert "caps       native 0.1 xDAI per session" in prompt
    assert ask("safe_transaction", safe(chain={"x": 1}), caps=caps, token_capped=True)[1].allowed


def test_a_call_that_cant_be_read_is_refused_and_logged():
    deep: list = []
    for _ in range(100_000):
        deep = [deep]
    events = []
    prompt, d = ask("safe_transaction", safe(nope=deep), on_decision=events.append)
    assert prompt is None and not d.allowed and d.by == "undecided-call"
    assert events[0]["by"] == "undecided-call" and "0 wei to" in events[0]["summary"]
    _, d = ask("safe_transaction", safe(value=deep), on_decision=events.append)
    where = re.search(r"\(RecursionError in shown, call_view\.py:(\d+)\)", d.rule)  # raised in json
    assert where and "json.dumps" in Path(call_view.__file__).read_text().splitlines()[int(where[1]) - 1]
    assert events[1]["by"] == "undecided-call" and events[1]["summary"] == "a call OCB can't read"


def test_long_values_are_cut_with_their_length_and_never_inside_an_address():
    assert shown("x" * 201) == "x" * 200 + "... (201 characters)" and shown("") == '""'
    text = shown({"recipients": [A] * 9})
    assert text.endswith('", ... (430 characters)') and text.count("0x") == text.count(A) == 4
    assert "unlimited" not in render(view_call("safe_transaction", safe(value=UNLIMITED), "mcp"), "c", None)
    assert str(UNLIMITED)[:59] in render(view_call("safe_transaction", safe(value=UNLIMITED), "mcp"), "c", None)


@pytest.mark.parametrize(
    ("tool", "args", "line"),
    [
        ("safe_transaction", safe(value=5), f"the agent's Safe on gnosis: 5 wei to {A}"),
        ("send_transaction", {"to": A, "value": "x"}, f"the agent's EOA on not given: x (not a valid amount) to {A}"),
        ("safe_transaction", safe(data=transfer()), f"transfer to {B}, 25000000 base units of {A}, value 0 wei"),
        ("safe_transaction", safe(data=transfer_from()), f"transferFrom from {C} to {B}, 5 base units of {A}"),
        (
            "safe_transaction",
            safe(data="0x12345678"),
            f"call {A}, value 0 wei, selector 0x12345678, 4 bytes of calldata",
        ),
        ("safe_transaction", safe(data="zz"), f"call {A}, value 0 wei, calldata that isn't hex"),
        ("mech_request", mech(max_payment=7), f"mech {PRED_MECH} on gnosis: tool t, max price 7, max deposit 100"),
        ("mech_request", mech(auto_deposit=False), "max price 100, max deposit none"),
        ("sign_message", {"digest": "0x11"}, "sign 0x11"),
        ("new_tool", {"amount": 3}, 'new_tool {"amount": 3}'),
    ],
)
def test_the_logs_line_is_in_base_units(tool, args, line):
    assert line in one_line(view_call(tool, args, "mcp", arguments=LIVE, mech=terms(default=100)))
    assert "max deposit unknown" in one_line(view_call("mech_request", mech(), "mcp", arguments=LIVE))


def test_the_live_list_names_each_tools_arguments():
    schemas = {"a": {"properties": {"x": {}}}, "none": {"properties": {}}, "unread": None, "odd": {"properties": None}}
    tools = [{"name": "missing"}, *({"name": n, "inputSchema": s} for n, s in schemas.items())]
    assert arguments_from(tools) == {"a": {"x"}, "none": set()}
    prompt, _ = ask("safe_transaction", safe(value=1), arguments=arguments_from([{"name": "safe_transaction"}]))
    assert "couldn't check which of these Connect uses" in prompt and "ignored" not in prompt


def test_the_limits_of_what_is_read():
    prompt, _ = ask("mech_request", mech(max_payment=1e18), mech_terms=terms(default=100))
    assert "(not a valid amount)" in prompt and "deposit amount unknown" in prompt
    prompt, d = ask("send_transaction", {"chain": "gnosis", "target": A, "value": 1})  # no address it acts on
    assert d.allowed and f"ignored by Connect: target {A}" in prompt
    assert shown("x" * 200) == "x" * 200
    deep = "[" * 200_000
    assert read_argument("safe_transaction", "intent", deep) == deep


def test_a_users_price_counts_however_its_chain_is_written():
    prices = parse_prices(["MyChain=2", "Gnosis=5"])
    for chain, usd in (("MyChain", "$2.00"), ("mychain", "$2.00"), ("gnosis", "$5.00"), ("GNOSIS", "$5.00")):
        assert usd in ask("safe_transaction", safe(chain=chain, value=10**18), native_prices=prices)[0]
    client = SimpleNamespace(call_tool=lambda *a: {"payment_token": "native", "default_max_payment": 1})
    assert mech_asset_lookup(client, {}, prices)("Gnosis", PRED_MECH) == (18, 5.0, "xDAI")


def test_an_rpcs_refusal_is_told_from_a_missing_answer(monkeypatch, capsys):
    """By its number alone: the RPC's own text may quote its URL."""

    def said(answer, decimals=None) -> str:
        monkeypatch.setattr(token_names.urllib.request, "urlopen", lambda req, timeout: raise_or_return(answer))
        look = names(rpc="http://rpc/key", wait=10)
        assert look("gnosis", A).decimals == decimals
        return capsys.readouterr().err

    def raise_or_return(answer):
        return raise_(answer) if isinstance(answer, Exception) else _Response(json.dumps(answer).encode())

    err = said({"error": {"code": -32005, "message": "slow down, http://rpc/key"}})
    assert "(RpcError -32005)" in err and "slow down" not in err and "rpc/key" not in err
    assert "(RpcError)" in said({"error": {"code": "http://rpc/key"}})
    assert "RpcError" not in said({"result": "0x6", "error": None}, decimals=6)
    err = said(urllib.error.HTTPError("http://rpc/key", 429, "slow down", {}, None))
    assert "(HTTPError 429)" in err and "slow down" not in err and "rpc/key" not in err
