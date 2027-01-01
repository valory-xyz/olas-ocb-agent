"""The approval prompt against the released Connect: what it says is what Connect signs, or its mech sender gets.

Connect signs with a key it makes for the test. A stand-in for the chain takes what is signed; nothing is sent.

Run by scripts/check_released_connect.sh, not with the normal suite.
"""

import functools
import inspect
import json
import re
import socket
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import connect.testing
import pytest
import uvicorn
from connect import mech_allowances, switches
from connect.mech import MechService
from connect.mech_allowances import deposit_cap
from connect.mech_budget import DEFAULT_MAX_PAYMENT
from connect.mech_types import (
    MechDeliveryFailed,
    MechDepositUnknown,
    MechNoTimeLeft,
    PricedMech,
    answer_lost,
    not_bought,
    nothing_to_replay,
    refusal,
    spend_uncertain,
    time_left,
)
from connect.signer import Signer, SignerError
from connect.signer_errors import SendUnknown, send_failure
from connect.simulate import NATIVE_LOG_ADDRESS
from connect.simulate import TRANSFER as TRANSFER_EVENT
from connect.texts import MINED_REVERT, tool_failed
from eth_abi import decode
from eth_account import Account
from eth_account.typed_transactions import TypedTransaction
from eth_keys import keys
from hexbytes import HexBytes
from mech_client.infrastructure.config.payment_config import PaymentType
from mech_client.nonces import RULE_REQUEST_REJECTED, NonceRefused
from mech_client.services import marketplace_service
from mech_client.services.marketplace_service import MarketplaceService
from policy_calls import transfer, transfer_from, wait_until, word, yes

from olas_ocb_agent.broker import (
    MECH_DEPOSIT_WORDS,
    Broker,
    mech_deposited,
    mech_paid,
    reverted_tx,
    send_failed,
    send_unknown,
    unworded,
)
from olas_ocb_agent.call_view import HIDDEN, REST_ARGUMENTS, MechTerms, TokenName, view_call
from olas_ocb_agent.caps import SessionCaps
from olas_ocb_agent.connect_client import ConnectClient, ConnectError
from olas_ocb_agent.policy import REST_VALUE_ROUTES, VALUE_TOOLS, Policy, arguments_from, read_only_from
from olas_ocb_agent.token_names import known_table

A, B, C, SAFE = ("0x" + pair * 20 for pair in ("aB", "cd", "e1", "5a"))
CHAIN_ID = 100  # Gnosis
DIGEST = "0x" + "11" * 32
TERMS = MechTerms("native", 10**17)
SESSION = "connect-2b1f6c1e-5d0a-4c57-9f5e-0a1b2c3d4e5f"  # in the form Connect mints them
RECORDED = "recorded, not sent"


TRANSFER = transfer(B, 25).removeprefix("0x")
TRANSFER_FROM = transfer_from(C, B, 7).removeprefix("0x")

VALUES = [
    0,
    7,
    "7",
    "0x10",
    5.0,
    2.0**53,
    1e18,
    1.5,
    -1,
    "-1",
    "1e18",
    "ten",
    " 5 ",
    "+5",
    "1_000",
    True,
    None,
    "",
    2**256,
]
DATA = [
    "0x",
    "",
    None,
    TRANSFER,
    "0x" + TRANSFER,
    "0X" + TRANSFER.upper(),
    "0x" + TRANSFER_FROM,
    "0xabcd",
    "0xzz",
    "0x1",
    " ab",
]
REQUEST_IDS = ["r1", "", None, "null", " null ", '"r1"', "5", "true", "[1]", "{}"]
SEND = {"chain": ["gnosis", "Gnosis", "nowhere"], "value": VALUES, "data": DATA, "request_id": REQUEST_IDS}
INTENT = [{"recipients": [A]}, None, json.dumps({"recipients": [A]}), "null", "[]", "{"]
# every argument Connect takes, by surface and tool, with the values to try
CASES = {
    ("mcp", "safe_transaction"): {
        **SEND,
        "target": [A, A.lower(), "", None, "0x12"],
        "to": [B, ""],  # given alone: another name for target
        "intent": INTENT,
        "operation": [0, 1, 1.0, 2],
        "payload_id": ["preflight", "unknown"],
    },
    ("mcp", "send_transaction"): {**SEND, "to": [B, "", None, "0x12"]},
    ("mcp", "sign_message"): {"digest": [DIGEST, DIGEST[2:], "0x11", ""]},
    ("mcp", "mech_request"): {
        "prompt": ["will it rain?", "null", "[]"],
        "tool": ["a-tool", "null"],
        "chain": ["gnosis", '"gnosis"', "true"],
        "priority_mech": [B, "null"],
        "auto_deposit": [True, False, None],
        "timeout": [30],
        "max_payment": [None, "", *(v for v in VALUES if v not in (None, ""))],
        "request_id": REQUEST_IDS,
        "session_id": [SESSION, "null"],
    },
    ("rest", "safe_transaction"): {
        **SEND,
        "target": [A, A[2:], "0X" + A[2:], "0x12"],
        "intent": INTENT,
        "payload_id": ["preflight", "unknown"],
        "gas": [90_000],
        "wait_for_receipt": [True, False],
        "timeout": [3],
        "action_id": ["a1"],
    },
    ("rest", "sign_message"): {"digest": [DIGEST, "0x11"]},
}
BASE = {
    "safe_transaction": {"chain": "gnosis", "target": A},
    "send_transaction": {"chain": "gnosis", "to": A},
    "sign_message": {"digest": DIGEST},
    "mech_request": {"chain": "gnosis", "priority_mech": A, "prompt": "p", "tool": "t"},
}


# execTransaction's: to, value, data, operation, the gas refund (5), signatures
EXEC_SELECTOR = "6a761202"
EXEC_TYPES = ["address", "uint256", "bytes", "uint8", *["uint256"] * 3, *["address"] * 2, "bytes"]
BLOCK = {"number": "0x1", "timestamp": "0x1", "baseFeePerGas": "0x1"}


def simulated(call) -> dict:
    """A simulated call that succeeds and moves its own value."""
    moved = {
        "address": NATIVE_LOG_ADDRESS,
        "topics": [TRANSFER_EVENT, *("0x" + word(call[end]) for end in ("from", "to"))],
        "data": "0x" + word(int(call.get("value", "0x0"), 16)),
    }
    return {"status": "0x1", "gasUsed": "0x1", "returnData": "0x" + word(0), "logs": [moved]}


def chain_stand_in(signed):
    """An RPC that keeps each signed transaction in `signed` and answers that it wasn't taken."""

    answers = {
        "eth_chainId": hex(CHAIN_ID),
        "eth_getCode": "0x",
        "eth_getBlockByNumber": BLOCK,
        "eth_call": "0x" + word(1),
    }

    def rpc(method, params):
        if method == "eth_sendRawTransaction":
            signed.append(HexBytes(params[0]))
            return {"jsonrpc": "2.0", "id": 1, "error": {"code": -32000, "message": RECORDED}}
        if method == "eth_simulateV1":
            result = [{"calls": [simulated(call) for call in params[0]["blockStateCalls"][0]["calls"]]}]
        else:
            result = answers.get(method, "0x1")
        return {"jsonrpc": "2.0", "id": 1, "result": result}

    return rpc


@pytest.fixture(scope="module")
def rig():
    """The released Connect behind OCB's broker, with stand-ins for its mech sender and the chain."""
    recorded, signed, decisions = [], [], []

    def recorder(kind, original):
        def record(self, *args, **kwargs):
            recorded.append((kind, args, kwargs))
            if kind == "mech":
                raise SignerError(RECORDED)
            return original(self, *args, **kwargs)

        return record

    patch = pytest.MonkeyPatch()
    mech_request = MechService.request
    for owner, name, kind in [
        (Signer, "send", "eoa"),
        (Signer, "send_via_safe", "safe"),
        (Signer, "sign_digest", "digest"),
        (MechService, "request", "mech"),
    ]:
        assert callable(getattr(owner, name))
        patch.setattr(owner, name, recorder(kind, getattr(owner, name)))
    patch.setattr(connect.testing, "TEST_INTERFACE", switches.PRODUCTION)  # as released, not Connect's test settings

    rpc = chain_stand_in(signed)
    chain = connect.testing.chain("gnosis", "http://127.0.0.1:1", CHAIN_ID, SAFE, "xDAI", transport=rpc)
    app = connect.testing.build(chains=[chain])
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app.server, log_level="error"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
    thread.start()
    wait_until(lambda: server.started, "Connect's server didn't start", seconds=30)
    upstream = ConnectClient(f"http://127.0.0.1:{listener.getsockname()[1]}/mcp/", app.token)
    tools = upstream.list_tools()
    policy = Policy(
        caps=SessionCaps(allow_sign_message=True),
        approver=yes([]),
        arguments=arguments_from(tools),
        read_only=read_only_from(tools),
        token_name=lambda chain, address: TokenName("listed", address, "TKN", "Token", 0),
        mech_terms=lambda chain, mech: TERMS,
    )
    check = policy.check
    policy.check = lambda *a, **kw: decisions.append(check(*a, **kw)) or decisions[-1]
    broker = Broker(upstream, policy).start()
    policy.begin_turn()
    yield SimpleNamespace(
        tools=tools,
        upstream=upstream,
        policy=policy,
        broker=broker,
        mech_request=mech_request,
        client=ConnectClient(broker.url, broker.token),
        signer=app.signer.address,
        recorded=recorded,
        signed=signed,
        decisions=decisions,
    )
    broker.stop()
    server.should_exit = True
    thread.join(10)
    patch.undo()


def route(tool: str) -> str:
    """The script route of a value tool."""
    return next(r for r, t in REST_VALUE_ROUTES.items() if t == tool)


def ask(rig, surface, tool, args):
    """(OCB's decision, what Connect's sender got or None, Connect's answer)."""
    rig.recorded.clear(), rig.signed.clear(), rig.decisions.clear(), rig.policy.approved.clear()
    try:
        if surface == "mcp":
            answer = json.dumps(rig.client.call_tool_raw(tool, args))
        else:
            answer = json.dumps(rig.client.rest("POST", route(tool), args))
    except ConnectError as e:
        answer = str(e)
    assert len(rig.decisions) == 1 and len(rig.recorded) <= 1 and len(rig.signed) <= 1
    return rig.decisions[0], (rig.recorded or [None])[0], answer


def got(record) -> dict:
    """What Connect's sender was called with, in one form for every sender."""
    kind, args, kw = record
    if kind == "digest":
        return {"kind": kind, "digest": bytes(args[0]).hex()}
    if kind == "mech":
        named = {k: kw[k] for k in ("chain", "priority_mech", "auto_deposit", "timeout", "request_id", "session_id")}
        return {"kind": kind, "prompt": args[0], "tool": args[1], "max_payment": kw["max_payment"], **named}
    data = kw["data"].lower().removeprefix("0x")
    sent = {"kind": kind, "chain": args[0], "address": args[1], "value": kw["value"], "data": data}
    return sent | {k: kw.get(k) or None for k in ("request_id", "intent", "gas", "operation")}


def says(view) -> dict:
    """The same, as the prompt's view has it."""
    used = view.used
    if view.kind == "digest":
        return {"kind": "digest", "digest": used["digest"].removeprefix("0x")}
    if view.kind == "mech":
        given = {k: used.get(k) for k in ("chain", "priority_mech", "prompt", "tool", "request_id", "session_id")}
        deposit = used.get("auto_deposit") is not False
        return {"kind": "mech", **given, "auto_deposit": deposit, "timeout": used.get("timeout", 300)}
    kind, key = ("safe", "target") if view.tool == "safe_transaction" else ("eoa", "to")
    sent = {"kind": kind, "chain": used["chain"], "address": used[key], "value": view.coin, "data": view.calldata}
    return sent | {k: used.get(k) or None for k in ("request_id", "intent", "gas", "operation")}


def signed_call(rig) -> dict:
    """The call in the one transaction Connect signed; for the safe, the call the safe makes."""
    (raw,) = rig.signed
    assert Account.recover_transaction(raw) == rig.signer
    tx = TypedTransaction.from_bytes(raw).as_dict()
    to, value, data, operation = "0x" + tx["to"].hex(), tx["value"], HexBytes(tx["data"]), 0
    via_safe = to == SAFE.lower()
    if via_safe:
        assert value == 0 and data[:4] == bytes.fromhex(EXEC_SELECTOR)
        to, value, data, operation, *gas_refund, _ = decode(EXEC_TYPES, data[4:])
        assert gas_refund == [0, 0, 0, "0x" + "0" * 40, "0x" + "0" * 40]
    call = {"chain": tx["chainId"], "to": to.lower(), "value": value, "data": data.hex().removeprefix("0x")}
    return call | {"operation": operation, "gas": tx["gas"], "via_safe": via_safe}


def check_signed(rig, view, answer):
    """What Connect signed is what the prompt's view says."""
    said = says(view)
    if view.kind == "digest":
        *rs, v = HexBytes(re.search(r"0x[0-9a-f]{130}", answer)[0])
        signature = keys.Signature(bytes([*rs, v - 27]))
        key = signature.recover_public_key_from_msg_hash(bytes.fromhex(said["digest"]))
        assert key.to_checksum_address() == rig.signer
        return
    call = signed_call(rig)
    assert said["gas"] in (None, call.pop("gas"))
    to = "0x" + said["address"].lower().removeprefix("0x")
    sent = {"chain": CHAIN_ID, "to": to, "value": said["value"], "data": said["data"]}
    assert call == sent | {"operation": said["operation"] or 0, "via_safe": said["kind"] == "safe"}


# what Connect refuses before its signer or its mech sender, by surface and argument; everything else reaches them
BAD_AMOUNTS = [1e18, 1.5, -1, "-1", "1e18", "ten", " 5 ", "+5", "1_000", True, 2**256]
BAD_DATA = [None, "0X" + TRANSFER.upper(), "0xzz", "0x1", " ab"]
REFUSED = {
    ("mcp", "value"): BAD_AMOUNTS,
    ("mcp", "max_payment"): BAD_AMOUNTS,
    ("mcp", "data"): BAD_DATA,
    ("mcp", "request_id"): ["[1]", "{}"],
    ("mcp", "target"): ["", None, "0x12"],
    ("mcp", "to"): ["", None, "0x12"],
    ("mcp", "intent"): ["[]", "{"],
    ("mcp", "operation"): [2],
    ("mcp", "payload_id"): ["unknown"],
    ("mcp", "digest"): [""],
    ("mcp", "priority_mech"): ["null"],
    ("mcp", "auto_deposit"): [None],
    ("rest", "value"): [1.5, -1, "-1", "1e18", "ten", None, "", 2**256],
    ("rest", "data"): [None],
    ("rest", "intent"): [json.dumps({"recipients": [A]}), "null", "[]", "{"],
    ("rest", "payload_id"): ["unknown"],
}
# what reaches Connect's signer and is refused there; everything else that reaches it is signed
UNSIGNED = [
    ("chain", "nowhere"),
    ("operation", 1),
    *(("data", bad) for bad in ("0xzz", "0x1", " ab")),
    ("target", "0x12"),
    ("digest", "0x11"),
]


CALLS = [
    pytest.param(surface, tool, name, value, id=f"{surface}-{tool}-{name}-{i}")
    for (surface, tool), arguments in CASES.items()
    for name, values in arguments.items()
    for i, value in enumerate(values)
]


@pytest.mark.parametrize(("surface", "tool", "name", "value"), CALLS)
def test_prompt_matches_connect(rig, surface, tool, name, value):
    args = BASE[tool] | {name: value}
    if (tool, name) == ("safe_transaction", "to"):
        del args["target"]
    if value == "preflight":  # an id Connect gave for this very call
        checked = rig.upstream.call_tool("preflight_transaction", {**BASE[tool], "value": 7, "data": "0xabcd"})
        args |= {"value": 7, "data": "0xabcd", name: checked["payload_id"]}
    d, record, answer = ask(rig, surface, tool, args)
    assert d.by == "user" and d.view.args_checked and not d.view.ignored and not d.view.unknown
    refused = value in REFUSED.get((surface, name), [])
    assert (record is None) == refused, answer
    if record is None:
        assert not rig.signed and RECORDED not in answer
        # Connect refused it. An amount it refuses is never shown as one that could be sent
        if name == "value":
            assert d.view.coin is None and "not a valid amount" in d.prompt
        if name == "max_payment":
            assert d.view.max_price is None and "not a valid amount" in d.prompt
        return
    sent = got(record)
    if sent["kind"] == "mech":
        payment = sent.pop("max_payment")  # None: Connect's default. An empty one reaches it as 0, less than we show
        assert payment == d.view.max_price or (args.get("max_payment") in (None, "") and not payment)
        assert d.view.max_price is not None
    if name == "data" and d.view.calldata is None:  # not hex: shown as given, and Connect's signer gets it as given
        assert "(not plain hex)" in d.prompt and sent.pop("data") == value.lower().removeprefix("0x")
        assert {k: v for k, v in says(d.view).items() if k != "data"} == sent
    else:
        assert says(d.view) == sent
    if (name, value) in UNSIGNED:
        assert not rig.signed and "signature" not in answer
    elif sent["kind"] != "mech":
        check_signed(rig, d.view, answer)
    if name == "data" and value and value[-8:] == TRANSFER[-8:]:
        assert (d.view.kind, d.view.recipient, d.view.amount, d.view.token.address) == ("transfer", B, 25, A)
    if name == "data" and value and value[-8:] == TRANSFER_FROM[-8:]:
        assert (d.view.kind, d.view.owner, d.view.recipient, d.view.amount) == ("transferFrom", C, B, 7)


@pytest.mark.parametrize("surface", ["mcp", "rest"])
@pytest.mark.parametrize(
    ("data", "amount"),
    [
        (TRANSFER, 25),
        (TRANSFER + "00", 25),
        (TRANSFER.replace("a9059cbb0", "a9059cbb1"), 25),
        (transfer(B, 10**18).removeprefix("0x")[:-4], 10**18),
    ],
)
@pytest.mark.parametrize("target", [A, A[2:]])
def test_an_odd_transfer_that_connect_signs_names_its_recipient(rig, surface, data, amount, target):
    args = BASE["safe_transaction"] | {"target": target, "data": "0x" + data}
    d, record, answer = ask(rig, surface, "safe_transaction", args)
    if target != A and surface == "mcp":
        assert record is None and not rig.signed
        return
    check_signed(rig, d.view, answer)
    assert (d.view.recipient, d.view.amount, d.view.token.address) == (B, amount, A)
    assert ("warning" in d.prompt) == (data != TRANSFER)


@pytest.mark.parametrize("tool", ["safe_transaction", "send_transaction", "mech_request"])
@pytest.mark.parametrize("request_id", REQUEST_IDS)
def test_a_repeat_goes_unasked_only_with_an_id_connect_reads(rig, tool, request_id):
    args = BASE[tool] | {"request_id": request_id}
    _, record, _ = ask(rig, "mcp", tool, args)
    rig.policy.sent(tool, args)
    repeat = rig.policy.check(tool, args, turn=rig.policy.current_turn(), surface="mcp")
    if request_id == "r1":
        assert repeat.by == "approved-before"
    if repeat.by == "approved-before" and record:
        assert got(record)["request_id"] == request_id
    else:
        assert repeat.by == "user"


def test_a_mech_request_that_was_or_may_have_been_paid_is_recognised():
    """By the words of Connect's own errors; one that says nothing was paid isn't."""
    paid = [
        MechDeliveryFailed({"request_ids": ["1"], "failed_runs": {"1": {"error": "x"}}}, "gnosis", A),
        answer_lost(RuntimeError("reset"), "1", "a request", ""),
        spend_uncertain("r1", {"error": "reset"}),
    ]
    assert [mech_paid("mech_request", str(e)) for e in paid] == [True] * 3
    assert all(send_unknown(str(e)) for e in (MechDepositUnknown(DIGEST), *(SendUnknown(DIGEST, h) for h in (0, 1))))
    nothing = str(nothing_to_replay("r1"))
    assert not (
        mech_paid("mech_request", nothing) or send_unknown(nothing) or mech_deposited("mech_request", {}, nothing)
    )


@pytest.mark.parametrize("tool", sorted(VALUE_TOOLS))
def test_an_error_after_a_send_is_recognised(tool):
    """Connect's fixed answer to a failure it has no words for, and its answers to a mined revert and an RPC's failure."""
    assert unworded(tool, tool_failed(tool))
    sends = tool in ("safe_transaction", "send_transaction")
    assert send_failed(tool, send_failure(ValueError("not JSON"), knows_hash=lambda: False)) == sends
    assert reverted_tx(tool, MINED_REVERT(DIGEST, "no")) == (DIGEST if sends else None)


def test_a_mech_request_refused_after_a_deposit_is_recognised():
    """With `auto_deposit` false, only where Connect's words name a deposit or its token approval."""
    # these two are raised deep in the exchange with the mech, and in the deposit: only their words are checked
    assert MECH_DEPOSIT_WORDS[1] in inspect.getsource(marketplace_service)
    assert MECH_DEPOSIT_WORDS[2] in inspect.getsource(mech_allowances)

    def out_of_time(deposited: int) -> str:
        with pytest.raises(MechNoTimeLeft) as e:
            time_left(time.monotonic(), 1, MagicMock(), MagicMock(prefunded=SimpleNamespace(amount=deposited)))
        return str(e.value)

    prepaid, unseen = out_of_time(5), out_of_time(0)  # it may not see the deposit it made
    assert mech_deposited("mech_request", {"auto_deposit": False}, prepaid)
    rejected = refusal(NonceRefused(RULE_REQUEST_REJECTED, "no"), "")
    failed = [not_bought(RuntimeError("x"), "a request", posted=posted, note="") for posted in (False, True)]
    for text in map(str, (prepaid, unseen, rejected, *failed)):
        assert mech_deposited("mech_request", {}, text) and not mech_paid("mech_request", text)
    assert not any(mech_deposited("mech_request", {"auto_deposit": False}, str(e)) for e in (unseen, rejected, *failed))


def test_a_mech_request_that_fails_on_its_way_is_told_by_connects_words(rig, monkeypatch):
    """Through Connect's own request, with mech-client failing under it: before the send, then in it."""

    async def broken(self, *args, **kwargs):
        raise RuntimeError("boom")

    def said() -> str:
        return rig.client.call_tool_raw("mech_request", BASE["mech_request"])["content"][0]["text"]

    lookup = socket.getaddrinfo

    def local_only(host, *args, **kwargs):  # else mech-client finds public endpoints for the chain, and asks them
        if host not in ("127.0.0.1", "localhost"):
            raise socket.gaierror(f"no lookup of {host} in a test")
        return lookup(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", local_only)
    on_chain = functools.partialmethod(rig.mech_request, legacy_on_chain=True)  # needs no mech to answer
    monkeypatch.setattr(MechService, "request", on_chain)
    info = marketplace_service.MechInfo(A, 1, PaymentType.NATIVE, 1)
    monkeypatch.setattr(MarketplaceService, "mech_info", lambda self, mech: info)
    monkeypatch.setattr(MarketplaceService, "send_request", broken)
    assert mech_deposited("mech_request", {}, text := said()) and "marketplace nonce" in text
    contract = MagicMock()
    contract.functions.mapNonces.return_value.call.return_value = 0
    monkeypatch.setattr(MarketplaceService, "marketplace_contract", lambda self: contract)
    assert mech_paid("mech_request", said())


def test_a_failed_delivery_is_remembered_and_counted(rig, monkeypatch):
    """Connect sends data beside this error's text."""
    failed = MechDeliveryFailed({"request_ids": ["1"], "failed_runs": {"1": {"error": "x"}}, "payment": 5}, "gnosis", A)
    monkeypatch.setattr(MechService, "request", MagicMock(side_effect=failed))
    args, before = BASE["mech_request"] | {"request_id": "r1"}, rig.broker.value_sends
    rig.decisions.clear(), rig.policy.approved.clear()
    answers = [rig.client.call_tool_raw("mech_request", args) for _ in range(2)]
    assert all(a["isError"] and a["structuredContent"] for a in answers)
    assert [d.by for d in rig.decisions] == ["user", "approved-before"] and rig.broker.value_sends == before + 2


def test_a_mech_request_without_a_chain_is_refused(rig):
    """Connect would pick one itself."""
    for chain in ("null", None, ""):
        d, record, _ = ask(rig, "mcp", "mech_request", BASE["mech_request"] | {"chain": chain})
        assert d.by == "missing-chain" and record is None


def test_every_argument_has_a_case(rig):
    """A value tool or an argument Connect adds fails here until it has a case."""
    value_tools = {t["name"] for t in rig.tools} - rig.policy.read_only
    assert value_tools == VALUE_TOOLS == {tool for surface, tool in CASES if surface == "mcp"}
    for (surface, tool), cases in CASES.items():
        live = rig.policy.arguments[tool] | HIDDEN.get(tool, set()) if surface == "mcp" else REST_ARGUMENTS[tool]
        assert set(cases) == live, (surface, tool)


@pytest.mark.parametrize("tool", sorted(REST_ARGUMENTS))
def test_the_script_routes_take_what_ocb_says(rig, tool):
    """Connect names what a route takes when it refuses an argument; OCB says that it doesn't know the same ones."""
    args = BASE[tool]
    with pytest.raises(ConnectError) as refused:
        rig.upstream.rest("POST", route(tool), args | {"nope": 1})
    takes = re.search(r"this call takes ([a-z_, ]+)", str(refused.value))
    assert takes, f"Connect's refusal no longer names the arguments: {refused.value}"
    assert set(takes[1].split(", ")) == REST_ARGUMENTS[tool]
    d, record, _ = ask(rig, "rest", tool, args | {"nope": 1})
    assert d.by == "user" and "OCB doesn't know these" in d.prompt and record is None


@pytest.mark.parametrize("tool", sorted(VALUE_TOOLS))
def test_an_ignored_argument_changes_nothing(rig, tool):
    args = BASE[tool]
    _, plain, _ = ask(rig, "mcp", tool, args)
    d, record, _ = ask(rig, "mcp", tool, args | {"nope": 1})
    assert d.view.ignored == {"nope": 1} and "ignored by Connect: nope 1" in d.prompt
    assert got(record) == got(plain)


def test_connect_sends_to_the_target_when_to_differs(rig):
    """The address OCB calls ignored is the one Connect ignores; OCB refuses the call before asking."""
    args = BASE["safe_transaction"] | {"to": B}
    rig.signed.clear()
    with pytest.raises(ConnectError):
        rig.upstream.call_tool("safe_transaction", args)
    call = signed_call(rig)
    assert call["via_safe"] and call["to"] == A.lower()
    d, record, _ = ask(rig, "mcp", "safe_transaction", args)
    assert d.by == "second-address" and record is None


@pytest.mark.parametrize("kind", list(DEFAULT_MAX_PAYMENT))
def test_the_deposit_shown_is_never_below_connects(kind):
    default = DEFAULT_MAX_PAYMENT[kind]
    for given in (None, 1, default // 2, default, default * 3, default * 50):
        args = BASE["mech_request"] | ({} if given is None else {"max_payment": given})
        view = view_call("mech_request", args, "mcp", mech=lambda chain, mech: MechTerms("native", default))
        limit = default if given is None else given
        for rate in {1, limit // 20 or 1, limit // 2 or 1, limit}:  # Connect refuses a price above max_payment
            priced = PricedMech(mech=A, service_id=1, rate=rate, payment_type=kind.value)
            assert deposit_cap(priced, limit) <= view.max_deposit


def test_known_tokens_shape(rig):
    """Connect's own table of tokens, where a release has one: every entry must be one OCB can use."""
    for chain in rig.upstream.rest("GET", "/wallet")["chains"].values():
        known = chain.get("known_tokens")
        if known is not None:
            assert isinstance(known, dict) and len(known_table(chain)) == len(known)
            assert all(isinstance(t["usd_stable"], bool) for t in known.values())
