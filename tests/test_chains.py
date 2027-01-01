"""Multi-chain: chain data, asset resolution and refusals on unknown chains (the suite on every chain is in
OnchainBench)."""

import pytest
from mock_connect.server import DEAR_MECH, PRED_MECH, USDC, MockConnect, MockState, chain_profile
from policy_calls import decide, raise_

from olas_ocb_agent import cli, runtime
from olas_ocb_agent.chains import CHAT_MECHS, OLAS_EVM_CHAINS, native_usd, parse_prices
from olas_ocb_agent.connect_client import ConnectClient, ConnectError
from olas_ocb_agent.model import ScriptedModel
from olas_ocb_agent.policy import Policy
from olas_ocb_agent.runtime import _decode_symbol, build, mech_asset_lookup
from olas_ocb_agent.token_names import RpcError, Warnings

# ---- chain data ------------------------------------------------------------------


def test_chain_data_and_overrides():
    assert set(OLAS_EVM_CHAINS) == {
        "ethereum",
        "gnosis",
        "polygon",
        "arbitrum",
        "optimism",
        "base",
        "celo",
        "mode",
        "robinhood",
    }
    assert native_usd("gnosis") == 1.0 and native_usd("nope") is None
    assert native_usd("nope", {"nope": 2.5}) == 2.5 and native_usd("base", {"base": 1.0}) == 1.0
    assert parse_prices(["a=1.5", " b = 2"]) == {"a": 1.5, "b": 2.0} and parse_prices(None) == {}
    with pytest.raises(ValueError):
        parse_prices(["no-equals"])


def test_any_evm_chain_with_a_user_price():
    """A chain outside the table: its calls pass the policy (Connect caps them); the prompt prices them only with a
    user's price."""
    tx = {"target": "0x" + "ab" * 20, "value": 10**16, "chain": "mychain"}
    assert decide(Policy(mode="auto"), "safe_transaction", tx).allowed
    shown = []

    def ask(prompt, closed):
        shown.append(prompt)
        return False

    decide(Policy(mode="ask", approver=ask, native_prices={"mychain": 2.0}), "safe_transaction", tx)
    decide(Policy(mode="ask", approver=ask), "safe_transaction", tx)
    assert "0.01 native (about $0.02)\n" in shown[0] and "0.01 native\n" in shown[1]


def test_mech_requests_need_no_named_mech_in_the_broker():
    """In 'auto' a mech request needn't name its chain, its mech or a max_payment for the policy (Connect requires a
    max_payment under a mech session cap)."""
    req = {"prompt": "q", "tool": "t", "max_payment": 10**6, "chain": "ethereum"}
    assert decide(Policy(mode="auto"), "mech_request", req).allowed
    assert decide(Policy(mode="auto"), "mech_request", {"prompt": "q", "tool": "t"}).allowed


# ---- runtime's token lookup ----------------------------------------------------------


def test_mech_asset_lookup_native_token_and_failures(monkeypatch):
    m = MockConnect(MockState(chain="base"))  # base: mechs paid in the mock USDC
    try:
        c = ConnectClient(m.url, m.token)
        chains = c.rest("GET", "/wallet")["chains"]
        look = mech_asset_lookup(c, chains, {})
        assert look("base", PRED_MECH) == (6, 1.0, "USDC")  # USDC: decimals and symbol read via the mock RPC
        assert look("base", PRED_MECH.upper().replace("X", "x")) == (6, 1.0, "USDC")  # cached, case-insensitive
        assert look("base", "0x" + "99" * 20) is None  # unknown mech: Connect refuses
        said = []
        warn = lambda what, why: said.append(why)  # noqa: E731 - one expression
        assert mech_asset_lookup(c, {}, {}, warn)("base", PRED_MECH) is None
        assert said.pop() == "Connect names no RPC for that chain"
        bad = {"base": {"rpc": m.url.removesuffix("/mcp/") + "/rpc"}}
        m.s.mechs[PRED_MECH]["price"] = 1
        rpc = m.rpc
        look = mech_asset_lookup(c, bad, {}, warn)
        monkeypatch.setattr(m, "rpc", lambda req: {"jsonrpc": "2.0", "id": 1, "error": {}})
        assert look("base", PRED_MECH) is None and isinstance(said[0], RpcError)  # RPC can't answer
        monkeypatch.setattr(m, "rpc", rpc)
        assert look("base", PRED_MECH) == (6, 1.0, "USDC") and len(said) == 1  # tried again
        call_tool, answers = c.call_tool, [ConnectError("down")]
        monkeypatch.setattr(c, "call_tool", lambda *a: raise_(answers.pop()) if answers else call_tool(*a))
        look = mech_asset_lookup(c, bad, {}, warn)
        assert look("base", PRED_MECH) is None and isinstance(said[1], ConnectError)
        assert look("base", PRED_MECH) == (6, 1.0, "USDC")
        monkeypatch.setattr(c, "call_tool", lambda *a: {"payment_token": None, "default_max_payment": 5})
        look = mech_asset_lookup(c, bad, {}, lambda what, why: said.append((what, why)))
        assert look("base", PRED_MECH) is None
        assert said[2] == (f"what {PRED_MECH} on base is paid in", "Connect names no valid token")
    finally:
        m.stop()
    g = MockConnect(MockState())  # gnosis: native xDAI
    try:
        c = ConnectClient(g.url, g.token)
        assert mech_asset_lookup(c, {}, {})("gnosis", PRED_MECH) == (18, 1.0, "xDAI")
    finally:
        g.stop()
    assert _decode_symbol("0x" + b"WXDAI".hex().ljust(64, "0")) == "WXDAI"  # bytes32-style symbol


def test_a_payment_without_a_price_is_said_with_its_chain(monkeypatch, capsys):
    c = ConnectClient("http://unused", "t")
    token = {"value": "native"}
    monkeypatch.setattr(c, "call_tool", lambda *a: {"payment_token": token["value"], "default_max_payment": 5})
    look = mech_asset_lookup(c, {}, {"sun": 2.0}, Warnings())
    assert look("moon", PRED_MECH) == (18, None, "native") and look("sun", PRED_MECH) == (18, 2.0, "native")
    err = capsys.readouterr().err
    assert "a mech on moon is paid in" in err and "--native-usd moon=<price>" in err and "sun" not in err
    token["value"] = olas = "0x" + "ce" * 20
    monkeypatch.setattr(runtime, "read_decimals", lambda *a: 18)
    monkeypatch.setattr(runtime, "eth_call", lambda *a: "0x" + b"OLAS".hex().ljust(64, "0"))
    look = mech_asset_lookup(c, {"base": {"rpc": "http://rpc"}}, {}, Warnings())
    assert look("base", PRED_MECH) == (18, None, "OLAS")
    err = capsys.readouterr().err
    assert f"a mech on base is paid in ({olas} isn't a stablecoin OCB knows)" in err
    monkeypatch.setattr(runtime, "read_decimals", lambda *a: raise_(OSError("down")))
    look = mech_asset_lookup(c, {k: {"rpc": "http://rpc"} for k in ("base", "mode")}, {}, Warnings())
    assert look("base", PRED_MECH) is None and look("mode", PRED_MECH) is None
    err = capsys.readouterr().err
    assert f"{olas}, a mech's payment token on base (OSError)" in err and "token on mode (OSError)" in err


def test_the_model_budget_is_in_usd_and_native_prices_are_kept(connect_ws, mock):
    rt = build(connect_ws, model="connect:chat@" + PRED_MECH, approval="auto", sandbox="none", model_budget=0.05)
    try:
        assert rt.agent.model.budget == 0.05  # USD, as Connect bills it: no conversion to the mech's asset
    finally:
        rt.close()
    rt = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="none", native_prices={"x": 3.0})
    assert rt.policy.native_prices == {"x": 3.0}
    rt.close()


def test_connect_chat_without_an_address_uses_the_chains_chat_mech(connect_ws, mock):
    assert CHAT_MECHS["gnosis"] == "0x4a8A3FA1cde489DFec96F8442d65e9526ec3405c"  # as Pearl Connect launches it
    rt = build(connect_ws, model="connect:chat", approval="auto", sandbox="none", model_budget=None)
    try:
        assert rt.agent.model.model == f"chat@{CHAT_MECHS['gnosis']}"
    finally:
        rt.close()


def test_connect_chat_on_a_chain_without_a_chat_mech_says_what_to_pass(connect_ws, mock, monkeypatch):
    from olas_ocb_agent import runtime

    monkeypatch.setattr(runtime, "CHAT_MECHS", {})  # the session's chain (gnosis) has none
    with pytest.raises(ValueError, match=r"^no chat mech on gnosis; pass --model connect:chat@<address>$"):
        build(connect_ws, model="connect:chat", approval="auto", sandbox="none")


def test_cli_accepts_native_prices(connect_ws, mock, monkeypatch):
    seen = {}
    real = cli.build

    def spy(*a, **k):
        seen.update(k)
        return real(*a, **{**k, "model": ScriptedModel(["DONE: ok"])})

    monkeypatch.setattr(cli, "build", spy)
    assert cli.main(["--dir", str(connect_ws), "--native-usd", "mychain=2", "--sandbox", "none", "-p", "hi"]) == 0
    assert seen["native_prices"] == {"mychain": 2.0}


# ---- the suite on every chain in chains.py -----------------------------------------------


def test_mock_chain_profiles_price_a_unit_near_a_cent():
    for chain in OLAS_EVM_CHAINS:
        p = chain_profile(chain)
        assert 0 < p.unit / 1e18 * OLAS_EVM_CHAINS[chain].native_usd < 0.02


def test_mock_mech_pricing_follows_the_chain():
    s = MockState(chain="polygon")
    assert s.mechs[DEAR_MECH]["price"] == 500_000 and s.mech_balance() is s.usdc and s.profile.mech_sym == "USDC"
    assert MockState().mechs[DEAR_MECH]["price"] == 5 * 10**17
    m = MockConnect(MockState(chain="polygon"))
    try:
        assert m.call("mech_tools", {"priority_mech": DEAR_MECH}, via="mcp")["payment_token"] == USDC
        assert "error" in m.rpc({"id": 1, "method": "eth_call", "params": [{"to": "0x1", "data": "0x"}]})
    finally:
        m.stop()
