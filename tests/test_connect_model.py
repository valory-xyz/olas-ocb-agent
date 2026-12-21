"""The chat mech through Connect's OpenAI-compatible endpoint (`connect:` models): real LiteLLM against the mock's
POST /v1/chat/completions (local, no network, no model money)."""

import json
import os
import socket
import sys
import types
import urllib.error
import urllib.request

import pytest
from mock_connect.server import LLM_MECH, MockConnect, MockState

from olas_ocb_agent import cli
from olas_ocb_agent import model as model_mod
from olas_ocb_agent.connect_client import ConnectClient
from olas_ocb_agent.model import (
    CONNECT_BACKOFF_S,
    CONNECT_RETRIES,
    ConnectRefusal,
    ContextTooLarge,
    LitellmModel,
    MechModel,
    ModelError,
)
from olas_ocb_agent.runtime import build, check_spec, check_spend_unit, make_model

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")  # LiteLLM's bundled price map: no fetch at import

REPLY = "THOUGHT: list it\n```bash\nls\n```\n<returncode>0</returncode>\nfiles it made up"
MSGS = [{"role": "user", "content": "hi"}]


@pytest.fixture
def base_mock():
    """The mock as Base: its chat mech is paid in USDC, so Connect reports `usage.cost`."""
    m = MockConnect(MockState(chain="base"))
    m.s.llm_backend = lambda messages: REPLY
    yield m
    m.stop()


def connect_model(m, token=None, spec="connect:chat@base", budget=None):
    model = make_model(spec, ConnectClient(m.url, token or m.token), budget)
    model.slept = []  # no waiting between retries; what it would have waited is recorded
    model.sleep = model.slept.append
    return model


def test_spec_maps_to_litellm_openai_at_connect(base_mock):
    model = connect_model(base_mock)
    assert model.connect and model.name == "openai/chat@base"
    assert model.kwargs["api_base"] == base_mock.url.removesuffix("/mcp/") + "/v1"
    assert model.kwargs["api_key"] == base_mock.token
    assert model.kwargs["num_retries"] == 0 and model.kwargs["max_retries"] == 0
    assert (model.max_prompt_bytes, model.target_bytes, model.output_bytes) == (100_000, 90_000, 12_000)
    assert make_model("connect:chat", ConnectClient(base_mock.url, base_mock.token)).name == "openai/chat"


def test_check_spec_refuses_other_connect_models():
    for bad in ("connect:", "connect:gemini", "connect:chat@", "connect:chat?tools=1", "connect:chat@base?x=1"):
        with pytest.raises(ValueError, match="a connect model is connect:chat"):
            check_spec(bad)
    check_spec(f"connect:chat@{LLM_MECH}")
    with pytest.raises(ValueError, match="connect model needs"):
        make_model("connect:chat@base", None)


def test_connect_reply_is_cut_at_returncode_and_billed_from_usage_cost(base_mock):
    model, seen = connect_model(base_mock), []
    out = model.query(MSGS, on_token=seen.append)
    assert out["content"] == "THOUGHT: list it\n```bash\nls\n```\n"  # what `stop` would have left
    assert seen == [out["content"]]  # one chunk, already cut
    price = base_mock.s.mechs[LLM_MECH]["price"]
    assert out["cost"] == price / 10**6 and out["cost_source"] == "billed"
    assert out["usage"]["total_tokens"] > 0
    (req,) = base_mock.s.completion_requests
    assert req["key"] and "stop" not in req["body"] and req["body"]["model"] == "chat@base"
    assert req["body"]["stream"] is True


def test_xdai_on_gnosis_is_billed_in_usd(mock):
    mock.s.llm_backend = lambda messages: "All done."  # Gnosis: the chat mech is paid in xDAI, priced at $1
    model = connect_model(mock, spec="connect:chat@gnosis", budget=0.05)
    out = model.query(MSGS)
    price = mock.s.mechs[LLM_MECH]["price"] / 10**18
    assert out["content"] == "All done." and out["cost_source"] == "billed"
    assert out["cost"] == price and model.spent == price


def test_the_model_budget_stops_calls(base_mock):
    price = base_mock.s.mechs[LLM_MECH]["price"] / 10**6
    model = connect_model(base_mock, budget=1.5 * price)
    model.query(MSGS)
    model.query(MSGS)  # under the budget before it: sent, and it goes past by one call's price
    assert model.spent == pytest.approx(2 * price)
    with pytest.raises(ModelError, match="model budget exhausted"):
        model.query(MSGS)
    assert len(base_mock.s.completion_requests) == 2  # the third was never sent


def test_an_unknown_cost_counts_as_the_rest_of_the_budget(base_mock):
    base_mock.s.completion_cost = False  # a charge Connect can't price in USD: no `usage.cost`
    model = connect_model(base_mock, budget=0.05)
    out = model.query(MSGS)
    assert out["cost_source"] == "unknown" and out["cost"] == 0.05 and model.spent == 0.05  # never a silent $0
    with pytest.raises(ModelError, match="model budget exhausted"):
        model.query(MSGS)
    unbudgeted = connect_model(base_mock)  # --model-budget none: nothing to count it against
    out = unbudgeted.query(MSGS)
    assert out["cost"] == 0.0 and out["cost_source"] == "unknown"


def test_not_charged_refusals_are_retried_under_one_key(base_mock):
    base_mock.s.completion_faults += ["busy", "not-sent", "in-flight"]
    model = connect_model(base_mock)
    assert model.query(MSGS)["content"].startswith("THOUGHT")
    keys = [r["key"] for r in base_mock.s.completion_requests]
    assert len(keys) == 4 and len(set(keys)) == 1  # one logical call, one Idempotency-Key
    assert model.slept == [CONNECT_BACKOFF_S, 2 * CONNECT_BACKOFF_S, 4 * CONNECT_BACKOFF_S]
    model.query(MSGS)  # the next call is a new question, under a new key
    assert base_mock.s.completion_requests[-1]["key"] != keys[0]


def test_an_older_connects_retry_false_is_still_retried_per_the_list(base_mock):
    base_mock.s.completion_legacy_retry = True  # x-should-retry: false on busy, not-sent and in-flight too
    base_mock.s.completion_faults += ["busy", "not-sent", "in-flight"]
    assert connect_model(base_mock).query(MSGS)["content"].startswith("THOUGHT")
    assert len(base_mock.s.completion_requests) == 4


def test_retries_are_bounded(base_mock):
    base_mock.s.completion_faults += ["busy"] * (CONNECT_RETRIES + 1)
    with pytest.raises(ModelError, match="already waiting on a mech") as e:
        connect_model(base_mock).query(MSGS)
    assert "nothing was paid: try again" in str(e.value)
    assert len(base_mock.s.completion_requests) == CONNECT_RETRIES + 1


@pytest.mark.parametrize("fault", ["possibly", "pending"])
def test_possibly_charged_is_never_resent(base_mock, fault):
    base_mock.s.completion_faults.append(fault)
    model = connect_model(base_mock, budget=0.05)
    with pytest.raises(
        ModelError, match=r"may have been paid for: not resent; its cost is unknown, counted as the rest"
    ):
        model.query(MSGS)
    assert len(base_mock.s.completion_requests) == 1 and model.spent == 0.05
    base_mock.s.completion_faults.append(fault)
    with pytest.raises(ModelError, match="not counted: the session has no model budget"):
        connect_model(base_mock).query(MSGS)


def test_refusals_a_retry_cannot_clear_are_explained(base_mock):
    base_mock.s.completion_faults.append("funds")
    with pytest.raises(ModelError, match="the user can top it up"):
        connect_model(base_mock).query(MSGS)
    with pytest.raises(ModelError, match="text messages only"):
        connect_model(base_mock).query([*MSGS, {"role": "tool", "content": "x", "tool_call_id": "1"}])
    with pytest.raises(ModelError, match="--model connect:chat@<chain>"):
        connect_model(base_mock, spec="connect:chat@polygon").query(MSGS)
    with pytest.raises(ContextTooLarge, match="100000-byte limit: not sent, nothing paid; /compact"):
        connect_model(base_mock).query([{"role": "user", "content": "x" * 100_001}])
    assert len(base_mock.s.completion_requests) == 4  # none retried


def test_token_cap_refusal_names_the_flag(base_mock):
    capped = base_mock.mint(
        base_mock.token, {"scopes": ["read", "mech"], "max_mech_payment_per_session": 1, "expires_at": 2**40}
    )["token"]
    with pytest.raises(ModelError, match=r"token-mech-session-cap.*--max-mech-per-session"):
        connect_model(base_mock, token=capped).query(MSGS)


def test_refusal_reading_edges():
    assert ConnectRefusal.of(ValueError("no response")) is None
    not_json = types.SimpleNamespace(response=types.SimpleNamespace(json=lambda: json.loads("<html>")))
    assert ConnectRefusal.of(not_json) is None
    odd = types.SimpleNamespace(response=types.SimpleNamespace(json=lambda: {"error": "text"}, headers={}))
    assert ConnectRefusal.of(odd) is None
    # a refusal without an `x-should-retry: false`, which the server says may be retried
    assert ConnectRefusal("server_error", "", "x", "true").retryable()
    assert not ConnectRefusal(model_mod.POSSIBLY_CHARGED, "", "x", "true").retryable()
    assert not ConnectRefusal(model_mod.NOT_CHARGED, "insufficient-funds", "x", "false").retryable()
    assert ConnectRefusal(model_mod.NOT_CHARGED, "completions-busy", "x", "false").retryable()  # an older Connect
    # a token rule Connect names in the code only is still explained
    text = str(ConnectRefusal(model_mod.NOT_CHARGED, "token-mech-session-cap", "budget spent", "false").error())
    assert "rule 'token-mech-session-cap': budget spent" in text and "--max-mech-per-session" in text
    assert str(ConnectRefusal("invalid_request_error", "other", "odd", None).error()).endswith(": odd")


def test_an_error_without_a_connect_body_or_a_refused_connection_may_have_been_paid(base_mock):
    class Odd(Exception):
        pass

    def fail(**kw):
        raise Odd("something else")

    model = connect_model(base_mock)
    fake = types.SimpleNamespace(completion=fail, suppress_debug_info=False)
    with pytest.raises(ModelError, match=r"Odd: something else .*not counted: the session has no model budget"):
        model._connect_completion(fake, MSGS, {})


def test_mock_endpoint_dedups_keys_and_lists_models(base_mock):
    base = base_mock.url.removesuffix("/mcp/")

    def post(body, key):
        headers = {"Authorization": f"Bearer {base_mock.token}", "Content-Type": "application/json"}
        if key:
            headers["Idempotency-Key"] = key
        req = urllib.request.Request(f"{base}/v1/chat/completions", json.dumps(body).encode(), headers)
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    body = {"model": "chat@base", "messages": MSGS}
    status, first = post(body, "k1")
    assert status == 200 and first["connect"]["payment"] == base_mock.s.mechs[LLM_MECH]["price"]
    assert first["usage"]["cost"] > 0
    paid = base_mock.s.prepaid
    assert post(body, "k1") == (200, first) and base_mock.s.prepaid == paid  # replayed: nothing paid again
    status, err = post({**body, "messages": [{"role": "user", "content": "other"}]}, "k1")
    assert status == 400 and err["error"]["code"] == "idempotency-key-reused"
    assert post({**body, "tools": [{}]}, None)[1]["error"]["code"] == "tools-unsupported"
    assert post({**body, "n": 2}, None)[1]["error"]["code"] == "n-unsupported"
    assert post({"messages": []}, None)[1]["error"]["code"] == "invalid-body"
    assert post({**body, "messages": [{"role": "user", "content": [1]}]}, None)[1]["error"]["code"] == "invalid-message"
    base_mock.s.mechs[LLM_MECH]["price"] = 10**9  # over the cap: the mech refuses before payment
    assert post({**body, "model": "chat"}, None)[1]["error"]["type"] == "connect_not_charged"
    req = urllib.request.Request(f"{base}/v1/models", headers={"Authorization": f"Bearer {base_mock.token}"})
    with urllib.request.urlopen(req, timeout=10) as r:
        assert [m["id"] for m in json.loads(r.read())["data"]] == ["chat@base"]


def test_build_uses_the_model_token_with_caps_and_the_root_token_without(connect_ws, mock):
    mock.s.llm_backend = lambda messages: "All done."
    rt = build(connect_ws, model="connect:chat@gnosis", approval="auto", sandbox="none")
    try:
        m = rt.agent.model
        assert isinstance(m, LitellmModel) and not isinstance(m, MechModel)
        assert m.kwargs["api_key"] != mock.token and mock.grants[m.kwargs["api_key"]]["scopes"] == ("read", "mech")
        assert m.budget == 0.05 and rt.model_budget is None  # --model-budget, in USD as Connect bills it
        assert rt.agent.send("hi") == "All done."
        assert rt.agent.cost_sources == {"billed": 1} and m.spent > 0
        assert "(model budget)" in cli.model_spend(rt)
        snap = rt.agent.ledger.snapshot()
        assert snap["model_spent"] == m.spent  # saved, so --resume keeps spending it
        assert snap["model_unit"] == "USD" and snap["model_usd"] == m.spent  # and listed in USD
    finally:
        rt.close()
    # the session's spend is in USD: a mech: model, counting base units, may not resume it
    with pytest.raises(ValueError, match=r"model spend is in USD \(a connect: model's\), and a mech: model counts"):
        build(connect_ws, model=f"mech:chat@{LLM_MECH}", approval="auto", sandbox="none", resume="last")
    rt = build(connect_ws, model="connect:chat@gnosis", approval="ask", sandbox="none")
    try:
        assert rt.agent.model.kwargs["api_key"] == mock.token  # caps off: the token the mech path uses
    finally:
        rt.close()


def test_spend_units_are_checked_on_resume():
    check_spend_unit({"model_spent": 5, "model_unit": "base units"}, "mech")
    check_spend_unit({"model_spent": 0.01, "model_unit": "USD"}, "connect")
    check_spend_unit({"model_spent": 0.01, "model_unit": "USD"}, "litellm")  # counts no model spend
    check_spend_unit({}, "connect")  # nothing spent yet
    with pytest.raises(ValueError, match=r"in base units \(a mech: model's\), and a connect: model counts USD"):
        check_spend_unit({"model_spent": 5}, "connect")  # saved before units were: a mech model's base units


def test_a_failure_without_a_connect_body_counts_as_unknown(base_mock):
    for fault in ("text500", "drop"):
        base_mock.s.completion_faults.append(fault)
        model = connect_model(base_mock, budget=0.05)
        with pytest.raises(ModelError, match="may have been paid for: not resent; its cost is unknown, counted"):
            model.query(MSGS)
        assert model.spent == 0.05
    assert len(base_mock.s.completion_requests) == 1  # the drop was paid; neither was resent


def test_a_refused_connection_is_not_counted():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]  # closed once the block ends: nothing listens there
    model = LitellmModel.for_connect("chat@base", f"http://127.0.0.1:{port}", "t", budget=0.05)
    with pytest.raises(ModelError, match=r"Connect isn't reachable .*nothing was sent, nothing paid"):
        model.query(MSGS)
    assert model.spent == 0.0


def test_a_stream_broken_off_counts_as_unknown(base_mock):
    base_mock.s.completion_faults.append("partial")
    model = connect_model(base_mock, budget=0.05)
    with pytest.raises(ModelError, match=r"failed mid-answer.*may have been paid for: not resent"):
        model.query(MSGS)
    assert model.spent == 0.05


def test_in_flight_retries_running_out_count_as_unknown(base_mock):
    base_mock.s.completion_faults += ["in-flight"] * (CONNECT_RETRIES + 1)
    model = connect_model(base_mock, budget=0.05)
    with pytest.raises(ModelError, match="still running at Connect and may yet be paid; it may have been paid for"):
        model.query(MSGS)
    assert model.spent == 0.05


def test_an_unknown_error_type_may_have_been_paid():
    r = ConnectRefusal("server_error", "", "boom", None)
    assert r.maybe_paid() and "boom (it may have been paid for" in str(r.error())
    assert not ConnectRefusal(model_mod.NOT_CHARGED, "mech-not-sent", "x", None).maybe_paid()


def test_a_stream_error_of_another_litellm_model_is_raised_as_is(monkeypatch):
    def broken(**kw):
        yield from ()
        raise OSError("reset")

    fake = types.SimpleNamespace(completion=broken, exceptions=types.SimpleNamespace(BadRequestError=ValueError))
    monkeypatch.setitem(sys.modules, "litellm", fake)
    with pytest.raises(OSError, match="reset"):
        LitellmModel("openai/x").query(MSGS)
