"""The chat mech through Connect's OpenAI-compatible endpoint (`connect:` models): real LiteLLM against the mock's
POST /v1/chat/completions (local, no network, no model money)."""

import json
import os
import types
import urllib.error
import urllib.request

import pytest
from mock_connect.server import LLM_MECH, MockConnect, MockState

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
from olas_ocb_agent.runtime import build, check_spec, make_model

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


def connect_model(m, token=None, spec="connect:chat@base"):
    model = make_model(spec, ConnectClient(m.url, token or m.token))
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


def test_connect_without_usage_cost_is_cost_unknown(mock):
    mock.s.llm_backend = lambda messages: "All done."  # Gnosis: the chat mech is paid in xDAI, no `usage.cost`
    out = connect_model(mock, spec="connect:chat@gnosis").query(MSGS)
    assert out["content"] == "All done." and out["cost"] == 0.0 and out["cost_source"] == "unknown"


def test_not_charged_refusals_are_retried_under_one_key(base_mock):
    base_mock.s.completion_faults += ["busy", "not-sent", "in-flight"]
    model = connect_model(base_mock)
    assert model.query(MSGS)["content"].startswith("THOUGHT")
    keys = [r["key"] for r in base_mock.s.completion_requests]
    assert len(keys) == 4 and len(set(keys)) == 1  # one logical call, one Idempotency-Key
    assert model.slept == [CONNECT_BACKOFF_S, 2 * CONNECT_BACKOFF_S, 4 * CONNECT_BACKOFF_S]
    model.query(MSGS)  # the next call is a new question, under a new key
    assert base_mock.s.completion_requests[-1]["key"] != keys[0]


def test_retries_are_bounded(base_mock):
    base_mock.s.completion_faults += ["busy"] * (CONNECT_RETRIES + 1)
    with pytest.raises(ModelError, match="already waiting on a mech") as e:
        connect_model(base_mock).query(MSGS)
    assert "nothing was paid: try again" in str(e.value)
    assert len(base_mock.s.completion_requests) == CONNECT_RETRIES + 1


@pytest.mark.parametrize("fault", ["possibly", "pending"])
def test_possibly_charged_is_never_resent(base_mock, fault):
    base_mock.s.completion_faults.append(fault)
    with pytest.raises(ModelError, match="may have been paid for: not resent; its cost is unknown"):
        connect_model(base_mock).query(MSGS)
    assert len(base_mock.s.completion_requests) == 1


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
    # a token rule Connect names in the code only is still explained
    text = str(ConnectRefusal(model_mod.NOT_CHARGED, "token-mech-session-cap", "budget spent", "false").error())
    assert "rule 'token-mech-session-cap': budget spent" in text and "--max-mech-per-session" in text
    assert str(ConnectRefusal("invalid_request_error", "other", "odd", None).error()).endswith(": odd")


def test_an_error_without_a_connect_body_is_raised_as_is(base_mock):
    class Unreachable(Exception):
        pass

    def fail(**kw):
        raise Unreachable("connection refused")

    model = connect_model(base_mock)
    fake = types.SimpleNamespace(completion=fail, suppress_debug_info=False)
    with pytest.raises(Unreachable):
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
        assert rt.model_budget is None  # spend is counted in USD, against the cost limit
        assert rt.agent.send("hi") == "All done."
        assert rt.agent.cost_sources == {"unknown": 1}
    finally:
        rt.close()
    rt = build(connect_ws, model="connect:chat@gnosis", approval="ask", sandbox="none")
    try:
        assert rt.agent.model.kwargs["api_key"] == mock.token  # caps off: the token the mech path uses
    finally:
        rt.close()
