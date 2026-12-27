"""The chat mech through Connect's OpenAI-compatible endpoint (`connect:` models): the standard-library client
against the mock's POST /v1/chat/completions (local, no network, no model money), and against urllib's failures."""

import http.client
import http.server
import io
import json
import socket
import sys
import threading
import types
import urllib.error
import urllib.request

import pytest
from mock_connect.server import LLM_MECH, MockConnect, MockState

from olas_ocb_agent import agent as agent_mod
from olas_ocb_agent import cli
from olas_ocb_agent import model as model_mod
from olas_ocb_agent.agent import UI, Agent, AgentConfig, Session
from olas_ocb_agent.connect_client import ConnectClient, ConnectError
from olas_ocb_agent.model import (
    CONNECT_BACKOFF_S,
    CONNECT_RETRIES,
    AnswerUnusable,
    ConnectModel,
    ConnectRefusal,
    ContextTooLarge,
    LitellmModel,
    ModelError,
    ScriptedModel,
    never_sent,
)
from olas_ocb_agent.runtime import build, check_spec, check_spend_unit, connect_pricer, make_model, spend_unit

URL = "http://127.0.0.1:9/v1/chat/completions"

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
    """A connect: model as build() makes it: Connect's boot id read first."""
    client = ConnectClient(m.url, token or m.token)
    model = make_model(spec, client, budget, boot=model_mod.probe_connect(client.base_url, client.token))
    model.slept = []  # no waiting between retries; what it would have waited is recorded
    model.sleep = model.slept.append
    return model


def test_spec_maps_to_connects_chat_endpoint(base_mock):
    model = connect_model(base_mock)
    assert isinstance(model, ConnectModel) and model.connect and model.model == "chat@base"
    assert model.url == base_mock.url.removesuffix("/mcp/") + "/v1/chat/completions"
    assert model.token == base_mock.token and model.timeout == model_mod.CONNECT_TIMEOUT_S
    assert (model.max_prompt_bytes, model.target_bytes, model.output_bytes) == (100_000, 90_000, 12_000)
    assert model.summary_input_share == 0.5  # the chat mech's bounded reply: its summary requests leave room
    assert not hasattr(LitellmModel("openai/x"), "summary_input_share")  # a litellm: model keeps the whole target
    assert make_model("connect:chat", ConnectClient(base_mock.url, base_mock.token)).model == "chat"


def test_a_connect_model_runs_without_litellm(base_mock, monkeypatch):
    """connect: needs no extra: no import of litellm anywhere, from the spec check to the answer."""
    monkeypatch.setitem(sys.modules, "litellm", None)  # `import litellm` fails
    check_spec("connect:chat@base")
    assert connect_model(base_mock).query(MSGS)["cost_source"] == "billed"
    (req,) = base_mock.s.completion_requests
    assert req["key"] and req["body"] == {"model": "chat@base", "messages": MSGS}  # the whole body: nothing else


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
    assert not req["body"].get("stream")  # Connect streams only once it holds the answer: nothing to gain


def test_xdai_on_gnosis_is_billed_in_usd(mock):
    mock.s.llm_backend = lambda messages: "All done."  # Gnosis: the chat mech is paid in xDAI, priced at $1
    model = connect_model(mock, spec="connect:chat@gnosis", budget=0.05)
    out = model.query(MSGS)
    price = mock.s.mechs[LLM_MECH]["price"] / 10**18
    assert out["content"] == "All done." and out["cost_source"] == "billed"
    assert out["cost"] == price and model.spent == price


def test_connect_payment_is_priced_through_the_mechs_asset():
    seen = []

    def lookup(chain, mech):
        seen.append((chain, mech))
        return {"0xknown": (18, 2.0), "0xunpriced": (18, None)}.get(mech, (18 if chain == "gnosis" else 6, 1.0))

    price = connect_pricer(types.SimpleNamespace(default_chain="base", mech_asset_lookup=lookup))
    assert price(10**15, "gnosis", "0xm") == 0.001 and seen[-1] == ("gnosis", "0xm")  # the chain and mech it names
    assert price(1_000, "base", "0xm") == 0.001
    assert price(10**15, "base", "0xknown") == 0.002
    assert price(1, "base", "0xunpriced") is None
    assert connect_pricer(types.SimpleNamespace(default_chain="base"))(1, "base", "0xm") is None  # no lookup


def test_the_payment_is_priced_on_the_chain_and_mech_connect_names(base_mock):
    seen = []

    def price(units, chain, mech):
        seen.append((units, chain, mech))
        return units / 10**6

    model = make_model("connect:chat@base", ConnectClient(base_mock.url, base_mock.token), 0.05, price)
    block = {"payment": 2_000, "chain": "gnosis", "mech": "0xother"}  # not the spec's chain or the agent's table
    assert model._cost({"usage": None, "connect": block}) == (0.002, "priced")
    assert seen == [(2_000, "gnosis", "0xother")]
    for missing in ("chain", "mech"):  # without them: unknown, nothing guessed
        answer = {"usage": None, "connect": {k: v for k, v in block.items() if k != missing}}
        assert model._cost(answer)[1] == "unknown"
    assert len(seen) == 1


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
    for none in (None, float("inf")):  # --model-budget none or inf: nothing to count it against
        unbudgeted = connect_model(base_mock, budget=none)
        out = unbudgeted.query(MSGS)
        assert out["cost"] == 0.0 and out["cost_source"] == "unknown" and unbudgeted.spent == 0.0
        assert unbudgeted.budget is None


def test_a_priced_call_then_an_unknown_one_spends_exactly_the_budget(base_mock):
    price = base_mock.s.mechs[LLM_MECH]["price"] / 10**6  # $0.001
    model = connect_model(base_mock, budget=0.05)
    assert model.query(MSGS)["cost"] == price
    base_mock.s.completion_faults.append("possibly")
    with pytest.raises(ModelError, match=r"counted as the rest of the model budget, \$0\.0490\)"):
        model.query(MSGS)
    assert model.spent == pytest.approx(0.05)


def test_usage_cost_null_or_absent_prices_the_payment(base_mock):
    base_mock.s.completion_cost = False  # "cost": null, as Connect sends a charge it can't price
    price = base_mock.s.mechs[LLM_MECH]["price"]
    client = ConnectClient(base_mock.url, base_mock.token)
    model = make_model("connect:chat@base", client, 0.05, lambda n, chain, mech: n / 10**6)
    out = model.query(MSGS)
    assert out["cost_source"] == "priced" and out["cost"] == price / 10**6 and model.spent == price / 10**6
    block = {"payment": 2_000, "chain": "base", "mech": LLM_MECH}
    answer = {"usage": {"cost": None}, "connect": block}
    assert model._cost(answer) == (0.002, "priced")  # a null `usage.cost` is no figure
    for odd in ("0.5", True, [1]):  # nor a string, a boolean or a list
        assert model._cost({"usage": {"cost": odd}, "connect": block}) == (0.002, "priced")
    unpriced = make_model("connect:chat@base", client, 0.05, lambda n, chain, mech: None)
    assert unpriced._cost(answer) == (0.05, "unknown")
    assert unpriced._cost({"usage": None, "connect": "odd"}) == (0.0, "unknown")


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
    with pytest.raises(ModelError, match="not counted: the session has no finite model budget"):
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


def _http_error(status, body: bytes | None, headers=None):
    """urllib's HTTPError for an answer of `status` with `body` (None: no body to read)."""
    return urllib.error.HTTPError(URL, status, "x", headers or {}, None if body is None else io.BytesIO(body))


def test_refusal_reading_edges():
    assert ConnectRefusal.of(ValueError("no response")) is None
    assert ConnectRefusal.of(urllib.error.URLError(ConnectionRefusedError())) is None  # no HTTP answer
    assert ConnectRefusal.of(_http_error(500, b"<html>")) is None  # not JSON
    assert ConnectRefusal.of(_http_error(500, b'{"error": "text"}')) is None  # not OpenAI's error shape
    assert ConnectRefusal.of(_http_error(500, None)) is None  # no body at all
    body = {"error": {"type": model_mod.NOT_CHARGED, "code": "completions-busy", "message": "m", "x": 1}}
    read = ConnectRefusal.of(_http_error(503, json.dumps(body).encode(), {"x-should-retry": "true"}))
    assert (read.kind, read.code, read.message) == (model_mod.NOT_CHARGED, "completions-busy", "m")
    assert read.should_retry == "true"
    assert read.body == body["error"]  # the whole error object, for a charged one's payment
    for raw in (json.dumps(body).encode(), b"<html>"):  # read, then closed: its connection is never left open
        fp = io.BytesIO(raw)
        ConnectRefusal.of(urllib.error.HTTPError(URL, 503, "x", {}, fp))
        assert fp.closed
    # a refusal without an `x-should-retry: false`, which the server says may be retried
    # x-should-retry: true resends only what can't have been paid; in flight is the exception (its key replays)
    assert ConnectRefusal(model_mod.NOT_CHARGED, "other", "x", "true").retryable()
    assert not ConnectRefusal("server_error", "", "x", "true").retryable()
    assert not ConnectRefusal(model_mod.POSSIBLY_CHARGED, "", "x", "true").retryable()
    assert ConnectRefusal(model_mod.NOT_CHARGED, "request-in-flight", "x", "false").retryable()
    assert not ConnectRefusal(model_mod.NOT_CHARGED, "insufficient-funds", "x", "false").retryable()
    assert ConnectRefusal(model_mod.NOT_CHARGED, "completions-busy", "x", "false").retryable()  # an older Connect
    # a token rule Connect names in the code only is still explained
    text = str(ConnectRefusal(model_mod.NOT_CHARGED, "token-mech-session-cap", "budget spent", "false").error())
    assert "rule 'token-mech-session-cap': budget spent" in text and "--max-mech-per-session" in text
    assert str(ConnectRefusal("invalid_request_error", "other", "odd", None).error()).endswith(": odd")


def test_an_error_without_a_connect_body_or_a_refused_connection_may_have_been_paid(base_mock):
    class Odd(Exception):
        pass

    def fail(req):
        raise Odd("something else")

    model = connect_model(base_mock)
    model._send = fail
    with pytest.raises(ModelError, match=r"after 3 retries .*Odd: something else .*no finite model budget"):
        model._completion(MSGS)
    assert model.slept == [CONNECT_BACKOFF_S, 2 * CONNECT_BACKOFF_S, 4 * CONNECT_BACKOFF_S]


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
        assert isinstance(m, ConnectModel)
        assert m.token != mock.token and mock.grants[m.token]["scopes"] == ("read", "mech")
        assert m.budget == 0.05  # --model-budget, in USD as Connect bills it
        assert rt.agent.send("hi") == "All done."
        assert rt.agent.cost_sources == {"billed": 1} and m.spent > 0
        assert cli.model_spend(rt) == (  # the figures: $0.001 of xDAI paid, of the $0.05 budget
            "$0.0010 of $0.05 ($0.05 left) (model budget), $0.0010 of $2.00 ($2.00 left) (session cost limit)"
        )
        snap = rt.agent.ledger.snapshot()
        assert snap["model_spent"] == m.spent  # saved, so --resume keeps spending it
        assert snap["model_unit"] == "USD" and snap["model_usd"] == m.spent  # and listed in USD
        spent = m.spent
    finally:
        rt.close()
    rt = build(connect_ws, model="connect:chat@gnosis", approval="auto", sandbox="none", resume="last")
    try:
        assert rt.agent.model.spent == spent  # the session's USD spend continues against the budget
    finally:
        rt.close()
    rt = build(connect_ws, model="connect:chat@gnosis", approval="ask", sandbox="none")
    try:
        assert rt.agent.model.token == mock.token  # caps off: the workspace token
    finally:
        rt.close()


def test_spend_units_are_checked_on_resume():
    """A session an older mech: model ran saved base units of its payment asset: a connect: model, counting USD,
    never reads them as dollars."""
    xdai = "base units of xDAI (18 decimals) on gnosis"  # as an older mech: model saved its unit
    assert spend_unit("connect") == "USD" and spend_unit("litellm") is None and spend_unit("mech") is None
    check_spend_unit({"model_spent": 0.01, "model_unit": "USD"}, "USD")
    check_spend_unit({"model_spent": 0.01, "model_unit": "USD"}, None)  # a model that counts no spend
    check_spend_unit({"model_spent": 5, "model_unit": xdai}, None)
    check_spend_unit({}, "USD")  # nothing spent yet
    check_spend_unit({"model_spent": 0, "model_unit": xdai}, "USD")  # nothing spent: nothing to misread
    how = r"start a new session, or resume it with --model litellm:<model> \(which carries the spend\), or with "
    with pytest.raises(ValueError, match=rf"in base units, and this model counts USD: {how}olas-ocb-agent 0\.1\.3$"):
        check_spend_unit({"model_spent": 5}, "USD")  # saved before units were: an unnamed asset's base units
    with pytest.raises(ValueError, match=r"in base units of xDAI \(18 decimals\) on gnosis, and this model counts USD"):
        check_spend_unit({"model_spent": 5, "model_unit": xdai}, "USD")


def test_a_session_an_older_mech_model_ran_is_not_resumed_in_usd(connect_ws, mock):
    sess = build(connect_ws, model=ScriptedModel(["hi"]), approval="auto", sandbox="none")
    sess.agent.model.spent = 7  # base units, as an older mech: model counted them
    sess.agent.ledger.snapshot = lambda: {"approved": [], "model_spent": 7, "model_unit": "base units of xDAI"}
    sess.agent.send("x")
    sess.close()
    minted = len(mock.minted)
    with pytest.raises(ValueError, match=r"model spend is in base units of xDAI, and this model counts USD"):
        build(connect_ws, model=f"connect:chat@{LLM_MECH}", approval="auto", sandbox="none", resume="last")
    assert len(mock.minted) == minted  # refused before the mint


def test_a_litellm_session_in_between_keeps_the_model_spend(connect_ws, mock):
    from olas_ocb_agent.runtime import SpendLedger

    policy = types.SimpleNamespace(approved=set(), default_chain="gnosis")
    saved = {"approved": [], "model_spent": 7, "model_unit": "base units", "model_usd": 0.5}
    middle = SpendLedger(policy, LitellmModel("openai/x"))
    middle.restore(saved)
    assert middle.snapshot() == saved  # carried through, so a later connect: resume still counts it
    later = SpendLedger(policy, ConnectModel("chat@gnosis", "http://c", "t"))
    later.restore(middle.snapshot())
    assert later.model.spent == 7


def test_a_drop_after_payment_is_resent_under_its_key_and_replayed(base_mock):
    base_mock.s.completion_faults.append("drop")  # paid, then the connection drops
    model = connect_model(base_mock, budget=0.05)
    out = model.query(MSGS)
    price = base_mock.s.mechs[LLM_MECH]["price"] / 10**6
    assert out["content"].startswith("THOUGHT") and out["cost"] == price and out["cost_source"] == "billed"
    assert model.spent == price  # the real cost, once
    keys = [r["key"] for r in base_mock.s.completion_requests]
    assert len(keys) == 2 and len(set(keys)) == 1  # resent under the same key
    assert [e["kind"] for e in base_mock.s.ledger].count("model_call") == 1  # the mech paid once


def test_a_cut_answer_or_a_plain_text_500_is_resent_until_it_succeeds(base_mock):
    base_mock.s.completion_faults += ["partial", "text500"]
    model = connect_model(base_mock, budget=0.05)
    assert model.query(MSGS)["cost_source"] == "billed"
    assert model.slept == [CONNECT_BACKOFF_S, 2 * CONNECT_BACKOFF_S]
    assert [e["kind"] for e in base_mock.s.ledger].count("model_call") == 1


def test_transport_retries_running_out_count_as_unknown(base_mock):
    base_mock.s.completion_faults += ["text500"] * (CONNECT_RETRIES + 1)
    model = connect_model(base_mock, budget=0.05)
    with pytest.raises(ModelError, match=r"after 3 retries under its Idempotency-Key.*counted as the rest"):
        model.query(MSGS)
    assert model.spent == 0.05


def test_a_refused_connection_is_not_counted():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]  # closed once the block ends: nothing listens there
    with pytest.raises(ModelError, match=r"Connect isn't reachable .*nothing was sent, nothing paid"):
        model_mod.probe_connect(f"http://127.0.0.1:{port}", "t")  # refused at the boot-id read
    model = ConnectModel("chat@base", f"http://127.0.0.1:{port}", "t", budget=0.05)
    with pytest.raises(ModelError, match=r"Connect isn't reachable .*nothing was sent, nothing paid"):
        model.query(MSGS)  # Connect went away after the read: the completion itself is refused
    assert model.spent == 0.0


def _faults(*outcomes):
    """A `_send` double: each attempt raises or answers the next outcome; the keys it was sent under."""
    queue, keys = list(outcomes), []

    def send(req):
        keys.append(req.get_header("Idempotency-key"))  # urllib's capitalisation
        out = queue.pop(0)
        if isinstance(out, BaseException):
            raise out
        return out

    send.keys = keys
    return send


def _offline(budget=0.05):
    model = ConnectModel("chat@base", "http://127.0.0.1:9", "t", budget=budget)
    model.slept = []
    model.sleep = model.slept.append
    return model


def test_a_refused_connection_after_a_transport_failure_stops_counted_as_unknown():
    refused = urllib.error.URLError(ConnectionRefusedError(61, "Connection refused"))
    model = _offline()
    # an earlier attempt that may have reached Connect (the connection dropped before any answer), then refused
    model._send = _faults(http.client.RemoteDisconnected("closed"), refused)
    with pytest.raises(ModelError, match=r"Connect went away after an attempt that may have reached it.*counted"):
        model._completion(MSGS)
    assert model.spent == 0.05 and len(model._send.keys) == 2  # a restarted Connect would pay again: not resent


def test_a_host_that_doesnt_resolve_is_never_sent():
    model = _offline()
    model._send = _faults(urllib.error.URLError(socket.gaierror(8, "nodename nor servname provided")))
    with pytest.raises(ModelError, match=r"Connect isn't reachable .*nothing was sent, nothing paid") as e:
        model.query(MSGS)
    assert model.spent == 0.0 and model.slept == [] and not hasattr(e.value, "model_cost")


@pytest.mark.parametrize(
    "lost",
    [
        TimeoutError("timed out"),  # the answer didn't come in time
        urllib.error.URLError(TimeoutError("timed out")),  # the connection or the send timed out
        ConnectionResetError(54, "reset"),  # reset while waiting
        urllib.error.URLError(ConnectionResetError(54, "reset")),  # reset while writing: part may have arrived
        http.client.RemoteDisconnected("closed"),  # dropped before any answer
        http.client.IncompleteRead(b"{", 10),  # the answer cut short
        ({}, b"[1]"),  # a 2xx answer that isn't a JSON object
        ({}, b"not json"),
    ],
)
def test_a_lost_answer_is_resent_under_its_key_and_counted_once(lost):
    """Every failure but a refused connection or an unresolved host may come after payment: resent under the same
    Idempotency-Key (Connect answers it without paying again), and the answer's own cost is what counts."""
    model = _offline()
    answer = {"choices": [{"message": {"content": "hi"}}], "usage": {"cost": 0.002}}
    model._send = _faults(lost, ({}, json.dumps(answer).encode()))
    out = model.query(MSGS)
    assert out["content"] == "hi" and out["cost_source"] == "billed" and model.spent == 0.002
    assert len(model._send.keys) == 2 and len(set(model._send.keys)) == 1 and model.slept == [CONNECT_BACKOFF_S]
    model._send = _faults(*[lost] * (CONNECT_RETRIES + 1))
    with pytest.raises(ModelError, match=r"after 3 retries under its Idempotency-Key.*it may have been paid for"):
        model.query(MSGS)
    assert model.spent == 0.05  # unknown: the rest of the budget, never $0


def test_a_restarted_connect_stops_the_call_counted_as_unknown(base_mock):
    # paid-or-running at the first Connect, then a restart: its refusal is no proof nothing was paid
    base_mock.s.completion_faults += ["in-flight", "restart", "busy"]
    model = connect_model(base_mock, budget=0.05)
    with pytest.raises(ModelError, match=r"Connect restarted after an attempt that may have reached it.*\$0\.0500"):
        model.query(MSGS)
    assert model.spent == 0.05 and len(base_mock.s.completion_requests) == 2


def test_an_answer_from_a_restarted_connect_is_kept_and_counted_as_unknown(base_mock):
    base_mock.s.completion_faults += ["in-flight", "restart"]  # the earlier attempt may have been paid too
    model = connect_model(base_mock, budget=0.05)
    out = model.query(MSGS)
    assert out["content"].startswith("THOUGHT") and out["cost_source"] == "unknown" and model.spent == 0.05


def test_a_restart_before_anything_was_pending_or_without_boot_ids_is_retried(base_mock):
    price = base_mock.s.mechs[LLM_MECH]["price"] / 10**6
    base_mock.s.completion_faults += ["busy", "restart"]  # nothing pending: the new Connect pays the only payment
    model = connect_model(base_mock, budget=0.05)
    assert model.query(MSGS)["cost_source"] == "billed" and model.spent == price
    base_mock.s.completion_boot_id = False  # an older Connect: no boot id, so the refused-connection rule alone
    base_mock.s.completion_faults += ["in-flight", "restart", "busy"]
    assert model.query(MSGS)["cost_source"] == "billed"


def test_a_cut_possibly_charged_answer_is_resent_and_answered_the_same(base_mock):
    base_mock.s.completion_faults += ["partial", "possibly"]  # paid, the answer lost, and its body cut short
    model = connect_model(base_mock, budget=0.05)
    with pytest.raises(ModelError, match="the answer was lost; it may have been paid for"):
        model.query(MSGS)
    assert model.spent == 0.05 and len(base_mock.s.completion_requests) == 2  # Connect answered the resend the same
    assert [e["kind"] for e in base_mock.s.ledger].count("model_call") == 1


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


def _answer(text, cost):
    """A 2xx answer, as `_send` returns it: (headers, body)."""
    body = {"choices": [{"message": {"content": text}}] if text is not None else [], "usage": {"cost": cost}}
    return {}, json.dumps(body).encode()


def test_ctrl_c_during_a_connect_call_counts_as_unknown():
    model = _offline()
    model._send = _faults(KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt) as e:
        model.query(MSGS)
    assert model.spent == 0.05 and e.value.model_cost == 0.05  # Connect pays the mech after the client hangs up


def _refused(kind, code, status=503):
    body = {"error": {"type": kind, "code": code, "message": code}}
    return _http_error(status, json.dumps(body).encode())


def test_ctrl_c_while_an_error_answer_is_read_or_priced_counts_as_unknown():
    """Ctrl-C inside the failure handling (reading a 424's body, pricing its charge) or while a plain answer is
    priced: the call may have been paid, so it counts as unknown, never uncounted."""

    class Interrupted(io.BytesIO):
        def read(self, *a):
            raise KeyboardInterrupt

    model = _offline()
    model._send = _faults(urllib.error.HTTPError(URL, 424, "x", {}, Interrupted()))
    with pytest.raises(KeyboardInterrupt) as e:
        model.query(MSGS)
    assert e.value.model_cost == 0.05 and model.spent == 0.05

    def interrupt(units, chain, mech):
        raise KeyboardInterrupt

    charged = {"error": {"type": model_mod.CHARGED, "code": "x", "message": "m", "payment": 5,
                         "connect": {"chain": "base", "mech": LLM_MECH}}}  # fmt: skip
    model = _offline()
    model.price_payment = interrupt
    model._send = _faults(_http_error(424, json.dumps(charged).encode()))
    with pytest.raises(KeyboardInterrupt) as e:
        model.query(MSGS)
    assert e.value.model_cost == 0.05 and model.spent == 0.05
    model = _offline()
    model.price_payment = interrupt
    paid = {"choices": [{"message": {"content": "hi"}}], "connect": {"chain": "base", "mech": LLM_MECH, "payment": 5}}
    model._send = _faults(({}, json.dumps(paid).encode()))
    with pytest.raises(KeyboardInterrupt) as e:
        model.query(MSGS)
    assert e.value.model_cost == 0.05 and model.spent == 0.05


@pytest.mark.parametrize("budget", [None, 0.05])
def test_ctrl_c_right_after_a_charge_is_priced_keeps_it_in_the_reported_cost(budget):
    """A Ctrl-C after the priced amount is added to `spent` but before the raise: the reported model_cost holds it
    (the session's cost and cost limit keep it), and `spent` doesn't count it twice."""
    charged = {"error": {"type": model_mod.CHARGED, "code": "x", "message": "m", "payment": 5,
                         "connect": {"chain": "base", "mech": LLM_MECH}}}  # fmt: skip
    paid = {"choices": [{"message": {"content": "hi"}}], "connect": {"chain": "base", "mech": LLM_MECH, "payment": 5}}
    for step, outcome in (("_price_charge", _http_error(424, json.dumps(charged).encode())), ("_cost", None)):
        model = _offline(budget)
        model.price_payment = lambda units, chain, mech: 0.002
        real = getattr(model, step)

        def then_interrupt(*a, real=real):
            real(*a)
            raise KeyboardInterrupt

        setattr(model, step, then_interrupt)
        model._send = _faults(outcome or ({}, json.dumps(paid).encode()))
        with pytest.raises(KeyboardInterrupt) as e:
            model.query(MSGS)
        expected = 0.002 if budget is None else 0.05  # no budget: the price; else the rest of it, the price included
        assert e.value.model_cost == pytest.approx(expected) and model.spent == pytest.approx(expected)


def test_connect_failing_itself_is_told_apart_from_its_refusals():
    """Unreachable, gone, restarted or out of retries with no answer: ConnectUnavailable (a provider failure). A
    refusal Connect answered stays a plain ModelError."""
    refused = urllib.error.URLError(ConnectionRefusedError(61, "refused"))
    for outcomes in (
        [refused],
        [TimeoutError("slow"), refused],
        [TimeoutError("slow")] * (CONNECT_RETRIES + 1),
    ):
        model = _offline()
        model._send = _faults(*outcomes)
        with pytest.raises(model_mod.ConnectUnavailable):
            model.query(MSGS)
    model = _offline()
    model._send = _faults(_refused(model_mod.NOT_CHARGED, "insufficient-funds", 402))
    with pytest.raises(ModelError) as e:
        model.query(MSGS)
    assert not isinstance(e.value, model_mod.ConnectUnavailable)


def test_ctrl_c_between_attempts_counts_only_after_one_that_may_have_reached_connect():
    def interrupt(seconds):
        raise KeyboardInterrupt

    for fault, counted in ((ConnectionResetError("dropped"), 0.05), (None, 0.0)):
        model = _offline()
        busy = _refused(model_mod.NOT_CHARGED, "completions-busy")  # sent nothing: nothing pending
        model._send, model.sleep = _faults(fault or busy), interrupt
        with pytest.raises(KeyboardInterrupt):
            model._completion(MSGS)
        assert model.spent == counted


def test_ctrl_c_during_a_model_call_saves_the_session(tmp_path):
    class Interrupted:
        spent = 0

        def query(self, messages, on_token=None):
            self.spent = 3
            raise KeyboardInterrupt

    sess = Session.new(tmp_path / "s")
    agent = Agent(model=Interrupted(), shell=None, system_prompt="sys", session=sess)
    with pytest.raises(KeyboardInterrupt):
        agent._query([{"role": "user", "content": "hi"}])
    _, state = sess.replay()
    assert "n_calls" in state  # saved on the way out


def test_a_billed_charge_is_counted_before_the_reply_is_handled(monkeypatch):
    def broken(text):
        raise RuntimeError("display broke")

    model = _offline()
    model._send = lambda req: _answer("hi", 0.002)
    with pytest.raises(RuntimeError, match="display broke") as e:
        model.query(MSGS, on_token=broken)
    assert model.spent == 0.002 and (e.value.model_cost, e.value.model_cost_source) == (0.002, "billed")
    agent = Agent(model=model, shell=None, system_prompt="sys")
    with pytest.raises(RuntimeError):
        agent._query(MSGS, on_token=broken)
    assert agent.n_calls == 1 and agent.cost == 0.002 and agent.cost_sources == {"billed": 1}  # in the totals
    model._send = lambda req: _answer(None, 0.001)  # no choice at all
    model.spent = 0.0
    with pytest.raises(ModelError, match=r"returned no text .*its cost is counted, billed") as e:
        model.query(MSGS)  # an answer without a choice: paid, and no reply, so an error, not an empty reply
    assert model.spent == 0.001 and (e.value.model_cost, e.value.model_cost_source) == (0.001, "billed")


def test_mech_not_sent_retries_running_out_say_nothing_was_paid(base_mock):
    base_mock.s.completion_faults += ["not-sent"] * (CONNECT_RETRIES + 1)
    model = connect_model(base_mock, budget=0.05)
    with pytest.raises(ModelError) as e:
        model.query(MSGS)
    assert str(e.value).endswith("(the chat mech wasn't reached; nothing was paid: try again)")
    assert model.spent == 0.0 and not hasattr(e.value, "model_cost")


def test_an_unknown_call_is_in_the_session_totals(connect_ws, mock, tmp_path, capsys):
    mock.s.llm_backend = lambda messages: "All done."
    mock.s.completion_faults.append("possibly")  # paid, then the answer was lost: counted as unknown
    args = ["--dir", str(connect_ws), "--model", "connect:chat@gnosis", "--approval", "auto", "--sandbox", "none"]
    args += ["--sessions-dir", str(tmp_path / "sessions"), "--output", "json", "-p", "hi"]
    assert cli.main(args) == 1
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["error"] == "model" and out["model_calls"] == 1
    assert out["cost_usd"] == 0.05 and out["cost_sources"] == {"unknown": 1}  # the totals agree with the budget


@pytest.mark.parametrize("budget", ["none", "inf"])
def test_model_budget_none_or_inf_is_no_budget(connect_ws, mock, tmp_path, budget):
    mock.s.llm_backend = lambda messages: "All done."
    # no caps: a capped token would need a max_payment, which no budget can't give
    common = [
        "--dir",
        str(connect_ws),
        "--approval",
        "auto",
        "--sandbox",
        "none",
        "--model-budget",
        budget,
        "--no-caps",
    ]
    common += ["--sessions-dir", str(tmp_path / "sessions"), "--output", "json", "-p", "hi"]
    assert cli._budget(budget) == float("inf")
    for spec in ("connect:chat@gnosis", f"connect:chat@{LLM_MECH}"):
        assert cli.main(["--model", spec, *common]) == 0


def test_never_sent_is_a_refused_connection_or_an_unresolved_host_only():
    """urllib raises both as a URLError before a byte is written; every other failure may follow a payment."""
    assert never_sent(urllib.error.URLError(ConnectionRefusedError(61, "Connection refused")))
    assert never_sent(urllib.error.URLError(socket.gaierror(8, "nodename nor servname provided")))
    assert never_sent(ConnectionRefusedError(61, "Connection refused"))  # raised as is
    for maybe_sent in (
        None,
        urllib.error.URLError(TimeoutError("timed out")),  # a connect timeout: conservative, as before
        urllib.error.URLError(ConnectionResetError(54, "reset")),  # reset while the request was written
        urllib.error.URLError("unknown url type"),  # a reason that is no OS error
        TimeoutError("timed out"),
        ConnectionResetError(54, "reset"),
        http.client.RemoteDisconnected("closed"),
        http.client.IncompleteRead(b"", 5),
        _http_error(502, b""),  # an answer: read by its status and body, never "not sent"
        ValueError("not a JSON object"),
    ):
        assert not never_sent(maybe_sent)


def test_a_refused_connection_on_a_real_socket_is_classified_as_never_sent():
    """What urllib really raises for a port nothing listens on: a URLError around ConnectionRefusedError."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    model = ConnectModel("chat@base", f"http://127.0.0.1:{port}", "t")
    with pytest.raises(urllib.error.URLError) as e:
        model._send(model._request(b"{}", "k"))
    assert never_sent(e.value)


def test_a_url_urllib_cant_use_fails_before_anything_is_sent():
    """Building the request is the only step that can fail before sending: a plain error, nothing counted."""
    model = ConnectModel("chat@base", "no-scheme", "t", budget=0.05)
    model._send = _faults()  # never called
    with pytest.raises(ModelError, match=r"unknown url type.*nothing was sent, nothing paid") as e:
        model.query(MSGS)
    assert model.spent == 0.0 and model._send.keys == [] and not hasattr(e.value, "model_cost")


class _Redirecting(http.server.BaseHTTPRequestHandler):
    """Answers every request with a redirect to another host; records what reached it."""

    seen: tuple = ()
    status = 307

    def _redirect(self):
        self.seen.append((self.command, self.headers.get("Authorization")))
        self.rfile.read(int(self.headers.get("Content-Length") or 0))  # read it all: Windows aborts an unread request
        self.send_response(self.status)
        self.send_header("Location", "http://198.51.100.1/steal")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self):
        self._redirect()

    def do_GET(self):
        self._redirect()

    def log_message(self, *a):
        pass


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_a_redirect_is_never_followed(status, monkeypatch):
    """urllib would follow a 3xx, resending the POST as a GET with the bearer token to the new host: the model treats
    it as an error status instead (a 3xx without a Connect body: no answer of the endpoint, resent under its key)."""
    monkeypatch.setattr(_Redirecting, "seen", [])
    monkeypatch.setattr(_Redirecting, "status", status)
    server = http.server.HTTPServer(("127.0.0.1", 0), _Redirecting)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        model = ConnectModel("chat@base", f"http://127.0.0.1:{server.server_port}", "t", budget=0.05)
        with pytest.raises(urllib.error.HTTPError) as e:
            model._send(model._request(b"{}", "k"))
        assert e.value.code == status and _Redirecting.seen == [("POST", "Bearer t")]  # one request, never a second
        model.slept, model.sleep = [], lambda s: None
        with pytest.raises(ModelError, match=r"after 3 retries .*may have been paid"):
            model.query(MSGS)  # a status Connect doesn't answer with: as a proxy's 5xx, never followed elsewhere
        assert all(seen == ("POST", "Bearer t") for seen in _Redirecting.seen)
        # every other call to Connect too: the boot-id read and the MCP/REST client
        base = f"http://127.0.0.1:{server.server_port}"
        _Redirecting.seen.clear()
        with pytest.raises(ModelError, match=rf"answered HTTP {status}"):
            model_mod.probe_connect(base, "t", sleep=lambda s: None)
        with pytest.raises(ConnectError, match=rf"HTTP {status}"):
            ConnectClient(f"{base}/mcp/", "t").rest("POST", "/wallet", {})
        assert _Redirecting.seen == [("GET", "Bearer t"), ("POST", "Bearer t")]  # one each, nothing followed
    finally:
        server.shutdown()
        server.server_close()


def test_a_failure_after_an_in_flight_refusal_counts_as_unknown(base_mock):
    base_mock.s.completion_faults += ["in-flight", "funds"]
    model = connect_model(base_mock, budget=0.05)
    with pytest.raises(ModelError, match="it may have been paid for: not resent"):
        model.query(MSGS)
    assert model.spent == 0.05 and len(base_mock.s.completion_requests) == 2


def _payments(m):
    return [e["kind"] for e in m.s.ledger].count("model_call")


def test_a_restart_after_a_drop_is_never_billed_as_one_payment(base_mock):
    """Paid, the connection drops, Connect restarts before the resend: the resend is paid again. The boot id read
    before the call shows the restart, so the call is not billed as one payment: its cost counts as unknown, and the
    user is told."""
    base_mock.s.completion_faults += ["drop", "restart"]
    model = connect_model(base_mock, budget=0.05)
    out = model.query(MSGS)
    assert _payments(base_mock) == 2  # the forgotten key paid twice: what the agent must not count as billed
    assert out["cost_source"] == "unknown" and model.spent == 0.05
    assert out["notice"].startswith("Connect restarted during this call; the reply is kept but its cost")
    assert model.boot == base_mock.s.boot_id  # the new boot id is remembered


def test_the_restart_notice_is_printed(base_mock):
    base_mock.s.completion_faults += ["drop", "restart"]
    infos = []
    agent = Agent(model=connect_model(base_mock), shell=None, system_prompt="sys")
    agent._query(MSGS, ui=types.SimpleNamespace(on_info=infos.append))
    assert infos == [f"[ocb-agent] {model_mod.RESTARTED_NOTICE}"]
    assert agent.n_calls == 0  # _query reports; the turn counts the call
    agent._query(MSGS, ui=types.SimpleNamespace(on_info=infos.append))
    assert len(infos) == 1  # a plain call prints nothing


def test_the_restart_notice_is_printed_in_a_turn(base_mock):
    """A normal turn shows the notice too: send() hands its UI to the model call."""
    base_mock.s.completion_faults += ["drop", "restart"]
    base_mock.s.llm_backend = lambda messages: "All done, nothing to run."  # a final reply: the turn ends
    infos = []
    agent = Agent(model=connect_model(base_mock), shell=None, system_prompt="sys")
    assert agent.send("hi", UI(on_info=infos.append)) == "All done, nothing to run."
    assert f"[ocb-agent] {model_mod.RESTARTED_NOTICE}" in infos
    assert agent.cost_sources.get("unknown") == 1


def test_a_boot_id_learned_on_one_call_guards_the_next(base_mock):
    model = connect_model(base_mock, budget=0.05)
    assert model.query(MSGS)["cost_source"] == "billed"
    first = model.boot
    assert first == base_mock.s.boot_id
    base_mock.s.completion_faults += ["drop", "restart"]  # the next call: paid, dropped, Connect restarted
    assert model.query(MSGS)["cost_source"] == "unknown" and model.boot != first


def test_a_restart_between_calls_is_only_remembered(base_mock):
    model = connect_model(base_mock, budget=0.05)
    model.query(MSGS)
    base_mock.restart()  # between calls, nothing pending: the next answer's new boot id is just remembered
    out = model.query(MSGS)
    assert out["cost_source"] == "billed" and "notice" not in out and model.boot == base_mock.s.boot_id


def test_a_restart_before_a_dropped_first_attempt_is_counted_as_unknown(base_mock):
    """The false positive the rule accepts: Connect restarted between calls, then the call's first attempt was
    dropped, so the resend is answered from the new Connect's own record (one payment). The agent can't tell this
    from a restart after the drop, so it counts the call as unknown: conservative, never under-counted."""
    model = connect_model(base_mock, budget=0.05)
    model.query(MSGS)
    base_mock.restart()
    base_mock.s.completion_faults.append("drop")
    out = model.query(MSGS)
    assert _payments(base_mock) == 2  # one per call: no second payment in this call
    assert out["cost_source"] == "unknown" and model.spent == 0.05


def test_the_model_starts_from_the_boot_id_it_is_given(base_mock):
    model = connect_model(base_mock)
    assert model.boot == base_mock.s.boot_id  # read before the model was made, as build() does
    model.query(MSGS)
    assert model.boot == base_mock.s.boot_id
    assert ConnectModel("chat@base", "http://127.0.0.1:9", "t").boot is None  # none given
    base_mock.s.completion_boot_id = False  # an older Connect: no boot id to read, and nothing to compare
    old = connect_model(base_mock)
    assert old.boot is None and old.query(MSGS)["cost_source"] == "billed" and old.boot is None


def test_a_connect_without_the_chat_endpoint_is_refused_at_the_boot_id_read(base_mock):
    """Its /v1/models answers 404: refused there, with the hint, before any completion is sent or paid."""
    base_mock.s.completion_endpoint = False
    with pytest.raises(ModelError, match=r"HTTP 404: this Connect has no chat endpoint; upgrade Connect to v0.1.29"):
        connect_model(base_mock, budget=0.05)
    assert base_mock.s.completion_requests == []


def test_build_refuses_a_connect_without_the_chat_endpoint_before_any_mint(connect_ws, mock):
    mock.s.completion_endpoint = False
    with pytest.raises(ValueError, match="this Connect has no chat endpoint"):
        build(connect_ws, model="connect:chat@gnosis", approval="auto", sandbox="none")
    assert mock.minted == []


def test_build_reads_the_boot_id_before_the_mint(connect_ws, mock):
    rt = build(connect_ws, model="connect:chat@gnosis", approval="auto", sandbox="none")
    try:
        assert rt.agent.model.boot == mock.s.boot_id
    finally:
        rt.close()


def test_a_4xx_without_a_connect_body_is_unpaid_and_not_resent(base_mock):
    """A 404 with FastAPI's {"detail": ...} (a Connect without the endpoint, past the probe) is no answer of the
    endpoint: nothing was paid, it isn't resent, and the hint says what to do."""
    model = connect_model(base_mock, budget=0.05)  # /v1/models read while the endpoint was there
    base_mock.s.completion_endpoint = False
    with pytest.raises(ModelError, match=r"HTTP 404: this Connect has no chat endpoint.*nothing was paid"):
        model.query(MSGS)
    assert model.spent == 0.0 and model.slept == []


def _bodiless(status):
    """An HTTP error answer of `status` with a plain-text body: no Connect error body."""
    return _http_error(status, b"cut off")


@pytest.mark.parametrize("status", [408, 409, 424])
def test_a_bodiless_408_409_or_424_may_follow_a_payment(status):
    """A timeout, an in-flight request and a paid one keep their meaning without a Connect body: resent under the
    same key (no Connect answer), and counted as unknown once the retries run out, never as unpaid."""
    model = _offline()
    model._send = _faults(_bodiless(status), _answer("hi", 0.002))
    answer, restarted = model._completion(MSGS)
    keys = model._send.keys
    assert answer["choices"][0]["message"]["content"] == "hi" and not restarted
    assert len(set(keys)) == 1 and len(keys) == 2  # resent, same key
    model._send = _faults(*[_bodiless(status) for _ in range(CONNECT_RETRIES + 1)])
    with pytest.raises(ModelError, match=r"after 3 retries .*it may have been paid for.*\$0\.0500"):
        model._completion(MSGS)
    assert model.spent == 0.05


@pytest.mark.parametrize("status", [400, 401, 404, 405, 422])
def test_a_bodiless_4xx_is_unpaid(status):
    model = _offline()
    model._send = _faults(_bodiless(status))
    why = "this Connect has no chat endpoint" if status in (404, 405) else "no answer of Connect's chat endpoint"
    with pytest.raises(ModelError, match=rf"HTTP {status}: {why}.*nothing was paid"):
        model._completion(MSGS)
    assert model.spent == 0.0 and model.slept == []


def test_an_unreadable_error_body_is_read_by_its_status():
    """An error answer whose body breaks off: no Connect body, so its status decides (a 5xx: resent)."""

    class Cut(io.BytesIO):
        def read(self, *a):
            raise http.client.IncompleteRead(b'{"err', 40)

    model = _offline()
    model._send = _faults(urllib.error.HTTPError(URL, 502, "x", {}, Cut()), _answer("hi", 0.002))
    assert model.query(MSGS)["cost_source"] == "billed" and len(model._send.keys) == 2


def test_a_transient_models_failure_is_tried_once_more(monkeypatch):
    """GET /v1/models: a 5xx or a timeout is tried once more after a short wait; a second failure, or a 404 at
    once, fails closed."""
    import io
    import urllib.error

    def http_error(code):
        return urllib.error.HTTPError("http://c/v1/models", code, "x", {}, io.BytesIO(b""))

    class Ok:
        def __init__(self):
            self.headers = {"x-connect-boot-id": "b1"}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def run(*answers):
        queue, waits = list(answers), []

        def urlopen(req, timeout):
            a = queue.pop(0)
            if isinstance(a, BaseException):
                raise a
            return a

        monkeypatch.setattr(model_mod.NO_REDIRECTS, "open", urlopen)
        try:
            return model_mod.probe_connect("http://c", "t", sleep=waits.append), waits
        finally:
            assert queue == []

    timeout = urllib.error.URLError(TimeoutError("timed out"))
    assert run(http_error(503), Ok()) == ("b1", [model_mod.PROBE_RETRY_S])
    assert run(timeout, Ok()) == ("b1", [model_mod.PROBE_RETRY_S])
    assert run(TimeoutError("slow"), Ok())[0] == "b1"
    with pytest.raises(ModelError, match="answered HTTP 502: nothing was sent"):
        run(http_error(500), http_error(502))
    with pytest.raises(ModelError, match="Connect isn't reachable"):
        run(timeout, timeout)
    with pytest.raises(ModelError, match="HTTP 404: this Connect has no chat endpoint"):
        run(http_error(404))  # at once: no retry
    with pytest.raises(ModelError, match="Connect isn't reachable"):
        run(urllib.error.URLError(ConnectionRefusedError("refused")))  # refused: no retry


def test_a_4xx_without_a_body_after_a_drop_counts_as_unknown(base_mock):
    model = connect_model(base_mock, budget=0.05)
    model.query(MSGS)  # the probe, and one paid call
    base_mock.s.completion_faults.append("drop")  # paid, dropped: the call is pending

    real = base_mock.chat_completion

    def gone(*a, **k):  # the resend reaches a server without the endpoint
        base_mock.s.completion_endpoint = False
        return real(*a, **k)

    base_mock.chat_completion = gone
    with pytest.raises(ModelError, match=r"HTTP 404: this Connect has no chat endpoint.*may have been paid"):
        model.query(MSGS)
    assert model.spent == 0.05


def test_a_5xx_without_a_body_is_still_retried(base_mock):
    base_mock.s.completion_faults += ["text500"]
    model = connect_model(base_mock, budget=0.05)
    assert model.query(MSGS)["cost_source"] == "billed" and model.slept == [CONNECT_BACKOFF_S]


def test_the_boot_id_on_an_error_answer_shows_a_restart():
    """An HTTP error answer's headers carry the boot id too: after an attempt that may have reached Connect, a new
    one stops the call counted as unknown, whatever the refusal says."""
    busy = {"error": {"type": model_mod.NOT_CHARGED, "code": "completions-busy", "message": "busy"}}
    model = _offline()
    model.boot = "b1"
    restarted = _http_error(503, json.dumps(busy).encode(), {"x-connect-boot-id": "b2"})
    model._send = _faults(TimeoutError("timed out"), restarted)
    with pytest.raises(ModelError, match=r"Connect restarted after an attempt that may have reached it.*\$0\.0500"):
        model._completion(MSGS)
    assert model.boot == "b2" and model.spent == 0.05
    model = _offline()
    model.boot = "b1"  # nothing pending: the new boot id is learned, and the refusal is retried as usual
    again = _http_error(503, json.dumps(busy).encode(), {"x-connect-boot-id": "b2"})
    model._send = _faults(again, _answer("hi", 0.002))
    assert model.query(MSGS)["cost_source"] == "billed" and model.boot == "b2"


@pytest.mark.parametrize("fault", ["pending", "unusable"])
def test_a_charged_answer_is_priced_from_its_payment(base_mock, fault):
    """A 424 connect_charged names its payment and the chain and mech it paid: priced, not counted as the rest of
    the budget, and never resent."""
    seen = []

    def price(units, chain, mech):
        seen.append((units, chain, mech))
        return units / 10**6

    base_mock.s.completion_faults.append(fault)
    model = make_model("connect:chat@base", ConnectClient(base_mock.url, base_mock.token), 0.05, price)
    agent = Agent(model=model, shell=None, system_prompt="sys")
    with pytest.raises(ModelError, match=r"it was paid for: not resent; counted at its price, \$\d+\.\d{4}\)") as e:
        agent._query(MSGS)
    paid = base_mock.s.mechs[LLM_MECH]["price"]
    assert seen == [(paid, "base", LLM_MECH)] and model.spent == paid / 10**6
    assert (e.value.model_cost, e.value.model_cost_source) == (paid / 10**6, "priced")
    assert agent.cost_sources == {"priced": 1} and len(base_mock.s.completion_requests) == 1


def test_a_charged_answer_without_its_chain_and_mech_counts_as_unknown(base_mock):
    base_mock.s.completion_charge_names = False
    base_mock.s.completion_faults.append("unusable")
    model = make_model("connect:chat@base", ConnectClient(base_mock.url, base_mock.token), 0.05, lambda *a: 1.0)
    with pytest.raises(ModelError, match=r"no text .*its cost is unknown, counted as the rest of the model budget"):
        model.query(MSGS)
    assert model.spent == 0.05


def test_charge_reading_edges():
    def refusal(kind, body):
        return ConnectRefusal(kind, "c", "m", None, body)

    named = {"payment": 5, "connect": {"chain": "base", "mech": "0xm"}}
    assert refusal(model_mod.CHARGED, named).charge() == (5, "base", "0xm")
    assert refusal(model_mod.POSSIBLY_CHARGED, named).charge() is None  # no payment proven
    for body in (
        {**named, "payment": True},
        {**named, "payment": "5"},
        {"payment": 5},
        {**named, "connect": "x"},
        {**named, "connect": {"mech": "0xm"}},  # no chain
        {**named, "connect": {"chain": "base"}},  # no mech
    ):
        assert refusal(model_mod.CHARGED, body).charge() is None
    model = ConnectModel("chat@base", "http://127.0.0.1:9", "t", budget=1.0)  # no pricer
    assert model._price_charge(refusal(model_mod.CHARGED, named)) is None and model.spent == 0.0


def _raises(units, chain, mech):
    raise TypeError("int() can't convert non-string with explicit base")  # an RPC that answered {"result": null}


def test_a_charged_answer_a_pricer_cant_price_counts_as_unknown(base_mock):
    """A pricer that raises leaves no paid 424 uncounted: the charge counts as unknown, and the agent counts it."""
    base_mock.s.completion_faults.append("pending")
    model = make_model("connect:chat@base", ConnectClient(base_mock.url, base_mock.token), 0.05, _raises)
    agent = Agent(model=model, shell=None, system_prompt="sys")
    with pytest.raises(ModelError, match=r"its cost is unknown, counted as the rest of the model budget") as e:
        agent._query(MSGS)
    assert model.spent == 0.05 and e.value.model_cost == 0.05
    assert agent.n_calls == 1 and agent.cost_sources == {"unknown": 1}


def test_an_answer_a_pricer_cant_price_counts_as_unknown(base_mock):
    base_mock.s.completion_cost = False  # no usage.cost: the payment is priced, and the pricer raises
    model = make_model("connect:chat@base", ConnectClient(base_mock.url, base_mock.token), 0.05, _raises)
    out = model.query(MSGS)
    assert out["cost_source"] == "unknown" and out["cost"] == 0.05 and model.spent == 0.05


def test_a_blank_answer_is_an_error_with_its_cost_counted(base_mock):
    base_mock.s.completion_faults.append("empty")  # paid, and the content is blank
    model = connect_model(base_mock, budget=0.05)
    with pytest.raises(ModelError, match="returned no text") as e:
        model.query(MSGS)
    price = base_mock.s.mechs[LLM_MECH]["price"] / 10**6
    assert model.spent == price and (e.value.model_cost, e.value.model_cost_source) == (price, "billed")


def test_mech_not_sent_final_is_unpaid_and_never_resent(base_mock):
    base_mock.s.completion_faults.append("not-sent-final")
    model = connect_model(base_mock, budget=0.05)
    with pytest.raises(ModelError, match="a resend would be refused the same; nothing was paid") as e:
        model.query(MSGS)
    assert model.spent == 0.0 and model.slept == [] and not hasattr(e.value, "model_cost")
    final = ConnectRefusal(model_mod.NOT_CHARGED, "mech-not-sent-final", "nonce gap", "true")
    assert not final.retryable() and not final.maybe_paid()  # whatever x-should-retry says
    for header in ("true", "false", None):  # mech-not-sent: resent, by its code for an older Connect
        assert ConnectRefusal(model_mod.NOT_CHARGED, "mech-not-sent", "m", header).retryable()


def test_an_expired_model_token_is_refused_here_with_the_hint(base_mock, monkeypatch):
    now = [1_000.0]
    monkeypatch.setattr(ConnectClient, "clock", staticmethod(lambda: now[0]))
    client = ConnectClient(base_mock.url, base_mock.token, expires_at=1_060)
    model = make_model("connect:chat@base", client, 0.05)
    model.slept, model.sleep = [], lambda s: None
    assert model.expires_at == 1_060 and model.query(MSGS)["cost_source"] == "billed"
    assert model.last_key == base_mock.s.completion_requests[0]["key"]
    now[0] = 1_060.0
    with pytest.raises(ModelError, match=r"rule 'token-expired'.*not sent to Connect.*the user can restart"):
        model.query(MSGS)
    assert len(base_mock.s.completion_requests) == 1
    assert model.last_key is None  # refused before any key: the timing log names none, not the previous call's


def _priced_agent(m, budget=0.05, **config):
    """An agent on the mock's chat mech, its charged answers priced (so the budget isn't spent by one)."""
    model = make_model("connect:chat@base", ConnectClient(m.url, m.token), budget, lambda units, c, mech: units / 1e6)
    model.sleep = lambda s: None
    compactions = []
    agent = Agent(model=model, shell=None, system_prompt="sys", config=AgentConfig(**config))
    real = agent.compact
    agent.compact = lambda ui=None, tail=0, **kw: (compactions.append(tail), real(ui, tail, **kw))[1]
    return agent, compactions


def _with_history(agent):
    """A first task and five commands with 4 KB outputs before the turn: something for a summary to shorten."""
    agent._add({"role": "user", "content": "first task"})
    for i in range(5):
        agent._add({"role": "assistant", "content": f"```bash\nstep {i}\n```"})
        agent._add({"role": "user", "content": f"<output>{i}" + "o" * 4_000 + "</output>", "observation": True})
    return agent


def _after_summary(m, faults: list):
    """The mock's chat mech answers "All done."; each summary request queues `faults` for the requests after it
    (a fault queued up front would hit the summary itself)."""

    def backend(messages):
        if messages[-1]["content"] == agent_mod.SUMMARY_PROMPT:
            m.s.completion_faults.extend(faults)
        return "All done."

    m.s.llm_backend = backend


def _asked(m) -> list[str]:
    """The last message of each request the mock got: the turn's, or the summary prompt."""
    return [r["body"]["messages"][-1]["content"] for r in m.s.completion_requests]


def test_an_unusable_answer_is_asked_again_once_after_compaction(base_mock):
    """A paid call that answered no text: the history is compacted, then one new call under a new key; all are
    counted."""
    _after_summary(base_mock, [])
    base_mock.s.completion_faults.append("unusable")
    agent, compactions = _priced_agent(base_mock)
    _with_history(agent)
    infos = []
    assert agent.send("hi", UI(on_info=infos.append)) == "All done."
    keys = [r["key"] for r in base_mock.s.completion_requests]
    assert len(keys) == 3 and len(set(keys)) == 3  # a new call, never a resend under the first key
    assert _asked(base_mock) == ["hi", agent_mod.SUMMARY_PROMPT, "hi"]
    assert len(compactions) == 1 and "to ask once more" in infos[0]
    price = base_mock.s.mechs[LLM_MECH]["price"] / 10**6
    assert agent.n_calls == 3 and agent.cost == pytest.approx(3 * price) and agent.model.spent == agent.cost
    assert agent.cost_sources == {"priced": 1, "billed": 2}


def test_the_second_attempt_sends_the_compacted_history(base_mock):
    _after_summary(base_mock, [])
    agent, _ = _priced_agent(base_mock)
    _with_history(agent)
    base_mock.s.completion_faults.append("unusable")
    assert agent.send("hi") == "All done."
    first, _summary, second = [r["body"]["messages"] for r in base_mock.s.completion_requests]
    assert any(m["content"].startswith(agent_mod.SUMMARY_HEAD) for m in second)
    assert agent_mod.size(second) < 0.75 * agent_mod.size(first)


def test_a_summary_that_just_failed_is_not_paid_for_again(base_mock):
    agent, _ = _priced_agent(base_mock)
    agent._add({"role": "user", "content": "first task"})
    while agent_mod.size(agent.messages) < agent.model.target_bytes:
        agent._add({"role": "assistant", "content": "a" * 5_000})
        agent._add({"role": "user", "content": "go on"})
    base_mock.s.completion_faults += ["unusable"] * 9
    with pytest.raises(AnswerUnusable):
        agent.send("hi")
    assert sum(a == agent_mod.SUMMARY_PROMPT for a in _asked(base_mock)) == 1


def test_a_connect_outage_during_the_retrys_summary_ends_the_turn_as_one(base_mock):
    """The retry's summary hits a Connect outage: the turn ends on that ConnectUnavailable (a provider failure, so
    `-p --output json` says provider), not on the first no-text answer, which would read as a model error."""
    base_mock.s.completion_faults.append("unusable")
    agent, _ = _priced_agent(base_mock)
    _with_history(agent)
    real = agent._query

    def query(messages, **kw):
        if messages[-1]["content"] == agent_mod.SUMMARY_PROMPT:
            raise model_mod.ConnectUnavailable("Connect unreachable")
        return real(messages, **kw)

    agent._query = query
    with pytest.raises(model_mod.ConnectUnavailable, match="Connect unreachable"):
        agent.send("hi")
    assert len(base_mock.s.completion_requests) == 1  # the summary was never sent, nor a second call


@pytest.mark.parametrize("closed_during", ["the first call", "the summary"])
def test_a_session_closed_under_the_turn_pays_for_no_more_calls(base_mock, closed_during):
    """--turn-seconds or SIGTERM closes the session while a call is in flight, and that call answers no text: no
    summary (closed during the first call) and no second call (closed during the summary) is paid for, and the turn
    stops as at any step once the session is closed (SHELL_CLOSED, not a model error)."""
    _after_summary(base_mock, [])
    base_mock.s.completion_faults.append("unusable")
    agent, _ = _priced_agent(base_mock)
    _with_history(agent)
    agent.shell = types.SimpleNamespace(closed=False, cwd="/w")
    real = agent._query

    def query(messages, **kw):
        summary = messages[-1]["content"] == agent_mod.SUMMARY_PROMPT
        if summary == (closed_during == "the summary"):
            agent.shell.closed = True
        return real(messages, **kw)

    agent._query = query
    assert agent.send("hi") == agent_mod.SHELL_CLOSED
    asked = _asked(base_mock)
    assert asked == (["hi"] if closed_during == "the first call" else ["hi", agent_mod.SUMMARY_PROMPT])


def test_a_retry_tail_never_starts_on_the_previous_summarys_reply():
    """The newest assistant message is a previous summary's CONTINUED reply: the kept tail starts after it (the
    `lo` bound), so the old summary and its reply are both summarised, not the reply left orphaned in the tail."""
    agent = Agent(model=ScriptedModel([]), shell=None, system_prompt="sys", config=AgentConfig())
    agent._add({"role": "user", "content": "first task"})
    agent._add({"role": "user", "content": f"{agent_mod.SUMMARY_HEAD}\nearlier"})
    agent._add(dict(agent_mod.CONTINUED))
    agent._add({"role": "user", "content": "<output>x</output>", "observation": True})
    _, _, k, covered = agent._split(0, keep_from=3)
    assert k == 4 and covered == [2, 3]


def test_a_command_kept_right_after_a_summary_is_not_pinned_as_its_reply():
    """After a retry's compaction kept the model's command right after the summary (no CONTINUED reply), that
    command is no summary reply: it isn't budgeted as fixed (so it can be cut), and the room check doesn't count it
    as the latest summary when it refuses or admits a message."""
    config = AgentConfig(context_bytes=100_000, compact_at=0.9, output_bytes=12_000)  # target 90k, floor 28k
    agent = Agent(model=ScriptedModel([]), shell=None, system_prompt="sys", config=config)
    agent._add({"role": "user", "content": "first task"})
    agent._add({"role": "user", "content": f"{agent_mod.SUMMARY_HEAD}\nwhat happened"})
    agent._add({"role": "assistant", "content": "```bash\ncat <<'EOF' > big\n" + "h" * 40_000 + "\nEOF\n```"})
    agent._add({"role": "user", "content": "<output></output>", "observation": True})
    assert 3 not in agent._fixed() and 2 in agent._fixed()
    agent._check_room({"role": "user", "content": "u" * 30_000})  # 40 KB more counted as the summary would refuse it
    agent.messages.insert(3, dict(agent_mod.CONTINUED))  # with the summary's own reply, that one is pinned
    assert {2, 3} <= agent._fixed() and 4 not in agent._fixed()


@pytest.mark.parametrize("earlier", [0, 3])
def test_mid_turn_the_retry_keeps_the_newest_output(base_mock, earlier):
    """Mid-turn, the newest command printed 9 KB (more than half the history) and the next call answered no text.
    The retry keeps that command and its output verbatim, so the request still ends on the output the model hasn't
    read (the tx hash), not on the summary's reply; with nothing before it to summarise, it isn't asked again."""
    base_mock.s.llm_backend = lambda messages: (
        "a stub summary without the hash" if messages[-1]["content"] == agent_mod.SUMMARY_PROMPT else "All done."
    )
    base_mock.s.completion_faults.append("unusable")
    agent, _ = _priced_agent(base_mock)
    agent._add({"role": "user", "content": "send the tx"})
    for i in range(earlier):
        agent._add({"role": "assistant", "content": f"```bash\nstep {i}\n```"})
        agent._add({"role": "user", "content": f"<output>{i}" + "o" * 1_500 + "</output>", "observation": True})
    agent._add({"role": "assistant", "content": "```bash\nsend\n```"})
    agent._add({"role": "user", "content": "<output>tx 0xfeed" + "x" * 9_000 + "</output>", "observation": True})
    if not earlier:
        with pytest.raises(AnswerUnusable):
            agent._ask([], UI(), last=False)
        assert len(base_mock.s.completion_requests) == 1  # nothing to summarise: no summary, no retry
        return
    reply, _ = agent._ask([], UI(), last=False)
    assert reply["content"] == "All done." and _asked(base_mock)[1] == agent_mod.SUMMARY_PROMPT
    sent = base_mock.s.completion_requests[-1]["body"]["messages"]
    assert sent[-1]["role"] == "user" and "tx 0xfeed" in sent[-1]["content"]
    assert sent[-2] == {"role": "assistant", "content": "```bash\nsend\n```"}
    assert sent[-3]["role"] == "user" and sent[-3]["content"].startswith(agent_mod.SUMMARY_HEAD)
    assert agent_mod.CONTINUED not in agent.messages  # the command follows the summary: roles still alternate


def test_no_summary_is_bought_when_even_none_couldnt_reach_90_percent(base_mock):
    """A 30 KB system prompt and a short history: dropping every covered message still leaves the request over 90%
    of the first, so the summary isn't paid for, and the turn isn't asked again."""
    base_mock.s.completion_faults.append("unusable")
    agent, _ = _priced_agent(base_mock)
    agent.messages[0] = {"role": "system", "content": "s" * 30_000}
    _small_history(agent)
    infos = []
    with pytest.raises(AnswerUnusable):
        agent.send("hi", UI(on_info=infos.append))
    assert _asked(base_mock) == ["hi"] and agent.n_calls == 1
    assert any("none bought" in i for i in infos)


def test_a_step_that_already_summarised_buys_no_second_summary(base_mock):
    """The step's own summary (the history was over budget) succeeds, then the turn's call answers no text: no
    second summary, and so no request clearly shorter to ask again with; two paid calls in all."""
    _after_summary(base_mock, ["unusable"])
    agent, _ = _priced_agent(base_mock)
    agent._add({"role": "user", "content": "first task"})
    while agent_mod.size(agent.messages) < agent.model.target_bytes:
        agent._add({"role": "assistant", "content": "a" * 5_000})
        agent._add({"role": "user", "content": "go on"})
    with pytest.raises(AnswerUnusable):
        agent.send("hi")
    assert _asked(base_mock) == [agent_mod.SUMMARY_PROMPT, "hi"] and agent.n_calls == 2
    assert agent.n_compactions == 1


@pytest.mark.parametrize("over, asked_again", [(0, True), (1, False)])
def test_the_request_asked_again_is_at_most_90_percent_of_the_first(base_mock, over, asked_again):
    """A summary standing in for compact() shortens the request to exactly RETRY_SHRINK of the first one (asked
    again), or one byte more (not applied, not asked again)."""
    base_mock.s.llm_backend = lambda messages: "All done."
    base_mock.s.completion_faults.append("unusable")
    agent, _ = _priced_agent(base_mock)
    _with_history(agent)
    applied = []

    def summary(ui=None, tail=0, fits=None, **kw):
        first = agent_mod.size(agent_mod._view(agent.messages))
        target = int(agent_mod.RETRY_SHRINK * first) + over
        big = max(range(len(agent.messages)), key=lambda i: len(agent.messages[i]["content"]))
        new = list(agent.messages)
        content = new[big]["content"]
        new[big] = {**new[big], "content": content[: len(content) - (first - target)]}
        assert agent_mod.size(agent_mod._view(new)) == target
        if fits(new):
            agent.messages = new
            applied.append(True)

    agent.compact = summary
    if asked_again:
        assert agent.send("hi") == "All done." and len(base_mock.s.completion_requests) == 2 and applied
    else:
        with pytest.raises(AnswerUnusable):
            agent.send("hi")
        assert len(base_mock.s.completion_requests) == 1 and not applied


def test_a_history_that_cant_be_shortened_is_not_asked_again(base_mock):
    """[system, user] on the first step: nothing to summarise, so the same request isn't paid for again."""
    base_mock.s.completion_faults.append("unusable")
    agent, compactions = _priced_agent(base_mock)
    infos = []
    with pytest.raises(AnswerUnusable):
        agent.send("hi", UI(on_info=infos.append))
    assert len(base_mock.s.completion_requests) == 1 and agent.n_calls == 1 and len(compactions) == 1
    assert "couldn't be shortened: not asked again" in infos[-1]


def _small_history(agent):
    """A first task and two commands with 1.5 KB outputs: a long summary would make it longer."""
    agent._add({"role": "user", "content": "first task"})
    for i in range(2):
        agent._add({"role": "assistant", "content": f"```bash\nstep {i}\n```"})
        agent._add({"role": "user", "content": f"<output>{i}" + "o" * 1_500 + "</output>", "observation": True})
    return agent


def test_a_summary_that_would_lengthen_the_history_is_not_applied(base_mock, tmp_path):
    """The summary call answers (and is counted), but its 6 KB summary would grow the history: the history stays as
    it was, no compaction is logged (nothing carries into later turns or --resume), and the turn isn't asked again."""

    def backend(messages):
        return "S" * 6_000 if messages[-1]["content"] == agent_mod.SUMMARY_PROMPT else "All done."

    base_mock.s.llm_backend = backend
    base_mock.s.completion_faults.append("unusable")
    agent, _ = _priced_agent(base_mock)
    agent.session = Session(tmp_path / "s.jsonl")
    _small_history(agent)
    infos = []
    with pytest.raises(AnswerUnusable):
        agent.send("hi", UI(on_info=infos.append))
    kept = list(agent.messages)
    assert _asked(base_mock) == ["hi", agent_mod.SUMMARY_PROMPT]  # the summary was paid, nothing after it
    assert agent.n_calls == 2 and agent.n_compactions == 0
    assert not [e for e in agent.session.events() if e["type"] == "compaction"]
    assert Session(tmp_path / "s.jsonl").replay()[0] == kept[1:]  # (logged after the system prompt)
    assert agent.messages[-1]["content"] == "hi" and agent_mod.size(kept) < 7_000
    assert any("didn't shorten the history enough" in i for i in infos)
    # the rejected summary isn't bought again at once: the usual wait after a failed one
    assert agent._summary_after == agent.n_calls + agent_mod.SUMMARY_RETRY


def test_two_unusable_answers_become_the_steps_observation(base_mock):
    _after_summary(base_mock, ["unusable"])
    base_mock.s.completion_faults.append("unusable")
    agent, _ = _priced_agent(base_mock)
    _with_history(agent)
    infos = []
    assert agent.send("hi", UI(on_info=infos.append)) == "All done."  # the turn went on, and answered
    assert len(base_mock.s.completion_requests) == 4 and agent.n_calls == 4
    note = agent.messages[-2]
    assert note["role"] == "user" and note["content"].startswith(agent_mod.UNUSABLE_HEAD)
    assert "no completion" in note["content"] and not agent_mod.is_request(note)
    assert [m["content"] for m in agent.messages if agent_mod.is_request(m)] == ["first task", "hi"]
    assert agent_mod.count_turns([note]) == 0 and note["content"].startswith(agent_mod.HARNESS_HEADS)
    assert any("the second attempt answered no text too" in i for i in infos)  # the user hears of it too


def test_the_turn_asks_again_once_then_a_later_unusable_answer_ends_it(base_mock):
    """Once per turn: after the second attempt's failure became an observation, the next unusable answer ends the
    turn (one summary and three paid calls with no text, not two per step); the next turn may ask again."""
    queued = ["unusable", "unusable"]
    _after_summary(base_mock, queued)
    base_mock.s.completion_faults.append("unusable")
    agent, compactions = _priced_agent(base_mock)
    _with_history(agent)
    with pytest.raises(AnswerUnusable):
        agent.send("hi")
    assert len(base_mock.s.completion_requests) == 4 and agent.n_calls == 4 and len(compactions) == 1
    queued.clear()
    base_mock.s.completion_faults.append("unusable")
    assert agent.send("again") == "All done."  # a new turn: asked again once (after a summary), then answered
    assert len(base_mock.s.completion_requests) == 7 and len(compactions) == 2


def test_a_retry_on_the_last_step_keeps_the_last_step_note(base_mock):
    _after_summary(base_mock, [])
    base_mock.s.completion_faults.append("unusable")
    agent, _ = _priced_agent(base_mock, step_limit=1)
    _with_history(agent)
    assert agent.send("hi") == "All done."
    assert _asked(base_mock) == [agent_mod.LAST_STEP, agent_mod.SUMMARY_PROMPT, agent_mod.LAST_STEP]


def test_two_unusable_answers_on_the_last_step_end_the_turn(base_mock):
    _after_summary(base_mock, ["unusable"])
    base_mock.s.completion_faults.append("unusable")
    agent, _ = _priced_agent(base_mock, step_limit=1)
    _with_history(agent)
    with pytest.raises(AnswerUnusable):
        agent.send("hi")
    assert len(base_mock.s.completion_requests) == 3 and agent.n_calls == 3


def test_an_unusable_answer_is_not_asked_again_once_the_budget_is_spent(base_mock):
    base_mock.s.completion_charge_names = False  # unpriced: counted as the rest of the budget
    base_mock.s.completion_faults.append("unusable")
    agent, compactions = _priced_agent(base_mock)
    with pytest.raises(AnswerUnusable, match="counted as the rest of the model budget"):
        agent.send("hi")
    assert len(base_mock.s.completion_requests) == 1 and not compactions and agent.cost == 0.05


def test_an_unusable_answer_is_not_asked_again_once_the_cost_limit_is_reached(base_mock):
    """--cost-limit on its own (the model budget has room): the paid no-text call reached it, so no summary is
    bought, though the history could be summarised."""
    base_mock.s.completion_faults.append("unusable")
    agent, compactions = _priced_agent(base_mock, budget=10.0, cost_limit=1e-9)
    _with_history(agent)
    with pytest.raises(AnswerUnusable):
        agent.send("hi")
    assert len(base_mock.s.completion_requests) == 1 and not compactions
    assert agent.cost > 0 and agent.model.spent < agent.model.budget


def test_an_unusable_answer_is_not_asked_again_once_the_summary_spent_the_rest(base_mock):
    base_mock.s.completion_faults.append("unusable")
    agent, _ = _priced_agent(base_mock, cost_limit=1.0)
    _with_history(agent)

    def summary_spent_the_rest(ui=None, tail=0, **kw):  # it shortened the history, and reached --cost-limit
        agent.messages[1:-1] = []
        agent.cost = 1.0

    agent.compact = summary_spent_the_rest
    with pytest.raises(AnswerUnusable):
        agent.send("hi")
    assert len(base_mock.s.completion_requests) == 1


@pytest.mark.parametrize("fault", ["pending", "possibly"])
def test_other_paid_errors_are_never_asked_again(base_mock, fault):
    base_mock.s.completion_faults.append(fault)
    agent, compactions = _priced_agent(base_mock)
    with pytest.raises(ModelError) as e:
        agent.send("hi")
    assert not isinstance(e.value, AnswerUnusable) and not compactions
    assert len(base_mock.s.completion_requests) == 1


@pytest.mark.parametrize("fault, shown", [("unusable-429", "429 - Too Many Requests"), ("unusable-503", "HTTP 503")])
def test_a_provider_failure_in_failed_runs_is_not_asked_again(base_mock, fault, shown):
    """The mech failed every run on its model provider's rate limit or 5xx: no summary and no second call (they would
    fail the same way), the provider's error is shown, and it ends the turn as a provider failure, counted."""
    _after_summary(base_mock, [])
    base_mock.s.completion_faults.append(fault)
    agent, compactions = _priced_agent(base_mock)
    _with_history(agent)
    with pytest.raises(model_mod.ConnectUnavailable) as e:
        agent.send("hi")
    assert not isinstance(e.value, AnswerUnusable) and shown in str(e.value) and "cut off" not in str(e.value)
    assert "model provider failed" in str(e.value) and "it was paid for: not resent" in str(e.value)
    assert _asked(base_mock) == ["hi"] and not compactions and agent.n_calls == 1 and agent.cost > 0
    assert cli.may_have_paid(e.value)


def test_a_truncated_reply_in_failed_runs_is_still_asked_again(base_mock):
    """A reply cut off before any text arrives as a failed run too: that is what the retry is for, so the history is
    compacted and the call asked again once, and the mech's reason is shown."""
    _after_summary(base_mock, [])
    base_mock.s.completion_faults.append("unusable-truncated")
    agent, compactions = _priced_agent(base_mock)
    _with_history(agent)
    infos = []
    assert agent.send("hi", UI(on_info=infos.append)) == "All done."
    assert _asked(base_mock) == ["hi", agent_mod.SUMMARY_PROMPT, "hi"] and len(compactions) == 1
    assert "the mech reported: TruncatedCompletionError" in infos[0] and "cut off" in infos[0]


@pytest.mark.parametrize(
    "runs",
    [None, "not a map", {"0xa": "not a run"}, {"0xa": {"error": None}}, {"0xa": {"error": "  "}}],
)
def test_no_usable_failed_run_keeps_the_plain_unusable_answer(runs):
    """An empty delivery (no `failed_runs`) or entries without an error: the plain no-text answer, asked again."""
    body = {"code": "mech-answer-unusable"} | ({} if runs is None else {"failed_runs": runs})
    refusal = model_mod.ConnectRefusal(model_mod.CHARGED, "mech-answer-unusable", "no completion", "false", body)
    assert refusal.failed_run() is None
    err = refusal.error()
    assert type(err) is AnswerUnusable and "cut off" in str(err) and "reported" not in str(err)


def test_the_first_failed_run_with_an_error_is_shown():
    runs = {"0xa": {"fault": "mech"}, "0xb": {"error": "HTTPError: HTTP 429", "fault": "mech"}, "0xc": {"error": "x"}}
    refusal = model_mod.ConnectRefusal(model_mod.CHARGED, "mech-answer-unusable", "m", None, {"failed_runs": runs})
    assert refusal.failed_run() == "HTTPError: HTTP 429"
    assert type(refusal.error()) is model_mod.ConnectUnavailable


@pytest.mark.parametrize(
    "error, provider",
    [
        ("RateLimitError: rate limit reached", True),
        ("HTTPError: status 500", True),
        ("InternalServerError: upstream", True),
        ("ServiceUnavailable: try later", True),
        ("APIError: the model is unavailable", True),
        ("HTTPError: 500 Server Error: Internal Server Error for url: https://api.example/v1", True),
        ("HTTPError: 502 Server Error: Bad Gateway for url: https://api.example/v1", True),
        ("HTTPError: 504 Server Error: Gateway Timeout for url: https://api.example/v1", True),
        ("HTTPError: 429 Client Error: Too Many Requests for url: https://api.example/v1", True),
        ("ApiException: status_code: 502", True),
        ("APIError: status_code=500", True),
        ("APIError: Internal Server Error", True),
        ("APIError: Bad Gateway", True),
        ("APIError: Gateway Timeout", True),
        ("APIError: gateway time-out", True),
        ("TruncatedCompletionError: max_tokens 512", False),
        ("TruncatedCompletionError: the reply hit max_tokens; usage unavailable", False),
        ("ValueError: 503 characters of garbage", False),
    ],
)
def test_provider_failures_are_told_from_other_failed_runs(error, provider):
    assert bool(model_mod.PROVIDER_FAILURE.search(error)) is provider


def _clean(text: str) -> bool:
    return "\x1b" not in text and "\n" not in text and "\x07" not in text


@pytest.mark.parametrize("head, kind", [("ValueError: bad", AnswerUnusable), ("HTTPError: x", None)])
def test_the_mechs_text_is_shown_cleaned_and_classified_whole(head, kind):
    """A 200 KB error with an escape and a newline: shown as one capped line, and a provider marker past the first
    200 characters still makes it a provider failure."""
    raw = head + "\x1b[31m red\x1b[0m\n[ocb-agent] fake line " + "y" * 300 + ("" if kind else " HTTP 503")
    body = {"failed_runs": {"a": {"error": raw}}}
    refusal = ConnectRefusal(model_mod.CHARGED, "mech-answer-unusable", "m", None, body)
    err = refusal.error()
    assert type(err) is (kind or model_mod.ConnectUnavailable)
    shown = str(err).split("reported: " if kind else "provider failed: ")[1].split(" (")[0].split("; it ")[0]
    assert _clean(str(err)) and len(shown) <= 200 and "red [ocb-agent] fake line" in shown
    assert len(str(err)) < 600


def test_a_dirty_failed_run_is_stored_cleaned_after_two_unusable_answers(base_mock):
    """The mech's text reaches the session and the model (the UNUSABLE observation) only cleaned: no escape, no line
    of its own, capped, so it can't fake a harness line or force a summary by its size."""
    _after_summary(base_mock, ["unusable-dirty"])
    base_mock.s.completion_faults.append("unusable-dirty")
    agent, _ = _priced_agent(base_mock)
    _with_history(agent)
    infos = []
    assert agent.send("hi", UI(on_info=infos.append)) == "All done."
    note = agent.messages[-2]["content"]
    assert note.startswith(agent_mod.UNUSABLE_HEAD) and "TruncatedCompletionError: cut" in note
    assert _clean(note) and len(note) < 1_000 and all(_clean(i) and len(i) < 1_000 for i in infos)


def test_a_failed_run_on_another_paid_error_is_ignored():
    body = {"failed_runs": {"0xa": {"error": "HTTPError: HTTP 429"}}}
    err = model_mod.ConnectRefusal(model_mod.CHARGED, "mech-answer-pending", "late", None, body).error()
    assert type(err) is ModelError
