"""Model backends. All take the chat message list and return {"content", "cost", "usage"}.

- MechModel: buys each completion from an Olas marketplace mech through
  Connect's off-chain flow (signed digest, prepaid balance; no transaction,
  no API key). The CLI's default, on the chat mech.
- LitellmModel: any provider litellm supports (bring-your-own-key, evals); needs the [litellm] extra. Also the chat
  mech through Connect's OpenAI-compatible endpoint (`LitellmModel.for_connect`, the `connect:` spec), once Connect
  serves it.
- ScriptedModel: deterministic replies for tests and oracle runs.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable

from .caps import explain
from .connect_client import ConnectClient, ConnectError, expired


class ModelError(RuntimeError):
    pass


class ContextTooLarge(ModelError):
    """A request, or a message, that doesn't fit the model's context: refused before it is sent (nothing paid)."""


def boot_id(headers) -> str | None:
    """Connect's `x-connect-boot-id` (fixed per process) from response headers; None when absent."""
    return headers.get("x-connect-boot-id") if hasattr(headers, "get") else None


PROBE_RETRY_S = 1.0  # the wait before the one retry of a `GET /v1/models` that met a 5xx or a timeout


def _timed_out(e: OSError) -> bool:
    return isinstance(e, TimeoutError) or isinstance(getattr(e, "reason", None), TimeoutError)


def probe_connect(base_url: str, token: str, timeout: float = 30.0, sleep=time.sleep) -> str | None:
    """Connect's boot id, from `GET /v1/models` (None from a Connect that sends none). Nothing is paid. A 5xx or a
    timeout is tried once more after PROBE_RETRY_S; then, or on any other failure, a ModelError (fail closed), with
    the hint when Connect has no chat endpoint (404 or 405)."""
    url = f"{base_url.rstrip('/')}/v1/models"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec B310 - Connect's own URL
                return boot_id(resp.headers)
        except urllib.error.HTTPError as e:
            if e.code >= 500 and not attempt:
                sleep(PROBE_RETRY_S)
                continue
            why = NO_CHAT_ENDPOINT if e.code in (404, 405) else "nothing was sent, nothing paid"
            raise ModelError(f"Connect's GET /v1/models answered HTTP {e.code}: {why}") from None
        except OSError as e:  # refused, reset, timed out
            if _timed_out(e) and not attempt:
                sleep(PROBE_RETRY_S)
                continue
            raise ModelError(f"Connect isn't reachable ({e}): nothing was sent, nothing paid") from None
    raise AssertionError("unreachable")  # pragma: no cover - the loop returns or raises


def with_cost(e: BaseException, cost: float) -> BaseException:
    """`e`, carrying the USD a failed call was counted as (`model_cost`), so the agent counts the call too."""
    e.model_cost = cost
    return e


def _litellm_missing(reason: str) -> ModelError:
    return ModelError(
        f"the litellm backend needs olas-ocb-agent[litellm]: {reason} "
        "(install the package with its litellm extra, e.g. uv tool install 'olas-ocb-agent[facilitator,litellm]')"
    )


def require_litellm() -> None:
    """Fail early, with the extra to install, when litellm isn't installed (without importing it: that is slow)."""
    if sys.modules.get("litellm") is None and importlib.util.find_spec("litellm") is None:
        raise _litellm_missing("litellm is not installed")


def import_litellm():
    """litellm, or a ModelError that names the extra to install."""
    try:
        import litellm  # optional dependency
    except ImportError as e:
        raise _litellm_missing(str(e)) from e
    litellm.suppress_debug_info = True  # no "Give Feedback / Get Help" banner on stdout before our one-line error
    return litellm


BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run one bash command in the persistent shell and get its return code and output.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string", "description": "The command"}},
            "required": ["command"],
        },
    },
}


def parse_spec(spec: str) -> tuple[str, dict]:
    """'openrouter/x?tools=1&provider=fireworks' -> ('openrouter/x', {'tools': True, 'provider': 'fireworks'})."""
    name, _, q = spec.partition("?")
    opts = {}
    for part in filter(None, q.split("&")):
        k, _, v = part.partition("=")
        opts[k] = {"1": True, "true": True, "0": False, "false": False}.get(v.lower(), v) if v else True
    return name, opts


# the litellm spec's ?reasoning_effort= values: LiteLLM's own, less "default" (leaving the option out is that)
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


STOP = "<returncode>"  # the model must not write the observation itself

# Connect's chat completions endpoint (POST /v1/chat/completions): its error types say whether anything was paid
NOT_CHARGED, CHARGED, POSSIBLY_CHARGED = "connect_not_charged", "connect_charged", "connect_possibly_charged"
# the not-charged refusals a later attempt may clear: the mech not reached, every completion slot taken, the same
# Idempotency-Key still running (its answer is replayed once it settles). Others (funds, a token cap, a bad request)
# would be refused again.
CONNECT_RETRYABLE = ("mech-not-sent", "completions-busy", "request-in-flight")
# the not-charged refusals a later attempt never clears (a nonce gap, an over-cap request): never resent, whatever
# `x-should-retry` says
CONNECT_FINAL = ("mech-not-sent-final",)
CONNECT_RETRIES = 3
CONNECT_BACKOFF_S = 2.0  # doubled each attempt: 2, 4, 8 s
CONNECT_HINTS = {
    "invalid-message": "the chat mech serves text messages only: no tool messages or tool calls",
    "completions-busy": "Connect is serving as many completions as it runs at once; nothing was paid: try again",
    "request-in-flight": "an earlier attempt of this call is still running at Connect and may yet be paid",
    "mech-not-sent": "the chat mech wasn't reached; nothing was paid: try again",
    "mech-not-sent-final": "the chat mech wasn't sent the request, and a resend would be refused the same; nothing "
    "was paid",
    "insufficient-funds": "the safe can't fund the mech's prepaid balance; nothing was paid: the user can top it up",
    "model_not_found": "pick a model Connect serves: --model connect:chat@<chain>",
    "mech-answer-unusable": (
        "the chat mech was paid but answered no text (its reply may have been cut off before it began): a shorter "
        "request may get one"
    ),
}
RESTARTED_NOTICE = (
    "Connect restarted during this call; the reply is kept but its cost is counted as unknown (the earlier attempt "
    "may also have been paid)"
)
NO_CHAT_ENDPOINT = "this Connect has no chat endpoint; upgrade Connect or use mech:chat@<chain>"
# 4xx statuses Connect answers about a request that may be paid: in flight (409), paid (424); and a timeout (408)
MAYBE_PAID_4XX = (408, 409, 424)
# the error types that prove nothing was paid: Connect's not-charged, and OpenAI's refusals before any work
UNPAID_KINDS = (NOT_CHARGED, "invalid_request_error", "authentication_error", "permission_error", "rate_limit_error")


def _is(e: BaseException | None, name: str, module: str) -> bool:
    return e is not None and any(c.__name__ == name and c.__module__.startswith(module) for c in type(e).__mro__)


def never_sent(e: BaseException | None) -> bool:
    """Whether a failure is a connection Connect refused: the first openai.APIConnectionError in its chain, raised
    directly from an httpx.ConnectError. Any other link (a timeout, an error raised while handling an unrelated
    ConnectError) may have come after payment."""
    seen = set()
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        if _is(e, "APIConnectionError", "openai"):
            return _is(e.__cause__, "ConnectError", "httpx")
        e = e.__cause__ or e.__context__
    return False


class ConnectRefusal:
    """An error answer of Connect's chat completions endpoint: OpenAI's {"error": {type, code, message}}, plus the
    `x-should-retry` header."""

    def __init__(self, kind: str, code: str, message: str, should_retry: str | None, body: dict | None = None):
        self.kind, self.code, self.message, self.should_retry = kind, code, message, should_retry
        self.body = body or {}  # the whole error object: a charged one names its `payment` and `connect` block
        self.counted = "not counted"  # how a possibly paid call was counted against the model budget
        self.priced = False  # a charged answer whose payment was priced: its cost is known
        self.after_in_flight = False  # an earlier attempt of the call was refused as in flight: it may yet be paid

    @classmethod
    def of(cls, e: BaseException) -> ConnectRefusal | None:
        """The refusal a LiteLLM (OpenAI client) error carries in its HTTP response, or None (no Connect body)."""
        resp = getattr(e, "response", None)
        try:
            err = resp.json()["error"]
        except Exception:  # noqa: BLE001 - no response, not JSON, not OpenAI's error shape: not a Connect answer
            return None
        if not isinstance(err, dict):
            return None
        headers = getattr(resp, "headers", None) or {}
        fields = (str(err.get(k) or "") for k in ("type", "code", "message"))
        return cls(*fields, headers.get("x-should-retry"), err)

    def charge(self) -> tuple[int, str, str] | None:
        """(payment in base units, chain, mech) a charged answer names, or None where any of them is missing."""
        block = self.body.get("connect")
        block = block if isinstance(block, dict) else {}
        payment, chain, mech = self.body.get("payment"), block.get("chain"), block.get("mech")
        if self.kind != CHARGED or not isinstance(payment, int) or isinstance(payment, bool):
            return None
        if not (isinstance(chain, str) and chain and isinstance(mech, str) and mech):
            return None
        return payment, chain, mech

    def retryable(self) -> bool:
        """Never after a paid or possibly paid answer; a not-charged refusal a retry may clear (whatever the header
        says: an older Connect sends `x-should-retry: false` on every one), or the server's `x-should-retry: true`.
        Never a final not-sent refusal, whatever the header says."""
        if self.maybe_paid() and self.code != "request-in-flight":  # in-flight: the same key replays, never repays
            return False
        if self.code in CONNECT_FINAL:
            return False
        return (self.kind == NOT_CHARGED and self.code in CONNECT_RETRYABLE) or self.should_retry == "true"

    def maybe_paid(self) -> bool:
        """Whether this answer leaves open that the mech was paid: anything but a proven not-charged refusal, and a
        `request-in-flight` (that earlier attempt may still settle, paid)."""
        return self.kind not in UNPAID_KINDS or self.code == "request-in-flight"

    def counts_unknown(self) -> bool:
        """Whether this answer, ending the call, counts it as unknown: it may have been paid, or an earlier attempt
        of the call was in flight (and may yet settle, paid)."""
        return self.maybe_paid() or self.after_in_flight

    def error(self) -> ModelError:
        """The refusal as the agent tells the user: what it means, and what to do."""
        if self.code == "context_length_exceeded":
            return ContextTooLarge(f"{self.message}; /compact, or start a new session")
        hint = CONNECT_HINTS.get(self.code)
        if self.priced:
            return ModelError(
                f"Connect's model call failed: {self.message} ({hint + '; ' if hint else ''}it was paid for: not "
                f"resent; {self.counted})"
            )
        if self.counts_unknown():
            return ModelError(
                f"Connect's model call failed: {self.message} ({hint + '; ' if hint else ''}it may have been paid "
                f"for: not resent; its cost is unknown, {self.counted})"
            )
        text = self.message
        if self.code.startswith("token-") and "rule '" not in text:  # read by caps.explain, as Connect's refusals
            text = f"rule '{self.code}': {text}"
        return ModelError(f"Connect's model call failed: {explain(text)}" + (f" ({hint})" if hint else ""))


def billed_cost(chunks: list) -> float | None:
    """What the provider charged for a streamed call: OpenRouter's `usage.cost` on the stream's usage chunk."""
    for ch in reversed(chunks):
        u = getattr(ch, "usage", None)
        if u is None:
            continue
        c = getattr(u, "cost", None)
        if c is None:
            c = (getattr(u, "model_extra", None) or {}).get("cost")
        if c is not None:
            return float(c)
    return None


class LitellmModel:
    """tools=True: native tool calling with one `bash` tool. provider=<slug>: pin an OpenRouter provider
    (no fallbacks), as the harness leaderboard pins one provider per run. reasoning_effort=<level>: sent as
    LiteLLM's top-level `reasoning_effort` (left out of the request when not set)."""

    connect = False  # the chat mech through Connect's endpoint (for_connect)
    sleep = staticmethod(time.sleep)  # between Connect retries (tests replace it)

    def __init__(self, name: str, tools: bool = False, provider: str | None = None, **kwargs):
        self.name = name
        self.tools = tools
        self.kwargs = kwargs
        if provider:
            self.kwargs["extra_body"] = {"provider": {"only": [provider], "allow_fallbacks": False}}
        if name.startswith("openrouter/"):  # OpenRouter puts what it charged in the usage (usage.cost)
            self.kwargs.setdefault("extra_body", {})["usage"] = {"include": True}

    @classmethod
    def from_spec(cls, spec: str) -> LitellmModel:
        require_litellm()
        name, opts = parse_spec(spec)
        extra = {}
        if "reasoning_effort" in opts:
            effort = opts["reasoning_effort"]
            if effort not in REASONING_EFFORTS:
                raise ValueError(f"reasoning_effort must be one of {', '.join(REASONING_EFFORTS)}, not {effort!r}")
            extra["reasoning_effort"] = effort
        return cls(name, tools=bool(opts.get("tools")), provider=opts.get("provider"), **extra)

    @classmethod
    def for_connect(
        cls,
        model: str,
        base_url: str,
        token: str,
        budget: float | None = None,
        price_payment: Callable[[int, str, str], float | None] | None = None,
        expires_at: float | None = None,
        boot: str | None = None,
    ) -> LitellmModel:
        """The chat mech through Connect's OpenAI-compatible endpoint: `model` is Connect's model id (`chat@<chain>`
        or `chat@<mech address>`), `base_url` Connect's (its REST routes' root), `token` the bearer token the mech
        path uses. Not streamed: Connect streams only once it holds the whole answer, and the plain answer keeps
        Connect's `connect` block. No retries by LiteLLM or the OpenAI client: query retries under one
        Idempotency-Key, which Connect answers without paying again. The chat mech's 100,000-byte request limit
        holds here too.

        budget: the session's model budget in USD (--model-budget, as for mech:chat); None or inf: no budget. It is
        spent by what Connect bills (`usage.cost`) or, without it, by `connect.payment` priced by
        `price_payment(units, chain, mech)` with the chain and mech the `connect` block names (USD, or None). A call
        whose charge is still unknown (unpriced, or a possibly paid failure) counts as the rest of the budget, as
        MechModel counts a charge it can't read as the whole cap. Connect signs its own cap per request, so the last
        call may go past the budget by one call's price. A charged error answer (424 `connect_charged`) is priced the
        same way from its `payment` and its `connect` block's chain and mech.

        expires_at: the token's expiry (unix seconds), when the harness minted it: past it, calls are refused here
        with Connect's `token-expired` rule, not sent.

        boot: Connect's boot id before the first call, as `probe_connect` read it (build() reads it before anything
        is minted, and refuses a Connect without the endpoint); then the last one seen, from every answer."""
        m = cls(f"openai/{model}", api_base=f"{base_url.rstrip('/')}/v1", api_key=token, num_retries=0, max_retries=0)
        finite = budget is not None and not math.isinf(budget)
        m.connect, m.budget, m.spent, m.price_payment = True, budget if finite else None, 0.0, price_payment
        m.expires_at, m.boot = expires_at, boot
        m.max_prompt_bytes, m.target_bytes, m.output_bytes, m.summary_input_share = (
            MechModel.max_prompt_bytes,
            MechModel.target_bytes,
            MechModel.output_bytes,
            MechModel.summary_input_share,
        )
        return m

    def _completion(self, litellm, messages: list[dict], kwargs: dict):
        return litellm.completion(
            model=self.name, messages=messages, stream=True, stream_options={"include_usage": True}, **kwargs
        )

    def _connect_completion(self, litellm, messages: list[dict], kwargs: dict):
        """One logical call to Connect, every attempt under one Idempotency-Key, which Connect answers from the
        request it already has (while it runs, settled, or from its mech ledger) without paying again. Retried, at
        most CONNECT_RETRIES times: a not-charged refusal a retry may clear (or `x-should-retry: true`), and a
        failure with no Connect answer (a dropped connection, a timeout, a cut body, a plain-text 5xx). Never
        retried: Connect's charged and possibly-charged answers, and other refusals.

        Connect keeps what a key settled in memory, so a restart forgets it and a resend there would pay again. The
        model keeps Connect's `x-connect-boot-id` across calls (from `GET /v1/models` first, then from every answer,
        successes included). Once an attempt may have reached Connect, two signs of a restart stop the call, counted
        as unknown: a refused connection (Connect went away), and an answer whose boot id differs from the one known
        before or during the call. A plain answer from a restarted Connect is kept, its cost counted as unknown (the
        earlier attempt may have been paid as well). A boot id that changed between calls, with nothing pending, is
        only remembered. Conservative: a Connect that restarted between calls, before an attempt that then dropped,
        also counts the call as unknown, since the two cases look the same.

        A 4xx answer without a Connect body (other than a timeout, an in-flight or a paid status) is no answer of
        Connect's endpoint: nothing was paid, it isn't resent, and a 404 or 405 says this Connect has no chat
        endpoint."""
        kwargs["extra_headers"] = {**kwargs.get("extra_headers", {}), "Idempotency-Key": uuid.uuid4().hex}
        pending = False  # an earlier attempt may have reached Connect and may yet be paid

        def restarted(headers) -> bool:
            """Learn the boot id an answer carries; whether it shows a restart after a pending attempt."""
            seen = boot_id(headers)
            if seen is None:  # an older Connect, or no answer: nothing learned
                return False
            changed, self.boot = self.boot is not None and seen != self.boot, seen
            return pending and changed

        for attempt in range(CONNECT_RETRIES + 1):
            try:
                resp = litellm.completion(model=self.name, messages=messages, stream=False, **kwargs)
                resp.connect_restarted = restarted(getattr(resp, "_response_headers", None))
                return resp
            except Exception as e:
                if restarted(getattr(getattr(e, "response", None), "headers", None)):
                    raise self._maybe_paid(e, " (Connect restarted after an attempt that may have reached it)") from e
                refusal = ConnectRefusal.of(e)
                status = None if refusal else self._status(e)
                if status is not None and 400 <= status < 500 and status not in MAYBE_PAID_4XX:
                    why = NO_CHAT_ENDPOINT if status in (404, 405) else "no answer of Connect's chat endpoint"
                    if pending:  # an earlier attempt may have been paid all the same
                        raise self._maybe_paid(e, f" (HTTP {status}: {why})") from e
                    raise ModelError(f"Connect's model call failed: HTTP {status}: {why}; nothing was paid") from e
                if refusal is None:  # no Connect answer: a dropped connection, a timeout, a proxy's 500
                    if never_sent(e) and not pending:
                        raise ModelError(f"Connect isn't reachable ({e}): nothing was sent, nothing paid") from e
                    if never_sent(e):  # refused after an attempt that may have reached it: Connect went away
                        went = " (Connect went away after an attempt that may have reached it)"
                        raise self._maybe_paid(e, went) from e
                    pending = True
                    if attempt == CONNECT_RETRIES:
                        raise self._maybe_paid(e, f" after {attempt} retries under its Idempotency-Key") from e
                else:
                    refusal.after_in_flight = pending
                    pending = pending or refusal.code == "request-in-flight"
                    if attempt == CONNECT_RETRIES or not refusal.retryable():
                        if not refusal.counts_unknown():
                            raise refusal.error() from e
                        priced = self._price_charge(refusal)
                        if priced is not None:
                            refusal.priced, refusal.counted = True, f"counted at its price, ${priced:.4f}"
                            err = with_cost(refusal.error(), priced)
                            err.model_cost_source = "priced"
                            raise err from e
                        amount, refusal.counted = self._count_unknown()
                        raise with_cost(refusal.error(), amount) from e
            except BaseException as e:  # Ctrl-C while Connect works: it still pays the mech after the client hangs up
                e.model_cost = self._count_unknown()[0]
                raise
            try:
                self.sleep(CONNECT_BACKOFF_S * 2**attempt)
            except BaseException as e:  # Ctrl-C between attempts: an earlier one may yet be paid
                if pending:
                    e.model_cost = self._count_unknown()[0]
                raise
        raise AssertionError("unreachable")  # pragma: no cover - the loop returns or raises

    def _status(self, e: BaseException) -> int | None:
        """The HTTP status of an answer that came from Connect's URL, or None: LiteLLM makes up a response for some
        errors (a timeout, a refused connection), addressed elsewhere."""
        resp = getattr(e, "response", None)
        try:
            url = str(resp.request.url)
        except (AttributeError, RuntimeError):  # no response, or one without its request
            return None
        return resp.status_code if url.startswith(self.kwargs["api_base"]) else None

    def _price(self, units: int, chain: str, mech: str) -> float | None:
        """A payment in USD, or None where it can't be priced (then counted as unknown)."""
        if self.price_payment is None:
            return None
        try:
            return self.price_payment(units, chain, mech)
        except Exception:  # noqa: BLE001 - an unpriceable charge counts as unknown, never as unpaid
            return None

    def _price_charge(self, refusal: ConnectRefusal) -> float | None:
        """A charged answer's payment in USD, counted into `spent`, on the chain and mech it names; None otherwise."""
        charge = refusal.charge()
        priced = self._price(*charge) if charge else None
        if priced is not None:
            self.spent += priced
        return priced

    def _maybe_paid(self, e: BaseException, when: str = "") -> ModelError:
        """A Connect call that failed without proof that nothing was paid: counted as unknown, not resent."""
        amount, counted = self._count_unknown()
        return with_cost(
            ModelError(
                f"Connect's model call failed{when}: {type(e).__name__}: {e} (it may have been paid for: not resent; "
                f"its cost is unknown, {counted})"
            ),
            amount,
        )

    def _count_unknown(self) -> tuple[float, str]:
        """Count a Connect call whose charge is unknown: the rest of the model budget. (USD counted, how it was.)"""
        if self.budget is None:
            return 0.0, "not counted: the session has no finite model budget"
        left = max(self.budget - self.spent, 0.0)
        self.spent += left
        return left, f"counted as the rest of the model budget, ${left:.4f}"

    def _connect_cost(self, resp) -> tuple[float, str]:
        """What a Connect answer cost, counted into `spent`: `usage.cost` (billed), else `connect.payment` priced in
        USD (priced) on the chain and mech the block names, else the rest of the budget (unknown). A null
        `usage.cost` is no figure. An answer from a restarted Connect counts as unknown: an earlier attempt may
        have been paid too."""
        if getattr(resp, "connect_restarted", False):
            return self._count_unknown()[0], "unknown"
        usage = getattr(resp, "usage", None)
        cost = getattr(usage, "cost", None) if usage is not None else None
        if cost is not None:
            self.spent += float(cost)
            return float(cost), "billed"
        block = getattr(resp, "connect", None)
        block = block if isinstance(block, dict) else {}
        payment, chain, mech = block.get("payment"), block.get("chain"), block.get("mech")
        priced = None
        named = isinstance(chain, str) and isinstance(mech, str) and chain and mech
        if named and isinstance(payment, int) and not isinstance(payment, bool):
            priced = self._price(payment, chain, mech)
        if priced is not None:
            self.spent += priced
            return priced, "priced"
        return self._count_unknown()[0], "unknown"

    def _connect_query(self, litellm, messages: list[dict], on_token) -> dict:
        if refusal := expired(self.expires_at, ConnectClient.clock()):
            raise ModelError(f"Connect's model call failed: {explain(refusal)}")
        if self.budget is not None and self.spent >= self.budget:
            raise ModelError(f"model budget exhausted (${self.spent:.4f} of ${self.budget:.4f} spent)")
        resp = self._connect_completion(litellm, messages, dict(self.kwargs))  # no `stop`: the chat mech ignores it
        cost, source = self._connect_cost(resp)  # counted first: nothing below may lose a paid call's charge
        try:
            message = resp.choices[0].message if resp.choices else None
            content = getattr(message, "content", None) or ""
            if not content.strip():  # paid, and no reply: an error, never an empty reply (or an empty summary)
                raise ModelError(
                    f"Connect's model call returned no text (paid: not resent; its cost is counted, {source})"
                )
            # what `stop` would have done: the reply ends before the observation it wrote itself
            text = content.split(STOP, 1)[0]
            if on_token and text:
                on_token(text)  # one chunk, as the chat mech answers
        except BaseException as e:  # the call was paid all the same: the agent counts it
            e.model_cost, e.model_cost_source = cost, source
            raise
        usage = getattr(resp, "usage", None)
        out = {
            "content": text,
            "cost": cost,
            "cost_source": source,
            "usage": usage.model_dump() if hasattr(usage, "model_dump") else {},
        }
        if getattr(resp, "connect_restarted", False):
            out["notice"] = RESTARTED_NOTICE
        return out

    def query(self, messages: list[dict], on_token: Callable[[str], None] | None = None) -> dict:
        litellm = import_litellm()
        if self.connect:
            return self._connect_query(litellm, messages, on_token)

        # rate limits and timeouts are retried with backoff
        kwargs = {"stop": [STOP], "num_retries": 3, **self.kwargs}
        if self.tools:
            kwargs.update(tools=[BASH_TOOL], tool_choice="auto")
        try:
            resp = self._completion(litellm, messages, kwargs)
        except litellm.exceptions.BadRequestError:
            kwargs.pop("stop")  # some providers reject stop sequences
            resp = self._completion(litellm, messages, kwargs)
        chunks, parts = [], []
        for ch in resp:
            chunks.append(ch)
            delta = ch.choices[0].delta.content if ch.choices else None
            if delta:
                parts.append(delta)
                if on_token:
                    on_token(delta)
        text = "".join(parts)
        full = litellm.stream_chunk_builder(chunks, messages=messages)
        cost, source = billed_cost(chunks), "billed"
        if cost is None:  # no provider charge in the stream: estimate from tokens and the registered price
            source = "estimate"
            try:
                cost = float(litellm.completion_cost(completion_response=full))
            except Exception:  # noqa: BLE001 - litellm raises varied errors for models without a price entry
                cost = 0.0
        usage = getattr(full, "usage", None)
        out = {
            "content": text,
            "cost": cost,
            "cost_source": source,
            "usage": usage.model_dump() if hasattr(usage, "model_dump") else {},
        }
        calls = getattr(full.choices[0].message, "tool_calls", None) if full and full.choices else None
        if calls:
            out["tool_calls"] = []
            for c in calls:
                try:
                    cmd = json.loads(c.function.arguments or "{}").get("command", "")
                except ValueError:
                    cmd = ""
                out["tool_calls"].append(
                    {"id": c.id, "name": c.function.name, "arguments": c.function.arguments, "command": cmd}
                )
        return out


class MechModel:
    """A completion bought from a marketplace mech, off-chain.

    Calls go straight from the harness to the connect server (not through the
    agent's broker): the user sets a model budget for the session instead of
    approving each call. The prompt is the messages list as JSON, for mech tools that take a chat.
    """

    # The chat mech's request limit is 100,000 bytes: it refuses a longer prompt and still charges for it. The prompt
    # is json.dumps(messages), ASCII, which is the agent's own measure of the history: it keeps the history under
    # 90,000 bytes and cuts each command's output to 12,000.
    # Cost: model replies can't be masked, so very large ones (around 40 KB or more each, e.g. long heredoc file
    # writes) make the agent summarise on most steps, roughly doubling the mech calls. If that shows up in practice,
    # the fix is a higher request cap on the chat mech's side: the 100 KB limit is the mech's, not the agent's.
    max_prompt_bytes = 100_000  # a longer prompt is refused here, before it is paid for
    target_bytes = 90_000
    output_bytes = 12_000
    # the summary request's share of target_bytes: the chat mech's reply is bounded (4,096 tokens, reasoning
    # included), so a summary request near the limit can spend it all before answering
    summary_input_share = 0.5

    def __init__(
        self,
        client: ConnectClient,
        tool: str,
        priority_mech: str | None = None,
        budget: int | None = None,
        timeout: int = 300,
    ):
        self.client = client
        self.tool = tool
        self.priority_mech = priority_mech
        self.budget = budget  # total base units of the payment token this session may spend on the model
        self.spent = 0
        self.timeout = timeout

    def query(self, messages: list[dict], on_token: Callable[[str], None] | None = None) -> dict:
        cap = None
        if self.budget is not None:
            cap = self.budget - self.spent  # the mech refuses before payment if it costs more
            if cap <= 0:
                raise ModelError(f"model budget exhausted ({self.spent} of {self.budget} base units spent)")
        prompt = json.dumps(messages)
        if (size := len(prompt.encode())) > self.max_prompt_bytes:
            raise ModelError(
                f"the request is {size} bytes, over the chat mech's {self.max_prompt_bytes}-byte limit: not sent "
                "(nothing paid); /compact, or start a new session"
            )
        args = {
            "prompt": prompt,
            "tool": self.tool,
            "legacy_on_chain": False,
            "timeout": self.timeout,
            "request_id": f"olas-ocb-agent-{uuid.uuid4().hex}",
        }
        for k, v in (("priority_mech", self.priority_mech), ("max_payment", cap)):
            if v is not None:
                args[k] = v
        t0, paid = time.time(), None
        try:
            res = self.client.call_tool("mech_request", args)
            paid = mech_charge(res, cap)  # the charge is in mech_request's answer; Connect's mech_result has none
            pending = list(res.get("pending_request_ids") or [])
            while pending and time.time() - t0 < 2 * self.timeout:  # paid already: resume, never resend
                res = self.client.call_tool("mech_result", {"request_id": pending[0]})
                if "payment" in res:
                    paid = mech_charge(res, cap)
                if res.get("delivered") is False:  # Connect's mech_result: not delivered yet, poll again
                    continue
                pending = list(res.get("pending_request_ids") or [])
        except ConnectError as e:
            if paid is not None:  # the request went out (paid) and only the follow-up failed: count it
                self.spent += paid
            if "exceeds max_payment" in str(e) and self.budget is not None:
                err = ModelError(
                    f"model budget exhausted: the next call costs more than the "
                    f"{self.budget - self.spent} base units left ({e})"
                )
            else:
                err = ModelError(f"mech model call failed: {explain(str(e))}")  # e.g. the token's expiry
            if paid is not None:  # paid (in `spent`, base units): the agent counts the call too
                err.model_cost, err.model_cost_source = 0.0, None
            raise err from e
        except BaseException:  # Ctrl-C once mech_request went out: Connect pays all the same; unread, the whole cap
            self.spent += (cap or 0) if paid is None else paid
            raise
        self.spent += paid  # counted before parsing: a paid call is spent even if unreadable
        try:
            text = extract_mech_answer(res)
        except ModelError as e:  # paid (in `spent`, base units): the agent counts the call too
            e.model_cost, e.model_cost_source = 0.0, None
            raise
        if on_token:
            on_token(text)  # no token streaming over the marketplace: one chunk
        return {"content": text, "cost": 0.0, "usage": {"mech_payment": paid, "latency_s": round(time.time() - t0, 2)}}


def mech_charge(res: dict, cap: int | None) -> int:
    """Base units a mech_request answer says it charged. `payment` is the integer charge; a Connect that merges the
    mech report's payment label into the answer puts a dict there, and an answer may carry none: then the call
    counts as the whole cap, never less than it could have cost, and never crashes after it was paid."""
    p = res.get("payment")
    if p is None or isinstance(p, bool):
        return cap or 0
    try:
        return max(int(p), 0)
    except (TypeError, ValueError, OverflowError):
        return cap or 0


TEXT_KEYS = ("content", "text", "completion")
WRAPPER_KEYS = ("response", "result")


def _message(item):
    """Descend a delivery's wrappers to the message holding the completion. A mech's inline off-chain delivery is
    two deep ({request_id, status, content_cid, response: {schema_version, result: <text>, tool, cost_dict}}); a
    result file, or a delivery already unwrapped once, is one deep ({result: <text>})."""
    for _ in WRAPPER_KEYS:
        if not isinstance(item, dict) or any(k in item for k in TEXT_KEYS):
            break
        key = next((k for k in WRAPPER_KEYS if k in item), None)
        if key is None:
            break
        item = item[key]
    return item


def extract_mech_answer(res: dict) -> str:
    """The completion in a mech answer: mech_request's `delivery_results` (first delivery), mech_result's `result`,
    then Connect's own reading of it (top-level `completion`), which also renders native tool calls. A delivery with
    no text (its result None, empty or blank, e.g. a reply cut off before it began), no tool calls and no completion
    is a ModelError, never an empty reply: the call was paid all the same, and MechModel has counted it. A blank
    text beside tool calls, with no completion (an older Connect), is the delivery as JSON, as any unread one."""
    results = res.get("delivery_results") or ({"r": res["result"]} if "result" in res else {})
    completion = res.get("completion") if isinstance(res.get("completion"), str) else None
    if completion is not None and not completion.strip():
        completion = None
    if not results:
        if completion is not None:
            return completion
        raise ModelError(f"mech delivered no result: {json.dumps(res)[:300]}")
    message = _message(next(iter(results.values())))
    text = message
    if isinstance(message, dict):
        text = next((message[k] for k in TEXT_KEYS if isinstance(message.get(k), str)), None)
    if isinstance(text, str) and text.strip():
        return text
    if completion is not None:
        return completion
    calls = isinstance(message, dict) and message.get("tool_calls")
    if message is None or (isinstance(text, str) and not calls):  # None, or a blank text with no tool calls
        raise ModelError(f"mech delivered an empty result (paid, no text): {json.dumps(res)[:300]}")
    return json.dumps(message) if isinstance(message, (dict, list)) else str(message)


class ScriptedModel:
    """replies: list of strings (consumed in order) or a function(messages) -> str."""

    def __init__(self, replies):
        self.replies = replies
        self.i = 0

    def query(self, messages: list[dict], on_token=None) -> dict:
        if callable(self.replies):
            text = self.replies(messages)
        else:
            text = "I have nothing further to do." if self.i >= len(self.replies) else self.replies[self.i]
            self.i += 1
        if on_token:
            on_token(text)
        return {"content": text, "cost": 0.0, "usage": {}}
