"""Model backends. All take the chat message list and return {"content", "cost", "usage"}.

- ConnectModel: the chat mech of the Olas marketplace through Pearl Connect's OpenAI-compatible endpoint
  (POST /v1/chat/completions; Connect pays the mech, no API key). The CLI's default (`connect:chat`). Standard
  library only, so Pearl's install, with no model extra, runs it.
- LitellmModel: any provider litellm supports (bring-your-own-key, evals); needs the [litellm] extra.
- ScriptedModel: deterministic replies for tests and oracle runs.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import math
import re
import socket
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable

from . import __version__
from .call_view import clean_reason
from .caps import explain
from .connect_client import NO_REDIRECTS, ConnectClient, expired


class ModelError(RuntimeError):
    pass


class ContextTooLarge(ModelError):
    """A request, or a message, that doesn't fit the model's context: refused before it is sent (nothing paid)."""


class ConnectUnavailable(ModelError):
    """Connect itself failed: unreachable, gone or restarted, or no answer after the retries; or the mech's own model
    provider failed every run (a rate limit or a 5xx in `failed_runs`). A provider failure: never asked again."""


class AnswerUnusable(ModelError):
    """Connect's `mech-answer-unusable`: paid, no text; never resent (the agent's rule: docs/DESIGN.md, Models)."""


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
            with NO_REDIRECTS.open(req, timeout=timeout) as resp:  # nosec B310 - Connect's own URL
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
CONNECT_TIMEOUT_S = 960.0  # one attempt's wait for Connect's answer (Connect waits on the mech), as ConnectClient's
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
NO_CHAT_ENDPOINT = "this Connect has no chat endpoint; upgrade Connect to v0.1.29 or later"
# a failed run's error (the mech's "<ExceptionType>: <message>") that is its model provider's failure: a rate limit,
# a 5xx or an unavailable service. Asking again soon would fail the same way. A status needs its HTTP/status/code
# word or requests' "<status> Server Error", so a number elsewhere (a truncated reply's token count) isn't one; a
# truncated reply is never one, whatever else its text says. Matched on the whole raw text, before it is cleaned.
PROVIDER_FAILURE = re.compile(
    r"^(?!TruncatedCompletionError\b).*?(?:"
    r"(?:\b|_)(?:HTTP|status|code)\b\W{0,3}(?:429|5\d\d)\b|\b(?:429|5\d\d) (?:Client|Server) Error"
    r"|Rate[ _-]?Limit|Too Many Requests|\bunavailable\b|ServiceUnavailable|Overloaded"
    r"|Internal ?Server ?Error|Bad ?Gateway|Gateway ?Time-?out)",
    re.I | re.S,
)
# 4xx statuses Connect answers about a request that may be paid: in flight (409), paid (424); and a timeout (408)
MAYBE_PAID_4XX = (408, 409, 424)
# the error types that prove nothing was paid: Connect's not-charged, and OpenAI's refusals before any work
UNPAID_KINDS = (NOT_CHARGED, "invalid_request_error", "authentication_error", "permission_error", "rate_limit_error")
# the failures that prove an attempt never reached Connect: the connection was refused, or the host name didn't
# resolve. urllib raises both (as a URLError's reason) before a byte of the request is written.
NEVER_SENT = (ConnectionRefusedError, socket.gaierror)


def never_sent(e: BaseException | None) -> bool:
    """Whether a failed attempt never reached Connect: a refused connection or an unresolved host name, before
    anything was written. Anything else may have come after payment: a timeout, a reset, a connection dropped or an
    answer cut short, an unreadable answer, and any HTTP error status (an answer of Connect's, read on its own)."""
    if e is None or isinstance(e, urllib.error.HTTPError):
        return False
    reason = e.reason if isinstance(e, urllib.error.URLError) else e
    return isinstance(reason, NEVER_SENT)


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
        """The refusal an HTTP error answer carries in its body, or None: no HTTP answer, or a body that is cut
        short, unreadable, not JSON or not OpenAI's error shape (no answer of Connect's endpoint). Reads the body."""
        if not isinstance(e, urllib.error.HTTPError):
            return None
        try:
            err = json.loads(e.read())["error"]
        except Exception:  # noqa: BLE001 - cut short, not JSON, not OpenAI's error shape: not a Connect answer
            return None
        finally:
            with contextlib.suppress(Exception):
                e.close()  # its connection: read once, never again
        if not isinstance(err, dict):
            return None
        headers = e.headers if hasattr(e.headers, "get") else {}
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

    def failed_run(self) -> str | None:
        """The first error a `mech-answer-unusable` answer's `failed_runs` names ({request id: {error, fault}}, the
        mech failing every run), or None: a delivery that held no text, or no usable entry."""
        runs = self.body.get("failed_runs")
        for run in runs.values() if isinstance(runs, dict) else ():
            error = run.get("error") if isinstance(run, dict) else None
            if isinstance(error, str) and error.strip():
                return error.strip()
        return None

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
        paid = AnswerUnusable if self.code == "mech-answer-unusable" else ModelError
        run = self.failed_run() if paid is AnswerUnusable else None
        # the mech's text, classified whole, is shown and kept only cleaned: one line, no escapes, TEXT_MAX chars
        if run is not None and PROVIDER_FAILURE.search(run):  # not a cut-off reply: asking again would fail the same
            paid, hint = ConnectUnavailable, f"the chat mech's model provider failed: {clean_reason(run)}"
        elif run is not None:
            hint = f"{hint}; the mech reported: {clean_reason(run)}"
        if self.priced:
            return paid(
                f"Connect's model call failed: {self.message} ({hint + '; ' if hint else ''}it was paid for: not "
                f"resent; {self.counted})"
            )
        if self.counts_unknown():
            return paid(
                f"Connect's model call failed: {self.message} ({hint + '; ' if hint else ''}it may have been paid "
                f"for: not resent; its cost is unknown, {self.counted})"
            )
        text = self.message
        if self.code.startswith("token-") and "rule '" not in text:  # read by caps.explain, as Connect's refusals
            text = f"rule '{self.code}': {text}"
        return ModelError(f"Connect's model call failed: {explain(text)}" + (f" ({hint})" if hint else ""))


def _json_object(raw: bytes) -> dict:
    """A 2xx answer's body as a JSON object; ValueError otherwise (no usable answer: it may have been paid)."""
    answer = json.loads(raw)
    if not isinstance(answer, dict):
        raise ValueError(f"Connect's answer is not a JSON object: {raw[:80]!r}")
    return answer


def _content(answer: dict) -> str:
    """The reply text of a chat completion answer (`choices[0].message.content`); "" where there is none."""
    choices = answer.get("choices")
    first = choices[0] if isinstance(choices, list) and choices else None
    message = first.get("message") if isinstance(first, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    return content if isinstance(content, str) else ""


def _number(v) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


class ConnectModel:
    """The chat mech through Connect's OpenAI-compatible endpoint, over the standard library.

    `model` is Connect's model id (`chat@<chain>` or `chat@<mech address>`), `base_url` Connect's (its REST routes'
    root), `token` the bearer token the model's calls use. One unstreamed POST per attempt: Connect streams only once
    it holds the whole answer, and the plain answer keeps Connect's `connect` block.

    budget: the session's model budget in USD (--model-budget); None or inf: no budget. It is spent by what Connect
    bills (`usage.cost`) or, without it, by `connect.payment` priced by `price_payment(units, chain, mech)` with the
    chain and mech the `connect` block names (USD, or None). A call whose charge is still unknown (unpriced, or a
    possibly paid failure) counts as the rest of the budget: never less than it could have cost. Connect signs its
    own cap per request, so the last call may go past the budget by one call's price. A charged error answer (424
    `connect_charged`) is priced the same way from its `payment` and its `connect` block's chain and mech.

    expires_at: the token's expiry (unix seconds), when the harness minted it: past it, calls are refused here with
    Connect's `token-expired` rule, not sent.

    boot: Connect's boot id before the first call, as `probe_connect` read it (build() reads it before anything is
    minted, and refuses a Connect without the endpoint); then the last one seen, from every answer."""

    connect = True  # a marketplace model Connect pays for: its spend is in USD, against --model-budget
    sleep = staticmethod(time.sleep)  # between attempts (tests replace it)
    timeout = CONNECT_TIMEOUT_S
    last_key: str | None = None  # the Idempotency-Key of the latest call

    # The chat mech's request limit is 100,000 bytes: it refuses a longer prompt and still charges for it. The request
    # is the messages as JSON, which is the agent's own measure of the history: it keeps the history under 90,000
    # bytes and cuts each command's output to 12,000.
    # Cost: model replies can't be masked, so very large ones (around 40 KB or more each, e.g. long heredoc file
    # writes) make the agent summarise on most steps, roughly doubling the mech calls. If that shows up in practice,
    # the fix is a higher request cap on the chat mech's side: the 100 KB limit is the mech's, not the agent's.
    max_prompt_bytes = 100_000  # a longer request is refused before it is sent
    target_bytes = 90_000
    output_bytes = 12_000
    # the summary request's share of target_bytes: the chat mech's reply is bounded (4,096 tokens, reasoning
    # included), so a summary request near the limit can spend it all before answering
    summary_input_share = 0.5

    def __init__(
        self,
        model: str,
        base_url: str,
        token: str,
        budget: float | None = None,
        price_payment: Callable[[int, str, str], float | None] | None = None,
        expires_at: float | None = None,
        boot: str | None = None,
    ):
        self.model, self.token = model, token
        self.url = f"{base_url.rstrip('/')}/v1/chat/completions"
        finite = budget is not None and not math.isinf(budget)
        self.budget, self.spent, self.price_payment = budget if finite else None, 0.0, price_payment
        self.expires_at, self.boot = expires_at, boot

    def _request(self, body: bytes, key: str) -> urllib.request.Request:
        """The attempt's request; a ValueError (a URL urllib can't use) before anything is sent."""
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Idempotency-Key": key,
            "User-Agent": f"olas-ocb-agent/{__version__}",
        }
        return urllib.request.Request(self.url, data=body, headers=headers, method="POST")

    def _send(self, req: urllib.request.Request):
        """One attempt: (headers, body) of Connect's 2xx answer. urllib's failures as they come: an HTTPError for an
        error status, a 3xx included (never followed: urllib would resend the POST as a GET and carry the token to
        another host), a URLError for a connection that couldn't be made or written to, and a timeout, a reset or a
        cut body as raised while the answer is awaited or read."""
        with NO_REDIRECTS.open(req, timeout=self.timeout) as resp:  # nosec B310 - Connect's own URL
            return resp.headers, resp.read()

    def _completion(self, messages: list[dict]) -> tuple[dict, bool]:
        """One logical call to Connect: (the answer, whether Connect restarted during it). Every attempt goes under
        one Idempotency-Key, which Connect answers from the request it already has (while it runs, settled, or from
        its mech ledger) without paying again. Retried, at most CONNECT_RETRIES times: a not-charged refusal a retry
        may clear (or `x-should-retry: true`), and a failure with no Connect answer (a dropped connection, a timeout,
        a cut body, a plain-text 5xx). Never retried: Connect's charged and possibly-charged answers, and other
        refusals.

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
        key = self.last_key = uuid.uuid4().hex  # the agent's timing log names it (Connect's completion id ends with it)
        body = json.dumps({"model": self.model, "messages": messages}).encode()  # no `stop`: the chat mech ignores it
        try:
            req = self._request(body, key)
        except ValueError as e:  # nothing sent: no attempt to count
            raise ModelError(f"Connect's model call failed: {e} ({self.url}): nothing was sent, nothing paid") from e
        pending = False  # an earlier attempt may have reached Connect and may yet be paid
        start = self.spent  # what this call adds to `spent` is its cost, also when Ctrl-C cuts it short

        def restarted(headers) -> bool:
            """Learn the boot id an answer carries; whether it shows a restart after a pending attempt."""
            seen = boot_id(headers)
            if seen is None:  # an older Connect, or no answer: nothing learned
                return False
            changed, self.boot = self.boot is not None and seen != self.boot, seen
            return pending and changed

        for attempt in range(CONNECT_RETRIES + 1):
            try:
                try:
                    headers, raw = self._send(req)
                    answer = _json_object(raw)  # a body that isn't one: no usable answer, and it may have been paid
                    return answer, restarted(headers)
                except Exception as e:
                    answered = isinstance(e, urllib.error.HTTPError)  # an error status: Connect's answer, or a proxy's
                    if restarted(e.headers if answered else None):
                        went = " (Connect restarted after an attempt that may have reached it)"
                        raise self._maybe_paid(e, went, ConnectUnavailable) from e
                    refusal = ConnectRefusal.of(e)
                    status = e.code if answered and refusal is None else None
                    if status is not None and 400 <= status < 500 and status not in MAYBE_PAID_4XX:
                        why = NO_CHAT_ENDPOINT if status in (404, 405) else "no answer of Connect's chat endpoint"
                        if pending:  # an earlier attempt may have been paid all the same
                            raise self._maybe_paid(e, f" (HTTP {status}: {why})") from e
                        raise ModelError(f"Connect's model call failed: HTTP {status}: {why}; nothing was paid") from e
                    if refusal is None:  # no Connect answer: a dropped connection, a timeout, a cut body, a proxy's 500
                        if never_sent(e) and not pending:
                            why = f"Connect isn't reachable ({e}): nothing was sent, nothing paid"
                            raise ConnectUnavailable(why) from e
                        if never_sent(e):  # refused after an attempt that may have reached it: Connect went away
                            went = " (Connect went away after an attempt that may have reached it)"
                            raise self._maybe_paid(e, went, ConnectUnavailable) from e
                        pending = True
                        if attempt == CONNECT_RETRIES:
                            went = f" after {attempt} retries under its Idempotency-Key"
                            raise self._maybe_paid(e, went, ConnectUnavailable) from e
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
            except Exception:
                raise
            except BaseException as e:  # Ctrl-C while Connect works, or while its error answer is read or priced:
                e.model_cost = self._interrupted(start)  # it still pays the mech after the client hangs up
                raise
            try:
                self.sleep(CONNECT_BACKOFF_S * 2**attempt)
            except BaseException as e:  # Ctrl-C between attempts: an earlier one may yet be paid
                if pending:
                    e.model_cost = self._interrupted(start)
                raise
        raise AssertionError("unreachable")  # pragma: no cover - the loop returns or raises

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

    def _maybe_paid(self, e: BaseException, when: str = "", kind: type[ModelError] = ModelError) -> ModelError:
        """A Connect call that failed without proof that nothing was paid: counted as unknown, not resent."""
        amount, counted = self._count_unknown()
        return with_cost(
            kind(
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

    def _interrupted(self, start: float) -> float:
        """A call cut short (Ctrl-C) after it may have been paid: counted as unknown; what the call added to `spent`
        since `start`, whatever was priced before the interrupt included, so the session's totals keep all of it."""
        self._count_unknown()
        return self.spent - start

    def _cost(self, answer: dict, restarted: bool = False) -> tuple[float, str]:
        """What a Connect answer cost, counted into `spent`: `usage.cost` (billed), else `connect.payment` priced in
        USD (priced) on the chain and mech the block names, else the rest of the budget (unknown). A null or
        non-numeric `usage.cost` is no figure. An answer from a restarted Connect counts as unknown: an earlier
        attempt may have been paid too."""
        if restarted:
            return self._count_unknown()[0], "unknown"
        usage = answer.get("usage")
        cost = _number(usage.get("cost")) if isinstance(usage, dict) else None
        if cost is not None:
            self.spent += cost
            return cost, "billed"
        block = answer.get("connect")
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

    def query(self, messages: list[dict], on_token: Callable[[str], None] | None = None) -> dict:
        self.last_key = None  # a call refused here, before any key, names none (never the previous call's)
        if refusal := expired(self.expires_at, ConnectClient.clock()):
            raise ModelError(f"Connect's model call failed: {explain(refusal)}")
        if self.budget is not None and self.spent >= self.budget:
            raise ModelError(f"model budget exhausted (${self.spent:.4f} of ${self.budget:.4f} spent)")
        answer, restarted = self._completion(messages)
        start = self.spent
        try:
            cost, source = self._cost(answer, restarted)  # counted first: nothing below may lose a paid call's charge
        except BaseException as e:  # Ctrl-C while it is priced: the call was paid all the same
            e.model_cost = self._interrupted(start)
            raise
        try:
            content = _content(answer)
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
        usage = answer.get("usage")
        out = {
            "content": text,
            "cost": cost,
            "cost_source": source,
            "usage": usage if isinstance(usage, dict) else {},
        }
        if restarted:
            out["notice"] = RESTARTED_NOTICE
        return out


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

    def _completion(self, litellm, messages: list[dict], kwargs: dict):
        return litellm.completion(
            model=self.name, messages=messages, stream=True, stream_options={"include_usage": True}, **kwargs
        )

    def query(self, messages: list[dict], on_token: Callable[[str], None] | None = None) -> dict:
        litellm = import_litellm()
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
        try:
            for ch in resp:
                chunks.append(ch)
                delta = ch.choices[0].delta.content if ch.choices else None
                if delta:
                    parts.append(delta)
                    if on_token:
                        on_token(delta)
        except BaseException as e:
            if chunks:  # the stream had started: the provider may bill the partial reply, its cost is unknown
                with_cost(e, 0.0).model_cost_source = "unknown"
            raise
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
