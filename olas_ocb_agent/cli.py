"""olas-ocb-agent REPL.

    ocb-agent                                          # the user's Pearl Connect workspace, on the chat mech
    python -m olas_ocb_agent.cli --dir . --model litellm:anthropic/claude-sonnet-5-5
    python -m olas_ocb_agent.cli -p "what's in my safe?"   # one turn, headless
    python -m olas_ocb_agent.cli --resume last
    ocb-agent -p "task" --approval auto --output json          # headless, e.g. a benchmark: one JSON object on stdout
    ocb-agent -p "next" --attended --resume <id> --output json # a multi-turn session, one turn per process
    ocb-agent --list-sessions

In the REPL: /compact, /cost, /exit. Ctrl-C stops the running command (and cancels an approval prompt).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import select
import signal
import sys
import threading
import time
import unicodedata
import urllib.error
from decimal import Decimal, InvalidOperation
from pathlib import Path

from . import __version__
from .agent import UI, AgentConfig
from .call_view import clean, is_address, printable
from .caps import AUTO, DEFAULT_MECH_PER_SESSION, SESSION_TOKEN_TTL_S, SessionCaps
from .chains import NATIVE_ERC20_FACES, fmt_usd, parse_prices
from .connect_client import SHIM_ENV
from .model import ConnectUnavailable, ModelError, import_litellm
from .policy import (
    APPROVAL_CANCELLED,
    APPROVAL_TIMEOUT,
    CALL_DEADLINE_S,
    INPUT_CLOSED,
    NO_APPROVER,
    Closed,
)
from .runtime import SessionNotFound, build, list_sessions, session_started
from .screen import SCREEN
from .workspace import CACHE_VARS, discover_connect_workspace

DIM, BOLD, YEL, RED, RST = "\033[2m", "\033[1m", "\033[33m", "\033[31m", "\033[0m"
CLOSED = object()  # _read_line's answer when the question was closed


APPROVAL_TIMEOUT_S = CALL_DEADLINE_S  # an unanswered approval is refused after 10 minutes
# --model's default, which Pearl's install (no model extra) must be able to start
DEFAULT_MODEL = "connect:chat"
WRAP_INDENT = 17  # must stay deeper than the column where the prompt's values start (call_view.py's render, _field)
MIN_COLUMNS = 20  # a narrower terminal is wrapped as if this wide
DEFAULT_COLUMNS = 80  # for a terminal that doesn't say


def palette(on: bool) -> tuple[str, str, str, str, str]:
    """(DIM, BOLD, YEL, RED, RST) when `on`, else five empty strings: no ANSI codes in a pipe or a file."""
    return (DIM, BOLD, YEL, RED, RST) if on else ("",) * 5


def _columns() -> int | None:
    """The width of the terminal the prompt is read at: stdout's, or stdin's if stdout is piped (`| tee log`). None if
    neither is a terminal."""
    for stream in (sys.stdout, sys.stdin):
        with contextlib.suppress(OSError, ValueError):
            if columns := os.get_terminal_size(stream.fileno()).columns:
                return columns
    return DEFAULT_COLUMNS if sys.stdout.isatty() or sys.stdin.isatty() else None


def _wrapped(text: str, columns: int | None) -> str:
    """Text with its long lines wrapped and indented, so that no value can start a line that looks like a fact. A word
    is cut only if it doesn't fit on a line of its own."""
    if columns is None:
        return text
    width = max(columns, MIN_COLUMNS) - 1
    indent = " " * min(WRAP_INDENT, width // 2)
    out = []
    for full in text.split("\n"):
        line = full
        while (fits := _fitting(line, width)) < len(line):
            margin = len(line) - len(line.lstrip())
            cut = max(fits, margin + 1)
            space = line.rfind(" ", margin, fits + 1)
            if space > margin:
                word = indent + line[space:].lstrip().split(" ")[0]
                cut = space if _fitting(word, width) == len(word) else cut
            out.append(line[:cut])
            line = indent + line[cut:].lstrip()
        out.append(line)
    return "\n".join(out)


def _fitting(line: str, width: int) -> int:
    """How many of a line's characters fit in width cells."""
    for i, c in enumerate(line):
        width -= 2 if unicodedata.east_asian_width(c) in ("W", "F", "A") else 1
        if width < 0:
            return i
    return len(line)


@SCREEN.question()
def approver(prompt: str, closed: Closed, timeout: float = APPROVAL_TIMEOUT_S) -> bool | str:
    """True (yes), False (no), or the policy's rule when nobody answered."""
    _, bold, yel, _, rst = palette(sys.stdout.isatty())
    text = _wrapped(f"approve? {prompt}", _columns()).removeprefix("approve?")
    print(f"{rst}\n{yel}{bold}approve?{rst}{yel}{text}{rst}")  # rst first: whatever a command's output left on
    if not sys.stdin.isatty():
        print(f"{yel}[nobody can approve here (stdin is not a terminal): refused, not declined]{rst}")
        return NO_APPROVER
    end = time.monotonic() + timeout
    question = f"{yel}    [y/N, refused if unanswered after {int(timeout // 60)} min] {rst}"
    while True:
        answer = _read_line(question, end, closed)
        if not isinstance(answer, str):
            break
        if answer == "":  # end of input (Ctrl-D) at a terminal: no answer to this call (a later one can be asked)
            print(f"\n{yel}[end of input: refused, not declined]{rst}")
            return INPUT_CLOSED
        word = answer.strip().lower()
        if word in ("y", "yes"):
            return True
        if word in ("", "n", "no"):
            return False
        print(f"{yel}    [not an answer: type y or n]{rst}")
    _drop_typed()
    if answer is None:
        print(f"\n{yel}[no answer in time: refused, not declined]{rst}")
        return APPROVAL_TIMEOUT
    rule = closed()
    cancelled = rule == APPROVAL_CANCELLED
    notice = "[approval cancelled]" if cancelled else "[approval closed: the turn ended, nothing was sent]"
    print(f"\n{yel}{notice}{rst}")
    return rule


if os.name == "posix":

    def _drop_typed() -> None:
        """Throw away what was typed and not read yet, half a line included."""
        import termios

        with contextlib.suppress(termios.error):  # the terminal is gone: nothing left to drop
            termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)

else:  # pragma: no cover - Windows only

    def _drop_typed() -> None:
        """Not done on Windows: what was typed ahead stays."""


def _read_line(question: str, end: float, closed: Closed, tick: float = 0.1):
    """One line typed after `question`, "" at end of input, None when the time is up, or CLOSED. Polled: a reader
    thread, as on Windows, would swallow the user's next line."""
    sys.stdout.write(question)
    sys.stdout.flush()
    if os.name != "posix":
        return _read_line_thread(end, closed, tick)
    _drop_typed()
    fd, line = sys.stdin.fileno(), b""
    while (left := end - time.monotonic()) > 0:
        if closed():
            return CLOSED
        ready, _, _ = select.select([fd], [], [], min(tick, left))
        if ready and not closed():
            typed = os.read(fd, 4096)
            line += typed
            if not typed:
                return ""
            if b"\n" in typed:
                return line.decode(errors="replace")
    return None


def _read_line_thread(end: float, closed: Closed, tick: float):  # pragma: no cover - Windows only (no select there)
    answer: list = []

    def read():
        try:
            answer.append(input() + "\n")
        except EOFError:
            answer.append("")

    t = threading.Thread(target=read, daemon=True)
    t.start()
    while not answer and (left := end - time.monotonic()) > 0:
        if closed():
            return CLOSED
        t.join(min(tick, left))
    return answer[0] if answer else None


def console_ui(color: bool = True) -> UI:
    """The turn on the user's screen. The model's text and a command's output can't move the cursor or set colours."""
    dim, bold, yel, red, rst = palette(color)

    def obs(o):
        lines = [printable(x) for x in o["output"].splitlines()]
        preview = "\n".join(lines[:12]) + (f"\n… {len(lines) - 12} more lines" if len(lines) > 12 else "")
        c = red if o["returncode"] else dim
        SCREEN.write((f"{c}{preview}{rst}" if preview else f"{c}(rc={o['returncode']}){rst}") + "\n")

    # whether streamed text left the cursor mid-line: the next line then starts with a newline, and only then (no
    # stray blank line before a turn's first output)
    mid_line = [False]

    def token(s):
        if s:
            SCREEN.write(f"{dim}{printable(s)}{rst}")
            mid_line[0] = not s.endswith("\n")

    def line(text):
        SCREEN.write(("\n" if mid_line[0] else "") + text + "\n")
        mid_line[0] = False

    return UI(
        on_token=token,
        on_action=lambda c: line(f"{bold}$ {printable(c.strip())}{rst}"),
        on_observation=obs,
        on_info=lambda s: line(f"{yel}{printable(s)}{rst}"),
    )


def _note(text: str, color: str = YEL) -> None:
    """A status line the user should see (a deposit, a blocked call, a resume recap): on stderr, so in JSON mode
    nothing new reaches stdout, even from a turn's thread after its report."""
    SCREEN.write((f"{color}{text}{RST}" if sys.stderr.isatty() else text) + "\n", sys.stderr)


def count(n: int, noun: str) -> str:
    """'1 turn', '2 turns', '0 turns'."""
    return f"{n} {noun}" + ("" if n == 1 else "s")


def _of(used: float, cap, fmt=fmt_usd) -> str:
    """'$0.05 of $0.10 ($0.05 left)', or '$0.05 (no cap)'."""
    return f"{fmt(used)} of {fmt(cap)} ({fmt(cap - used)} left)" if capped(cap) else f"{fmt(used)} (no cap)"


def capped(cap) -> bool:
    """A cap that limits something: not None (no cap) and not inf (the CLI's 'inf: none')."""
    return cap is not None and not math.isinf(cap)


def caps_line(rt) -> str:
    """The session caps in one line: what the session token carries, or that there are none."""
    p = rt.policy
    if not p.token_capped:
        if p.mode == "ask":
            return "caps: off (each value call is approved by you; a --max-* flag with a bound turns them on)"
        if p.mode == "deny":
            return "caps: off (value calls are refused)"
        return "caps: off (no scoped token was minted)"
    line = f"caps (Connect enforces them on this session's token): {p.caps.describe(p.default_chain)}"
    if p.caps.value_capped():
        line += (
            "; the native cap is one figure shared by every chain (a Gnosis-only session can raise it with "
            "--max-native-per-session); calls are held to their intent and no NFT position may leave the safe"
        )
    return line


def model_spend(rt) -> str:
    """What the model cost this session, in USD: against the model budget (a connect: model) and the session cost
    limit."""
    m, a = rt.agent.model, rt.agent
    if getattr(m, "connect", False) and m.budget is not None:  # the chat mech through Connect's endpoint, in USD
        return f"{_of(m.spent, m.budget)} (model budget), {_of(a.cost, a.config.cost_limit)} (session cost limit)"
    return f"{_of(a.cost, a.config.cost_limit)} (session cost limit)"


def token_counts(a) -> str:
    """'120 prompt (40 cached), 30 completion (12 reasoning)': session totals; the parts in brackets only where
    the provider reported them."""
    prompt = f"{a.prompt_tokens} prompt" + (f" ({a.cached_tokens} cached)" if a.cached_tokens else "")
    completion = f"{a.completion_tokens} completion" + (
        f" ({a.reasoning_tokens} reasoning)" if a.reasoning_tokens else ""
    )
    return f"{prompt}, {completion}"


def cost_report(rt) -> str:
    """/cost: model spend and tokens, each limit and what's left, and blocked calls."""
    a, p = rt.agent, rt.policy
    lines = [f"model: {count(a.n_calls, 'call')}, {model_spend(rt)}", f"tokens: {token_counts(a)}"]
    if rt.broker is not None:
        lines.append(caps_line(rt))
    blocked = [e for e in p.log if not e["allowed"]] + (rt.broker.connect_refusals if rt.broker else [])
    lines.append(f"blocked calls: {len(blocked)}" + (f" (last: {clean(blocked[-1]['rule'])})" if blocked else ""))
    return "\n".join(lines)


def recap(rt) -> str:
    """Printed on --resume: where the session stands."""
    a = rt.agent
    sid = a.session.id
    last = a.last_request.replace("\n", " ")
    caps = ""
    if rt.policy.token_capped:  # Connect counts a session's spend per token, and this process minted a new one
        caps = "the session caps start over on this process's new session token\n"
    return (
        f"resumed session {sid} (started {session_started(sid)}): {count(a.n_turns, 'turn')}, "
        f"{count(a.n_calls, 'model call')}, "
        f"{model_spend(rt)}\n"
        f"{caps}"
        f"last request: {(last[:200] + '…') if len(last) > 200 else last or '(none)'}"
    )


def print_sessions(root: Path, file=None, sessions_dir: Path | None = None) -> None:
    """The workspace's saved sessions, newest first, as --resume takes them."""
    file = file or sys.stdout
    rows = list_sessions(root, sessions_dir)
    if not rows:
        print(f"no saved sessions for {root}", file=file)
        return
    print(f"saved sessions for {root} (newest first; resume one with --resume <id>):", file=file)
    for r in rows:
        last = r["last_request"].replace("\n", " ")[:60]
        print(
            f"  {r['id']}  started {r['started']}  {count(r['turns'], 'turn')}  "
            f"{count(r['model_calls'], 'model call')}  {fmt_usd(r['usd'])}" + (f"  {last!r}" if last else ""),
            file=file,
        )


def _amount(v: str) -> float:
    """A USD (or seconds) limit: a number >= 0, or inf; never NaN."""
    x = float(v)
    if math.isnan(x) or x < 0:
        raise argparse.ArgumentTypeError(f"expected a number >= 0 (or inf), got {v!r}")
    return x


def _budget(v: str) -> float:
    """--model-budget: USD >= 0; 'inf' or 'none' mean no budget."""
    return math.inf if v.strip().lower() == "none" else _amount(v)


def _count(v: str) -> int:
    n = int(v)
    if n < 0:
        raise argparse.ArgumentTypeError(f"expected a count >= 0, got {v!r}")
    return n


def _units(v: str) -> int | None:
    """A cap in base units: a whole number >= 0 (decimal, 1e17 style, or 0x hex); 'inf' or 'none' mean no cap."""
    s = v.strip().lower()
    if s in ("inf", "none"):
        return None
    try:
        d = Decimal(int(s, 16)) if s.startswith("0x") else Decimal(s)
    except (ValueError, InvalidOperation):
        d = None
    if d is None or not d.is_finite() or d < 0 or d != d.to_integral_value() or d >= 2**256:
        raise argparse.ArgumentTypeError(f"expected a whole number of base units >= 0 (or inf), got {v!r}")
    return int(d)


def _native_session(v: str) -> int | str | None:
    """--max-native-per-session: base units, 'inf', or 'auto' (the default)."""
    return AUTO if v.strip().lower() == AUTO else _units(v)


def _token_cap(v: str) -> tuple[str, int | None]:
    """--max-token-per-*: <ERC-20 address>=<base units or inf>."""
    token, sep, amount = v.partition("=")
    token = token.strip()
    if not sep or not is_address(token):
        raise argparse.ArgumentTypeError(f"expected <ERC-20 address>=<base units>, got {v!r}")
    for chain, face in NATIVE_ERC20_FACES.items():
        if token.lower() == face:  # Connect books it as the native coin: a cap on it is the "native" cap
            raise argparse.ArgumentTypeError(
                f"{token} is {chain}'s native coin, which Connect caps as native: use --max-native-per-session or "
                "--max-native-per-tx instead"
            )
    return token.lower(), _units(amount)


def _value_calls(v: str) -> int | None:
    """--max-value-calls (deprecated): 'none' or 'inf' (no limit), or a whole number (refused at start)."""
    if v.strip().lower() in ("none", "inf"):
        return None
    if not v.strip().isdigit():
        raise argparse.ArgumentTypeError(f"expected a whole number, or none, got {v!r}")
    return int(v)


class _Unset:
    """A cap flag's default: not given (argparse leaves a non-string default as it is)."""


UNSET = _Unset()


def session_caps(a: argparse.Namespace, warn) -> SessionCaps:
    """The session caps from the command line: on by approval mode, or on once a --max-* flag with a bound is given
    (unset caps then take their defaults), off with --no-caps. The USD flags of earlier releases: 'inf' (no cap, as a
    benchmark passes it) still means no cap, with a warning; a USD amount is an error, since caps are now in base units.
    --max-value-calls is no longer counted (the per-session caps bound the total): a warning."""
    flags = (a.max_native_per_session, a.max_native_per_tx, a.max_mech_per_session, a.max_mech_payment)
    tokens = (n for _, n in (*a.max_token_per_session, *a.max_token_per_tx))
    # a cap flag with a bound turns caps on, even in 'ask'. 'inf' or 'none' (no cap) alone turns nothing on, as the
    # old USD flags' 'inf' doesn't, so the deprecated flag and its replacement behave the same
    explicit = any(v is not UNSET and v is not None for v in flags) or any(n is not None for n in tokens)
    if explicit and a.no_caps:
        raise ValueError("--no-caps can't be combined with a --max-* flag with a bound: drop one of them")

    def given(v, default):
        return default if v is UNSET else v

    native_session = given(a.max_native_per_session, AUTO)
    mech_session = given(a.max_mech_per_session, DEFAULT_MECH_PER_SESSION)
    for flag, value, new in (
        ("--max-native-usd", a.max_native_usd, "--max-native-per-session <wei>"),
        ("--max-mech-usd", a.max_mech_usd, "--max-mech-per-session <base units>"),
    ):
        if value is None:
            continue
        if not math.isinf(value):
            raise ValueError(
                f"{flag} is gone: the session caps are now in base units, enforced by Connect on the session token; "
                f"use {new} (see --help)"
            )
        warn(f"{flag} inf is deprecated: use {new.split()[0]} inf (or --no-caps)")
        if flag == "--max-native-usd" and a.max_native_per_session is UNSET:
            native_session = None
        if flag == "--max-mech-usd" and a.max_mech_per_session is UNSET:
            mech_session = None
    if a.max_value_calls is not UNSET and a.max_value_calls is not None:  # a limit set: refused, not dropped
        raise ValueError(
            f"--max-value-calls {a.max_value_calls} is gone: value calls are no longer counted; the per-session caps "
            "Connect enforces bound the total (--max-native-per-session, --max-token-per-session; see --help)"
        )
    if a.max_value_calls is None:
        warn(
            "--max-value-calls none is deprecated (no longer counted): the per-session caps Connect enforces bound "
            "the total"
        )
    return SessionCaps(
        native_per_tx=given(a.max_native_per_tx, None),
        native_per_session=native_session,
        tokens_per_tx=dict(a.max_token_per_tx),
        tokens_per_session=dict(a.max_token_per_session),
        mech_per_request=given(a.max_mech_payment, None),
        mech_per_session=mech_session,
        allow_sign_message=a.allow_sign_message,
        enabled=False if a.no_caps else (True if explicit else None),  # None: by the approval mode
    )


def _seconds(v: str) -> float:
    x = _amount(v)
    if x == 0:
        raise argparse.ArgumentTypeError("expected a number of seconds > 0")
    return x


def _sha256(v: str) -> str:
    if not re.fullmatch(r"[0-9a-fA-F]{64}", v):
        raise argparse.ArgumentTypeError(f"expected a SHA-256 as 64 hex characters, got {v!r}")
    return v.lower()


def _launch_id(v: str) -> str:
    """--session-id: 1 to 128 of letters, digits and . _ : - (it goes on log lines as it is, inside [session=...])."""
    if not re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", v):
        raise argparse.ArgumentTypeError(f"expected an id of 1 to 128 letters, digits, '.', '_', ':' or '-', got {v!r}")
    if not CONNECT_SESSION_ID.fullmatch(v):
        print(
            f"ocb-agent: warning: --session-id {v} isn't of the form connect-<uuid4>: it is recorded here, and Connect "
            "drops it from its own lines",
            file=sys.stderr,
        )
    return v


# the only session ids Connect keeps (it drops any other from its timing lines)
CONNECT_SESSION_ID = re.compile(r"connect-[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}")


# What --shell-env may not set: the harness's own shell setup (Workspace.install_bin's variables, PATH first, so
# `pearl` stays the harness's), HOME, and what makes bash or the loader run other code.
SHELL_ENV_RESERVED = {"PATH", "HOME", "BASH_ENV", "ENV", "PAGER", "GIT_PAGER", "PIP_NO_INPUT"}
SHELL_ENV_RESERVED |= set(CACHE_VARS) | {SHIM_ENV}


def _shell_env(v: str) -> tuple[str, str]:
    k, sep, val = v.partition("=")
    if not sep or not k:
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {v!r}")
    if k.upper() in SHELL_ENV_RESERVED or k.upper().startswith(("LD_", "DYLD_")):
        raise argparse.ArgumentTypeError(f"--shell-env can't set {k}: the harness sets up the shell's {k}")
    return k, val


def _price(v: str) -> dict:
    """--model-price: a LiteLLM model_cost entry with numeric input and output prices per token."""
    entry = json.loads(v)
    if not isinstance(entry, dict):
        raise argparse.ArgumentTypeError("expected a JSON object")
    for k in ("input_cost_per_token", "output_cost_per_token"):
        x = entry.get(k)
        if isinstance(x, bool) or not isinstance(x, (int, float)) or math.isnan(x) or x < 0:
            raise argparse.ArgumentTypeError(f"--model-price needs a number >= 0 for {k}")
    return entry


# A model API's failure (after LiteLLM's own retries): its client's connection, timeout, 429 or 5xx errors.
PROVIDER_MODULES = ("litellm", "openai", "anthropic", "httpx", "httpcore")
PROVIDER_TEXT = re.compile(
    r"APIConnectionError|APITimeoutError|RateLimitError|InternalServerError|ServiceUnavailable|BadGateway|Overloaded"
    r"|\b(?:429|50[0-4]|529)\b|timed out|Connection (?:reset|refused|aborted)",
    re.I,
)
DETAIL_MAX = 1500


def error_kind(e: BaseException) -> str:
    """'provider' for a model API or transport failure, else 'harness'."""
    if isinstance(e, (ConnectionError, TimeoutError, urllib.error.URLError)):
        return "provider"
    if any(c.__module__.split(".")[0] in PROVIDER_MODULES for c in type(e).__mro__[:-1]):
        return "provider"
    return "provider" if PROVIDER_TEXT.search(f"{type(e).__name__}: {e}") else "harness"


SECRET_RE = re.compile(r"(?:sk|pk|rk)-[A-Za-z0-9_\-]{8,}|Bearer\s+\S+|(?<=://)[^/\s:@]+:[^/\s@]+(?=@)")


def error_detail(e: BaseException) -> str:
    """The exception as one truncated line, with key-like strings and the process's secret env values redacted."""
    text = f"{type(e).__name__}: {e}"
    for k, v in os.environ.items():
        if len(v) >= 8 and re.search(r"KEY|TOKEN|SECRET|PASSWORD|AUTH", k, re.I):
            text = text.replace(v, "***")
    return SECRET_RE.sub("***", text)[:DETAIL_MAX]


class Terminated(Exception):
    """SIGTERM arrived during a -p turn."""


def register_price(model: str, entry: dict) -> None:
    """Give LiteLLM the model's price (a LiteLLM model_cost entry, USD per token) in this process, under its name
    with and without the openrouter/ prefix (responses may name the model either way), so the cost estimate and
    --cost-limit use it when the provider reports no charge."""
    litellm = import_litellm()
    name = model.partition(":")[2].partition("?")[0]
    litellm.register_model({name: entry, name.removeprefix("openrouter/"): entry})


class TurnRecorder:
    """What a -p turn logged in this process: its session events, and what the broker refused or listed."""

    def __init__(self, rt, resumed: bool):
        self.broker_refusals: list[dict] = []
        self.tools_listed = 0
        self.value_sends = rt.broker.value_sends if rt.broker is not None else 0  # before the turn
        # a new session logged its system prompt before the recorder was in place
        session = rt.agent.session
        logged = [] if resumed else session.events()
        self.events = [e for e in logged if e.get("type") in ("message", "compaction")]
        append = session.append

        def recording(event: dict) -> None:
            append(event)
            if event.get("type") in ("message", "compaction"):
                self.events.append(event)

        session.append = recording
        if rt.broker is not None:
            shown = rt.broker.on_refusal  # the one-line [blocked] note, kept

            def refused(tool, args, rule):
                self.broker_refusals.append({"tool": tool, "args": args, "rule": rule})
                if shown is not None:
                    shown(tool, args, rule)

            rt.broker.on_refusal = refused
            rt.broker.on_list = self._listed

    def _listed(self, tools) -> None:
        self.tools_listed += 1


def turn_report(
    rt,
    rec: TurnRecorder,
    reply: str,
    calls_before: int,
    error: str | None = None,
    detail: str | None = None,
    paid: bool = False,
) -> dict:
    """What --output json prints after a -p turn; the README says what each field means."""
    moved = rt.broker is not None and rt.broker.value_sends > rec.value_sends
    a = rt.agent
    last = a.messages[-1] if a.messages else {}
    done = not error and last.get("role") == "assistant"
    done = done and (last.get("content") or "").lstrip().upper().startswith("DONE")
    return {
        "reply": reply,
        "session_id": a.session.id,
        "done": done,
        "error": error,
        "error_detail": detail,
        "may_have_paid": paid or moved,
        "model_calls": a.n_calls,
        "steps": a.n_calls - calls_before,
        "prompt_tokens": a.prompt_tokens,
        "completion_tokens": a.completion_tokens,
        "cached_tokens": a.cached_tokens,
        "reasoning_tokens": a.reasoning_tokens,
        "cost_usd": a.cost,
        "cost_sources": dict(a.cost_sources),  # billed: what the provider charged; estimate: tokens x price
        "compactions": a.n_compactions,
        "truncated": a.n_truncated,  # replies cut after their first action
        "markup_recovered": a.n_markup_recovered,  # steps read from tool-call markup the provider didn't parse
        "policy_refusals": [e for e in list(rt.policy.log) if not e["allowed"]],  # this turn's
        "broker_refusals": list(rec.broker_refusals),  # this turn's: every call the broker refused, with its rule
        "tools_listed": rec.tools_listed,  # this turn's tool listings through the broker (`pearl tools`)
        "session_file": str(a.session.path),
        "events": list(rec.events),  # the session events this turn logged (messages, compactions); a new session's
    }  # first starts with the system prompt


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ocb-agent")
    ap.add_argument("--dir", type=Path, help="workspace (default: the Pearl Connect workspace)")
    ap.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="connect:chat[@<chain or mech>] | litellm:<model> (default: %(default)s, the chat mech of the safe's "
        "chain through Connect's OpenAI-compatible endpoint, spending --model-budget; litellm: needs the [litellm] "
        "extra). A litellm model takes options after '?', joined by '&': tools=1, "
        "provider=<openrouter provider>, reasoning_effort=none|minimal|low|medium|high|xhigh|max "
        "(litellm only; unset: the provider's default)",
    )
    ap.add_argument(
        "--approval",
        default="ask",
        choices=["ask", "auto", "deny"],
        help="calls that move funds or sign: ask = prompt for each one (default; no session caps unless a --max-* "
        "flag with a bound is given); auto = allow them within the session caps (on by default); deny = refuse them "
        "all (no caps: nothing is sent). The session caps are Connect's, on a scoped session token the harness "
        "mints at start (see the --max-* flags and --no-caps)",
    )
    ap.add_argument(
        "--sandbox",
        default="auto",
        choices=["auto", "none", "seatbelt", "bwrap"],
        help="the agent shell's OS sandbox: auto = Seatbelt on macOS, bubblewrap on Linux, and refuse to start where "
        "neither is available (default); seatbelt or bwrap = that one, or fail; none = no sandbox (explicitly)",
    )
    caps = ap.add_argument_group(
        "session caps",
        "On by default with --approval auto; with --approval ask only once a --max-* flag with a bound (not inf) is "
        "given (each value call "
        "is approved by you), the defaults below then covering what isn't set; never with --approval deny. Connect "
        "enforces them on a scoped token the harness mints at start (POST /tokens); a Connect that can't mint one "
        "stops the start. Amounts are base units (wei for native coin); 'inf': no cap. Once any value cap is set: an "
        "ERC-20 not named by --max-token-* is capped at 0; raw digests can't be signed; Connect holds every call to "
        "its declared intent (spend, recipients, approvals; a call without one may send only its own native value "
        "to its own target), so undeclared outflows and EOA sends are refused by its intent gate; and no ERC-721 or "
        "ERC-1155 position (a staked service NFT, a Uniswap v3 LP position) may leave the safe: use --no-caps for "
        "those.",
    )
    caps.add_argument(
        "--max-native-per-session",
        type=_native_session,
        default=UNSET,
        metavar="WEI",
        help="native coin (xDAI, ETH, ...) the session may send: one figure shared by every chain (default: auto, "
        "$0.10 at the priciest native coin of any chain, by olas_ocb_agent/chains.py or --native-usd, so about "
        "0.00003 ETH, and the same figure in wei of every other coin; a Gnosis-only session can raise it, e.g. 1e17 "
        "for 0.1 xDAI)",
    )
    caps.add_argument("--max-native-per-tx", type=_units, default=UNSET, metavar="WEI", help="native coin per tx")
    caps.add_argument(
        "--max-token-per-session",
        type=_token_cap,
        action="append",
        default=[],
        metavar="TOKEN=UNITS",
        help="an ERC-20 (by address) the session may spend or approve, in its base units (repeatable). Caps key by "
        "address: an address that exists on several chains shares one cap across them",
    )
    caps.add_argument(
        "--max-token-per-tx", type=_token_cap, action="append", default=[], metavar="TOKEN=UNITS", help="per tx"
    )
    caps.add_argument(
        "--max-mech-per-session",
        type=_units,
        default=UNSET,
        metavar="UNITS",
        help="the agent's mech requests' max_payment and top-ups, summed: one figure across payment assets, in base "
        f"units of each mech's own (default: {DEFAULT_MECH_PER_SESSION}, $1.00 of a 6-decimal stablecoin; a mech "
        "paid in an 18-decimal asset such as xDAI or OLAS needs far more, e.g. 1e17); the model's own calls are "
        "under --model-budget",
    )
    caps.add_argument(
        "--max-mech-payment", type=_units, default=UNSET, metavar="UNITS", help="max_payment per mech request"
    )
    caps.add_argument(
        "--no-caps", action="store_true", help="no session caps: mint no scoped token (the approval mode still applies)"
    )
    caps.add_argument("--max-native-usd", type=_amount, help="deprecated: only 'inf' is taken (no native cap)")
    caps.add_argument("--max-mech-usd", type=_amount, help="deprecated: only 'inf' is taken (no mech cap)")
    caps.add_argument(
        "--max-value-calls",
        type=_value_calls,
        default=UNSET,
        metavar="N",
        help="deprecated: only 'none' is taken (with a warning); a number is refused, since value calls are no longer "
        "counted",
    )
    ap.add_argument(
        "--step-limit", type=_count, default=AgentConfig().step_limit, help="model calls per user turn, at most"
    )
    ap.add_argument(
        "--cost-limit",
        type=_amount,
        default=AgentConfig().cost_limit,
        help="USD per session for litellm and connect models; the turn stops once it is reached",
    )
    ap.add_argument(
        "--native-usd",
        action="append",
        metavar="CHAIN=PRICE",
        help="USD price of a chain's native token (any EVM chain; repeatable), for the approval prompt's native "
        "amounts, a connect: model's budget and the default native cap; overrides olas_ocb_agent/chains.py",
    )
    ap.add_argument(
        "--model-budget",
        type=_budget,
        default=0.05,
        help="USD that a connect: model's calls may consume this session, or inf/none for no budget "
        "(default: %(default)s)",
    )
    ap.add_argument("--resume", help="session id, or 'last' (--list-sessions shows them)")
    ap.add_argument("--list-sessions", action="store_true", help="list the workspace's saved sessions and exit")
    ap.add_argument(
        "--allow-brief-edits",
        action="store_true",
        help="in a plain project folder, let the agent write AGENTS.md and CLAUDE.md (read-only by default: they "
        "brief the next session)",
    )
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    ap.add_argument(
        "--allow-sign-message",
        action="store_true",
        help="let the agent ask for raw digest signatures (sign_message; off by default: a digest can't be read); "
        "not with value caps (on by default with --approval auto: add --no-caps), since Connect refuses raw digests "
        "to a value-capped token",
    )
    ap.add_argument("-p", "--print", dest="prompt", help="run one turn headless and print the reply")
    headless = ap.add_argument_group("headless turns (-p), e.g. for benchmark runs")
    headless.add_argument(
        "--attended",
        action="store_true",
        help="a -p turn may end with a question or text to the user, as in the REPL; continue with -p --resume <id>"
        " (default: unattended, the turn ends only on a 'DONE:' reply)",
    )
    headless.add_argument(
        "--output",
        choices=["text", "json"],
        default="text",
        help="json: print one JSON object with the reply, session id and counts on stdout (also when the turn fails "
        "or times out); progress goes to stderr. No interactive approvals: use --approval auto or deny",
    )
    headless.add_argument(
        "--turn-seconds",
        type=_seconds,
        metavar="N",
        help="stop the turn after N seconds (killing its running command) and still report",
    )
    headless.add_argument("--sessions-dir", type=Path, help="where session files live (default: under the state dir)")
    headless.add_argument(
        "--agent-subdir", default="ocb-agent", help="the agent's working directory inside a Connect workspace"
    )
    launcher = ap.add_argument_group("launcher settings (a launcher such as Pearl passes these; REPL and -p alike)")
    launcher.add_argument(
        "--trusted-skill-hash",
        type=_sha256,
        action="append",
        default=[],
        metavar="SHA256",
        help="treat a workspace skill file with this SHA-256 as instructions, this session only (repeatable); "
        "a launcher such as Pearl passes one for each skill it ships",
    )
    launcher.add_argument(
        "--session-id",
        type=_launch_id,
        metavar="ID",
        help="the launcher's session id (Pearl Connect passes its own): recorded in the session log and the timing "
        "log, and sent to Connect with each mech_request. Connect keeps only ids of the form connect-<uuid4>; "
        "another is accepted here, with a warning",
    )
    launcher.add_argument(
        "--log-dir",
        type=Path,
        metavar="DIR",
        help="write the timing log, ocb.log (one line per model call and per command), into DIR",
    )
    headless.add_argument(
        "--shell-env",
        type=_shell_env,
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="set a variable in the agent's shell only, not in the harness (repeatable), e.g. a logging web proxy",
    )
    headless.add_argument(
        "--model-price",
        type=_price,
        metavar="JSON",
        help="register a litellm model's price in this process: a LiteLLM model_cost entry "
        '(e.g. {"input_cost_per_token": 3e-7, "output_cost_per_token": 1.2e-6})',
    )
    ap.add_argument(
        "--trust-skill",
        type=Path,
        action="append",
        metavar="SKILL.md",
        help="approve a workspace skill file as instructions (its hash is recorded outside the sandbox) and exit",
    )
    a = ap.parse_args(argv)
    if not a.prompt and (a.attended or a.output == "json" or a.turn_seconds):
        ap.error("--attended, --output json and --turn-seconds apply to a -p turn")
    if a.model_price is not None:
        if not a.model.startswith("litellm:"):
            ap.error("--model-price is for a litellm: model")
        try:
            register_price(a.model, a.model_price)
        except ModelError as e:  # litellm isn't installed
            print(f"ocb-agent: error: {e}", file=sys.stderr)
            return 2
    if a.trust_skill:
        from .skill_trust import trust

        for p in a.trust_skill:
            print(f"trusted {p} (sha256 {trust(p)})")
        return 0

    root = a.dir or discover_connect_workspace()
    if root is None:
        print("No Pearl Connect workspace found; pass --dir.", file=sys.stderr)
        return 2
    if a.list_sessions:
        print_sessions(root, sessions_dir=a.sessions_dir)
        return 0
    if a.output == "json":
        stdout = sys.stdout
        with contextlib.redirect_stdout(sys.stderr):  # the banner, the progress and anything a library prints
            code, report = _run(a, root)
        stdout.write(json.dumps(report) + "\n")
        stdout.flush()
        return code
    return _run(a, root)[0]


def _raise_terminated(signum, frame):
    raise Terminated


def may_have_paid(e: BaseException) -> bool:
    """Whether the failed call may have been paid: the model counted it (`model_cost`, priced or unknown), as the
    agent's cost totals do. Without one, nothing was sent or nothing was paid."""
    return getattr(e, "model_cost", None) is not None


def _turn(rt, a: argparse.Namespace, ui: UI) -> tuple[str, str | None, str | None, bool]:
    """One -p turn: (reply, error kind or None, error detail or None, whether the failed call may have been paid).
    In JSON mode, or with --turn-seconds, the turn runs in a worker thread so a timeout or SIGTERM still reports;
    the caller then closes the runtime, which kills the shell's process group (and so the command still running).
    An abandoned turn (timeout, SIGTERM) may have a model call in flight: it may have paid."""
    if a.output == "text" and not a.turn_seconds:
        try:
            return rt.agent.send(a.prompt, ui), None, None, False
        except ConnectUnavailable as e:  # Connect itself failed: the provider, after its retries
            return f"[provider] {e}", "provider", None, may_have_paid(e)
        except ModelError as e:  # a budget or cap inside the model backend
            return f"[model] {e}", "model", None, may_have_paid(e)
        except Exception as e:  # noqa: BLE001 - a provider's error: one line, not a traceback (a bug re-raises)
            return _text_error(e)
    stopped = threading.Event()  # once the turn is abandoned, the worker prints nothing more

    def guard(f):
        return lambda *x: None if stopped.is_set() else f(*x)

    ui = UI(*(guard(f) for f in (ui.on_token, ui.on_action, ui.on_observation, ui.on_info)))
    box: dict = {}

    def work():
        try:
            box["reply"] = rt.agent.send(a.prompt, ui)
        except BaseException as e:  # noqa: BLE001 - reported below, by kind
            box["exc"] = e

    main = threading.current_thread() is threading.main_thread()
    old = signal.signal(signal.SIGTERM, _raise_terminated) if main else None
    worker = threading.Thread(target=work, name="ocb-agent-turn", daemon=True)
    try:
        worker.start()
        worker.join(a.turn_seconds)
    except Terminated:
        stopped.set()
        rt.policy.end_turn()
        return "[terminated] the turn was stopped by SIGTERM", "terminated", "SIGTERM", True
    except KeyboardInterrupt:  # it lands here, not in the worker's turn
        stopped.set()
        rt.policy.end_turn(APPROVAL_CANCELLED)
        raise
    finally:
        if main:
            signal.signal(signal.SIGTERM, old)
    if worker.is_alive():
        stopped.set()
        rt.policy.end_turn()
        timeout = f"--turn-seconds {a.turn_seconds:g}"
        return f"[timeout] the turn passed {a.turn_seconds:g} s", "timeout", timeout, True
    e = box.get("exc")
    if e is None:
        return box["reply"], None, None, False
    if isinstance(e, ConnectUnavailable):
        return f"[provider] {e}", "provider", error_detail(e), may_have_paid(e)
    if isinstance(e, ModelError):
        return f"[model] {e}", "model", error_detail(e), may_have_paid(e)
    if a.output == "text":
        return _text_error(e)
    detail = error_detail(e)
    return f"[error] {detail}", error_kind(e), detail, may_have_paid(e)


def _text_error(e: BaseException) -> tuple[str, str, str, bool]:
    """A -p text turn's failure: a model provider's (or the network's) error becomes one redacted
    `ocb-agent: error:` line; anything else is a bug in the harness and keeps its traceback."""
    if error_kind(e) != "provider":
        raise e
    detail = error_detail(e)
    return f"ocb-agent: error: {detail}", "provider", detail, may_have_paid(e)


PRINT_TOKEN_MARGIN_S = 600  # a -p turn's session token outlives --turn-seconds by this
PRINT_TOKEN_TTL_S = 2 * 3600  # a -p turn's session token without --turn-seconds


def token_ttl(a: argparse.Namespace) -> int:
    """The session token's life: a REPL's a day; a -p turn's its deadline plus a margin, so a benchmark's many
    turns don't hold Connect's live-token slots (64 per parent) for a day each."""
    if not a.prompt:
        return SESSION_TOKEN_TTL_S
    return math.ceil(a.turn_seconds) + PRINT_TOKEN_MARGIN_S if a.turn_seconds else PRINT_TOKEN_TTL_S


def _run(a: argparse.Namespace, root: Path) -> tuple[int, dict | None]:
    text_mode = a.output == "text"
    color = text_mode and sys.stdout.isatty()  # no ANSI codes when stdout is a pipe or a file
    dim, bold, yel, red, rst = palette(color)
    err_red, err_rst = palette(text_mode and sys.stderr.isatty())[3:]  # a -p turn's error line goes to stderr
    try:
        rt = build(
            root,
            model=a.model,
            approval=a.approval,
            approver=approver,
            sandbox=a.sandbox,
            caps=session_caps(a, lambda text: print(f"ocb-agent: warning: {text}", file=sys.stderr)),
            config=AgentConfig(
                step_limit=a.step_limit, cost_limit=a.cost_limit, unattended=bool(a.prompt) and not a.attended
            ),
            resume=a.resume,
            model_budget=a.model_budget,
            sessions_dir=a.sessions_dir,
            native_prices=parse_prices(a.native_usd),
            trusted_skills=set(a.trusted_skill_hash),
            agent_subdir=a.agent_subdir,
            shell_env=dict(a.shell_env),
            allow_brief_edits=a.allow_brief_edits,
            token_ttl=token_ttl(a),
            launch_session_id=a.session_id,
            log_dir=a.log_dir,
        )
    except Exception as e:  # a bad --resume, a sandbox that can't start: JSON mode still reports
        if isinstance(e, SessionNotFound):  # what there is to resume (stderr, in either mode)
            print_sessions(root, sys.stderr, a.sessions_dir)
        if text_mode:
            if not isinstance(e, (ValueError, RuntimeError, OSError)):
                raise
            # a mistyped model, price, session or sandbox: one line, not a traceback
            print(f"ocb-agent: error: {printable(str(e))}", file=sys.stderr)
            return 2, None
        detail = error_detail(e)
        print(f"[error] {printable(detail)}", file=sys.stderr)
        return 1, {"reply": f"[error] {detail}", "session_id": a.resume, "done": False, "error": "harness"} | {
            "error_detail": detail,
            "may_have_paid": False,  # the session never started: nothing was sent
        }
    ui = console_ui(color)
    print(
        f"{dim}olas-ocb-agent · workspace {rt.workspace.root} · sandbox: {rt.sandbox_desc} · approval: {a.approval}"
        f" · session {rt.agent.session.id} · version {__version__}{rst}"
    )
    _announce(rt, a)
    try:
        if a.prompt:
            rec = None if text_mode else TurnRecorder(rt, resumed=bool(a.resume))
            before = rt.agent.n_calls
            reply, error, detail, paid = _turn(rt, a, ui)
            print(f"\n{err_red}{printable(reply)}{err_rst}" if error else "", file=sys.stderr if error else sys.stdout)
            report = turn_report(rt, rec, reply, before, error, detail, paid) if rec else None
            return (0 if reply and not error else 1), report
        while True:
            try:
                text = input(f"\n{bold}> {rst}").strip()
            except EOFError:
                break
            if not text:
                continue
            if text in ("/exit", "/quit"):
                break
            if text == "/compact":
                rt.agent.compact(ui)
                continue
            if text == "/cost":
                print(cost_report(rt))
                continue
            try:
                rt.agent.send(text, ui)
                print()
            except ModelError as e:  # budget exhausted, a mech refusal: report, keep the session
                print(f"\n{red}[model] {printable(str(e))}{rst}")
            except KeyboardInterrupt:
                rt.shell.interrupt()
                rt.policy.end_turn(APPROVAL_CANCELLED)  # on POSIX, nothing else reads the keyboard at the next input()
                print(f"\n{yel}[interrupted]{rst}")
            except Exception as e:  # noqa: BLE001 - e.g. a provider's error: one line, and the session goes on
                print(f"\n{red}[error] {printable(error_detail(e))}{rst}")
    finally:
        rt.close()
    return 0, None


def _announce(rt, a: argparse.Namespace) -> None:
    """What the user should know at the start, and the screen hooks: what auto mode's cap covers, that nobody can
    approve without a terminal, every blocked call, the recap on --resume. All on stderr."""
    if rt.broker is not None:
        _note(caps_line(rt))
        if a.approval == "auto" and not rt.policy.token_capped:
            _note("auto: value calls go through without asking, and nothing caps what they spend")
        elif a.approval == "ask" and not sys.stdin.isatty():
            _note(
                "ask: stdin is not a terminal, so nobody can approve: every value call will be refused "
                "(run interactively, or use --approval auto with caps)"
            )
        rt.broker.on_refusal = lambda tool, args, rule: _note(f"[blocked] {clean(tool)}: {clean(rule)}", RED)
    if a.resume:
        _note(recap(rt), DIM)


if __name__ == "__main__":
    sys.exit(main())
