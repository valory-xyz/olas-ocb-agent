"""The olas-ocb-agent agent loop: mini-swe-agent's design plus what a chat product needs.

Kept from mini-swe-agent: bash is the only tool; actions are parsed from a
fenced block in plain text (so any model works, no tool-calling API needed);
the history is linear, so the trajectory is exactly what the model saw.

Added: multi-turn chat (a reply without a bash block ends the turn and goes
to the user), context compaction, an append-only session log that can be
resumed, streaming callbacks and per-turn limits.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import stat
import sys
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from itertools import accumulate
from pathlib import Path

from .model import AnswerUnusable, ContextTooLarge
from .shell import ELIDED, MAX_OUTPUT
from .workspace import safe_dir, write_file

ACTION_RE = re.compile(r"```(?:bash|sh)[ \t]*\n(.*?)```", re.S)  # any closing ```: the fallback, and for summaries
OPEN_RE = re.compile(r"```(?:bash|sh)[ \t]*\n")
FENCE_RE = re.compile(r"^```([^\s`]*)[ \t]*$", re.M)  # a fence line: ``` alone closes, ```lang opens a nested block
# Some models emit their native tool-call markup as text when the provider doesn't parse it
# (DeepSeek's DSML, Anthropic-style XML). Read it as the action rather than losing the step.
INVOKE_RE = re.compile(
    r"<[^>]*invoke name=\"bash\"[^>]*>\s*<[^>]*parameter name=\"command\"[^>]*>(.*?)</[^>]*parameter>", re.S
)

# A bash fence the model closed with its tool-call markup instead of ``` (DeepSeek V4.1 does this, in OnchainBench).
MIXED_RE = re.compile(r"```(?:bash|sh)[ \t]*\n(.*?)</[^>]*parameter>", re.S)
# A line holding nothing but closing tool-call tags (`</code>`, `</parameter>`, `</invoke>`, `</｜DSML｜ calls>`...):
# markup the model wrote around its command, never part of it.
_CLOSING_TAG = r"</(?:[^<>\n]*[^A-Za-z<>\n])?(?:invoke|parameter|code|calls|function_calls|tool_calls?)\s*>"
CLOSING_TAG_LINE_RE = re.compile(rf"[ \t]*(?:{_CLOSING_TAG}[ \t]*)+\r?\n?")


def fenced_action(text: str) -> tuple[int, str, int] | None:
    """(start, command, end) of the first fenced bash block. It closes on a ``` line of its own; a ```lang line
    inside it (a heredoc holding a fenced example) opens a nested block, whose own ``` line doesn't close the
    bash block. If the nesting never balances, the last ``` line closes it; with no ``` line at all, the first ```
    anywhere does (a block closed on its command's line)."""
    m = OPEN_RE.search(text)
    if not m:
        return None
    depth, last = 0, None
    for f in FENCE_RE.finditer(text, m.end()):
        if f.group(1):
            depth += 1
        elif depth:
            depth, last = depth - 1, f
        else:
            return m.start(), text[m.end() : f.start()], f.end()
    if last is not None:
        return m.start(), text[m.end() : last.start()], last.end()
    old = ACTION_RE.match(text, m.start())
    return (m.start(), old.group(1), old.end()) if old else None


def strip_closing_tags(cmd: str) -> str:
    """The command without its leading and trailing lines that hold only closing tool-call tags. Lines inside it
    are kept (a heredoc may legitimately hold `</code>`)."""
    lines = cmd.splitlines(keepends=True)
    while lines and CLOSING_TAG_LINE_RE.fullmatch(lines[-1]):
        lines.pop()
    while lines and CLOSING_TAG_LINE_RE.fullmatch(lines[0]):
        lines.pop(0)
    return "".join(lines)


def text_action(text: str) -> tuple[str | None, int, bool]:
    """(command, end offset, recovered) of the first action in plain text: a fenced bash block, else tool-call
    markup, else a bash fence closed by tool-call markup. `recovered` says the command was read from tool-call
    markup (the provider didn't parse the model's tool call). Lines that are only closing tags are stripped from
    the command; a command that is blank after that is no action: (None, -1, False)."""
    m = fenced_action(text)
    n = INVOKE_RE.search(text)
    if m and (not n or m[0] < n.start()):
        cmd, end, recovered = m[1], m[2], False
    elif n:
        end = text.find(">", text.find("invoke>", n.end()))
        cmd, end, recovered = n.group(1), (end + 1 if end > 0 else n.end()), True
    elif x := MIXED_RE.search(text):
        end = text.find(">", text.find("invoke>", x.end()))
        cmd, end, recovered = x.group(1), (end + 1 if end > 0 else x.end()), True
    else:
        return None, -1, False
    cmd = strip_closing_tags(cmd)
    return (cmd, end, recovered) if cmd.strip() else (None, -1, False)


NUDGE_EMPTY = "Your reply was empty. Run the next command in one ```bash block, or answer."
NUDGE_DONE = (
    "You're running unattended, so nobody will reply to that. If the task is finished, reply with no bash "
    "block, starting with 'DONE:' and your report. Otherwise run the next command in one ```bash block."
)

# Before the turn's last allowed model call: the model answers instead of being cut off after a command
LAST_STEP = (
    "[ocb-agent] This is your last model call for this turn (the step limit). Reply without a bash block: say what "
    "you found and did, and what is left to do. A command in this reply will not be run."
)
NOT_RUN = "[ocb-agent] step limit {limit} reached for this turn: the command in the last reply was not run."
# Kept in the history after such a turn, so a later turn (or --resume) doesn't take the command for one that ran
NOT_RUN_RECORD = "[ocb-agent] The command in your previous reply was not run: that turn reached its step limit."
# The step's observation when a paid call and the one asked again both answered no text (docs/DESIGN.md, Models)
UNUSABLE_HEAD = "[ocb-agent] The model call returned no usable answer twice"
UNUSABLE = (
    UNUSABLE_HEAD + " (both were paid): {error}. Nothing was run. Run the next command in one ```bash block, or answer."
)

OBSERVATION = "<returncode>{rc}</returncode>{timeout}\n<output>\n{output}\n</output>"
DROPPED = (
    "\n<note>your reply went on after its bash block; that part was dropped unread. "
    "Send one bash block per reply and end the reply there.</note>"
)
SHELL_CLOSED = "[ocb-agent] the shell was closed (the session ended); stopping this turn."
# The limit is checked before each model call: the call that crosses it finishes (and its command runs), then the
# turn stops before the next call. Its spend is restored on resume, so only a higher limit lets it go on.
COST_LIMIT = (
    "[ocb-agent] session cost limit ${limit:.2f} reached (${cost:.4f} spent): this turn stopped before its next "
    "model call, and the session can't go on at this limit. Start a new session (run ocb-agent without --resume), "
    "or resume this one with a higher --cost-limit."
)


SUMMARY_HEAD = "[Summary of the earlier conversation]"


SUMMARY_MAX = 8_000  # bytes: the summary is asked to stay under this, and cut to it if it doesn't
SUMMARY_RETRY = 3  # model calls without a summary after one failed
KEEP_OUTPUTS = 50  # saved command outputs kept in .ocb-agent/outputs (the newest)
CONTINUED = {"role": "assistant", "content": "Understood; continuing from that summary."}
RETRY_SHRINK = 0.9  # a request asked again after no usable answer is at most this share of the first one


# how the user messages the harness writes begin: never a request of the user's
HARNESS_HEADS = (SUMMARY_HEAD, NUDGE_EMPTY, NUDGE_DONE, LAST_STEP, NOT_RUN_RECORD, UNUSABLE_HEAD)


def is_request(m: dict) -> bool:
    """A message the user wrote: not an observation (tagged when it is logged), a nudge, the last-step note or a
    compaction summary."""
    text = str(m.get("content") or "")
    return m["role"] == "user" and not m.get("observation") and not text.startswith(HARNESS_HEADS)


def count_turns(messages: list[dict]) -> int:
    """The user's requests in a message list, read from the text: for sessions saved before the turn count was (and
    before observations were tagged)."""
    skip = ("<returncode>", *HARNESS_HEADS)
    return sum(1 for m in messages if m["role"] == "user" and not str(m.get("content") or "").startswith(skip))


def size(x) -> int:
    """Bytes of x as the model is sent it: its JSON (ASCII, escapes counted). The one measure of context."""
    return len(json.dumps(x))


def _head_len(text: str, room: int) -> int:
    """How many leading characters of text (longer than `room`) fit in `room` serialized bytes: an escape is never
    split."""
    return next(i for i, used in enumerate(accumulate(size(c) - 2 for c in text)) if used > room)


def cut_output(text: str, limit: int, where: str) -> str:
    """text, or its head and tail around one note (saying `where` the rest is), at most `limit` serialized bytes in
    all: a limit below the note's own size keeps the note alone. A pure function: replay re-applies it."""
    total = size(text) - 2
    if total <= limit:
        return text
    note = f"\n[... cut to its head and tail: {total} bytes in all; {where} ...]\n"
    room = max(limit - (size(note) - 2), 0) // 2
    head, tail = _head_len(text, room), _head_len(text[::-1], room)
    return text[:head] + note + text[len(text) - tail :]


def _share(sizes: list[int], room: int) -> int:
    """The largest c with sum(min(s, c)) <= room: what each item may keep when together they must fit in room."""
    used, n = 0, len(sizes)
    for k, s in enumerate(sorted(sizes)):
        if s * (n - k) > room - used:
            return max((room - used) // (n - k), 0)
        used += s
    return max(sizes, default=0)


CUT_FOR_SUMMARY = "cut for the summary request"


def _cut_reply(m: dict, limit: int) -> dict:
    """An older reply cut to its head and tail (its tool calls, if any, kept whole)."""
    return {**m, "content": cut_output(m.get("content") or "", limit, "an older reply, cut to save context")}


OBS_RC_RE = re.compile(r"<returncode>(-?\d+)</returncode>")
MASKED_RE = re.compile(r"<returncode>-?\d+</returncode>\n<masked>")
ID_RE = re.compile(r"\b0x(?:[0-9a-fA-F]{64}|[0-9a-fA-F]{40})(?![0-9a-fA-F])")
MASKED = (
    "<returncode>{rc}</returncode>\n<masked>output of {n} bytes removed to save context. To see it again, rerun a "
    "read command; never resend a transaction for it.{ids}</masked>"
)


def is_observation(m: dict) -> bool:
    """A command's output (a user message, or a native tool result), tagged when it is logged: never the user's text."""
    return bool(m.get("observation"))


def mask(m: dict) -> dict:
    """An observation as a short stub: its returncode and up to 4 addresses or hashes. A pure function of the
    message: replay re-applies it."""
    text = m["content"]
    ids = list(dict.fromkeys(ID_RE.findall(text)))[:4]
    seen = f" Ids seen: {', '.join(ids)}." if ids else ""
    stub = MASKED.format(rc=OBS_RC_RE.match(text).group(1), n=size(text) - 2, ids=seen)
    return {**m, "content": stub}


SUMMARY_PROMPT = (
    "Summarise the conversation so far for your own later use; it will replace the older messages. Keep: "
    "the user's goals and instructions, decisions taken, facts learned (addresses, amounts, tx hashes, "
    "request ids, file paths), what was done and what is still pending, and any errors. Be complete but terse: "
    f"at most {SUMMARY_MAX} characters. Do not include a bash block."
)


@dataclass
class AgentConfig:
    step_limit: int = 30  # model calls per user turn (--step-limit; a benchmark may set its own)
    cost_limit: float = 2.0  # USD per session for API (litellm) backends (marketplace models use the model budget)
    # for backends without a request cap of their own (a capped one, the mech, sets its own three numbers)
    context_bytes: int = 400_000  # the request's size, serialized: ~100k tokens at 4 bytes/token
    compact_at: float = 0.75  # the history is kept under this share of context_bytes
    output_bytes: int = 40_000  # one command's output, cut to its head and tail when it arrives
    unattended: bool = False  # headless: the turn ends only on a 'DONE:' reply
    max_nudges: int = 3  # consecutive no-action replies nudged before giving up


def _secs(s: float) -> float:
    return round(s, 3)


# Directory descriptors opened without following links (not on Windows, which has neither dir_fd nor O_NOFOLLOW)
DIR_FD = hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_DIRECTORY") and os.open in os.supports_dir_fd


def _save_at(home: Path, name: str, text: str) -> None:
    """Write text as home/.ocb-agent/outputs/name through directory descriptors opened without following links, so a
    link the agent swaps in for either directory, at any moment, is refused and never written through. The oldest
    saved outputs past KEEP_OUTPUTS go, through the same descriptor."""
    fd = os.open(home, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in (".ocb-agent", "outputs"):
            with contextlib.suppress(FileExistsError):
                os.mkdir(part, 0o755, dir_fd=fd)
            sub = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = sub
        out = os.open(name, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600, dir_fd=fd)
        with os.fdopen(out, "w", encoding="utf-8") as f:
            f.write(text)
        with contextlib.suppress(OSError):  # the oldest go; one that can't is left
            names = sorted(
                (n for n in os.listdir(fd) if n.endswith(".txt")),
                key=lambda n: os.stat(n, dir_fd=fd, follow_symlinks=False).st_mtime,
            )
            for old in names[:-KEEP_OUTPUTS]:
                os.unlink(old, dir_fd=fd)
    finally:
        os.close(fd)


def _save_by_path(home: Path, name: str, text: str) -> None:  # pragma: no cover - Windows: by path, links checked
    outputs = safe_dir(home, ".ocb-agent", "outputs")
    write_file(outputs / name, text)
    with contextlib.suppress(OSError):
        for old in sorted(outputs.glob("*.txt"), key=os.path.getmtime)[:-KEEP_OUTPUTS]:
            old.unlink()


def _view(messages: list[dict]) -> list[dict]:
    """The messages as the model is sent them: without record-only fields (`dropped`, `observation`)."""
    record = ("dropped", "observation")
    return [{k: v for k, v in m.items() if k not in record} if any(k in m for k in record) else m for m in messages]


def _flatten_tools(messages: list[dict]) -> list[dict]:
    """Tool calls and results as plain text, for the summary request (and for backends without tools)."""
    out = []
    for m in messages:
        if m.get("tool_calls"):
            cmds = "\n".join(json.loads(c["function"]["arguments"] or "{}").get("command", "") for c in m["tool_calls"])
            out.append({"role": "assistant", "content": (m.get("content") or "") + f"\n```bash\n{cmds}\n```"})
        elif m["role"] == "tool":
            out.append({"role": "user", "content": m["content"]})
        else:
            out.append({"role": m["role"], "content": m.get("content") or ""})
    return out


class Session:
    """Append-only JSONL: one event per message, plus mask and compaction events. Replay = resume."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    @classmethod
    def new(cls, root: Path) -> Session:
        sid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        return cls(root / f"{sid}.jsonl")

    @property
    def id(self) -> str:
        return self.path.stem

    def append(self, event: dict) -> None:
        with self._lock, self.path.open("a") as f:  # the broker thread saves spend too
            f.write(json.dumps(event) + "\n")

    def events(self) -> list[dict]:
        """Every event logged so far, in order."""
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text().splitlines()]

    def replay(self) -> tuple[list[dict], dict]:
        """The message list and state to resume from. Timing (`t`, `dur_s`, `ttft_s`) sits on the event, outside the
        message, so it never reaches the model; sessions saved before it was logged replay the same."""
        messages, state = [], {}
        for ev in self.events():
            if ev["type"] == "message":
                messages.append(ev["message"])
            elif ev["type"] == "compaction":
                messages = ev["messages"]
            elif ev["type"] == "mask":  # the observations at these indices, stubbed as when it was logged
                messages = [mask(m) if i in ev["at"] else m for i, m in enumerate(messages)]
            elif ev["type"] == "cut":  # older replies, cut to their head and tail as when it was logged
                messages = [_cut_reply(m, ev["limit"]) if i in ev["at"] else m for i, m in enumerate(messages)]
            elif ev["type"] == "state":
                state.update(ev["state"])
        return messages, state


LOG_FLAGS = os.O_WRONLY | os.O_APPEND | os.O_CREAT
# where the OS has them: the file itself is no symlink (O_NOFOLLOW covers the last component only), opening a FIFO
# with no reader fails instead of blocking (O_NONBLOCK), and Windows writes the bytes as they are (O_BINARY)
LOG_FLAGS |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)


def append_nofollow(path: Path, text: str) -> None:
    """Append text to path, created if missing. The log file itself is never a symlink (where the OS can tell: not
    on Windows), and is written only when it is a regular file with one link: not a FIFO, a device or a hard link
    to another file."""
    fd = os.open(path, LOG_FLAGS, 0o600)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
            raise OSError(f"not a regular file with one link: {path}")
        data = memoryview(text.encode("utf-8"))
        while data:  # a short write writes the rest next
            n = os.write(fd, data)
            if n <= 0:  # nothing written: looping would never end
                raise OSError("short write")
            data = data[n:]
    finally:
        os.close(fd)


class TimingLog:
    """`ocb.log` in the launcher's --log-dir: one line per model call and per command, in the shape of Connect's own
    timing lines, `[<local time>] [INFO] [ocb] <event> {json} [session=<id>]`, so the two logs join on the launch's
    session id (and a connect: model call on its Idempotency-Key, which Connect's completion id ends with). A line
    that can't be written is dropped, the first one said on stderr: the log never stops the session."""

    def __init__(self, path: Path, session_id: str | None = None):
        self.path, self.session_id = path, session_id
        self._lock = threading.Lock()
        self._warned = False

    def write(self, event: str, fields: dict) -> None:
        now = datetime.now()  # local time, as Connect's log.txt (logging's asctime): the two logs join by time
        stamp = now.strftime("%Y-%m-%d %H:%M:%S,") + f"{now.microsecond // 1000:03d}"
        tail = f" [session={self.session_id}]" if self.session_id else ""
        line = f"[{stamp}] [INFO] [ocb] {event} {json.dumps({'session_id': self.session_id, **fields})}{tail}\n"
        with self._lock:
            try:
                append_nofollow(self.path, line)
            except OSError as e:
                if not self._warned:
                    self._warned = True
                    print(f"ocb-agent: warning: timing log lines dropped: {self.path} ({e})", file=sys.stderr)


@dataclass
class UI:
    """Callbacks; the CLI prints, the eval runner records, tests ignore."""

    on_token: Callable[[str], None] = lambda s: None
    on_action: Callable[[str], None] = lambda s: None
    on_observation: Callable[[dict], None] = lambda o: None
    on_info: Callable[[str], None] = lambda s: None


@dataclass
class Agent:
    model: object
    shell: object
    system_prompt: str
    session: Session | None = None
    config: AgentConfig = field(default_factory=AgentConfig)
    messages: list = field(default_factory=list)
    ledger: object = None  # snapshot() -> dict / restore(dict): the session's spend outside the agent (runtime)
    cost: float = 0.0
    n_calls: int = 0
    n_compactions: int = 0
    n_truncated: int = 0  # replies cut after their first bash block (the model ran ahead, e.g. invented output)
    n_markup_recovered: int = 0  # steps read from tool-call markup in the reply text (the provider didn't parse it)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0  # prompt tokens the provider served from its cache (part of prompt_tokens), where reported
    reasoning_tokens: int = 0  # completion tokens the model spent reasoning (part of completion_tokens), where reported
    cost_sources: dict = field(default_factory=dict)  # model calls per cost source: billed (by the provider), estimate
    n_turns: int = 0  # the user's requests this session (send calls)
    last_request: str = ""  # the latest of them (first 500 characters), for the recap on --resume
    launch_session_id: str | None = None
    timing_log: TimingLog | None = None
    turn: Callable = contextlib.nullcontext  # a context manager held around each turn (the policy's, by the runtime)
    # monotonic start of the current turn (of the agent, before its first turn): events log `t` from it
    t0: float = field(default=0.0, init=False, repr=False)
    _summary_after: int = field(default=0, init=False, repr=False)  # after a failed summary: no other before this call
    _asked_again: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        self.t0 = time.monotonic()
        if not self.messages:
            self._add({"role": "system", "content": self.system_prompt})

    # ---- public --------------------------------------------------------
    @classmethod
    def resume(cls, session: Session, model, shell, system_prompt: str, config: AgentConfig | None = None, ledger=None):
        messages, state = session.replay()
        if messages and messages[0]["role"] == "system":  # today's prompt: the sandbox in place now, the edited brief
            messages[0] = {"role": "system", "content": system_prompt}
        agent = cls(
            model=model,
            shell=shell,
            system_prompt=system_prompt,
            session=session,
            config=config or AgentConfig(),
            messages=messages,
            ledger=ledger,
            cost=float(state.get("cost") or 0.0),  # caps are per session, not per process
            cost_sources=dict(state.get("cost_sources") or {}),
            n_calls=int(state.get("n_calls") or 0),  # and so are the counts the session reports
            prompt_tokens=int(state.get("prompt_tokens") or 0),
            completion_tokens=int(state.get("completion_tokens") or 0),
            cached_tokens=int(state.get("cached_tokens") or 0),
            reasoning_tokens=int(state.get("reasoning_tokens") or 0),
            n_compactions=int(state.get("n_compactions") or 0),
            n_truncated=int(state.get("n_truncated") or 0),
            n_markup_recovered=int(state.get("n_markup_recovered") or 0),
            n_turns=int(state.get("n_turns") or count_turns(messages)),
            last_request=str(state.get("last_request") or ""),
        )
        if ledger is not None:
            ledger.restore(state)
        if state.get("cwd") and Path(state["cwd"]).is_dir():
            shell.run(f"cd {json.dumps(state['cwd'])}")
        return agent

    def _query(self, messages: list[dict], on_token=None, ui: UI | None = None) -> tuple[dict, dict]:
        """A model call: (reply, timing). timing has `dur_s` (request sent to reply complete) and, once a token
        arrived, `ttft_s`. If the call fails after paying (a mech follow-up), its spend is
        saved before the error goes up, so `--resume` keeps it. Record-only fields (`dropped`) never reach the
        model. A request over the size cap is refused here, before it is sent."""
        messages = _view(messages)
        cap = self._limits()[0]
        if (n := size(messages)) > cap:
            raise ContextTooLarge(f"the request is {n} bytes, over the {cap}-byte limit: not sent (nothing paid)")
        start, first = time.monotonic(), []

        def token(s: str) -> None:
            if not first:
                first.append(time.monotonic())
            if on_token:
                on_token(s)

        try:
            reply = self.model.query(messages, on_token=token)
        except BaseException as e:  # Ctrl-C too: a call interrupted after it went out may have been paid
            cost = getattr(e, "model_cost", None)
            source = None if cost is None else getattr(e, "model_cost_source", "unknown")
            if cost is not None:  # a failed call the model counted all the same
                self._count({"cost": cost, "cost_source": source})
            self._save_state()
            failed = {"outcome": "failed", "error": type(e).__name__, "dur_s": _secs(time.monotonic() - start)}
            self._timing("model_call", failed | {"cost": cost, "cost_source": source})
            raise
        timing = {"dur_s": _secs(time.monotonic() - start)}
        if first:
            timing["ttft_s"] = _secs(first[0] - start)
        self._timing(
            "model_call",
            {"outcome": "answered", **timing, "cost": reply.get("cost"), "cost_source": reply.get("cost_source")},
        )
        if ui is not None and reply.get("notice"):  # what the model wants the user to know about this call
            ui.on_info(f"[ocb-agent] {reply['notice']}")
        return reply, timing

    def _run(self, cmd: str) -> tuple[dict, dict]:
        """A shell command: (output, timing), `dur_s` from sending it to its returncode."""
        start = time.monotonic()
        out = self.shell.run(cmd)
        ran = {"dur_s": _secs(time.monotonic() - start)}
        self._timing("command", {**ran, "returncode": out.get("returncode"), "timed_out": bool(out.get("timed_out"))})
        return out, ran

    def _t(self) -> float:
        return _secs(time.monotonic() - self.t0)

    def _timing(self, event: str, fields: dict) -> None:
        """A line in ocb.log (--log-dir), when there is one: the agent's session, and a connect: model call's
        Idempotency-Key."""
        if self.timing_log is None:
            return
        head = {"agent_session": self.session.id if self.session else None}
        if event == "model_call" and (key := getattr(self.model, "last_key", None)):
            head["idempotency_key"] = key
        self.timing_log.write(event, head | fields)

    def log_launch(self, **fields) -> None:
        """What the launcher handed this process (--session-id, --log-dir): a `launch` event in the session log, the
        launch's session id in the session's state, and a `session_start` line in ocb.log."""
        if self.session:
            self.session.append({"type": "launch", "session_id": self.launch_session_id, **fields, "t": self._t()})
        self._save_state()
        self._timing("session_start", fields)

    def _count(self, reply: dict) -> None:
        """Every model call, the turn's and compaction's summary alike: one call, its cost and its tokens."""
        self.n_calls += 1
        self.cost += reply.get("cost", 0.0) or 0.0
        u = reply.get("usage") or {}
        self.prompt_tokens += int(u.get("prompt_tokens") or 0)
        self.completion_tokens += int(u.get("completion_tokens") or 0)
        self.cached_tokens += int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        self.reasoning_tokens += int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        if src := reply.get("cost_source"):
            self.cost_sources[src] = self.cost_sources.get(src, 0) + 1

    def _save_state(self) -> None:
        """cwd plus everything spent and counted so far, so --resume continues the same caps and totals."""
        if self.session:
            state = {
                "cost": self.cost,
                "cost_sources": self.cost_sources,
                "n_calls": self.n_calls,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "cached_tokens": self.cached_tokens,
                "reasoning_tokens": self.reasoning_tokens,
                "n_compactions": self.n_compactions,
                "n_truncated": self.n_truncated,
                "n_markup_recovered": self.n_markup_recovered,
                "n_turns": self.n_turns,
                "last_request": self.last_request,
                **(self.ledger.snapshot() if self.ledger else {}),
            }
            # None too: replay's update must not keep an earlier launch's id after a --resume without one
            state["launch_session_id"] = self.launch_session_id
            if self.shell is not None:
                state["cwd"] = self.shell.cwd
            self.session.append({"type": "state", "state": state, "t": self._t()})

    def log_approval(self, event: dict) -> None:
        """An `approval` event in the session log: a call the broker's policy decided (Policy.event's fields). Never
        replayed: a record for the user, beside the messages."""
        if self.session:
            self.session.append({"type": "approval", **event, "t": self._t()})

    def send(self, user_text: str, ui: UI | None = None) -> str:
        """One user turn: loop until the model replies without an action. Returns that reply."""
        with self.turn():
            return self._send(user_text, ui or UI())

    def _send(self, user_text: str, ui: UI) -> str:
        self.t0 = time.monotonic()  # the turn's events log `t` from here
        self._asked_again = False
        self._check_room({"role": "user", "content": user_text})
        self._add({"role": "user", "content": user_text})
        self.n_turns += 1
        self.last_request = user_text[:500]
        nudges = 0
        limit = self.config.step_limit
        for step in range(limit):
            if getattr(self.shell, "closed", False):  # the session was closed under a running turn
                return self._stop(SHELL_CLOSED, ui)
            last = step == limit - 1
            compactions = self.n_compactions
            self._fit(ui)
            if self.cost >= self.config.cost_limit:  # checked before each model call: no call starts past the limit
                return self._stop(COST_LIMIT.format(limit=self.config.cost_limit, cost=self.cost), ui)
            # the model answers on its last call, rather than the turn ending on a command's output. The note joins
            # the history only once the call answered: a failed call (Connect unavailable, a provider error) leaves
            # no stale "last call" behind for the next turn
            note = [{"role": "user", "content": LAST_STEP}] if last else []
            self._check_send()
            reply, timing = self._ask(note, ui, last, summarised=self.n_compactions > compactions)
            if reply is None and timing.get("closed"):  # closed under a call that answered no text
                return self._stop(SHELL_CLOSED, ui)
            if reply is None:  # no usable answer twice: the error is the step's observation, and the turn goes on
                self._add({"role": "user", "content": UNUSABLE.format(error=timing["error"])})
                self._save_state()
                continue
            for m in note:
                self._add(m)
            self._count(reply)
            self._save_state()  # the call's spend, before anything else can fail
            text = reply["content"] or ""
            calls = reply.get("tool_calls") or []
            if calls:  # native tool calling: run the first call; answer the rest without running them
                self._add(
                    {
                        "role": "assistant",
                        "content": text,
                        "tool_calls": [
                            {
                                "id": c["id"],
                                "type": "function",
                                "function": {"name": c["name"], "arguments": c["arguments"]},
                            }
                            for c in calls
                        ],
                    },
                    timing,
                )
                if last:  # no command runs on the last call: each call is answered, so the history stays valid
                    for c in calls:
                        self._add({"role": "tool", "tool_call_id": c["id"], "content": "not run: step limit reached"})
                    return self._not_run(text, ui)
                nudges = 0
                cmd = calls[0]["command"]
                ui.on_action(cmd)
                out, ran = (
                    self._run(cmd)
                    if cmd
                    else ({"output": "error: the bash tool needs a 'command'", "returncode": -1}, {})
                )
                if out.get("closed"):
                    return self._stop(SHELL_CLOSED, ui)
                ui.on_observation(out)
                tool = {"role": "tool", "tool_call_id": calls[0]["id"], "content": self._observation(out)}
                self._add({**tool, "observation": True}, ran)
                for c in calls[1:]:
                    self._add(
                        {
                            "role": "tool",
                            "tool_call_id": c["id"],
                            "content": "not run: one command per step. Call it again after reading the output above.",
                        }
                    )
                self._save_state()
                continue
            cmd, end, recovered = text_action(text)
            self.n_markup_recovered += recovered
            dropped = cmd is not None and bool(text[end:].strip())
            message = {"role": "assistant", "content": text}
            if dropped:
                # Anything after the first action was written without seeing its output (often an invented
                # <output> and more commands). Keep the reply up to the action, run it, drop the rest, and say so.
                # The model's context gets the cut reply; the session and transcript also keep what was cut.
                text = text[:end]
                message = {"role": "assistant", "content": text, "dropped": message["content"][end:]}
                self.n_truncated += 1
            self._add(message, timing)
            if last and cmd is not None:
                return self._not_run(text, ui)
            if last and cmd is None and not text.strip():  # an empty last reply: the turn ends, no nudge left behind
                break
            if last and cmd is None and text.strip() and self.config.unattended:  # its answer, DONE: or not
                done = text.lstrip().upper().startswith("DONE")
                return text.lstrip()[5:].lstrip() if done else text
            if cmd is None:
                done = text.lstrip().upper().startswith("DONE")
                if text.strip() and (done or not self.config.unattended):
                    return text.lstrip()[5:].lstrip() if done and self.config.unattended else text
                if nudges >= self.config.max_nudges:  # say why the turn ended rather than return nothing
                    return (
                        text or f"[ocb-agent] the model gave {nudges + 1} empty replies in a row; stopping this turn."
                    )
                nudges += 1
                if text and not text.endswith("\n"):  # end the streamed reply, so the next one starts on a new line
                    ui.on_token("\n")
                self._add({"role": "user", "content": NUDGE_DONE if text.strip() else NUDGE_EMPTY})
                continue
            nudges = 0
            ui.on_action(cmd)
            out, ran = self._run(cmd)
            if out.get("closed"):
                return self._stop(SHELL_CLOSED, ui)
            ui.on_observation(out)
            seen = self._observation(out) + (DROPPED if dropped else "")
            self._add({"role": "user", "content": seen, "observation": True}, ran)
            self._save_state()
        return self._stop(f"[ocb-agent] step limit {self.config.step_limit} reached for this turn.", ui)

    def _ask(self, note: list[dict], ui: UI, last: bool, summarised: bool = False) -> tuple[dict | None, dict]:
        """A turn's model call: (reply, timing), or (None, {"error": text}) when the call asked again after no usable
        answer failed the same way, or (None, {"closed": True}) when the session was closed under a call that
        answered no text. The rule for asking again is in docs/DESIGN.md (Models)."""
        try:
            return self._query([*self.messages, *note], on_token=ui.on_token, ui=ui)
        except AnswerUnusable as e:
            first = e
        if self._closed():  # the session ended under the call: the turn stops as at any step
            return None, {"closed": True}
        if self._asked_again or self._spent():  # once per turn: a mech that keeps failing ends the turn
            raise first
        self._asked_again = True
        ui.on_info(f"[ocb-agent] {first}; compacting the history to ask once more")
        most = RETRY_SHRINK * size(_view([*self.messages, *note]))

        def fits(messages: list[dict]) -> bool:
            return size(_view([*messages, *note])) <= most

        # one summary per step (the step's own, if it had one), and none right after one that failed
        if not summarised and self.n_calls >= self._summary_after:
            # half the current history, and at least the newest command with all that followed it (its output, which
            # the model hasn't read yet): the request goes on ending on what the model is to answer
            latest = self._pinned()[1]
            newest = max((i for i, m in enumerate(self.messages) if m["role"] == "assistant"), default=None)
            keep = newest if newest is not None and newest > (latest if latest is not None else -1) else None
            failed = self.compact(ui, tail=self._budget()[0] / 2, fits=fits, keep_from=keep)
            if failed is not None:  # the summary's own failure ends the turn: a Connect outage reads as one
                raise failed
        if not fits(self.messages):  # not clearly shorter: about the same request isn't paid for again
            ui.on_info("[ocb-agent] the history couldn't be shortened: not asked again")
            raise first
        if self._closed():  # the session ended during the summary
            return None, {"closed": True}
        if self._spent():  # the summary call may have spent what was left
            raise first
        self._check_send()
        try:
            return self._query([*self.messages, *note], on_token=ui.on_token, ui=ui)
        except AnswerUnusable as e:
            ui.on_info(f"[ocb-agent] the second attempt answered no text too: {e}")
            if last:
                raise
            return None, {"error": str(e)}

    def _closed(self) -> bool:
        """Whether the session was closed under the running turn (--turn-seconds, SIGTERM): no more calls are paid."""
        return getattr(self.shell, "closed", False)

    def _spent(self) -> bool:
        """Whether no other model call may start: the model's budget (--model-budget) or the session's cost limit
        is spent."""
        budget = getattr(self.model, "budget", None)
        over = budget is not None and getattr(self.model, "spent", 0.0) >= budget
        return over or self.cost >= self.config.cost_limit

    def _not_run(self, text: str, ui: UI) -> str:
        """The turn's end when the last allowed reply holds a command anyway: its text, and a note that the command
        was not run."""
        note = NOT_RUN.format(limit=self.config.step_limit)
        self._add({"role": "user", "content": NOT_RUN_RECORD})  # the history says so, for later turns and --resume
        self._save_state()
        ui.on_info(note)
        return f"{text.rstrip()}\n\n{note}" if text.strip() else note

    @staticmethod
    def _stop(msg: str, ui: UI) -> str:
        ui.on_info(msg)
        return msg

    def compact(
        self, ui: UI | None = None, tail: float = 0, fits=None, keep_from: int | None = None
    ) -> Exception | None:
        """Summarise the history up to a kept tail of at most `tail` bytes (/compact keeps none), or from `keep_from`
        on. The system prompt, the first task, the latest user message and the summary stay verbatim. If the summary
        call fails, the history stays as it is and the turn goes on (its error is returned); so it does when
        `fits(new history)` is given and false (the summary call still counted)."""
        ui = ui or UI()
        msgs = self.messages
        first, latest, k, covered = self._split(tail, keep_from)
        if not covered:
            return
        pinned = [msgs[i] for i in dict.fromkeys((first, latest)) if i is not None and i < k]
        if fits is not None and not fits([msgs[0], *pinned, *msgs[k:]]):  # not even with no summary at all
            ui.on_info("[ocb-agent] a summary couldn't shorten the history enough: none bought")
            return
        # the request is temporary, and kept to the target, or to the model's share of it (`summary_input_share`, set
        # by a model with a bounded reply, so it has room left to answer): the oldest command outputs it covers
        # become stubs first, then its messages are cut to their head and tail
        share = getattr(self.model, "summary_input_share", 1.0)
        prompt, target = {"role": "user", "content": SUMMARY_PROMPT}, int(share * self._limits()[1])
        covered_msgs = list(msgs[1:k])
        excess = size([msgs[0], *_flatten_tools(covered_msgs), prompt]) - target
        for i, m in enumerate(covered_msgs):
            if excess <= 0:
                break
            if is_observation(m) and not MASKED_RE.match(m["content"]):
                covered_msgs[i] = mask(m)
                excess -= size(m["content"]) - size(covered_msgs[i]["content"])
        middle = _flatten_tools(covered_msgs)
        if size([msgs[0], *middle, prompt]) > target:
            bare = size([msgs[0], *({**m, "content": ""} for m in middle), prompt])
            keep = _share([size(m["content"]) - 2 for m in middle], target - bare)
            middle = [{**m, "content": cut_output(m["content"], keep, CUT_FOR_SUMMARY)} for m in middle]
        try:
            reply, timing = self._query([msgs[0], *middle, prompt], ui=ui)
        except Exception as e:  # noqa: BLE001 - a failed summary isn't fatal: the masked history goes on
            self._summary_after = self.n_calls + SUMMARY_RETRY  # not tried again at every step
            ui.on_info(f"[ocb-agent] the summary failed, going on without it: {e}")
            return e  # for a caller that ends the turn on it (the retry), so it reads as what it was
        self._count(reply)
        text = cut_output(ACTION_RE.sub("", reply["content"]).strip(), SUMMARY_MAX, "the summary, cut to its limit")
        if not text or text == "None":  # a paid call with no summary in it: the history stays, as for an error
            self._summary_after = self.n_calls + SUMMARY_RETRY
            self._save_state()
            ui.on_info("[ocb-agent] the summary failed, going on without it: the model returned no summary")
            return
        new = [
            msgs[0],
            *pinned,
            {"role": "user", "content": f"{SUMMARY_HEAD}\n{text}"},
            # a kept tail that starts on the model's own command follows the summary directly: roles still alternate
            *([] if k < len(msgs) and msgs[k]["role"] == "assistant" else [CONTINUED]),
            *msgs[k:],
        ]
        if fits is not None and not fits(new):  # a summary that doesn't shorten the history enough isn't applied
            self._summary_after = self.n_calls + SUMMARY_RETRY  # nor bought again at once, as for a failed one
            self._save_state()
            ui.on_info("[ocb-agent] the summary didn't shorten the history enough: it is kept as it was")
            return
        self.messages = new
        self.n_compactions += 1
        if self.session:
            self.session.append({"type": "compaction", "messages": self.messages, "t": self._t(), **timing})
        self._save_state()  # the summary call is counted like any other, so a resume keeps it
        ui.on_info(f"[ocb-agent] compacted {len(covered)} messages into a summary")

    # ---- internals -----------------------------------------------------
    def _split(self, tail: float, keep_from: int | None = None) -> tuple[int | None, int | None, int, list[int]]:
        """(first task, latest user message, start of the kept tail, the messages a summary covers): the tail is the
        newest messages within `tail` bytes, starting on a user message, or at `keep_from` at the latest (whatever
        its size)."""
        msgs = self.messages
        first, latest, summary = self._pinned()
        lo = max(first or 0, summary + 1 if summary is not None else 0) + 1  # the previous summary is summarised
        k = len(msgs)
        while k > lo:
            tail -= 0 if k - 1 == latest else size(msgs[k - 1]) + 2
            if tail < 0:
                break
            k -= 1
        while k < len(msgs) and msgs[k]["role"] != "user":  # the kept tail starts on a user message, not a tool result
            k += 1
        if keep_from is not None and keep_from < k:
            k = max(keep_from, lo)
        return first, latest, k, [i for i in range(1, k) if i not in (first, latest)]

    def _observation(self, out: dict) -> str:
        """A command's output for the model: over the backend's share, cut to its head and tail once, here, with the
        full output saved to a file the note names."""
        timeout = (
            "\n<note>the command timed out and was killed; the shell was restarted</note>"
            if out.get("timed_out")
            else ""
        )
        output, limit = out["output"].rstrip("\n"), self._limits()[2]
        if size(output) - 2 > limit:
            path = self._save_output(output)
            if path is None:
                where = "the full output could not be saved"
            elif ELIDED in output:  # the shell's memory guard cut it first: the file holds what was left
                where = f"the output is saved in {path}, already cut by the shell to {MAX_OUTPUT:,} characters"
            else:
                where = f"the full output is in {path} (grep, sed or tail it)"
            output = cut_output(output, limit, where)
        return OBSERVATION.format(rc=out["returncode"], timeout=timeout, output=output)

    def _save_output(self, text: str) -> str | None:
        """Save a command's full output under the agent's directory (.ocb-agent/outputs), keeping the newest
        KEEP_OUTPUTS files: its path (POSIX form), or None."""
        home = getattr(self.shell, "home", None)
        if not home:
            return None
        name = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}.txt"
        try:
            (_save_at if DIR_FD else _save_by_path)(Path(home), name, text)
        except (OSError, RuntimeError):  # a read-only directory, a planted symlink: the note says it wasn't saved
            return None
        return (Path(home) / ".ocb-agent" / "outputs" / name).as_posix()

    def _limits(self) -> tuple[int, int, int]:
        """(cap, target, output) in serialized bytes: the request's hard limit, the most the history is kept at, and
        one command output's share. A backend with a request cap (the chat mech) sets all three."""
        cap = getattr(self.model, "max_prompt_bytes", None)
        if cap:
            return cap, self.model.target_bytes, self.model.output_bytes
        c = self.config
        return c.context_bytes, int(c.compact_at * c.context_bytes), c.output_bytes

    def _pinned(self) -> tuple[int | None, int | None, int | None]:
        """Indices of the first task, the latest user message and the latest summary (None where there is none)."""
        reqs = [i for i, m in enumerate(self.messages) if is_request(m)]
        sums = [i for i, m in enumerate(self.messages) if str(m.get("content") or "").startswith(SUMMARY_HEAD)]
        return (reqs[0] if reqs else None), (reqs[-1] if reqs else None), (sums[-1] if sums else None)

    def _fixed(self) -> set[int]:
        """The messages budgeted first, never masked or cut: the system prompt, the first task, the latest summary
        (with its reply) and the latest user message."""
        first, latest, summary = self._pinned()
        fixed = {0, first, latest, *self._summary_pair(summary)}
        return {i for i in fixed if i is not None and i < len(self.messages)}

    def _summary_pair(self, summary: int | None) -> tuple[int, ...]:
        """The latest summary and its reply: the next message only when it is that reply (CONTINUED), not the
        model's own command a retry kept right after the summary."""
        if summary is None:
            return ()
        nxt = self.messages[summary + 1] if summary + 1 < len(self.messages) else None
        replied = nxt is not None and nxt.get("role") == "assistant" and nxt.get("content") == CONTINUED["content"]
        return (summary, summary + 1) if replied else (summary,)

    def _budget(self) -> tuple[int, int]:
        """(variable, free): bytes beyond the fixed parts, and the room the target leaves for them."""
        view = _view(self.messages)
        fixed = sum(size(view[i]) + 2 for i in self._fixed())
        return size(view) - fixed, self._limits()[1] - fixed

    def _check_room(self, user: dict) -> None:
        """Before a turn's first paid call: refuse a system prompt, or a user message, that leaves the conversation
        too little room. A user message is never cut."""
        _, target, out = self._limits()
        floor = 2 * out + 4_000
        system = size(self.messages[0])
        if target - system < floor:
            raise ContextTooLarge(
                f"the system prompt is {system} bytes: it leaves {target - system} of the model's {target}-byte "
                f"context budget, and a conversation needs {floor}. Shorten the brief (AGENTS.md) or its skills."
            )
        first, _, summary = self._pinned()
        view = _view(self.messages)
        part = {
            "the system prompt": system,
            "the first task": 0 if first is None else size(view[first]) + 2,
            "the latest summary": sum(size(view[i]) + 2 for i in self._summary_pair(summary)),
        }
        fixed = system + part["the first task"] + part["the latest summary"] + size(user) + 2
        if target - fixed < floor:
            pinned = ", ".join(f"{name} ({n})" for name, n in part.items() if n)
            raise ContextTooLarge(
                f"the message is {size(user)} bytes: with {pinned} it leaves {target - fixed} of the model's "
                f"{target}-byte context budget, and a conversation needs {floor}. Not sent (nothing paid): save long "
                "text to a file in the working directory and ask for it to be read."
            )

    def _check_send(self) -> None:
        """Right before a turn's model call: refuse a request over the cap, and say what to do next."""
        cap = self._limits()[0]
        if (n := size(_view(self.messages))) > cap:
            what = "Run /compact, or start a new session." if self._split(0)[3] else "Start a new session."
            raise ContextTooLarge(
                f"the request is {n} bytes, over the {cap}-byte limit: not sent (nothing paid). Commands this turn "
                f"already ran did run: check balances or the history before redoing any of them. {what}"
            )

    def _fit(self, ui: UI) -> None:
        """Before each model call: over budget, mask the oldest observations down to half of it (never the newest
        2); summarise only if that isn't enough, keeping a tail of half the free budget. If there is still too much
        (the summary failed, or waits after a failure), cut older replies (not the newest 2) to their head and tail;
        a request still over the cap tries the summary again, wait or not."""
        variable, free = self._budget()
        if variable <= free:
            return
        obs = [i for i, m in enumerate(self.messages) if is_observation(m)][:-2]
        excess, at = variable - free / 2, []
        for i in (i for i in obs if not MASKED_RE.match(self.messages[i]["content"])):
            if excess <= 0:
                break
            stub = mask(self.messages[i])
            excess -= size(self.messages[i]) - size(stub)
            self.messages[i] = stub
            at.append(i)
        if at and self.session:
            self.session.append({"type": "mask", "at": at, "t": self._t()})
        variable, free = self._budget()
        waiting = self.n_calls < self._summary_after  # a summary failed lately: wait, while the request still fits
        if variable > free and not waiting:
            self.compact(ui, tail=free / 2)
            variable, free = self._budget()
        if variable > free:
            self._cut_replies(variable, free)
            if waiting and size(_view(self.messages)) > self._limits()[0]:  # over the cap: only a summary can fit it
                self.compact(ui, tail=self._budget()[1] / 2)

    def _cut_replies(self, variable: int, free: int) -> None:
        """Cut older replies (not the newest 2, nor the summary's) to their head and tail, down to half the budget."""
        fixed = self._fixed()
        replies = [i for i, m in enumerate(self.messages) if m["role"] == "assistant" and i not in fixed][:-2]
        sizes = [size(self.messages[i].get("content") or "") - 2 for i in replies]
        keep = _share(sizes, int(free / 2 - (variable - sum(sizes))))
        at = [i for i, n in zip(replies, sizes, strict=True) if n > keep]
        for i in at:
            self.messages[i] = _cut_reply(self.messages[i], keep)
        if at and self.session:
            self.session.append({"type": "cut", "at": at, "limit": keep, "t": self._t()})

    def _add(self, message: dict, timing: dict | None = None) -> None:
        """Log a message. Its event carries `t` (seconds since the turn started) and the timing of the model call
        or command that produced it, beside the message: the message itself, what the model is sent, is unchanged."""
        self.messages.append(message)
        if self.session:
            self.session.append({"type": "message", "message": message, "t": self._t(), **(timing or {})})
