"""Wire a session together: workspace, broker, sandboxed shell, model, agent."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import math
import os
import sys
import time
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePath

from . import __version__
from .agent import Agent, AgentConfig, Session, TimingLog, append_nofollow, count_turns
from .broker import Broker
from .call_view import MechTerms, is_address
from .caps import SESSION_TOKEN_TTL_S, SessionCaps, session_tokens
from .chains import CHAT_MECHS, NATIVE, OLAS_EVM_CHAINS, STABLE_SYMBOLS, native_symbol, native_usd
from .connect_client import ConnectClient, ConnectError
from .model import ConnectModel, LitellmModel, ModelError, import_litellm, probe_connect
from .pearl_cli import PAYLOADS_ENV
from .policy import CALL_DEADLINE_S, Policy, arguments_from, read_only_from
from .sandbox import BWRAP, wrapper_for
from .sandbox import resolve as resolve_sandbox
from .shell import PersistentShell
from .token_names import READ_ERRORS, TokenNames, Warnings, eth_call, read_decimals
from .workspace import Workspace, build_system_prompt


def state_dir() -> Path:
    """$XDG_STATE_HOME/olas-ocb-agent, by default ~/.local/state/olas-ocb-agent: not a path the sandbox may write."""
    xdg = os.environ.get("XDG_STATE_HOME", "")
    return (Path(xdg) if os.path.isabs(xdg) else Path.home() / ".local" / "state") / "olas-ocb-agent"


STATE_DIR = state_dir()
TERMS_TIMEOUT_S = 10.0  # a mech's terms for a prompt: per request, and the first lookup also opens the MCP session
PRICING_TIMEOUT_S = 20.0  # an RPC read that prices the model's spend


def default_sessions_dir(root: Path) -> Path:
    """Where a workspace's sessions live by default: one directory per workspace, named by its resolved path."""
    return STATE_DIR / "sessions" / hashlib.sha256(str(Path(root).resolve()).encode()).hexdigest()


class SessionNotFound(FileNotFoundError):
    """--resume named a session that isn't there (or there is none to resume)."""

    def __init__(self, msg: str, sessions_dir: Path):
        super().__init__(msg)
        self.sessions_dir = sessions_dir


class WorkspaceBusy(RuntimeError):
    """Another session runs in the same agent directory."""


def lock_path(agent_dir: Path) -> Path:
    """The lock of one agent directory: in the state dir, named by its resolved path (as the sessions dirs are)."""
    return STATE_DIR / "locks" / f"{hashlib.sha256(str(Path(agent_dir).resolve()).encode()).hexdigest()}.lock"


HELD_ERRNOS = {errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK}  # the lock is held by another process (flock, msvcrt)


def lock_workspace(ws: Workspace) -> int:
    """Take the agent directory's lock for this session, or refuse to start: two sessions in one directory would
    share the shim, so one's `pearl` calls would go through the other's broker, token, caps and approvals. Returns
    the descriptor that holds it (closing it releases the lock, also when the process dies)."""
    path = lock_path(ws.agent_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        _try_lock(fd)
    except OSError as e:
        os.close(fd)
        if e.errno not in HELD_ERRNOS:  # no flock on this filesystem, say: not another session; the real cause
            raise
        hint = "start it with --agent-subdir <another name>" if ws.connect else "run it in another directory"
        raise WorkspaceBusy(
            f"another ocb-agent session is running in {ws.agent_dir}: end it first, or {hint}"
        ) from None
    return fd


if os.name == "nt":  # pragma: no cover - Windows: a byte-range lock on the file's first byte

    def _try_lock(fd: int) -> None:
        import msvcrt

        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)

else:

    def _try_lock(fd: int) -> None:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def unlock_workspace(fd: int | None) -> None:
    if fd is not None:
        with contextlib.suppress(OSError):
            os.close(fd)


@dataclass
class Runtime:
    agent: Agent
    workspace: Workspace
    shell: PersistentShell
    broker: Broker | None
    policy: Policy
    sandbox_desc: str
    lock_fd: int | None = None  # the agent directory's lock (lock_workspace), released at close

    def close(self):
        try:
            self.shell.close()
            if self.broker:
                self.broker.stop()
                self.workspace.remove_shim()  # only if it is still this session's
        finally:  # whatever failed above, the directory is free for the next session
            unlock_workspace(self.lock_fd)
            self.lock_fd = None


_NO_CONNECT = (
    "a Connect workspace (no .mcp.json found): run in Pearl Connect's workspace, or pass --model litellm:<model>"
)
NEEDS_CONNECT = {"connect": f"a connect model needs {_NO_CONNECT}"}  # the model kinds Connect pays for
MECH_REMOVED = "mech: models are no longer supported: use --model connect:chat@<mech address>"


def make_model(
    spec: str,
    upstream: ConnectClient | None,
    model_budget: float | None = None,
    price_payment=None,
    boot: str | None = None,
):
    """spec: 'connect:chat[@<chain or mech address>]' | 'litellm:<model>' | a model instance. model_budget: a
    connect: model's, in USD (Connect bills it in USD). price_payment: a connect: model's `connect.payment` (base
    units) in USD, for an answer without `usage.cost`. boot: Connect's boot id for a connect: model, as
    `probe_connect` read it before the mint.

    connect: is the chat mech through Connect's OpenAI-compatible endpoint (POST /v1/chat/completions), with the
    model token: Connect's model id is what follows `connect:`."""
    if not isinstance(spec, str):
        return spec
    check_spec(spec)
    kind, _, rest = spec.partition(":")
    if kind in NEEDS_CONNECT and upstream is None:
        raise ValueError(NEEDS_CONNECT[kind])
    if kind == "connect":
        return ConnectModel(
            rest, upstream.base_url, upstream.token, model_budget, price_payment, upstream.expires_at, boot
        )
    return LitellmModel.from_spec(rest)  # litellm:<model>[?tools=1&provider=<provider>&reasoning_effort=<level>]


def check_spec(spec) -> None:
    """Refuse a model spec that can't run: an unknown kind, a bad litellm option, a
    connect: model other than the chat mech's or with options, or litellm not installed for a litellm: model.
    build() runs it before anything is minted (Connect can't revoke a token). A connect: model needs no extra."""
    if not isinstance(spec, str):
        return
    kind, _, rest = spec.partition(":")
    if kind == "connect":
        if rest.partition("@")[0] != "chat" or "?" in rest or rest.endswith("@"):
            raise ValueError(f"a connect model is connect:chat or connect:chat@<chain or mech address>, not {spec!r}")
        return
    if kind == "mech":
        raise ValueError(MECH_REMOVED)
    if kind != "litellm":
        raise ValueError(f"unknown model spec {spec!r}")
    LitellmModel.from_spec(rest)  # its options
    import_litellm()  # the extra


def build(
    root: Path,
    model,
    approval: str = "ask",
    approver=None,
    sandbox: str = "auto",
    caps: SessionCaps | None = None,
    timeout: int = 120,
    config: AgentConfig | None = None,
    resume: str | None = None,
    model_budget: float | None = 0.05,
    sessions_dir: Path | None = None,
    native_prices: dict | None = None,
    trusted_skills: set[str] | None = None,
    agent_subdir: str = "ocb-agent",
    shell_env: dict | None = None,
    allow_brief_edits: bool = False,
    token_ttl: int = SESSION_TOKEN_TTL_S,
    launch_session_id: str | None = None,
    log_dir: Path | None = None,
) -> Runtime:
    """model_budget: USD that a connect: model's calls may consume this session (default $0.05). allow_brief_edits:
    in a plain directory, let the agent write AGENTS.md and CLAUDE.md (read-only by default; a Connect workspace's
    brief is always read-only). launch_session_id: the launcher's session id (--session-id), recorded in the session
    log and ocb.log and sent with each mech_request. log_dir: where ocb.log, the timing log, goes (--log-dir)."""
    if model_budget is not None and math.isinf(model_budget):  # no budget: nothing to convert or count against
        model_budget = None
    ws = Workspace.open(
        Path(root), agent_subdir=agent_subdir, trusted_skills=trusted_skills, allow_brief_edits=allow_brief_edits
    )  # skills beyond these are unverified
    caps = (caps or SessionCaps()).for_mode(approval)  # on by default in 'auto' only; never in 'deny'
    policy = Policy(mode=approval, caps=caps, approver=approver, native_prices=native_prices or {})
    kind = model.split(":")[0] if isinstance(model, str) else ""
    check_spec(model)  # a model that can't run stops the start before anything is minted
    if kind in NEEDS_CONNECT and not ws.connect:
        raise ValueError(NEEDS_CONNECT[kind])
    # refuse a sandbox that can't run before anything starts: no broker thread, no .mcp.json shim to a dead port. The
    # wrapper itself is built below, once the paths it covers (the shim among them) exist.
    kind_of_sandbox = resolve_sandbox(sandbox)
    c = policy.caps
    if ws.connect and c.active() and c.value_capped() and c.allow_sign_message:
        raise ValueError(
            "--allow-sign-message needs a session without value caps (Connect refuses raw digests to a value-capped "
            "token, since a digest can authorize any transaction): pass --no-caps with it, or drop it"
        )
    if kind_of_sandbox == BWRAP and not ws.connect and (links := [p.name for p in ws.deny_write if p.is_symlink()]):
        # a mount can cover a file, not a link: the agent could remove the link and write a brief of its own
        raise RuntimeError(
            f"{', '.join(links)} in {ws.root} is a symlink, which bubblewrap can't keep read-only: replace it with "
            "a copy, or pass --allow-brief-edits to let the agent edit the brief"
        )
    # the session file holds the spend ledger and the history --resume replays: the harness's alone, kept outside
    # the agent's directory and denied to the sandbox (read and write; every workspace's sessions, not just this one's)
    sdir = Path(sessions_dir) if sessions_dir else default_sessions_dir(ws.root)
    sdir.mkdir(parents=True, exist_ok=True)
    all_sessions = STATE_DIR / "sessions"
    all_sessions.mkdir(parents=True, exist_ok=True)
    agent_dir, real_sdir = _folded(ws.agent_dir), _folded(sdir)
    if agent_dir.is_relative_to(real_sdir) or real_sdir.is_relative_to(agent_dir):
        raise ValueError(f"the sessions dir {sdir} must be outside the agent's working directory {ws.agent_dir}")
    # the timing log too: the harness writes it, so it isn't where the agent could plant what it writes into
    if log_dir is not None and _folded(Path(log_dir)).is_relative_to(agent_dir):
        raise ValueError(f"the log dir {log_dir} must be outside the agent's working directory {ws.agent_dir}")
    path, saved = None, {}
    if resume:
        path = (
            sdir / f"{resume}.jsonl"
            if resume != "last"
            else max(sdir.glob("*.jsonl"), default=None, key=lambda p: p.stat().st_mtime)
        )
        if path is None or not path.exists():
            what = "no saved session to resume" if resume == "last" else f"no session {resume!r}"
            raise SessionNotFound(f"{what} for {ws.root}", sdir)
        try:  # a session file that can't be replayed stops the start before anything is minted
            _, saved = Session(path).replay()
        except (ValueError, KeyError, TypeError) as e:
            raise ValueError(f"the session file {path} can't be replayed ({type(e).__name__}: {e})") from None
    broker = upstream = shell = tokens = expires_at = boot = None
    chains: dict = {}
    # one session per agent directory, checked before anything is minted or written (released below on a failure)
    lock_fd = lock_workspace(ws)
    try:
        env = ws.install_bin() | (shell_env or {})  # shell_env: e.g. a benchmark's per-trial web proxy
        # the agent's own Python for Connect's skill bootstrap (not an old system python3), unless already chosen
        env.setdefault("CONNECT_PYTHON", os.environ.get("CONNECT_PYTHON") or sys.executable)
        # the payload ids this session's preflights print, and the calls they checked: `pearl` sends no other
        env[PAYLOADS_ENV] = str(Path(env["XDG_CACHE_HOME"]) / "pearl-payloads" / uuid.uuid4().hex)
        if ws.connect:
            url, root = ws.upstream_mcp()
            setup = ConnectClient(url, root)
            asking = ConnectClient(url, root, timeout=TERMS_TIMEOUT_S)  # for a prompt, which waits for the answer
            why, warn = "", Warnings()
            try:  # the chain that calls omitting `chain` act on, and the chains the default native cap covers
                chains = setup.rest("GET", "/wallet").get("chains") or {}
                policy.default_chain = next((c for c, e in chains.items() if e.get("actionable")), None)
            except Exception as e:  # noqa: BLE001 - best effort; without a default chain, value calls need `chain`
                chains, policy.default_chain = {}, None
                warn(
                    "Connect's GET /wallet: its token table and unlisted tokens' decimals are missing this session",
                    f"{type(e).__name__}: {e}",
                )
                why = f" (Connect's GET /wallet failed: {type(e).__name__}: {e})"  # for the errors that need it
            policy.caps = policy.caps.resolved(chains, policy.native_prices)
            policy.mech_asset_lookup = mech_asset_lookup(setup, chains, policy.native_prices, warn)
            policy.token_name, policy.mech_terms = TokenNames(chains, warn=warn), mech_terms(asking, warn, chains)
            policy.lookup_failed = warn
            if model == "connect:chat":  # no address: the safe chain's chat mech
                if policy.default_chain not in CHAT_MECHS:
                    raise ValueError(
                        f"no chat mech on {policy.default_chain}; pass --model connect:chat@<address>{why}"
                    )
                model = f"connect:chat@{CHAT_MECHS[policy.default_chain]}"
            # a resumed model spend in another unit stops the start before the mint
            check_spend_unit(saved, spend_unit(kind))
            if (tools := tool_list(setup)) is not None:
                policy.read_only, policy.arguments = tools
            if kind == "connect":  # Connect's boot id, and a Connect without the chat endpoint stops the start here
                try:
                    boot = probe_connect(setup.base_url, root)
                except ModelError as e:
                    raise ValueError(str(e)) from None
            # caps on: the session's tokens, minted from the root token, which is dropped here. Every check that can
            # stop the start runs before the mint (fail closed: a Connect that can't mint one stops the start before
            # the broker or the shim exist; Connect can't revoke a token). Caps off: the root token.
            tokens = session_tokens(setup, policy.caps, model_token=kind in NEEDS_CONNECT, ttl=token_ttl)
            policy.token_capped = tokens is not None
            agent_token, model_token = tokens or (root, root)
            expires_at = tokens.expires_at if tokens else None  # past it, calls are refused here, not sent
            for client in (setup, asking):  # the lookups above keep these clients
                client.token, client.expires_at = agent_token, expires_at
            del root
    except BaseException:
        unlock_workspace(lock_fd)
        raise
    minted_at = time.time()
    try:  # what can still fail after the mint (binding the broker, writing the shim) stops cleanly and says so
        if ws.connect:
            # the broker gets its own upstream session; the model's client is separate so a long
            # model call never blocks the agent's own `pearl` calls
            upstream = ConnectClient(url, model_token or agent_token, expires_at=expires_at)
            broker = Broker(ConnectClient(url, agent_token, expires_at=expires_at), policy).start()
            ws.install_shim(broker.shim_mcp_json())
        # the shell may write its own directory only, not the workspace root that holds the brief and the skills (nor
        # rename it or add files to it, even when the root sits under a temp dir)
        # ~/.operate is denied as a whole (other services' keys and configs); the workspace inside it is read again
        wrapper, sandbox_desc = wrapper_for(
            ws.agent_dir,
            deny_read=[*ws.deny_read, sdir, all_sessions, lock_path(ws.agent_dir).parent],
            deny_write=ws.deny_write,
            protect=[ws.root] if ws.connect else [],
            mode=sandbox,
            allow_read=[ws.root],
        )
        shell = PersistentShell(str(ws.agent_dir), env=env, wrapper=wrapper, timeout=timeout)
        if broker is not None:
            shell.held, shell.max_hold = broker.held, CALL_DEADLINE_S  # the broker's holds don't count
            shell.on_start = broker.command_started
            shell.on_kill = broker.command_killed  # its calls not yet sent are refused; those it sent are named
        system = build_system_prompt(
            ws, sandbox_desc, timeout, unattended=bool(config and config.unattended), chains=chains
        )
        # a connect: model bills in USD; a payment Connect doesn't bill is priced through the mech's payment asset
        m = make_model(model, upstream, model_budget, connect_pricer(policy), boot)
        ledger = SpendLedger(m)
        if path is not None:
            agent = Agent.resume(Session(path), m, shell, system, config, ledger=ledger)
        else:
            agent = Agent(
                model=m,
                shell=shell,
                system_prompt=system,
                session=Session.new(sdir),
                config=config or AgentConfig(),
                ledger=ledger,
            )
    except BaseException:
        if shell is not None:
            shell.close()
        if broker is not None:
            broker.stop()
            ws.remove_shim()
        unlock_workspace(lock_fd)
        if tokens is not None:
            until = datetime.fromtimestamp(minted_at + token_ttl, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            print(
                f"ocb-agent: the start failed after the session tokens were minted; they stay live until {until} "
                "(Connect can't revoke a token)",
                file=sys.stderr,
            )
        raise
    policy.on_decision = agent.log_approval  # every decision on a call, in the session log
    agent.turn = policy.turn
    if launch_session_id is not None or log_dir is not None:
        agent.launch_session_id = launch_session_id
        if broker is not None:
            broker.session_id = launch_session_id
        agent.timing_log = timing_log(log_dir, launch_session_id)
        agent.log_launch(log_dir=None if log_dir is None else str(log_dir), version=__version__, resumed=bool(resume))
    return Runtime(
        agent=agent,
        workspace=ws,
        shell=shell,
        broker=broker,
        policy=policy,
        sandbox_desc=sandbox_desc,
        lock_fd=lock_fd,
    )


def _folded(path: Path) -> PurePath:
    """The resolved path for comparing folders, case-folded where the usual filesystem ignores case (Windows,
    macOS), so another spelling of the agent's directory still counts as it."""
    s = os.path.normcase(str(path.resolve()))  # lowercases on Windows
    return PurePath(s.casefold() if sys.platform == "darwin" else s)


def timing_log(log_dir: Path | None, session_id: str | None) -> TimingLog | None:
    """ocb.log in log_dir (created if missing), or None: no --log-dir, or a folder that can't be made or written,
    which is said once on stderr; the session goes on without the log."""
    if log_dir is None:
        return None
    path = Path(log_dir) / "ocb.log"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        append_nofollow(path, "")  # an ocb.log that is a symlink, or not a regular file with one link, is refused
    except OSError as e:
        print(f"ocb-agent: warning: no timing log: {path} can't be written ({e})", file=sys.stderr)
        return None
    return TimingLog(path, session_id)


def session_started(sid: str) -> str:
    """'20261116-101500-ab12cd' (Session.new's ids) -> '2026-11-16 10:15'; '?' for an id of another shape."""
    if len(sid) < 15 or not (sid[:8] + sid[9:15]).isdigit():
        return "?"
    return f"{sid[0:4]}-{sid[4:6]}-{sid[6:8]} {sid[9:11]}:{sid[11:13]}"


def list_sessions(root: Path, sessions_dir: Path | None = None) -> list[dict]:
    """A workspace's saved sessions, newest first: id, start time, turns, model calls, spend in USD."""
    sdir = Path(sessions_dir) if sessions_dir else default_sessions_dir(Path(root))
    out = []
    for p in sorted(sdir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            messages, state = Session(p).replay()
        except (OSError, ValueError, KeyError):
            continue  # unreadable: not resumable either
        sid = p.stem
        started = session_started(sid)
        usd = sum(float(state.get(k) or 0) for k in ("cost", "model_usd"))
        out.append(
            {
                "id": sid,
                "started": started,
                "turns": int(state.get("n_turns") or count_turns(messages)),
                "model_calls": int(state.get("n_calls") or 0),
                "usd": usd,
                "last_request": state.get("last_request") or "",
            }
        )
    return out


class SpendLedger:
    """The model's spend, saved in the session's JSONL so `--resume` continues it."""

    MODEL = ("spent",)

    CARRIED = ("model_spent", "model_unit", "model_usd")  # kept through a model that counts no spend of its own

    def __init__(self, model):
        self.model = model
        self.carried: dict = {}

    def snapshot(self) -> dict:
        if not hasattr(self.model, "spent"):  # a litellm: model: an earlier model's spend, kept for a later resume
            return dict(self.carried)
        out = {f"model_{k}": getattr(self.model, k) for k in self.MODEL}
        # its unit (Connect bills in USD), so --resume never reads a spend in another unit as USD
        out["model_unit"], out["model_usd"] = USD, self.model.spent
        return out

    def restore(self, state: dict) -> None:
        if not hasattr(self.model, "spent"):
            self.carried = {k: state[k] for k in self.CARRIED if k in state}
        for k in self.MODEL:
            if f"model_{k}" in state and hasattr(self.model, k):
                setattr(self.model, k, state[f"model_{k}"])


def connect_pricer(policy: Policy):
    """A connect: model's `connect.payment` (base units) -> USD, on the chain and mech Connect's answer names,
    through the mech's payment asset (Connect's `mech_tools`); None where it isn't known."""

    def price(units: int, chain: str, mech: str) -> float | None:
        lookup = getattr(policy, "mech_asset_lookup", None)
        asset = lookup(chain, mech) if lookup else None
        return None if asset is None or asset[1] is None else units / 10 ** asset[0] * asset[1]

    return price


# what a connect: model's saved `model_spent` counts; and an older session's spend saved without a unit
USD, BASE_UNITS = "USD", "base units"


def spend_unit(kind: str) -> str | None:
    """The unit a model kind's spend counts: USD for connect:; None for a kind that counts no spend of its own."""
    return USD if kind == "connect" else None


def tool_list(setup: ConnectClient, sleep=time.sleep) -> tuple[set, dict[str, frozenset[str]]] | None:
    """(the tools Connect flags read-only, each tool's arguments), from its live list. Tried twice; None if it still
    fails: no tool then counts as read-only (fail closed: every call needs approval, or is refused without a user), and
    stderr says why."""
    for attempt in range(2):
        try:
            tools = setup.list_tools()
            return read_only_from(tools), arguments_from(tools)
        except Exception as e:  # noqa: BLE001 - any failure: fail closed, and say so
            if attempt:
                print(
                    f"ocb-agent: warning: Connect's tool list failed ({type(e).__name__}: {e}), so no tool counts as "
                    "read-only this session: every call needs approval (refused under --approval auto or deny)",
                    file=sys.stderr,
                )
            else:
                sleep(1.0)
    return None


def check_spend_unit(state: dict, unit: str | None) -> None:
    """Refuse to resume a session whose saved model spend is in another unit than this model counts (a spend saved
    without a unit counts as base units). Nothing spent, or a model that counts no spend, is never refused."""
    if unit is None or not state.get("model_spent"):
        return
    saved = state.get("model_unit") or BASE_UNITS
    if saved != unit:
        raise ValueError(
            f"the session's model spend is in {saved}, and this model counts {unit}: start a new session, or resume "
            "it with --model litellm:<model> (which carries the spend), or with olas-ocb-agent 0.1.3"
        )


def _mech_name(mech: str) -> str:
    return mech if is_address(mech) else "a mech"  # any other text isn't repeated in a warning


def mech_terms(upstream: ConnectClient, warn: Callable = lambda what, why: None, connect_chains: Iterable[str] = ()):
    """(chain, mech) -> its MechTerms from Connect's `mech_tools`, None when unreadable; only complete ones are kept."""
    cache: dict = {}
    known = {*OLAS_EVM_CHAINS, *(c.lower() for c in connect_chains)}

    def lookup(chain: str, mech: str) -> MechTerms | None:
        key = (chain, mech.lower())
        if key in cache:
            return cache[key]
        where = chain if chain in known else "an unknown chain"  # any other name is only the agent's text
        what = f"the terms of {_mech_name(mech)} on {where}, from Connect"
        try:
            info = upstream.call_tool("mech_tools", {"chain": chain, "priority_mech": mech})
        except (ConnectError, *READ_ERRORS) as e:
            warn(what, e)
            return None
        if not isinstance(info, dict):
            warn(what, "its answer isn't an object")
            return None
        token, default = info.get("payment_token"), info.get("default_max_payment")
        complete = True
        if not (token in (None, NATIVE) or is_address(token)):
            warn(what, "its answer has no valid payment_token")
            token, complete = None, False
        if not (isinstance(default, int) and not isinstance(default, bool) and default >= 0):
            warn(what, "its answer has no valid default_max_payment")
            default, complete = None, False
        terms = MechTerms(token, default)
        if complete:
            cache[key] = terms
        return terms

    return lookup


def mech_asset_lookup(upstream: ConnectClient, chains: dict, prices: dict, warn: Callable = lambda what, why: None):
    """(chain, mech) -> (decimals, USD price or None, symbol) of what it is paid in; None when it can't be read."""
    cache: dict = {}

    tokens, terms = token_lookup(chains, warn), mech_terms(upstream, warn, chains)

    def resolve(chain, mech):
        if (found := terms(chain, mech)) is None:
            return None
        token = found.payment_token
        if token is None:
            warn(f"what {_mech_name(mech)} on {chain} is paid in", "Connect names no valid token")
            return None
        price_of = f"the USD price of what a mech on {chain} is paid in"
        if token == NATIVE:
            if (usd := native_usd(chain, prices)) is None:
                warn(price_of, f"it is the native coin: give its price with --native-usd {chain}=<price>")
            return 18, usd, native_symbol(chain)
        if (t := tokens(chain, token)) is None:
            return None
        decimals, symbol, usd = t
        if usd is None:
            warn(price_of, f"{token} isn't a stablecoin OCB knows")
        return decimals, usd, symbol

    def lookup(chain: str | None, mech: str):
        key = (chain, mech.lower())
        if key not in cache and (found := resolve(chain, mech)) is not None:
            cache[key] = found
        return cache.get(key)

    return lookup


def token_lookup(chains: dict, warn: Callable = lambda what, why: None):
    """(chain, token) -> (decimals, symbol, USD price or None) of an ERC-20, read on-chain through the chain's RPC
    from Connect's /wallet; stablecoins (by symbol) count at $1. Cached once read; until then None, and a warning."""
    cache: dict = {}

    def resolve(chain, token):
        what = f"the decimals and symbol of {token}, a mech's payment token on {chain}"
        rpc = (chains.get(chain) or {}).get("rpc")
        if not rpc:
            warn(what, "Connect names no RPC for that chain")
            return None
        try:
            decimals = read_decimals(rpc, token, PRICING_TIMEOUT_S)
            symbol = _decode_symbol(eth_call(rpc, token, "0x95d89b41", PRICING_TIMEOUT_S))  # symbol()
        except READ_ERRORS as e:
            warn(what, e)
            return None
        return decimals, symbol, (1.0 if symbol.upper() in STABLE_SYMBOLS else None)

    def lookup(chain: str | None, token: str):
        key = (chain, str(token).lower())
        if key not in cache and (found := resolve(chain, token)) is not None:  # a failure is tried again next time
            cache[key] = found
        return cache.get(key)

    return lookup


def _decode_symbol(hexdata: str) -> str:
    """An ABI-encoded string, or a bytes32 symbol (older tokens)."""
    raw = bytes.fromhex(hexdata[2:])
    if len(raw) >= 96:
        n = int.from_bytes(raw[32:64], "big")
        return raw[64 : 64 + n].decode(errors="replace")
    return raw.rstrip(b"\x00").decode(errors="replace")
