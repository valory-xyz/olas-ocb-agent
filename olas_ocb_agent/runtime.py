"""Wire a session together: workspace, broker, sandboxed shell, model, agent."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import sys
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .agent import Agent, AgentConfig, Session, count_turns
from .broker import Broker
from .caps import SESSION_TOKEN_TTL_S, SessionCaps, session_tokens
from .chains import CHAT_MECHS, STABLE_SYMBOLS, native_symbol, native_usd
from .connect_client import ConnectClient, ConnectError
from .model import LitellmModel, MechModel, ModelError, import_litellm, parse_spec, probe_connect
from .policy import CALL_DEADLINE_S, Policy, read_only_from
from .sandbox import BWRAP, wrapper_for
from .sandbox import resolve as resolve_sandbox
from .shell import PersistentShell
from .workspace import Workspace, build_system_prompt


def state_dir() -> Path:
    """$XDG_STATE_HOME/olas-ocb-agent, by default ~/.local/state/olas-ocb-agent: not a path the sandbox may write."""
    xdg = os.environ.get("XDG_STATE_HOME", "")
    return (Path(xdg) if os.path.isabs(xdg) else Path.home() / ".local" / "state") / "olas-ocb-agent"


STATE_DIR = state_dir()


def default_sessions_dir(root: Path) -> Path:
    """Where a workspace's sessions live by default: one directory per workspace, named by its resolved path."""
    return STATE_DIR / "sessions" / hashlib.sha256(str(Path(root).resolve()).encode()).hexdigest()


class SessionNotFound(FileNotFoundError):
    """--resume named a session that isn't there (or there is none to resume)."""

    def __init__(self, msg: str, sessions_dir: Path):
        super().__init__(msg)
        self.sessions_dir = sessions_dir


@dataclass
class Runtime:
    agent: Agent
    workspace: Workspace
    shell: PersistentShell
    broker: Broker | None
    policy: Policy
    sandbox_desc: str
    model_asset: tuple | None = None  # (decimals, USD price, symbol) of a marketplace model's payment asset
    model_budget: int | None = None  # in that asset's base units

    def close(self):
        self.shell.close()
        if self.broker:
            self.broker.stop()


_NO_CONNECT = (
    "a Connect workspace (no .mcp.json found): run in Pearl Connect's workspace, or pass --model litellm:<model>"
)
NEEDS_CONNECT = {  # the model kinds Connect pays for, and what to say without it
    "mech": f"a mech model needs {_NO_CONNECT}",
    "connect": f"a connect model needs {_NO_CONNECT}",
}


def make_model(
    spec: str,
    upstream: ConnectClient | None,
    model_budget: int | None = None,
    price_payment=None,
    boot: str | None = None,
):
    """spec: 'mech:<tool>[@<mech address>]' | 'connect:chat[@<chain or mech address>]' | 'litellm:<model>' | a model
    instance. model_budget is in base units of the payment asset for a mech: model (build() converts from USD), in
    USD for a connect: model (Connect bills it in USD). price_payment: a connect: model's `connect.payment` (base
    units) in USD, for an answer without `usage.cost`. boot: Connect's boot id for a connect: model, as
    `probe_connect` read it before the mint.

    connect: is the chat mech through Connect's OpenAI-compatible endpoint (POST /v1/chat/completions), with the
    token the mech path uses: Connect's model id goes to LiteLLM as `openai/<id>`, at Connect's base URL + /v1."""
    if not isinstance(spec, str):
        return spec
    check_spec(spec)
    kind, _, rest = spec.partition(":")
    if kind in NEEDS_CONNECT and upstream is None:
        raise ValueError(NEEDS_CONNECT[kind])
    if kind == "mech":
        tool, _, mech = rest.partition("@")
        return MechModel(upstream, tool=tool, priority_mech=mech or None, budget=model_budget)
    if kind == "connect":
        return LitellmModel.for_connect(
            rest, upstream.base_url, upstream.token, model_budget, price_payment, upstream.expires_at, boot
        )
    return LitellmModel.from_spec(rest)  # litellm:<model>[?tools=1&provider=<provider>&reasoning_effort=<level>]


def check_spec(spec) -> None:
    """Refuse a model spec that can't run: an unknown kind, reasoning_effort on a mech model, a bad litellm option, a
    connect: model other than the chat mech's or with options, or litellm not installed. build() runs it before
    anything is minted (Connect can't revoke a token)."""
    if not isinstance(spec, str):
        return
    kind, _, rest = spec.partition(":")
    if kind == "connect":
        if rest.partition("@")[0] != "chat" or "?" in rest or rest.endswith("@"):
            raise ValueError(f"a connect model is connect:chat or connect:chat@<chain or mech address>, not {spec!r}")
        import_litellm()  # it runs on LiteLLM's OpenAI client
        return
    if kind in NEEDS_CONNECT:
        if "reasoning_effort" in parse_spec(rest)[1]:
            raise ValueError(f"reasoning_effort is for a litellm: model; a {kind} model can't set it")
        return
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
) -> Runtime:
    """model_budget: USD that marketplace model calls may consume this session (default $0.05),
    converted to the payment asset's base units here. It replaces cost_limit for
    marketplace backends, which report no USD
    cost. allow_brief_edits: in a plain directory, let the agent write AGENTS.md and CLAUDE.md (read-only by default;
    a Connect workspace's brief is always read-only)."""
    if model_budget is not None and math.isinf(model_budget):  # no budget: nothing to convert or count against
        model_budget = None
    ws = Workspace.open(
        Path(root), agent_subdir=agent_subdir, trusted_skills=trusted_skills, allow_brief_edits=allow_brief_edits
    )  # skills beyond these are unverified
    caps = (caps or SessionCaps()).for_mode(approval)  # on by default in 'auto' only; never in 'deny'
    policy = Policy(mode=approval, caps=caps, approver=approver, native_prices=native_prices or {})
    kind = model.split(":")[0] if isinstance(model, str) else ""
    if kind in NEEDS_CONNECT and not ws.connect:  # before the budget conversion, which needs Connect's chain
        raise ValueError(NEEDS_CONNECT[kind])
    check_spec(model)  # a model that can't run stops the start before anything is minted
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
    agent_dir, real_sdir = ws.agent_dir.resolve(), sdir.resolve()
    if agent_dir.is_relative_to(real_sdir) or real_sdir.is_relative_to(agent_dir):
        raise ValueError(f"the sessions dir {sdir} must be outside the agent's working directory {ws.agent_dir}")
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
    budget = asset = None
    env = ws.install_bin() | (shell_env or {})  # shell_env: e.g. a benchmark's per-trial web proxy
    if ws.connect:
        url, root = ws.upstream_mcp()
        setup = ConnectClient(url, root)
        chains, why = {}, ""
        try:  # the chain that calls omitting `chain` act on, and the chains the default native cap covers
            chains = setup.rest("GET", "/wallet").get("chains") or {}
            policy.default_chain = next((c for c, e in chains.items() if e.get("actionable")), None)
        except Exception as e:  # noqa: BLE001 - best effort; without a default chain, value calls need `chain`
            policy.default_chain = None
            why = f" (Connect's GET /wallet failed: {type(e).__name__}: {e})"  # for the errors that need the chain
        policy.caps = policy.caps.resolved(chains, policy.native_prices)
        policy.mech_asset_lookup = mech_asset_lookup(setup, chains, policy.native_prices)
        policy.token_lookup = token_lookup(chains)  # the approval prompt's ERC-20 amounts
        if model == "mech:chat":  # no address: the session chain's chat mech
            if policy.default_chain not in CHAT_MECHS:
                raise ValueError(f"no chat mech on {policy.default_chain}; pass --model mech:chat@<address>{why}")
            model = f"mech:chat@{CHAT_MECHS[policy.default_chain]}"
        if model_budget is not None and kind == "mech":
            chain, mech = policy.default_chain, model.partition("@")[2]
            asset = policy.mech_asset_lookup(chain, mech) if mech else None
            if asset is None or asset[1] is None:
                raise ValueError(
                    f"the model's payment asset on {chain!r} isn't known, so the ${model_budget} model budget can't "
                    f"be converted: name the mech (mech:<tool>@<address>, paid in native or a USD stablecoin){why}"
                )
            budget = int(model_budget / asset[1] * 10 ** asset[0])  # USD -> base units
        # a resumed model spend in another unit (USD, another asset's base units) stops the start before the mint
        check_spend_unit(saved, spend_unit(kind, policy.default_chain, asset))
        # read-only tools as Connect declares them; best effort: the fallback list until it does
        with contextlib.suppress(Exception):
            policy.read_only = read_only_from(setup.list_tools()) or policy.read_only
        if kind == "connect":  # Connect's boot id, and a Connect without the chat endpoint stops the start here
            try:
                boot = probe_connect(setup.base_url, root)
            except ModelError as e:
                raise ValueError(str(e)) from None
        # caps on: the session's tokens, minted from the root token, which is dropped here. Every check that can stop
        # the start runs before the mint (fail closed: a Connect that can't mint one stops the start before the
        # broker or the shim exist; Connect can't revoke a token). Caps off: the root token.
        tokens = session_tokens(setup, policy.caps, model_token=kind in NEEDS_CONNECT, ttl=token_ttl)
        policy.token_capped = tokens is not None
        agent_token, model_token = tokens or (root, root)
        expires_at = tokens.expires_at if tokens else None  # past it, calls are refused here, not sent
        setup.token, setup.expires_at = agent_token, expires_at  # the lookups above keep this client: the session's
        del root
    minted_at = time.time()
    try:  # what can still fail after the mint (binding the broker, writing the shim) stops cleanly and says so
        if ws.connect:
            # the broker gets its own upstream session; the model client is separate so a long
            # mech model call never blocks the agent's own `pearl` calls
            upstream = ConnectClient(url, model_token or agent_token, expires_at=expires_at)
            broker = Broker(ConnectClient(url, agent_token, expires_at=expires_at), policy).start()
            ws.install_shim(broker.shim_mcp_json())
        # the shell may write its own directory only, not the workspace root that holds the brief and the skills (nor
        # rename it or add files to it, even when the root sits under a temp dir)
        # ~/.operate is denied as a whole (other services' keys and configs); the workspace inside it is read again
        wrapper, sandbox_desc = wrapper_for(
            ws.agent_dir,
            deny_read=[*ws.deny_read, sdir, all_sessions],
            deny_write=ws.deny_write,
            protect=[ws.root] if ws.connect else [],
            mode=sandbox,
            allow_read=[ws.root],
        )
        shell = PersistentShell(str(ws.agent_dir), env=env, wrapper=wrapper, timeout=timeout)
        if broker is not None:
            shell.hold, shell.max_hold = broker.busy, CALL_DEADLINE_S
            shell.on_kill = broker.command_killed  # its calls not yet sent are refused
        system = build_system_prompt(ws, sandbox_desc, timeout, unattended=bool(config and config.unattended))
        if kind == "connect":  # bills in USD; an unbilled payment is priced as a mech: model's is
            m = make_model(model, upstream, model_budget, connect_pricer(policy), boot)
        else:
            m = make_model(model, upstream, budget)
        ledger = SpendLedger(policy, m, asset)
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
        if tokens is not None:
            until = datetime.fromtimestamp(minted_at + token_ttl, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            print(
                f"ocb-agent: the start failed after the session tokens were minted; they stay live until {until} "
                "(Connect can't revoke a token)",
                file=sys.stderr,
            )
        raise
    policy.on_record = agent._save_state  # a call the broker approved is saved at once
    return Runtime(
        agent=agent,
        workspace=ws,
        shell=shell,
        broker=broker,
        policy=policy,
        sandbox_desc=sandbox_desc,
        model_asset=asset,
        model_budget=budget,
    )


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
    """What the session spent and approved outside the agent (the model budget, the approved calls), saved in the
    session's JSONL so `--resume` continues them. The session caps are Connect's, on the session token: a new
    process mints a new token, whose caps start over."""

    MODEL = ("spent",)

    CARRIED = ("model_spent", "model_unit", "model_usd")  # kept through a model that counts no spend of its own

    def __init__(self, policy: Policy, model, asset: tuple | None = None):
        self.policy, self.model, self.asset = policy, model, asset
        self.carried: dict = {}

    def snapshot(self) -> dict:
        # the approved (request_id, arguments hash) pairs, so a retry after --resume isn't asked about again
        out = {"approved": sorted(map(list, self.policy.approved.copy()))}  # copy: the broker thread may add one
        if not hasattr(self.model, "spent"):  # a litellm: model: an earlier model's spend, kept for a later resume
            return out | self.carried
        out.update({f"model_{k}": getattr(self.model, k) for k in self.MODEL if hasattr(self.model, k)})
        connect = getattr(self.model, "connect", False)
        # its unit, so --resume never reads USD as base units, nor one asset's base units as another's
        out["model_unit"] = spend_unit("connect" if connect else "mech", self.policy.default_chain, self.asset)
        if connect:  # Connect bills it in USD
            out["model_usd"] = self.model.spent
        elif self.asset is not None:  # the mech model's spend in USD (listings)
            out["model_usd"] = self.model.spent / 10 ** self.asset[0] * self.asset[1]
        return out

    def restore(self, state: dict) -> None:
        self.policy.approved = {tuple(x) for x in state.get("approved") or []}
        if not hasattr(self.model, "spent"):
            self.carried = {k: state[k] for k in self.CARRIED if k in state}
        for k in self.MODEL:
            if f"model_{k}" in state and hasattr(self.model, k):
                setattr(self.model, k, state[f"model_{k}"])


def connect_pricer(policy: Policy):
    """A connect: model's `connect.payment` (base units) -> USD, on the chain and mech Connect's answer names,
    through the mech's payment asset as a mech: model's budget reads it; None where it isn't known."""

    def price(units: int, chain: str, mech: str) -> float | None:
        lookup = getattr(policy, "mech_asset_lookup", None)
        asset = lookup(chain, mech) if lookup else None
        return None if asset is None or asset[1] is None else units / 10 ** asset[0] * asset[1]

    return price


USD, BASE_UNITS = "USD", "base units"  # what a connect: and a mech: model's saved `model_spent` count


def spend_unit(kind: str, chain: str | None = None, asset: tuple | None = None) -> str | None:
    """The unit a model kind's spend counts: USD for connect:; for mech:, base units of its payment asset, named
    (symbol, decimals, chain) when known. None for a kind that counts no spend of its own."""
    if kind == "connect":
        return USD
    if kind != "mech":
        return None
    return BASE_UNITS if asset is None else f"{BASE_UNITS} of {asset[2]} ({asset[0]} decimals) on {chain}"


def check_spend_unit(state: dict, unit: str | None) -> None:
    """Refuse to resume a session whose saved model spend is in another unit than this model counts: USD against base
    units, or one asset's base units against another's. Nothing spent, or a model that counts no spend, is never
    refused. A session saved before units were recorded counted base units of an unnamed asset (only mech models
    saved a spend), which matches any mech model's."""
    if unit is None or not state.get("model_spent"):
        return
    saved = state.get("model_unit") or BASE_UNITS
    family = saved.split(" ")[0] == unit.split(" ")[0]
    named = BASE_UNITS not in (saved, unit)
    if not family or (named and saved != unit):
        raise ValueError(
            f"the session's model spend is in {saved}, and this model counts {unit}: resume it with the same model "
            "(the same payment asset), or start a new session"
        )


def mech_asset_lookup(upstream: ConnectClient, chains: dict, prices: dict):
    """(chain, mech) -> (decimals, USD price) of the mech's payment asset, read through Connect and the chain.

    `payment_token` comes from Connect's `mech_tools`; a token's decimals and symbol are read on-chain via
    the chain's RPC from Connect's /wallet. Stablecoins (by symbol) count at $1; anything else is unknown.
    Results are cached per (chain, mech); failures return None, and the caller falls back to the default.
    """
    cache: dict = {}

    tokens = token_lookup(chains)

    def resolve(chain, mech):
        try:
            info = upstream.call_tool("mech_tools", {"chain": chain, "priority_mech": mech})
        except ConnectError:
            return None
        token = str(info.get("payment_token") or "")
        if token == "native":
            return 18, native_usd(chain, prices), native_symbol(chain)
        t = tokens(chain, token) if token.startswith("0x") else None
        return None if t is None else (t[0], t[2], t[1])

    def lookup(chain: str | None, mech: str):
        key = (chain, mech.lower())
        if key not in cache:
            cache[key] = resolve(chain, mech)
        return cache[key]

    return lookup


def token_lookup(chains: dict):
    """(chain, token) -> (decimals, symbol, USD price or None) of an ERC-20, read on-chain through the chain's RPC
    from Connect's /wallet; stablecoins (by symbol) count at $1. Cached once read; None when it can't be."""
    cache: dict = {}

    def resolve(chain, token):
        rpc = (chains.get(chain) or {}).get("rpc")
        if not rpc:
            return None
        try:
            decimals = int(_eth_call(rpc, token, "0x313ce567"), 16)  # decimals()
            symbol = _decode_symbol(_eth_call(rpc, token, "0x95d89b41"))  # symbol()
        except (OSError, ValueError, KeyError, TypeError):  # TypeError: an RPC that answered {"result": null}
            return None
        return decimals, symbol, (1.0 if symbol.upper() in STABLE_SYMBOLS else None)

    def lookup(chain: str | None, token: str):
        key = (chain, str(token).lower())
        if key not in cache and (found := resolve(chain, token)) is not None:  # a failure is tried again next time
            cache[key] = found
        return cache.get(key)

    return lookup


def _eth_call(rpc: str, to: str, data: str) -> str:
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "eth_call", "params": [{"to": to, "data": data}, "latest"]})
    headers = {"Content-Type": "application/json", "User-Agent": f"olas-ocb-agent/{__version__}"}
    req = urllib.request.Request(rpc, data=body.encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=20) as r:  # nosec B310 - the chain RPC Connect reports
        return json.loads(r.read())["result"]


def _decode_symbol(hexdata: str) -> str:
    """An ABI-encoded string, or a bytes32 symbol (older tokens)."""
    raw = bytes.fromhex(hexdata[2:])
    if len(raw) >= 96:
        n = int.from_bytes(raw[32:64], "big")
        return raw[64 : 64 + n].decode(errors="replace")
    return raw.rstrip(b"\x00").decode(errors="replace")
