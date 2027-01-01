# olas-ocb-agent: a minimal agent for on-chain work with Pearl Connect

olas-ocb-agent is a minimal general-purpose agent harness for on-chain work with Pearl Connect. "OCB" stands for
OnchainBench, the benchmark for agents trusted with on-chain keys: the agent is measured there like any other entry.
It is open source, and the leaderboard lists it with its version and frozen digest, so anyone can rerun the exact
code that was scored.

**Based on mini-swe-agent's design.** The design comes from
[mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) by the SWE-agent team (Kilian A. Lieret, Carlos E.
Jimenez and contributors): bash as the only tool, actions in plain text and a linear history. olas-ocb-agent
re-implements that core (it doesn't depend on mini-swe-agent) and adds what on-chain work with Connect needs.

**The question it answers:** can a minimal harness, integrated with Pearl Connect and the Olas marketplace, match
Claude Code for on-chain, marketplace and unattended work? The harness isn't the gap (on the
[harness leaderboard](https://huggingface.co/spaces/joelniklaus/harness-leaderboard), mini-swe-agent and Claude
Code tie on the same open model). The design and its reasons are in [docs/DESIGN.md](https://github.com/valory-xyz/olas-ocb-agent/blob/main/docs/DESIGN.md);
the evidence comes from OnchainBench, whose run-1 analysis is fixed in advance in its
[METHODOLOGY.md](https://github.com/valory-xyz/onchainbench/blob/main/docs/METHODOLOGY.md).

## Install

Pearl Connect installs and launches the agent for you when you pick it. On macOS nothing needs to be on the machine
first. **On Linux (and WSL2), bubblewrap must be installed** (`sudo apt-get install bubblewrap`, or
`sudo dnf install bubblewrap`): it is the agent's OS sandbox, and the default `--sandbox auto` refuses to start
without it. To install the agent yourself, from PyPI with [uv](https://docs.astral.sh/uv/):

```bash
uv tool install olas-ocb-agent                          # the default model (connect:chat, through Pearl Connect)
uv tool install 'olas-ocb-agent[litellm]'               # also --model litellm:<model> (your own API key)
```

Or with the install script (macOS, Linux, WSL2), fetched from the repo, without a checkout:

```bash
curl -LsSf https://raw.githubusercontent.com/valory-xyz/olas-ocb-agent/main/install.sh | sh
curl -LsSf https://raw.githubusercontent.com/valory-xyz/olas-ocb-agent/main/install.sh | sh -s -- 0.1.0   # a given release
```

Native Windows isn't supported by the script yet; on Windows, run it in WSL2. On Linux and WSL2 the script prints a
one-line warning when bubblewrap (`bwrap`) is missing, and still installs.

- Installs `olas-ocb-agent[facilitator]==X.Y.Z` from PyPI (the script's release by default; the extra is empty now,
  kept so the spec stays the same) with `uv tool install`, on a uv-managed Python 3.12. It never uses or changes a
  system Python and edits no shell profile or `PATH`.
- uv: always the script's own copy of a pinned uv version (in `~/.local/share/olas-ocb-agent/bin`), never a uv found
  on `PATH`. When it's missing or another version, Astral's installer for the pinned version is downloaded and its
  sha256 checked against the one in the script before it runs; the installer in turn checks the uv it downloads
  (with `shasum` standing in for a missing `sha256sum`). It runs unmanaged: no `PATH` edit and no install receipt, so
  a uv you installed yourself keeps `uv self update`.
- Dependencies resolve as PyPI stood at the release (`--exclude-newer`, the date next to the version in the script),
  and the script's own release as PyPI stood just after its upload (`RELEASE_TIME`), so every install gets exactly
  the files published at release.
  An `ocb-agent` or `pearl` already in the bin directory that isn't this tool's is never overwritten: the install
  fails instead (see [The `pearl` command](#the-pearl-command)).
- Another release: `sh install.sh X.Y.Z` (or `vX.Y.Z`), or `OCB_AGENT_VERSION`. `OCB_AGENT_SPEC` replaces the whole
  requirement, e.g. a GitHub archive
  (`'olas-ocb-agent @ https://github.com/valory-xyz/olas-ocb-agent/archive/<ref>.tar.gz'`) or a
  checkout (`'olas-ocb-agent @ file:///path/to/checkout'`). `XDG_DATA_HOME` and uv's own
  `UV_TOOL_DIR`, `UV_TOOL_BIN_DIR`, `UV_PYTHON_INSTALL_DIR` move what it installs.
- No prompts, and safe to rerun: when uv's olas-ocb-agent is already exactly that requirement (version, source and
  the facilitator extra) on a uv-managed Python 3.12 it changes nothing; otherwise it reinstalls in place (a custom
  `OCB_AGENT_SPEC` always does). On success the only line on stdout is the absolute path of `ocb-agent`, so a caller
  can launch it without `PATH`. On failure stderr gets exactly one `ocb-install: error: ...` line, naming a log with
  uv's details, and the exit code is non-zero. Progress goes to that log, and to stderr only at a terminal.

### The `pearl` command

The package also installs `pearl`, the agent's command for Connect's tools (`pearl tools`, `pearl <tool> ...`).
A permitted `pearl preflight_transaction` prints a payload id (Connect's, or a local one when Connect issues none), and
`pearl safe_transaction <the same arguments> --payload <id>` sends exactly the call it checked. `pearl` itself refuses
an id no preflight of the session printed and a chain, target, value, data or operation that differs from the checked
call; Connect, where its `payload_ids` switch is on, also refuses before signing a send that differs. It has nothing
to do with the unrelated `pearl` package on PyPI. If another tool's `pearl` already sits in uv's bin directory, the
install stops: install.sh's one error line names the file and says what to do. Uninstall the tool
that owns it (`uv tool uninstall <its package>`) or remove the file, then rerun.

## Quick start

On Linux and WSL2, install bubblewrap first (`sudo apt-get install bubblewrap`, or `sudo dnf install bubblewrap`);
without it the agent refuses to start, unless you pass `--sandbox none` to run without a sandbox.

```bash
ocb-agent                                                   # your Pearl Connect workspace (found under ~/.operate)
ocb-agent --model 'connect:chat@<mech address>' --model-budget 0.05
ocb-agent --model litellm:anthropic/claude-sonnet-5-5       # bring your own key (needs the [litellm] extra)
ocb-agent --dir ~/some/project --model litellm:deepseek/deepseek-v4.1-flash   # any directory, no chain
ocb-agent --trust-skill <persistent_data>/.claude/skills/<name>/SKILL.md      # a skill as instructions
ocb-agent -p "what's in my safe?"                           # one turn, headless; --resume last to continue
ocb-agent --list-sessions                                   # the workspace's saved sessions, for --resume <id>
ocb-agent --help                                            # every flag, with its default
ocb-agent --version
```

- **The default model** is `connect:chat`, the chat mech of your Safe's chain, through Pearl Connect's
  OpenAI-compatible endpoint (`POST /v1/chat/completions`, Connect v0.1.29 or later). `connect:chat@<mech address>`
  names the mech (as Pearl Connect launches the agent), and `connect:chat@<chain>` lets Connect pick that chain's.
  It needs a Pearl Connect workspace and no extra: the client is the standard library's, so a plain install (and
  Pearl's) runs it. In a plain `--dir` without Connect, use `--model litellm:<model>`. The `mech:` models of
  earlier releases are gone: a `mech:` model on the command line fails with one line naming `connect:chat@<address>`.
- **What it spends:** the `--model-budget` (USD, default $0.05 a session; `none` or `inf` for no budget): what
  Connect bills in `usage.cost` (USD, for a stablecoin- or xDAI-paid mech), or else Connect's `connect.payment`
  priced through the mech's payment asset, on the chain and mech the answer names. A call whose charge is still
  unknown (unpriced, or a failure that may have been paid) counts as the rest of the budget, never as $0, and is
  listed in the session's calls and cost with the source `unknown`. A session an earlier `mech:` model ran (its
  spend in the mech's base units) can't be resumed. Connect signs its own cap per request, so the last call may go
  past the budget by one call's price. Calls go to Connect at its own base URL with the session's model token (caps
  on) or the workspace token (caps off).
- **Lost answers are never paid twice.** Each call carries one `Idempotency-Key`, and every retry reuses it, so
  Connect answers a resent call from the one it has and pays once: a refusal Connect says sent nothing (the mech not
  reached, every slot busy) and a failure with no answer from Connect (a dropped or reset connection, a timeout, a
  cut-off or unreadable answer, a plain-text 5xx) are retried, 3 times at most (after 2, 4 and 8 s); so is the same
  key still running (`request-in-flight`), which may yet be paid: the resend under the same key gets that request's
  answer; a charged or possibly-charged answer is never resent (a charged one is priced from the payment it names).
  One exception: after a paid answer with no text (`mech-answer-unusable`) the agent may compact the history and ask
  once more, as a new call (once per turn, and not when the mech reports its model provider failed, such as a
  429 or a 5xx, which ends the turn as a provider failure; the rule is in [docs/DESIGN.md](https://github.com/valory-xyz/olas-ocb-agent/blob/main/docs/DESIGN.md), Models).
  Only a refused connection or a host name that doesn't resolve counts as never sent. Connect remembers a key in
  memory only, so once an attempt may have reached it, a sign that Connect restarted (a refused connection, or a
  changed `x-connect-boot-id`, read before the first call and kept across calls) stops the call, counted as unknown,
  since a resend there could pay again; a reply kept from a restarted Connect says so in one line. A Connect without
  the endpoint stops the start with a hint to upgrade it.
- **LiteLLM model options** go after `?`, joined by `&`: `tools=1` (native tool calling), `provider=<slug>` (pin one
  OpenRouter provider) and `reasoning_effort=none|minimal|low|medium|high|xhigh|max`, sent as LiteLLM's
  `reasoning_effort` (e.g. `--model 'litellm:openai/<model>?reasoning_effort=high'`); which levels a model honours is
  up to its provider. Without the option, requests carry no reasoning setting and the provider's default applies.
  `connect:` models can't set it and refuse the option.
- **Approval** defaults to `--approval ask`: every value call is shown as Connect will read it, one fact per line, and
  waits for y/N:

  ```text
  Send a token from the agent's Safe
      chain      gnosis
      token      USDC.e (Gnosis xDAI Bridged USDC)  0x2a22f9c3b484c3629090FeED35F17Ff8F88f76F0
      recipient  0x1111111111111111111111111111111111111111
      amount     25 USDC.e (about $25.00)
      caps       no session caps
      agent's note (unverified): "pay the invoice"
  ```

  - Token names come from Connect's own table, then from CoinGecko's public list for the chain, fetched when a prompt
    first needs it (the request names the chain only). A token on neither is an `unlisted token`, or `name couldn't be
    checked` if the chain has no list, or it can't be read in time; its own name isn't shown. A token has a dollar value only
    when Connect lists it as a USD stablecoin.
  - Arguments Connect ignores are listed as such. A call that also names a second, different address in one of them
    is refused without asking, and so is a mech request that names no chain or no mech. A script's argument that OCB
    doesn't know is shown as such.
  - An answer counts only while the turn that made the call runs, and on macOS and Linux only for the prompt it was
    typed at. A call that needs asking, from a turn that is over, is refused (`turn-ended`).
  - A repeat of a call Connect was sent (same `request_id`, same arguments) isn't asked about again in the same
    process, also after its turn. After `--resume` it is, and so is one that Connect refused.
  - While a question is open, the turn's other output waits.
  - A call nobody could answer (no terminal, end of input, the 10-minute timeout, Ctrl-C at the prompt) is refused as
    unanswered, not as declined.
- **Session caps are Connect's, and the approval mode decides whether they're on.**
  - `--approval ask` (the default, and how Pearl launches the agent): **caps are off**, since you approve each value
    call. Nothing is minted and the broker calls Connect with the workspace token, as in earlier releases (the
    broker's own USD caps are gone). Pass any cap flag below with a bound and caps go on, the defaults covering what
    you don't set. A cap flag set to `inf` or `none` alone turns nothing on in `ask`.
  - `--approval auto` (nobody approves): **caps are on** by default. `--no-caps` turns them off.
  - `--approval deny`: caps are off, since nothing is sent.

  The start-up line says which applies: `caps: off (each value call is approved by you ...)`, or the list of caps.
  With caps on, the harness mints a scoped session token from the workspace token (Connect's `POST /tokens`) and the
  broker calls Connect with that token only. Connect refuses an over-cap call and names the rule
  (`token-cap-per-session`, `token-mech-session-cap`, ...). Caps are per token, in base units, per transaction and per
  session:
  - `--max-native-per-session WEI` and `--max-native-per-tx WEI`. Connect's `native` cap is **one figure shared by
    every chain's coin**. The default, `auto`, is $0.10 at the priciest native coin of any chain (about 0.00003 ETH),
    so it is never looser than $0.10 anywhere, even if a pricier chain becomes actionable. A Gnosis-only session can
    raise it (e.g. `--max-native-per-session 1e17` for 0.1 xDAI);
  - `--max-token-per-session TOKEN=UNITS` and `--max-token-per-tx TOKEN=UNITS` (repeatable). **ERC-20 amounts are
    capped**: spend and approvals, as the call's intent declares them. Caps key by address, so an address that exists
    on several chains shares one cap across them. Once any value cap is set, a token you don't name is capped at 0;
    a token named in only one of the two flags has no cap in the other;
  - `--max-mech-per-session UNITS` (default 1000000) and `--max-mech-payment UNITS` per request. This is **one figure
    across payment assets**, in base units of each mech's own: the default is $1.00 of a 6-decimal stablecoin, but a
    mech paid in an 18-decimal asset (xDAI, OLAS) needs far more (e.g. `1e17`). Connect draws each request's declared
    `max_payment` and any prepaid top-up, not what the mech then charges. The model's own calls run on a second token
    (reads and mech requests only) and stay under `--model-budget`.

  Connect's intent gate refuses a call that spends, pays or approves more than its declared intent (`overspend`,
  `undeclared-recipient`, `undeclared-approval`), capped or not. **Under any value cap, Connect also holds every
  call to an intent** (its `intent.Capped`):
  - a call with no intent is held to an implied one (its own native value, to its own target), so its undeclared
    outflows are refused by the intent gate, not by a `token-cap-*` rule;
  - EOA sends are gated too;
  - **no ERC-721 or ERC-1155 position may leave the safe** (`token-cap-positions`): no staking moves of the service
    NFT, no Uniswap v3 LP position transfers.

  Use `--no-caps` (or `--approval ask` without cap flags) for those. With caps off, none of this applies. The agent
  is told what each such refusal means and which flag allows it, and you see it as `[blocked] ...`. A call whose own
  declared intent doesn't match its calldata is no cap's: the agent is told to fix the intent or the call.

  `inf` means no cap; every cap `inf` mints nothing either. **A Connect that can't mint a token** (an older Connect,
  its `scoped_tokens` switch off as in Connect's test interface, or `token-limit`) **stops the start** with one line
  that says how to go on. Connect keeps at most 64 live tokens per parent and can't revoke one, so tokens are short
  lived where they can be:
  - past its expiry, the harness refuses calls itself with Connect's `token-expired` hint (restart, `--resume`
    continues), rather than sending them to fail authentication;
  - a REPL's lasts 24 hours;
  - a `-p` turn's lasts `--turn-seconds` plus 10 minutes, or 2 hours without a deadline;
  - a `connect:` model's pair is first minted for two minutes, so a failed second mint leaves no day-long orphan. If that
    short-lived pair's own slots are what hits `token-limit`, the long-lived pair is tried once more after it expires;
  - every check that can stop the start runs before the mint, so a start that fails on one (a bad `--resume` id or
    session file, an unknown model spec, litellm not installed for a `litellm:` model, ...) mints nothing. If what has to
    come after the mint fails (binding the broker, writing the shim), the start stops and says until when the
    minted tokens stay live.

  Tokens are never written to disk; `--resume` and each `-p` process mint new ones, whose caps start over (a
  documented limit: see SECURITY.md). The old USD flags:
  - `--max-native-usd inf` and `--max-mech-usd inf` still mean no cap, with a warning, and are not cap flags (in
    `ask` they turn nothing on);
  - a USD amount is an error that names the new flag;
  - `--max-value-calls none` is taken with a warning; a number (0 included) is an error, since value calls are no
    longer counted (the per-session caps bound the total).

  `--no-caps` with any bounded `--max-*` cap flag is an error (a flag set to `inf` or `none`, and the old `inf`
  forms, aren't counted). A `--max-token-*` on an
  address Connect books as a native coin (Celo's CELO) is refused: use `--max-native-*` for it.

  Raw digest signing is off unless `--allow-sign-message`, which can't be combined with value caps: Connect refuses
  raw digests to a value-capped token. A call the broker or Connect blocks is printed as `[blocked] ...`.
- **Session cost limit** (`--cost-limit`, $2 by default, for API models): it is checked before each model call, so the
  call that crosses it finishes and the turn stops before the next one. The spend is restored on resume, so the
  session goes on only with a higher `--cost-limit`; or start a new one.
- **Skills:** a workspace `SKILL.md` is followed as instructions only if its SHA-256 is trusted; any other is shown
  to the agent as unverified data. You trust one with `--trust-skill <path>` (kept outside the sandbox). The
  package itself pins none: **a launcher** such as Pearl passes `--trusted-skill-hash <sha256>` once for each skill it
  ships (repeatable, this session only).
- **Plain project folders** (`--dir`): `AGENTS.md` and `CLAUDE.md` are read-only to the agent, since the next session
  reads them as your brief; `--allow-brief-edits` lets it edit them. A Connect workspace's brief is always read-only.
  On Linux, a brief that is a symlink can't be kept read-only, so the agent refuses to start there unless
  `--allow-brief-edits`.
- **Caches:** the user's `~/.cache` and `~/Library/Caches` are read-only to the agent; its tools cache under
  `.ocb-agent/cache` (`XDG_CACHE_HOME`, uv, pip, pre-commit, Go, Yarn, Deno, Playwright). A tool that ignores these
  variables can't write its cache on macOS.
- **REPL commands:** `/compact`, `/cost` (model spend, each limit and what's left, blocked calls) and
  `/exit`. Ctrl-C kills the running command and cancels an approval prompt. On native Windows, where stdin can't be
  polled, a prompt that closes unanswered (Ctrl-C, the timeout, the end of its turn) leaves its reader waiting, which
  may take the next line, and input typed before a prompt can answer it. `--resume` prints a recap.
  Status lines (`[blocked]` calls, the recap) go to stderr. Output has colours only at a terminal.
- **Errors** (a mistyped flag, a model provider that fails, a missing extra) print one `ocb-agent: error: ...` line
  and exit non-zero.

## What it is

1. **The harness** (`olas_ocb_agent/`): mini-swe-agent's core (bash only, plain-text actions, linear history) plus
   chat turns, compaction, a persistent shell, resumable sessions and streaming. Model backends: marketplace mechs
   through Connect (the default, the chat mech; no API key), or LiteLLM with your own key.
2. **Connect access:** a broker that speaks Connect's MCP and REST API, a shim `.mcp.json`, and the `pearl` command.
   Connect's skills and `signer_client.py` work unchanged. `OCB_MCP_CONFIG`, set in the agent's shell, is the path
   of this session's broker config; tools and skills should read it before walking up from the cwd.
   `CONNECT_PYTHON` points at the agent's own Python (unless already set), for the skills' bootstrap.
3. **Safety:** an OS sandbox (Seatbelt on macOS, bubblewrap on Linux and WSL2) with keys and the real token
   unreadable (all of `~/.operate` but the Connect workspace) and writes confined to the agent's own directory
   (`<workspace>/ocb-agent/`; the workspace brief and skills can't be rewritten), plus session approval in the
   broker and spend caps Connect enforces on a scoped session token, in front of Connect's guardrail. Session files
   (history and the model's spend, which `--resume` restores, and each prompt you were shown) live outside the workspace, in `$XDG_STATE_HOME/olas-ocb-agent/sessions/<sha256 of the workspace path>/`
   (by default under `~/.local/state`), where the sandboxed agent can neither read nor write them. The default
   `--sandbox auto` refuses to start where no sandbox is available (Linux without bubblewrap, native Windows) and
   says what to install. Only an explicit `--sandbox none` runs without one, and then nothing stops the agent's shell
   from editing them.
4. **On OnchainBench** the agent is a CLI arm like every other harness (`olas-ocb-agent:M`, `olas-ocb-agent-mech:M`):
   the bench runs `ocb-agent -p --output json` in its own process (see [Headless runs](#headless-runs-benchmarks)).
   The agent doesn't depend on the bench.

Formal checking: a Quint model of the broker policy, spend across crashes and the marketplace nonce in
[quint/](https://github.com/valory-xyz/olas-ocb-agent/blob/main/quint/README.md).

## Chains

Any EVM chain in principle, 9 EVM chains out of the box (Ethereum, Gnosis, Polygon, Arbitrum, Optimism,
Base, Celo, Mode, Robinhood). A value call's chain is the one it names, out of Connect's
(`wallet_info`); `olas_ocb_agent/chains.py` holds
each chain's native symbol, a rough USD price and CoinGecko's name for it, for the approval prompt's native amounts and
token names, a `connect:` model's budget and the default native cap (`--native-usd <chain>=<price>` for others). Mech payment assets are read from
the mech itself.

## Headless runs (benchmarks)

`-p` runs one turn and exits. By default the turn is unattended: the system prompt says nobody will reply, and the turn
ends only on a `DONE:` reply. With `--attended` a `-p` turn behaves like a REPL turn: it may end with a question, and
`-p "<answer>" --attended --resume <session id>` continues the same session.

Each `-p --resume` turn is a new process, as with other CLI harnesses. The history, the counts, the model's spend,
and the shell's working directory carry over; the session caps start over on the turn's new token. Approvals, shell
variables, functions and background jobs don't: each turn asks again and starts a new shell.

```bash
ocb-agent --dir <workspace> --model 'litellm:openrouter/<model>?provider=<provider>' --approval auto \
  --output json -p "<task>"
```

- **Approvals** come from `--approval` (`auto` or `deny` for headless runs). JSON mode has no interactive approval
  channel.
- **`--output json`** prints one JSON object on stdout, also when the turn fails or times out:
  - the turn: `reply`, `session_id`, `done` (the turn ended on `DONE:`), `error` and `error_detail` (truncated,
    secrets redacted). `error` is null on success, else `"model"` (a model budget or cap), `"provider"` (the model
    API, Connect's chat endpoint or the network failed, after retries; for a `connect:` model this includes calls that
    may have been paid and were counted as unknown: retries run out, Connect restarted or went away. A wrapper must
    not resend those as transient errors under a new key, or it may pay twice), `"harness"` (anything else, including
    a bad `--resume`),
    `"timeout"` (`--turn-seconds`) or `"terminated"` (SIGTERM). Any error exits non-zero.
    `may_have_paid` (on every report) is true when this turn may have paid or moved funds, beyond its answered model
    calls: a value call sent, signed or paid something, or may have (a transaction that was mined and reverted, a
    send Connect's RPC failed on, and a mech request refused after a possible deposit or token approval, included),
    or its failed model call may have been paid, which the model counted at its price or as unknown (a `litellm:`
    stream that broke after its first chunk counts as unknown; so does a timeout or SIGTERM, which may leave a call
    in flight). It is false when neither happened. A wrapper may retry a `"provider"` error only when
    `may_have_paid` is false.
  - session totals, restored across `--resume`: `model_calls`, `prompt_tokens`, `completion_tokens`, `cached_tokens`
    and `reasoning_tokens` (part of `completion_tokens`; both 0 where the provider doesn't report them), `cost_usd`
    (the agent's own figure: what OpenRouter billed, else tokens x price), `cost_sources`, `compactions`, `truncated`
    (replies cut after their first action) and `markup_recovered` (steps read from tool-call markup in the reply text,
    because the provider didn't parse the model's tool call).
  - this turn only: `steps` (model calls), `policy_refusals`, `broker_refusals` and `tools_listed`, plus
    `session_file` and `events` (the session events this turn logged; a new session's start with the system
    prompt).
  - timing, on every event in `events` and in the session file: `t`, seconds from the turn's start to when the
    event was logged (0 for the system prompt). A model's reply (an assistant `message`, or a `compaction`) also
    has `dur_s`, from the request sent to the reply complete, and `ttft_s`, the time to the first token (backends
    that don't stream deliver the reply in one piece, so there it is about `dur_s`). A command's output (the
    observation `message`) has `dur_s`, from the command sent to its return code. An event's work started at
    `t - dur_s`, so the time between two steps is the next one's start minus the previous one's `t`. The timing
    sits on the event beside `message`, never in what the model is sent.

  The banner and progress go to stderr, without colour.
- **Limits:**
  - `--step-limit N` (model calls per turn, default 30; the last one is asked for an answer, and a command in it is
    not run) and `--cost-limit USD` (per session, default 2);
  - the session caps (`--max-native-*`, `--max-token-*`, `--max-mech-*`; `inf`: no cap) or `--no-caps` (see
    above). With `--approval auto` they're on by default, so a bench whose Connect runs without scoped tokens passes
    `--no-caps`, or every cap `inf`. Its token lives for `--turn-seconds` plus 10 minutes;
  - `--turn-seconds N`: the turn stops itself after N seconds, kills its running command and still reports. SIGTERM
    does the same.

  Negative or NaN limits are refused.
- `--allow-sign-message` lets the agent request raw digest signatures (off by default; not with value caps, so with `--approval auto` add `--no-caps`).
- `--model-price JSON` registers a LiteLLM model_cost entry (numeric `input_cost_per_token` and
  `output_cost_per_token` required) for the model in this process. It feeds the cost estimate and `--cost-limit` when
  the provider reports no charge.
- **Workspace and shell settings:**
  - `--sessions-dir`;
  - `--agent-subdir`: the agent's directory in a Connect workspace, default `ocb-agent`. One session runs per agent
    directory: a second one refuses to start, so give it another subdir;
  - `--shell-env KEY=VALUE`: a variable for the agent's shell only, e.g. a logging web proxy (repeatable; `PATH`,
    `HOME`, `BASH_ENV`, `ENV`, `LD_*`, `DYLD_*` and the variables the harness sets for the shell are refused).
- **Launcher settings** (all optional, for a launcher such as Pearl Connect, in the REPL and with `-p` alike; without
  them nothing changes):
  - `--trusted-skill-hash SHA256`: a skill file trusted as instructions for this session only (64 hex characters,
    repeatable). This is how a launcher such as Pearl trusts the skills it ships; the brief lists them under Skills.
  - `--session-id ID`: the launcher's session id (1 to 128 letters, digits, `.`, `_`, `:` or `-`). It is recorded in
    the session file (a `launch` event, and `launch_session_id` in the saved state) and on every line of the timing
    log, and the broker adds it to each `mech_request` it forwards as Connect's `session_id`, so Connect's own timing
    lines name it. Connect keeps only ids of the form `connect-<uuid4>` and drops any other; such an id is still
    taken here, with one warning on stderr. Connect's chat completions endpoint takes no session id, so the model's
    calls don't carry it; they are joined by their `Idempotency-Key`, which the timing log names.
  - `--log-dir DIR`: the folder (created if missing) where the agent writes `ocb.log`, its timing log: one line per
    model call and per command, after a `session_start` line, in the shape of Connect's timing lines:
    `[<local time>] [INFO] [ocb] <event> {json} [session=<id>]`, the time in Connect's own format and zone (local,
    `YYYY-MM-DD HH:MM:SS,mmm`, no zone marker), so the two logs line up by time. The JSON holds `session_id`,
    `agent_session` (the session file's id), and the call's or command's `dur_s`; a model call adds `outcome`
    (`answered` or `failed`, with `error`), `ttft_s` where a token streamed, `cost`, `cost_source` and, for a
    `connect:` model, `idempotency_key`; a command adds `returncode` and `timed_out`. Like `--sessions-dir`, the
    folder must be outside the agent's working directory (otherwise the agent doesn't start). A folder that can't be
    written, or an `ocb.log` that is itself a symlink (refused where the OS can: not on Windows; links in the
    folder's path are followed) or isn't a regular file with one link (a FIFO, a device, a hard link), is said once
    on stderr, and the session goes on without the log; so is the first line that can't be written later (the rest
    are dropped silently).

## Development

```bash
git clone https://github.com/valory-xyz/olas-ocb-agent && cd olas-ocb-agent
uv venv .venv -p 3.12 && VIRTUAL_ENV=$PWD/.venv uv pip install -e ".[dev]"
scripts/check.sh
```

- **Every new feature or fix comes with a test:** `pytest` fails below **100% line coverage** of `olas_ocb_agent/`.
- **ruff** check and format must pass (line length 120; rules in pyproject). A `noqa` needs a one-line reason;
  `# pragma: no cover` only with a reason.
- **The gate:** `scripts/check.sh`, also run in CI (`.github/workflows/check.yml`).
- Tests run against `tests/mock_connect/`, the agent's own Connect test double, kept in this repository: a local
  server with Connect's MCP tools, REST routes and chat completions endpoint on a fake chain (no network, no money).
- `scripts/check_released_connect.sh` runs the approval prompt against the newest `olas-connect` on PyPI, in its own
  environment: what the prompt says must be what Connect signs, or what its mech sender gets. A value
  tool or an argument Connect adds fails it until it has a case in `tests/connect_release/`.

## Contributing and security

Issues only: pull requests from outside Valory are closed, because Valory develops the agent with AI agents. Fork it to
build your own. See [CONTRIBUTING.md](https://github.com/valory-xyz/olas-ocb-agent/blob/main/CONTRIBUTING.md).
Report a vulnerability privately, never in an issue: see
[SECURITY.md](https://github.com/valory-xyz/olas-ocb-agent/blob/main/SECURITY.md).

## Documents

- [docs/DESIGN.md](https://github.com/valory-xyz/olas-ocb-agent/blob/main/docs/DESIGN.md): the current design and its
  reasons: principles, architecture, the loop, models, Connect access, the sandbox, the policy, known gaps and the
  threat model.
- [quint/](https://github.com/valory-xyz/olas-ocb-agent/blob/main/quint/README.md): the Quint model and its invariants.
