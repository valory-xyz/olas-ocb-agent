# olas-ocb-agent: design

olas-ocb-agent is a minimal, general-purpose agent harness for on-chain work with Pearl Connect, built on the design
of [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent). It is measured on OnchainBench like any other
entry. This is
the current design and the reasons for it.

## What it expects from Connect and the marketplace

Some of the agent is a stopgap for features that belong in Pearl Connect or the Olas mech marketplace. Once they
exist, the stopgap goes:

| Upstream change | What it replaces here |
|---|---|
| skill docs that match Connect's real tool schemas | nothing; fewer calls with unknown parameters for the `pearl` CLI to refuse |
| a supported-chains list published by Connect | the price table in `chains.py`, as anything but a fallback |

## What it has to do

- **Work on any task a Pearl user brings:** on-chain actions through the user's agent Safe, research, files, and
  chat over many turns and long sessions.
- **Be safe with real money:** a prompt-injected or confused agent must not be able to move funds the user didn't
  approve, or read the keys or the signer's token.
- **Work with any model,** including ones bought from the Olas marketplace with no API key.
- **Stay small enough to audit:** a wallet-holding agent is only as trustworthy as the code a user has to trust.

## Principles, and why

- **A small trusted core; the model handles the diversity.** On the
  [harness leaderboard](https://huggingface.co/spaces/joelniklaus/harness-leaderboard) (nine harnesses, the same
  open model and effort, Terminal-Bench 2.1 + DeepSWE), mini-swe-agent (bash only, about 0.66) is statistically
  tied with Claude Code and Hermes, and beats Claude Code on the weakest model. Tool-selection accuracy falls as the
  tool count rises ([RAG-MCP](https://arxiv.org/abs/2505.03275)), and code execution beats loading many tool
  schemas ([Anthropic](https://www.anthropic.com/engineering/code-execution-with-mcp), Cloudflare's Code Mode). So
  the agent keeps mini-swe-agent's core and adds only what Pearl needs: chat, long sessions, Connect access and
  safety.
- **What matters on Pearl-style tasks is configuration, not code**. With a Pearl system prompt, a clearer
  format-error message and sane limits, unmodified mini-swe-agent comes close to this agent on Pearl-style tasks.
  Its value is therefore in product features (chat turns, a persistent shell,
  compaction, sessions, the broker, the sandbox), not in a cleverer loop.
- **No plugin or skill stores.** That's where wallet agents lose money: ClawHub had 1,184 malicious packages at
  peak, mostly stealers aimed at seed phrases, and MCP tool poisoning and registry rug pulls are documented attack
  classes. The agent loads only code its vendor ships and pins; Connect's skills are read as instructions, and an
  untrusted skill has to be trusted explicitly (`--trust-skill`).
- **One Valory primitive, `pearl`:** wallet and marketplace through Connect. Chain reads, ABI resolution and
  decoding belong in Connect, next to the simulation and intent check it should gain, so the agent ships no chain code and
  every harness gets the same tools.
- **Three independent checks on each transaction:** the session's approval here or its caps on the session token
  (`ask` prompts for each call, with caps only if the user sets them; `auto` relies on the caps Connect enforces),
  Connect's guardrail, and
  Safe isolation: each agent has its own Safe, separate from the user's Pearl wallet, so it can lose at most what
  was moved into it. A fourth, simulate → diff → check against a declared intent, belongs in Connect.

## Architecture

```
            harness process (not sandboxed)                       sandboxed bash
 ┌───────────────────────────────────────────────┐   ┌─────────────────────────────────┐
 │ reads <ws>/.mcp.json, mints session tokens    │   │ cwd <ws>/ocb-agent/             │
 │ Broker 127.0.0.1:<port>  (broker token)       │◄──┤  .mcp.json  (shim: broker URL)  │
 │   same MCP + REST API as the connect server   │   │  pearl wallet_info              │
 │   Policy: reads free, value calls ask/auto    │   │  python script → signer_client  │
 │ ConnectModel ──► connect server (model calls) │   │  cat ../.mcp.json  → EPERM      │
 └────────────────────┬──────────────────────────┘   └─────────────────────────────────┘
                      ▼
          connect server :8716 (keys, guardrail, signing, audit log)
```

**Pearl Connect** is the local server the agent works through. It custodies the agent EOA key, signs and broadcasts,
and applies a guardrail to the transactions it sends: delegatecall and self-calls are never allowed. From Connect
vTBD, for the agent's own Safe, that also holds when they are wrapped in a Multicall3 batch or pre-approved with
`approveHash`: Connect refuses any transaction of that Safe inside such a batch, and any `approveHash` on it. On top
come operator rules (`unrestricted`, or a per-chain whitelist that can't be turned on since Connect v0.1.28 and that
only installs which already had it keep), integrity-checked so a hand-edit resets them to the defaults
(`unrestricted`). The delegatecall and self-call rules don't cover raw signatures (`sign_message`). Connect refuses
those to a value-capped token, and in the installs that still have the whitelist. OCB refuses them unless it is
started with `--allow-sign-message`. Connect exposes MCP tools (`wallet_info`, `safe_transaction`, `send_transaction`,
`preflight_transaction`, `transaction_status`, `sign_message`, `mech_tools`, `mech_request`, `mech_result`) and REST
routes for scripts (`signer_client.py`), and it already writes the workspace files harnesses read (`AGENTS.md`,
`CLAUDE.md`, skills, `.mcp.json`). The agent consumes those same files, so Connect needs nothing agent-specific.

**Why the broker and the sandbox exist:** Connect's token sits in the workspace's `.mcp.json`, and
`signer_client.py` reads it from any script the agent runs. A harness's "don't read it" rule is an instruction, not
a control: a prompt-injected agent can call the signer directly and skip whatever the harness would have asked the
user. So the real token stays in the harness process, the agent's shell can't read it, and everything the shell
does reaches Connect through a broker that applies the session's policy. Scoped per-session tokens in Connect
would make this protection available to every harness.

## The harness loop (`agent.py`, `shell.py`)

**Kept from mini-swe-agent:** bash is the only tool; actions are parsed from one fenced block in plain text, so any
model works without a tool-calling API; the history is linear, so the trajectory is exactly what the model saw;
there are no tool schemas to maintain. The block closes on a ```` ``` ```` line of its own (a ```` ```lang ```` line
inside it, such as a heredoc holding a fenced example, opens a nested block); anything after it is dropped unread,
and the observation says so.

**Added, each as small as it can be:**

| Need | How | Why |
|---|---|---|
| Chat | a reply with no bash block ends the turn and goes to the user | Pearl is conversational, not one-shot |
| Shell state | one persistent bash (cd, exports, venvs persist); stdin is `/dev/null`; each command and its end marker (a fresh random nonce) go to bash as one line, so the command can't read the nonce or end its own output early; a reported cwd that isn't a directory is ignored; on timeout, kill the process group and restart in the same cwd (or the starting one, if that is gone); once closed, the shell stays closed and a running turn ends | real work needs state between commands; a hung command must not hang the agent; a turn its caller gave up on must not act after the session closed |
| Long sessions | one measure, the request's serialized bytes. A command's output is cut once, on arrival, to its head and tail, with the full output saved under `.ocb-agent/outputs/` and its path in the note. The fixed parts (system prompt, first task, latest summary, latest user message) are budgeted first and never cut: a system prompt that leaves too little room fails before any paid call, and a user message too big to fit is refused, not cut. Over budget, the oldest outputs (never the newest 2) become stubs that keep the returncode and up to 4 addresses or hashes, down to half the budget; only if that isn't enough does the model summarise the older messages (in at most 8,000 bytes), keeping a tail of half the free budget. The summary request is kept to the target; a model with a bounded reply (`connect:`: the chat mech's 4,096 tokens, reasoning included) keeps it to half the target (45,000 bytes), its `summary_input_share`, so it has room to answer. The oldest command outputs it covers become stubs first, then its messages are cut to their head and tail. A failed summary (an error, or a reply with no summary in it: empty, blank or `None`) leaves the masked history and isn't retried for 3 model calls; meanwhile older replies (never the newest 2) are cut to their head and tail. Observations are tagged when logged, never recognised by their text | sessions outlive a context window; masking is free and rare, a summary paid and rarer |
| Resume | an append-only JSONL session (messages, masks, compactions, cwd, the model's spend, the model calls and tokens counted) in `$XDG_STATE_HOME/olas-ocb-agent/sessions/<sha256 of the workspace path>/` (default `~/.local/state`), outside the agent's directory and denied to the sandbox (read and write, every workspace's sessions); without a sandbox (only with an explicit `--sandbox none`) this protection doesn't hold; `--resume last` replays it. The session caps live on Connect's session token, which is never saved: a resumed process mints a new one, and its caps start over | a crash or restart must not reset the model budget or lose the work, and the agent must not edit its own ledger or history |
| Streaming | `on_token`, `on_action` and `on_observation` callbacks | the CLI prints them; Pearl's UI would render them |
| Launch records | optional `--session-id` (the launcher's id: a `launch` event and `launch_session_id` in the session file, and Connect's `session_id` on each `mech_request` the broker forwards; Connect's chat completions take none) and `--log-dir` (`ocb.log`: one line per model call and per command, in the shape of Connect's timing lines, a model call with its `Idempotency-Key`; the folder must be outside the agent's working directory; the file itself is opened with `O_NOFOLLOW` and `O_NONBLOCK` where the OS has them and written only when it is a regular file with one link, so it is never a planted symlink, FIFO or hard link, though links in the folder's path are followed). A log that can't be written is said once and dropped | a launch's timings join across Connect's log and the agent's, with no change to what the agent does |
| Limits | steps per turn, cost per session, a model budget in USD. The turn's last allowed model call is told it is the last and asked to reply without a command (what it found, what is left); a command it sends anyway is shown, not run. No countdown before it | runaway loops and runaway spend; a turn that hits the limit still ends with an answer |
| Context | Connect's brief (`AGENTS.md`), a skills index (name, description, path; read on demand), the harness rules, and one line with the agent Safe and its actionable chains from the `GET /wallet` read at start (no balances) | the model learns Connect from Connect's own docs, without loading every skill |
| One session per agent directory | a lock (flock) in `$XDG_STATE_HOME/olas-ocb-agent/locks/`, named by the agent directory's sha256 and denied to the sandbox; a second session refuses to start, naming `--agent-subdir`. At exit the shim is removed if it is still this session's | two sessions would share one shim: one's `pearl` calls would go through the other's broker, token, caps and approvals |

## Models (`model.py`)

- **`ConnectModel`, the default:** `connect:chat`, the chat mech of the Safe's chain (`connect:chat@<mech address>`
  is how Pearl Connect launches the agent; `connect:chat@<chain>` lets Connect pick that chain's). It POSTs
  `{"model": "chat@<x>", "messages": [...]}` to Connect's OpenAI-compatible `/v1/chat/completions` (Connect v0.1.29
  or later) with the standard library's `urllib`, so it needs no extra: a plain install, and Pearl's, runs it.
  Connect buys each completion from the marketplace mech through its off-chain flow (a signed digest drawing on
  the prepaid balance; no transaction, no API key). Model calls go from the harness to Connect directly, not
  through the broker: the user sets a budget instead of approving every completion. With caps on, the model calls
  Connect with its own minted token (scopes `read` and `mech`, no `tx`; no Connect mech cap, since Connect draws
  each request's `max_payment` rather than its charge); with caps off, with the workspace token. The chat mech's
  request limit is 100,000 bytes (it refuses a longer prompt and still charges for it), so the model keeps the
  history under 90,000 bytes of serialized prompt and cuts each output to 12,000; other backends use 75% of
  400,000 bytes and 40,000. A request over the limit is refused before it is sent. The `mech:` models of earlier
  releases (`mech_request` and `mech_result` from the harness) are gone; a `mech:` spec fails with one line naming
  `connect:chat@<address>`. In detail:
  - **Retries:** each logical call sends one `Idempotency-Key`, and the agent retries it (3 times at most, 2/4/8 s
    apart, the same key) on a `connect_not_charged` refusal a retry may clear (`mech-not-sent`,
    `completions-busy`, `request-in-flight`) or an `x-should-retry: true`, and on a failure with no answer from
    Connect (a dropped or reset connection, a timeout, a body cut short or not a JSON object, a plain-text 5xx). The list holds whatever the header says, since an older Connect sends
    `x-should-retry: false` on every not-charged refusal. `mech-not-sent-final` (a not-sent refusal no resend
    clears, such as a nonce gap) is unpaid and never resent, whatever the header says. A 4xx answer without a
    Connect error body (other than 408, 409 and 424, which may follow a payment) is no answer of the endpoint: it
    is unpaid and not resent, and a 404 or 405 says the Connect has no chat endpoint (upgrade it); after an earlier attempt that may have reached Connect it counts as unknown instead.
    Connect answers a repeated key from the request it has (merged while it runs, settled for 60 s, then from its
    mech ledger), so a resent call after a lost answer gets that answer and its real cost, and the mech is paid once. A key is never replaced. A `connect_charged` or
    `connect_possibly_charged` answer is never resent; it is reported as a call that may have been paid, cost
    unknown, counted as below. Connect keeps that per-key memory in its process, so a restarted Connect would pay
    a resent call again. Once an attempt may have reached Connect, two signs of a restart stop the call, counted as
    unknown: a refused connection (Connect went away; a refusal on the first attempt still means nothing was sent),
    and a response whose `x-connect-boot-id` (a random id fixed per Connect process) differs from the one known
    before or during the call, whatever that response says. `build()` reads the boot id once, before anything is
    minted (`GET /v1/models`; a 5xx or a timeout is tried once more after 1 s, any other failure stops the start,
    and a 404 or 405 does so at once with the hint above), and hands it to the model, which keeps the last one seen
    across calls, from every answer, successes included, so a drop followed by a restart is caught. A boot id that changed between calls, with nothing pending, is only
    remembered. A plain answer from the restarted Connect is kept, its cost counted as unknown (the earlier attempt
    may have been paid as well), and the user is told in one line. The rule is conservative: a Connect that
    restarted between calls, before a first attempt that then dropped, also counts that call as unknown, since the
    two cases look the same. An older Connect sends no boot id: the refused-connection rule alone applies.
  - **Expiry:** with caps on, the minted tokens' `expires_at` is kept on the session's clients and on the model;
    past it, calls are refused here with Connect's `token-expired` rule and its hint, not sent (Connect would
    answer them with a bare 401, each counted toward its limit on failed authentications).
  - **Not streamed:** Connect streams only once it holds the whole answer, so a plain answer loses nothing, and it
    carries Connect's `connect` block (`chain`, `mech`, `request_ids`, `payment`).
  - **Stop:** the chat mech ignores `stop`, so none is sent and the reply is cut at `<returncode>` here, as `stop`
    would have cut it. The reply arrives as one chunk.
  - **Cost and budget:** `--model-budget` (USD, default $0.05; `none` or `inf`: no budget,
    nothing counted against it), spent by Connect's `usage.cost` (USD, for a stablecoin- or xDAI-paid mech), the
    billed cost; without it (absent or null), by `connect.payment` priced through the payment asset of the chain and
    mech the `connect` block names (cost source `priced`; without both names, unknown).
    A `connect_charged` error (424: the answer pending, or a delivery with no completion) is priced the same way
    from its `payment` and its `connect` block's `chain` and `mech`, and is unknown without them. A
    `mech-answer-unusable` one (paid, no text) is the only paid error the agent asks again after, and the error
    shows the reason of the first run its `failed_runs` names, if any. When that reason is the mech's model
    provider failing (a rate limit, a 5xx, a service unavailable), it isn't asked again: the call ends as a
    provider failure (`ConnectUnavailable`; `provider` in `-p --output json`), since a summary and a second call
    would fail the same way. A reply cut off before any text (`TruncatedCompletionError`) and an empty delivery are
    asked again. To ask again, it compacts the
    history (the usual summary, keeping a tail of half the current history, and always the newest command with its
    output, which the model hasn't read yet, so the request still ends on it) and
    sends one new call, with the same last-step note if any, under a new `Idempotency-Key`. Not when
    `--model-budget` or `--cost-limit` is spent, or the session was closed under the turn (`--turn-seconds`,
    SIGTERM), before or after the summary; no summary right after one that
    failed (the usual 3-call wait), nor in a step that already ran its own summary (one summary per step); and no
    new call unless the request is at most 90% of the first (`RETRY_SHRINK`): when it couldn't be shortened that much
    (nothing to summarise, as on a first step, or a summary that was skipped or was too long), about the same
    request isn't paid for twice, and the first error ends the turn. A summary call that fails ends the turn on its
    own error, so a Connect outage there reads as a provider failure. No summary is bought when even dropping
    everything it would cover couldn't bring the request under that share; one that is bought and doesn't is not
    applied: the messages stay as they were (no compaction is logged), and the session file gets only a `state`
    event with the counted call. If the new call answers no text too, the error is the step's observation and the
    turn goes on (on the turn's last step it ends the turn, as any model error). It asks again
    once per turn: a later `mech-answer-unusable` in the same turn ends the turn, so a mech that keeps failing
    costs a turn at most three paid calls with no text, and one summary. An answer with no
    text (blank content) is a model error, not an empty reply, with its cost counted. Calls stop once it is spent,
    and the spend is saved in the session for `--resume`. A charge still unknown (unpriced, or a possibly paid
    failure) counts as the rest of the budget, with the cost source `unknown`; the agent counts that call in its calls, cost and cost
    sources, so the session totals and the budget agree (as it counts a billed call whose reply handling fails). A
    possibly paid failure is any failure without proof that nothing was paid: a `connect_charged` or
    `connect_possibly_charged` answer, an error type outside Connect's not-charged and OpenAI's pre-work refusals,
    failures with no answer from Connect once the retries run out, and a `request-in-flight` the retries ran out
    on, or any failure after one (that earlier attempt may still settle), and a Ctrl-C while Connect works, or
    between attempts after one that may have reached it (the session is saved on the way out). Only a connection
    refused or a host name that doesn't resolve (`urllib`'s `URLError` around a `ConnectionRefusedError` or a
    `socket.gaierror`, raised before a byte is written), with no earlier attempt pending, is known to have sent
    nothing; a timeout, a reset, a dropped connection or a broken answer may follow a payment. urllib can't tell a
    timeout while connecting from one while sending, so a connect timeout counts as possibly paid too. An HTTP error
    answer is read by its status, headers and body (`ConnectRefusal`), then closed. Redirects are never followed
    (urllib would resend the POST as a GET, with the token, to another host): a 3xx is an error status like a
    proxy's 5xx. A URL urllib can't use fails while the request is built, before anything is sent, and counts
    nothing.
    `x-should-retry: true` never resends what may have been paid. The cost is counted as soon as the answer
    arrives, before the reply is handled. The session saves the spend's unit (`model_unit`: USD), and `--resume`
    of a session that counted another unit (base units of a payment asset, as the `mech:` models of earlier
    releases did) is refused before anything is minted (a spend of 0 never is). A session
    resumed with a `litellm:` model in between keeps the earlier model's spend for a later resume.
    Connect signs its own per-request cap, so the last call may go past the budget by one call's price. The cost
    also counts toward the session's cost limit.
  - **Refusals:** Connect's error codes map to the agent's explanations (a `token-*` rule through `caps.explain`, a
    `context_length_exceeded` as a context that doesn't fit, busy, funds, invalid-message and in-flight hints).
- **`LitellmModel`:** bring-your-own-key (`litellm:<model>`, the `[litellm]` extra), with token streaming; LiteLLM
  is imported for these models only. **`ScriptedModel`:** tests and oracle runs.

## Connect access (`broker.py`, `pearl_cli.py`, `workspace.py`)

- **A shim `.mcp.json`.** The agent works in `<ws>/ocb-agent/` (the bench's `agent/` in OnchainBench trials), whose
  `.mcp.json` points at the broker with a broker-only token. `signer_client.py` walks up from the cwd to the first
  `.mcp.json`, so Connect's scripts and skills work unchanged and find the shim first.
- **`OCB_MCP_CONFIG`:** the path of this session's broker config; tools and skills should read it before walking up
  from the cwd. It is set in the agent's shell and in the `pearl` wrapper (`--shell-env` can't change it), so
  `pearl` finds the shim from any cwd, including one where the walk would meet the root `.mcp.json` the sandbox
  denies. Set but missing, it is an error, never a walk that could meet another config. A directory the walk can't
  read is passed over. `CONNECT_PYTHON` is the agent's own Python unless already
  set, for the skills' bootstrap.
- **The `pearl` CLI** maps every MCP tool to a command (`pearl tools`, `pearl help <tool> [<tool> ...]`,
  `pearl <tool> '{json}'` or `key=value`). Tool descriptions come live from Connect, so new tools appear without a
  release. It accepts `--key=value` and refuses keys that aren't in the tool's schema, with a did-you-mean hint,
  because models write CLI flags and Connect silently ignores unknown parameters.
- **Payload binding:** a permitted safe preflight prints Connect's `payload_id` (or, when Connect issues none, with
  its `payload_ids` switch off or on a Connect without it, a local `local-<sha256>` id of the call), and `pearl`
  keeps it with the call it checked (chain, target, value, data, operation) in a per-session directory the harness
  names (`OCB_PAYLOADS`, under the agent's cache, mode 0700, each record written whole). `pearl safe_transaction ...
  --payload <id>` (or `payload_id=<id>`) is refused here unless this session's preflight printed the id and those
  five fields, where given, match the checked call; other arguments (`request_id`, `intent`, ...) aren't compared.
  It sends the checked call, with Connect's id only; Connect's own binding is then the second check. A missing
  record means no preflight printed the id; a record that can't be read says so.
- **The broker** speaks Connect's MCP and REST API. Reads pass; every value call (`safe_transaction`,
  `send_transaction`, `mech_request`, `sign_message` and their REST forms) passes the session policy first. A tool
  passes without asking only if Connect flags it read-only (MCP `readOnlyHint`); an unflagged tool needs approval,
  and so does every call if Connect's tool list can't be read at the start.
- **Session tokens** (`caps.py`). Whether caps are on follows the approval mode:
  - `ask` (the default, and Pearl's launch): off unless a cap flag is given with a bound (`inf`/`none` alone turns
    nothing on), since the user approves each value call;
  - `auto`: on unless `--no-caps`;
  - `deny`: off, since nothing is sent.

  With caps on, the harness reads the workspace token at start, mints the session's token from it with Connect's
  `POST /tokens` (scopes `read`, `mech`, `tx`; the value and mech caps below; an expiry) and a second one for the
  model, and from then on calls Connect only with those. The workspace token isn't kept, and neither token is written
  to disk.
  - A Connect that can't mint one (an older Connect, its `scoped_tokens` switch off, or `token-limit`) stops the start
    before the broker or the shim exist, with one line naming `--no-caps`.
  - Connect keeps at most 64 live children per token (1024 in all) and has no revoke, so the expiry is as short as
    the session allows: 24 hours for the REPL, `--turn-seconds` plus 10 minutes for a `-p` turn (2 hours without
    one).
  - A `connect:` model's pair is first minted for two minutes and only then for the full expiry, so a refused second mint
    leaves at most a two-minute orphan. That pair takes two slots itself: a `token-limit` before the long-lived pair
    mints anything is retried once, after the short-lived pair expires.
  - Every check that can stop the start runs before the mint, so a start that fails on one leaves no live token.
    The checks are the sessions dir, the bubblewrap symlink check, the model spec (kind, options, the litellm
    extra for a `litellm:` model), the chat mech's chain, Connect's chat endpoint and boot id, and the `--resume` id
    and its replay. What has to come
    after the mint (binding the broker, writing the shim, the shell, the model) stops the broker and the shell if it
    fails. The user is then told until when the minted tokens stay live.

  With caps off (or every cap `inf`) nothing is minted and the broker uses the workspace token. A Connect refusal
  under the token's caps is explained to the agent (what it means, which flag the user can raise or `--no-caps`, not
  to work around it) and reported like the broker's own refusals. That covers:
  - a grant rule (`token-...`, `token-cap-positions` included) always;
  - under value caps, an intent-gate rule (`overspend`, `undeclared-recipient`, `undeclared-approval`) for a call
    that carried no intent, since the caps held it to an implied one.

  The gate refuses a call that does more than its own declared intent with or without caps. That refusal is
  explained as the intent not matching the calldata and isn't reported as a cap block. The `connect:` model's errors get
  the same explanation (a `token-expired` from its token, for example). A refusal for a missing `max_payment` gets a
  hint to pass one, not to raise the cap.

## The sandbox (`sandbox.py`)

- **macOS (Seatbelt, the mechanism Claude Code uses there):** reads are denied for the real `.mcp.json`,
  `.codex/config.toml`, all of `~/.operate` (Pearl's keys and wallets, and every service's `config.json` and
  `keys.json`) except the Connect workspace inside it, `~/.ssh`, `~/.aws`, `~/.gnupg`, `~/.config/gh`, `~/.netrc`
  and the keychains, and for the session directory; writes are allowed only in the agent's own directory
  (`<workspace>/ocb-agent/`, not the whole workspace) and temp dirs. A denied file, and every directory
  above it, can't be renamed or replaced, so the denial can't be dodged with `mv .mcp.json x && cat x`.
- **`~/.operate` is denied as a whole,** with the workspace read again on top (what is denied inside it, like the
  real `.mcp.json`, stays denied): a list of its secret files always missed some.
- **The workspace root is read-only:** everything under a Connect workspace root except the agent's directory (the
  brief, the skills, the real `.mcp.json`, any new file) can't be written, and neither the root nor a directory above
  it can be renamed, even when the root sits under a temp dir the sandbox may otherwise write. Writes to `AGENTS.md`,
  `CLAUDE.md`, `.agents/` and `.claude/` are also denied explicitly: the next session of any harness reads the brief
  as the owner's and the skills as instructions. In a plain directory (no Connect workspace) the agent's directory
  is the root, and its `AGENTS.md` and `CLAUDE.md` are read-only too by default, since the next session loads them as
  the owner's brief; `--allow-brief-edits` lets the agent write them when editing them is the task (the prompt says
  which applies). Seatbelt denies a brief both as named and as resolved, so a symlinked brief can't be removed and
  replaced. On Linux a mount can't cover a link, so a symlinked brief stops the start (unless `--allow-brief-edits`),
  and a brief file that doesn't exist yet can't be covered, so there the agent could create one.
- **The harness never writes through the agent's links:** the shim `.mcp.json`, `.gitignore` and the `pearl` script
  are written as new files renamed into place (a symlink there is replaced, not followed), a symlinked `.ocb-agent/`
  or `bin/` is refused, and so is an agent directory that is (or sits under) a symlink. The agent's directory itself
  can't be removed, renamed or replaced from the sandbox. Commands reach the shell on its stdin (quoted for `eval`),
  so the harness writes no script file at all.
- **The user's caches are read-only as a whole** (`~/.cache`, `~/Library/Caches`): code outside the sandbox runs
  from them later (uv hard-links installed packages, pip installs cached wheels, pre-commit runs its hook envs,
  Homebrew pours downloaded bottles), and a list of the dangerous ones always missed some. The agent's tools get
  caches of their own under `.ocb-agent/cache` (`XDG_CACHE_HOME`, `UV_CACHE_DIR`, `PIP_CACHE_DIR`,
  `PRE_COMMIT_HOME`, `GOCACHE`, `YARN_CACHE_FOLDER`, `DENO_DIR`, `PLAYWRIGHT_BROWSERS_PATH`), git-ignored there. A tool
  that ignores these variables can't write its cache on macOS (it would use `~/Library/Caches`).
- **Closing the shell kills everything it started:** its process group and every descendant, including those that
  left the group with `setsid` (on Linux the sandbox's PID namespace does this too).
- **Linux (bubblewrap; Windows through WSL2):** the filesystem is read-only except the agent's directory and temp
  dirs; denied files are covered by `/dev/null` and denied directories by an empty read-only tmpfs (a covered
  path is a mount point, so it can't be moved either), with a re-allowed workspace inside one bound again on top. Whatever must not change under a writable temp dir (the
  workspace root, denied paths) has its topmost directory there bound read-only, and the agent's directory bound
  writable on top: stacked mounts cover files that don't exist yet and block the rename. The shell gets its own PID
  namespace and dies with the agent.
- **The network stays open,** because the agent needs the web and the broker.
- **Fails closed:** with `--sandbox auto` (the default) and no sandbox available (Linux without bubblewrap, native
  Windows), the agent refuses to start, with one line naming what's missing, how to install it, and that
  `--sandbox none` runs without a sandbox. Only that explicit `--sandbox none` runs the shell unsandboxed, and then
  the broker's policy is the only guard.

## The session policy (`policy.py`, `call_view.py`, `token_names.py`)

The policy sits in front of Connect's checks, never instead of them.
- **Modes:** `ask` (the default: every value call is shown, one fact per line, with the session's caps if any, and
  waits for y/N; caps off unless a --max-* flag with a bound is given), `auto` (allowed; Connect holds it to the caps,
  on by default) and `deny` (no caps: nothing is sent).
- **One reader of a call** (`call_view.py`): the prompt, the log's summary and the test against the released Connect
  all use the same `CallView`, read by Connect's rules:
  - the arguments Connect acts on are those of its live tool list, plus the few it takes without listing them, and
    for the script routes the ones the route takes. A tool call's other arguments are shown as ignored, a script's
    as ones OCB doesn't know: the routes publish no list, and a newer Connect may take more. If a tool's list can't be
    read, or doesn't say what it takes, every argument is shown, with a line saying so;
  - amounts are read as Connect reads them on that surface; one it would refuse is shown as given, marked `not a valid
    amount`;
  - calldata with the selector of a `transfer`, `approve` or `transferFrom` is shown as that call, with missing bytes
    read as zeros, as the EVM does. Missing or extra bytes and non-zero address padding get a warning line, and are
    named in the log's summary too: many tokens accept them. Any other call is shown as one OCB can't read, with its
    contract, value, selector and size. Calldata that isn't plain hex is shown as given;
  - a mech request shows the most that can leave the safe: the price limit, and the larger of it and the mech's
    `default_max_payment` for a deposit;
  - the lines always come in the same order, however the agent wrote the call. An argument it left out has no line,
    except what decides the payment: `value` is then shown as 0 (not for a token call), `max_payment` as Connect's
    default, and `auto_deposit` as on;
  - text from the agent, Connect, a list or a token is one line without control characters. In an argument, a
    character that can't be seen is spelled out (`\u200b`), but tabs, line breaks and runs of spaces are one space. A
    long value is cut, with its full length and never inside an address; a valid address, amount or digest always
    fits. At a terminal, long lines are wrapped and indented, and an argument without a label of its own is shown
    behind the word `argument`, so neither a value nor an argument's name can imitate a line.
- **Refused before asking** (in `ask` only): `second-address` (an ignored argument holds an address other than those
  the call acts on), `missing-chain` and `missing-mech`.
- **Token names** (`token_names.py`) are looked up by address: Connect's `known_tokens` in `GET /wallet`, then
  CoinGecko's list for the chain, loaded when a prompt first needs it, kept in memory only. A token's own decimals
  are read beside it, and the prompt waits at most 5 seconds for both (a slower read goes on, and a later prompt uses
  it). A name the token gives itself is never shown.
  Only Connect's table says that a token is a USD stablecoin, so only its tokens get a dollar value. A lookup that
  fails leaves its line out or says so, and warns on stderr, once per cause, without the agent's text or an RPC's URL.
- **An answer belongs to its prompt and its turn** (in `ask` only). Each call carries the turn it arrived in, noted
  before it waits for anything. When a turn ends, however it does, its open prompt closes and its later calls that
  need asking are refused (`turn-ended`), an approved one not yet sent included; repeats don't need asking (see
  *Retries*). On macOS and Linux, input typed before a question, and half a line left when it closes, is thrown away.
- **Nobody answering is not a no:** with no terminal to ask, at end of input (Ctrl-D), after the timeout, or after a
  Ctrl-C at the prompt, the call is refused by its own rule (`no-approver`, `input-closed`, `approval-timeout`,
  `approval-cancelled`), never as "the user declined". The end of a turn waits until its prompt has stopped reading
  stdin, before the REPL reads its next line, so on macOS and Linux there is one reader. On native Windows stdin
  can't be polled: the prompt reads in a thread, which is left waiting when the prompt closes unanswered, so it may take
  the user's next line.
- **Every refusal is one line on screen** (`[blocked] <tool>: <rule>`), and `/cost` counts them.
- **Caps are Connect's, per token, in base units** (`caps.py`; minted into the session token, so the broker counts
  nothing). They are:
  - native coin per transaction and per session (`--max-native-per-tx`, `--max-native-per-session`). One `native`
    figure covers every chain's coin, so the default, `auto`, is $0.10 at the priciest native coin of any chain in
    the table or in `/wallet`. It is never looser than $0.10 on any chain, even one that becomes actionable while
    the token lives, and is tight on Gnosis (a Gnosis-only session raises it);
  - each ERC-20 by address (`--max-token-per-tx`, `--max-token-per-session`; one cap across the chains where the
    address repeats), spend and approvals as the call's intent declares them, and 0 for any token not named once a
    value cap is set;
  - mech payments per request and per session (`--max-mech-payment`, `--max-mech-per-session`, default 1,000,000
    base units: $1.00 of a 6-decimal stablecoin), one figure across payment assets (an 18-decimal mech needs a
    larger one), drawn at each request's declared `max_payment` plus any prepaid top-up.

  Under any value cap Connect wraps the call's intent in `intent.Capped`:
  - the intent gate refuses undeclared spend, recipients and approvals;
  - a call without an intent is held to an implied one (its own native value, to its own target);
  - EOA sends are gated;
  - no ERC-721 or ERC-1155 position may leave the safe (`token-cap-positions`: no staking moves of the service NFT,
    no Uniswap v3 LP transfers).

  None of this applies with caps off. Connect refuses a value-capped token raw digests, so `--allow-sign-message`
  needs caps off. The value-call count of earlier releases is gone: the per-session caps bound the total. The USD
  flags of earlier releases take `inf` only (no cap, with a warning).
- **One deadline per broker call**: an `ask` approval is refused (`approval-timeout`) 10 minutes after its
  prompt is shown; a call queued behind another prompt isn't timed until its own prompt comes up. The time the
  broker holds a command's calls (an approval, an upstream send) is added to that command's deadline, up to a
  10-minute cap: the clock pauses, it never restarts. Every request the broker handles counts as a hold, `GET`
  reads (`/wallet`) included; the hard cap bounds the total. So the agent never sees a
  timeout for a call that is then sent, and the command's own work after it keeps the rest of its budget. A killed
  command's pending calls are refused, and the kill note lists the value calls it already sent (tool, request_id,
  tx hash), those whose answer was lost or was an error that could follow a run (a timeout, a reset, a 5xx, a
  JSON-RPC error other than a protocol one: they may have run; an HTTP 4xx or a JSON-RPC protocol error ran
  nothing, with the exceptions below) and the one being sent at the kill.
  These answers of Connect's are an HTTP 400 or an `isError` result, yet the call is listed: a transaction that was
  mined and reverted (as sent, with its hash); one that "may have been sent", or a mech deposit that "may have landed"
  (as unknown, with its hash); a send Connect's RPC "could not take", which may have failed before the broadcast or in
  it; a failure Connect has no words for; a mech request that was paid for, or may have been;
  and one refused after a deposit for the mech, or the token approval for one, went out, or may have. With
  `auto_deposit` false, that last one is listed only when the answer names a deposit or an approval.
  A call is listed only under the command it arrived under, not one started since (a backgrounded `pearl`).
- **A call OCB can't decide on is refused** (`undecided-call`: reading it or asking about it
  failed, with the place in OCB), logged and reported like any other refusal.
- **Beside an open question OCB prints nothing else** (`screen.py`): the turn's output (the model's text, commands and
  their output, blocked calls) and OCB's warnings are held back until the question closes. In that
  output, and in the errors that end a start or a turn, a character that can't be printed is a space, tabs and line
  breaks aside.
- **Every decision is logged:** each policy decision on a call (read-only passes aside) is an `approval` event in
  the session JSONL: tool, request_id, a short summary in base units, `prompt` (the text as the user saw it, null when
  nobody was asked or asking failed), `allowed`, `by` (`user`, `auto`, `approved-before` or the refusal's rule), `rule` and `wait_s`. An
  allowed call that isn't sent after all (its turn ended, its command was killed) gets a second event that says so.
  An event that can't be written gives a warning on stderr; the decision stands.
  Never access tokens. The agent's note is there only as part of the prompt.
- **Retries** of a call Connect was sent, or may have been, with the same `request_id` and identical arguments pass
  without a new prompt or spend, matching Connect's idempotency; the same id with different arguments is a new call.
  An approval of a call that wasn't sent (no connection to Connect included), or that Connect refused, is forgotten: also
  of a mech request that only left a deposit with the mech, or the token approval for one, and of a send Connect's RPC
  "could not take", because a repeat of these can send or pay again.
  The remembered approvals are kept in memory only, so `--resume` asks again.
- **Refusals name their rule,** and the prompt tells the agent not to work around one (for example by switching
  from the Safe to the EOA).

## Chains (`chains.py`)

Any EVM chain in principle, 9 EVM chains out of the box (Ethereum, Gnosis, Polygon, Arbitrum, Optimism, Base, Celo,
Mode, Robinhood). A value call's chain is the one it names: the prompt takes the native symbol, the price and the
token list from it, and Connect refuses a chain it doesn't have. In `ask`, a mech request must name one. `chains.py` is data only (per
chain: the native symbol, a rough USD price and CoinGecko's name for it), used for the approval prompt's native amounts and
token names, a `connect:` model's budget and the default native cap; on other chains the native coin has a dollar figure only with `--native-usd`. Mech payment
assets are read from the mech itself. A Connect that publishes its own chain list would make the table a fallback.

## Known gaps, and what closes them

| Gap | Bounded today by | Closed by |
|---|---|---|
| The session caps start over when a session is resumed in a new process (Connect counts spend per token) | the per-session caps of each process; the approval mode | a token Connect can hand back to a resumed session |
| Under value caps no NFT position may leave the safe (Connect's `intent.Capped`), so staking moves and LP transfers need caps off | the approval mode (`ask`, caps off by default, asks for each such call) | a per-position cap in Connect |
| Connect can't revoke a token and keeps at most 64 live per parent | short expiries (a `-p` turn: its deadline plus 10 minutes); a short-lived first pair | a revoke in Connect |
| The model's own mech calls carry no Connect mech cap (Connect draws `max_payment`, not the charge) | the model budget, enforced by the harness; a token without `tx` | a Connect cap drawn at the charge |
| The guardrail ships as `unrestricted` | the broker's policy | a whitelist default, measured in OnchainBench; it first needs a Connect where the whitelist can be turned on again |

## Threat model

| Threat | A harness on Connect today | olas-ocb-agent |
|---|---|---|
| Injected text tells the agent to send funds | the model must refuse; the guardrail may block | the model must refuse; **plus** the broker asks (`ask`) or Connect caps the session token (`auto`, or `ask` with a --max-* flag with a bound); plus the guardrail |
| The agent reads the token and calls the signer directly | possible from any script (`signer_client.py` does it by design) | blocked by the sandbox; the shim token reaches only the broker |
| The agent reads key files | they're encrypted; the password isn't on disk for the agent | blocked by the sandbox as well |
| A lost response, then a double spend | Connect's idempotency via `request_id` | the same, and the broker recognises the retry |
| Runaway spend on model calls | n/a (subscription) | the model budget; the mech refuses above what remains |
| The agent writes outside the workspace | allowed, subject to the harness's permission prompts | blocked by the sandbox |
| The agent rewrites the workspace brief or skills for the next session | allowed | blocked by the sandbox (writes go to `<workspace>/ocb-agent/` only) |
| The agent edits its session file to reset the model budget for `--resume` | n/a | the session directory is outside the workspace and unreadable and unwritable in the sandbox |

## Dependencies

Standard library only, apart from the optional
`litellm` extra (bring-your-own-key); the default `connect:` model's client is `urllib`. A Quint model of the
policy, spend across crashes and the marketplace nonce is in [../quint/](../quint/README.md).
