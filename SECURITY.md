# Security policy

olas-ocb-agent runs an AI agent next to a wallet. If you find a way to get around its protections, please tell us
privately first.

## Reporting a vulnerability

Report it through GitHub's **private vulnerability reporting** on this repository: the *Security* tab, then
*Report a vulnerability* ([direct link](https://github.com/valory-xyz/olas-ocb-agent/security/advisories/new)).
Don't open a public issue or pull request, and don't post details elsewhere until a fix is released.

Please include the version (`ocb-agent --version`), your OS, the command you ran, and the steps or a proof of concept.
Remove keys, tokens and anything from `.mcp.json` first. Valory maintainers acknowledge the report and keep you
informed while they work on a fix.

Only the latest release is supported with security fixes.

## In scope

- **The sandbox** (`olas_ocb_agent/sandbox.py`: Seatbelt on macOS, bubblewrap on Linux): the agent's shell reading
  what it's denied (keys, the real Connect token, session files, other services under `~/.operate`) or writing
  outside its own directory, including the workspace brief and skills; or using what it's refused, for example local
  (Unix) sockets, signals to processes outside the sandbox or other terminals. [docs/DESIGN.md](docs/DESIGN.md#the-sandbox-sandboxpy)
  describes the sandbox on each system.
- **The broker and its policy** (`broker.py`, `policy.py`): a call that moves funds or signs without the approval
  the session's `--approval` mode requires; a call that reaches Connect with the workspace token instead of the
  session's scoped token while caps are on, a session that starts with caps on and no scoped token, or caps off in
  `--approval auto` without `--no-caps` (caps are off by default only in `ask`, where each value call is approved,
  and in `deny`); the model
  budget exceeded, or its spend not counted across a crash or a `--resume`.
- **Key and secret handling:** a private key, the Connect token or a provider API key reaching the agent, the model,
  a session file or the output (`--output json`'s `error_detail` included).
- **Skill trust** (`skill_trust.py`): an untrusted `SKILL.md` that the agent is told to follow as instructions, or
  an agent that can trust a skill for itself.
- **`install.sh`:** running anything unpinned or unchecked, or replacing an executable that isn't olas-ocb-agent's.

## Out of scope

- What a model chooses to do within the caps and approvals you set (for example `--approval auto` with high caps,
  or `--no-caps`). The caps themselves are enforced by Connect on the session token: a cap Connect fails to hold
  is a Connect bug (see below). So are the limits Connect adds under any value cap (its `intent.Capped`): calls held
  to their declared intent, EOA sends gated, and no ERC-721 or ERC-1155 position (a staked service NFT, a Uniswap v3
  LP position) leaving the safe. They apply only with caps on.
- **The session caps start over in each new process.** This is a documented limit. Connect counts spend per token,
  and a process mints its own tokens. So a session resumed with `--resume`, and each headless `-p` turn of a
  multi-turn run, gets the full caps again; across N processes the total can reach N times the caps. Approvals and
  the model budget do carry over. If you need a total across processes, set the caps per process with that in mind,
  or use `--approval ask`.
- Runs with `--sandbox none`, where there is no sandbox (the default `--sandbox auto` refuses to start where none is
  available, e.g. native Windows or Linux without bubblewrap).
- Bugs in Pearl Connect, the mech marketplace or a model provider: report those to their
  maintainers (for Valory's own services, the same private channel here is fine and we will pass it on).
