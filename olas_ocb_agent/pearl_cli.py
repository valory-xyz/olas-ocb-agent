"""`pearl`: Connect's MCP tools as a shell command, for bash-only agents.

    pearl tools                         list tools
    pearl help <tool> [<tool> ...]      the tools' descriptions and parameters
    pearl <tool> '{"json": "args"}'     call with JSON arguments
    pearl <tool> key=value ...          call with key=value (or --key value) arguments; values parsed as JSON
                                        when they can be. Unknown or missing parameters are refused.
    pearl <tool> ... --reason '<why>'   one line on why you make this call: the user sees it when asked to approve
                                        (not a tool argument)
    pearl safe_transaction <args> --payload <id>
                                        send the call that preflight_transaction checked, with the payload_id it
                                        printed: refused here unless this session's preflight printed that id and
                                        chain, target, value, data and operation match the checked call (which is
                                        what is sent); Connect, where its payload ids are on, checks it as well

Finds the server through $OCB_MCP_CONFIG (this session's broker config, set by the harness), else the nearest
.mcp.json (cwd upwards), like signer_client.py.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from olas_ocb_agent.connect_client import ConnectClient, ConnectError


def _value(v: str):
    try:
        return json.loads(v)
    except ValueError:
        return v


def parse_args(argv: list[str]) -> dict:
    """One JSON object, or key=value / --key=value / --key value pairs."""
    if len(argv) == 1 and argv[0].lstrip().startswith("{"):
        return json.loads(argv[0])
    out, i = {}, 0
    while i < len(argv):
        a = argv[i]
        if a.startswith("--") and "=" not in a:
            if i + 1 >= len(argv):
                raise ValueError(f"{a} needs a value")
            out[a[2:].replace("-", "_")] = _value(argv[i + 1])
            i += 2
            continue
        if "=" not in a:
            raise ValueError(f"expected key=value or one JSON object, got {a!r}")
        k, v = a.split("=", 1)
        out[k.lstrip("-").replace("-", "_")] = _value(v)
        i += 1
    return out


def pop_flag(argv: list[str], flag: str) -> tuple[list[str], str | None]:
    """The arguments without `<flag> <text>` / `<flag>=<text>`, and that text (the last one given)."""
    out, text, i = [], None, 0
    while i < len(argv):
        a = argv[i]
        if a == flag and i + 1 < len(argv):
            text, i = argv[i + 1], i + 2
        elif a.startswith(flag + "="):
            text, i = a.split("=", 1)[1], i + 1
        else:
            out.append(a)
            i += 1
    return out, text


# arguments Connect takes but doesn't list: safe_transaction's payload_id binds the send to the call a permitted
# preflight checked (Connect refuses a send that differs from it, before signing, where its payload ids are on)
UNLISTED = {"safe_transaction": ("payload_id",)}
# what preflight_transaction checks and safe_transaction sends
PAYLOAD_KEYS = ("chain", "target", "value", "data", "operation")
PAYLOADS_ENV = "OCB_PAYLOADS"  # the harness's per-session directory of the payload ids its preflights printed


def _payload_dir() -> Path:
    """This session's record (the harness sets OCB_PAYLOADS); outside a session, the user's own cache, never a
    shared temp dir."""
    if os.environ.get(PAYLOADS_ENV):
        return Path(os.environ[PAYLOADS_ENV])
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "pearl-payloads"


def _payload_file(pid: str) -> Path | None:
    return _payload_dir() / f"{pid}.json" if re.fullmatch(r"[0-9A-Za-z_-]{1,128}", pid) else None  # an id, no path


def local_payload_id(args: dict) -> str:
    """The id of a checked call when Connect answers none (its payload ids off, or an older Connect): local only,
    never sent to Connect."""
    call = {k: args[k] for k in PAYLOAD_KEYS if k in args}
    return "local-" + hashlib.sha256(json.dumps(call, sort_keys=True).encode()).hexdigest()


def save_payload(pid: str, args: dict, connect: bool = True) -> None:
    """Keep the call a permitted preflight checked under its payload id (`connect`: the id is Connect's, sent with the
    call; else a local one). Written whole or not at all."""
    path = _payload_file(pid)
    if path is None:
        raise ValueError(f"Connect answered an unusable payload_id {pid!r}")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.parent.chmod(0o700)  # also when it already existed
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"call": {k: args[k] for k in PAYLOAD_KEYS if k in args}, "connect": connect}))
    os.replace(tmp, path)


def load_payload(pid: str, args: dict) -> dict:
    """args as the preflight `pid` checked them, refused here, before anything reaches Connect: an id no preflight of
    this session printed, and a call field (PAYLOAD_KEYS) that differs from the checked call. The id goes to Connect
    only when Connect issued it; Connect's own binding is then the second check."""
    path = _payload_file(str(pid))
    try:
        if path is None:
            raise FileNotFoundError(pid)
        record = json.loads(path.read_text())
    except FileNotFoundError:
        raise ValueError(
            f"no preflight of this session printed payload_id {pid!r}: not sent (run preflight_transaction on the call "
            "and use the id it prints)"
        ) from None
    except (OSError, ValueError) as e:
        raise ValueError(f"the record of payload_id {pid!r} can't be read ({e}): not sent (preflight again)") from None
    call = record.get("call") if isinstance(record, dict) else None
    if not isinstance(call, dict):
        raise ValueError(f"the record of payload_id {pid!r} can't be read (not a checked call): not sent")
    differ = [k for k in PAYLOAD_KEYS if k in args and args[k] != call.get(k)]
    if differ:
        raise ValueError(
            f"{', '.join(differ)} differ from the call preflight {pid} checked: not sent (send it unchanged, or "
            "preflight the call you mean to send)"
        )
    sent = {k: v for k, v in args.items() if k != "payload_id"} | call
    return sent | {"payload_id": pid} if record.get("connect") is not False else sent


def check_args(tool: dict, args: dict) -> None:
    """Refuse keys the tool doesn't take (a misspelt cap would otherwise be silently dropped)."""
    import difflib

    props = (tool.get("inputSchema") or {}).get("properties") or {}
    props = [*props, *UNLISTED.get(tool["name"], ())]
    unknown = [k for k in args if k not in props]
    if unknown:

        def near(k):
            m = [p for p in props if k in p or p in k] or difflib.get_close_matches(k, props, 1)
            return f"{k} (did you mean {m[0]}?)" if m else k

        hints = [near(k) for k in unknown]
        raise ValueError(f"{tool['name']} does not take: {', '.join(hints)}. Parameters: {', '.join(props)}")
    missing = [k for k in (tool.get("inputSchema") or {}).get("required") or [] if k not in args]
    if missing:
        raise ValueError(f"{tool['name']} needs: {', '.join(missing)}")


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 0
    try:
        client = ConnectClient.from_mcp_json()
        cmd, rest = argv[0], argv[1:]
        if cmd == "tools":
            for t in client.list_tools():
                first = (t.get("description") or "").strip().splitlines()
                print(f"{t['name']:24} {first[0] if first else ''}")
            return 0
        if cmd == "help":  # one or more tools in one call
            tools = {t["name"]: t for t in client.list_tools()}
            rest = list(dict.fromkeys(rest))  # each tool once
            unknown = [n for n in rest if n not in tools]
            for i, name in enumerate(n for n in rest if n in tools):
                t = tools[name]
                if len(rest) > 1:  # several: each under its name
                    print(f"{'' if i == 0 else chr(10)}== {name} ==")
                print(t.get("description", ""))
                print("\nparameters:", json.dumps(t.get("inputSchema", {}), indent=2))
            if not rest or unknown:
                what = f"unknown tool {', '.join(map(repr, unknown))}" if unknown else "name a tool"
                print(f"{what}; available: {', '.join(sorted(tools))}", file=sys.stderr)
                return 2
            return 0
        tools = {t["name"]: t for t in client.list_tools()}
        if cmd not in tools:
            print(f"error: unknown tool {cmd!r}; available: {', '.join(sorted(tools))}", file=sys.stderr)
            return 2
        rest, reason = pop_flag(rest, "--reason")
        rest, payload = pop_flag(rest, "--payload")
        args = parse_args(rest)
        if payload is not None:
            if cmd != "safe_transaction":
                raise ValueError("--payload is for safe_transaction (the safe call preflight_transaction checked)")
            args["payload_id"] = payload
        if cmd == "safe_transaction" and "payload_id" in args:  # `--payload` or `payload_id=`: checked here first
            args = load_payload(args["payload_id"], args)
        check_args(tools[cmd], args)
        res = client.call_tool_raw(cmd, args, {"reason": reason} if reason else None)
        from olas_ocb_agent.connect_client import decode_tool_result

        value = decode_tool_result(res)
        text = value if isinstance(value, str) else json.dumps(value, indent=2)
        if res.get("isError"):
            print(f"error: {text}", file=sys.stderr)
            return 1
        print(text)
        permitted = isinstance(value, dict) and value.get("permitted") is True
        if cmd == "preflight_transaction" and permitted and args.get("via_safe", True) is not False:  # a safe call
            pid, connect = value.get("payload_id"), True
            if not (isinstance(pid, str) and pid):  # Connect issued none (its payload ids off): the local check only
                pid, connect = local_payload_id(args), False
            save_payload(pid, args, connect)
            print(
                f"payload_id: {pid} (send the same call with it: pearl safe_transaction <the same arguments> "
                f"--payload {pid})",
                file=sys.stderr,
            )
        return 0
    except (ConnectError, OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
