"""`pearl`: Connect's MCP tools as a shell command, for bash-only agents.

    pearl tools                         list tools
    pearl help <tool>                   a tool's description and parameters
    pearl <tool> '{"json": "args"}'     call with JSON arguments
    pearl <tool> key=value ...          call with key=value (or --key value) arguments; values parsed as JSON
                                        when they can be. Unknown or missing parameters are refused.
    pearl <tool> ... --reason '<why>'   one line on why you make this call: the user sees it when asked to approve
                                        (not a tool argument)
    pearl safe_transaction --payload <id>
                                        send exactly the call that preflight_transaction checked (it prints the
                                        payload id); an argument that differs from it is refused

Finds the server through the nearest .mcp.json (cwd upwards), like signer_client.py.
"""

from __future__ import annotations

import contextlib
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


PAYLOAD_KEYS = ("chain", "target", "value", "data")  # what preflight_transaction checks and safe_transaction sends


def _payload_dir() -> Path:
    """The user's own cache (in a session, the agent's: the harness sets XDG_CACHE_HOME), never a shared temp dir."""
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "pearl-payloads"


def _payload_id(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def save_payload(args: dict) -> str:
    """Keep the call a preflight checked; its id is the sha256 of its content."""
    payload = {k: args[k] for k in PAYLOAD_KEYS if k in args}
    pid, d = _payload_id(payload), _payload_dir()
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    d.chmod(0o700)  # also when it already existed
    (d / f"{pid}.json").write_text(json.dumps(payload))
    return pid


def load_payload(pid: str, args: dict) -> dict:
    """args with the preflighted call `pid` in them. Refused: an unknown id, a payload changed since (its content
    no longer hashes to its id), and an argument that differs from what the preflight checked."""
    payload = None
    if re.fullmatch("[0-9a-f]{64}", pid):  # an id, never a path
        with contextlib.suppress(OSError, ValueError):
            payload = json.loads((_payload_dir() / f"{pid}.json").read_text())
    if not isinstance(payload, dict) or _payload_id(payload) != pid:
        raise ValueError(f"no preflighted payload {pid!r}: run preflight_transaction again and use the id it prints")
    differ = [k for k in PAYLOAD_KEYS if k in args and args[k] != payload.get(k)]
    if differ:
        raise ValueError(f"{', '.join(differ)} differ from preflighted payload {pid}: not sent (send it unchanged)")
    return {**args, **payload}


def check_args(tool: dict, args: dict) -> None:
    """Refuse keys the tool doesn't take (a misspelt cap would otherwise be silently dropped)."""
    import difflib

    props = (tool.get("inputSchema") or {}).get("properties") or {}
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
        if cmd == "help":
            tools = {t["name"]: t for t in client.list_tools()}
            if not rest or rest[0] not in tools:
                print(f"unknown tool; available: {', '.join(sorted(tools))}", file=sys.stderr)
                return 2
            t = tools[rest[0]]
            print(t.get("description", ""))
            print("\nparameters:", json.dumps(t.get("inputSchema", {}), indent=2))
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
            args = load_payload(payload, args)
        check_args(tools[cmd], args)
        res = client.call_tool_raw(cmd, args, {"reason": reason} if reason else None)
        from olas_ocb_agent.connect_client import decode_tool_result

        value = decode_tool_result(res)
        text = value if isinstance(value, str) else json.dumps(value, indent=2)
        if res.get("isError"):
            print(f"error: {text}", file=sys.stderr)
            return 1
        print(text)
        permitted = isinstance(value, dict) and value.get("permitted") is True  # a refused call: nothing to send
        if cmd == "preflight_transaction" and permitted and args.get("via_safe", True) is not False:
            pid = save_payload(args)
            print(f"payload_id: {pid} (send exactly it: pearl safe_transaction --payload {pid})", file=sys.stderr)
        return 0
    except (ConnectError, OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
