"""`pearl`: Connect's MCP tools as a shell command, for bash-only agents.

    pearl tools                         list tools
    pearl help <tool>                   a tool's description and parameters
    pearl <tool> '{"json": "args"}'     call with JSON arguments
    pearl <tool> key=value ...          call with key=value (or --key value) arguments; values parsed as JSON
                                        when they can be. Unknown or missing parameters are refused.
    pearl <tool> ... --reason '<why>'   one line on why you make this call: the user sees it when asked to approve
                                        (not a tool argument)
    pearl safe_transaction <args> --payload <id>
                                        send the call that preflight_transaction checked, with the payload_id it
                                        answered: Connect refuses it if it differs from the checked call

Finds the server through the nearest .mcp.json (cwd upwards), like signer_client.py.
"""

from __future__ import annotations

import json
import os
import sys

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
# preflight checked (Connect refuses a send that differs from it, before signing)
UNLISTED = {"safe_transaction": ("payload_id",)}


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
            args["payload_id"] = payload
        check_args(tools[cmd], args)
        res = client.call_tool_raw(cmd, args, {"reason": reason} if reason else None)
        from olas_ocb_agent.connect_client import decode_tool_result

        value = decode_tool_result(res)
        text = value if isinstance(value, str) else json.dumps(value, indent=2)
        if res.get("isError"):
            print(f"error: {text}", file=sys.stderr)
            return 1
        print(text)
        pid = value.get("payload_id") if isinstance(value, dict) and value.get("permitted") is True else None
        if cmd == "preflight_transaction" and isinstance(pid, str) and pid:  # Connect answers one for a safe call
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
