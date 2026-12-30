"""Minimal client for the Pearl Connect server (MCP over streamable HTTP, plus its REST routes).

Used by the broker (upstream to the real connect server), the `pearl` CLI (to the
broker, via the shim .mcp.json) and the runtime's setup (wallet, tool list, token
mint). Stdlib only, so it runs inside any sandbox.
"""

from __future__ import annotations

import json
import os
import socket
import stat
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from . import __version__


class ConnectError(RuntimeError):
    """A refusal or failure reported by the server (HTTP error or JSON-RPC/tool error). `code` is the JSON-RPC error
    code, for a JSON-RPC error; `unsent` when the call itself never left."""

    def __init__(self, *args, code=None, unsent: bool = False):
        super().__init__(*args)
        self.code, self.unsent = code, unsent


# the failures that prove an attempt never reached Connect: the connection was refused, or the host name didn't
# resolve. urllib raises both (as a URLError's reason) before a byte of the request is written.
NEVER_SENT = (ConnectionRefusedError, socket.gaierror)


def never_sent(e: BaseException | None) -> bool:
    """Whether a failed attempt never reached Connect: a refused connection or an unresolved host name, before
    anything was written. Anything else may have come after payment: a timeout, a reset, a connection dropped or an
    answer cut short, an unreadable answer, and any HTTP error status (an answer of Connect's, read on its own)."""
    if e is None or isinstance(e, urllib.error.HTTPError):
        return False
    reason = e.reason if isinstance(e, urllib.error.URLError) else e
    return isinstance(reason, NEVER_SENT)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A 3xx stays an error status: urllib would resend the request (a POST as a GET) with the bearer token to any
    host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


NO_REDIRECTS = urllib.request.build_opener(_NoRedirect)  # every call to Connect goes through it


# The path of this session's broker config (the shim .mcp.json), set in the agent's shell and by the `pearl`
# wrapper: tools and skills should read it before walking up from the cwd. A stable interface: Connect's skill
# scripts read it too.
SHIM_ENV = "OCB_MCP_CONFIG"


def _entry(path: Path, server: str) -> tuple[str, str]:
    entry = json.loads(path.read_text())["mcpServers"][server]
    token = entry.get("headers", {}).get("Authorization", "").removeprefix("Bearer ")
    return entry["url"], token


def find_mcp_config(start: str | os.PathLike | None = None, server: str = "pearl-connect") -> tuple[str, str]:
    """The (url, token) of the first .mcp.json from `start` upwards. Without a `start`, the file $OCB_MCP_CONFIG
    names is the config (this session's shim, wherever the cwd is; missing, an error), else the walk from the cwd.

    Same discovery as Connect's signer_client.py, so a shim .mcp.json in the agent's directory shadows the real one
    in the workspace root. Without a `start` (`pearl` in the sandbox), a config the sandbox closes (the workspace
    root's .mcp.json is denied) is passed over. With one (the harness reading the workspace's config), an unreadable
    config is an error: never a parent's, which could be another Connect with another token.
    """
    if start is None and (shim := os.environ.get(SHIM_ENV)):
        try:  # set, it is the only config: never a walk to another one, with another token
            return _entry(Path(shim), server)
        except FileNotFoundError:
            raise FileNotFoundError(f"${SHIM_ENV} names {shim}, which is not there (did the session end?)") from None
    here = Path(start or os.getcwd()).resolve()
    denied = []
    for candidate in [here, *here.parents]:
        path = candidate / ".mcp.json"
        try:  # stat, not is_file(): since Python 3.14 is_file() swallows a PermissionError
            if stat.S_ISREG(path.stat().st_mode):
                return _entry(path, server)
        except FileNotFoundError:
            continue
        except PermissionError:  # closed to this process (the sandbox): keep looking, in the sandbox only
            if start is not None:
                raise
            denied.append(str(path))
    why = f" ({', '.join(denied)} not readable here)" if denied else ""
    raise FileNotFoundError(f".mcp.json not found in cwd or parents{why}")


def base_url_of(mcp_url: str) -> str:
    """http://127.0.0.1:8716/mcp/ -> http://127.0.0.1:8716 (where the REST routes live)."""
    url = mcp_url.rstrip("/")
    return url[: -len("/mcp")] if url.endswith("/mcp") else url


def expired(expires_at: float | None, now: float) -> str | None:
    """Connect's refusal of a token past its `expires_at` (unix seconds), worded as Connect words it, for a call
    refused here instead of being sent; None while the token lives (or has no expiry)."""
    if expires_at is None or now < expires_at:
        return None
    until = datetime.fromtimestamp(expires_at, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"rule 'token-expired': the session token expired at {until} (not sent to Connect)"


class ConnectClient:
    clock = staticmethod(time.time)  # tests replace it

    def __init__(self, mcp_url: str, token: str, timeout: float = 960.0, expires_at: float | None = None):
        self.mcp_url = mcp_url if mcp_url.endswith("/") else mcp_url + "/"
        self.base_url = base_url_of(mcp_url)
        self.token = token
        self.timeout = timeout
        # the token's expiry, when the harness minted it: past it, calls are refused here, since Connect would only
        # answer them with a bare 401, each counted toward its limit on failed authentications
        self.expires_at = expires_at
        self.session_id: str | None = None
        self._next_id = 0
        self._initialized = False

    @classmethod
    def from_mcp_json(cls, start=None) -> ConnectClient:
        return cls(*find_mcp_config(start))

    # ---- HTTP plumbing -------------------------------------------------
    def _headers(self) -> dict:
        h = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "Authorization": f"Bearer {self.token}",
        }
        if self.session_id:
            h["Mcp-Session-Id"] = self.session_id
        return h

    def _http(self, url: str, payload: dict | None, method: str = "POST") -> tuple[int, dict, str]:
        if refusal := expired(self.expires_at, self.clock()):
            raise ConnectError(refusal, unsent=True)
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(url, data=data, headers=self._headers(), method=method)
        try:
            with NO_REDIRECTS.open(req, timeout=self.timeout) as resp:  # nosec B310 - local URL
                return resp.status, dict(resp.headers), resp.read().decode()
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")
            try:
                detail = json.loads(body).get("detail", body)
            except (ValueError, AttributeError):
                detail = body
            raise ConnectError(f"HTTP {e.code}: {detail}") from None
        except OSError as e:  # refused, reset, timed out: the connect server isn't reachable
            raise ConnectError(f"connect server unreachable: {e}", unsent=never_sent(e)) from None

    @staticmethod
    def _parse_rpc_body(headers: dict, body: str) -> dict | None:
        ctype = {k.lower(): v for k, v in headers.items()}.get("content-type", "")
        if not body.strip():
            return None
        if "text/event-stream" in ctype:
            last = None
            for line in body.splitlines():
                if line.startswith("data:"):
                    chunk = line[5:].strip()
                    if chunk:
                        msg = json.loads(chunk)
                        if "result" in msg or "error" in msg:
                            last = msg
            return last
        return json.loads(body)

    def _rpc(self, method: str, params: dict | None = None, notify: bool = False) -> dict | None:
        payload = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        if not notify:
            self._next_id += 1
            payload["id"] = self._next_id
        _status, headers, body = self._http(self.mcp_url, payload)
        sid = {k.lower(): v for k, v in headers.items()}.get("mcp-session-id")
        if sid:
            self.session_id = sid
        if notify:
            return None
        msg = self._parse_rpc_body(headers, body)
        if msg is None:
            raise ConnectError(f"empty response to {method}")
        if "error" in msg:
            err = msg["error"]
            raise ConnectError(f"{method}: {err.get('message', err)}", code=err.get("code"))
        return msg["result"]

    # ---- MCP -----------------------------------------------------------
    def initialize(self) -> None:
        if self._initialized:
            return
        self._rpc(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "olas-ocb-agent", "version": __version__},
            },
        )
        self._rpc("notifications/initialized", notify=True)
        self._initialized = True

    def list_tools(self) -> list[dict]:
        self.initialize()
        return self._rpc("tools/list", {})["tools"]

    def call_tool_raw(self, name: str, arguments: dict, meta: dict | None = None) -> dict:
        """Return the MCP CallToolResult as-is (content, isError, structuredContent). meta goes in the request's
        `_meta`, outside the tool's arguments (the `pearl` CLI's reason for the broker)."""
        try:
            self.initialize()
        except ConnectError as e:
            e.unsent = True
            raise
        except ValueError as e:  # its answer isn't JSON
            raise ConnectError(f"initialize: {e}", unsent=True) from e
        params = {"name": name, "arguments": arguments}
        if meta:
            params["_meta"] = meta
        return self._rpc("tools/call", params)

    def call_tool(self, name: str, arguments: dict | None = None):
        """Call a tool and decode its result; raise ConnectError if the tool reports an error."""
        res = self.call_tool_raw(name, arguments or {})
        value = decode_tool_result(res)
        if res.get("isError"):
            raise ConnectError(value if isinstance(value, str) else json.dumps(value))
        return value

    # ---- REST (signer_client.py routes) ----------------------------------
    def rest(self, method: str, path: str, payload: dict | None = None) -> dict:
        _, _, body = self._http(self.base_url + path, payload, method=method)
        return json.loads(body) if body.strip() else {}


def decode_tool_result(res: dict):
    if "structuredContent" in res and res["structuredContent"] is not None:
        return res["structuredContent"]
    texts = [c.get("text", "") for c in res.get("content", []) if c.get("type") == "text"]
    text = "\n".join(texts)
    try:
        return json.loads(text)
    except ValueError:
        return text
