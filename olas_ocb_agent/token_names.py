"""What a token is called, looked up by its address: never the name the token gives itself.

Connect's own table comes first (`known_tokens` in its GET /wallet), then CoinGecko's public list for the chain. Both
are kept in memory only. A chain's whole list is downloaded, so the request says nothing about the token.
"""

from __future__ import annotations

import http.client
import json
import sys
import threading
import time
import urllib.request
from collections.abc import Callable
from dataclasses import replace

from . import __version__
from .call_view import TokenName, clean_cut, is_address
from .chains import OLAS_EVM_CHAINS
from .connect_client import NO_REDIRECTS

LISTS_URL = "https://tokens.coingecko.com/{slug}/all.json"
LOOKUP_WAIT_S = 5.0  # how long a prompt waits for a token's name and decimals
DOWNLOAD_S = 120.0  # how long a list's download may take: a later prompt finds it done
STALLED_S = 10.0  # how long a read may go without an answer: a dead connection makes way for a new one
MAX_BYTES = 10 * 1024 * 1024
DECIMALS = "0x313ce567"  # decimals()
SYMBOL = "0x95d89b41"  # symbol()
MAX_DECIMALS = 77  # 10**77 is the largest power of ten in a uint256
AGENT = "olas-ocb-agent"


# what a failed read can raise besides Connect's own ConnectError; the last three: JSON of another shape
READ_ERRORS = (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, AttributeError)


class RpcError(ValueError):
    """An RPC's error answer: only its code, since its message may quote anything."""

    def __init__(self, code):
        super().__init__("the RPC answered with an error")
        self.code = code


class Warnings:
    """Failed lookups on stderr, one line per cause."""

    def __init__(self):
        self._said: set[str] = set()

    def __call__(self, what: str, why: Exception | str) -> None:
        # an exception's text may quote the call, or an RPC's URL, which can hold a key; its number (an HTTP status, an
        # RPC's error code) can't
        code = getattr(why, "code", None)
        text = why if isinstance(why, str) else type(why).__name__ + (f" {code}" if isinstance(code, int) else "")
        line = f"ocb-agent: warning: couldn't read {clean_cut(what)} ({clean_cut(text)})"
        if line not in self._said:
            self._said.add(line)
            print(line, file=sys.stderr)


def fetch_list(slug: str) -> bytes:
    """A chain's list, as sent; ValueError or OSError when it is too large, too slow or not there."""
    req = urllib.request.Request(LISTS_URL.format(slug=slug), headers={"User-Agent": AGENT})
    with NO_REDIRECTS.open(req, timeout=STALLED_S) as r:
        return _body(r, DOWNLOAD_S)


def _body(r, seconds: float) -> bytes:
    """An answer's body, bounded in size and in time as a whole: a socket's timeout only bounds each step."""
    end, chunks, size = time.monotonic() + seconds, [], 0
    while chunk := r.read1(65536):
        chunks.append(chunk)
        size += len(chunk)
        if size > MAX_BYTES:
            raise ValueError(f"the answer is over {MAX_BYTES} bytes")
        if time.monotonic() > end:
            raise TimeoutError("the answer took too long")
    return b"".join(chunks)


def parse_list(raw: bytes) -> dict[str, TokenName]:
    """A list's tokens by lowercase address; a malformed entry is left out. ValueError when none is left."""
    entries = json.loads(raw)["tokens"]
    tokens = {e["address"].lower(): t for e in entries if isinstance(e, dict) and (t := _entry(e.get("address"), e))}
    if not tokens:
        raise ValueError("the token list names no token")
    return tokens


def _entry(address, e, marks_stables: bool = False) -> TokenName | None:
    """A table's or a list's entry as a listed token, or None when it is malformed."""
    if not (is_address(address) and isinstance(e, dict)):
        return None
    symbol, name, decimals = (e.get(k) for k in ("symbol", "name", "decimals"))
    if not all(isinstance(s, str) and s.strip() for s in (symbol, name)) or not _valid_decimals(decimals):
        return None
    if marks_stables and not isinstance(e.get("usd_stable"), bool):
        return None
    return TokenName("listed", address, symbol, name, decimals, marks_stables and e["usd_stable"])


def _valid_decimals(n) -> bool:
    return isinstance(n, int) and not isinstance(n, bool) and 0 <= n <= MAX_DECIMALS


def known_table(entry) -> dict[str, TokenName]:
    """Connect's `known_tokens` of one chain of GET /wallet, by lowercase address."""
    table = entry.get("known_tokens") if isinstance(entry, dict) else None
    if not isinstance(table, dict):
        return {}
    return {a.lower(): t for a, e in table.items() if (t := _entry(a, e, marks_stables=True))}


class TokenNames:
    """(chain, address) -> TokenName. chains: GET /wallet's `chains` at the session's start."""

    def __init__(self, chains: dict, fetch=fetch_list, wait: float = LOOKUP_WAIT_S, warn: Warnings | None = None):
        self._chains, self._fetch, self._wait = {c.lower(): e for c, e in chains.items()}, fetch, wait
        self._warn = warn or Warnings()
        self._known = {c: known_table(e) for c, e in self._chains.items()}
        # by a list's slug, or a token's (chain, address):
        self._read: dict = {}
        self._reading: dict[object, threading.Thread] = {}
        self._failed: dict[object, Exception] = {}  # why the last read failed, until it is said

    def __call__(self, chain: str, address: str) -> TokenName:
        chain, key = chain.lower(), address.lower()
        slug = info.token_list if (info := OLAS_EVM_CHAINS.get(chain)) else None
        if listed := self._known.get(chain, {}).get(key) or self._read.get(slug, {}).get(key):
            return replace(listed, address=address)  # as the call gives it
        end = time.monotonic() + self._wait  # one wait for both reads, so they run side by side
        if has_rpc := chain in self._chains:  # any other name is only the agent's text
            self._start((chain, key), lambda: read_decimals(self._chains[chain]["rpc"], address, STALLED_S))
        tokens = self._list(slug, end) if slug else None
        if listed := (tokens or {}).get(key):
            return replace(listed, address=address)
        what = f"a token's decimals through the RPC of {chain}"
        decimals = self._result((chain, key), what, end) if has_rpc else None
        return TokenName("unchecked" if tokens is None else "unlisted", address, decimals=decimals)

    def _list(self, slug: str, end: float) -> dict[str, TokenName] | None:
        """A chain's list, as `_result` gives it."""
        self._start(slug, lambda: parse_list(self._fetch(slug)))
        return self._result(slug, f"CoinGecko's token list for {slug}", end, lambda e: f"{type(e).__name__}: {e}")

    def _start(self, key, read: Callable) -> None:
        """Reads in a thread, so that a prompt can stop waiting for it; once, unless it failed."""
        thread = self._reading.get(key)
        if key not in self._read and (thread is None or not thread.is_alive()):
            thread = self._reading[key] = threading.Thread(target=self._run, args=(key, read), daemon=True)
            thread.start()

    def _run(self, key, read: Callable) -> None:
        try:
            self._read[key] = read()
            self._failed.pop(key, None)  # an earlier read's
        except Exception as e:  # noqa: BLE001 - down, slow, too large or of another shape: the prompt shows it
            self._failed[key] = e

    def _result(self, key, what: str, end: float, why: Callable = lambda e: e):
        """What was read, None when it failed or isn't here by `end`, with a warning."""
        thread = self._reading[key]
        thread.join(max(0, end - time.monotonic()))
        if e := self._failed.pop(key, None):  # said here, before the prompt is up, not from the read's thread
            self._warn(what, why(e))
        if thread.is_alive():
            self._warn(what, f"not here after {self._wait:g} seconds; still being read")
        return self._read.get(key)


def eth_call(rpc: str, to: str, data: str, timeout: float) -> str:
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "eth_call", "params": [{"to": to, "data": data}, "latest"]})
    headers = {"Content-Type": "application/json", "User-Agent": f"{AGENT}/{__version__}"}
    req = urllib.request.Request(rpc, data=body.encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:  # nosec B310 - the chain RPC Connect reports
        answer = json.loads(_body(r, timeout))
    if isinstance(answer.get("error"), dict):
        raise RpcError(answer["error"].get("code"))
    return answer["result"]


def read_decimals(rpc: str, token: str, timeout: float) -> int:
    """A token's own decimals(); one of READ_ERRORS when they can't be read or can't be right."""
    n = int(eth_call(rpc, token, DECIMALS, timeout), 16)
    if not _valid_decimals(n):
        raise ValueError("decimals out of range")
    return n
