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
from dataclasses import replace

from . import __version__
from .call_view import TokenName, clean_reason, is_address
from .chains import OLAS_EVM_CHAINS
from .connect_client import NO_REDIRECTS

LISTS_URL = "https://tokens.coingecko.com/{slug}/all.json"
LIST_WAIT_S = 5.0  # how long a prompt waits for a list
DOWNLOAD_S = 120.0  # how long its download may take: a later prompt finds it done
STALLED_S = 10.0  # how long the download may go without an answer: a dead connection makes way for a new one
LIST_MAX_BYTES = 10 * 1024 * 1024
RPC_TIMEOUT_S = 5.0
DECIMALS = "0x313ce567"  # decimals()
MAX_DECIMALS = 77  # 10**77 is the largest power of ten in a uint256
AGENT = "olas-ocb-agent"


# what a read from an RPC or from Connect can raise: a lost connection, an answer cut short, or one that isn't the
# expected JSON (a TypeError: {"result": null})
READ_ERRORS = (OSError, http.client.HTTPException, ValueError, KeyError, TypeError)


class Warnings:
    """Failed lookups on stderr, one line per cause."""

    def __init__(self):
        self._said: set[str] = set()

    def __call__(self, what: str, why: Exception | str) -> None:
        # an exception's text may quote the call, or an RPC's URL, which can hold a key
        text = why if isinstance(why, str) else type(why).__name__
        line = f"ocb-agent: warning: couldn't read {clean_reason(what)} ({clean_reason(text)})"
        if line not in self._said:
            self._said.add(line)
            print(line, file=sys.stderr)


def fetch_list(slug: str) -> bytes:
    """A chain's list, as sent; ValueError or OSError when it is too large, too slow or not there."""
    req = urllib.request.Request(LISTS_URL.format(slug=slug), headers={"User-Agent": AGENT})
    end, chunks, size = time.monotonic() + DOWNLOAD_S, [], 0
    with NO_REDIRECTS.open(req, timeout=STALLED_S) as r:
        while chunk := r.read1(65536):
            chunks.append(chunk)
            size += len(chunk)
            if size > LIST_MAX_BYTES:
                raise ValueError(f"the token list is over {LIST_MAX_BYTES} bytes")
            if time.monotonic() > end:
                raise TimeoutError("the token list took too long")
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

    def __init__(self, chains: dict, fetch=fetch_list, wait: float = LIST_WAIT_S, warn: Warnings | None = None):
        self._chains, self._fetch, self._wait = chains, fetch, wait
        self._warn = warn or Warnings()
        self._known = {c.lower(): known_table(e) for c, e in chains.items()}
        self._lists: dict[str, dict[str, TokenName]] = {}  # by slug, once loaded
        self._loading: dict[str, threading.Thread] = {}
        self._decimals: dict[tuple[str, str], int] = {}
        self._failed: dict[str, Exception] = {}  # by slug: why the last download failed, until it is said

    def __call__(self, chain: str, address: str) -> TokenName:
        chain, key = chain.lower(), address.lower()
        listed = self._known.get(chain, {}).get(key)
        tokens = None if listed else self._list(chain)
        listed = listed or (tokens or {}).get(key)
        if listed:
            return replace(listed, address=address)  # as the call gives it
        status = "unchecked" if tokens is None else "unlisted"
        return TokenName(status, address, decimals=self._read_decimals(chain, address))

    def _list(self, chain: str) -> dict[str, TokenName] | None:
        """The chain's list; None when there is none, or it isn't here in time (a later prompt looks again)."""
        slug = info.token_list if (info := OLAS_EVM_CHAINS.get(chain)) else None
        if slug is None or slug in self._lists:
            return self._lists.get(slug)
        thread = self._loading.get(slug)
        if thread is None or not thread.is_alive():
            thread = self._loading[slug] = threading.Thread(target=self._load, args=(slug,), daemon=True)
            thread.start()
        thread.join(self._wait)
        what = f"CoinGecko's token list for {slug}"
        if e := self._failed.pop(slug, None):  # said here, before the prompt is up, not from the download's thread
            self._warn(what, f"{type(e).__name__}: {e}")
        if thread.is_alive():
            self._warn(what, f"not here after {self._wait:g} seconds; its download goes on")
        return self._lists.get(slug)

    def _load(self, slug: str) -> None:
        try:
            self._lists[slug] = parse_list(self._fetch(slug))
            self._failed.pop(slug, None)  # an earlier download's
        except Exception as e:  # noqa: BLE001 - down, slow, too large or not a list: the prompt says it is unchecked
            self._failed[slug] = e

    def _read_decimals(self, chain: str, address: str) -> int | None:
        """The token's own decimals(), read once; None when it can't be read (the next prompt tries again)."""
        key = (chain, address.lower())
        if key not in self._decimals:
            entry = next((e for c, e in self._chains.items() if c.lower() == chain), None)
            if entry is None:  # not a chain of Connect's: no RPC to ask, and its name is only the agent's text
                return None
            try:
                n = read_decimals(entry["rpc"], address, RPC_TIMEOUT_S)
            except READ_ERRORS as e:
                self._warn(f"a token's decimals through the RPC of {chain}", e)
                return None
            self._decimals[key] = n
        return self._decimals[key]


def eth_call(rpc: str, to: str, data: str, timeout: float) -> str:
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "eth_call", "params": [{"to": to, "data": data}, "latest"]})
    headers = {"Content-Type": "application/json", "User-Agent": f"{AGENT}/{__version__}"}
    req = urllib.request.Request(rpc, data=body.encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:  # nosec B310 - the chain RPC Connect reports
        return json.loads(r.read())["result"]


def read_decimals(rpc: str, token: str, timeout: float) -> int:
    """A token's own decimals(); one of READ_ERRORS when they can't be read or can't be right."""
    n = int(eth_call(rpc, token, DECIMALS, timeout), 16)
    if not _valid_decimals(n):
        raise ValueError("decimals out of range")
    return n
