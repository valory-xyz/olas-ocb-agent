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
from .call_view import TokenName, clean, is_address
from .connect_client import NO_REDIRECTS

LISTS_URL = "https://tokens.coingecko.com/{slug}/all.json"
SLUGS = {  # CoinGecko's name for each chain
    "ethereum": "ethereum",
    "gnosis": "xdai",
    "polygon": "polygon-pos",
    "arbitrum": "arbitrum-one",
    "optimism": "optimistic-ethereum",
    "base": "base",
    "celo": "celo",
    "mode": "mode",
    "robinhood": "robinhood",
}
LIST_WAIT_S = 5.0  # how long a prompt waits for a list
LIST_MAX_BYTES = 10 * 1024 * 1024
RPC_TIMEOUT_S = 5.0
DECIMALS = "0x313ce567"  # decimals()
MAX_DECIMALS = 77  # 10**77 is the largest power of ten in a uint256
AGENT = "olas-ocb-agent"


def fetch_list(slug: str) -> bytes:
    """A chain's list, as sent; ValueError or OSError when it is too large, too slow or not there."""
    req = urllib.request.Request(LISTS_URL.format(slug=slug), headers={"User-Agent": AGENT})
    end, chunks, size = time.monotonic() + LIST_WAIT_S, [], 0
    with NO_REDIRECTS.open(req, timeout=LIST_WAIT_S) as r:
        while chunk := r.read1(65536):
            chunks.append(chunk)
            size += len(chunk)
            if size > LIST_MAX_BYTES:
                raise ValueError(f"the token list is over {LIST_MAX_BYTES} bytes")
            if time.monotonic() > end:
                raise TimeoutError("the token list took too long")
    return b"".join(chunks)


def parse_list(raw: bytes) -> dict[str, TokenName]:
    """A list's tokens by lowercase address; a malformed entry is left out."""
    entries = json.loads(raw)["tokens"]
    return {e["address"].lower(): t for e in entries if isinstance(e, dict) and (t := _entry(e.get("address"), e))}


def _entry(address, e, stable: bool = False) -> TokenName | None:
    """A table's or a list's entry as a listed token, or None when it is malformed. stable: whether the source may
    mark it as a dollar stablecoin (Connect's table only)."""
    if not (is_address(address) and isinstance(e, dict)):
        return None
    symbol, name, decimals = (e.get(k) for k in ("symbol", "name", "decimals"))
    if not all(isinstance(s, str) and s.strip() for s in (symbol, name)) or not _valid_decimals(decimals):
        return None
    return TokenName("listed", address, symbol, name, decimals, stable and e.get("usd_stable") is True)


def _valid_decimals(n) -> bool:
    return isinstance(n, int) and not isinstance(n, bool) and 0 <= n <= MAX_DECIMALS


def known_table(entry) -> dict[str, TokenName]:
    """Connect's `known_tokens` of one chain of GET /wallet, by lowercase address."""
    table = entry.get("known_tokens") if isinstance(entry, dict) else None
    if not isinstance(table, dict):
        return {}
    return {a.lower(): t for a, e in table.items() if (t := _entry(a, e, stable=True))}


class TokenNames:
    """(chain, address) -> TokenName. chains: GET /wallet's `chains` at the session's start."""

    def __init__(self, chains: dict, fetch=fetch_list, wait: float = LIST_WAIT_S):
        self._chains, self._fetch, self._wait = chains, fetch, wait
        self._known = {c.lower(): known_table(e) for c, e in chains.items()}
        self._lists: dict[str, dict[str, TokenName]] = {}  # by slug, once loaded
        self._loading: dict[str, threading.Thread] = {}
        self._decimals: dict[tuple[str, str], int] = {}
        self._warned: set[str] = set()  # slugs whose failure was reported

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
        """The chain's list; None when there is none, or it can't be loaded in time (the next prompt tries again)."""
        slug = SLUGS.get(chain)
        if slug is None or slug in self._lists:
            return self._lists.get(slug)
        thread = self._loading.get(slug)
        if thread is None or not thread.is_alive():
            thread = self._loading[slug] = threading.Thread(target=self._load, args=(slug,), daemon=True)
            thread.start()
        thread.join(self._wait)
        return self._lists.get(slug)

    def _load(self, slug: str) -> None:
        try:
            self._lists[slug] = parse_list(self._fetch(slug))
        except Exception as e:  # noqa: BLE001 - down, slow, too large or not a list: the prompt says it is unchecked
            if slug not in self._warned:
                self._warned.add(slug)
                why = f"CoinGecko's token list for {slug} couldn't be loaded ({type(e).__name__}: {clean(e)})"
                print(f"ocb-agent: warning: {why}; the next prompt that needs it tries again", file=sys.stderr)

    def _read_decimals(self, chain: str, address: str) -> int | None:
        """The token's own decimals(), read once; None when it can't be read (the next prompt tries again)."""
        key = (chain, address.lower())
        if key not in self._decimals:
            entry = next((e for c, e in self._chains.items() if c.lower() == chain), {})
            try:  # a TypeError: the RPC answered {"result": null}
                n = int(eth_call(entry["rpc"], address, DECIMALS, RPC_TIMEOUT_S), 16)
            except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
                return None
            if not _valid_decimals(n):
                return None
            self._decimals[key] = n
        return self._decimals[key]


def eth_call(rpc: str, to: str, data: str, timeout: float) -> str:
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "eth_call", "params": [{"to": to, "data": data}, "latest"]})
    headers = {"Content-Type": "application/json", "User-Agent": f"{AGENT}/{__version__}"}
    req = urllib.request.Request(rpc, data=body.encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:  # nosec B310 - the chain RPC Connect reports
        return json.loads(r.read())["result"]
