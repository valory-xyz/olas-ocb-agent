"""Chain data for the Olas EVM chains. Data only: olas-ocb-agent's logic works on any EVM chain.

- **Olas EVM chains** (2026-11-09): Ethereum, Gnosis, Polygon, Arbitrum, Optimism, Base and Celo (the
  ServiceManager upgrade of June 2026), plus Mode (still configured by Pearl and Connect) and Robinhood
  Chain (deployment approved in Q3 2026).
- **Any other EVM chain** works too. Until the user gives its native token's USD price
  (`--native-usd <chain>=<price>`), native amounts there have no USD figure, and a `connect:` model's payments in
  the native coin no price.
- **Mech payment assets** come from the mech itself (Connect's `mech_tools` reports `payment_token`), so
  every mech request names its mech.
- **Chat mechs** are the ones Pearl Connect ships, one per chain: `connect:chat` with no address uses the safe
  chain's.
- **Prices are rough**: they show the approval prompt's native amounts in USD, price a `connect:` model's payments and
  set the default native cap ($0.10 at the priciest native coin of any chain listed here or given a price; the caps
  themselves are Connect's, in base units). A supported-chains list published by Connect would replace this table.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, localcontext

NATIVE = "native"
STABLE6 = "stable6"  # a 6-decimal USD stablecoin (USDC on most chains, USDG on Robinhood)


@dataclass(frozen=True)
class ChainInfo:
    native_symbol: str
    native_usd: float  # rough
    token_list: str  # CoinGecko's name for the chain, whose public token list the approval prompt reads


OLAS_EVM_CHAINS: dict[str, ChainInfo] = {
    "ethereum": ChainInfo("ETH", 3000.0, "ethereum"),
    "gnosis": ChainInfo("xDAI", 1.0, "xdai"),
    "polygon": ChainInfo("POL", 0.25, "polygon-pos"),
    "arbitrum": ChainInfo("ETH", 3000.0, "arbitrum-one"),
    "optimism": ChainInfo("ETH", 3000.0, "optimistic-ethereum"),
    "base": ChainInfo("ETH", 3000.0, "base"),
    "celo": ChainInfo("CELO", 0.5, "celo"),
    "mode": ChainInfo("ETH", 3000.0, "mode"),
    "robinhood": ChainInfo("ETH", 3000.0, "robinhood"),
}

# The chat mech per chain, as Pearl Connect launches the agent with it (`--model connect:chat@<mech>`)
CHAT_MECHS: dict[str, str] = {
    "gnosis": "0x4a8A3FA1cde489DFec96F8442d65e9526ec3405c",
    "polygon": "0x364b8238C7d9a05e0F68F87cfF364b6aBD926fEc",
    "robinhood": "0xd3f392C8384cAa4D2864ACba826374337d43a100",
    "base": "0x195Fe9d745a92deE64C9Bf75EFDc7779EB7a5C91",
    "optimism": "0x8122Dcd1E271d0F793827D13410333852DBB9dAb",
    "arbitrum": "0x1b20f98fa6c125B49269597063bBB0f0550Fa5b6",
    "celo": "0x8F73F6325279c02db659012304D3f30256A2DE1f",
    "ethereum": "0xE6Cd08295a2a99d63C983619a074BE80217C1429",
}

# ERC-20 addresses Connect books as a chain's native coin (as Connect's NATIVE_ERC20_FACES): a cap on one is the
# "native" cap, so Connect refuses a grant that names both
NATIVE_ERC20_FACES: dict[str, str] = {
    "celo": "0x471ece3750da237f93b8e339c536989b8978a438",
}

# Tokens counted at $1 when a mech is paid in them (matched on the on-chain `symbol()`).
STABLE_SYMBOLS = {"USDC", "USDC.E", "USDBC", "USDT", "USDT0", "DAI", "XDAI", "WXDAI", "USDG", "USDS"}


def native_usd(chain: str | None, overrides: dict[str, float] | None = None) -> float | None:
    """The native token's USD price: the user's override (`parse_prices`) first, then the table; None if unknown."""
    chain = (chain or "").lower()
    if overrides and chain in overrides:
        return overrides[chain]
    info = OLAS_EVM_CHAINS.get(chain)
    return info.native_usd if info else None


def native_symbol(chain: str | None) -> str:
    """The native token's symbol (xDAI on gnosis); 'native' on a chain outside the table."""
    info = OLAS_EVM_CHAINS.get((chain or "").lower())
    return info.native_symbol if info else "native"


def fmt_usd(usd: float) -> str:
    """$1,500.00 and $0.50; small amounts keep enough digits to read ($0.0010, <$0.0001); negative ones as -$0.50."""
    sign, usd = ("-", -usd) if usd < 0 else ("", usd)
    if usd >= 0.01 or usd == 0:
        return f"{sign}${usd:,.2f}"
    return f"{sign}${usd:.4f}" if usd >= 0.0001 else f"{sign}<$0.0001"


def fmt_amount(n: int, decimals: int, symbol: str, usd_price: float | None = None) -> str:
    """Base units as a person reads them: 500000000000000000, 18, 'xDAI', 1.0 -> '0.5 xDAI (about $0.50)'."""
    with localcontext() as ctx:
        ctx.prec = 100  # exact for any uint256 (78 digits)
        q = Decimal(n).scaleb(-decimals)
        out = f"{format(q.normalize(), 'f') if n else '0'} {symbol}"
    return out if usd_price is None else f"{out} (about {fmt_usd(float(q) * usd_price)})"


def parse_prices(pairs: list[str] | None) -> dict[str, float]:
    """['arbitrum=3100', 'mychain=0.2'] -> {'arbitrum': 3100.0, 'mychain': 0.2}, by lowercase chain."""
    out = {}
    for p in pairs or []:
        chain, sep, price = p.partition("=")
        try:
            if not sep or not chain:
                raise ValueError
            out[chain.strip().lower()] = float(price)
        except ValueError:
            raise ValueError(f"--native-usd: expected <chain>=<USD price>, like gnosis=1.0; got {p!r}") from None
    return out
