"""Companies the agent knows by name, and name -> ticker normalisation.

Which of them are actually indexed is set by CORPUS_TICKERS (default: 5 companies).

CIKs are not hard-coded: the download script resolves them from SEC's official
company_tickers.json so a typo here can never point at the wrong filer.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Company:
    ticker: str
    name: str
    aliases: tuple[str, ...] = field(default_factory=tuple)


COMPANIES: tuple[Company, ...] = (
    Company("NVDA", "NVIDIA Corporation", ("nvidia",)),
    Company("AMD", "Advanced Micro Devices, Inc.", ("amd", "advanced micro devices")),
    Company("INTC", "Intel Corporation", ("intel",)),
    Company("AVGO", "Broadcom Inc.", ("broadcom",)),
    Company("AAPL", "Apple Inc.", ("apple",)),
    Company("MSFT", "Microsoft Corporation", ("microsoft",)),
    Company("GOOGL", "Alphabet Inc.", ("alphabet", "google")),
    Company("AMZN", "Amazon.com, Inc.", ("amazon",)),
    Company("META", "Meta Platforms, Inc.", ("meta", "facebook")),
    Company("ORCL", "Oracle Corporation", ("oracle",)),
    Company("CRM", "Salesforce, Inc.", ("salesforce",)),
    Company("NFLX", "Netflix, Inc.", ("netflix",)),
    Company("TSLA", "Tesla, Inc.", ("tesla",)),
    Company("JPM", "JPMorgan Chase & Co.", ("jpmorgan", "jp morgan", "chase")),
    Company("WMT", "Walmart Inc.", ("walmart",)),
    Company("KO", "The Coca-Cola Company", ("coca-cola", "coca cola", "coke")),
    Company("PEP", "PepsiCo, Inc.", ("pepsico", "pepsi")),
    Company("JNJ", "Johnson & Johnson", ("johnson & johnson", "j&j")),
)

# Fictional company used only by the offline demo / test fixtures.
FIXTURE_COMPANIES: tuple[Company, ...] = (
    Company("ACME", "Acme Robotics, Inc. (fictional)", ("acme", "acme robotics")),
    Company("GLBX", "Globex Devices Corp. (fictional)", ("globex", "globex devices")),
)

_ALL = COMPANIES + FIXTURE_COMPANIES
_LOOKUP: dict[str, str] = {}
for _c in _ALL:
    _LOOKUP[_c.ticker.lower()] = _c.ticker
    _LOOKUP[_c.name.lower()] = _c.ticker
    for _a in _c.aliases:
        _LOOKUP[_a] = _c.ticker


def normalize_company(value: str | None) -> str | None:
    """Map "Nvidia", "NVDA", "nvidia corporation" -> "NVDA". Unknown -> None."""
    if not value:
        return None
    return _LOOKUP.get(value.strip().lower())


def company_name(ticker: str) -> str:
    for c in _ALL:
        if c.ticker == ticker:
            return c.name
    return ticker
