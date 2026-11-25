"""Deterministic number checking for the verify node.

LLMs are unreliable at noticing that "$1.4 billion" is not "$1,250.4 million", so numbers
are checked in code:

1. Pull every numeric mention out of the claim with a regex, with its unit:
   "$1.25 billion" -> Quantity(1.25e9, "amount"),  "20%" -> Quantity(20, "percent").
2. A claim number is supported if some number in the cited passages matches it within
   the claim's own rounding precision ("$1.3 billion" tolerates +/-0.05e9, "$1.25 billion"
   only +/-0.005e9). Passage numbers without an explicit scale (tables "in millions")
   are tried at x1, x1e3, x1e6 and x1e9.
3. A percentage that is not stated literally may still be *derived* from two amounts
   in the cited quotes: growth (a/b - 1) or share (a/b). This lets the writer compute
   "grew 20%" from two revenue figures without failing verification.
"""

import re
from dataclasses import dataclass
from typing import Literal

Kind = Literal["amount", "percent", "count"]

SCALES = {
    "thousand": 1e3,
    "thousands": 1e3,
    "k": 1e3,
    "million": 1e6,
    "millions": 1e6,
    "mn": 1e6,
    "m": 1e6,
    "billion": 1e9,
    "billions": 1e9,
    "bn": 1e9,
    "b": 1e9,
    "trillion": 1e12,
    "trillions": 1e12,
}

NUMBER = re.compile(
    r"(?P<cur>\$|USD\s?)?"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s?(?P<pct>%|percent\b|percentage points?\b|pp\b)"
    r"|\s?(?P<scale>thousands?|millions?|billions?|trillions?|mn|bn)\b"
    r"|(?P<short>[kKmMbB])\b)?",
)
# Spans that contain digits but are not quantities.
NOT_QUANTITIES = re.compile(
    r"\[E\d+(?:\s*[,;]\s*E\d+)*\]"  # citations
    r"|\bItem\s+\d+[A-C]?\b"  # "Item 7"
    r"|\b(?:FY|fiscal(?: year)?\s?|Q[1-4]\s?)\'?\d{2,4}\b"  # "FY2024", "fiscal 2023"
    r"|\b[A-Z]+-\d+\b",  # product names like "R-7"
    re.I,
)


@dataclass(frozen=True)
class Quantity:
    value: float
    kind: Kind
    tolerance: float  # half a unit in the last stated digit, in the same scale
    text: str
    explicit_scale: bool = False


def _decimals(num: str) -> int:
    return len(num.split(".")[1]) if "." in num else 0


def extract_quantities(text: str, *, skip_years: bool = True) -> list[Quantity]:
    text = NOT_QUANTITIES.sub(" ", text)
    out: list[Quantity] = []
    for m in NUMBER.finditer(text):
        num = m.group("num")
        value = float(num.replace(",", ""))
        unit_step = 10 ** -_decimals(num)
        if m.group("pct"):
            out.append(Quantity(value, "percent", unit_step / 2, m.group(0)))
            continue
        scale_word = (m.group("scale") or m.group("short") or "").lower()
        scale = SCALES.get(scale_word, 1.0)
        is_money = bool(m.group("cur"))
        if not is_money and scale == 1.0:
            # Bare integers: years and tiny counts carry no checkable claim.
            if skip_years and "," not in num and "." not in num and 1900 <= value <= 2100:
                continue
            if "." not in num and value < 10:
                continue
        kind: Kind = "amount" if (is_money or scale != 1.0) else "count"
        out.append(Quantity(value * scale, kind, unit_step * scale / 2, m.group(0), scale != 1.0))
    return out


def _candidates(q: Quantity) -> list[float]:
    """Possible absolute values of a passage number (tables often omit the scale)."""
    if q.kind == "percent" or q.explicit_scale:
        return [q.value]
    return [q.value * s for s in (1.0, 1e3, 1e6, 1e9)]


def _close(claim: Quantity, value: float) -> bool:
    # Tolerance is the larger of the claim's rounding precision and a tiny relative slack.
    tol = max(claim.tolerance, abs(claim.value) * 1e-6)
    return abs(claim.value - value) <= tol + 1e-9


def number_supported(
    claim_q: Quantity, evidence_qs: list[Quantity], derivation_qs: list[Quantity]
) -> bool:
    if claim_q.kind == "percent":
        if any(e.kind == "percent" and _close(claim_q, e.value) for e in evidence_qs):
            return True
        # Derived percentages: growth between / share of two cited amounts. Only the short
        # quotes are used here — pairing every number of a long table would match almost
        # any percentage by coincidence.
        amounts = [e.value for e in derivation_qs if e.kind != "percent" and e.value]
        for i, a in enumerate(amounts):
            for j, b in enumerate(amounts):
                if i == j:
                    continue
                growth, share = (a / b - 1) * 100, a / b * 100
                if _close(claim_q, growth) or _close(claim_q, -growth) or _close(claim_q, share):
                    return True
        return False
    return any(
        e.kind != "percent" and any(_close(claim_q, v) for v in _candidates(e)) for e in evidence_qs
    )


def check_numbers(
    claim_text: str, passages: list[str], quotes: list[str] | None = None
) -> tuple[int, list[str]]:
    """Return (numbers checked, claim numbers NOT supported by the cited evidence).

    `passages` are searched for literal matches; `quotes` (defaults to passages) are the
    short spans used for derived percentages.
    """
    claim_qs = extract_quantities(claim_text)
    evidence_qs = [q for t in passages for q in extract_quantities(t, skip_years=False)]
    derivation_qs = [
        q for t in (quotes if quotes is not None else passages) for q in extract_quantities(t)
    ]
    missing = [
        q.text.strip() for q in claim_qs if not number_supported(q, evidence_qs, derivation_qs)
    ]
    return len(claim_qs), missing
