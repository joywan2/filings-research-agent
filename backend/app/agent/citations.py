"""Split a markdown report into claims (sentences) and their [E#] citations."""

import re

from app.agent.state import Claim

# [E3]  or  [E3, E7]  or  [E3; E7]
CITATION = re.compile(r"\[(E\d+(?:\s*[,;]\s*E\d+)*)\]")
CITATION_ID = re.compile(r"E\d+")
LEADING_CITATIONS = re.compile(r"^((?:\s*\[E\d+(?:\s*[,;]\s*E\d+)*\])+)\s*")
# Sentence boundary: . ! ? followed by whitespace and an upper-case letter / quote / paren.
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(\[])")
# Abbreviations whose period is not a sentence end.
ABBREVIATIONS = re.compile(r"\b(Inc|Corp|Co|Ltd|No|vs|approx|U\.S|e\.g|i\.e)\.", re.I)
_DOT = "․"  # placeholder for protected periods

# Sentences that only state that something could not be found need no citation.
NO_INFO = re.compile(
    r"(could not|couldn't|cannot|can't|unable to) (find|locate|determine)|"
    r"(not|no) (information|data|evidence)|not (disclosed|found|available|reported)|"
    r"do(es)? not (disclose|report|provide|break out)",
    re.I,
)


def citation_ids(text: str) -> list[str]:
    ids: list[str] = []
    for group in CITATION.findall(text):
        for cid in CITATION_ID.findall(group):
            if cid not in ids:
                ids.append(cid)
    return ids


def strip_citations(text: str) -> str:
    return re.sub(r"\s+", " ", CITATION.sub("", text)).strip()


def _sentences(line: str) -> list[str]:
    protected = ABBREVIATIONS.sub(lambda m: m.group(0)[:-1] + _DOT, line)
    parts = [p.replace(_DOT, ".") for p in SENTENCE_BOUNDARY.split(protected)]
    # "... grew 20%. [E1] Next sentence": the marker belongs to the previous sentence.
    out: list[str] = []
    for part in parts:
        m = LEADING_CITATIONS.match(part)
        if m and out:
            out[-1] = f"{out[-1]} {m.group(1).strip()}"
            part = part[m.end() :]
        if part.strip():
            out.append(part.strip())
    return out


def extract_claims(markdown: str) -> list[Claim]:
    """Every sentence outside headings / tables / code is a claim."""
    claims: list[Claim] = []
    in_code = False
    for raw in markdown.splitlines():
        line = raw.strip()
        if line.startswith("```"):
            in_code = not in_code
            continue
        if in_code or not line or line.startswith(("#", "|", "---")):
            continue
        line = re.sub(r"^([-*+]|\d+[.)])\s+", "", line)  # list markers
        line = re.sub(r"\*\*|__", "", line)  # bold
        if is_heading_line(line):
            continue
        for sentence in _sentences(line):
            if len(strip_citations(sentence)) < 3:
                continue
            claims.append(
                Claim(id=len(claims) + 1, text=sentence, citations=citation_ids(sentence))
            )
    return claims


def is_heading_line(line: str) -> bool:
    """A bold or plain title like "Summary" or "AMD R&D Spending": a few words, no
    sentence punctuation, no numbers, no citation. Not a factual claim."""
    return (
        len(line.split()) <= 8
        and not re.search(r"[.!?;:]$", line)
        and not re.search(r"\d", line)
        and not CITATION.search(line)
    )


def is_no_info_statement(text: str) -> bool:
    return bool(NO_INFO.search(text))
