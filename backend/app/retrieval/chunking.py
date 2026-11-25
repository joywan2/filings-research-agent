"""Section-aware chunking.

Why by section: a 10-K question is almost always scoped to one item ("risks" -> 1A,
"revenue growth" -> 7 MD&A). Chunks never cross a section boundary, so every chunk can
carry a single section label that we can filter on.

Inside a section we pack whole paragraphs (lines) up to `max_chars`; a paragraph that is
itself too long is split on sentence boundaries. Neighbouring chunks share one paragraph
of overlap so a fact split across the boundary is still retrievable.
"""

import re

from app.retrieval.models import Chunk, FilingMeta, Section

SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"'])")


def _split_long(paragraph: str, max_chars: int) -> list[str]:
    if len(paragraph) <= max_chars:
        return [paragraph]
    pieces, current = [], ""
    for sentence in SENTENCE_END.split(paragraph):
        if current and len(current) + len(sentence) + 1 > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    # A single sentence longer than max_chars (rare; giant tables) is hard-cut.
    out = []
    for p in pieces:
        out.extend(p[i : i + max_chars] for i in range(0, len(p), max_chars))
    return out


def chunk_section(
    section: Section, meta: FilingMeta, max_chars: int = 1800, overlap: bool = True
) -> list[Chunk]:
    paragraphs: list[str] = []
    for line in section.text.splitlines():
        paragraphs.extend(_split_long(line.strip(), max_chars))
    paragraphs = [p for p in paragraphs if p]

    groups: list[list[str]] = []
    current: list[str] = []
    size = 0
    for para in paragraphs:
        if current and size + len(para) + 1 > max_chars:
            groups.append(current)
            # Carry the last paragraph over as overlap, unless it alone is near the limit.
            carry = current[-1:] if overlap and len(current[-1]) < max_chars // 3 else []
            current, size = list(carry), sum(len(p) + 1 for p in carry)
        current.append(para)
        size += len(para) + 1
    if current:
        groups.append(current)

    return [
        Chunk(
            id=f"{meta.ticker}-{meta.fiscal_year}-{section.code}-{n:03d}",
            ticker=meta.ticker,
            company=meta.company,
            fiscal_year=meta.fiscal_year,
            section=section.code,
            section_title=section.title,
            text="\n".join(group),
            url=meta.url,
        )
        for n, group in enumerate(groups)
    ]


def chunk_filing(sections: list[Section], meta: FilingMeta, max_chars: int = 1800) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section in sections:
        chunks.extend(chunk_section(section, meta, max_chars=max_chars))
    return chunks
