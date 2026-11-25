"""Build the search index: raw HTML -> sections -> chunks -> embeddings -> store."""

import logging
from pathlib import Path

from app.retrieval.chunking import chunk_filing
from app.retrieval.edgar import iter_raw_filings
from app.retrieval.embeddings import Embedder
from app.retrieval.models import Chunk
from app.retrieval.parse import parse_10k
from app.retrieval.store import SQLiteStore

log = logging.getLogger(__name__)

EMBED_BATCH = 64
# The optional 10-K summary only repeats other items. Item 15 is kept: it is mostly an
# exhibit list, but some filers (NVIDIA) put their financial statements there.
SKIP_SECTIONS = {"16"}


def load_chunks(raw_dir: Path, max_chars: int = 1800) -> list[Chunk]:
    chunks: list[Chunk] = []
    for meta, html in iter_raw_filings(raw_dir):
        sections = [s for s in parse_10k(html) if s.code not in SKIP_SECTIONS]
        if not sections:
            log.warning("no Item sections found in %s FY%s", meta.ticker, meta.fiscal_year)
        filing_chunks = chunk_filing(sections, meta, max_chars=max_chars)
        log.info(
            "%s FY%s: %d sections, %d chunks",
            meta.ticker,
            meta.fiscal_year,
            len(sections),
            len(filing_chunks),
        )
        chunks.extend(filing_chunks)
    return chunks


async def index_chunks(chunks: list[Chunk], store: SQLiteStore, embedder: Embedder) -> int:
    for start in range(0, len(chunks), EMBED_BATCH):
        batch = chunks[start : start + EMBED_BATCH]
        # Embed header + text: the header carries company/year/section context.
        vectors = await embedder.embed_documents([f"{c.header()}\n{c.text}" for c in batch])
        store.add(batch, vectors)
        log.info("indexed %d/%d chunks", min(start + EMBED_BATCH, len(chunks)), len(chunks))
    return len(chunks)
