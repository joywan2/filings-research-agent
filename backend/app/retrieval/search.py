"""search_filings: the single retrieval entry point the agent uses.

    query --+--> embed --> vector top-N (numpy cosine) --+
            |                                            +--> RRF --> top-k
            +--> keyword top-N (SQLite FTS5 bm25) -------+

Metadata filters (company / fiscal year / section) are applied *inside* both retrievers,
not after fusion, so a filtered query still gets a full candidate list.

A cross-encoder reranker after RRF is the obvious next step (see README, "Future work");
it was left out to keep the stack small.
"""

import re

from app.retrieval.companies import normalize_company
from app.retrieval.embeddings import Embedder
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.models import SearchResult
from app.retrieval.parse import STANDARD_TITLES
from app.retrieval.store import Filters, SQLiteStore

SECTION_ALIASES = {
    "risk": "1A",
    "risks": "1A",
    "risk factors": "1A",
    "business": "1",
    "md&a": "7",
    "mda": "7",
    "management's discussion and analysis": "7",
    "market risk": "7A",
    "financial statements": "8",
    "legal proceedings": "3",
    "cybersecurity": "1C",
    "properties": "2",
}


def normalize_section(value: str | None) -> str | None:
    """ "Item 1A" / "1a" / "Risk Factors" -> "1A". Unknown -> None (no filter)."""
    if not value:
        return None
    v = value.strip().lower()
    v = re.sub(r"^item\s*", "", v).strip(" .")
    if v.upper() in STANDARD_TITLES:
        return v.upper()
    if v in SECTION_ALIASES:
        return SECTION_ALIASES[v]
    for code, title in STANDARD_TITLES.items():
        if v == title.lower():
            return code
    return None


class FilingsSearch:
    def __init__(
        self,
        store: SQLiteStore,
        embedder: Embedder,
        candidates: int = 30,
    ):
        self.store = store
        self.embedder = embedder
        self.candidates = candidates

    async def search_filings(
        self,
        query: str,
        company: str | None = None,
        year: int | None = None,
        section: str | None = None,
        k: int = 6,
    ) -> list[SearchResult]:
        filters = Filters(
            ticker=normalize_company(company),
            fiscal_year=year,
            section=normalize_section(section),
        )
        embedding = await self.embedder.embed_query(query)
        vector_hits = self.store.vector_search(embedding, filters, self.candidates)
        keyword_hits = self.store.keyword_search(query, filters, self.candidates)
        return reciprocal_rank_fusion(vector_hits, keyword_hits)[:k]

    def corpus(self) -> list[tuple[str, int]]:
        """(ticker, fiscal_year) pairs present in the index — told to the planner."""
        return [(ticker, year) for ticker, year, _ in self.store.stats()]
