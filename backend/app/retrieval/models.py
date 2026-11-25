"""Data types shared by the parsing, indexing and search code."""

from pydantic import BaseModel


class FilingMeta(BaseModel):
    """One downloaded 10-K filing."""

    ticker: str
    company: str
    fiscal_year: int
    filing_date: str = ""
    accession: str = ""
    url: str = ""


class Section(BaseModel):
    """A top-level 10-K item, e.g. code="1A", title="Risk Factors"."""

    code: str
    title: str
    text: str


class Chunk(BaseModel):
    """The unit we embed, search and cite."""

    id: str  # e.g. "NVDA-2025-7-003"
    ticker: str
    company: str
    fiscal_year: int
    section: str  # item code: "1", "1A", "7", ...
    section_title: str
    text: str
    url: str = ""

    def header(self) -> str:
        """Context line prepended before embedding, so a chunk that only says
        "revenue increased 12%" still carries who / when / where."""
        return (
            f"{self.company} ({self.ticker}) 10-K FY{self.fiscal_year}, "
            f"Item {self.section} {self.section_title}"
        )


class SearchResult(BaseModel):
    chunk: Chunk
    score: float  # meaning depends on the stage (RRF score, rerank score, ...)
    vector_rank: int | None = None
    keyword_rank: int | None = None
