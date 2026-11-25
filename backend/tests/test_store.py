import pytest

from app.retrieval.embeddings import HashingEmbedder
from app.retrieval.factory import build_offline_search
from app.retrieval.indexer import index_chunks, load_chunks
from app.retrieval.search import normalize_section
from app.retrieval.store import Filters, SQLiteStore, fts_query


@pytest.fixture
async def store(fixture_dir):
    s = SQLiteStore(":memory:")
    await index_chunks(load_chunks(fixture_dir), s, HashingEmbedder())
    return s


async def test_index_contains_all_fixture_filings(store):
    assert {(t, y) for t, y, _ in store.stats()} == {("ACME", 2023), ("ACME", 2024), ("GLBX", 2024)}


async def test_keyword_search_uses_fts5_and_filters(store):
    hits = store.keyword_search("lidar sensors suppliers", Filters(), 5)
    assert hits and "lidar" in hits[0].text
    only_glbx = store.keyword_search("revenue", Filters(ticker="GLBX"), 10)
    assert only_glbx and all(c.ticker == "GLBX" for c in only_glbx)
    assert store.keyword_search(
        "revenue", Filters(ticker="ACME", fiscal_year=2023, section="7"), 10
    )


async def test_vector_search_respects_filters(store):
    emb = await HashingEmbedder().embed_query("foundry Taiwan semiconductor supply")
    hits = store.vector_search(emb, Filters(section="1A"), 3)
    assert hits and all(c.section == "1A" for c in hits)
    assert hits[0].ticker == "GLBX"


async def test_get_and_reload_from_file(tmp_path, fixture_dir):
    path = tmp_path / "index.sqlite"
    s = SQLiteStore(path)
    await index_chunks(load_chunks(fixture_dir), s, HashingEmbedder())
    reopened = SQLiteStore(path)  # vectors are re-read from the blobs
    assert reopened.count() == s.count()
    assert reopened.get("ACME-2024-7-000").section == "7"
    emb = await HashingEmbedder().embed_query("gross margin")
    assert reopened.vector_search(emb, Filters(), 1)


def test_fts_query_is_safe():
    # Quotes, operators and stopwords never reach FTS5 as syntax.
    assert fts_query('What is "NEAR" the revenue OR -x?') == '"near" OR "revenue" OR "x"'
    assert fts_query("the of and") == ""


async def test_search_filings_end_to_end():
    search = await build_offline_search()
    results = await search.search_filings(
        "total revenue growth", company="Acme", year=2024, section="MD&A"
    )
    assert results
    assert all(
        (r.chunk.ticker, r.chunk.fiscal_year, r.chunk.section) == ("ACME", 2024, "7")
        for r in results
    )
    assert "1,250.4" in results[0].chunk.text


def test_normalize_section():
    assert normalize_section("Item 1A") == "1A"
    assert normalize_section("risk factors") == "1A"
    assert normalize_section("7a") == "7A"
    assert normalize_section("MD&A") == "7"
    assert normalize_section("nonsense") is None
