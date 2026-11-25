"""One command to (re)build the search index:  download -> parse -> chunk -> embed -> SQLite.

    uv run python -m scripts.build_index                 # download (cached) + rebuild
    uv run python -m scripts.build_index --skip-download # rebuild from data/raw only
    uv run python -m scripts.build_index --tickers NVDA AMD --years 2

Needs SEC_USER_AGENT (download) and OPENAI_API_KEY (embeddings) in .env.
Downloaded HTML is cached under backend/data/raw/, so re-runs only re-embed.
"""

import argparse
import asyncio
import logging

from app.config import get_settings
from app.retrieval.companies import COMPANIES
from app.retrieval.edgar import EdgarClient
from app.retrieval.embeddings import OpenAIEmbedder
from app.retrieval.indexer import index_chunks, load_chunks
from app.retrieval.store import SQLiteStore

log = logging.getLogger("build_index")


async def download(tickers: list[str], years: int, user_agent: str | None) -> None:
    names = {c.ticker: c.name for c in COMPANIES}
    client = EdgarClient(user_agent or "")
    raw_dir = get_settings().data_dir / "raw"
    try:
        ciks = await client.ticker_to_cik()
        for ticker in tickers:
            if ticker not in ciks:
                log.error("unknown ticker %s, skipping", ticker)
                continue
            metas = await client.download_company(
                ticker, names.get(ticker, ticker), ciks[ticker], years, raw_dir
            )
            log.info("%s: %s", ticker, ", ".join(f"FY{m.fiscal_year}" for m in metas))
    finally:
        await client.aclose()


async def main() -> None:
    settings = get_settings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--tickers", nargs="+", default=settings.corpus_tickers)
    ap.add_argument("--years", type=int, default=settings.corpus_years)
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()

    if not args.skip_download:
        await download(args.tickers, args.years, settings.sec_user_agent)
    if not settings.openai_api_key:
        raise SystemExit("OPENAI_API_KEY is required to embed chunks.")

    raw_dir = settings.data_dir / "raw"
    wanted = set(args.tickers)
    chunks = [c for c in load_chunks(raw_dir) if c.ticker in wanted]
    if not chunks:
        raise SystemExit(f"No filings found under {raw_dir}.")

    store = SQLiteStore(settings.index_path)
    store.reset()  # a rebuild is always from scratch: simple and reproducible
    embedder = OpenAIEmbedder(
        settings.embedding_model, settings.openai_api_key, settings.embedding_dimensions
    )
    await index_chunks(chunks, store, embedder)
    store.conn.execute("VACUUM")  # drop free pages left by the reset: smaller file to commit
    size_mb = settings.index_path.stat().st_size / 1e6
    log.info("index: %d chunks, %.1f MB at %s", store.count(), size_mb, settings.index_path)
    for ticker, year, n in store.stats():
        log.info("  %s FY%s: %d chunks", ticker, year, n)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    asyncio.run(main())
