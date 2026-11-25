"""Wire up the retrieval stack for the current mode (offline vs live)."""

from app.config import BACKEND_DIR, Settings
from app.retrieval.embeddings import HashingEmbedder, OpenAIEmbedder
from app.retrieval.indexer import index_chunks, load_chunks
from app.retrieval.search import FilingsSearch
from app.retrieval.store import SQLiteStore

FIXTURE_RAW_DIR = BACKEND_DIR / "fixtures" / "filings"


async def build_offline_search() -> FilingsSearch:
    """In-memory index over the FICTIONAL fixture filings. No network, no keys."""
    store = SQLiteStore(":memory:")
    embedder = HashingEmbedder()
    await index_chunks(load_chunks(FIXTURE_RAW_DIR), store, embedder)
    return FilingsSearch(store, embedder)


def build_live_search(settings: Settings) -> FilingsSearch:
    if not settings.index_path.exists():
        raise RuntimeError(
            f"No index at {settings.index_path}. "
            "Build it with: uv run python -m scripts.build_index"
        )
    embedder = OpenAIEmbedder(
        settings.embedding_model, settings.openai_api_key, settings.embedding_dimensions
    )
    return FilingsSearch(SQLiteStore(settings.index_path), embedder)
