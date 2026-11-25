"""Wire up the retrieval stack for the current mode (offline vs live)."""

from app.config import BACKEND_DIR, Settings
from app.retrieval.embeddings import HashingEmbedder, OpenAIEmbedder
from app.retrieval.indexer import index_chunks, load_chunks
from app.retrieval.rerank import make_reranker
from app.retrieval.search import FilingsSearch
from app.retrieval.store import InMemoryStore, PgVectorStore
from app.retrieval.web import TavilySearch

FIXTURE_RAW_DIR = BACKEND_DIR / "fixtures" / "filings"


async def build_offline_search() -> FilingsSearch:
    """In-memory index over the fictional fixture filings. No network, no keys."""
    store = InMemoryStore()
    embedder = HashingEmbedder()
    await index_chunks(load_chunks(FIXTURE_RAW_DIR), store, embedder)
    return FilingsSearch(store, embedder)


def build_live_search(settings: Settings) -> FilingsSearch:
    if not settings.database_url:
        raise RuntimeError("APP_MODE=live needs DATABASE_URL")
    store = PgVectorStore(settings.database_url, settings.embedding_dim)
    embedder = OpenAIEmbedder(
        settings.embedding_model, settings.embedding_dim, settings.openai_api_key
    )
    reranker = make_reranker(
        settings.reranker,
        bge_model=settings.bge_reranker_model,
        cohere_api_key=settings.cohere_api_key,
    )
    return FilingsSearch(store, embedder, reranker)


def build_web_search(settings: Settings):
    return TavilySearch(settings.tavily_api_key) if settings.tavily_api_key else None
