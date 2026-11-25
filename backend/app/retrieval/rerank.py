"""Second-stage rerankers.

RRF gives a good candidate *set*; a cross-encoder reads (query, passage) together and is
much better at the final *order*. It is also the most expensive step, so it only sees the
top ~20 fused candidates. Pluggable so the eval can compare reranker on/off.
"""

import asyncio
from typing import Protocol

import httpx

from app.retrieval.models import SearchResult


class Reranker(Protocol):
    name: str

    async def rerank(self, query: str, results: list[SearchResult]) -> list[SearchResult]: ...


class NoopReranker:
    """Keeps the fused order. The fallback when no reranker is configured."""

    name = "none"

    async def rerank(self, query: str, results: list[SearchResult]) -> list[SearchResult]:
        return list(results)


class BgeReranker:
    """Local cross-encoder (BAAI/bge-reranker-*). Needs the `rerank` extra:
    `uv sync --extra rerank`. The model (~1GB) is downloaded on first use."""

    name = "bge"

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder  # lazy: heavy import

            self._model = CrossEncoder(self.model_name)
        return self._model

    async def rerank(self, query: str, results: list[SearchResult]) -> list[SearchResult]:
        if not results:
            return []
        model = self._load()
        pairs = [(query, r.chunk.text) for r in results]
        scores = await asyncio.to_thread(model.predict, pairs)
        rescored = [
            r.model_copy(update={"score": float(s)}) for r, s in zip(results, scores, strict=True)
        ]
        return sorted(rescored, key=lambda r: -r.score)


class CohereReranker:
    """Hosted reranker over HTTP (Cohere /v2/rerank)."""

    name = "cohere"

    def __init__(self, api_key: str, model: str = "rerank-v3.5"):
        self.api_key = api_key
        self.model = model

    async def rerank(self, query: str, results: list[SearchResult]) -> list[SearchResult]:
        if not results:
            return []
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                "https://api.cohere.com/v2/rerank",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "query": query,
                    "documents": [r.chunk.text for r in results],
                },
            )
            resp.raise_for_status()
        ranked = resp.json()["results"]
        return [
            results[item["index"]].model_copy(update={"score": item["relevance_score"]})
            for item in ranked
        ]


def make_reranker(kind: str, *, bge_model: str = "", cohere_api_key: str | None = None):
    if kind == "bge":
        return BgeReranker(bge_model)
    if kind == "cohere":
        if not cohere_api_key:
            raise ValueError("RERANKER=cohere needs COHERE_API_KEY")
        return CohereReranker(cohere_api_key)
    return NoopReranker()
