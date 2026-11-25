"""Optional web search (Tavily). Used only when the filings do not cover a sub-question."""

from typing import Protocol

import httpx
from pydantic import BaseModel


class WebResult(BaseModel):
    title: str
    url: str
    content: str


class WebSearch(Protocol):
    async def search(self, query: str, k: int = 5) -> list[WebResult]: ...


class TavilySearch:
    def __init__(self, api_key: str):
        self.api_key = api_key

    async def search(self, query: str, k: int = 5) -> list[WebResult]:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                "https://api.tavily.com/search",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"query": query, "max_results": k, "search_depth": "basic"},
            )
            resp.raise_for_status()
        return [
            WebResult(title=r.get("title", ""), url=r["url"], content=r.get("content", ""))
            for r in resp.json().get("results", [])
        ]
