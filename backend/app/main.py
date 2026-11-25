"""FastAPI app: the HTTP layer between the website and the agent.

POST /api/research                          start a run           -> {run_id}
GET  /api/research/{run_id}/events          progress events (Server-Sent Events)
GET  /api/research/{run_id}                 status + final report
POST /api/research/{run_id}/resume          continue an interrupted run from its checkpoint
GET  /api/research/{run_id}/evidence/{eid}  the exact source passage behind a citation
GET  /api/health                            mode + what is indexed
"""

import json
import logging
from contextlib import asynccontextmanager

import aiosqlite
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel, Field
from sse_starlette import EventSourceResponse

from app.agent.graph import build_graph
from app.agent.nodes import Deps, build_report
from app.agent.state import make_serde
from app.api.runs import RunManager
from app.api.security import RateLimiter, check_access_code, client_ip
from app.config import Settings, get_settings

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


async def default_deps(settings: Settings) -> Deps:
    if settings.app_mode == "live":
        from app.llm.openai_llm import OpenAILLM
        from app.retrieval.factory import build_live_search

        return Deps(OpenAILLM(settings), build_live_search(settings), settings)
    from app.llm.fake import OfflineLLM
    from app.retrieval.factory import build_offline_search

    return Deps(OfflineLLM(), await build_offline_search(), settings)


class ResearchRequest(BaseModel):
    question: str = Field(min_length=5, max_length=500)


def create_app(settings: Settings | None = None, deps: Deps | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app_deps = deps or await default_deps(settings)
        path = str(settings.checkpoint_path)
        if path != ":memory:":
            settings.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(path) as conn:
            checkpointer = AsyncSqliteSaver(conn, serde=make_serde())
            await checkpointer.setup()
            app.state.deps = app_deps
            app.state.runs = RunManager(build_graph(app_deps, checkpointer))
            yield

    app = FastAPI(title="Filings Research Agent", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["content-type", "x-access-code"],
    )
    limiter = RateLimiter(settings.rate_limit_per_hour)

    def runs(request: Request) -> RunManager:
        return request.app.state.runs

    @app.get("/api/health")
    async def health(request: Request):
        retriever = request.app.state.deps.retriever
        return {
            "status": "ok",
            "mode": settings.app_mode,
            "access_code_required": bool(settings.access_code),
            "corpus": [{"ticker": t, "fiscal_year": y} for t, y in retriever.corpus()],
        }

    @app.post("/api/research")
    async def start_research(body: ResearchRequest, request: Request):
        check_access_code(request, settings.access_code)
        if not limiter.hit(client_ip(request)):
            raise HTTPException(status_code=429, detail="rate limit reached, try again later")
        run = runs(request).start(body.question.strip())
        return {"run_id": run.id}

    @app.get("/api/research/{run_id}/events")
    async def events(run_id: str, request: Request):
        run = runs(request).runs.get(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="unknown run")

        async def gen():
            async for event in run.stream():
                # Unnamed SSE events ("message"); the type travels inside the JSON so the
                # browser needs a single EventSource.onmessage handler.
                yield {"data": json.dumps(event, default=str)}

        return EventSourceResponse(gen(), ping=15)

    @app.get("/api/research/{run_id}")
    async def get_run(run_id: str, request: Request):
        manager = runs(request)
        run = manager.runs.get(run_id)
        values, finished = await manager.state(run_id)
        if run is None and values is None:
            raise HTTPException(status_code=404, detail="unknown run")
        # After a restart only the checkpointer knows the run: done, or interrupted mid-way.
        status = run.status if run else ("done" if finished else "interrupted")
        return {
            "run_id": run_id,
            "status": status,
            "report": build_report(values, settings) if finished else None,
        }

    @app.post("/api/research/{run_id}/resume")
    async def resume(run_id: str, request: Request):
        check_access_code(request, settings.access_code)
        manager = runs(request)
        run = manager.runs.get(run_id)
        if run and run.status == "running":
            raise HTTPException(status_code=409, detail="run is still running")
        values, finished = await manager.state(run_id)
        if values is None:
            raise HTTPException(status_code=404, detail="no checkpoint for this run")
        if finished:
            raise HTTPException(status_code=409, detail="run already finished")
        manager.resume(run_id)
        return {"run_id": run_id}

    @app.get("/api/research/{run_id}/evidence/{evidence_id}")
    async def evidence(run_id: str, evidence_id: str, request: Request):
        values, _ = await runs(request).state(run_id)
        for e in (values or {}).get("evidence", []):
            if e.id == evidence_id:
                return e.model_dump()
        raise HTTPException(status_code=404, detail="unknown evidence id")

    return app


app = create_app()
