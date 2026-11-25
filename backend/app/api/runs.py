"""Run manager: executes graph runs in the background and fans their events out to SSE.

A run keeps going if the browser disconnects; its events are kept in memory so a client
that (re)connects gets the full history first, then live events. Graph *state* lives in
the SQLite checkpointer (thread_id = run_id), so after a server restart a run that was
interrupted can be resumed from its last completed step.
"""

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field

from langgraph.graph.state import CompiledStateGraph

log = logging.getLogger(__name__)


@dataclass
class Run:
    id: str
    question: str
    status: str = "running"  # running | done | error
    events: list[dict] = field(default_factory=list)
    total_usd: float = 0.0
    started: float = field(default_factory=time.monotonic)
    _changed: asyncio.Event = field(default_factory=asyncio.Event)

    def add(self, event: dict) -> None:
        event = {**event, "t_ms": int((time.monotonic() - self.started) * 1000)}
        if event["type"] == "cost_update":
            # Branches report their own deltas; the running total is added here.
            self.total_usd += event.get("usd", 0.0)
            event["total_usd"] = round(self.total_usd, 6)
        self.events.append(event)
        self._changed.set()

    async def stream(self):
        """Yield all past events, then new ones until the run finishes."""
        sent = 0
        while True:
            while sent < len(self.events):
                yield self.events[sent]
                sent += 1
            if self.status != "running":
                return
            self._changed.clear()
            await self._changed.wait()


class RunManager:
    def __init__(self, graph: CompiledStateGraph):
        self.graph = graph
        self.runs: dict[str, Run] = {}
        self._tasks: set[asyncio.Task] = set()

    def start(self, question: str) -> Run:
        run = Run(id=uuid.uuid4().hex[:12], question=question)
        self.runs[run.id] = run
        run.add({"type": "run_started", "run_id": run.id, "question": question})
        self._spawn(run, {"question": question})
        return run

    def resume(self, run_id: str) -> Run:
        """Continue a run from its last checkpoint (input None = "carry on")."""
        run = self.runs.get(run_id) or Run(id=run_id, question="")
        run.status = "running"
        self.runs[run_id] = run
        self._spawn(run, None)
        return run

    def _spawn(self, run: Run, graph_input) -> None:
        task = asyncio.create_task(self._execute(run, graph_input))
        self._tasks.add(task)  # keep a reference so the task is not garbage-collected
        task.add_done_callback(self._tasks.discard)

    async def _execute(self, run: Run, graph_input) -> None:
        config = {"configurable": {"thread_id": run.id}}
        try:
            # subgraphs=True so events emitted inside the research branches come through.
            async for _ns, chunk in self.graph.astream(
                graph_input, config, stream_mode="custom", subgraphs=True
            ):
                run.add(chunk)
            run.status = "done"
        except Exception as exc:  # surface the failure to the UI instead of hanging
            log.exception("run %s failed", run.id)
            run.add({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
            run.status = "error"
        finally:
            run._changed.set()

    async def state(self, run_id: str) -> tuple[dict | None, bool]:
        """(checkpointed state values, finished?) — finished means no node is pending."""
        snapshot = await self.graph.aget_state({"configurable": {"thread_id": run_id}})
        return (snapshot.values or None), (bool(snapshot.values) and not snapshot.next)
