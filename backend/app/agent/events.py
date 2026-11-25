"""Progress events streamed to the UI.

Nodes call `emit(...)`; LangGraph forwards the dict on the "custom" stream, and the API
turns each one into a Server-Sent Event. The same events are what the replay recorder
saves, so the event list below is the contract between backend and frontend
(mirrored in frontend/lib/types.ts).
"""

from typing import Literal

from langgraph.config import get_stream_writer

EventType = Literal[
    "run_started",
    "plan_created",
    "subquestion_started",
    "evidence_found",
    "draft_written",
    "claim_checked",
    "revised",
    "cost_update",
    "report_done",
    "error",
]


def emit(event_type: EventType, **data) -> None:
    try:
        writer = get_stream_writer()
    except RuntimeError:  # called outside a graph run (e.g. a unit test of one node)
        return
    writer({"type": event_type, **data})
