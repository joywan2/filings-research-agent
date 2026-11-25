"""A deliberately small LLM interface.

Graph nodes depend on this protocol, not on LangChain or OpenAI directly. That keeps three
things easy: swapping provider (one new class), testing nodes with a scripted fake, and
tracking cost — every call returns its token usage, which the node adds to the run state.
"""

from dataclasses import dataclass
from typing import Literal, Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)
Tier = Literal["small", "large"]

# Which model size each node uses. Cheap model wherever the task is narrow.
NODE_TIERS: dict[str, Tier] = {
    "clarify": "small",
    "plan": "large",
    "research": "small",
    "write": "large",
    "verify": "small",
    "revise": "large",
}


@dataclass
class Usage:
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    usd: float = 0.0


class LLM(Protocol):
    async def structured(self, node: str, schema: type[T], system: str, user: str) -> tuple[T, Usage]:
        """Return an instance of `schema` (validated by Pydantic)."""
        ...

    async def text(self, node: str, system: str, user: str) -> tuple[str, Usage]: ...


class LLMError(RuntimeError):
    pass
