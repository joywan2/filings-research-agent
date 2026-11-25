"""LLM stand-ins that need no API key.

* ScriptedLLM - for unit tests: each node's answers are given up front.
* OfflineLLM  - for the offline demo: crude keyword heuristics that read the same prompt
  text the real model would get. It exists so the whole pipeline (graph, API, UI) can be
  run and recorded without a key; its "reports" just stitch quotes together.
"""

import re
from collections.abc import Callable
from typing import Any

from app.agent.prompts import (
    ClaimVerdict,
    ExtractedQuote,
    ExtractOutput,
    PlannedSubQuestion,
    PlanOutput,
    VerifyOutput,
)
from app.llm.base import T, Usage
from app.retrieval.companies import normalize_company

Handler = Callable[[str, str], Any] | list | Any


class ScriptedLLM:
    """`ScriptedLLM({"plan": PlanOutput(...), "write": ["draft 1", "draft 2"]})`.

    A handler is a fixed value, a list (answers popped in order, last one repeats) or a
    callable (system, user) -> value. Every call costs `usd_per_call`, to test cost caps.
    """

    def __init__(self, handlers: dict[str, Handler], usd_per_call: float = 0.001):
        self.handlers = handlers
        self.usd_per_call = usd_per_call
        self.calls: list[tuple[str, str]] = []  # (node, user prompt)

    def _answer(self, node: str, system: str, user: str):
        self.calls.append((node, user))
        h = self.handlers[node]
        if isinstance(h, list):
            return h.pop(0) if len(h) > 1 else h[0]
        if callable(h) and not isinstance(h, type):
            return h(system, user)
        return h

    def _usage(self) -> Usage:
        return Usage("scripted", 100, 50, self.usd_per_call)

    async def structured(self, node: str, schema: type[T], system: str, user: str):
        return self._answer(node, system, user), self._usage()

    async def text(self, node: str, system: str, user: str):
        return self._answer(node, system, user), self._usage()


WORD = re.compile(r"[a-z0-9]+")
STOP = set(
    [
        "the",
        "a",
        "an",
        "of",
        "in",
        "on",
        "for",
        "and",
        "or",
        "to",
        "was",
        "were",
        "is",
        "what",
        "how",
        "did",
        "does",
        "its",
        "their",
    ]
)


def _words(text: str) -> set[str]:
    return {w for w in WORD.findall(text.lower()) if w not in STOP and len(w) > 2}


class OfflineLLM:
    """Keyword heuristics. Good enough to drive the graph end to end; not a real model."""

    def _usage(self) -> Usage:
        return Usage("offline-fake", 0, 0, 0.0)

    async def structured(self, node: str, schema: type[T], system: str, user: str):
        if schema is PlanOutput:
            return self._plan(user), self._usage()
        if schema is ExtractOutput:
            return self._extract(user), self._usage()
        if schema is VerifyOutput:
            ids = [int(i) for i in re.findall(r"^\[C(\d+)\]", user, re.M)]
            verdicts = [ClaimVerdict(claim_id=i, supported=True, reason="offline") for i in ids]
            return VerifyOutput(verdicts=verdicts), self._usage()
        raise NotImplementedError(schema)

    async def text(self, node: str, system: str, user: str):
        if node == "write":
            return self._write(user), self._usage()
        if node == "revise":
            return self._revise(user), self._usage()
        raise NotImplementedError(node)

    def _plan(self, user: str) -> PlanOutput:
        question = user.split("Question:", 1)[-1].strip()
        tickers = []
        for token in re.findall(r"[A-Za-z][A-Za-z&.-]+", question):
            t = normalize_company(token)
            if t and t not in tickers:
                tickers.append(t)
        year = re.search(r"\b(20\d\d)\b", question)
        q = question.lower()
        section = (
            "1A" if "risk" in q else "7" if re.search(r"revenue|margin|income|grow", q) else None
        )
        subs = [
            PlannedSubQuestion(
                question=f"{question} ({t})",
                company=t,
                section=section,
                search_query=question,
                period="specific" if year else "any",
                fiscal_year=int(year.group(1)) if year else None,
            )
            for t in tickers or [None]
        ]
        return PlanOutput(sub_questions=subs)

    def _extract(self, user: str) -> ExtractOutput:
        sub_q = re.search(r"Sub-question: (.*)", user)
        wanted = _words(sub_q.group(1) if sub_q else "")
        found = []
        for n, body in re.findall(r"^\[P(\d+)\] .*\n((?:(?!\[P\d+\]).*\n?)*)", user, re.M):
            best, best_score = None, 1
            for line in body.splitlines():
                score = len(wanted & _words(line))
                if score > best_score:
                    best, best_score = line.strip(), score
            if best:
                found.append((best_score, ExtractedQuote(passage=int(n), quote=best)))
        found.sort(key=lambda x: -x[0])
        evidence = [q for _, q in found[:2]]
        return ExtractOutput(evidence=evidence, sufficient=bool(evidence))

    def _write(self, user: str) -> str:
        lines = ["## Findings (offline demo: quotes stitched together, not a real model)", ""]
        for eid, quote in re.findall(r"^\[(E\d+)\] [^\n]*\n\s*Quote: (.*)$", user, re.M):
            # Cite every sentence of the quote, as the real writer is told to.
            sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", quote.strip())
            lines.append("- " + " ".join(f"{s.rstrip('. ')} [{eid}]." for s in sentences))
        return "\n".join(lines)

    def _revise(self, user: str) -> str:
        draft = user.split("Report:\n", 1)[-1].split("\n\nFailed claims:", 1)[0]
        for bad in re.findall(r"^\[C\d+\] (.*?) -- ", user, re.M):
            draft = "\n".join(line for line in draft.splitlines() if bad not in line)
        return draft
