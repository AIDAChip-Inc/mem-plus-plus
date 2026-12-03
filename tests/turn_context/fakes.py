"""In-memory fakes for every turn_context port; the Mem++ adapters implement
the same Protocols."""
from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime

from memory.turn_context import (
    Candidate,
    GateReply,
    Label,
    Message,
    NamedLane,
    Ports,
    Resume,
    Scope,
    Turn,
    TurnContext,
    Usage,
    Verdict,
    Window,
)

REQUESTED_AT = datetime(2026, 11, 1, 18, 0)


def turn(**overrides) -> Turn:
    base = dict(turn_id="t1", chat_session_id="s1", request="how do I tune the cache?",
                scope=Scope(customer_id="c1", project_id="p1", user_id="u1"),
                agent_type="assistant", resume=Resume.resumed,
                requested_at=REQUESTED_AT)
    return Turn(**{**base, **overrides})


def cand(memory_id: str, content: str = "", summary: str = "", **fields) -> Candidate:
    return Candidate(memory_id=memory_id, content=content or f"text of {memory_id}", summary=summary, **fields)


@dataclass
class FakeWindow:
    messages_: Sequence[Message] = ()
    error: Exception | None = None
    delay: float = 0.0
    calls: list[tuple[Turn, int]] = field(default_factory=list)

    async def messages(self, turn: Turn, limit: int) -> Sequence[Message]:
        self.calls.append((turn, limit))
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return list(self.messages_)[-limit:]


@dataclass
class FakeLane:
    rows: Sequence[Candidate] = ()
    error: Exception | None = None
    delay: float = 0.0
    calls: list[tuple[Turn, Window]] = field(default_factory=list)

    async def search(self, turn: Turn, window: Window) -> Sequence[Candidate]:
        self.calls.append((turn, window))
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return list(self.rows)


@dataclass
class FakeLiveContext:
    """The session's chat as ``(created_at, chars)``, cut as ``LiveContext.horizon`` documents."""

    chat: Sequence[tuple[datetime, int]] = ()
    error: Exception | None = None
    delay: float = 0.0
    calls: list[tuple[Turn, int]] = field(default_factory=list)

    async def horizon(self, turn: Turn, chars: int) -> datetime | None:
        self.calls.append((turn, chars))
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        total = 0
        for at, n in sorted((m for m in self.chat if m[0] < turn.requested_at), reverse=True):
            total += n
            if total >= chars:
                return at
        return None


@dataclass
class FakeGate:
    """Keeps ``keep``, marks ``maybe``; ``delay`` sleeps first, ``error`` raises."""

    keep: dict[str, float] = field(default_factory=dict)
    maybe: Sequence[str] = ()
    usage: Sequence[Usage] = (Usage(model="claude-opus-5-5", input_tokens=900, output_tokens=120, usd=0.15),)
    delay: float = 0.0
    error: Exception | None = None
    inputs: dict = field(default_factory=lambda: {"kind": "fake"})
    calls: list[tuple[Turn, Window, tuple[Candidate, ...]]] = field(default_factory=list)

    def version_inputs(self) -> dict:
        return self.inputs

    async def judge(self, turn: Turn, window: Window, pool: Sequence[Candidate]) -> GateReply:
        self.calls.append((turn, window, tuple(pool)))
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        verdicts = [Verdict(i, Label.keep, s) for i, s in self.keep.items()]
        verdicts += [Verdict(i, Label.maybe, None) for i in self.maybe]
        return GateReply(verdicts=tuple(verdicts), usage=tuple(self.usage))


@dataclass
class KeepAllGate:
    """Keeps every pool memory, in pool order, and bills nothing: the suite's
    hermetic gate for turns that run the module (``conftest``)."""

    calls: list[tuple[Turn, Window, tuple[Candidate, ...]]] = field(default_factory=list)

    def version_inputs(self) -> dict:
        return {"kind": "keep_all"}

    async def judge(self, turn: Turn, window: Window, pool: Sequence[Candidate]) -> GateReply:
        self.calls.append((turn, window, tuple(pool)))
        return GateReply(verdicts=tuple(Verdict(c.memory_id, Label.keep, 1.0) for c in pool), usage=())


@dataclass
class FakeClock:
    """Each read advances by ``step`` seconds."""

    now: float = 100.0
    step: float = 0.5

    def monotonic(self) -> float:
        self.now += self.step
        return self.now


@dataclass
class FakeTelemetry:
    records: list[tuple[Turn, TurnContext]] = field(default_factory=list)
    error: Exception | None = None

    def record(self, turn: Turn, result: TurnContext) -> None:
        self.records.append((turn, result))
        if self.error:
            raise self.error


def ports(*, window=None, recall=None, vector=None, keyword=None, lanes=None, live_context=None, gate=None,
          telemetry=None, clock=None) -> Ports:
    """The three default lanes by default; ``lanes`` replaces them outright."""
    if lanes is None:
        lanes = (NamedLane("recall", recall or FakeLane()), NamedLane("vector", vector or FakeLane()),
                 NamedLane("keyword", keyword or FakeLane()))
    return Ports(window=window or FakeWindow(), lanes=tuple(lanes), live_context=live_context or FakeLiveContext(),
                 gate=gate or FakeGate(),
                 telemetry=telemetry or FakeTelemetry(), clock=clock or FakeClock())
