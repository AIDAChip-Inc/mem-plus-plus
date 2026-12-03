"""The ports ``select_turn_context`` depends on.

Each is a ``Protocol``; the Mem++ adapters (``memory.turn_context.adapters``)
and the test fakes (``tests/turn_context/fakes.py``) both implement them. Every
call gets the ``Turn``, so an adapter reads only inside ``turn.scope``.
"""
from __future__ import annotations

import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol

from ._types import Candidate, GateReply, Message, Turn, TurnContext, Window


class WindowSource(Protocol):
    async def messages(self, turn: Turn, limit: int) -> Sequence[Message]:
        """The last ``limit`` persisted user/agent messages of the turn's chat
        session before the request, oldest first (an ``assistant`` role maps
        to ``agent``: the window renders ``AGENT:``)."""
        ...


class CandidateLane(Protocol):
    async def search(self, turn: Turn, window: Window) -> Iterable[Candidate]:
        """This lane's candidates (finite), best first, under the store's usual
        visibility rules. Raises on failure (or runs past
        ``search_timeout_seconds``); the turn goes on without the lane."""
        ...


class LiveContext(Protocol):
    async def horizon(self, turn: Turn, chars: int) -> datetime | None:
        """Walking ``turn.chat_session_id``'s messages persisted strictly before
        ``turn.requested_at`` newest first, the ``created_at`` (naive UTC) of the
        one that brings their summed content length to ``chars`` or more; None
        when the whole session holds fewer. A memory written before it has at
        least ``chars`` of chat after it; one written at or after it has fewer,
        so it is still in the agent's live context. Raises on failure; the turn
        then drops nothing."""
        ...


class Gate(Protocol):
    """Any gate: the listwise LLM gate or a non-LLM one."""

    def version_inputs(self) -> Mapping[str, object]:
        """JSON-able values this gate's judgement depends on (its config, and for
        an LLM gate its prompt, schema and render), hashed into ``pipeline_version``.
        Leave out what never changes a verdict, such as timeouts."""
        ...

    async def judge(self, turn: Turn, window: Window, pool: Sequence[Candidate]) -> GateReply:
        """Judge the whole pool. Whatever the gate needs (render, seeded
        shuffle, its own timeout) lives behind this port, which
        answers or raises ``GateFailed`` (with the calls it billed) inside
        ``total_cap_seconds``; the facade's own cap is only a backstop, and a
        gate it cuts off counts as one call of unknown cost (``unmetered_calls``)."""
        ...


class Clock(Protocol):
    def monotonic(self) -> float: ...


class Telemetry(Protocol):
    def record(self, turn: Turn, result: TurnContext) -> None:
        """Numbers and closed-set labels only, never ids, memory or chat text."""
        ...


class SystemClock:
    def monotonic(self) -> float:
        return time.monotonic()


@dataclass(frozen=True)
class NamedLane:
    name: str
    port: CandidateLane


@dataclass(frozen=True)
class Ports:
    """``lanes``: the wired adapters by name. ``config.lanes`` picks which run
    and their fusion order; a configured lane with no adapter counts as failed."""

    window: WindowSource
    lanes: tuple[NamedLane, ...]
    live_context: LiveContext
    gate: Gate
    telemetry: Telemetry
    clock: Clock = field(default_factory=SystemClock)
