"""The typed inputs and outputs of ``select_turn_context``.

Ids and numbers only ride telemetry; memory and chat text stay in
``Candidate`` / ``Window`` and never leave the turn.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Literal


class Resume(StrEnum):
    """How this turn's agent session started: it sets the live-context dedup window."""

    resumed = "resumed"
    rebuilt = "rebuilt"


@dataclass(frozen=True)
class Scope:
    """Whose memories a turn may read. ``customer_id`` is the tenant (in Mem++
    terms the namespace the corpus statistics are kept per)."""

    customer_id: str
    project_id: str | None
    user_id: str


@dataclass(frozen=True)
class Turn:
    """One agent turn. ``turn_id`` seeds the gate's pool shuffle, so a turn
    replays exactly.
    ``requested_at`` (naive UTC): when the request arrived, stamped before it is
    persisted. The live-context dedup counts only chat persisted strictly before
    it, so a replay and the live path cut alike."""

    turn_id: str
    chat_session_id: str | None
    request: str
    scope: Scope
    agent_type: str
    resume: Resume
    requested_at: datetime


@dataclass(frozen=True)
class Message:
    """One persisted chat message, rendered ``USER: ...`` / ``AGENT: ...``."""

    role: Literal["user", "agent"]
    content: str


@dataclass(frozen=True)
class Window:
    """``conversation`` is what the gate reads; ``search_query`` feeds the lanes."""

    conversation: str
    search_query: str


@dataclass(frozen=True)
class Candidate:
    """One memory a lane returned. ``lanes`` is set by fusion: the names of
    every lane that returned it, in fusion order. ``session_id`` (the chat
    session it was captured in) and ``created_at`` are its provenance, which
    the live-context dedup reads; a memory missing either is never deduped.
    ``author``: for a row another user wrote, that teammate's display name,
    which the gate prompt names the row's speakers with; None for the caller's
    own rows."""

    memory_id: str
    content: str
    summary: str = ""
    lanes: tuple[str, ...] = ()
    session_id: str | None = None
    created_at: datetime | None = None
    author: str | None = None


@dataclass(frozen=True)
class LaneStat:
    """One lane's answer: ``ids`` are its candidates in rank order (before
    fusion and dedup)."""

    lane: str
    size: int
    failed: bool
    ids: tuple[str, ...] = ()


#: The listwise gate's class of a kept memory.
KeptAs = Literal["needed", "related"]


#: Whether a turn's search lanes answered: ``all_failed`` tells a pool emptied
#: by failing lanes apart from one whose lanes found nothing.
LaneOutcome = Literal["ok", "partial", "all_failed"]


class Label(StrEnum):
    keep = "keep"
    maybe = "maybe"
    drop = "drop"


@dataclass(frozen=True)
class Verdict:
    """``kept_as``: the listwise gate's class of a kept memory (``needed``
    for this message, or ``related`` background); None for maybe rows and for
    a gate that does not class (plain keep). Every kept row is ``Label.keep``
    either way: the facade treats them alike; only delivery order reads it."""

    memory_id: str
    label: Label
    score: float | None
    kept_as: KeptAs | None = None


@dataclass(frozen=True)
class Usage:
    """One billed model call; a gate that calls no model reports none."""

    model: str
    input_tokens: int
    output_tokens: int
    usd: float


@dataclass(frozen=True)
class GateReply:
    """The gate's labels (keep and maybe; anything unlabelled is dropped) and
    every call it billed (empty for a gate that bills none)."""

    verdicts: tuple[Verdict, ...]
    usage: tuple[Usage, ...]
    #: Calls sent whose cost is unknown (e.g. a model with no listed price).
    unmetered: int = 0


class Failure(StrEnum):
    """Why the gate gave no answer: a closed label."""

    #: The gate model's breaker is open: no call was made.
    breaker_open = "breaker_open"
    #: No time or worker thread was left for the call before the deadline.
    no_time = "no_time"
    #: The call ran out its timeout.
    timeout = "timeout"
    #: The call failed before its timeout (transport or provider error).
    error = "error"
    #: The reply was cut at ``max_tokens``.
    truncated = "truncated"
    #: The reply failed the schema.
    schema = "schema"
    #: The facade's ``total_cap_seconds`` backstop cut the gate off.
    cap = "cap"
    #: The gate raised something other than ``GateFailed``.
    other = "other"


class GateFailed(Exception):
    """The gate gave no answer, for ``reason``. ``usage`` carries every call
    billed on the way, so a failed turn's cost is still recorded;
    ``unmetered`` counts calls sent whose cost is unknown."""

    def __init__(self, message: str, usage: tuple[Usage, ...] = (), *,
                 reason: Failure = Failure.error, unmetered: int = 0):
        super().__init__(message)
        self.usage = usage
        self.reason = reason
        self.unmetered = unmetered


class Path(StrEnum):
    """How the injected rows were chosen."""

    gate = "gate"
    #: The switch is off: the bounded no-LLM pool.
    disabled = "disabled"
    #: The gate failed or ran past the total cap: the bounded no-LLM pool.
    failed = "failed"
    #: No lane returned a candidate: nothing to judge or inject.
    empty = "empty"


#: ``TurnContext.delivered`` groups: kept by class (None: a gate that does not class), maybe, unjudged.
_KEPT_RANK = {"needed": 0, "related": 1, None: 2}
_MAYBE, _UNJUDGED = 3, 4


@dataclass(frozen=True)
class TurnContext:
    """What ``select_turn_context`` decided for one turn.

    ``verdicts`` has one entry per pool memory on the gate paths and none on
    the no-LLM paths; ``unknown_ids`` counts gate ids that were not in the pool.
    ``pool_size`` counts the pool after the live-context dedup, ``deduped`` the
    same-session memories it dropped as still in the live context (``live``
    holds them, for a caller whose session turns out not to hold the chat);
    ``dedup_failed``: the chat could not be read, so nothing was dropped."""

    injected: tuple[Candidate, ...]
    verdicts: tuple[Verdict, ...]
    path: Path
    lanes: tuple[LaneStat, ...]
    pool_size: int
    deduped: int
    dedup_failed: bool
    unknown_ids: int
    window_failed: bool
    usage: tuple[Usage, ...]
    latency_seconds: float
    gate_latency_seconds: float | None
    pipeline_version: str
    live: tuple[Candidate, ...] = ()
    #: The pool's memory ids (after dedup) in fusion order, on every path.
    pool_ids: tuple[str, ...] = ()
    #: Why the gate gave no answer (``Path.failed`` only).
    failure: Failure | None = None
    #: Gate calls sent whose cost is unknown (a gate cut off by the cap counts
    #: as one): ``usd`` under-reports by them.
    unmetered_calls: int = 0

    @property
    def delivered(self) -> tuple[Candidate, ...]:
        """``injected`` in the order it fills a memory budget:

        1. kept rows the gate classed ``needed``, then kept ``related`` rows,
           then plain kept rows (a gate that does not class, e.g. a non-LLM
           gate), then ``maybe`` rows, then rows with no verdict (the no-LLM
           paths);
        2. inside the three kept groups, gate score highest first (no score: last);
        3. otherwise, and on ties, pool order (lane order, then rank)."""
        verdicts = {v.memory_id: v for v in self.verdicts}

        def key(item: tuple[int, Candidate]) -> tuple[int, float, int]:
            pos, row = item
            v = verdicts.get(row.memory_id)
            if v is None:
                return _UNJUDGED, 0.0, pos
            if v.label is Label.maybe:
                return _MAYBE, 0.0, pos
            return _KEPT_RANK[v.kept_as], (math.inf if v.score is None else -v.score), pos

        return tuple(row for _, row in sorted(enumerate(self.injected), key=key))

    @property
    def lane_outcome(self) -> LaneOutcome:
        """``all_failed`` when every searched lane failed (the pool is then
        empty for want of an answer, not of matches), ``partial`` when some did."""
        failed = sum(stat.failed for stat in self.lanes)
        if not failed:
            return "ok"
        return "all_failed" if failed == len(self.lanes) else "partial"

    @property
    def injected_chars(self) -> int:
        return sum(len(c.content) for c in self.injected)

    @property
    def usd(self) -> float:
        return sum(u.usd for u in self.usage)
