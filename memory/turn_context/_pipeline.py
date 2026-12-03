"""``select_turn_context``'s body: window -> lanes -> one pool -> live-context
dedup -> gate or the no-LLM path -> one ``TurnContext``, recorded once. A port
that raises or runs past its deadline degrades the turn and is reported in the
result; cancellation of the caller propagates."""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, datetime


from ._config import TurnContextConfig
from ._ports import CandidateLane, Ports
from ._types import (
    Candidate,
    Failure,
    GateFailed,
    GateReply,
    Label,
    LaneStat,
    Path,
    Resume,
    Turn,
    TurnContext,
    Verdict,
    Window,
)
from ._version import pipeline_version
from ._window import WINDOW, build_window

logger = logging.getLogger(__name__)


async def _window(turn: Turn, ports: Ports, timeout: float) -> tuple[Window, bool]:
    try:
        messages = await asyncio.wait_for(ports.window.messages(turn, WINDOW.messages), timeout)
    except Exception:
        logger.warning("turn_context: window load failed; querying with the request alone", exc_info=True)
        return build_window([], turn.request), True
    return build_window(messages, turn.request), False


async def _search(name: str, port: CandidateLane | None, turn: Turn, window: Window,
                  timeout: float) -> tuple[LaneStat, Sequence[Candidate]]:
    if port is None:
        logger.warning("turn_context: lane %s is configured but not wired; pooling the others", name)
        return LaneStat(name, 0, failed=True), ()
    try:
        rows = tuple(await asyncio.wait_for(port.search(turn, window), timeout))
    except Exception:
        logger.warning("turn_context: lane %s failed; pooling the others", name, exc_info=True)
        return LaneStat(name, 0, failed=True), ()
    return LaneStat(name, len(rows), failed=False, ids=tuple(c.memory_id for c in rows)), rows


def _fuse(results: Sequence[tuple[LaneStat, Sequence[Candidate]]]) -> tuple[Candidate, ...]:
    """One pool, deduped by memory id, in lane order then rank; each candidate
    names every lane that returned it."""
    pool: dict[str, Candidate] = {}
    for stat, rows in results:
        for c in rows:
            prev = pool.get(c.memory_id)
            if prev is None:
                pool[c.memory_id] = replace(c, lanes=(stat.lane,))
            elif stat.lane not in prev.lanes:
                pool[c.memory_id] = replace(prev, lanes=(*prev.lanes, stat.lane))
    return tuple(pool.values())


def _naive_utc(at: datetime) -> datetime:
    return at.astimezone(UTC).replace(tzinfo=None) if at.tzinfo else at


def _never(_: Candidate) -> bool:
    return False


async def _live_test(turn: Turn, ports: Ports, config: TurnContextConfig) -> tuple[Callable[[Candidate], bool], bool]:
    """Which candidates are still in the agent's live context, and whether the
    chat could not be read (then none are: dedup only drops what it can show is
    live). Needs only the turn, so it is read alongside the lanes.

    A memory is live when this chat session wrote it at or after the session's
    horizon (``LiveContext.horizon``): fewer than ``dedup_resumed_chars`` of chat
    came after it, or ``dedup_rebuilt_chars`` when the SDK session was rebuilt
    from the recent history instead of resumed. Memories of other sessions, or
    without provenance, never are. Context compaction is not modelled: a memory
    compacted out of the context still counts as live."""
    chars = config.dedup_rebuilt_chars if turn.resume is Resume.rebuilt else config.dedup_resumed_chars
    if not turn.chat_session_id or chars <= 0:
        return _never, False
    started = ports.clock.monotonic()
    try:
        horizon = await asyncio.wait_for(ports.live_context.horizon(turn, chars), config.search_timeout_seconds)
    except Exception:
        logger.warning("turn_context: live-context read failed; deduping nothing", exc_info=True)
        return _never, True
    if ports.clock.monotonic() - started > config.search_timeout_seconds:
        # A port that swallowed the cancellation and answered late is not used.
        logger.warning("turn_context: live-context read answered past its deadline; deduping nothing")
        return _never, True
    if horizon is not None:
        horizon = _naive_utc(horizon)

    def live(c: Candidate) -> bool:
        return (c.session_id == turn.chat_session_id and c.created_at is not None
                and (horizon is None or _naive_utc(c.created_at) >= horizon))
    return live, False


def _configured_lanes(ports: Ports, config: TurnContextConfig) -> list[tuple[str, CandidateLane | None]]:
    """``config.lanes`` in order, each with its wired port (None: not wired)."""
    wired = {lane.name: lane.port for lane in ports.lanes}
    return [(lane.name, wired.get(lane.name)) for lane in config.lanes]


def _apply(pool: Sequence[Candidate], reply: GateReply) -> tuple[tuple[Candidate, ...], tuple[Verdict, ...], int]:
    """Injected rows (kept and maybe, pool order), one verdict per pool memory,
    and how many gate ids were not in the pool."""
    ids = {c.memory_id for c in pool}
    labelled: dict[str, Verdict] = {}
    unknown = 0
    for v in reply.verdicts:
        if v.memory_id not in ids:
            unknown += 1
        else:
            labelled.setdefault(v.memory_id, v)
    verdicts = tuple(labelled.get(c.memory_id) or Verdict(c.memory_id, Label.drop, None) for c in pool)
    injected = tuple(c for c, v in zip(pool, verdicts, strict=True) if v.label is not Label.drop)
    return injected, verdicts, unknown


async def _window_and_lanes(turn: Turn, ports: Ports, config: TurnContextConfig
                            ) -> tuple[Window, bool, list[tuple[LaneStat, Sequence[Candidate]]]]:
    window, window_failed = await _window(turn, ports, config.search_timeout_seconds)
    searched = await asyncio.gather(*(_search(name, port, turn, window, config.search_timeout_seconds)
                                      for name, port in _configured_lanes(ports, config)))
    return window, window_failed, searched


async def run(turn: Turn, ports: Ports, config: TurnContextConfig) -> TurnContext:
    version = pipeline_version(config, ports.gate.version_inputs())
    started = ports.clock.monotonic()
    (window, window_failed, searched), (live, dedup_failed) = await asyncio.gather(
        _window_and_lanes(turn, ports, config), _live_test(turn, ports, config))
    lanes = tuple(stat for stat, _ in searched)
    fused = _fuse(searched)
    pool = tuple(c for c in fused if not live(c))
    held = tuple(c for c in fused if live(c))
    deduped = len(held)

    injected: tuple[Candidate, ...] = pool[:config.no_llm_max_rows]
    verdicts: tuple[Verdict, ...] = ()
    unknown, usage, gate_latency = 0, (), None
    failure: Failure | None = None
    unmetered = 0
    if not pool:
        path = Path.empty
    elif not config.enabled:
        path = Path.disabled
    else:
        gate_started = ports.clock.monotonic()
        reply: GateReply | None = None
        try:
            reply = await asyncio.wait_for(ports.gate.judge(turn, window, pool), config.total_cap_seconds)
        except GateFailed as exc:
            logger.warning("turn_context: gate failed (%s); injecting the bounded pool", exc.reason.value)
            usage, failure, unmetered = exc.usage, exc.reason, exc.unmetered
        except TimeoutError:
            logger.warning("turn_context: gate ran past total_cap_seconds; injecting the bounded pool")
            # Cut off mid-call: possibly billed, at a cost unknown here.
            failure, unmetered = Failure.cap, 1
        except Exception:
            logger.warning("turn_context: gate failed; injecting the bounded pool", exc_info=True)
            failure = Failure.other
        gate_latency = ports.clock.monotonic() - gate_started
        if reply is not None and gate_latency > config.total_cap_seconds:
            # A gate that swallowed the cancellation and answered late is not used.
            logger.warning("turn_context: gate answered past total_cap_seconds; injecting the bounded pool")
            reply, usage, failure, unmetered = None, reply.usage, Failure.cap, reply.unmetered
        if reply is None:
            path = Path.failed
        else:
            path = Path.gate
            injected, verdicts, unknown = _apply(pool, reply)
            usage, unmetered = reply.usage, reply.unmetered

    result = TurnContext(
        injected=injected, verdicts=verdicts, path=path, lanes=lanes, pool_size=len(pool),
        deduped=deduped, dedup_failed=dedup_failed, unknown_ids=unknown, window_failed=window_failed, usage=usage,
        latency_seconds=ports.clock.monotonic() - started, gate_latency_seconds=gate_latency,
        pipeline_version=version, live=held, pool_ids=tuple(c.memory_id for c in pool),
        failure=failure, unmetered_calls=unmetered,
    )
    try:
        ports.telemetry.record(turn, result)
    except Exception:
        logger.warning("turn_context: telemetry failed", exc_info=True)
    return result
