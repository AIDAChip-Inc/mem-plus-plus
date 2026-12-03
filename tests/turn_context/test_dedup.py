"""Live-context dedup: same-session memories written fewer than
``dedup_resumed_chars`` (200k) of chat before the request, or
``dedup_rebuilt_chars`` (20k) after a rebuilt agent session, are dropped before
the gate; every other memory is kept."""
import asyncio
from datetime import UTC, datetime, timedelta, timezone

import pytest

from memory.turn_context import TurnContextConfig
from memory.turn_context import Path, Resume, select_turn_context
from tests.turn_context.fakes import (
    FakeClock,
    FakeGate,
    FakeLane,
    FakeLiveContext,
    cand,
    ports,
    turn,
)

CFG = TurnContextConfig()
T0 = datetime(2026, 11, 1, 12, 0)


def _at(minutes: int) -> datetime:
    return T0 + timedelta(minutes=minutes)


def _mine(memory_id: str, minutes: int):
    return cand(memory_id, session_id="s1", created_at=_at(minutes))


async def _run(rows, chat, *, t=None, config=CFG, gate=None, live=None):
    """``chat``: {minute: chars} of the session's messages."""
    gate = gate or FakeGate(keep={c.memory_id: 0.9 for c in rows})
    live = live or FakeLiveContext(chat=[(_at(m), n) for m, n in chat.items()])
    r = await select_turn_context(t or turn(), ports(recall=FakeLane(rows), live_context=live, gate=gate), config)
    return r, gate, live


def _ids(rows):
    return [c.memory_id for c in rows]


@pytest.mark.parametrize(("chars", "dropped"), [(0, True), (199_999, True), (200_000, False), (200_001, False)])
async def test_the_resumed_window_is_200k_chars_exclusive(chars, dropped):
    r, gate, live = await _run([_mine("a", 1), cand("b")], {0: 10**6, 2: chars})
    assert _ids(gate.calls[0][2]) == (["b"] if dropped else ["a", "b"])
    assert r.deduped == (1 if dropped else 0)
    assert live.calls == [(turn(), 200_000)]
    assert r.pool_size == (1 if dropped else 2)
    assert not r.dedup_failed


@pytest.mark.parametrize(("chars", "dropped"), [(19_999, True), (20_000, False), (20_001, False),
                                                (150_000, False)])
async def test_a_rebuilt_session_uses_the_20k_window(chars, dropped):
    t = turn(resume=Resume.rebuilt)
    r, gate, live = await _run([_mine("a", 1), cand("b")], {2: chars}, t=t)
    assert _ids(gate.calls[0][2]) == (["b"] if dropped else ["a", "b"])
    assert r.deduped == (1 if dropped else 0)
    assert live.calls == [(t, 20_000)]


async def test_memories_of_other_sessions_or_without_provenance_are_never_dropped():
    rows = [cand("other", session_id="s2", created_at=_at(1)), cand("bare"),
            cand("no_time", session_id="s1"), _mine("mine", 2)]
    r, gate, _ = await _run(rows, {})  # an empty session: everything it wrote is live
    assert _ids(gate.calls[0][2]) == ["other", "bare", "no_time"]
    assert r.deduped == 1


async def test_each_memory_is_judged_by_its_own_distance():
    rows = [_mine("old", 1), _mine("mid", 3), _mine("new", 5)]
    r, gate, _ = await _run(rows, {2: 250_000, 4: 200_000, 6: 12})
    assert _ids(gate.calls[0][2]) == ["old", "mid"]
    assert r.deduped == 1
    # The dropped rows ride the result, for a session that turns out not to hold the chat.
    assert _ids(r.live) == ["new"]


async def test_chat_at_or_after_the_request_is_not_counted():
    t = turn(requested_at=_at(10))
    r, gate, _ = await _run([_mine("a", 1), cand("b")], {2: 199_999, 10: 1, 11: 10**6}, t=t)
    assert _ids(gate.calls[0][2]) == ["b"]
    assert r.deduped == 1


async def test_an_aware_created_at_is_compared_in_utc():
    aware = _at(3).replace(tzinfo=UTC).astimezone(timezone(timedelta(hours=-5)))
    r, _, _ = await _run([cand("a", session_id="s1", created_at=aware)], {2: 200_000})
    assert r.deduped == 1  # 07:03 local is 12:03 UTC, after the horizon at 12:02


async def test_a_turn_without_a_chat_session_reads_nothing_and_keeps_everything():
    r, gate, live = await _run([_mine("a", 1)], {}, t=turn(chat_session_id=None))
    assert _ids(gate.calls[0][2]) == ["a"]
    assert (r.deduped, r.dedup_failed, live.calls) == (0, False, [])


async def test_a_zero_window_reads_nothing_and_keeps_everything():
    config = CFG.model_copy(update={"dedup_resumed_chars": 0, "dedup_rebuilt_chars": 0})
    r, gate, live = await _run([_mine("a", 1)], {}, config=config)
    assert _ids(gate.calls[0][2]) == ["a"]
    assert live.calls == []


@pytest.mark.parametrize("live", [FakeLiveContext(error=RuntimeError("db down")),
                                  FakeLiveContext(delay=5.0)])
async def test_an_unreadable_chat_drops_nothing_and_is_reported(live):
    config = CFG.model_copy(update={"search_timeout_seconds": 0.05})
    r, gate, _ = await _run([_mine("a", 1), cand("b")], {}, live=live, config=config)
    assert _ids(gate.calls[0][2]) == ["a", "b"]
    assert (r.deduped, r.dedup_failed, r.path) == (0, True, Path.gate)


async def test_the_chat_is_read_alongside_the_lanes():
    live = FakeLiveContext()

    class LaneWaitingForTheRead(FakeLane):
        async def search(self, turn, window):
            while not live.calls:  # read one after the other, this never ends: the lane times out
                await asyncio.sleep(0.01)
            return await super().search(turn, window)

    config = CFG.model_copy(update={"search_timeout_seconds": 1.0})
    r = await select_turn_context(turn(), ports(recall=LaneWaitingForTheRead([_mine("a", 1)]),
                                                live_context=live), config)
    assert not r.lanes[0].failed
    assert (r.deduped, r.dedup_failed) == (1, False)


async def test_an_aware_horizon_is_compared_in_utc():
    class Aware(FakeLiveContext):
        async def horizon(self, turn, chars):
            return _at(2).replace(tzinfo=UTC).astimezone(timezone(timedelta(hours=3)))

    r, gate, _ = await _run([_mine("old", 1), _mine("new", 3)], {}, live=Aware())
    assert _ids(gate.calls[0][2]) == ["old"]
    assert (r.deduped, r.dedup_failed) == (1, False)


async def test_a_read_that_answers_past_its_deadline_drops_nothing():
    # As a port that swallowed the cancellation: it answers, but the clock says too late.
    slow = FakeClock(step=11.0)  # every read of the clock moves past search_timeout_seconds (10)
    p = ports(recall=FakeLane([_mine("a", 1), cand("b")]), live_context=FakeLiveContext(), clock=slow)
    r = await select_turn_context(turn(), p, CFG)
    assert (r.deduped, r.dedup_failed, r.pool_size) == (0, True, 2)


async def test_the_kill_switch_path_injects_the_deduped_pool():
    config = CFG.model_copy(update={"enabled": False, "no_llm_max_rows": 2})
    r, gate, _ = await _run([_mine("a", 1), cand("b"), cand("c")], {}, config=config)
    assert r.path is Path.disabled
    assert _ids(r.injected) == ["b", "c"]
    assert gate.calls == []


async def test_a_failed_gate_injects_the_deduped_pool():
    r, _, _ = await _run([_mine("a", 1), cand("b")], {}, gate=FakeGate(error=RuntimeError("boom")))
    assert r.path is Path.failed
    assert _ids(r.injected) == ["b"]
    assert r.deduped == 1


async def test_a_pool_that_is_all_live_skips_the_gate():
    r, gate, _ = await _run([_mine("a", 1), _mine("b", 2)], {})
    assert r.path is Path.empty
    assert (r.injected, r.pool_size, r.deduped) == ((), 0, 2)
    assert gate.calls == []


async def test_a_message_at_the_memorys_own_instant_is_not_after_it():
    # chars_between is strictly after created_at: the 200k message at the same instant does not count.
    r, gate, _ = await _run([_mine("a", 2), cand("b")], {2: 200_000})
    assert _ids(gate.calls[0][2]) == ["b"]
    assert r.deduped == 1
