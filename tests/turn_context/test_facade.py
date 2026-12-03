"""select_turn_context: the facade over the ports, end to end with fakes.

Lanes, dedup and the gate's own behaviour are tested apart; these tests pin the
contract they plug into: window -> three lanes -> one pool -> gate (or the
no-LLM path) -> one typed result, recorded once."""
import pytest

from memory.turn_context import TurnContextConfig
from memory.turn_context import (
    Failure,
    GateFailed,
    Label,
    Message,
    NamedLane,
    Path,
    Resume,
    TurnContext,
    Usage,
    pipeline_version,
    select_turn_context,
)
from tests.turn_context.fakes import (
    FakeClock,
    FakeGate,
    FakeLane,
    FakeTelemetry,
    FakeWindow,
    cand,
    ports,
    turn,
)

CFG = TurnContextConfig()


async def _select(p, *, config=CFG, t=None):
    return await select_turn_context(t or turn(), p, config)


async def test_gate_path_returns_kept_and_maybe_with_scores():
    gate = FakeGate(keep={"a": 0.9}, maybe=["c"])
    p = ports(recall=FakeLane([cand("a"), cand("b")]), vector=FakeLane([cand("c")]), gate=gate)
    r = await _select(p)
    assert isinstance(r, TurnContext)
    assert r.path is Path.gate
    assert [c.memory_id for c in r.injected] == ["a", "c"]
    assert [(v.memory_id, v.label, v.score) for v in r.verdicts] == [
        ("a", Label.keep, 0.9), ("b", Label.drop, None), ("c", Label.maybe, None)]
    assert r.usage == gate.usage
    assert r.usd == pytest.approx(0.15)
    assert r.injected_chars == len("text of a") + len("text of c")
    assert r.pipeline_version == pipeline_version(CFG, gate.version_inputs())


async def test_the_pool_is_one_list_deduped_by_id_in_lane_order():
    gate = FakeGate()
    p = ports(recall=FakeLane([cand("a"), cand("b")]), vector=FakeLane([cand("b"), cand("c")]),
              keyword=FakeLane([cand("c"), cand("d"), cand("a")]), gate=gate)
    r = await _select(p)
    assert [c.memory_id for c in gate.calls[0][2]] == ["a", "b", "c", "d"]
    assert {s.lane: s.size for s in r.lanes} == {"recall": 2, "vector": 2, "keyword": 3}
    assert r.pool_size == 4
    # Each lane's ranks and the pool reach the result.
    assert {s.lane: s.ids for s in r.lanes} == {"recall": ("a", "b"), "vector": ("b", "c"),
                                                "keyword": ("c", "d", "a")}
    assert r.pool_ids == ("a", "b", "c", "d")
    assert [c.lanes for c in gate.calls[0][2]] == [("recall", "keyword"), ("recall", "vector"),
                                                 ("vector", "keyword"), ("keyword",)]


async def test_every_lane_and_the_gate_see_the_same_window():
    win = FakeWindow([Message("user", "earlier"), Message("agent", "answer")])
    lanes = FakeLane([cand("a")]), FakeLane(), FakeLane()
    gate = FakeGate()
    await _select(ports(window=win, recall=lanes[0], vector=lanes[1], keyword=lanes[2], gate=gate))
    assert win.calls[0][1] == 6
    windows = {lane.calls[0][1] for lane in lanes} | {gate.calls[0][1]}
    assert len(windows) == 1
    (w,) = windows
    assert w.conversation == "USER: earlier\n\nAGENT: answer"
    assert w.search_query.endswith("\nhow do I tune the cache?")


async def test_kill_switch_takes_the_no_llm_path_without_calling_the_gate():
    gate = FakeGate(keep={"a": 1.0})
    rows = [cand(str(i)) for i in range(5)]
    r = await _select(ports(recall=FakeLane(rows), gate=gate),
                      config=CFG.model_copy(update={"enabled": False, "no_llm_max_rows": 3}))
    assert gate.calls == []
    assert r.path is Path.disabled
    assert [c.memory_id for c in r.injected] == ["0", "1", "2"]
    assert r.verdicts == () and r.usage == ()


async def test_a_gate_error_takes_the_bounded_no_llm_path():
    rows = [cand(str(i)) for i in range(30)]
    r = await _select(ports(recall=FakeLane(rows), gate=FakeGate(error=RuntimeError("gate failed"))))
    assert r.path is Path.failed
    assert len(r.injected) == CFG.no_llm_max_rows
    assert r.failure is Failure.other


async def test_a_failed_gate_still_reports_what_it_billed():
    billed = (Usage("claude-opus-5-5", 5000, 0, 0.08),)
    r = await _select(ports(recall=FakeLane([cand("a")]), gate=FakeGate(
        error=GateFailed("timed out", billed, reason=Failure.timeout, unmetered=1))))
    assert r.path is Path.failed
    assert r.usage == billed
    assert (r.failure, r.unmetered_calls) == (Failure.timeout, 1)


async def test_a_gate_past_the_total_cap_takes_the_no_llm_path():
    cfg = CFG.model_copy(update={"total_cap_seconds": 0.05})
    r = await _select(ports(recall=FakeLane([cand("a")]), gate=FakeGate(keep={"a": 1.0}, delay=1.0)), config=cfg)
    assert r.path is Path.failed and r.failure is Failure.cap
    assert [c.memory_id for c in r.injected] == ["a"]


async def test_a_gate_cut_off_by_the_cap_counts_its_call_as_unmetered():
    # The cut-off call may still be billed, at a cost unknown here.
    cfg = CFG.model_copy(update={"total_cap_seconds": 0.05})
    telemetry = FakeTelemetry()
    r = await _select(ports(recall=FakeLane([cand("a")]), gate=FakeGate(keep={"a": 1.0}, delay=1.0),
                            telemetry=telemetry), config=cfg)
    assert (r.failure, r.usage, r.usd, r.unmetered_calls) == (Failure.cap, (), 0, 1)
    assert [rec for _, rec in telemetry.records] == [r]


async def test_a_failed_lane_is_counted_and_the_pool_comes_from_the_rest():
    gate = FakeGate()
    r = await _select(ports(recall=FakeLane([cand("a")]), vector=FakeLane(error=RuntimeError("db")),
                            keyword=FakeLane([cand("k")]), gate=gate))
    assert [c.memory_id for c in gate.calls[0][2]] == ["a", "k"]
    assert {s.lane for s in r.lanes if s.failed} == {"vector"}


async def test_an_empty_pool_skips_the_gate():
    gate = FakeGate()
    r = await _select(ports(gate=gate))
    assert gate.calls == []
    assert r.path is Path.empty
    assert r.injected == () and r.pool_size == 0


async def test_every_lane_failing_injects_exactly_what_an_empty_pool_does():
    """An outage of every lane and lanes that found nothing build the
    same turn (no gate call, nothing injected); only ``lanes`` tells them apart."""
    def broken():
        return FakeLane(error=RuntimeError("db"))
    gate_a, gate_b = FakeGate(), FakeGate()
    outage = await _select(ports(recall=broken(), vector=broken(), keyword=broken(), gate=gate_a))
    quiet = await _select(ports(gate=gate_b))
    assert gate_a.calls == gate_b.calls == []
    for r in (outage, quiet):
        assert r.path is Path.empty and r.failure is None
        assert r.injected == () and r.verdicts == () and r.pool_size == 0
    assert outage.pipeline_version == quiet.pipeline_version
    assert all(s.failed for s in outage.lanes) and not any(s.failed for s in quiet.lanes)


async def test_a_failed_window_queries_with_the_request_alone():
    lane = FakeLane([cand("a")])
    r = await _select(ports(window=FakeWindow(error=RuntimeError("db")), recall=lane))
    assert r.window_failed is True
    assert lane.calls[0][1].conversation == ""
    assert r.path is Path.gate


async def test_ids_outside_the_pool_are_dropped_and_counted():
    gate = FakeGate(keep={"a": 0.8, "ghost": 0.9}, maybe=["ghost2"])
    r = await _select(ports(recall=FakeLane([cand("a")]), gate=gate))
    assert [c.memory_id for c in r.injected] == ["a"]
    assert {v.memory_id for v in r.verdicts} == {"a"}
    assert r.unknown_ids == 2


async def test_a_repeated_id_keeps_its_first_verdict():
    gate = FakeGate(keep={"a": 0.8}, maybe=["a"])
    r = await _select(ports(recall=FakeLane([cand("a")]), gate=gate))
    assert [(v.label, v.score) for v in r.verdicts] == [(Label.keep, 0.8)]


async def test_the_result_is_recorded_once_with_its_turn():
    tel = FakeTelemetry()
    t = turn(resume=Resume.rebuilt)
    r = await _select(ports(recall=FakeLane([cand("a")]), telemetry=tel), t=t)
    assert tel.records == [(t, r)]


async def test_a_telemetry_failure_never_breaks_the_turn():
    r = await _select(ports(recall=FakeLane([cand("a")]), telemetry=FakeTelemetry(error=RuntimeError("x"))))
    assert r.path is Path.gate


async def test_latency_is_measured_on_the_clock():
    r = await _select(ports(recall=FakeLane([cand("a")]), clock=FakeClock(now=0.0, step=0.25)))
    # Reads: start, live-context read start and end, gate start and end, finish.
    assert r.latency_seconds == pytest.approx(1.25)
    assert r.gate_latency_seconds == pytest.approx(0.25)


async def test_a_lane_returning_an_iterator_still_pools():
    class IterLane:
        async def search(self, turn, window):
            return iter([cand("a")])
    gate = FakeGate()
    await _select(ports(recall=IterLane(), gate=gate))
    assert [c.memory_id for c in gate.calls[0][2]] == ["a"]


async def test_a_slow_lane_times_out_without_losing_the_others():
    cfg = CFG.model_copy(update={"search_timeout_seconds": 0.05})
    gate = FakeGate()
    r = await _select(ports(recall=FakeLane([cand("a")]), vector=FakeLane([cand("v")], delay=1.0),
                            keyword=FakeLane([cand("k")]), gate=gate), config=cfg)
    assert [c.memory_id for c in gate.calls[0][2]] == ["a", "k"]
    assert {s.lane for s in r.lanes if s.failed} == {"vector"}


async def test_a_slow_window_read_queries_with_the_request_alone():
    cfg = CFG.model_copy(update={"search_timeout_seconds": 0.05})
    lane = FakeLane([cand("a")])
    r = await _select(ports(window=FakeWindow([Message("user", "x")], delay=1.0), recall=lane), config=cfg)
    assert r.window_failed is True
    assert lane.calls[0][1].conversation == ""


async def test_config_lanes_pick_which_wired_lanes_run_and_their_order():
    extra = FakeLane([cand("x")])
    gate = FakeGate()
    p = ports(lanes=(NamedLane("keyword", FakeLane([cand("k")])), NamedLane("recall", FakeLane([cand("a")])),
                     NamedLane("extra", extra)), gate=gate)
    r = await _select(p)
    assert extra.calls == []
    assert [c.memory_id for c in gate.calls[0][2]] == ["a", "k"]
    assert [(s.lane, s.failed) for s in r.lanes] == [("recall", False), ("vector", True), ("keyword", False)]


async def test_a_gate_with_bad_version_inputs_fails_before_any_port_runs():
    lane = FakeLane([cand("a")])
    gate = FakeGate(inputs={"bad": {1, 2}})
    with pytest.raises(ValueError):
        await _select(ports(recall=lane, gate=gate))
    assert lane.calls == [] and gate.calls == []


async def test_a_reply_past_the_total_cap_is_not_used():
    # e.g. a gate that swallowed the cancellation and answered late: its spend is still reported.
    cfg = CFG.model_copy(update={"total_cap_seconds": 20.0, "gate": CFG.gate.model_copy(update={"timeout_seconds": 1.0})})
    gate = FakeGate(keep={"a": 1.0})
    r = await _select(ports(recall=FakeLane([cand("a"), cand("b")]), gate=gate, clock=FakeClock(step=25.0)),
                      config=cfg)
    assert r.path is Path.failed
    assert r.verdicts == ()
    assert [c.memory_id for c in r.injected] == ["a", "b"]
    assert r.usage == gate.usage
    assert (r.failure, r.unmetered_calls) == (Failure.cap, 0)  # its cost is known
