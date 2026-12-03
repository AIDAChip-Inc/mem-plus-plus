"""The contract's extension points: a different approach (a non-LLM
gate, a lane added or removed) needs only a new adapter, wiring and config,
with no facade or type edits. Everything here is built from the public facade."""
from collections.abc import Sequence

from memory.turn_context import TurnContextConfig, TurnContextLaneConfig
from memory.turn_context import (
    Candidate,
    GateReply,
    Label,
    NamedLane,
    Path,
    Turn,
    Verdict,
    Window,
    pipeline_version,
    select_turn_context,
)
from tests.turn_context.fakes import FakeLane, cand, ports, turn


class ScoreThresholdGate:
    """A non-LLM gate: keeps a candidate whose lane-supplied score clears ``min_score``."""

    def __init__(self, scores: dict[str, float], min_score: float):
        self.scores, self.min_score = scores, min_score

    def version_inputs(self) -> dict:
        return {"kind": "score_threshold", "min_score": self.min_score}

    async def judge(self, turn: Turn, window: Window, pool: Sequence[Candidate]) -> GateReply:
        kept = [Verdict(c.memory_id, Label.keep, self.scores[c.memory_id]) for c in pool
                if self.scores.get(c.memory_id, 0.0) >= self.min_score]
        return GateReply(verdicts=tuple(kept), usage=())


FOUR_LANES = TurnContextConfig(lanes=[
    TurnContextLaneConfig(name="recall"), TurnContextLaneConfig(name="vector", params={"top_k": 24}),
    TurnContextLaneConfig(name="keyword", params={"top_k": 24, "salient_terms": 14}),
    TurnContextLaneConfig(name="graph", params={"hops": 2}),
])


async def test_a_non_llm_gate_and_a_fourth_lane_need_only_wiring_and_config():
    gate = ScoreThresholdGate({"a": 0.9, "g": 0.7, "k": 0.2}, min_score=0.5)
    lanes = (NamedLane("recall", FakeLane([cand("a")])), NamedLane("vector", FakeLane()),
             NamedLane("keyword", FakeLane([cand("k")])), NamedLane("graph", FakeLane([cand("g"), cand("a")])))
    r = await select_turn_context(turn(), ports(lanes=lanes, gate=gate), FOUR_LANES)
    assert r.path is Path.gate
    assert [c.memory_id for c in r.injected] == ["a", "g"]
    assert [c.lanes for c in r.injected] == [("recall", "graph"), ("graph",)]
    assert [s.lane for s in r.lanes] == ["recall", "vector", "keyword", "graph"]
    assert r.usage == () and r.usd == 0
    assert r.pipeline_version == pipeline_version(FOUR_LANES, gate.version_inputs())

