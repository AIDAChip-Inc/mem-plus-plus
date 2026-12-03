"""Turn-context recall: the memories to show an agent on one turn.

An opt-in read path (``memory.config.MEMORY_TURN_CONTEXT``, default off). One
public facade, ``select_turn_context``: the conversation window feeds an
ordered set of named candidate lanes (by default: today's recall, a
conversation-aware vector lane and a salient-term keyword lane), fused into one
pool, cut by the live-context dedup (same-session memories the agent still
holds), that one gate judges (by default: one listwise LLM call); a failed gate
takes the bounded no-LLM path. Every dependency is a port (``Ports``), with
fakes in ``tests/turn_context/fakes.py``; the Mem++ adapters live in
``memory.turn_context.adapters``.

    window -> lanes (in parallel) -> fuse -> live-context dedup -> gate -> delivery
"""
from ._config import LlmListwiseGateConfig, TurnContextConfig, TurnContextLaneConfig, default_lanes
from ._llm_gate import LlmListwiseGate, reset_gate_breakers
from ._pipeline import run as _run
from ._ports import (
    CandidateLane,
    Clock,
    Gate,
    LiveContext,
    NamedLane,
    Ports,
    SystemClock,
    Telemetry,
    WindowSource,
)
from ._telemetry import LoggingTelemetry, NoopTelemetry
from ._terms import CorpusStats, CorpusStatsCache, salient_terms, words
from ._types import (
    Candidate,
    Failure,
    GateFailed,
    GateReply,
    KeptAs,
    Label,
    LaneOutcome,
    LaneStat,
    Message,
    Path,
    Resume,
    Scope,
    Turn,
    TurnContext,
    Usage,
    Verdict,
    Window,
)
from ._version import pipeline_version
from ._window import WINDOW, build_window


async def select_turn_context(turn: Turn, ports: Ports, config: TurnContextConfig) -> TurnContext:
    """The memories to inject on ``turn``, and how they were chosen.

    A port that raises or runs past its deadline never fails the turn: a failed
    window load (or one past ``config.search_timeout_seconds``) queries with the
    request alone; a failed or timed-out lane leaves the pool to the others;
    same-session memories still in the live context are dropped (a failed or
    timed-out ``ports.live_context`` drops none; it is read alongside the
    lanes); with no candidates the gate is skipped (``Path.empty``). The gate
    switch off (``Path.disabled``), or a gate that raised or ran past
    ``config.total_cap_seconds`` (``Path.failed``), injects the first
    ``config.no_llm_max_rows`` of the pool. Otherwise the gate's kept and maybe
    rows are injected in pool order (``Path.gate``). The result is recorded once
    through ``ports.telemetry``. Cancelling the caller propagates: no
    ``TurnContext`` is returned and nothing is recorded. Lanes run in
    ``config.lanes`` order; a configured lane with no wired adapter counts as
    failed, and a wired lane that is not configured does not run.
    ``ports.gate.version_inputs()`` is read before any port runs."""
    return await _run(turn, ports, config)


__all__ = [
    "WINDOW",
    "Candidate",
    "CandidateLane",
    "Clock",
    "CorpusStats",
    "CorpusStatsCache",
    "Failure",
    "Gate",
    "GateFailed",
    "GateReply",
    "KeptAs",
    "Label",
    "LaneOutcome",
    "LaneStat",
    "LiveContext",
    "LlmListwiseGate",
    "LlmListwiseGateConfig",
    "LoggingTelemetry",
    "Message",
    "NamedLane",
    "NoopTelemetry",
    "Path",
    "Ports",
    "Resume",
    "Scope",
    "SystemClock",
    "Telemetry",
    "Turn",
    "TurnContext",
    "TurnContextConfig",
    "TurnContextLaneConfig",
    "Usage",
    "Verdict",
    "Window",
    "WindowSource",
    "build_window",
    "default_lanes",
    "pipeline_version",
    "reset_gate_breakers",
    "salient_terms",
    "select_turn_context",
    "words",
]
