"""``TurnContextConfig``: the turn-context read path's settings.

The defaults are the reference arm: today's recall plus a conversation-aware
vector lane and a salient-term keyword lane, 24 rows each, one listwise gate.
``lanes`` and the dedup windows are hashed into ``pipeline_version`` together
with the gate's own version inputs. ``from_env()`` builds one from the
``MEMORY_TURN_CONTEXT_*`` constants in ``memory.config``. Whether recall takes
this path at all is ``memory.config.MEMORY_TURN_CONTEXT`` (default off).
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class TurnContextLaneConfig(BaseModel):
    """One candidate lane of the pool. ``name`` is the key its adapter is wired
    under; ``params`` are that adapter's own settings (e.g. ``top_k``). Both
    are hashed into ``pipeline_version``."""

    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")
    params: dict[str, bool | int | float | str] = Field(default_factory=dict)


Effort = Literal["low", "medium", "high", "xhigh", "max"]


class LlmListwiseGateConfig(BaseModel):
    """One listwise LLM call over the whole pool. No model fallback: past
    ``timeout_seconds`` or on an error the turn takes the bounded no-LLM path.
    ``timeout_seconds`` sits just inside ``total_cap_seconds``."""

    kind: Literal["llm_listwise"] = "llm_listwise"
    model: str = "claude-opus-5-5"
    effort: Effort = "medium"
    timeout_seconds: float = Field(default=29.0, gt=0.0, le=120.0)

    @property
    def min_total_cap_seconds(self) -> float:
        """``total_cap_seconds`` must exceed this."""
        return self.timeout_seconds


def default_lanes() -> list[TurnContextLaneConfig]:
    """The reference lanes in fusion order: today's recall first."""
    return [TurnContextLaneConfig(name="recall"),
            TurnContextLaneConfig(name="vector", params={"top_k": 24}),
            TurnContextLaneConfig(name="keyword", params={"top_k": 24, "salient_terms": 14, "corpus_rows": 5000})]


class TurnContextConfig(BaseModel):
    """Gate-independent settings; ``gate`` is the active gate's own section."""

    #: Gate switch: off, the facade injects the first ``no_llm_max_rows`` of the pool (``Path.disabled``).
    enabled: bool = True
    #: Hard cap on the gate; past it the turn takes the no-LLM path.
    total_cap_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    #: Deadline on the window read and on each lane; past it the window is the
    #: request alone, or the pool is built from the other lanes.
    search_timeout_seconds: float = Field(default=10.0, gt=0.0, le=120.0)
    #: The lanes, in fusion order.
    lanes: list[TurnContextLaneConfig] = Field(default_factory=default_lanes, min_length=1)
    #: Same-session memories written under this many chars before the request are
    #: still in the live context (rebuilt: the agent session was rebuilt, not resumed).
    dedup_resumed_chars: int = Field(default=200_000, ge=0)
    dedup_rebuilt_chars: int = Field(default=20_000, ge=0)
    #: Most rows the no-LLM path injects (the gate failed, timed out or is off).
    no_llm_max_rows: int = Field(default=24, ge=0, le=200)
    #: Chars of gated rows a caller delivers; past it a row is not shown. Not hashed.
    delivery_char_budget: int = Field(default=200_000, ge=0)
    gate: LlmListwiseGateConfig = Field(default_factory=LlmListwiseGateConfig)

    @model_validator(mode="after")
    def _limits_are_consistent(self) -> TurnContextConfig:
        names = [lane.name for lane in self.lanes]
        if len(set(names)) != len(names) or "other" in names:
            raise ValueError(f"turn_context lanes names must be unique and not 'other': {names}")
        if self.total_cap_seconds <= self.gate.min_total_cap_seconds:
            raise ValueError(f"turn_context total_cap_seconds ({self.total_cap_seconds}) must exceed the gate's "
                             f"min_total_cap_seconds ({self.gate.min_total_cap_seconds})")
        if self.dedup_rebuilt_chars > self.dedup_resumed_chars:
            raise ValueError(f"turn_context dedup_rebuilt_chars ({self.dedup_rebuilt_chars}) must not exceed "
                             f"dedup_resumed_chars ({self.dedup_resumed_chars})")
        return self

    @classmethod
    def from_env(cls) -> TurnContextConfig:
        """The config from ``memory.config``'s ``MEMORY_TURN_CONTEXT_*`` constants
        (env-overridable). Lane params keep their defaults for known lane names."""
        from memory import config as c

        defaults = {lane.name: lane for lane in default_lanes()}
        names = [n.strip() for n in c.MEMORY_TURN_CONTEXT_LANES.split(",") if n.strip()]
        return cls(
            total_cap_seconds=c.MEMORY_TURN_CONTEXT_TOTAL_CAP_SECONDS,
            search_timeout_seconds=c.MEMORY_TURN_CONTEXT_SEARCH_TIMEOUT_SECONDS,
            lanes=[defaults.get(n) or TurnContextLaneConfig(name=n) for n in names],
            dedup_resumed_chars=c.MEMORY_TURN_CONTEXT_DEDUP_RESUMED_CHARS,
            dedup_rebuilt_chars=c.MEMORY_TURN_CONTEXT_DEDUP_REBUILT_CHARS,
            no_llm_max_rows=c.MEMORY_TURN_CONTEXT_NO_LLM_MAX_ROWS,
            gate=LlmListwiseGateConfig(model=c.resolve_model(c.MEMORY_TURN_CONTEXT_GATE_MODEL),
                                       effort=c.MEMORY_TURN_CONTEXT_GATE_EFFORT,
                                       timeout_seconds=c.MEMORY_TURN_CONTEXT_GATE_TIMEOUT_SECONDS),
        )
