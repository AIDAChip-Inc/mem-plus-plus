"""Telemetry ports: ``NoopTelemetry`` (the default) and ``LoggingTelemetry``,
which logs one line of numbers and closed-set labels per turn, never ids,
memory or chat text."""
from __future__ import annotations

import logging

from ._types import Turn, TurnContext

logger = logging.getLogger(__name__)


class NoopTelemetry:
    def record(self, turn: Turn, result: TurnContext) -> None:
        return None


class LoggingTelemetry:
    def __init__(self, log: logging.Logger | None = None, level: int = logging.INFO):
        self._log = log or logger
        self._level = level

    def record(self, turn: Turn, result: TurnContext) -> None:
        lanes = ",".join(f"{s.lane}={'x' if s.failed else s.size}" for s in result.lanes)
        self._log.log(
            self._level,
            "turn_context path=%s failure=%s pool=%d injected=%d injected_chars=%d deduped=%d unknown_ids=%d "
            "lanes=%s lane_outcome=%s window_failed=%s dedup_failed=%s latency=%.3f gate_latency=%s "
            "gate_calls=%d unmetered=%d usd=%.4f version=%s",
            result.path.value, result.failure.value if result.failure else "none", result.pool_size,
            len(result.injected), result.injected_chars, result.deduped, result.unknown_ids, lanes,
            result.lane_outcome, result.window_failed, result.dedup_failed, result.latency_seconds,
            "none" if result.gate_latency_seconds is None else f"{result.gate_latency_seconds:.3f}",
            len(result.usage) + result.unmetered_calls, result.unmetered_calls, result.usd,
            result.pipeline_version)
