"""The telemetry ports (numbers and labels only) and ``TurnContextConfig``
(defaults, validation, ``from_env``, and the read path being opt-in)."""
from __future__ import annotations

import importlib
import logging

import pytest
from pydantic import ValidationError

from memory import config as memory_config
from memory.turn_context import (
    LoggingTelemetry,
    NoopTelemetry,
    Path,
    TurnContextConfig,
    TurnContextLaneConfig,
    select_turn_context,
)
from tests.turn_context.fakes import FakeGate, FakeLane, cand, ports, turn

SECRET = "secret memory text"


async def test_logging_telemetry_logs_numbers_and_labels_never_text_or_ids(caplog):
    caplog.set_level(logging.INFO)
    rows = [cand("mem-id-1", SECRET), cand("mem-id-2", SECRET)]
    r = await select_turn_context(turn(request="private request"),
                                  ports(recall=FakeLane(rows), gate=FakeGate(keep={"mem-id-1": 0.9}),
                                        telemetry=LoggingTelemetry()), TurnContextConfig())
    assert r.path is Path.gate
    [line] = [rec.getMessage() for rec in caplog.records if rec.getMessage().startswith("turn_context path=")]
    assert "path=gate" in line and "pool=2" in line and "injected=1" in line and "lanes=recall=2" in line
    for leak in (SECRET, "mem-id", "private request"):
        assert leak not in line


def test_noop_telemetry_records_nothing():
    assert NoopTelemetry().record(None, None) is None  # type: ignore[arg-type]


def test_defaults_are_the_reference_arm():
    c = TurnContextConfig()
    assert [lane.name for lane in c.lanes] == ["recall", "vector", "keyword"]
    assert c.lanes[2].params == {"top_k": 24, "salient_terms": 14, "corpus_rows": 5000}
    assert (c.gate.model, c.gate.effort, c.gate.timeout_seconds) == ("claude-opus-5-5", "medium", 29.0)
    assert (c.total_cap_seconds, c.no_llm_max_rows) == (30.0, 24)
    assert (c.dedup_resumed_chars, c.dedup_rebuilt_chars) == (200_000, 20_000)


@pytest.mark.parametrize("bad", [
    {"lanes": [TurnContextLaneConfig(name="recall"), TurnContextLaneConfig(name="recall")]},
    {"lanes": [TurnContextLaneConfig(name="other")]},
    {"total_cap_seconds": 29.0},
    {"dedup_rebuilt_chars": 300_000},
    {"lanes": []},
])
def test_inconsistent_settings_are_rejected(bad):
    with pytest.raises(ValidationError):
        TurnContextConfig(**bad)


def test_the_read_path_is_off_by_default_and_env_overridable(monkeypatch):
    assert memory_config.MEMORY_TURN_CONTEXT is False
    monkeypatch.setenv("MEMORY_TURN_CONTEXT", "1")
    monkeypatch.setenv("MEMORY_TURN_CONTEXT_GATE_MODEL", "sonnet")
    monkeypatch.setenv("MEMORY_TURN_CONTEXT_GATE_EFFORT", "high")
    monkeypatch.setenv("MEMORY_TURN_CONTEXT_LANES", "recall, keyword ,graph")
    monkeypatch.setenv("MEMORY_TURN_CONTEXT_NO_LLM_MAX_ROWS", "10")
    try:
        importlib.reload(memory_config)
        assert memory_config.MEMORY_TURN_CONTEXT is True
        c = TurnContextConfig.from_env()
        assert c.gate.model == memory_config.MEMORY_LLM_MODELS["sonnet"] and c.gate.effort == "high"
        assert [lane.name for lane in c.lanes] == ["recall", "keyword", "graph"]
        assert c.lanes[1].params["salient_terms"] == 14 and c.lanes[2].params == {}
        assert c.no_llm_max_rows == 10
    finally:
        monkeypatch.undo()
        importlib.reload(memory_config)
    assert TurnContextConfig.from_env() == TurnContextConfig()
