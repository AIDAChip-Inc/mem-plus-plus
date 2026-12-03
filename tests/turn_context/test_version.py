"""pipeline_version: any change to what the gate sees, or to the gate
itself, changes it."""
from dataclasses import replace

import pytest

from memory.turn_context import TurnContextConfig, TurnContextLaneConfig
from memory.turn_context import _version, pipeline_version
from memory.turn_context._version import UNHASHED_FIELDS

BASE = TurnContextConfig()
GATE = {"kind": "llm_listwise", "model": "claude-opus-5-5"}


def _v(config=BASE, gate=GATE):
    return pipeline_version(config, gate)


def test_stable_and_short():
    assert _v() == _v(TurnContextConfig(), dict(GATE))
    assert len(_v()) == 16


@pytest.mark.parametrize("update", [
    {"dedup_resumed_chars": 150_000},
    {"dedup_rebuilt_chars": 10_000},
    {"lanes": BASE.lanes[:2]},
    {"lanes": list(reversed(BASE.lanes))},
    {"lanes": [*BASE.lanes[:2], TurnContextLaneConfig(name="keyword", params={"top_k": 24, "salient_terms": 8})]},
    {"lanes": [*BASE.lanes[:2], TurnContextLaneConfig(name="bm25", params={"top_k": 24, "salient_terms": 14})]},
])
def test_every_hashed_setting_changes_it(update):
    assert _v(BASE.model_copy(update=update)) != _v()


def test_the_gate_inputs_change_it():
    assert _v(gate={**GATE, "model": "claude-sonnet-5-5"}) != _v()
    assert _v(gate={"kind": "score_threshold", "min_score": 0.5}) != _v(gate={"kind": "score_threshold",
                                                                             "min_score": 0.6})


@pytest.mark.parametrize("update", [
    {"enabled": False}, {"delivery_char_budget": 100_000}, {"total_cap_seconds": 40.0}, {"search_timeout_seconds": 5.0}, {"no_llm_max_rows": 12},
    {"gate": BASE.gate.model_copy(update={"model": "claude-sonnet-5-5"})},
])
def test_switch_limits_cap_and_gate_config_do_not(update):
    # The gate's config reaches the hash only through its adapter's version_inputs.
    assert _v(BASE.model_copy(update=update)) == _v()


def test_unhashed_fields_are_exactly_these():
    # A new config field is hashed unless someone adds it here on purpose.
    assert UNHASHED_FIELDS == {"enabled", "total_cap_seconds", "search_timeout_seconds", "no_llm_max_rows",
                               "delivery_char_budget", "gate"}
    assert UNHASHED_FIELDS <= set(TurnContextConfig.model_fields)


def test_the_window_spec_changes_it(monkeypatch):
    before = _v()
    monkeypatch.setattr(_version, "WINDOW", replace(_version.WINDOW, query_tail_chars=2000))
    assert _v() != before
