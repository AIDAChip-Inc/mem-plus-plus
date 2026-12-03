"""The MEMORY_TURN_CONTEXT switch on ``recall_facts`` and the gate's cost booking."""

from __future__ import annotations

import pytest

from memory import config, llm, recall
from memory.turn_context import _llm_gate


def test_recall_facts_routes_through_turn_context_when_the_flag_is_on(monkeypatch):
    seen = {}

    def fake_tc(persona, query, *, k, update_hits, occurred_before):
        seen.update(persona=persona, query=query, k=k, update_hits=update_hits, occurred_before=occurred_before)
        return [{"summary": "from turn_context"}]

    monkeypatch.setattr(config, "MEMORY_TURN_CONTEXT", True)
    monkeypatch.setattr(recall, "recall_turn_context", fake_tc)
    monkeypatch.setattr(recall, "_scope", lambda: pytest.fail("the default path ran"))
    assert recall.recall_facts("p", "q", k=7, update_hits=False) == [{"summary": "from turn_context"}]
    assert seen == {"persona": "p", "query": "q", "k": 7, "update_hits": False, "occurred_before": None}


def test_recall_facts_keeps_the_default_path_when_the_flag_is_off(monkeypatch):
    class _Reached(Exception):
        pass

    def scope():
        raise _Reached

    monkeypatch.setattr(config, "MEMORY_TURN_CONTEXT", False)
    monkeypatch.setattr(recall, "recall_turn_context", lambda *a, **kw: pytest.fail("turn_context ran"))
    monkeypatch.setattr(recall, "_scope", scope)
    with pytest.raises(_Reached):
        recall.recall_facts("p", "q")


def test_the_flag_is_off_by_default():
    import importlib
    import os

    if "MEMORY_TURN_CONTEXT" in os.environ:
        pytest.skip("MEMORY_TURN_CONTEXT is set in this environment")
    assert importlib.reload(config).MEMORY_TURN_CONTEXT is False


def test_a_listed_model_and_its_alias_are_priced():
    assert llm.price_usd("claude-haiku-4-5-20251001", 1_000_000, 0) == pytest.approx(1.0)
    assert llm.price_usd("haiku", 0, 1_000_000) == pytest.approx(5.0)


def test_an_unlisted_model_has_no_price():
    assert llm.price_usd("some-unlisted-model", 1000, 1000) is None


def test_a_call_at_an_unlisted_price_is_unmetered_not_free(monkeypatch):
    monkeypatch.setattr(llm, "json_schema_call", lambda *a, **kw: {
        "text": "{}", "stop_reason": "end_turn", "input_tokens": 100, "output_tokens": 10,
        "replied": True, "timed_out": False, "error": None})
    call = _llm_gate.messages_api(model="some-unlisted-model", effort="low", system="s", prompt="p",
                                  schema={}, max_tokens=10, timeout_seconds=1.0)
    assert call.usage is None and call.unmetered is True
    priced = _llm_gate.messages_api(model="claude-opus-5-5", effort="low", system="s", prompt="p",
                                    schema={}, max_tokens=10, timeout_seconds=1.0)
    assert priced.unmetered is False and priced.usage.usd == pytest.approx((100 * 4.0 + 10 * 20.0) / 1e6)


async def test_an_answered_gate_carries_its_unmetered_calls_to_the_result():
    from memory.turn_context import GateReply, Label, Path, TurnContextConfig, Verdict, select_turn_context
    from tests.turn_context.fakes import FakeLane, cand, ports, turn

    class UnpricedGate:
        def version_inputs(self) -> dict:
            return {"kind": "unpriced"}

        async def judge(self, turn, window, pool):
            return GateReply(tuple(Verdict(c.memory_id, Label.keep, 1.0) for c in pool), (), unmetered=1)

    r = await select_turn_context(turn(), ports(recall=FakeLane([cand("a")]), gate=UnpricedGate()),
                                  TurnContextConfig())
    assert r.path is Path.gate and r.unmetered_calls == 1 and r.usd == 0
