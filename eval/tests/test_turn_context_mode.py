"""``--recall turn_context`` wiring on the stub backend (no engine DB, no API key)."""
from __future__ import annotations

import pytest

from eval.adapters.base import Conversation, QAItem, Turn
from eval.harness import print_summary, run_benchmark
from eval.memory_client import StubMemoryClient


def _conversation() -> Conversation:
    turns = [
        Turn(turn_id="t1", speaker="Alice", text="my favorite color is blue"),
        Turn(turn_id="t2", speaker="Bob", text="the weather is sunny today"),
        Turn(turn_id="t3", speaker="Alice", text="I drive a red car"),
    ]
    qa = [
        QAItem(qa_id="q1", question="what is Alice's favorite color?",
               gold_answers=["blue"], category="single_hop", gold_turn_ids={"t1"}),
        QAItem(qa_id="q2", question="what car does Alice drive?",
               gold_answers=["red car"], category="single_hop", gold_turn_ids={"t3"}),
    ]
    return Conversation(conversation_id="c0", turns=turns, qa=qa)


def test_default_mode_records_mode_and_no_meta():
    res = run_benchmark([_conversation()], StubMemoryClient(), recall_only=True, benchmark="t",
                        backend="stub")
    assert res["config"]["recall_params"]["recall_mode"] == "default"
    assert "turn_context" not in res["config"]["recall_params"]
    assert "turn_context" not in res["summary"]
    assert all(r["turn_context"] is None for r in res["results"])


def test_turn_context_stub_keeps_everything_and_records_meta(capsys):
    base = run_benchmark([_conversation()], StubMemoryClient(), recall_only=True, benchmark="t",
                         backend="stub")
    res = run_benchmark([_conversation()], StubMemoryClient(recall_mode="turn_context"),
                        recall_only=True, benchmark="t", backend="stub")
    params = res["config"]["recall_params"]
    assert params["recall_mode"] == "turn_context"
    assert params["turn_context"]["gate"] == "keep_all"
    assert len(params["turn_context"]["pipeline_version"]) == 16
    assert {r["turn_context"]["pipeline_version"] for r in res["results"]} == \
           {params["turn_context"]["pipeline_version"]}
    # The keep-all gate keeps the stub's ranking: retrieval equals default.
    assert [r["retrieved_turn_ids"] for r in res["results"]] == \
           [r["retrieved_turn_ids"] for r in base["results"]]
    for r in res["results"]:
        m = r["turn_context"]
        assert m["path"] == "gate"
        assert m["gate_usd"] == 0.0 and m["gate_input_tokens"] == 0
        assert m["n_injected"] == m["pool_size"] == m["n_kept"]
    s = res["summary"]["turn_context"]
    assert s["n"] == 2 and s["paths"] == {"gate": 2}
    assert s["gate_usd_per_question"] == 0.0
    print_summary(res)
    assert "turn-context:" in capsys.readouterr().out


def test_unknown_recall_mode_rejected():
    with pytest.raises(ValueError):
        StubMemoryClient(recall_mode="nope")


def test_cli_flag_parses():
    from eval._runner import build_parser

    args = build_parser("locomo", "x").parse_args(["--recall", "turn_context",
                                                   "--turn-context-gate", "keep_all"])
    assert args.recall == "turn_context" and args.turn_context_gate == "keep_all"
    assert build_parser("locomo", "x").parse_args([]).recall == "default"
