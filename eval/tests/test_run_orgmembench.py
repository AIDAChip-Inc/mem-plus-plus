"""``eval.run_orgmembench``: the pure pieces (rendering, the 40,000-char cut
accounting, evidence recall, bootstrap, spend cap, the OpenAI stand-in and the
score tables). No database, OrgMemBench checkout or API key is needed."""
from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from eval import run_orgmembench as rom


def test_render_row_matches_the_adapter_evidence_format():
    s = rom.render_row("ART-1", None, "2023-02-10T00:00:00+00:00", None, "body")
    assert s == "[ART-1; thread=not supplied; 2023-02-10T00:00:00+00:00; author not supplied]\nbody"
    assert rom.render_row("A", "T", None, "Ann", "x").startswith("[A; thread=T; undated; Ann]")


def test_join_context_falls_back_when_nothing_is_retrieved():
    assert rom.join_context([]) == "No relevant evidence found."
    assert rom.join_context(["a", "b"]) == "a\n\nb"


def test_context_accounting_counts_rows_inside_the_cut():
    snippets = ["a" * 10, "b" * 10, "c" * 10]  # joined: 10 + 2 + 10 + 2 + 10 = 34 chars
    acct = rom.context_accounting(snippets, 100)
    assert acct == {"rows": 3, "chars": 34, "chars_to_answerer": 34, "clamp_cut": False,
                    "rows_reaching": 3, "rows_whole": 3}
    assert len(rom.join_context(snippets)) == acct["chars"]
    cut = rom.context_accounting(snippets, 20)  # row 2 spans 12..22: starts inside, ends outside
    assert cut["clamp_cut"] and cut["chars_to_answerer"] == 20
    assert (cut["rows_reaching"], cut["rows_whole"]) == (2, 1)
    assert rom.context_accounting([], 10)["rows"] == 0


def test_evidence_recall():
    assert rom.evidence_recall(["a", "b"], ["b", "c"]) == 0.5
    assert rom.evidence_recall([], ["a"]) is None
    assert rom.evidence_recall(["a", "a"], ["a"]) == 1.0


def test_parse_bound_covers_the_whole_day():
    assert rom.parse_bound(None) is None
    assert rom.parse_bound("2023-03-12", upper=True) == datetime(2023, 3, 12, 23, 59, 59, 999999, UTC)
    assert rom.parse_bound("2023-03-12") == datetime(2023, 3, 12, tzinfo=UTC)
    assert rom.parse_bound("2023-03-12T10:00:00Z") == datetime(2023, 3, 12, 10, tzinfo=UTC)


def test_as_of_is_read_where_the_benchmark_runner_reads_it():
    q = SimpleNamespace(metadata={}, ground_truth_answer={"as_of_date": "2023-01-02"})
    assert rom.as_of_of(q) == "2023-01-02"
    assert rom.as_of_of(SimpleNamespace(metadata={"as_of": "2024-01-01"}, ground_truth_answer={})) == "2024-01-01"
    assert rom.as_of_of(SimpleNamespace(metadata=None, ground_truth_answer=None)) is None


def test_paired_bootstrap():
    out = rom.paired_bootstrap([0.0] * 20, [10.0] * 20)
    assert out["delta"] == 10.0 and out["ci95"] == [10.0, 10.0] and out["p_b_le_a"] == 0.0
    mixed = rom.paired_bootstrap([0, 0, 0, 0], [10, -10, 10, -10], resamples=2000)
    assert mixed["delta"] == 0.0 and mixed["ci95"][0] < 0 < mixed["ci95"][1]
    assert rom.paired_bootstrap([], [])["n"] == 0
    with pytest.raises(ValueError):
        rom.paired_bootstrap([1], [1, 2])


def test_score_table_is_the_question_weighted_mean():
    t = rom.score_table({"q1": 1.0, "q2": 0.0, "q3": 0.5}, {"q1": "C1", "q2": "C1", "q3": "C4"})
    assert t == {"overall": 50.0, "C1": 50.0, "C4": 50.0}


def test_spend_ledger_persists_and_caps(tmp_path):
    s = rom.Spend(tmp_path, cap=1.0)
    s.add("a", 0.6)
    assert not s.exceeded()
    s.add("a", 0.5)
    assert s.exceeded()
    assert rom.Spend(tmp_path, cap=5.0).data == {"a": 1.1}


def test_run_pending_stops_submitting_at_the_cap(tmp_path):
    spend = rom.Spend(tmp_path, cap=1.0)
    sink = tmp_path / "out.jsonl"
    n = rom._run_pending(list(range(10)), lambda i: {"qid": str(i), "usd": 0.4}, sink, spend, 1,
                         lambda r: r["usd"], "k")
    assert n == 3  # 0.4, 0.8, 1.2: nothing is submitted once the cap is reached
    assert len(sink.read_text().splitlines()) == 3


class _FakeCompletions:
    def __init__(self, text: str):
        self.text, self.calls = text, []

    def create(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.text))],
                               usage=SimpleNamespace(prompt_tokens=1_000_000, completion_tokens=1_000_000))


def _fake_upstream():
    def extract(text):
        try:
            return json.loads(text)
        except ValueError:
            return {}
    llm = SimpleNamespace(LLMResponse=lambda **kw: SimpleNamespace(**kw), _extract_json=extract)
    return SimpleNamespace(llm=llm)


def test_openai_chat_is_deterministic_and_priced():
    comp = _FakeCompletions('{"subpoint_scores": {"s1": 1}}')
    client = SimpleNamespace(chat=SimpleNamespace(completions=comp))
    chat = rom.OpenAIChat(_fake_upstream(), "gpt-4o-mini", seed=2, max_tokens=50, json_mode=True, client=client)
    data, resp = chat.complete_json("p", system="sys")
    call = comp.calls[0]
    assert call["temperature"] == 0 and call["seed"] == 2 and call["response_format"] == {"type": "json_object"}
    assert call["messages"][0] == {"role": "system", "content": "sys"}
    assert data == {"subpoint_scores": {"s1": 1}} and chat.last_parsed is True
    assert resp.cost_usd == pytest.approx(0.75)  # 1M in at $0.15 + 1M out at $0.60
    with pytest.raises(ValueError):
        rom.OpenAIChat(_fake_upstream(), "unpriced-model", seed=0, max_tokens=1, client=client)


def test_arm_scores_and_retrieval_summary(tmp_path):
    cats = {"q1": "C1", "q2": "C4"}
    rows = [{"qid": q, "category": c, "latency_s": 0.1, "evidence_recall_all": 1.0,
             "evidence_recall_answerer": 0.5,
             "accounting": {"rows": 50, "chars": 50_000, "chars_to_answerer": 40_000, "clamp_cut": True,
                            "rows_reaching": 19, "rows_whole": 18}} for q, c in cats.items()]
    (tmp_path / "retrieval_default.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    for seed, scores in ((1, {"q1": 1.0, "q2": 0.0}), (2, {"q1": 0.5, "q2": 0.0})):
        (tmp_path / f"judge_default_gpt-4o-mini_s{seed}.jsonl").write_text(
            "\n".join(json.dumps({"qid": q, "score": s, "usd": 0.01}) for q, s in scores.items()))
    sc = rom.arm_scores(tmp_path, "default", "gpt-4o-mini", (1, 2))
    assert sc["table"] == {"overall": 37.5, "C1": 75.0, "C4": 0.0}
    assert [t["overall"] for t in sc["per_seed"]] == [50.0, 25.0] and sc["overall_std_across_seeds"] == 12.5
    assert rom.arm_scores(tmp_path, "default", "gpt-4o-mini", (1, 2, 3)) is None  # seed 3 missing
    rs = rom.retrieval_summary(tmp_path, "default", 40_000)
    assert rs["clamp_cut_questions"] == 2 and rs["rows_reaching_answerer"]["mean"] == 19
    assert rs["gold_evidence_recall_rows_reaching_answerer"] == 0.5 and "turn_context" not in rs


def test_spend_add_is_thread_safe(tmp_path):
    s = rom.Spend(tmp_path, cap=1e9)
    threads = [threading.Thread(target=lambda: [s.add("x", 0.001) for _ in range(100)]) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert s.data["x"] == pytest.approx(0.8)
