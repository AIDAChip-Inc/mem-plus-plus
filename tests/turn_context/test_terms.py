"""The keyword lane's salient terms."""
from __future__ import annotations

import pytest

from memory.turn_context._terms import CorpusStats, CorpusStatsCache, salient_terms

CORPUS = CorpusStats.of([
    "The billing trim is 3 bits.",
    "The proxy dropout is 150 ms.",
    "Proxy loop compensation uses a retry cap.",
    "Scheduler backlog trim done.",
    "Notes about the proxy and the quota.",
    "Quota current 20 qps for the cache.",
])


def test_scores_are_tf_times_idf_with_the_request_weighted_three_times():
    conv = "USER: the scheduler backlog drifts\n\nAGENT: scheduler backlog trim is set"
    terms = salient_terms(conv, "what about the billing?", CORPUS, 14)
    # tf: scheduler 2, backlog 2, billing 3 (request x3), drifts 1, trim 1, set 1.
    # idf = log(7 / (df + 1)): billing/scheduler/backlog df=1, trim df=2, drifts/set 0.
    assert terms == ["billing", "scheduler", "backlog", "drifts", "set", "trim"]


def test_stop_words_digits_and_short_words_are_never_terms():
    terms = salient_terms("USER: the 150 ms and 2026 please thanks", "can we use it", CORPUS, 14)
    assert terms == []


def test_a_term_in_half_the_corpus_or_more_is_dropped():
    stats = CorpusStats.of(["proxy one", "proxy two", "quota three", "quota four"])
    assert stats.df["proxy"] == 2 and stats.rows == 4
    assert salient_terms("", "proxy quota trim", stats, 14) == ["trim"]


def test_an_empty_corpus_gives_no_terms():
    assert salient_terms("USER: billing trim", "billing", CorpusStats.of([]), 14) == []


def test_only_the_last_3000_conversation_chars_count():
    conv = "billing" + " " * 3000
    assert salient_terms(conv, "", CORPUS, 14) == []
    assert salient_terms(conv[-2999:] + " billing", "", CORPUS, 14) == ["billing"]


def test_ties_go_to_the_term_seen_first_and_the_cut_is_m():
    conv = "zeta alpha mu"
    assert salient_terms(conv, "", CORPUS, 14) == ["zeta", "alpha"]  # "mu" is 2 chars
    assert salient_terms(conv, "", CORPUS, 1) == ["zeta"]
    assert salient_terms("alpha zeta", "", CORPUS, 14) == ["alpha", "zeta"]


def test_the_same_inputs_always_give_the_same_terms():
    conv = "USER: " + " ".join(f"term{i % 37}" for i in range(400))
    first = salient_terms(conv, "billing trim backlog", CORPUS, 14)
    assert len(first) == 14
    assert all(salient_terms(conv, "billing trim backlog", CORPUS, 14) == first for _ in range(5))


def test_cache_reloads_after_the_ttl_and_evicts_the_least_recent_entry():
    now = [0.0]
    cache = CorpusStatsCache(ttl_seconds=10, max_entries=2, clock=lambda: now[0])
    loads: list[str] = []

    def load(name):
        def _load():
            loads.append(name)
            return [name]
        return _load

    cache.get("a", load("a"))
    cache.get("b", load("b"))
    cache.get("a", load("a"))  # hit; "a" is now the most recent
    cache.get("c", load("c"))  # evicts "b"
    cache.get("a", load("a"))
    cache.get("b", load("b"))
    assert loads == ["a", "b", "c", "b"]
    now[0] = 10.0
    cache.get("b", load("b"))
    assert loads[-1] == "b" and len(loads) == 5


def test_corpus_counts_each_word_once_per_row():
    stats = CorpusStats.of(["Quota quota QUOTA proxy", "quota"])
    assert stats.rows == 2 and dict(stats.df) == {"quota": 2, "proxy": 1}


def test_an_empty_corpus_is_never_cached():
    cache = CorpusStatsCache(clock=lambda: 0.0)
    assert cache.get("p", lambda: []).rows == 0
    assert cache.get("p", lambda: ["quota"]).rows == 1
    assert cache.get("p", lambda: ["x", "y"]).rows == 1


def test_concurrent_misses_for_one_key_load_once():
    """All of a tenant's turns share one key: a miss must not reload per turn.
    The first load is held until all 7 other callers are waiting on the key."""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    cache = CorpusStatsCache(clock=lambda: 0.0)
    started, release, loads = threading.Event(), threading.Event(), []

    def load():
        loads.append(1)
        started.set()
        release.wait(5)
        return ["quota proxy"]

    def waiting() -> int:
        entry = cache._loading.get("c")
        return entry.users if entry else 0

    with ThreadPoolExecutor(8) as pool:
        first = pool.submit(cache.get, "c", load)
        assert started.wait(5)
        rest = [pool.submit(cache.get, "c", load) for _ in range(7)]
        deadline = time.monotonic() + 5
        while waiting() < 8 and time.monotonic() < deadline:
            time.sleep(0.005)
        release.set()
        results = [first.result(5), *(f.result(5) for f in rest)]
    assert waiting() == 0 and len(loads) == 1
    assert all(r is results[0] for r in results)


def test_load_locks_live_only_while_in_use():
    """Failed, empty and successful loads all leave no per-key lock behind."""
    cache = CorpusStatsCache(clock=lambda: 0.0, max_entries=1)

    def boom():
        raise RuntimeError("db down")

    with pytest.raises(RuntimeError):
        cache.get("failed", boom)
    cache.get("empty", lambda: [])
    cache.get("a", lambda: ["quota"])
    cache.get("b", lambda: ["proxy"])  # evicts "a"
    assert cache._loading == {}
