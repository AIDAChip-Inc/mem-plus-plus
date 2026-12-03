"""Turn-context lanes over Mem++'s schema: scope isolation and the as-of bound.

DB-backed (real Postgres + pgvector, the deterministic fake embedder from
conftest); skipped when MEMORY_DATABASE_URL is unset or unreachable.
"""
from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime

import pytest
from sqlalchemy import delete, or_, select

from memory import recall
from memory.models import AgentMemory, MemoryTagLink
from memory.store import PostgresMemoryStore
from memory.turn_context import (
    CorpusStatsCache,
    Path,
    Resume,
    Scope,
    Turn,
    TurnContextConfig,
    Window,
)
from memory.turn_context.adapters import (
    KeepAllGate,
    KeywordLane,
    NoLiveContext,
    RecallLane,
    StaticWindow,
    VectorLane,
)

_NS = uuid.uuid5(uuid.NAMESPACE_DNS, "turn-context-lanes-test")
_U = uuid.uuid5(_NS, "user")
_MATE = uuid.uuid5(_NS, "teammate")
_P = uuid.uuid5(_NS, "project")
_P2 = uuid.uuid5(_NS, "other-project")
_C = uuid.uuid5(_NS, "customer")
_C2 = uuid.uuid5(_NS, "other-customer")
_AGENT = "researcher"


@pytest.fixture()
def db(db_session):
    """``db_session`` with this module's scopes emptied (the schema is shared
    across the session, so rows from an earlier test would leak in)."""
    mine = select(AgentMemory.id).where(or_(AgentMemory.project_id.in_([_P, _P2]),
                                            AgentMemory.customer_id.in_([_C, _C2])))
    db_session.execute(delete(MemoryTagLink).where(MemoryTagLink.memory_id.in_(mine)))
    db_session.execute(delete(AgentMemory).where(AgentMemory.id.in_(mine)))
    db_session.commit()
    return db_session


def _write(store, text, *, user=_U, agent=_AGENT, project=_P, customer=_C, occurred_at=None, tags=None):
    return store.write(user_id=user, agent_type=agent, project_id=project, customer_id=customer,
                       content=text, context_summary=text, tags=tags or [], occurred_at=occurred_at)


def _turn(request: str, *, project=_P, customer=_C) -> Turn:
    return Turn(turn_id="t", chat_session_id=None, request=request,
                scope=Scope(customer_id=str(customer), project_id=str(project), user_id=str(_U)),
                agent_type=_AGENT, resume=Resume.resumed,
                requested_at=datetime(2030, 1, 1))


def _ids(rows) -> set[str]:
    return {c.memory_id for c in rows}


def _search(lane, turn: Turn, window: Window | None = None):
    window = window or Window(conversation="", search_query=turn.request)
    return asyncio.run(lane.search(turn, window))


_FILLER = ("lunch is at noon on fridays", "the printer needs blue toner",
           "parking passes renew in march", "the quarterly review moved online")


def _world(db):
    """Rows the caller may and may not see, all mentioning the same topic."""
    store = PostgresMemoryStore(db)
    rows = {
        "own": _write(store, "the zeppelin hangar opens at dawn"),
        "team": _write(store, "zeppelin hangar keys sit with the teammate", user=_MATE,
                       tags=["by:mate"]),
        "other_project": _write(store, "zeppelin hangar in another project", project=_P2),
        "other_customer": _write(store, "zeppelin hangar of another customer", user=_MATE,
                                 customer=_C2),
        "inactive": _write(store, "zeppelin hangar note since archived"),
    }
    rows["inactive"].is_active = False
    db.commit()
    # Filler so the topic terms stay under the keyword lane's df cap (half the corpus).
    for text in _FILLER:
        _write(store, text)
    return {k: str(v.id) for k, v in rows.items()}


def test_keyword_lane_sees_own_and_team_only(db):
    ids = _world(db)
    lane = KeywordLane(top_k=24, salient_terms=14, corpus_rows=5000, occurred_before=None,
                       corpus_stats=CorpusStatsCache())
    got = _ids(_search(lane, _turn("where is the zeppelin hangar?")))
    assert got == {ids["own"], ids["team"]}


def _hidden(ids: dict) -> set[str]:
    return {ids["other_project"], ids["other_customer"], ids["inactive"]}


def test_vector_lane_sees_own_and_team_only(db):
    ids = _world(db)
    lane = VectorLane(top_k=24, occurred_before=None)
    rows = _search(lane, _turn("the zeppelin hangar opens at dawn"))
    got = _ids(rows)
    # No similarity floor: every visible row is a candidate, nothing else is.
    assert {ids["own"], ids["team"]} <= got
    assert not got & _hidden(ids)
    # The fake embedder maps equal text to equal vectors: the exact row leads.
    assert rows[0].memory_id == ids["own"]


def test_recall_lane_sees_own_and_team_only(db):
    ids = _world(db)
    got = _ids(_search(RecallLane(k=24, occurred_before=None), _turn("zeppelin hangar")))
    assert {ids["own"], ids["team"]} <= got
    assert not got & _hidden(ids)


def test_teammate_rows_carry_their_author(db):
    ids = _world(db)
    lane = KeywordLane(top_k=24, salient_terms=14, corpus_rows=5000, occurred_before=None,
                       corpus_stats=CorpusStatsCache())
    by_id = {c.memory_id: c for c in _search(lane, _turn("zeppelin hangar"))}
    assert by_id[ids["own"]].author is None
    assert by_id[ids["team"]].author == "mate"


def test_other_project_turn_sees_only_its_project(db):
    ids = _world(db)
    turn = _turn("zeppelin hangar", project=_P2)
    for lane in (RecallLane(k=24, occurred_before=None),
                 KeywordLane(top_k=24, salient_terms=14, corpus_rows=5000, occurred_before=None,
                             corpus_stats=CorpusStatsCache()),
                 VectorLane(top_k=24, occurred_before=None)):
        got = _ids(_search(lane, turn))
        # A one-row corpus drops every term past the df cap, so the keyword lane may
        # find nothing; no lane may find anything outside the project.
        assert got <= {ids["other_project"]}, lane.name
        if lane.name != "keyword":
            assert got == {ids["other_project"]}, lane.name


def test_as_of_bound_matches_recall(db):
    store = PostgresMemoryStore(db)
    before = _write(store, "glacier survey finished", occurred_at=datetime(2024, 3, 1, tzinfo=UTC))
    after = _write(store, "glacier survey repeated", occurred_at=datetime(2024, 9, 1, tzinfo=UTC))
    undated = _write(store, "glacier survey undated")  # no occurred_at: fails any as-of bound
    for i, text in enumerate(_FILLER):
        _write(store, text, occurred_at=datetime(2024, 1, 1 + i, tzinfo=UTC))
    theta = datetime(2024, 6, 1, tzinfo=UTC)
    turn = _turn("glacier survey")
    for lane in (RecallLane(k=24, occurred_before=theta),
                 KeywordLane(top_k=24, salient_terms=14, corpus_rows=5000, occurred_before=theta,
                             corpus_stats=CorpusStatsCache()),
                 VectorLane(top_k=24, occurred_before=theta)):
        got = _ids(_search(lane, turn))
        assert str(before.id) in got, lane.name
        assert not got & {str(after.id), str(undated.id)}, lane.name
    keyword = KeywordLane(top_k=24, salient_terms=14, corpus_rows=5000, occurred_before=theta,
                          corpus_stats=CorpusStatsCache())
    assert _ids(_search(keyword, turn)) == {str(before.id)}


def test_keyword_corpus_is_the_lanes_own_scope(db):
    """idf counts only rows the lane may read (same scope, same as-of bound)."""
    _world(db)
    lane = KeywordLane(top_k=24, salient_terms=14, corpus_rows=5000, occurred_before=None,
                       corpus_stats=CorpusStatsCache())
    from memory.turn_context.adapters import LaneScope
    scope = LaneScope.of(_turn("x"), None)
    corpus = lane.corpus(db, scope)
    assert sorted(corpus) == sorted(["the zeppelin hangar opens at dawn",
                                     "zeppelin hangar keys sit with the teammate", *_FILLER])


def test_keyword_lane_caps_at_top_k(db):
    store = PostgresMemoryStore(db)
    for i in range(5):
        _write(store, f"orchard ladder number {i}")
    for _ in range(2):
        for text in _FILLER:
            _write(store, f"{text} {_}")
    lane = KeywordLane(top_k=3, salient_terms=14, corpus_rows=5000, occurred_before=None,
                       corpus_stats=CorpusStatsCache())
    assert len(_search(lane, _turn("orchard ladder"))) == 3


def test_recall_turn_context_returns_recall_shaped_rows(db):
    ids = _world(db)
    with recall.project_scope(project_id=_P, customer_id=_C):
        uid, *_ = recall._scope()
        store = PostgresMemoryStore(db)
        mine = _write(store, "the zeppelin hangar roof leaks", user=uid)
        rows, result = recall.recall_turn_context_with_meta(
            _AGENT, "zeppelin hangar", k=24, update_hits=False, gate=KeepAllGate(),
            config=TurnContextConfig())
    assert result.path is Path.gate
    assert {s.lane for s in result.lanes} == {"recall", "vector", "keyword"}
    assert not any(s.failed for s in result.lanes)
    assert result.usd == 0.0
    summaries = {r["summary"] for r in rows}
    assert "the zeppelin hangar roof leaks" in summaries
    assert "zeppelin hangar in another project" not in summaries
    assert "zeppelin hangar of another customer" not in summaries
    assert set(rows[0]) >= {"summary", "occurred_at", "hit_count"}
    assert str(mine.id) in {c.memory_id for c in result.injected}
    assert ids["other_project"] not in {c.memory_id for c in result.injected}


def test_static_window_and_no_live_context():
    from memory.turn_context import Message

    msgs = [Message("user", f"m{i}") for i in range(8)]
    assert asyncio.run(StaticWindow(msgs).messages(_turn("x"), 6)) == tuple(msgs[-6:])
    assert asyncio.run(StaticWindow().messages(_turn("x"), 6)) == ()
    assert asyncio.run(NoLiveContext().horizon(_turn("x"), 1000)) is None
