"""Mem++ adapters for the turn-context ports.

* ``StaticWindow``: the window is whatever prior messages the caller passes
  (a benchmark question has none, so the window is the request alone).
* ``RecallLane``: Mem++'s existing hybrid recall
  (``PostgresMemoryStore.recall_project_sections``), called as ``recall_facts``
  calls it, with the raw request.
* ``VectorLane``: pgvector cosine over the parent ``embedding`` for the
  window's ``search_query``, top 24. Mem++ stores no chunk embeddings, so the
  MaxSim over parent and chunks collapses to the parent's own distance.
* ``KeywordLane``: the OR of the 14 most salient window terms (``_terms``) on
  ``content_tsv``, ranked ``ts_rank_cd(·,·,1)``, top 24. The idf corpus is the
  newest ``corpus_rows`` rows the lane itself may read (same scope, same as-of
  bound), so a term's weight never draws on another project or the future.
* ``NoLiveContext``: the live-context dedup is a no-op. It drops memories the
  agent still holds in its live chat session; a benchmark question is asked in
  a fresh session whose memories were all written by ingest, outside any
  chat, so there is no live context to dedup against.
* ``KeepAllGate``: a gate that bills nothing and keeps every pool row (the
  offline/stub arm, and a lanes-only control).

Visibility is exactly ``recall_project_sections``': the caller's OWN scope
``(user_id, agent_type, project_id, is_active)`` plus, when project memory is
on and the scope has a customer, the TEAM scope ``(customer_id, project_id,
not own, is_active)``. The as-of bound is recall's: ``occurred_at <= θ``,
undated rows failing it. Each lane opens its own session (lanes run
concurrently, each on a worker thread).
"""
from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import and_, func, or_, select
from sqlalchemy.orm import Session

from memory import config as _config
from memory import db as _db
from memory import store as _store
from memory.models import AgentMemory

from ._ports import NamedLane
from ._terms import CorpusStats, CorpusStatsCache, salient_terms
from ._types import Candidate, GateReply, Label, Message, Turn, Verdict, Window

_BY_PREFIX = "by:"
#: Author label for a teammate's row with no ``by:`` tag.
TEAM_ATTRIBUTION = "a teammate"

#: Process-wide corpus statistics for the keyword lane (see ``_terms``).
CORPUS_STATS = CorpusStatsCache()


@dataclass(frozen=True)
class LaneScope:
    """Who is asking, and the as-of bound (``occurred_at <= occurred_before``)."""

    user_id: uuid.UUID
    agent_type: str
    project_id: uuid.UUID | None
    customer_id: uuid.UUID | None
    occurred_before: datetime | None = None

    @classmethod
    def of(cls, turn: Turn, occurred_before: datetime | None) -> LaneScope:
        s = turn.scope
        return cls(
            user_id=uuid.UUID(s.user_id),
            agent_type=turn.agent_type,
            project_id=uuid.UUID(s.project_id) if s.project_id else None,
            customer_id=uuid.UUID(s.customer_id) if s.customer_id else None,
            occurred_before=occurred_before,
        )

    @property
    def team_enabled(self) -> bool:
        return bool(_config.MEMORY_PROJECT_ENABLED and self.project_id is not None
                    and self.customer_id is not None)

    def key(self) -> tuple:
        return (self.user_id, self.agent_type, self.project_id, self.customer_id,
                self.occurred_before, self.team_enabled)


def visible(scope: LaneScope) -> list:
    """``recall_project_sections``' own ∪ team visibility and its as-of bound."""
    own = and_(
        AgentMemory.user_id == scope.user_id,
        AgentMemory.agent_type == scope.agent_type,
        AgentMemory.project_id == scope.project_id,  # None -> IS NULL, as in recall_with_plan
    )
    if scope.team_enabled:
        team = and_(AgentMemory.customer_id == scope.customer_id,
                    AgentMemory.project_id == scope.project_id)
        who = or_(own, team)
    else:
        who = own
    preds = [who, AgentMemory.is_active.is_(True)]
    if scope.occurred_before is not None:
        preds.append(AgentMemory.occurred_at <= scope.occurred_before)
    return preds


def _author(m: AgentMemory, scope: LaneScope) -> str | None:
    """None for the caller's own rows; a teammate's ``by:`` tag(s) otherwise."""
    if m.user_id == scope.user_id and m.agent_type == scope.agent_type:
        return None
    names = sorted(t.label[len(_BY_PREFIX):] for t in (m.tags or [])
                   if t.label.startswith(_BY_PREFIX) and len(t.label) > len(_BY_PREFIX))
    return ", ".join(names) or TEAM_ATTRIBUTION


def _candidates(rows: Sequence[AgentMemory], scope: LaneScope) -> list[Candidate]:
    """MUST run inside the owning session (``tags`` is lazy-loaded)."""
    return [
        Candidate(memory_id=str(m.id), content=m.content or "", summary=m.context_summary or "",
                  session_id=str(m.session_id) if m.session_id else None,
                  created_at=m.created_at, author=_author(m, scope))
        for m in rows
    ]


def _require_postgres(db: Session, lane: str) -> None:
    if db.get_bind().dialect.name != "postgresql":
        raise RuntimeError(f"turn_context {lane} lane needs PostgreSQL (pgvector / tsvector)")


# ── window ──────────────────────────────────────────────────────────────────

class StaticWindow:
    """The prior messages the caller handed in, oldest first."""

    def __init__(self, messages: Sequence[Message] = ()):
        self._messages = tuple(messages)

    async def messages(self, turn: Turn, limit: int) -> Sequence[Message]:
        return self._messages[-limit:] if limit > 0 else ()


# ── lanes ───────────────────────────────────────────────────────────────────

class _SyncLane:
    """Runs ``_search`` on a worker thread with its own session."""

    name = "lane"

    def __init__(self, *, occurred_before: datetime | None,
                 sessions: Callable[[], Session] | None = None):
        self._occurred_before = occurred_before
        self._sessions = sessions

    def _session(self) -> Session:
        return self._sessions() if self._sessions is not None else _db.get_session()

    async def search(self, turn: Turn, window: Window) -> Sequence[Candidate]:
        scope = LaneScope.of(turn, self._occurred_before)
        return await asyncio.to_thread(self._run, scope, turn, window)

    def _run(self, scope: LaneScope, turn: Turn, window: Window) -> list[Candidate]:
        db = self._session()
        try:
            return self._search(db, scope, turn, window)
        finally:
            db.close()

    def _search(self, db: Session, scope: LaneScope, turn: Turn, window: Window) -> list[Candidate]:
        raise NotImplementedError


class RecallLane(_SyncLane):
    """Mem++'s default recall, called exactly as ``recall_facts`` calls it
    (raw request, the caller's ``k``, the as-of bound). ``update_hits`` applies
    recall's own hit writeback; the eval harness keeps it off."""

    name = "recall"

    def __init__(self, *, k: int, occurred_before: datetime | None, update_hits: bool = False,
                 sessions: Callable[[], Session] | None = None):
        super().__init__(occurred_before=occurred_before, sessions=sessions)
        self._k = k
        self._update_hits = update_hits

    def _search(self, db: Session, scope: LaneScope, turn: Turn, window: Window) -> list[Candidate]:
        store = _store.PostgresMemoryStore(db)
        own, own_plan, team, team_plan = store.recall_project_sections(
            user_id=scope.user_id, agent_type=scope.agent_type, project_id=scope.project_id,
            customer_id=scope.customer_id, query=turn.request, k=self._k,
            occurred_before=scope.occurred_before,
        )
        candidates = _candidates([*own, *team], scope)
        if self._update_hits and (own_plan or team_plan):
            store.record_recall_hits(own_plan + team_plan, agent_type=scope.agent_type)
        return candidates


class VectorLane(_SyncLane):
    """The ``top_k`` visible rows nearest the window's ``search_query`` by
    cosine distance, ties by id. Raises (the lane then counts failed) when the
    embedder is unavailable; returns nothing when embeddings are switched off."""

    name = "vector"

    def __init__(self, *, top_k: int, occurred_before: datetime | None,
                 sessions: Callable[[], Session] | None = None):
        super().__init__(occurred_before=occurred_before, sessions=sessions)
        self._k = top_k

    def _search(self, db: Session, scope: LaneScope, turn: Turn, window: Window) -> list[Candidate]:
        if not _config.MEMORY_EMBEDDINGS_ENABLED or not window.search_query.strip():
            return []
        _require_postgres(db, self.name)
        qvec = _store.get_embedding_service("memory").embed(window.search_query, intent="query")
        if qvec is None:
            raise RuntimeError("turn_context vector lane: the memory embedder returned no vector")
        rows = db.execute(
            select(AgentMemory)
            .where(*visible(scope), AgentMemory.embedding.is_not(None))
            .order_by(AgentMemory.embedding.cosine_distance(qvec), AgentMemory.id)
            .limit(self._k)
        ).scalars().all()
        return _candidates(rows, scope)


class KeywordLane(_SyncLane):
    """The ``top_k`` visible rows matching ANY of the window's salient terms on
    ``content_tsv``: best ``ts_rank_cd(·,·,1)`` first, then newest, then id."""

    name = "keyword"

    def __init__(self, *, top_k: int, salient_terms: int, corpus_rows: int,
                 occurred_before: datetime | None, corpus_stats: CorpusStatsCache | None = None,
                 sessions: Callable[[], Session] | None = None):
        super().__init__(occurred_before=occurred_before, sessions=sessions)
        self._k = top_k
        self._m = salient_terms
        self._rows = corpus_rows
        self._stats = corpus_stats if corpus_stats is not None else CORPUS_STATS

    def corpus(self, db: Session, scope: LaneScope) -> list[str]:
        """The newest ``corpus_rows`` contents this lane may read: counts only
        leave it, to rank terms."""
        return list(db.execute(
            select(AgentMemory.content).where(*visible(scope))
            .order_by(AgentMemory.created_at.desc(), AgentMemory.id).limit(self._rows)
        ).scalars())

    def _search(self, db: Session, scope: LaneScope, turn: Turn, window: Window) -> list[Candidate]:
        _require_postgres(db, self.name)
        stats: CorpusStats = self._stats.get((scope.key(), self._rows), lambda: self.corpus(db, scope))
        terms = salient_terms(window.conversation, turn.request, stats, self._m)
        if not terms:
            return []
        query = func.to_tsquery("english", " | ".join(terms))
        rank = func.ts_rank_cd(AgentMemory.content_tsv, query, 1)
        rows = db.execute(
            select(AgentMemory)
            .where(*visible(scope), AgentMemory.content_tsv.op("@@")(query))
            .order_by(rank.desc(), AgentMemory.created_at.desc(), AgentMemory.id)
            .limit(self._k)
        ).scalars().all()
        return _candidates(rows, scope)


def mempp_lanes(config, *, k: int, occurred_before: datetime | None, update_hits: bool = False,
                corpus_stats: CorpusStatsCache | None = None,
                sessions: Callable[[], Session] | None = None) -> tuple[NamedLane, ...]:
    """The adapters for the configured lanes this module knows, built from
    each lane's ``params``. A configured name with no adapter is left unwired
    (the facade counts it failed)."""
    build: Mapping[str, Callable[[Mapping], object]] = {
        "recall": lambda p: RecallLane(k=int(p.get("k", k)), occurred_before=occurred_before,
                                       update_hits=update_hits, sessions=sessions),
        "vector": lambda p: VectorLane(top_k=int(p.get("top_k", 24)), occurred_before=occurred_before,
                                       sessions=sessions),
        "keyword": lambda p: KeywordLane(top_k=int(p.get("top_k", 24)),
                                         salient_terms=int(p.get("salient_terms", 14)),
                                         corpus_rows=int(p.get("corpus_rows", 5000)),
                                         occurred_before=occurred_before, corpus_stats=corpus_stats,
                                         sessions=sessions),
    }
    return tuple(NamedLane(c.name, build[c.name](c.params)) for c in config.lanes if c.name in build)


# ── live context, gate ───────────────────────────────────────────

class NoLiveContext:
    """No live chat session to dedup against (see the module docstring)."""

    async def horizon(self, turn: Turn, chars: int) -> datetime | None:
        return None


class KeepAllGate:
    """Keeps every pool row, bills nothing: the offline gate."""

    def version_inputs(self) -> Mapping[str, object]:
        return {"kind": "keep_all"}

    async def judge(self, turn: Turn, window: Window, pool: Sequence[Candidate]) -> GateReply:
        return GateReply(verdicts=tuple(Verdict(c.memory_id, Label.keep, None) for c in pool), usage=())
