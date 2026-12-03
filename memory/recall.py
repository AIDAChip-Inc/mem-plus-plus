"""In-process recall + write API — ported from production ``scripts/team_memory.py``.

The public surface Qiyas/eval code consumes:

    recall_facts(persona, query, k=24) -> list[dict{summary, occurred_at, hit_count, by}]
    store_facts(persona, content, mode="auto") -> dict
    store_facts_verbatim(persona, facts) -> dict

Scope (contract): ``project_id = uuid5(NS, "project:memory-research")``,
``user_id = uuid5(NS, "user:" + (MEMORY_USER or OS login))``, ``agent_type = persona``.
A deterministic ``customer_id = uuid5(NS, "customer:memory-research")`` is also
derived so ``recall_project_sections``' TEAM (cross-persona) pass runs — matching
production's two-section recall.

Trimmed vs production: no Railway/remote DSN, no 1Password/self-heal, no
retry/pool-reset, no daemon/AF_UNIX socket, no LLM auth gate, no schema self-heal,
and no ``_ensure_scope_user`` (scope columns are plain GUIDs here, no user FK to
provision). ``store_facts`` honors ``config.MEMORY_ATOMIC_FACTS`` exactly as
production does: OFF (the production default) => the gated single-summary path.
"""
from __future__ import annotations

import getpass
import logging
import os
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, date, datetime

from memory import config
from memory.db import get_session
from memory.extraction import (
    MemoryExtractionUnavailable,
    extract_atomic_facts,
    extract_summary_and_tags,
    extract_two_section,
    normalize_label,
)
from memory.models import AgentMemory
from memory.store import PostgresMemoryStore

logger = logging.getLogger(__name__)

_NS = uuid.uuid5(uuid.NAMESPACE_DNS, "memory-research.aidachip.com")
_BY_PREFIX = "by:"
_PROJECT_SCOPE: ContextVar[tuple[uuid.UUID, uuid.UUID] | None] = ContextVar(
    "memory_project_scope", default=None
)


@contextmanager
def project_scope(*, project_id: uuid.UUID, customer_id: uuid.UUID):
    """Select an explicit project for this execution context.

    Contributor identity and normal own/team sharing are preserved. This is a
    scope selector, not authentication. ContextVar keeps concurrent callers and
    nested scopes independent; callers outside this context keep demo defaults.
    """
    token = _PROJECT_SCOPE.set((project_id, customer_id))
    try:
        yield
    finally:
        _PROJECT_SCOPE.reset(token)


def _contributor_slug() -> str:
    """Per-human authorship slug: ``MEMORY_USER`` env, else the OS login.

    Reuses ``extraction.normalize_label`` (same lowercase/collapse rule the tags
    are stored under) so a human's recall scope and their ``by:<slug>`` tag agree.
    """
    try:
        who = (os.environ.get("MEMORY_USER") or getpass.getuser() or "unknown").strip()
    except Exception:
        who = "unknown"
    return normalize_label(who) or "unknown"


def _scope() -> tuple[uuid.UUID, uuid.UUID, uuid.UUID, str]:
    """Return ``(user_id, project_id, customer_id, contributor_slug)``."""
    slug = _contributor_slug()
    uid = uuid.uuid5(_NS, f"user:{slug}")
    pid = uuid.uuid5(_NS, "project:memory-research")
    cid = uuid.uuid5(_NS, "customer:memory-research")
    if (scope := _PROJECT_SCOPE.get()) is not None:
        pid, cid = scope
    return uid, pid, cid, slug


def _contributors(m: AgentMemory) -> str:
    """Join a memory's ``by:<who>`` authorship tags (sorted, comma-joined). MUST run
    inside the owning session — ``m.tags`` is lazy="selectin"."""
    names = sorted(
        who
        for t in (m.tags or [])
        if t.label.startswith(_BY_PREFIX) and (who := t.label[len(_BY_PREFIX):])
    )
    return ", ".join(names)


def _materialize(mems: list[AgentMemory]) -> list[dict]:
    """ORM rows -> plain dicts. MUST run inside the owning session (commit expires
    instances; ``m.tags`` is lazy-loaded)."""
    rows: list[dict] = []
    for m in mems:
        row: dict = {
            "summary": (m.context_summary or m.content or "").strip(),
            "occurred_at": m.occurred_at.date().isoformat() if m.occurred_at else None,
            "hit_count": m.hit_count,
        }
        by = _contributors(m)
        if by:
            row["by"] = by
        rows.append(row)
    return rows


def recall_facts(
    persona: str,
    query: str,
    k: int = 24,
    update_hits: bool = True,
    occurred_before: datetime | None = None,
) -> list[dict]:
    """Scope-filtered, salience-ranked recall -> plain dicts (session-safe).

    OWN is this human's personal recall (per-human user_id + this persona's
    agent_type). TEAM is the project pool — every human/persona on the project
    EXCEPT the caller's own scope. OWN renders first, TEAM appended; each row
    carries its own ``by:<slug>`` tag so a teammate's fact is distinguishable.

    ``occurred_before`` is the as-of date θ: only rows with ``occurred_at <= θ``
    are eligible, applied before ranking. Rows with no ``occurred_at`` fail it.

    With ``MEMORY_TURN_CONTEXT=1`` the call goes through ``recall_turn_context``
    instead (same arguments, same row shape); the default (off) is unchanged.
    """
    if config.MEMORY_TURN_CONTEXT:
        return recall_turn_context(persona, query, k=k, update_hits=update_hits,
                                   occurred_before=occurred_before)
    uid, pid, cid, _slug = _scope()
    db = get_session()
    try:
        store = PostgresMemoryStore(db)
        own, own_plan, team, team_plan = store.recall_project_sections(
            user_id=uid, agent_type=persona, project_id=pid, customer_id=cid, query=query, k=k,
            occurred_before=occurred_before,
        )
        mems = own + team
        if update_hits and (own_plan or team_plan):
            store.record_recall_hits(
                own_plan + team_plan, agent_type=persona, refresh_instances=True
            )
        return _materialize(mems)
    finally:
        db.close()


def _persist_facts(
    persona: str,
    facts: list[tuple[str, list[str], datetime | None]],
    mode: str,
    degraded: dict,
    content_blob: str | None = None,
    agent_summary: str | None = None,
) -> dict:
    """Insert pre-built ``(summary, tags, occurred_at)`` facts as N rows via the
    shared ``store.write`` path. The row ``content`` is ``content_blob`` when given
    (the whole blob) else the fact's own summary (storage-only path — embedding
    matches the summary). Light exact-summary dedup in-scope (idempotent on retry).

    ``agent_summary`` (two-section cell, M5) is the tight summary of what the AGENT
    said this turn — recall PAYLOAD only, never embedded/tsv'd (``store.write``
    excludes it). It is a per-TURN value, so it is threaded only by the gated
    two-section path, which emits exactly one fact; the atomic/verbatim paths pass
    ``None`` (production populates it on the two-section write path alone).
    """
    if not facts:
        return {"written": 0, "mode": mode, "reason": "nothing-worth-storing", **degraded}

    uid, pid, cid, slug = _scope()
    contrib = f"{_BY_PREFIX}{slug}"
    db = get_session()
    n = chars = 0
    try:
        store = PostgresMemoryStore(db)
        for summary, tags, occ in facts:
            if not summary.strip():
                continue
            dup = (
                db.query(AgentMemory.id)
                .filter(
                    AgentMemory.user_id == uid,
                    AgentMemory.agent_type == persona,
                    AgentMemory.project_id == pid,
                    AgentMemory.context_summary == summary,
                    AgentMemory.is_active.is_(True),
                )
                .first()
            )
            if dup is not None:
                continue
            store.write(
                user_id=uid,
                agent_type=persona,
                project_id=pid,
                customer_id=cid,
                content=content_blob if content_blob is not None else summary,
                context_summary=summary,
                agent_summary=agent_summary,
                tags=list(tags or []) + [contrib],
                occurred_at=occ,
                session_id=None,
                source_message_id=None,
            )
            n += 1
            chars += len(summary)
    finally:
        db.close()
    return {"written": n, "written_chars": chars, "mode": mode, **degraded}


def store_facts(persona: str, content: str, mode: str = "auto", model: str | None = None) -> dict:
    """Extract (LLM) + store facts for a persona. Mirrors production extract_and_store.

    ``mode`` ``"auto"`` resolves to ``"atomic"`` iff ``config.MEMORY_ATOMIC_FACTS``
    (production default OFF => ``"gated"`` single-summary). ``model`` (friendly name
    haiku/sonnet/opus OR a full id) is threaded to the post-hook extractor; ``None``
    keeps the Haiku default, so behavior is unchanged when it is not passed
    (``store_facts_verbatim`` is LLM-free and takes no model). On an extraction OUTAGE
    (no LLM / unparseable), the result carries ``degraded: True`` + a ``reason``:
    the atomic path falls back to the deterministic summary path; the gated path
    degrades visibly but stores nothing.
    """
    if not content or not content.strip():
        return {"written": 0, "mode": mode, "reason": "empty"}

    if mode == "auto":
        mode = "atomic" if config.MEMORY_ATOMIC_FACTS else "gated"

    degraded_reason = None
    agent_summary = None
    if mode == "atomic":
        try:
            facts = extract_atomic_facts(content, raise_on_unavailable=True, model=model)
        except MemoryExtractionUnavailable as exc:
            degraded_reason = f"atomic-extraction-unavailable ({exc}); summary-path fallback"
            summary, tags, occ = extract_summary_and_tags(content, gate=False, model=model)
            facts = [(summary, tags, occ)] if summary.strip() else []
    else:  # "gated" (default) or "summary" (ungated)
        # Two-section capture (M5): the LIVE gated path also extracts agent_summary
        # when MEMORY_TWO_SECTION is ON (production default). Mirrors production's
        # extract_turn_facts dispatch. Ungated "summary" mode keeps the plain path.
        two_section = mode == "gated" and config.MEMORY_TWO_SECTION
        try:
            if two_section:
                summary, tags, occ, agent_summary = extract_two_section(
                    content, raise_on_unavailable=True, model=model
                )
            else:
                summary, tags, occ = extract_summary_and_tags(
                    content, gate=(mode == "gated"), raise_on_unavailable=True, model=model
                )
        except MemoryExtractionUnavailable as exc:
            degraded_reason = f"gated-extraction-unavailable ({exc}); turn not stored"
            summary, tags, occ, agent_summary = "", [], None, None
        facts = [(summary, tags, occ)] if summary.strip() else []

    degraded = {"degraded": True, "reason": degraded_reason} if degraded_reason else {}
    return _persist_facts(
        persona, facts, mode, degraded, content_blob=content, agent_summary=agent_summary
    )


def _coerce_occurred_at(value: object) -> datetime | None:
    """Normalize an ``occurred_at`` to ``datetime | None``, faithful to production
    ``team_memory.py``: ``None``/``datetime`` pass through; an ISO **date** string
    becomes midnight-UTC; an ISO **datetime** string is parsed as-is.
    """
    if value is None or isinstance(value, datetime):
        return value
    raw = str(value).strip()
    if not raw:
        return None
    try:
        return datetime.combine(date.fromisoformat(raw), datetime.min.time(), tzinfo=UTC)
    except ValueError:
        return datetime.fromisoformat(raw)


def _normalize_verbatim_fact(fact: object) -> tuple[str, list[str], datetime | None]:
    """Accept any of the three input shapes INTERFACE_CONTRACT §3 allows (plus a
    bare string, a research-tool convenience) and return the canonical
    ``(summary, tags, occurred_at)`` 3-tuple ``_persist_facts`` consumes:

    * ``str`` → summary only, no tags, no date.
    * ``dict`` → ``{"summary", "tags"?, "occurred_at"?}`` (occurred_at ISO or None).
    * ``(summary, tags, occurred_at)`` → occurred_at may be a datetime OR ISO string.
    """
    if isinstance(fact, str):
        return (fact, [], None)
    if isinstance(fact, dict):
        return (
            str(fact.get("summary") or ""),
            list(fact.get("tags") or []),
            _coerce_occurred_at(fact.get("occurred_at")),
        )
    summary, tags, occ = fact  # (summary, tags, occurred_at)
    return (str(summary or ""), list(tags or []), _coerce_occurred_at(occ))


def store_facts_verbatim(persona: str, facts: list) -> dict:
    """Storage-only write (session-close): persist ALREADY-atomized facts as N rows
    with NO extraction, NO LLM, NO auth dependency — so it CANNOT degrade on an LLM
    outage. Each fact's OWN text becomes the row ``content`` (embedding matches the
    summary), so recall behaves identically to the atomic-extraction path.

    Per INTERFACE_CONTRACT §3, each fact may be the canonical dict form, a
    ``(summary, tags, occurred_at)`` tuple, or a bare summary string; ISO
    ``occurred_at`` values are coerced to ``datetime`` (see ``_coerce_occurred_at``).
    """
    normalized = [_normalize_verbatim_fact(f) for f in facts]
    return _persist_facts(persona, normalized, "facts", {})


# ── Turn-context recall (opt-in read path, memory.turn_context) ───────────────

def recall_turn_context_with_meta(
    persona: str,
    query: str,
    k: int = 24,
    update_hits: bool = True,
    occurred_before: datetime | None = None,
    *,
    window: list | tuple = (),
    config=None,
    gate=None,
    turn_id: str | None = None,
):
    """``recall_facts``' scope and as-of bound, through the turn-context
    pipeline: window -> lanes (recall, vector, keyword) -> fuse -> live-context
    dedup (a no-op here) -> one gate. Returns ``(rows, TurnContext)``: ``rows``
    are ``recall_facts``-shaped dicts in delivery order (kept ``needed``, kept
    ``related``, maybe, then unjudged rows), the ``TurnContext`` says how they
    were chosen (path, lanes, gate usage and cost, ``pipeline_version``).

    ``window``: the prior messages of the conversation (``Message`` objects,
    oldest first); empty means the request alone. ``config``: a
    ``TurnContextConfig`` (default ``TurnContextConfig.from_env()``).
    ``gate``: any ``Gate`` (default the listwise LLM gate of ``config``).
    ``update_hits`` applies the recall lane's own hit writeback, as
    ``recall_facts`` does. ``turn_id`` seeds the gate's pool shuffle (default:
    a hash of persona, scope, query and the as-of bound, so a rerun replays)."""
    import asyncio
    import hashlib

    from memory import turn_context as tc
    from memory.turn_context.adapters import KeepAllGate, NoLiveContext, StaticWindow, mempp_lanes

    cfg = config if config is not None else tc.TurnContextConfig.from_env()
    uid, pid, cid, _slug = _scope()
    if turn_id is None:
        seed = "|".join(map(str, (persona, uid, pid, cid, query, occurred_before)))
        turn_id = hashlib.sha256(seed.encode()).hexdigest()[:32]
    turn = tc.Turn(
        turn_id=turn_id, chat_session_id=None, request=query,
        scope=tc.Scope(customer_id=str(cid), project_id=str(pid), user_id=str(uid)),
        agent_type=persona, resume=tc.Resume.resumed,
        requested_at=datetime.now(UTC).replace(tzinfo=None),
    )
    if gate is None:
        gate = tc.LlmListwiseGate(cfg) if cfg.enabled else KeepAllGate()
    ports = tc.Ports(
        window=StaticWindow(window),
        lanes=mempp_lanes(cfg, k=k, occurred_before=occurred_before, update_hits=update_hits),
        live_context=NoLiveContext(), gate=gate, telemetry=tc.NoopTelemetry(),
    )
    result = asyncio.run(tc.select_turn_context(turn, ports, cfg))
    order = [uuid.UUID(c.memory_id) for c in result.delivered]
    if not order:
        return [], result
    db = get_session()
    try:
        by_id = {m.id: m for m in db.query(AgentMemory).filter(AgentMemory.id.in_(order)).all()}
        return _materialize([by_id[i] for i in order if i in by_id]), result
    finally:
        db.close()


def recall_turn_context(
    persona: str,
    query: str,
    k: int = 24,
    update_hits: bool = True,
    occurred_before: datetime | None = None,
    **kwargs,
) -> list[dict]:
    """``recall_turn_context_with_meta`` without the meta: a drop-in for
    ``recall_facts`` (same arguments, same row shape)."""
    rows, _ = recall_turn_context_with_meta(
        persona, query, k=k, update_hits=update_hits, occurred_before=occurred_before, **kwargs)
    return rows
