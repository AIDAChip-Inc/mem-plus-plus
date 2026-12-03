"""Thin wrapper over the memory engine's public API.

The engine (built in parallel — do NOT depend on its branch) exposes, per
Nizam's interface contract::

    memory.recall.recall_facts(persona, query, k=24)
        -> list[dict{summary, occurred_at, hit_count, by}]
    memory.recall.store_facts(persona, content, mode='auto')       -> dict
    memory.recall.store_facts_verbatim(persona, facts)             -> dict

Recall params: top-k=24, RRF K=60, half-life 7d. The RRF leg weights, the
per-leg candidate cap and the lexical-OR switch are env-overridable in
``memory.config``; ``live_recall_params()`` reads the values actually in effect
so the results JSON records them.

Everything goes through this one file so that if the import path shifts at
integration, only ``_ENGINE_IMPORT_PATH`` changes. The import is lazy — a
harness dry-run uses ``StubMemoryClient`` and never touches the engine.
"""
from __future__ import annotations

import asyncio
import hashlib
import importlib
import json
import re
import threading
import uuid
from contextlib import nullcontext
from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from typing import Any, Protocol

_ENGINE_IMPORT_PATH = "memory.recall"

# Recall parameter DEFAULTS (memory/config.py with no env overrides). For what
# a run actually used, call live_recall_params(); these are display fallbacks.
DEFAULT_K = 24
RRF_K = 60
RRF_WEIGHTS = (1.0, 1.0, 2.0)  # fuzzy / tag / vector
HALF_LIFE_DAYS = 7


#: ``--recall`` choices: the engine's default hybrid recall, or the opt-in
#: turn-context pipeline (lanes -> fuse -> one listwise gate).
RECALL_MODES = ("default", "turn_context")
#: ``--turn-context-gate`` choices: the listwise LLM gate, or a gate that keeps
#: every pool row and bills nothing (a lanes-only control, and the stub's gate).
TURN_CONTEXT_GATES = ("llm", "keep_all")


def live_recall_params(recall_mode: str = "default", turn_context: dict | None = None) -> dict:
    """The engine's recall parameters as currently configured, env overrides
    included (MEMORY_RRF_W_FUZZY / _TAG / _VECTOR, MEMORY_CANDIDATE_LIMIT,
    MEMORY_LEXICAL_OR). ``memory.config`` reads the environment at import, so
    this reflects the process the run executes in. ``recall_mode`` and, for
    ``turn_context``, the pipeline description (``pipeline_version``, gate
    model, lanes) are recorded alongside."""
    cfg = importlib.import_module("memory.config")
    return {
        "recall_mode": recall_mode,
        **({"turn_context": turn_context} if recall_mode == "turn_context" else {}),
        "rrf_k": cfg.MEMORY_RRF_K,
        "weights": [cfg.MEMORY_RRF_W_FUZZY, cfg.MEMORY_RRF_W_TAG, cfg.MEMORY_RRF_W_VECTOR],
        "weights_order": ["fuzzy", "tag", "vector"],
        "candidate_limit": cfg.CANDIDATE_LIMIT,
        "lexical_or": cfg.MEMORY_LEXICAL_OR,
        "half_life_days": cfg.RECENCY_HALF_LIFE_DAYS,
        "project_memory_enabled": cfg.MEMORY_PROJECT_ENABLED,
    }


class MemoryBackend(Protocol):
    """The surface the harness codes against (real engine or stub)."""

    def store_facts_verbatim(self, persona: str, facts: Sequence[str | dict]) -> dict: ...
    def store_facts(self, persona: str, content: str, mode: str = "auto") -> dict: ...
    def recall_facts(
        self, persona: str, query: str, k: int = DEFAULT_K, update_hits: bool = True,
        occurred_before: datetime | None = None,
    ) -> list[dict]: ...
    def count_facts(self, persona: str) -> int: ...


def evaluation_scope(memory, benchmark: str, example_id: str):
    """Use a backend's explicit example boundary, if it exposes one."""
    factory = getattr(memory, "example_scope", None)
    return factory(benchmark, example_id) if factory is not None else nullcontext()


def turn_context_meta(result: Any) -> dict:
    """One question's ``TurnContext`` as JSON-able numbers and closed labels:
    how the rows were chosen, the lanes' sizes, and what the gate cost."""
    from memory.turn_context import Label  # noqa: PLC0415 — lazy: stub runs need no engine

    kept = sum(1 for v in result.verdicts if v.label is Label.keep)
    maybe = sum(1 for v in result.verdicts if v.label is Label.maybe)
    return {
        "path": result.path.value,
        "failure": result.failure.value if result.failure else None,
        "pipeline_version": result.pipeline_version,
        "lanes": {s.lane: (None if s.failed else s.size) for s in result.lanes},
        "pool_size": result.pool_size,
        "n_injected": len(result.injected),
        "n_kept": kept,
        "n_maybe": maybe,
        "unknown_ids": result.unknown_ids,
        "latency_s": round(result.latency_seconds, 4),
        "gate_latency_s": (None if result.gate_latency_seconds is None
                           else round(result.gate_latency_seconds, 4)),
        "gate_calls": len(result.usage) + result.unmetered_calls,
        "gate_unmetered_calls": result.unmetered_calls,
        "gate_input_tokens": sum(u.input_tokens for u in result.usage),
        "gate_output_tokens": sum(u.output_tokens for u in result.usage),
        "gate_usd": round(result.usd, 6),
        "gate_models": sorted({u.model for u in result.usage}),
    }


def _turn_context_setup(gate_kind: str, *, max_lanes: int | None = None) -> tuple[Any, Any, dict]:
    """``(config, gate, description)`` for a turn-context run: the config from
    ``memory.config`` (env overrides included; ``max_lanes`` keeps the first
    lanes only), the selected gate, and what the results JSON records about them."""
    if gate_kind not in TURN_CONTEXT_GATES:
        raise ValueError(f"turn_context gate must be one of {TURN_CONTEXT_GATES}, got {gate_kind!r}")
    tc = importlib.import_module("memory.turn_context")
    adapters = importlib.import_module("memory.turn_context.adapters")
    cfg = tc.TurnContextConfig.from_env()
    if max_lanes is not None:
        cfg = cfg.model_copy(update={"lanes": cfg.lanes[:max_lanes]})
    if gate_kind == "llm":
        # Import the gate's SDK here, on the main thread, before the worker
        # threads start: its first (lazy) import inside one worker's gate call
        # races another worker's OpenAI embedding request over the half-imported
        # ``httpx`` module, and that lane fails ("partially initialized module").
        importlib.import_module("anthropic")
    gate = tc.LlmListwiseGate(cfg) if gate_kind == "llm" else adapters.KeepAllGate()
    desc = {
        "pipeline_version": tc.pipeline_version(cfg, gate.version_inputs()),
        "gate": gate_kind,
        "gate_model": cfg.gate.model if gate_kind == "llm" else None,
        "gate_effort": cfg.gate.effort if gate_kind == "llm" else None,
        "lanes": [{"name": lane.name, **lane.params} for lane in cfg.lanes],
        "total_cap_seconds": cfg.total_cap_seconds,
        "search_timeout_seconds": cfg.search_timeout_seconds,
        "no_llm_max_rows": cfg.no_llm_max_rows,
        "window": "empty (benchmark questions carry no prior chat)",
        "live_context_dedup": "off (no live chat session in a benchmark)",
    }
    return cfg, gate, desc


class _RecallMeta:
    """Per-thread last-recall meta: the harness runs conversations on worker
    threads, and reads a question's meta right after its own recall."""

    def __init__(self) -> None:
        self._local = threading.local()

    def put(self, meta: dict | None) -> None:
        self._local.meta = meta

    def pop(self) -> dict | None:
        meta = getattr(self._local, "meta", None)
        self._local.meta = None
        return meta


class MemoryClient:
    """Adapter over the real engine module. Imported lazily on first use.

    ``recall_mode="turn_context"`` routes ``recall_facts`` through the engine's
    turn-context pipeline (``memory.recall.recall_turn_context_with_meta``)
    with the ``turn_context_gate`` gate; each recall's meta is then read with
    ``pop_recall_meta()``."""

    def __init__(self, import_path: str = _ENGINE_IMPORT_PATH, *, recall_mode: str = "default",
                 turn_context_gate: str = "llm"):
        if recall_mode not in RECALL_MODES:
            raise ValueError(f"recall_mode must be one of {RECALL_MODES}, got {recall_mode!r}")
        self._import_path = import_path
        self._engine: Any = None
        self.recall_mode = recall_mode
        self._meta = _RecallMeta()
        self._tc: tuple[Any, Any, dict] | None = (
            _turn_context_setup(turn_context_gate) if recall_mode == "turn_context" else None)

    def recall_description(self) -> dict | None:
        """What the results JSON records about the turn-context pipeline."""
        return self._tc[2] if self._tc is not None else None

    def pop_recall_meta(self) -> dict | None:
        """The meta of this thread's last ``recall_facts`` (None in default mode)."""
        return self._meta.pop()

    scope_policy = "per-benchmark-example-project-v1"

    def example_scope(self, benchmark: str, example_id: str):
        """Each independent benchmark world is a project, with sharing intact.

        Stable IDs allow reuse-ingest in the same benchmark/example. JSON array
        encoding avoids delimiter collisions. No environment/global flag changes.
        """
        ns = uuid.uuid5(uuid.NAMESPACE_DNS, "eval.memory-research.aidachip.com")
        customer = uuid.uuid5(ns, json.dumps([benchmark]))
        project = uuid.uuid5(ns, json.dumps([benchmark, example_id]))
        return self._load().project_scope(project_id=project, customer_id=customer)

    def _load(self) -> Any:
        if self._engine is None:
            self._engine = importlib.import_module(self._import_path)
        return self._engine

    def store_facts_verbatim(self, persona: str, facts: Sequence[str | dict]) -> dict:
        return self._load().store_facts_verbatim(persona, list(facts))

    def store_facts(self, persona: str, content: str, mode: str = "auto") -> dict:
        return self._load().store_facts(persona, content, mode=mode)

    def recall_facts(
        self, persona: str, query: str, k: int = DEFAULT_K, update_hits: bool = True,
        occurred_before: datetime | None = None,
    ) -> list[dict]:
        """``update_hits=False`` is a read-only recall — no hit-count/salience
        mutation — so an eval that snapshots recall twice (e.g. the consolidation
        BEFORE/AFTER sweep) does not perturb ranking between the two passes.
        ``occurred_before`` is the as-of bound (``occurred_at <= θ``)."""
        if self._tc is None:
            return self._load().recall_facts(persona, query, k=k, update_hits=update_hits,
                                             occurred_before=occurred_before)
        cfg, gate, _desc = self._tc
        rows, result = self._load().recall_turn_context_with_meta(
            persona, query, k=k, update_hits=update_hits, occurred_before=occurred_before,
            config=cfg, gate=gate)
        self._meta.put(turn_context_meta(result))
        return rows

    def count_facts(self, persona: str) -> int:
        """Cheap scope-filtered existence COUNT — the reuse-ingest detector.

        Counts active rows in the EXACT own-scope ``store_facts_verbatim`` writes to
        and ``recall_facts`` reads from — ``(user_id, agent_type=persona, project_id,
        is_active)`` — so a non-zero count deterministically means recall for this
        persona will see prior memories (it does NOT depend on any query text). Reuses
        the engine's single-sourced ``_scope`` / ``get_session`` / ``AgentMemory``
        (fetched through the one lazy import path, so a stub dry-run never imports the
        engine) rather than re-deriving scope, so it can never drift from the
        write/read scope.
        """
        mod = self._load()
        uid, pid, _cid, _slug = mod._scope()
        db = mod.get_session()
        try:
            return (
                db.query(mod.AgentMemory.id)
                .filter(
                    mod.AgentMemory.user_id == uid,
                    mod.AgentMemory.agent_type == persona,
                    mod.AgentMemory.project_id == pid,
                    mod.AgentMemory.is_active.is_(True),
                )
                .count()
            )
        finally:
            db.close()


_WORD = re.compile(r"[a-z0-9]+")


class StubMemoryClient:
    """In-memory, dependency-free backend for testing / dry-runs.

    Stores facts verbatim per persona and ranks recall by deterministic
    token-overlap (Jaccard), highest first — enough to exercise the full
    harness (ingest → recall → score) without the engine or an API key. The
    returned dict shape matches the engine contract: summary/occurred_at/
    hit_count/by.
    """

    def __init__(self, *, recall_mode: str = "default"):
        if recall_mode not in RECALL_MODES:
            raise ValueError(f"recall_mode must be one of {RECALL_MODES}, got {recall_mode!r}")
        self._store: dict[str, list[str]] = {}
        # fact text -> occurred_at, for facts stored in dict form with a date.
        self._dates: dict[str, dict[str, datetime]] = {}
        self.recall_mode = recall_mode
        self._meta = _RecallMeta()
        # The stub's turn-context arm: its own ranking as the one lane, the
        # keep-all gate. Exercises the pipeline offline; scores equal default.
        self._tc = (_turn_context_setup("keep_all", max_lanes=1)
                    if recall_mode == "turn_context" else None)

    def recall_description(self) -> dict | None:
        return self._tc[2] if self._tc is not None else None

    def pop_recall_meta(self) -> dict | None:
        return self._meta.pop()

    def store_facts_verbatim(self, persona: str, facts: Sequence[str | dict]) -> dict:
        bucket = self._store.setdefault(persona, [])
        dates = self._dates.setdefault(persona, {})
        for fact in facts:
            if isinstance(fact, dict):
                text = str(fact.get("summary") or "")
                occ = fact.get("occurred_at")
                if occ is not None:
                    dates[text] = occ if isinstance(occ, datetime) else datetime.fromisoformat(occ)
                bucket.append(text)
            else:
                bucket.append(fact)
        return {"stored": len(facts)}

    def store_facts(self, persona: str, content: str, mode: str = "auto") -> dict:
        return self.store_facts_verbatim(persona, [content])

    def count_facts(self, persona: str) -> int:
        """Number of facts stored for ``persona`` — the stub's reuse-ingest detector
        (mirrors the engine's scope-filtered COUNT: >0 means recall will see prior
        memories for this persona)."""
        return len(self._store.get(persona, []))

    def recall_facts(
        self, persona: str, query: str, k: int = DEFAULT_K, update_hits: bool = True,
        occurred_before: datetime | None = None,
    ) -> list[dict]:
        rows = self._rank(persona, query, k, occurred_before)
        if self._tc is None:
            return rows
        return self._turn_context(persona, query, rows)

    def _turn_context(self, persona: str, query: str, rows: list[dict]) -> list[dict]:
        tc = importlib.import_module("memory.turn_context")
        adapters = importlib.import_module("memory.turn_context.adapters")
        cfg, gate, _desc = self._tc
        by_id = {hashlib.sha1(r["summary"].encode(), usedforsecurity=False).hexdigest(): r for r in rows}

        class _StubLane:
            async def search(self, turn, window):
                return [tc.Candidate(memory_id=i, content=r["summary"]) for i, r in by_id.items()]

        turn = tc.Turn(turn_id=hashlib.sha256(f"{persona}|{query}".encode()).hexdigest()[:32],
                       chat_session_id=None, request=query,
                       scope=tc.Scope(customer_id="stub", project_id="stub", user_id="stub"),
                       agent_type=persona, resume=tc.Resume.resumed,
                       requested_at=datetime(2000, 1, 1))
        lanes = tuple(tc.NamedLane(lane.name, _StubLane()) for lane in cfg.lanes)
        ports = tc.Ports(window=adapters.StaticWindow(), lanes=lanes,
                         live_context=adapters.NoLiveContext(), gate=gate,
                         telemetry=tc.NoopTelemetry())
        result = asyncio.run(tc.select_turn_context(turn, ports, cfg))
        self._meta.put(turn_context_meta(result))
        return [by_id[c.memory_id] for c in result.delivered]

    def _rank(
        self, persona: str, query: str, k: int, occurred_before: datetime | None,
    ) -> list[dict]:
        # update_hits is accepted for protocol parity; the stub keeps no hit state.
        # occurred_before mirrors the engine: undated facts fail the bound.
        q = Counter(_WORD.findall(query.lower()))
        dates = self._dates.get(persona, {})
        scored: list[tuple[float, str]] = []
        for fact in self._store.get(persona, []):
            if occurred_before is not None and not (
                fact in dates and dates[fact] <= occurred_before
            ):
                continue
            f = Counter(_WORD.findall(fact.lower()))
            inter = sum((q & f).values())
            union = sum((q | f).values()) or 1
            scored.append((inter / union, fact))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [
            {"summary": fact, "occurred_at": None, "hit_count": 0, "by": persona}
            for score, fact in scored[:k]
            if score > 0
        ]
