"""OrgMemBench runner in the paper protocol (Table 1, Section B.3, Table 6).

The benchmark's own code supplies the corpus and question loaders, the neutral
answer prompt with its 40,000-character context cut, and the rubric judge
prompt and weighted scoring. They are imported from an OrgMemBench checkout
(``--orgmembench-dir``) and called unchanged. The paper replaces only the
models: the answerer is ``gpt-4o-mini`` or ``gpt-4.1-mini`` and the rubric judge
is ``gpt-4o-mini`` at temperature 0, run three times (one seed each). The Mem++
side follows Table 6 for OrgMemBench: local ONNX all-MiniLM-L6-v2 (384), RRF
weights 1/1/4, 50 candidates per index, conjunctive lexical matching, k = 50;
only questions that carry an as-of date (Audit Replay) get the date bound.

Each artifact is stored whole, embedded from its text (the encoder keeps the
first 256 word pieces), with its source date as ``occurred_at`` and a ``by:``
author tag, as the benchmark's Mem++ adapter does. Retrieved rows are rendered
in that adapter's evidence format.

Phases (each writes JSON under ``--out``; the later ones reuse the earlier):

    ingest     store the tier's artifacts (idempotent: a full scope is kept)
    retrieve   one arm's rows per question: ``--recall default`` (hybrid recall)
               or ``--recall turn_context`` (lanes -> fuse -> listwise gate)
    answer     the neutral answerer over the stored contexts (gate selections
               are therefore shared across answerers)
    judge      the rubric judge, once per seed
    summarize  scores, paired bootstrap CIs, context and evidence accounting

Every paid phase takes ``--max-usd``: the running spend of all phases is kept
in ``<out>/spend.json`` and a phase stops submitting work once it would pass
the cap.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from datetime import time as day_time
from pathlib import Path
from typing import Any

# ── protocol constants ──────────────────────────────────────────────────────

#: Table 6, OrgMemBench column. The engine reads these at import time.
PROFILE_ENV: dict[str, str] = {
    "MEMORY_EMBEDDING_BACKEND": "onnx",
    "MEMORY_EMBEDDINGS_ENABLED": "1",
    "MEMORY_RRF_W_FUZZY": "1",
    "MEMORY_RRF_W_TAG": "1",
    "MEMORY_RRF_W_VECTOR": "4",
    "MEMORY_CANDIDATE_LIMIT": "50",
    "MEMORY_LEXICAL_OR": "0",
}
DEFAULT_K = 50
JUDGE_MODEL = "gpt-4o-mini"
ANSWERERS = ("gpt-4o-mini", "gpt-4.1-mini")
DEFAULT_SEEDS = (1, 2, 3)
ANSWER_MAX_TOKENS = 4096
JUDGE_MAX_TOKENS = 2048
#: USD per million (input, output) tokens.
OPENAI_PRICES: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
}
CATEGORY_NAMES = {
    "C1": "Supersession", "C2": "Decision Provenance", "C3": "Bi-temporal",
    "C4": "Audit Replay", "C5": "Justification Chain", "C6": "Contradiction",
}
AGENT_TYPE = "orgmembench-mempp"
_NS = uuid.uuid5(uuid.NAMESPACE_DNS, "orgmembench.eval.mem-plus-plus")
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261202


# ── benchmark code (imported from the checkout, never copied) ───────────────

class Upstream:
    """The OrgMemBench modules this runner uses, from ``root``."""

    def __init__(self, root: Path):
        root = root.resolve()
        if not (root / "orgmembench" / "judge.py").is_file():
            raise SystemExit(f"not an OrgMemBench checkout: {root}")
        # The harness refuses LLM roles unless dry-run is off; the models are ours.
        os.environ["ORGMEMBENCH_DRY_RUN"] = "0"
        # Appended, so nothing in the checkout shadows an installed module.
        if str(root) not in sys.path:
            sys.path.append(str(root))
        from orgmembench import answerer, corpus, judge, llm, questions, schemas  # noqa: PLC0415

        self.root = root
        self.answerer, self.corpus, self.judge = answerer, corpus, judge
        self.llm, self.questions, self.schemas = llm, questions, schemas
        self.max_context_chars: int = answerer._MAX_CONTEXT_CHARS

    def commit(self) -> str | None:
        try:
            return subprocess.check_output(["git", "-C", str(self.root), "rev-parse", "HEAD"],
                                           text=True, timeout=10).strip()
        except (OSError, subprocess.SubprocessError):
            return None


def as_of_of(question) -> str | None:
    """The question's as-of date, read where the benchmark's runner reads it."""
    md = question.metadata or {}
    gt = question.ground_truth_answer or {}
    for src, keys in ((md, ("as_of", "as_of_date")), (gt, ("as_of_date", "as_of"))):
        for k in keys:
            if src.get(k):
                return str(src[k])
    return None


def parse_bound(value: str | None, *, upper: bool = False) -> datetime | None:
    """``YYYY-MM-DD`` covers the whole UTC day (``upper``: its last instant)."""
    if value is None:
        return None
    if len(value) == 10:
        d = datetime.strptime(value, "%Y-%m-%d").date()
        return datetime.combine(d, day_time.max if upper else day_time.min, UTC)
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


# ── rendering and accounting (pure) ─────────────────────────────────────────

def render_row(slot_id: str, thread_id: str | None, date: str | None, author: str | None, content: str) -> str:
    """One retrieved row in the benchmark Mem++ adapter's evidence format."""
    return (f"[{slot_id}; thread={thread_id or 'not supplied'}; {date or 'undated'}; "
            f"{author or 'author not supplied'}]\n{content}")


def join_context(snippets: Sequence[str]) -> str:
    return "\n\n".join(snippets) or "No relevant evidence found."


def context_accounting(snippets: Sequence[str], limit: int) -> dict:
    """What of the joined ``snippets`` the answerer reads under a ``limit``-char cut.

    ``rows_reaching``: rows that start before the cut (the last may be cut
    short); ``rows_whole``: rows that end before it."""
    starts, pos = [], 0
    for i, s in enumerate(snippets):
        if i:
            pos += 2  # the "\n\n" separator
        starts.append((pos, pos + len(s)))
        pos += len(s)
    total = pos
    return {
        "rows": len(snippets),
        "chars": total,
        "chars_to_answerer": min(total, limit),
        "clamp_cut": total > limit,
        "rows_reaching": sum(1 for a, _ in starts if a < limit),
        "rows_whole": sum(1 for _, b in starts if b <= limit),
    }


def evidence_recall(gold: Iterable[str], slots: Iterable[str]) -> float | None:
    """Share of the gold evidence artifacts among ``slots`` (None: no gold)."""
    g = set(gold)
    return len(g & set(slots)) / len(g) if g else None


def paired_bootstrap(a: Sequence[float], b: Sequence[float], *, resamples: int = BOOTSTRAP_RESAMPLES,
                     seed: int = BOOTSTRAP_SEED) -> dict:
    """Mean of ``b - a`` over paired questions with a percentile 95% CI."""
    import numpy as np  # noqa: PLC0415

    if len(a) != len(b):
        raise ValueError("paired samples differ in length")
    if not a:
        return {"n": 0, "delta": None, "ci95": [None, None], "p_b_le_a": None}
    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(resamples, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"n": len(d), "delta": float(d.mean()), "ci95": [float(lo), float(hi)],
            "p_b_le_a": float((means <= 0).mean())}


def openai_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    pin, pout = OPENAI_PRICES[model]
    return (input_tokens * pin + output_tokens * pout) / 1_000_000


# ── spend ledger ────────────────────────────────────────────────────────────

class Spend:
    """Running USD across phases in ``<out>/spend.json``; stops at ``cap``."""

    def __init__(self, out: Path, cap: float):
        self.path = out / "spend.json"
        self.cap = cap
        self._lock = threading.Lock()
        self.data: dict[str, float] = json.loads(self.path.read_text()) if self.path.exists() else {}

    @property
    def total(self) -> float:
        return sum(self.data.values())

    def exceeded(self) -> bool:
        return self.total >= self.cap

    def add(self, key: str, usd: float) -> None:
        with self._lock:
            self.data[key] = round(self.data.get(key, 0.0) + usd, 6)
            self.path.write_text(json.dumps(self.data, indent=2, sort_keys=True))


# ── OpenAI-backed stand-in for the benchmark's LLM client ───────────────────

class OpenAIChat:
    """Has the two methods the benchmark's answerer and judge call
    (``complete``, ``complete_json``), backed by an OpenAI chat model at
    temperature 0 with a fixed seed. Returns the benchmark's ``LLMResponse``."""

    def __init__(self, up: Upstream, model: str, *, seed: int, max_tokens: int, json_mode: bool = False,
                 client: Any = None):
        if model not in OPENAI_PRICES:
            raise ValueError(f"no price listed for {model}")
        self.up, self.model, self.seed = up, model, seed
        self.max_tokens, self.json_mode = max_tokens, json_mode
        #: Whether the last ``complete_json`` reply held a JSON object.
        self.last_parsed: bool | None = None
        if client is None:
            from openai import OpenAI  # noqa: PLC0415

            client = OpenAI(max_retries=4, timeout=120)
        self._client = client

    def complete(self, prompt: str, system: str | None = None):
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}]
        extra = {"response_format": {"type": "json_object"}} if self.json_mode else {}
        t0 = time.monotonic()
        resp = self._client.chat.completions.create(model=self.model, messages=messages, temperature=0,
                                                    seed=self.seed, max_tokens=self.max_tokens, **extra)
        latency_ms = (time.monotonic() - t0) * 1000
        u = resp.usage
        in_tok, out_tok = (u.prompt_tokens, u.completion_tokens) if u else (0, 0)
        return self.up.llm.LLMResponse(text=resp.choices[0].message.content or "", input_tokens=in_tok,
                                       output_tokens=out_tok, cost_usd=openai_usd(self.model, in_tok, out_tok),
                                       latency_ms=latency_ms)

    def complete_json(self, prompt: str, system: str | None = None):
        resp = self.complete(prompt, system=system)
        data = self.up.llm._extract_json(resp.text)
        self.last_parsed = bool(data)
        return data, resp


# ── engine side ─────────────────────────────────────────────────────────────

def apply_profile() -> None:
    """Set the Table 6 profile before the engine is imported, then verify it."""
    for k, v in PROFILE_ENV.items():
        os.environ[k] = v
    from memory import config  # noqa: PLC0415

    got = (config.MEMORY_EMBEDDING_BACKEND, config.MEMORY_EMBEDDINGS_ENABLED, config.MEMORY_RRF_W_FUZZY,
           config.MEMORY_RRF_W_TAG, config.MEMORY_RRF_W_VECTOR, config.CANDIDATE_LIMIT, config.MEMORY_LEXICAL_OR)
    if got != ("onnx", True, 1.0, 1.0, 4.0, 50, False):
        raise SystemExit(f"engine profile is not Table 6's OrgMemBench profile: {got} "
                         "(was memory.config imported before apply_profile?)")


def live_profile() -> dict:
    from memory import config  # noqa: PLC0415

    return {"embedding_backend": config.MEMORY_EMBEDDING_BACKEND, "embedding_dim": config.EMBEDDING_DIM,
            "rrf_k": config.MEMORY_RRF_K,
            "weights_fuzzy_tag_vector": [config.MEMORY_RRF_W_FUZZY, config.MEMORY_RRF_W_TAG,
                                         config.MEMORY_RRF_W_VECTOR],
            "candidate_limit": config.CANDIDATE_LIMIT, "lexical_or": config.MEMORY_LEXICAL_OR,
            "recent_reserve": config.MEMORY_RECALL_RECENT_RESERVE}


class Scope:
    """The namespace one run's records live in (``run_id`` x tier x company)."""

    def __init__(self, run_id: str, tier: str, company: str = "helix"):
        self.run_id = str(uuid.UUID(run_id))
        self.user_id = uuid.uuid5(_NS, json.dumps([self.run_id, f"{company}-{tier}"]))
        self.project_id = uuid.uuid5(self.user_id, company)
        self.customer_id = uuid.uuid5(self.user_id, "customer:" + company)


def ingest(up: Upstream, scope: Scope, tier: str) -> dict:
    from memory.db import get_session  # noqa: PLC0415
    from memory.extraction import reconcile_tags  # noqa: PLC0415
    from memory.models import AgentMemory  # noqa: PLC0415
    from memory.store import PostgresMemoryStore, make_scope_key  # noqa: PLC0415

    arts = up.corpus.load_corpus(tier)
    db = get_session()
    try:
        if db.get_bind().dialect.name != "postgresql":
            raise SystemExit("OrgMemBench runs need PostgreSQL/pgvector")
        have = db.query(AgentMemory).filter_by(user_id=scope.user_id, agent_type=AGENT_TYPE).count()
        if have == len(arts):
            return {"artifacts": len(arts), "inserted": 0, "reused": have}
        if have:
            raise SystemExit(f"scope holds {have} of {len(arts)} rows: use a fresh --run-id")
        t0 = time.monotonic()
        store = PostgresMemoryStore(db)
        for art in arts:
            occurred = parse_bound(art.timestamp)
            mid = uuid.uuid5(scope.project_id, json.dumps([art.slot_id, art.thread_id]))
            row = AgentMemory(
                id=mid, user_id=scope.user_id, project_id=scope.project_id, customer_id=scope.customer_id,
                agent_type=AGENT_TYPE,
                session_id=uuid.uuid5(scope.project_id, art.thread_id) if art.thread_id else None,
                source_message_id=mid, content=art.text, context_summary=art.text,
                agent_summary=json.dumps({"slot_id": art.slot_id, "author": art.author,
                                          "source_type": art.source_type, "thread_id": art.thread_id}),
                occurred_at=occurred)
            if occurred is not None:
                row.valid_from = occurred
            store._populate_search_fields(row, tsv_source=art.text, embed_source=art.text)
            if row.embedding is None:
                raise RuntimeError("embedding unavailable; nothing committed")
            row.tags = reconcile_tags(db, make_scope_key(scope.user_id, AGENT_TYPE, scope.project_id),
                                      ["by:" + art.author] if art.author else [])
            db.add(row)
        db.commit()
        return {"artifacts": len(arts), "inserted": len(arts), "reused": 0,
                "seconds": round(time.monotonic() - t0, 2)}
    finally:
        db.close()


def _row_payload(row) -> dict:
    meta = json.loads(row.agent_summary)
    occurred = row.occurred_at
    if occurred is not None and occurred.tzinfo is None:
        occurred = occurred.replace(tzinfo=UTC)
    date = occurred.astimezone(UTC).isoformat() if occurred else None
    return {"record_id": str(row.id), "slot_id": meta["slot_id"], "thread_id": meta["thread_id"],
            "date": date, "author": meta["author"], "content": row.content}


def slot_map(scope: Scope) -> dict[str, str]:
    """record id -> source slot id, for the whole scope."""
    from memory.db import get_session  # noqa: PLC0415
    from memory.models import AgentMemory  # noqa: PLC0415

    db = get_session()
    try:
        rows = db.query(AgentMemory.id, AgentMemory.agent_summary).filter_by(
            user_id=scope.user_id, agent_type=AGENT_TYPE).all()
        return {str(i): json.loads(s)["slot_id"] for i, s in rows}
    finally:
        db.close()


def recall_default(scope: Scope, query: str, k: int, upper: datetime | None) -> tuple[list[dict], dict]:
    from memory.db import get_session  # noqa: PLC0415
    from memory.store import PostgresMemoryStore  # noqa: PLC0415

    db = get_session()
    try:
        rows = PostgresMemoryStore(db).recall(user_id=scope.user_id, project_id=scope.project_id,
                                              agent_type=AGENT_TYPE, query=query, k=k, update_hits=False,
                                              occurred_before=upper)
        return [_row_payload(r) for r in rows], {}
    finally:
        db.close()


class TurnContextRecall:
    """The turn-context pipeline over the run's scope: the configured lanes
    (the recall lane at ``k``), fused, judged by the listwise LLM gate."""

    def __init__(self, scope: Scope, k: int):
        import anthropic  # noqa: F401, PLC0415 — import on the main thread (see eval.memory_client)

        from memory import turn_context as tc  # noqa: PLC0415

        self.tc, self.scope, self.k = tc, scope, k
        self.cfg = tc.TurnContextConfig.from_env()
        self.gate = tc.LlmListwiseGate(self.cfg)
        self.description = {
            "pipeline_version": tc.pipeline_version(self.cfg, self.gate.version_inputs()),
            "gate_model": self.cfg.gate.model, "gate_effort": self.cfg.gate.effort,
            "gate_timeout_seconds": self.cfg.gate.timeout_seconds,
            "total_cap_seconds": self.cfg.total_cap_seconds, "no_llm_max_rows": self.cfg.no_llm_max_rows,
            "lanes": [{"name": lane.name, **lane.params} for lane in self.cfg.lanes],
            "recall_lane_k": k, "window": "empty (a benchmark question has no prior chat)",
            "live_context_dedup": "off (no live chat session)",
        }

    def __call__(self, qid: str, query: str, upper: datetime | None) -> tuple[list[dict], dict]:
        from memory.db import get_session  # noqa: PLC0415
        from memory.models import AgentMemory  # noqa: PLC0415
        from memory.turn_context.adapters import NoLiveContext, StaticWindow, mempp_lanes  # noqa: PLC0415

        tc, s = self.tc, self.scope
        turn = tc.Turn(
            turn_id=hashlib.sha256(f"{s.run_id}|{qid}".encode()).hexdigest()[:32], chat_session_id=None,
            request=query, scope=tc.Scope(customer_id=str(s.customer_id), project_id=str(s.project_id),
                                          user_id=str(s.user_id)),
            agent_type=AGENT_TYPE, resume=tc.Resume.resumed, requested_at=datetime.now(UTC).replace(tzinfo=None))
        ports = tc.Ports(window=StaticWindow(()),
                         lanes=mempp_lanes(self.cfg, k=self.k, occurred_before=upper, update_hits=False),
                         live_context=NoLiveContext(), gate=self.gate, telemetry=tc.NoopTelemetry())
        result = asyncio.run(tc.select_turn_context(turn, ports, self.cfg))
        order = [uuid.UUID(c.memory_id) for c in result.delivered]
        db = get_session()
        try:
            by_id = {m.id: m for m in db.query(AgentMemory).filter(AgentMemory.id.in_(order)).all()} if order else {}
            rows = [_row_payload(by_id[i]) for i in order if i in by_id]
        finally:
            db.close()
        labels = {v.memory_id: v.label.value for v in result.verdicts}
        kept_as = {v.memory_id: v.kept_as for v in result.verdicts}
        meta = {
            "path": result.path.value, "failure": result.failure.value if result.failure else None,
            "lanes": {st.lane: (None if st.failed else st.size) for st in result.lanes},
            "pool_size": result.pool_size, "pool_ids": list(result.pool_ids),
            "n_injected": len(result.injected),
            "n_kept": sum(1 for v in result.verdicts if v.label.value == "keep"),
            "n_maybe": sum(1 for v in result.verdicts if v.label.value == "maybe"),
            "delivered_labels": [labels.get(str(i)) for i in order],
            "delivered_kept_as": [kept_as.get(str(i)) for i in order],
            "unknown_ids": result.unknown_ids,
            "latency_s": round(result.latency_seconds, 4),
            "gate_latency_s": None if result.gate_latency_seconds is None else round(result.gate_latency_seconds, 4),
            "gate_input_tokens": sum(u.input_tokens for u in result.usage),
            "gate_output_tokens": sum(u.output_tokens for u in result.usage),
            "gate_usd": round(result.usd, 6), "gate_unmetered_calls": result.unmetered_calls,
            "gate_models": sorted({u.model for u in result.usage}),
        }
        return rows, meta


# ── phases ──────────────────────────────────────────────────────────────────

def _load_jsonl(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {(r := json.loads(line))["qid"]: r for line in path.read_text().splitlines() if line.strip()}


def _run_pending(pending: list, work: Callable[[Any], dict], sink: Path, spend: Spend, parallel: int,
                 cost_of: Callable[[dict], float], spend_key: str) -> int:
    """Run ``work`` over ``pending`` (``parallel`` at once), appending each record
    to ``sink`` and its cost to the ledger; stops submitting past the cap."""
    done = 0
    lock = threading.Lock()
    with sink.open("a") as fh, ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
        futures = set()
        it = iter(pending)
        while True:
            while len(futures) < max(1, parallel) and not spend.exceeded():
                item = next(it, None)
                if item is None:
                    break
                futures.add(pool.submit(work, item))
            if not futures:
                break
            fut = next(as_completed(futures))
            futures.discard(fut)
            rec = fut.result()
            with lock:
                fh.write(json.dumps(rec, default=str) + "\n")
                fh.flush()
                spend.add(spend_key, cost_of(rec))
                done += 1
    if spend.exceeded():
        print(f"stopped at the spend cap: ${spend.total:.4f} >= ${spend.cap}", file=sys.stderr)
    return done


def phase_retrieve(args, up: Upstream, spend: Spend) -> Path:
    scope = Scope(args.run_id, args.tier)
    qs = up.questions.load_questions(args.tier)
    if args.limit:
        qs = qs[:args.limit]
    sink = args.out / f"retrieval_{args.recall}.jsonl"
    done = _load_jsonl(sink)
    if args.recall == "turn_context":
        recall = TurnContextRecall(scope, args.k)
        description = recall.description

        def fetch(q):
            return recall(q.id, q.text, parse_bound(as_of_of(q), upper=True))
    else:
        description = None

        def fetch(q):
            return recall_default(scope, q.text, args.k, parse_bound(as_of_of(q), upper=True))
    slots = slot_map(scope)
    limit = up.max_context_chars

    def work(q) -> dict:
        t0 = time.monotonic()
        rows, meta = fetch(q)
        latency = time.monotonic() - t0
        snippets = [render_row(r["slot_id"], r["thread_id"], r["date"], r["author"], r["content"]) for r in rows]
        acct = context_accounting(snippets, limit)
        reaching = [r["slot_id"] for r in rows[:acct["rows_reaching"]]]
        rec = {"qid": q.id, "category": q.category, "as_of": as_of_of(q), "recall": args.recall,
               "latency_s": round(latency, 4), "context": join_context(snippets),
               "rows": [{k: r[k] for k in ("record_id", "slot_id", "date")} for r in rows],
               "accounting": acct, "gold": list(q.evidence_artifact_ids),
               "evidence_recall_all": evidence_recall(q.evidence_artifact_ids, [r["slot_id"] for r in rows]),
               "evidence_recall_answerer": evidence_recall(q.evidence_artifact_ids, reaching)}
        if meta:
            pool_slots = [slots.get(i, "?") for i in meta.pop("pool_ids")]
            meta["evidence_recall_pool"] = evidence_recall(q.evidence_artifact_ids, pool_slots)
            rec["turn_context"] = meta
        return rec

    pending = [q for q in qs if q.id not in done]
    n = _run_pending(pending, work, sink, spend, args.parallel,
                     lambda r: (r.get("turn_context") or {}).get("gate_usd", 0.0), f"gate:{args.recall}")
    (args.out / f"retrieval_{args.recall}.meta.json").write_text(json.dumps({
        "recall": args.recall, "k": args.k, "tier": args.tier, "run_id": args.run_id,
        "profile": live_profile(), "turn_context": description,
        "orgmembench_commit": up.commit(), "answerer_context_chars": limit,
        "as_of_questions": sum(1 for q in qs if as_of_of(q)), "questions": len(qs)}, indent=2))
    print(f"retrieve[{args.recall}]: {n} new, {len(done) + n}/{len(qs)} total; spend ${spend.total:.4f}")
    return sink


def _questions_by_id(up: Upstream, tier: str) -> dict:
    return {q.id: q for q in up.questions.load_questions(tier)}


def phase_answer(args, up: Upstream, spend: Spend) -> Path:
    contexts = _load_jsonl(args.out / f"retrieval_{args.recall}.jsonl")
    qby = _questions_by_id(up, args.tier)
    sink = args.out / f"answers_{args.recall}_{args.answerer}.jsonl"
    done = _load_jsonl(sink)
    local = threading.local()

    def work(qid: str) -> dict:
        if not hasattr(local, "llm"):
            local.llm = OpenAIChat(up, args.answerer, seed=0, max_tokens=ANSWER_MAX_TOKENS)
        resp = up.answerer.basic_answer(qby[qid].text, contexts[qid]["context"], local.llm)
        return {"qid": qid, "answerer": args.answerer, "answer": resp.text.strip() or "No answer produced.",
                "input_tokens": resp.input_tokens, "output_tokens": resp.output_tokens,
                "usd": round(resp.cost_usd, 6), "latency_ms": round(resp.latency_ms, 1)}

    pending = [qid for qid in contexts if qid not in done]
    n = _run_pending(pending, work, sink, spend, args.parallel, lambda r: r["usd"],
                     f"answer:{args.recall}:{args.answerer}")
    print(f"answer[{args.recall}/{args.answerer}]: {n} new; spend ${spend.total:.4f}")
    return sink


def phase_judge(args, up: Upstream, spend: Spend) -> None:
    answers = _load_jsonl(args.out / f"answers_{args.recall}_{args.answerer}.jsonl")
    qby = _questions_by_id(up, args.tier)
    for seed in args.seeds:
        sink = args.out / f"judge_{args.recall}_{args.answerer}_s{seed}.jsonl"
        done = _load_jsonl(sink)
        local = threading.local()

        def work(qid: str, seed: int = seed, local: threading.local = local) -> dict:
            if not hasattr(local, "llm"):
                local.llm = OpenAIChat(up, JUDGE_MODEL, seed=seed, max_tokens=JUDGE_MAX_TOKENS, json_mode=True)
            qr = up.schemas.QueryResult(question_id=qid, system="mempp", answer_text=answers[qid]["answer"])
            jr = up.judge.judge_one(qby[qid], qr, local.llm)
            return {"qid": qid, "seed": seed, "score": jr.score, "subpoints": jr.subpoint_scores,
                    "semantic": jr.semantic_score, "exact_match": jr.exact_match, "faithful": jr.faithful,
                    "failure_mode": jr.failure_mode.value, "usd": round(jr.cost_usd, 6),
                    "reply_parsed": local.llm.last_parsed}

        pending = [qid for qid in answers if qid not in done]
        n = _run_pending(pending, work, sink, spend, args.parallel, lambda r: r["usd"],
                         f"judge:{args.recall}:{args.answerer}")
        print(f"judge[{args.recall}/{args.answerer}/seed {seed}]: {n} new; spend ${spend.total:.4f}")


# ── summary ─────────────────────────────────────────────────────────────────

def _mean(xs: Sequence[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def _pct_stats(xs: Sequence[float]) -> dict:
    if not xs:
        return {}
    s = sorted(xs)

    def p(q: float) -> float:
        k = (len(s) - 1) * q
        lo, hi = int(k), min(int(k) + 1, len(s) - 1)
        return s[lo] + (s[hi] - s[lo]) * (k - lo)

    return {"mean": round(sum(s) / len(s), 4), "p50": round(p(0.5), 4), "p95": round(p(0.95), 4),
            "max": round(s[-1], 4)}


def score_table(per_q: dict[str, float], cats: dict[str, str]) -> dict:
    """Overall (= mean over questions, i.e. category means weighted by count)
    and per-category means, on the 0-100 scale."""
    by: dict[str, list[float]] = defaultdict(list)
    for qid, s in per_q.items():
        by[cats[qid]].append(s)
    return {"overall": round(100 * _mean(list(per_q.values())), 2),
            **{c: round(100 * _mean(v), 2) for c, v in sorted(by.items())}}


def arm_scores(out: Path, recall: str, answerer: str, seeds: Sequence[int]) -> dict | None:
    """Per-seed tables, the seed-mean table, its std across seeds and the
    per-question seed-mean scores (None if any seed is incomplete)."""
    runs = [_load_jsonl(out / f"judge_{recall}_{answerer}_s{s}.jsonl") for s in seeds]
    if not runs or not runs[0]:
        return None
    qids = sorted(set.intersection(*(set(r) for r in runs)))
    if any(len(r) != len(qids) for r in runs):
        return None
    retrieval = _load_jsonl(out / f"retrieval_{recall}.jsonl")
    cats = {qid: retrieval[qid]["category"] for qid in qids}
    per_seed = [score_table({q: r[q]["score"] for q in qids}, cats) for r in runs]
    per_q = {q: sum(r[q]["score"] for r in runs) / len(runs) for q in qids}
    import statistics  # noqa: PLC0415

    overall = [t["overall"] for t in per_seed]
    return {"n": len(qids), "seeds": list(seeds), "table": score_table(per_q, cats),
            "overall_std_across_seeds": round(statistics.pstdev(overall), 2) if len(overall) > 1 else 0.0,
            "per_seed": per_seed, "per_question": per_q, "categories": cats,
            "judge_usd": round(sum(r[q]["usd"] for r in runs for q in qids), 6)}


def retrieval_summary(out: Path, recall: str, limit: int) -> dict | None:
    recs = _load_jsonl(out / f"retrieval_{recall}.jsonl")
    if not recs:
        return None
    acct = [r["accounting"] for r in recs.values()]
    lat = [r["latency_s"] for r in recs.values()]

    def ev(key: str, sel: Callable[[dict], bool] = lambda r: True) -> float | None:
        xs = [r[key] for r in recs.values() if sel(r) and r.get(key) is not None]
        return round(_mean(xs), 4) if xs else None

    s = {
        "n": len(recs),
        "rows_retrieved": _pct_stats([a["rows"] for a in acct]),
        "chars_retrieved": _pct_stats([a["chars"] for a in acct]),
        "chars_to_answerer": _pct_stats([a["chars_to_answerer"] for a in acct]),
        "rows_reaching_answerer": _pct_stats([a["rows_reaching"] for a in acct]),
        "rows_whole_to_answerer": _pct_stats([a["rows_whole"] for a in acct]),
        "clamp_cut_questions": sum(a["clamp_cut"] for a in acct),
        "clamp_limit_chars": limit,
        "retrieval_latency_s": _pct_stats(lat),
        "gold_evidence_recall_all_rows": ev("evidence_recall_all"),
        "gold_evidence_recall_rows_reaching_answerer": ev("evidence_recall_answerer"),
        "gold_evidence_recall_by_category": {
            c: {"all_rows": ev("evidence_recall_all", lambda r, c=c: r["category"] == c),
                "reaching_answerer": ev("evidence_recall_answerer", lambda r, c=c: r["category"] == c)}
            for c in sorted({r["category"] for r in recs.values()})},
    }
    tcs = [r["turn_context"] for r in recs.values() if r.get("turn_context")]
    if tcs:
        paths: dict[str, int] = defaultdict(int)
        for m in tcs:
            paths[m["path"] + (f":{m['failure']}" if m.get("failure") else "")] += 1
        usd = sum(m["gate_usd"] for m in tcs)
        s["turn_context"] = {
            "paths": dict(paths), "pool_size": _pct_stats([m["pool_size"] for m in tcs]),
            "injected": _pct_stats([m["n_injected"] for m in tcs]),
            "kept": _pct_stats([m["n_kept"] for m in tcs]), "maybe": _pct_stats([m["n_maybe"] for m in tcs]),
            "gate_usd_total": round(usd, 4), "gate_usd_per_question": round(usd / len(tcs), 5),
            "gate_input_tokens_mean": round(_mean([m["gate_input_tokens"] for m in tcs]), 1),
            "gate_output_tokens_mean": round(_mean([m["gate_output_tokens"] for m in tcs]), 1),
            "gate_unmetered_calls": sum(m["gate_unmetered_calls"] for m in tcs),
            "gate_latency_s": _pct_stats([m["gate_latency_s"] for m in tcs if m["gate_latency_s"] is not None]),
            "pipeline_latency_s": _pct_stats([m["latency_s"] for m in tcs]),
            "unknown_ids_total": sum(m["unknown_ids"] for m in tcs),
            "gold_evidence_recall_pool": round(_mean([m["evidence_recall_pool"] for m in tcs
                                                      if m.get("evidence_recall_pool") is not None]), 4),
        }
    return s


def phase_summarize(args, up: Upstream, spend: Spend) -> Path:
    limit = up.max_context_chars
    out: dict[str, Any] = {
        "protocol": {
            "benchmark": f"OrgMemBench helix/{args.tier}", "orgmembench_commit": up.commit(),
            "answer_prompt": "benchmark neutral answerer (orgmembench.answerer.basic_answer), unchanged",
            "answerer_context_clamp_chars": limit, "answerer_temperature": 0, "answerer_seed": 0,
            "judge": f"benchmark rubric judge prompt (orgmembench.judge.judge_one), model {JUDGE_MODEL}, "
                     "temperature 0, JSON mode, one run per seed",
            "judge_seeds": list(args.seeds), "k": args.k, "profile_env": PROFILE_ENV,
            "as_of": "upper bound on occurred_at for questions that carry an as-of date (Audit Replay)",
            "score_scale": "0-100; overall = mean over questions; category = mean over its questions",
            "bootstrap": f"paired over questions on seed-mean scores, {BOOTSTRAP_RESAMPLES} resamples, "
                         f"percentile 95% CI, seed {BOOTSTRAP_SEED}",
        },
        "arms": {}, "comparisons": {}, "spend_usd": {**spend.data, "total": round(spend.total, 4)},
    }
    for recall in ("default", "turn_context"):
        meta_path = args.out / f"retrieval_{recall}.meta.json"
        arm: dict[str, Any] = {"retrieval": retrieval_summary(args.out, recall, limit),
                               "config": json.loads(meta_path.read_text()) if meta_path.exists() else None,
                               "answerers": {}}
        for ans in ANSWERERS:
            sc = arm_scores(args.out, recall, ans, args.seeds)
            if sc:
                arm["answerers"][ans] = {k: v for k, v in sc.items() if k not in ("per_question", "categories")}
        if arm["retrieval"]:
            out["arms"][recall] = arm
    for ans in ANSWERERS:
        a = arm_scores(args.out, "default", ans, args.seeds)
        b = arm_scores(args.out, "turn_context", ans, args.seeds)
        if not (a and b):
            continue
        qids = sorted(set(a["per_question"]) & set(b["per_question"]))
        cats = a["categories"]
        comp = {"overall": paired_bootstrap([100 * a["per_question"][q] for q in qids],
                                            [100 * b["per_question"][q] for q in qids])}
        for c in sorted({cats[q] for q in qids}):
            sel = [q for q in qids if cats[q] == c]
            comp[c] = paired_bootstrap([100 * a["per_question"][q] for q in sel],
                                       [100 * b["per_question"][q] for q in sel])
        out["comparisons"][f"turn_context_minus_default:{ans}"] = comp
    path = args.out / "orgmem_summary.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"wrote {path}")
    return path


# ── CLI ─────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("phase", choices=("ingest", "retrieve", "answer", "judge", "summarize"))
    p.add_argument("--orgmembench-dir", type=Path, required=True, help="OrgMemBench checkout (code + datasets)")
    p.add_argument("--out", type=Path, required=True, help="output directory")
    p.add_argument("--tier", default="medium")
    p.add_argument("--run-id", default=None, help="UUID naming this run's memory scope (ingest/retrieve)")
    p.add_argument("--recall", choices=("default", "turn_context"), default="default")
    p.add_argument("--k", type=int, default=DEFAULT_K)
    p.add_argument("--answerer", choices=ANSWERERS, default="gpt-4o-mini")
    p.add_argument("--seeds", type=lambda s: tuple(int(x) for x in s.split(",")), default=DEFAULT_SEEDS)
    p.add_argument("--limit", type=int, default=None, help="first N questions only (smoke runs)")
    p.add_argument("--parallel", type=int, default=4)
    p.add_argument("--max-usd", type=float, default=40.0, help="cap on the summed spend of all phases")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase in ("ingest", "retrieve"):
        if not args.run_id:
            raise SystemExit("--run-id is required for ingest/retrieve")
        apply_profile()
    up = Upstream(args.orgmembench_dir)
    spend = Spend(args.out, args.max_usd)
    if args.phase == "ingest":
        print(json.dumps(ingest(up, Scope(args.run_id, args.tier), args.tier)))
    elif args.phase == "retrieve":
        phase_retrieve(args, up, spend)
    elif args.phase == "answer":
        phase_answer(args, up, spend)
    elif args.phase == "judge":
        phase_judge(args, up, spend)
    else:
        phase_summarize(args, up, spend)
    return 0


if __name__ == "__main__":
    sys.exit(main())
