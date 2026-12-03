"""``LlmListwiseGate``: the listwise LLM gate behind the ``Gate`` port.

One call to ``model`` reads the whole pool (``_gate_prompt``) and lists the
memories it keeps plus a short ``maybe`` list. The call gets ``timeout_seconds``,
measured when its worker thread starts and never past ``total_cap_seconds``.
There is no model fallback: on a timeout, an error or a reply that fails the
schema the gate raises ``GateFailed`` with the call's usage, and the facade
injects the bounded no-LLM pool. While the breaker is open
(``PROVIDER_FAILURES`` calls in a row that got no reply) the gate fails at once
instead of waiting out another timeout.

The prompt build and the call run on ``GATE_POOL``, a dedicated thread pool,
never the loop's default executor (which also resolves DNS): a call holds its
worker for up to ``timeout_seconds``. Past ``GATE_WORKERS`` a call queues and
the wait counts against the deadline.

Prompt ids the reply invents are passed on as verdicts under a prefixed id
that is in no pool, so the facade drops and counts them
(``TurnContext.unknown_ids``). Nothing here caps a memory's length: the
injected rows are the full text.
"""
from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ._config import TurnContextConfig
from ._gate_prompt import PROMPT_INPUTS, SCHEMA, SYSTEM, build_prompt
from ._ports import Clock, SystemClock
from ._render import RENDER
from ._types import (
    Candidate,
    Failure,
    GateFailed,
    GateReply,
    KeptAs,
    Label,
    Turn,
    Usage,
    Verdict,
    Window,
)

logger = logging.getLogger(__name__)

#: Room for a kept row (id, label, score, a 300-char excerpt) for every memory
#: of a 48+ pool, plus medium-effort thinking.
MAX_TOKENS = 32_000
#: Kept back from ``total_cap_seconds`` so the gate answers before the facade's backstop.
ANSWER_MARGIN_SECONDS = 1.0
#: Worker threads for the gate's prompt build and model call.
GATE_WORKERS = 32
GATE_POOL = ThreadPoolExecutor(max_workers=GATE_WORKERS, thread_name_prefix="turn-context-gate")
#: Calls in a row without a reply that open the breaker, and how long it stays open.
PROVIDER_FAILURES = 3
PROVIDER_OPEN_SECONDS = 30.0


async def _offload(fn: Callable[..., Any], *args: Any) -> Any:
    return await asyncio.get_running_loop().run_in_executor(GATE_POOL, fn, *args)


class Breaker:
    """A per-process circuit breaker (thread-safe)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._failures = 0
        self._open_until = 0.0
        self._open_seconds = 0.0

    def is_open(self) -> bool:
        with self._lock:
            return time.monotonic() < self._open_until

    def allow(self) -> bool:
        """False while open. The first caller after the window is the one probe:
        the window restarts for everyone else until its answer or failure lands."""
        with self._lock:
            now = time.monotonic()
            if now < self._open_until:
                return False
            if self._open_until:
                self._open_until = now + self._open_seconds
            return True

    def record(self, ok: bool, *, failures: int, open_seconds: float) -> None:
        """An answer (``ok``) closes the breaker; a failure counts toward opening it."""
        with self._lock:
            if ok:
                self._failures = 0
                self._open_until = 0.0
                return
            self._failures += 1
            if failures > 0 and self._failures >= failures:
                self._open_seconds = open_seconds
                self._open_until = time.monotonic() + open_seconds

    def reset(self) -> None:
        with self._lock:
            self._failures = 0
            self._open_until = 0.0


_breakers: dict[str, Breaker] = {}
_breakers_lock = threading.Lock()


def gate_breaker(model: str) -> Breaker:
    """One breaker per gate model, shared by every gate in the process."""
    with _breakers_lock:
        return _breakers.setdefault(f"turn_context_gate:{model}", Breaker())


def reset_gate_breakers() -> None:
    """Close every gate breaker (tests; a fresh process starts closed)."""
    with _breakers_lock:
        for b in _breakers.values():
            b.reset()


@dataclass(frozen=True)
class Call:
    """One model call's outcome: the reply text (None when it failed, timed
    out or did not end its turn), what it billed (None: nothing metered),
    whether the provider replied at all (a reply cut at ``max_tokens`` did),
    whether it ran out its timeout, and ``unmetered``: it was sent but its cost
    is unknown."""

    text: str | None
    usage: Usage | None
    replied: bool
    timed_out: bool = False
    unmetered: bool = False


class Transport(Protocol):
    def __call__(self, *, model: str, effort: str, system: str, prompt: str,
                 schema: Mapping[str, object], max_tokens: int, timeout_seconds: float) -> Call: ...


def messages_api(*, model: str, effort: str, system: str, prompt: str, schema: Mapping[str, object],
                 max_tokens: int, timeout_seconds: float) -> Call:
    """One structured Messages call through ``memory.llm.json_schema_call``.
    Blocking: run it in a thread."""
    from memory import llm

    r = llm.json_schema_call(prompt, system_prompt=system, schema=dict(schema), model=model, effort=effort,
                             max_tokens=max_tokens, timeout_seconds=timeout_seconds)
    usage = None
    unpriced = False
    if r["input_tokens"] is not None:
        usd = llm.price_usd(model, r["input_tokens"], r["output_tokens"] or 0)
        if usd is None:
            # Billed, but at a price not listed here: count it as unmetered, never as $0.
            unpriced = True
        else:
            usage = Usage(model=model, input_tokens=r["input_tokens"], output_tokens=r["output_tokens"] or 0,
                          usd=usd)
    # A call that was sent and timed out without usage has an unknown cost.
    return Call(r["text"], usage, replied=r["replied"], timed_out=r["timed_out"],
                unmetered=unpriced or (r["timed_out"] and usage is None))


class _Kept(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str
    label: KeptAs
    score: float = Field(allow_inf_nan=False)
    excerpt: str


class _Reply(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    kept: list[_Kept]
    maybe: list[str]


#: Marks a reply id the prompt never used, so it can never equal a pool memory id.
UNKNOWN_ID_PREFIX = "unknown:"


def parse_reply(text: str, ids: Mapping[str, str]) -> tuple[Verdict, ...] | None:
    """Kept rows (``keep``, with the score) then ``maybe`` rows (no score),
    by memory id; None when the reply is not the schema's JSON. An id the
    prompt did not use becomes ``UNKNOWN_ID_PREFIX`` + that id, which is in
    no pool, so the facade drops and counts it."""
    try:
        reply = _Reply.model_validate(json.loads(text))
    except (ValueError, ValidationError):
        return None

    def memory(reply_id: str) -> str:
        return ids.get(reply_id, UNKNOWN_ID_PREFIX + reply_id)

    kept = (Verdict(memory(k.id), Label.keep, k.score, kept_as=k.label) for k in reply.kept)
    maybe = (Verdict(memory(m), Label.maybe, None) for m in reply.maybe)
    return (*kept, *maybe)


def _failure(call: Call) -> Failure:
    """Why ``call`` gave no verdicts."""
    if call.text is not None:
        return Failure.schema
    if call.replied:
        return Failure.truncated
    return Failure.timeout if call.timed_out else Failure.error


class LlmListwiseGate:
    """The ``Gate`` for ``config.gate`` (``LlmListwiseGateConfig``), answering
    inside ``config.total_cap_seconds``. ``transport`` and ``clock`` are seams
    for tests."""

    def __init__(self, config: TurnContextConfig, *, transport: Transport = messages_api,
                 clock: Clock | None = None):
        g = config.gate
        self._gate = g
        self._cap = config.total_cap_seconds
        self._transport = transport
        self._clock = clock or SystemClock()
        self._inputs = MappingProxyType({
            "kind": g.kind, "model": g.model, "effort": g.effort,
            **PROMPT_INPUTS, "max_tokens": MAX_TOKENS, "render": RENDER})

    def version_inputs(self) -> Mapping[str, object]:
        return self._inputs

    async def _ask(self, prompt: str, deadline: float) -> Call | None:
        """The call, its timeout measured from when its thread starts (it may
        wait for one) and never past ``deadline``; None when no time is left,
        or when no thread freed up before ``deadline`` plus half the answer
        margin. A call that was sent but had not returned by then reads as
        timed out, of unknown cost."""
        sent = False

        def call() -> Call | None:
            nonlocal sent
            left = min(self._gate.timeout_seconds, deadline - self._clock.monotonic())
            if left <= 0:
                return None
            sent = True
            return self._transport(model=self._gate.model, effort=self._gate.effort, system=SYSTEM, prompt=prompt,
                                   schema=SCHEMA, max_tokens=MAX_TOKENS, timeout_seconds=left)
        if deadline <= self._clock.monotonic():
            return None
        wait = deadline - self._clock.monotonic() + ANSWER_MARGIN_SECONDS / 2
        try:
            return await asyncio.wait_for(_offload(call), wait)
        except TimeoutError:
            logger.warning("turn_context gate: %s did not return by the deadline", self._gate.model)
            return Call(None, None, replied=False, timed_out=True, unmetered=True) if sent else None

    def _verdicts(self, call: Call, ids: Mapping[str, str]) -> tuple[Verdict, ...] | None:
        if call.text is None:
            return None
        verdicts = parse_reply(call.text, ids)
        if verdicts is None:
            logger.warning("turn_context gate: %s reply failed the schema", self._gate.model)
        return verdicts

    async def judge(self, turn: Turn, window: Window, pool: Sequence[Candidate]) -> GateReply:
        model = self._gate.model
        breaker = gate_breaker(model)
        if breaker.is_open():  # fail before building a prompt nobody will read
            raise GateFailed(f"turn_context gate: {model} breaker open", reason=Failure.breaker_open)
        deadline = self._clock.monotonic() + self._cap - ANSWER_MARGIN_SECONDS
        try:
            prompt, ids = await asyncio.wait_for(_offload(build_prompt, turn, window, pool),
                                                 deadline - self._clock.monotonic())
        except TimeoutError:
            raise GateFailed("turn_context gate: no worker thread for the prompt before the deadline",
                             reason=Failure.no_time) from None
        if not breaker.allow():
            raise GateFailed(f"turn_context gate: {model} breaker open", reason=Failure.breaker_open)
        call = await self._ask(prompt, deadline)
        if call is None:
            raise GateFailed(f"turn_context gate: no time left for {model}", reason=Failure.no_time)
        usage = (call.usage,) if call.usage else ()
        # A reply off the schema or cut at max_tokens still came back: the provider answered.
        breaker.record(call.replied, failures=PROVIDER_FAILURES, open_seconds=PROVIDER_OPEN_SECONDS)
        if (verdicts := self._verdicts(call, ids)) is None:
            raise GateFailed(f"turn_context gate: {model} gave no answer", usage,
                             reason=_failure(call), unmetered=int(call.unmetered))
        return GateReply(verdicts, usage, unmetered=int(call.unmetered))
