"""``LlmListwiseGate``: the prompt snapshot, reply parsing, the failure path,
the breaker, the deadline and ``version_inputs``. No model is called: a fake
transport stands in for the Messages API."""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from memory.turn_context import LlmListwiseGateConfig, TurnContextConfig
from memory.turn_context._llm_gate import PROVIDER_FAILURES
from memory.turn_context import (
    Failure,
    GateFailed,
    Label,
    LlmListwiseGate,
    Usage,
    Verdict,
    Window,
    _llm_gate,
    pipeline_version,
    select_turn_context,
)
from memory.turn_context import (
    Path as TurnPath,
)
from memory.turn_context._gate_prompt import PROMPT_INPUTS, SCHEMA, SYSTEM, build_prompt
from memory.turn_context._llm_gate import ANSWER_MARGIN_SECONDS, MAX_TOKENS, Call, parse_reply
from tests.turn_context._scaling import HANG_BOUND_S, HANG_S
from tests.turn_context.fakes import FakeLane, cand, ports, turn

SNAPSHOT = Path(__file__).parent / "gate_prompt.snapshot.txt"
OPUS = "claude-opus-5-5"
WINDOW = Window(conversation="USER: tune the cache\n\nAGENT: timeout is 450 ms", search_query="q")
POOL = (cand("m-a", "Cache timeout decided at 450 ms."), cand("m-b", "Logging setup notes."),
        cand("m-c", "Retry policy values."))


def usage(model: str) -> Usage:
    return Usage(model=model, input_tokens=100, output_tokens=10, usd=0.01)


def reply(kept=(), maybe=()) -> str:
    """``kept``: ``(id, score)`` (classed ``needed``) or ``(id, score, label)``."""
    rows = [{"id": k[0], "label": k[2] if len(k) > 2 else "needed", "score": k[1], "excerpt": "x"} for k in kept]
    return json.dumps({"kept": rows, "maybe": list(maybe)})


@dataclass
class Clock:
    now: float = 0.0

    def monotonic(self) -> float:
        return self.now


@dataclass
class FakeTransport:
    """Answers per model from ``replies`` (a list is consumed in order);
    ``spend`` seconds of ``clock`` pass on each call."""

    replies: dict[str, list[Call]]
    clock: Clock = field(default_factory=Clock)
    spend: dict[str, float] = field(default_factory=dict)
    calls: list[dict] = field(default_factory=list)

    def __call__(self, **kwargs) -> Call:
        self.calls.append(kwargs)
        self.clock.now += self.spend.get(kwargs["model"], 0.0)
        return self.replies[kwargs["model"]].pop(0)


def gate(transport: FakeTransport, **config) -> LlmListwiseGate:
    return LlmListwiseGate(TurnContextConfig(**config), transport=transport, clock=transport.clock)


async def judged(g: LlmListwiseGate):
    """The reply, or None when the gate failed."""
    try:
        return await g.judge(turn(), WINDOW, POOL)
    except GateFailed:
        return None


def by_memory(ids: dict[str, str]) -> dict[str, str]:
    return {v: k for k, v in ids.items()}


#: The prompt id of each POOL memory for ``turn()``.
PID = by_memory(build_prompt(turn(), WINDOW, POOL)[1])


# --- prompt ---------------------------------------------------------------

def _snapshot_text() -> str:
    long = cand("m-long", "## Notes\n" + "We decided the cache timeout must be 450 ms after load tests failed. " * 60,
                summary="Cache timeout decision.")
    prompt, ids = build_prompt(turn(request="go ahead with both"), WINDOW, (*POOL, long))
    return (f"=== system ===\n{SYSTEM}\n=== schema ===\n{json.dumps(SCHEMA, indent=1)}\n"
            f"=== ids ===\n{json.dumps(ids, indent=1)}\n=== prompt ===\n{prompt}\n")


def test_prompt_snapshot():
    """Any change to the gate's text fails here: measured numbers hold only
    for this prompt, so a change needs a re-measurement first."""
    assert _snapshot_text() == SNAPSHOT.read_text()


def test_the_pool_shuffle_is_seeded_by_the_turn():
    first, again = build_prompt(turn(turn_id="t1"), WINDOW, POOL), build_prompt(turn(turn_id="t1"), WINDOW, POOL)
    assert first == again
    orders = {tuple(build_prompt(turn(turn_id=f"t{i}"), WINDOW, POOL)[1].values()) for i in range(20)}
    assert len(orders) > 1
    assert all(set(order) == {"m-a", "m-b", "m-c"} for order in orders)


def test_an_empty_conversation_reads_none():
    prompt, _ = build_prompt(turn(), Window(conversation="", search_query="q"), POOL)
    assert "<recent_conversation>\n(none)\n</recent_conversation>" in prompt
    assert prompt.endswith("There are 3 memories (M1..M3). List only the ones you keep.")


# --- parsing --------------------------------------------------------------

def test_kept_then_maybe_by_memory_id_and_invented_ids_kept_raw():
    ids = {"M1": "m-a", "M2": "m-b", "M3": "m-c"}
    verdicts = parse_reply(reply(kept=[("M2", 0.9), ("M9", 0.5, "related")], maybe=["M3", "M7"]), ids)
    assert verdicts == (Verdict("m-b", Label.keep, 0.9, "needed"), Verdict("unknown:M9", Label.keep, 0.5, "related"),
                        Verdict("m-c", Label.maybe, None), Verdict("unknown:M7", Label.maybe, None))


def test_an_unissued_id_never_lands_on_a_pool_memory():
    """A pool memory whose id looks like a prompt id still cannot be picked by
    a reply naming that raw id: only the prompt's own ids map to memories."""
    verdicts = parse_reply(reply(kept=[("M42", 0.9)]), {"M1": "M42"})
    assert [v.memory_id for v in verdicts] == ["unknown:M42"]


@pytest.mark.parametrize("text", [
    "not json",
    "[]",
    json.dumps({"kept": []}),  # maybe is required
    json.dumps({"kept": [], "maybe": [], "extra": 1}),
    json.dumps({"kept": [{"id": "M1", "label": "off_topic", "score": 0.1, "excerpt": ""}], "maybe": []}),
    json.dumps({"kept": [{"id": "M1", "label": "needed", "score": "0.9", "excerpt": ""}], "maybe": []}),
    json.dumps({"kept": [{"id": "M1", "label": "needed", "score": True, "excerpt": ""}], "maybe": []}),
    json.dumps({"kept": [{"id": "M1", "label": "needed", "score": 0.9}], "maybe": []}),
    json.dumps({"kept": [], "maybe": [1]}),
    '{"kept": [{"id": "M1", "label": "needed", "score": NaN, "excerpt": ""}], "maybe": []}',
])
def test_a_reply_off_the_schema_is_rejected(text):
    assert parse_reply(text, {"M1": "m-a"}) is None


def test_an_empty_kept_list_is_a_valid_answer():
    assert parse_reply(reply(), {"M1": "m-a"}) == ()


# --- judge ----------------------------------------------------------------

async def test_the_model_answers_with_one_call_over_the_whole_pool():
    t = FakeTransport({OPUS: [Call(reply(kept=[(PID["m-a"], 0.8)], maybe=[PID["m-c"]]), usage(OPUS), True)]})
    result = await gate(t).judge(turn(), WINDOW, POOL)
    assert result.verdicts == (Verdict("m-a", Label.keep, 0.8, "needed"), Verdict("m-c", Label.maybe, None))
    assert result.usage == (usage(OPUS),)
    [call] = t.calls
    assert call == {"model": OPUS, "effort": "medium", "system": SYSTEM, "prompt": build_prompt(turn(), WINDOW, POOL)[0],
                    "schema": SCHEMA, "max_tokens": MAX_TOKENS, "timeout_seconds": 29.0}


async def test_the_gate_never_runs_on_the_loops_default_executor():
    """A call holds its thread for up to the timeout; on the default executor a
    burst of them would stall ``getaddrinfo``."""
    class Refuses(concurrent.futures.ThreadPoolExecutor):
        def submit(self, *args, **kwargs):
            raise AssertionError("turn_context gate ran on the default executor")

    asyncio.get_running_loop().set_default_executor(Refuses())
    t = FakeTransport({OPUS: [Call(reply(kept=[(PID["m-a"], 0.8)]), usage(OPUS), True)]})
    result = await gate(t).judge(turn(), WINDOW, POOL)
    assert result.verdicts == (Verdict("m-a", Label.keep, 0.8, "needed"),)


@pytest.mark.parametrize("failed", [
    Call(None, usage(OPUS), False),           # timed out or failed after billing
    Call(None, None, False),                  # failed before sending
    Call("{broken", usage(OPUS), True),      # a parse failure is a gate error
])
async def test_a_failed_call_raises_gate_failed_with_its_usage_and_no_second_call(failed):
    t = FakeTransport({OPUS: [failed]}, spend={OPUS: 29.0})
    with pytest.raises(GateFailed) as raised:
        await gate(t).judge(turn(), WINDOW, POOL)
    assert raised.value.usage == ((failed.usage,) if failed.usage else ())
    assert len(t.calls) == 1


@pytest.mark.parametrize(("failed", "reason"), [
    (Call(None, usage(OPUS), False, timed_out=True), Failure.timeout),
    (Call(None, None, False, unmetered=True), Failure.error),
    (Call("{broken", usage(OPUS), True), Failure.schema),
    (Call(None, usage(OPUS), True), Failure.truncated),
])
async def test_a_failed_call_names_its_reason_and_unmetered_calls(failed, reason):
    """Every failure names its own reason, so a timeout is told from a schema
    miss, and a call of unknown cost never reads $0."""
    with pytest.raises(GateFailed) as raised:
        await gate(FakeTransport({OPUS: [failed]})).judge(turn(), WINDOW, POOL)
    assert raised.value.reason is reason
    assert raised.value.unmetered == int(failed.unmetered)


async def test_no_call_once_the_prompt_build_spent_the_whole_cap(monkeypatch):
    t = FakeTransport({OPUS: [Call(reply(), usage(OPUS), True)]})

    def slow_build(*args):
        t.clock.now += 30.0
        return build_prompt(*args)

    monkeypatch.setattr(_llm_gate, "build_prompt", slow_build)
    with pytest.raises(GateFailed) as raised:
        await gate(t).judge(turn(), WINDOW, POOL)
    assert t.calls == [] and raised.value.usage == ()
    assert raised.value.reason is Failure.no_time


async def test_a_short_cap_shortens_the_timeout():
    t = FakeTransport({OPUS: [Call(reply(), usage(OPUS), True)]})
    await gate(t, total_cap_seconds=15.5, gate={"timeout_seconds": 15.0}).judge(turn(), WINDOW, POOL)
    assert t.calls[0]["timeout_seconds"] == pytest.approx(15.5 - ANSWER_MARGIN_SECONDS)


async def test_the_breaker_opens_after_repeated_failures_and_then_fails_at_once():
    t = FakeTransport({OPUS: [Call(None, usage(OPUS), False) for _ in range(PROVIDER_FAILURES)]})
    g = gate(t)
    for _ in range(PROVIDER_FAILURES):
        assert await judged(g) is None
    t.calls.clear()
    with pytest.raises(GateFailed, match="breaker open") as raised:
        await g.judge(turn(), WINDOW, POOL)
    assert t.calls == [] and raised.value.reason is Failure.breaker_open


async def test_replies_off_the_schema_fail_the_gate_but_never_open_the_breaker():
    rounds = PROVIDER_FAILURES + 1
    t = FakeTransport({OPUS: [Call("{broken", usage(OPUS), True)] * rounds})
    g = gate(t)
    for _ in range(rounds):
        assert await judged(g) is None
    assert len(t.calls) == rounds


async def test_replies_cut_at_max_tokens_never_open_the_breaker():
    rounds = PROVIDER_FAILURES + 1
    t = FakeTransport({OPUS: [Call(None, usage(OPUS), True)] * rounds})
    g = gate(t)
    for _ in range(rounds):
        assert await judged(g) is None
    assert len(t.calls) == rounds


async def test_a_call_that_waited_for_its_thread_still_ends_by_the_deadline(monkeypatch):
    t = FakeTransport({OPUS: [Call(reply(), None, True)]})

    def slow_build(*args):
        t.clock.now += 20.0  # e.g. queued behind other turns' calls
        return build_prompt(*args)

    monkeypatch.setattr(_llm_gate, "build_prompt", slow_build)
    await gate(t).judge(turn(), WINDOW, POOL)
    assert t.calls[0]["timeout_seconds"] == pytest.approx(30.0 - ANSWER_MARGIN_SECONDS - 20.0)


async def test_a_call_that_never_returns_ends_the_gate_by_the_deadline():
    """A call stuck in (or queued for) its worker thread: the gate gives up at
    the deadline and reports GateFailed instead of waiting on the thread."""
    import threading
    import time

    release = threading.Event()

    def stuck(**kwargs):
        release.wait(HANG_S)
        return Call(reply(), None, True)

    g = LlmListwiseGate(TurnContextConfig(gate=LlmListwiseGateConfig(timeout_seconds=0.2), total_cap_seconds=1.3),
                        transport=stuck)
    started = time.monotonic()
    try:
        with pytest.raises(GateFailed) as raised:
            await g.judge(turn(), WINDOW, POOL)
    finally:
        release.set()
    assert time.monotonic() - started < HANG_BOUND_S
    # The call went out, so it is a timeout of unknown cost, never "no time" at $0.
    assert (raised.value.reason, raised.value.unmetered) == (Failure.timeout, 1)


async def test_a_stalled_prompt_build_ends_the_gate_by_the_deadline(monkeypatch):
    """No worker thread frees up for ``build_prompt`` (a saturated executor):
    the gate fails on time without calling a model."""
    import threading
    import time

    release = threading.Event()

    def stalled(*args):
        release.wait(HANG_S)
        return build_prompt(*args)

    monkeypatch.setattr(_llm_gate, "build_prompt", stalled)
    t = FakeTransport({})
    g = LlmListwiseGate(TurnContextConfig(gate=LlmListwiseGateConfig(timeout_seconds=0.2), total_cap_seconds=1.3),
                        transport=t)
    started = time.monotonic()
    try:
        with pytest.raises(GateFailed) as failed:
            await g.judge(turn(), WINDOW, POOL)
    finally:
        release.set()
    assert time.monotonic() - started < HANG_BOUND_S
    assert t.calls == [] and failed.value.usage == ()


async def test_an_answer_resets_the_failure_count():
    t = FakeTransport({OPUS: ([Call(None, None, False)] * (PROVIDER_FAILURES - 1) + [Call(reply(), None, True)]) * 2})
    g = gate(t)
    for _ in range(2 * PROVIDER_FAILURES):
        await judged(g)
    assert len(t.calls) == 2 * PROVIDER_FAILURES


async def test_through_the_facade_invented_ids_are_dropped_and_counted():
    rows = [cand("m-a"), cand("m-b")]
    t0 = turn()
    ids = build_prompt(t0, Window(conversation="", search_query=""), rows)[1]
    by_mid = by_memory(ids)
    t = FakeTransport({OPUS: [Call(reply(kept=[(by_mid["m-b"], 0.7), ("M42", 0.9)]), usage(OPUS), True)]})
    p = ports(recall=FakeLane(rows), gate=gate(t))
    result = await select_turn_context(t0, p, TurnContextConfig())
    assert result.path is TurnPath.gate
    assert [c.memory_id for c in result.injected] == ["m-b"]
    assert result.unknown_ids == 1 and result.usage == (usage(OPUS),)


# --- the Messages API transport -------------------------------------------
# ``messages_api`` over ``memory.llm.json_schema_call``, and that call over a
# fake ``anthropic`` module: no network.

class _FakeMessages:
    def __init__(self, outcome):
        self.outcome, self.sent = outcome, []

    def create(self, **kwargs):
        self.sent.append(kwargs)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


@pytest.fixture
def anthropic_sdk(monkeypatch):
    """A stand-in ``anthropic`` module whose client answers with ``outcome``."""
    import sys
    import types

    holder = {}

    class Anthropic:
        def __init__(self, **kwargs):
            self.messages = holder["messages"]

    module = types.SimpleNamespace(Anthropic=Anthropic)
    monkeypatch.setitem(sys.modules, "anthropic", module)

    def answer(outcome):
        holder["messages"] = _FakeMessages(outcome)
        return holder["messages"]
    return answer


def _message(text, stop_reason="end_turn", input_tokens=900, cache_read=100, output_tokens=40):
    from types import SimpleNamespace as NS
    return NS(stop_reason=stop_reason, content=[NS(type="text", text=text)],
              usage=NS(input_tokens=input_tokens, cache_read_input_tokens=cache_read,
                       cache_creation_input_tokens=0, output_tokens=output_tokens))


def _api_call(model=OPUS):
    return _llm_gate.messages_api(model=model, effort="medium", system="sys", prompt="p", schema=SCHEMA,
                                  max_tokens=MAX_TOKENS, timeout_seconds=15.0)


def test_messages_api_sends_effort_and_the_schema_and_prices_the_reply(anthropic_sdk):
    sent = anthropic_sdk(_message('{"kept": [], "maybe": []}'))
    call = _api_call()
    assert call.text == '{"kept": [], "maybe": []}' and call.replied is True
    assert (call.usage.input_tokens, call.usage.output_tokens) == (1000, 40)
    assert call.usage.usd == pytest.approx(1000 * 4e-6 + 40 * 20e-6)
    [req] = sent.sent
    assert req["extra_body"] == {"output_config": {"effort": "medium",
                                                   "format": {"type": "json_schema", "schema": SCHEMA}}}
    assert req["system"] == "sys" and req["max_tokens"] == MAX_TOKENS and req["timeout"] == 15.0
    assert req["model"] == OPUS and req["messages"] == [{"role": "user", "content": "p"}]


def test_messages_api_a_reply_cut_by_max_tokens_is_no_answer_but_billed(anthropic_sdk):
    anthropic_sdk(_message('{"kept": [', "max_tokens", output_tokens=MAX_TOKENS))
    call = _api_call()
    assert call.text is None and call.replied is True
    assert call.usage.output_tokens == MAX_TOKENS and call.usage.usd > 0


def test_messages_api_a_timed_out_call_is_unmetered(anthropic_sdk):
    class APITimeoutError(Exception):
        pass

    anthropic_sdk(APITimeoutError("cut"))
    call = _api_call()
    assert call == Call(None, None, replied=False, timed_out=True, unmetered=True)
    assert _llm_gate._failure(call) is Failure.timeout


def test_messages_api_a_provider_error_is_an_error(anthropic_sdk):
    anthropic_sdk(RuntimeError("500"))
    call = _api_call()
    assert call == Call(None, None, replied=False)
    assert _llm_gate._failure(call) is Failure.error


def test_messages_api_without_the_sdk_bills_nothing(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "anthropic", None)
    assert _api_call() == Call(None, None, replied=False)


def test_an_unpriced_model_is_unmetered_never_zero_usd(anthropic_sdk):
    anthropic_sdk(_message('{"kept": [], "maybe": []}'))
    call = _api_call(model="some-other-model")
    assert call.usage is None and call.unmetered is True


# --- version_inputs -------------------------------------------------------

def _version(**gate_config) -> str:
    config = TurnContextConfig(gate=LlmListwiseGateConfig(**gate_config))
    return pipeline_version(config, LlmListwiseGate(config).version_inputs())


@pytest.mark.parametrize("change", [{"model": "claude-opus-5"}, {"effort": "high"}])
def test_version_changes_with_the_model_and_effort(change):
    assert _version(**change) != _version()


def test_version_ignores_the_timeouts():
    assert _version(timeout_seconds=20.0) == _version()
    a = TurnContextConfig(total_cap_seconds=40.0)
    assert pipeline_version(a, LlmListwiseGate(a).version_inputs()) == _version()


def _changed(value):
    return {dict: lambda v: {**v, "x": 1}, str: lambda v: v + " ", int: lambda v: v + 1,
            list: lambda v: [*v, "x"]}[type(value)](value)


@pytest.mark.parametrize("key", list(PROMPT_INPUTS))
def test_version_changes_with_every_prompt_input(monkeypatch, key):
    before = _version()
    monkeypatch.setitem(PROMPT_INPUTS, key, _changed(PROMPT_INPUTS[key]))
    assert _version() != before


@pytest.mark.parametrize("name", ["RENDER", "MAX_TOKENS"])
def test_version_changes_with_the_render_and_the_token_budget(monkeypatch, name):
    before = _version()
    monkeypatch.setattr(_llm_gate, name, _changed(getattr(_llm_gate, name)))
    assert _version() != before
