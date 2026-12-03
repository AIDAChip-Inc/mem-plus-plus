"""The gate on an OpenAI model: ``memory.llm.json_schema_call`` routes a
``gpt-`` / ``openai:`` id to Chat Completions (strict json_schema), books its
tokens at the listed price, and leaves the Anthropic path alone. A fake
``openai`` module stands in for the SDK: no network."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace as NS

import pytest

from memory import llm
from memory.turn_context import _llm_gate
from memory.turn_context._gate_prompt import SCHEMA
from memory.turn_context._llm_gate import MAX_TOKENS, Call
from memory.turn_context._types import Failure


class _FakeCompletions:
    def __init__(self, outcome):
        self.outcome, self.sent = outcome, []

    def create(self, **kwargs):
        self.sent.append(kwargs)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


@pytest.fixture
def openai_sdk(monkeypatch):
    """A stand-in ``openai`` module whose client answers with ``outcome``;
    ``anthropic`` is made unusable so a wrong route fails loudly."""
    holder = {}

    class OpenAI:
        def __init__(self, **kwargs):
            holder["client_kwargs"] = kwargs
            self.chat = NS(completions=holder["completions"])

    class _NoAnthropic:
        def __init__(self, **kwargs):
            raise AssertionError("an OpenAI model reached the Anthropic client")

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=OpenAI))
    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(Anthropic=_NoAnthropic))

    def answer(outcome):
        holder["completions"] = _FakeCompletions(outcome)
        return holder
    return answer


def _completion(content, finish="stop", prompt_tokens=7000, completion_tokens=300, refusal=None):
    return NS(choices=[NS(finish_reason=finish, message=NS(content=content, refusal=refusal))],
              usage=NS(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens))


def _api_call(model="gpt-4.1-mini", effort="medium"):
    return _llm_gate.messages_api(model=model, effort=effort, system="sys", prompt="p", schema=SCHEMA,
                                  max_tokens=MAX_TOKENS, timeout_seconds=15.0)


@pytest.mark.parametrize("model, routed", [
    ("gpt-4.1-mini", True), ("GPT-4o-mini", True), ("openai:gpt-4.1-mini", True), ("gpt-5", True),
    ("claude-opus-5-5", False), ("opus", False), ("haiku", False), (None, False), ("", False),
])
def test_which_models_go_to_openai(model, routed):
    assert llm.is_openai_model(model) is routed


def test_gpt_prices_are_listed():
    assert llm.price_usd("gpt-4.1-mini", 1_000_000, 1_000_000) == pytest.approx(0.40 + 1.60)
    assert llm.price_usd("gpt-4o-mini", 1_000_000, 1_000_000) == pytest.approx(0.15 + 0.60)
    assert llm.price_usd("openai:gpt-4.1-mini", 1_000_000, 0) == pytest.approx(0.40)


def test_the_anthropic_prices_are_unchanged():
    assert llm.price_usd("claude-opus-5-5", 1_000_000, 1_000_000) == pytest.approx(24.0)
    assert llm.price_usd("haiku", 1_000_000, 1_000_000) == pytest.approx(6.0)


def test_a_gpt_gate_sends_the_strict_schema_and_prices_the_reply(openai_sdk):
    h = openai_sdk(_completion('{"kept": [], "maybe": []}'))
    call = _api_call()
    assert call.text == '{"kept": [], "maybe": []}' and call.replied is True and call.unmetered is False
    assert (call.usage.model, call.usage.input_tokens, call.usage.output_tokens) == ("gpt-4.1-mini", 7000, 300)
    assert call.usage.usd == pytest.approx((7000 * 0.40 + 300 * 1.60) / 1e6)
    [req] = h["completions"].sent
    assert req["model"] == "gpt-4.1-mini" and req["timeout"] == 15.0
    assert req["response_format"] == {"type": "json_schema",
                                      "json_schema": {"name": "reply", "schema": SCHEMA, "strict": True}}
    assert req["messages"] == [{"role": "system", "content": "sys"}, {"role": "user", "content": "p"}]
    assert req["max_completion_tokens"] == MAX_TOKENS
    assert "reasoning_effort" not in req, "gpt-4.1-mini has no reasoning effort"
    assert h["client_kwargs"] == {"max_retries": 0}


def test_the_openai_prefix_is_dropped_and_the_output_cap_clamped(openai_sdk):
    h = openai_sdk(_completion('{"kept": [], "maybe": []}'))
    call = _api_call(model="openai:gpt-4o-mini")
    [req] = h["completions"].sent
    assert req["model"] == "gpt-4o-mini" and req["max_completion_tokens"] == 16_384
    assert call.usage.usd == pytest.approx((7000 * 0.15 + 300 * 0.60) / 1e6)


@pytest.mark.parametrize("effort, sent", [("low", "low"), ("medium", "medium"), ("high", "high"),
                                          ("xhigh", "high"), ("max", "high")])
def test_a_reasoning_model_gets_the_mapped_effort(openai_sdk, effort, sent):
    h = openai_sdk(_completion('{"kept": [], "maybe": []}'))
    _api_call(model="gpt-5", effort=effort)
    assert h["completions"].sent[0]["reasoning_effort"] == sent


def test_the_schema_is_openai_strict_compatible():
    """Strict mode needs every object closed and every property required."""
    def walk(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                assert node.get("additionalProperties") is False
                assert set(node["required"]) == set(node["properties"])
            for v in node.values():
                walk(v)
    walk(SCHEMA)


def test_a_reply_cut_at_the_limit_is_no_answer_but_billed(openai_sdk):
    openai_sdk(_completion('{"kept": [', finish="length", completion_tokens=32_000))
    call = _api_call()
    assert call.text is None and call.replied is True and call.usage.output_tokens == 32_000
    assert _llm_gate._failure(call) is Failure.truncated


def test_a_refusal_is_no_answer_but_billed(openai_sdk):
    openai_sdk(_completion(None, refusal="I can't help with that."))
    call = _api_call()
    assert call.text is None and call.replied is True and call.usage.usd > 0


def test_a_timed_out_openai_call_is_unmetered(openai_sdk):
    class APITimeoutError(Exception):
        pass

    openai_sdk(APITimeoutError("cut"))
    call = _api_call()
    assert call == Call(None, None, replied=False, timed_out=True, unmetered=True)
    assert _llm_gate._failure(call) is Failure.timeout


def test_an_openai_error_is_an_error(openai_sdk):
    openai_sdk(RuntimeError("500"))
    assert _api_call() == Call(None, None, replied=False)


def test_without_the_openai_sdk_nothing_is_sent(monkeypatch):
    monkeypatch.setitem(sys.modules, "openai", None)
    assert _api_call() == Call(None, None, replied=False)


def test_an_unpriced_gpt_model_is_unmetered_never_zero_usd(openai_sdk):
    openai_sdk(_completion('{"kept": [], "maybe": []}'))
    call = _api_call(model="gpt-9-unlisted")
    assert call.usage is None and call.unmetered is True


def test_a_claude_gate_never_touches_openai(monkeypatch):
    def _no_openai(**kwargs):
        raise AssertionError("a Claude model reached the OpenAI client")

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=_no_openai))
    msg = NS(stop_reason="end_turn", content=[NS(type="text", text="{}")],
             usage=NS(input_tokens=10, cache_read_input_tokens=0, cache_creation_input_tokens=0, output_tokens=1))
    sent = []

    class Anthropic:
        def __init__(self, **kwargs):
            self.messages = NS(create=lambda **kw: sent.append(kw) or msg)

    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(Anthropic=Anthropic))
    r = llm.json_schema_call("p", system_prompt="s", schema=SCHEMA, model="claude-opus-5-5", effort="medium")
    assert r["text"] == "{}" and sent[0]["model"] == "claude-opus-5-5"
