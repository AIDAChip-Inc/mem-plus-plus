"""Pluggable one-shot LLM caller for extraction — degrades cleanly if absent.

Production routes extraction through the Claude Agent SDK (``app.services.llm``).
This replica uses the official Anthropic Python SDK directly, resolving
credentials from the environment (``ANTHROPIC_API_KEY``, ``ANTHROPIC_AUTH_TOKEN``,
or an ``ant auth login`` profile). When the SDK is not installed OR no credential
is available OR the call fails, ``llm_call`` returns ``None`` — never raises — so
the write path degrades to "store nothing" rather than crashing.

Consumers: ``store_facts`` (extraction) and the consolidation write path
(``memory.consolidation``), which uses the ``llm_complete`` / ``structured_call``
shims below and the ``llm_available`` probe to choose its faithful LLM path vs a
degraded deterministic-union fallback. ``store_facts_verbatim`` never touches this
module.
"""
from __future__ import annotations

import logging
import os

from memory import config

logger = logging.getLogger(__name__)

# Credentials the Anthropic SDK reads from the environment. The probe only checks
# these two — a profile-only (``ant auth login``) session is NOT detected and
# conservatively reads as "unavailable" (⇒ consolidation takes its safe
# deterministic-union path), which never corrupts data, only forgoes LLM synthesis.
_CRED_ENV_VARS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")


def llm_call(
    prompt: str,
    *,
    system_prompt: str = "",
    model: str | None = None,
    max_tokens: int = 256,
) -> str | None:
    """One-shot text completion, or ``None`` when unavailable. Never raises.

    ``model`` accepts a friendly name (haiku/sonnet/opus) OR a full model id;
    ``None`` falls back to the Haiku default (``config.resolve_model``), so the
    behavior is unchanged when a caller does not pass one.
    """
    resolved_model = config.resolve_model(model)
    try:
        import anthropic
    except ImportError:
        logger.warning("anthropic SDK not installed — extraction unavailable")
        return None
    try:
        client = anthropic.Anthropic()  # resolves key/token/profile from env
        kwargs: dict = {
            "model": resolved_model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_prompt:
            kwargs["system"] = system_prompt
        message = client.messages.create(**kwargs)
        text = "".join(b.text for b in message.content if b.type == "text").strip()
        return text or None
    except Exception as exc:  # missing credential, network, API error — all soft-fail
        logger.warning("extraction llm_call failed: %s", exc)
        return None


def llm_available() -> bool:
    """True iff the Anthropic SDK is importable AND a credential env var is set.

    Cheap, deterministic environment-level probe (no network call). Consolidation
    uses it to pick the faithful LLM path (Haiku synthesis + supersession
    classification) vs the degraded deterministic-union fallback — so an offline
    run (the unit suite, a no-key self-verify) is reproducible and never blocks on
    an LLM. See ``_CRED_ENV_VARS`` for the profile-only caveat.
    """
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return any(os.environ.get(v) for v in _CRED_ENV_VARS)


def llm_complete(
    prompt: str, *, model: str | None = None, max_tokens: int = 256
) -> tuple[str, dict]:
    """One-shot completion -> ``(text, usage)`` (mirrors production ``llm_complete``).

    Reuses ``llm_call``; returns ``("", {})`` on any failure (never raises), so the
    consolidation caller treats an empty result as a merge failure exactly as
    production does. ``usage`` is a stub here (no token accounting in the replica).
    """
    text = llm_call(prompt, model=model, max_tokens=max_tokens)
    return (text or "", {})


def structured_call(
    prompt: str,
    *,
    tool_name: str,
    tool_description: str,
    input_schema: dict,
    system_prompt: str = "",
    model: str | None = None,
    max_tokens: int = 256,
) -> dict | None:
    """Forced-tool structured call -> schema-shaped dict, or ``None`` (never raises).

    Faithful to production ``app.services.llm.structured_call`` (team standard:
    never regex-on-prose): a single forced tool whose ``input_schema`` the model
    must fill. Returns the tool-use ``input`` dict; ``None`` on missing SDK, missing
    credential, truncation (``stop_reason == 'max_tokens'``), or any error — a
    missing structured result is "no data", never a fabricated value.
    """
    resolved_model = config.resolve_model(model)
    try:
        import anthropic  # noqa: F401
    except ImportError:
        logger.warning("anthropic SDK not installed — structured_call unavailable")
        return None
    try:
        client = anthropic.Anthropic()
        response = client.messages.create(
            model=resolved_model,
            max_tokens=max_tokens,
            system=system_prompt or "You are a helpful assistant.",
            tools=[{
                "name": tool_name,
                "description": tool_description,
                "input_schema": input_schema,
            }],
            tool_choice={"type": "tool", "name": tool_name},
            messages=[{"role": "user", "content": prompt}],
        )
        if getattr(response, "stop_reason", None) == "max_tokens":
            logger.warning(
                "structured_call: max_tokens=%d truncated the forced tool_use for %r",
                max_tokens, tool_name,
            )
            return None
        for block in response.content:
            if getattr(block, "type", None) == "tool_use":
                return dict(block.input)
        return None
    except Exception as exc:
        logger.warning("structured_call failed: %s", exc)
        return None


# ── Structured JSON call with effort (turn-context gate) ─────────────────────────
# USD per million tokens (input, output) for cost reporting only. A model not
# listed has no price: ``price_usd`` returns None and the caller counts the call
# as unmetered, so an unknown cost is never reported as $0. Friendly names
# (haiku/sonnet/opus) are resolved first, and an ``openai:`` prefix is dropped.
# Cache reads/writes (Anthropic) and cached input (OpenAI) are billed as plain
# input here, so a metered cost is an upper bound, never an undercount.
_PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-haiku-4-5-20251001": (1.0, 5.0),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4o-mini": (0.15, 0.60),
}

#: A model id with this prefix, or starting with ``gpt-``, goes to the OpenAI
#: Chat Completions API (the eval answerer/judge use the same rule).
OPENAI_PREFIX = "openai:"
#: OpenAI chat models without reasoning: ``effort`` is not sent to them.
_OPENAI_NON_REASONING = ("gpt-3", "gpt-4")
#: Gate effort -> OpenAI ``reasoning_effort`` for reasoning models.
_OPENAI_EFFORT = {"low": "low", "medium": "medium", "high": "high", "xhigh": "high", "max": "high"}
#: Output-token ceilings below the gate's ``max_tokens`` (the API rejects more).
_OPENAI_MAX_OUTPUT = {"gpt-4o-mini": 16_384, "gpt-4o": 16_384, "gpt-4.1-mini": 32_768, "gpt-4.1": 32_768}


def is_openai_model(model: str | None) -> bool:
    """True for an ``openai:``-prefixed id or a ``gpt-`` id (case-insensitive)."""
    m = (model or "").strip().lower()
    return m.startswith((OPENAI_PREFIX, "gpt-"))


def _openai_id(model: str) -> str:
    m = model.strip()
    return m[len(OPENAI_PREFIX):] if m.lower().startswith(OPENAI_PREFIX) else m


def price_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """USD for one call at ``model``'s listed price, or None when it has none."""
    key = _openai_id(model) if is_openai_model(model) else config.resolve_model(model)
    prices = _PRICES_PER_MTOK.get(key)
    if prices is None:
        logger.warning("price_usd: no listed price for %s; the call is reported as unmetered", model)
        return None
    pin, pout = prices
    return (input_tokens * pin + output_tokens * pout) / 1e6


def json_schema_call(
    prompt: str,
    *,
    system_prompt: str,
    schema: dict,
    model: str | None = None,
    effort: str | None = None,
    max_tokens: int = 4096,
    timeout_seconds: float = 60.0,
) -> dict:
    """One Messages call whose text must follow ``schema`` (``output_config``
    ``format: json_schema``), at ``effort`` when given. Blocking; never raises.

    Returns ``{"text", "stop_reason", "input_tokens", "output_tokens",
    "replied", "timed_out", "error"}``: ``text`` is the reply text (None unless
    the model ended its turn), ``replied`` whether the provider answered at all
    (a reply cut at ``max_tokens`` did), ``timed_out`` whether the call ran out
    ``timeout_seconds``. Token counts are None when no usage came back.

    A ``gpt-`` or ``openai:`` model goes to OpenAI instead
    (``_openai_json_schema_call``), with the same return shape.
    """
    out: dict = {"text": None, "stop_reason": None, "input_tokens": None, "output_tokens": None,
                 "replied": False, "timed_out": False, "error": None}
    if is_openai_model(model):
        return _openai_json_schema_call(out, prompt, system_prompt=system_prompt, schema=schema,
                                        model=_openai_id(model or ""), effort=effort, max_tokens=max_tokens,
                                        timeout_seconds=timeout_seconds)
    resolved_model = config.resolve_model(model)
    try:
        import anthropic
    except ImportError:
        out["error"] = "anthropic SDK not installed"
        return out
    output_config: dict = {"format": {"type": "json_schema", "schema": schema}}
    if effort:
        output_config["effort"] = effort
    try:
        client = anthropic.Anthropic(max_retries=0)
        message = client.messages.create(
            model=resolved_model,
            max_tokens=max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": prompt}],
            timeout=timeout_seconds,
            extra_body={"output_config": output_config},
        )
    except Exception as exc:  # network, timeout, API error: all soft-fail
        out["error"] = type(exc).__name__
        out["timed_out"] = "Timeout" in type(exc).__name__
        logger.warning("json_schema_call %s failed: %s", resolved_model, type(exc).__name__)
        return out
    out["replied"] = True
    out["stop_reason"] = getattr(message, "stop_reason", None)
    usage = getattr(message, "usage", None)
    if usage is not None:
        out["input_tokens"] = ((getattr(usage, "input_tokens", 0) or 0)
                               + (getattr(usage, "cache_read_input_tokens", 0) or 0)
                               + (getattr(usage, "cache_creation_input_tokens", 0) or 0))
        out["output_tokens"] = getattr(usage, "output_tokens", 0) or 0
    if out["stop_reason"] == "end_turn":
        out["text"] = "".join(b.text for b in message.content if getattr(b, "type", None) == "text")
    return out


def _openai_json_schema_call(out: dict, prompt: str, *, system_prompt: str, schema: dict, model: str,
                             effort: str | None, max_tokens: int, timeout_seconds: float) -> dict:
    """``json_schema_call`` on the OpenAI Chat Completions API: strict
    ``response_format`` ``json_schema`` with the same schema, the system prompt
    as the system message, ``effort`` sent as ``reasoning_effort`` to reasoning
    models only (``xhigh``/``max`` map to ``high``; GPT-3/4 models take none),
    ``max_tokens`` clamped to the model's output ceiling. Fills ``out`` in the
    Anthropic shape: ``stop_reason`` is ``end_turn`` for a finished reply and
    ``max_tokens`` for one cut at the limit; a refusal has no text. Never raises."""
    try:
        import openai
    except ImportError:
        out["error"] = "openai SDK not installed"
        return out
    kwargs: dict = {
        "model": model,
        "max_completion_tokens": min(max_tokens, _OPENAI_MAX_OUTPUT.get(model, max_tokens)),
        "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}],
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "reply", "schema": schema, "strict": True}},
        "timeout": timeout_seconds,
    }
    if effort and not model.lower().startswith(_OPENAI_NON_REASONING):
        kwargs["reasoning_effort"] = _OPENAI_EFFORT.get(effort, effort)
    try:
        client = openai.OpenAI(max_retries=0)  # key from OPENAI_API_KEY
        completion = client.chat.completions.create(**kwargs)
    except Exception as exc:  # noqa: BLE001 - network, timeout, API error: all soft-fail
        out["error"] = type(exc).__name__
        out["timed_out"] = "Timeout" in type(exc).__name__
        logger.warning("json_schema_call %s failed: %s", model, type(exc).__name__)
        return out
    out["replied"] = True
    usage = getattr(completion, "usage", None)
    if usage is not None:
        out["input_tokens"] = getattr(usage, "prompt_tokens", 0) or 0
        out["output_tokens"] = getattr(usage, "completion_tokens", 0) or 0
    choice = completion.choices[0] if getattr(completion, "choices", None) else None
    finish = getattr(choice, "finish_reason", None)
    out["stop_reason"] = {"stop": "end_turn", "length": "max_tokens"}.get(finish, finish)
    message = getattr(choice, "message", None)
    if finish == "stop" and message is not None and not getattr(message, "refusal", None):
        out["text"] = getattr(message, "content", None)
    return out
