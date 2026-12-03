"""The conversation window.

The gate reads the last ``messages`` persisted messages before the request as
``ROLE: content``: whole messages, newest first, while their rendered length
fits ``conversation_chars`` (a newest message longer than that keeps its last
``conversation_chars``), put back in time order and joined by a blank line.
The lanes search ``(conversation[-query_tail_chars:] + "\\n" + request)``
cut to ``query_max_chars``. ``pipeline_version`` hashes the spec.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ._types import Message, Window


@dataclass(frozen=True)
class WindowSpec:
    messages: int
    conversation_chars: int
    query_tail_chars: int
    query_max_chars: int


WINDOW = WindowSpec(messages=6, conversation_chars=12_000, query_tail_chars=3_000, query_max_chars=4_000)


def _conversation(messages: Sequence[Message], spec: WindowSpec) -> str:
    kept: list[str] = []
    total = 0
    for m in reversed(messages[-spec.messages:]):
        line = f"{m.role.upper()}: {m.content}"
        if total + len(line) > spec.conversation_chars:
            if not kept:
                kept.append(line[-spec.conversation_chars:])
            break
        kept.append(line)
        total += len(line)
    return "\n\n".join(reversed(kept))


def build_window(messages: Sequence[Message], request: str, spec: WindowSpec = WINDOW) -> Window:
    """``messages``: the persisted messages before the request, oldest first."""
    conversation = _conversation(messages, spec)
    query = (conversation[-spec.query_tail_chars:] + "\n" + request)[:spec.query_max_chars]
    return Window(conversation=conversation, search_query=query)
