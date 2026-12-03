"""The listwise gate's prompt and reply schema: one system prompt (with a
300-char excerpt, lenient keep rules, three classes, kept-only output and a
``maybe`` list), the excerpt render and a per-turn seeded shuffle of the pool.

A teammate's row has its speakers named (``name_speakers``), and the prompt's
own tags are escaped in every text it carries (``neutralize_gate_tags``). Any
change to this text is a new ``pipeline_version``.
"""
from __future__ import annotations

import random
from collections.abc import Sequence

from ._render import render_f2
from ._speakers import name_speakers
from ._types import Candidate, Turn, Window

SYSTEM = """You filter recalled memories before they are shown to an AI assistant that is helping a user.
You get the user's current message and a list of past conversation turns the memory system retrieved.
Keep a memory only if the assistant needs something in it to respond to THIS message: a fact, decision,
constraint, file content, earlier result or stated preference that applies now. Drop memories that are
merely about the same project or topic, or that repeat what the current message already says.
Also give "score": your probability (0.0-1.0) that the assistant needs this memory for this message.
For each kept memory, copy the excerpt the assistant needs: verbatim, as short as possible but complete (at most 300\
 characters).
Missing a memory the assistant needs is much worse than showing one extra. If the current message continues
earlier work (approves, says proceed, refers to "both", "all items", a batch, a proposal), keep the memories
that hold the content of that earlier work, even if the previous turn summarises it. When unsure, keep.
Classify every memory as one of:
- "needed": the assistant needs something in it for this message (as above).
- "related": same task or topic and possibly useful background, but not needed for this message.
- "off_topic": about a different task, subject, document or thread than this message; showing it only distracts.
Keep needed and related memories; drop off_topic ones. A vague message ("go ahead", "check X") refers to
whatever the recent conversation was doing: judge memories against that work, not the topic in general.
Return ONLY the memories you keep (needed or related), each with its label, score and excerpt. Every memory you do not\
 list is treated as off_topic and dropped, so read all memories before answering.
Then, in "maybe", list only the ids of memories you did not keep but that could still matter to the work in the\
 recent conversation or this message; they are shown too. Leave out memories that are clearly about something else."""

#: Kept rows (``needed``/``related``) with a score and an excerpt, and the
#: ``maybe`` ids. Every id is the prompt's ``M<n>``.
SCHEMA: dict[str, object] = {
    "type": "object", "additionalProperties": False, "required": ["kept", "maybe"], "properties": {
        "kept": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["id", "label", "score", "excerpt"],
            "properties": {
                "id": {"type": "string"}, "label": {"type": "string", "enum": ["needed", "related"]},
                "score": {"type": "number"}, "excerpt": {"type": "string"}}}},
        "maybe": {"type": "array", "items": {"type": "string"}}}}

MEMORY = '<memory id="{id}">\n{text}\n</memory>'
PROMPT = ("<memories>\n{memories}\n</memories>\n\n<recent_conversation>\n{conversation}\n</recent_conversation>\n\n"
          "<current_message>\n{request}\n</current_message>\n\nThere are {n} memories (M1..M{n}). List only the ones you keep.")
NO_CONVERSATION = "(none)"
#: Appended to ``turn_id`` to seed the pool shuffle.
SHUFFLE_SALT = "v4gate"
#: The prompt's own tags. Memory, chat and request text cannot open or close
#: one: ``<`` before any of them becomes ``&lt;``.
GATE_TAGS = ("memories", "memory", "recent_conversation", "current_message")
_ESCAPED = tuple((d, d.replace("<", "&lt;", 1)) for tag in GATE_TAGS for d in (f"<{tag}", f"</{tag}"))
#: How a teammate's row names its speakers, for ``version_inputs``.
_SPEAKERS_SAMPLE = name_speakers("User: \nAgent: ", "{who}")
#: The prompt's identity for ``version_inputs``: every text and template above.
PROMPT_INPUTS: dict[str, object] = {"system": SYSTEM, "prompt": PROMPT, "memory": MEMORY,
                                    "no_conversation": NO_CONVERSATION, "shuffle_salt": SHUFFLE_SALT,
                                    "schema": SCHEMA, "gate_tags": list(GATE_TAGS), "teammate_speakers": _SPEAKERS_SAMPLE}


def neutralize_gate_tags(text: str) -> str:
    """``text`` with every opening or closing gate tag broken, so it can
    neither end its ``<memory>`` nor pass for another one. No-op without them."""
    for tag, escaped in _ESCAPED:
        text = text.replace(tag, escaped)
    return text


def _memory_text(c: Candidate) -> str:
    """The excerpt render the gate reads. A teammate's row is rendered with its
    speakers named, so a teammate's "User: I prefer X" does not read as the
    current user's own words."""
    if c.author is None:
        return render_f2(c.content, c.summary)
    return render_f2(name_speakers(c.content, c.author), name_speakers(c.summary, c.author))


def build_prompt(turn: Turn, window: Window, pool: Sequence[Candidate]) -> tuple[str, dict[str, str]]:
    """The user prompt over the whole pool, shuffled with a seed from
    ``turn.turn_id``, and the prompt id (``M<n>``) of each memory id."""
    items = list(pool)
    random.Random(turn.turn_id + SHUFFLE_SALT).shuffle(items)
    ids = {f"M{i + 1}": c.memory_id for i, c in enumerate(items)}
    memories = "\n\n".join(MEMORY.format(id=f"M{i + 1}", text=neutralize_gate_tags(_memory_text(c)))
                           for i, c in enumerate(items))
    prompt = PROMPT.format(memories=memories, conversation=neutralize_gate_tags(window.conversation) or NO_CONVERSATION,
                           request=neutralize_gate_tags(turn.request), n=len(items))
    return prompt, ids
