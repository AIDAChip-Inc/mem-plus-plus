"""The excerpt render (head, key middle sentences, tail): how the gate reads one memory.

``RENDER["name"]`` ("F2") is only this render's version label, hashed into
``pipeline_version``.

A memory of at most ``full_chars`` is shown whole. A longer one becomes
``[summary] ... [head] <first 600>``, then ``[key middle]`` and the most salient
middle sentences up to ``middle_chars`` (in their original order), then
``[tail] <last 400>``. The middle is the text between head and tail, cleaned
(code blocks to their first lines, table rules, long hashes and URLs cut,
markdown decoration and blank lines removed) and split into sentences longer
than ``min_sentence_chars``; a sentence scores identifier matches + 2 x decision
matches + ``min(len, 200) / 200``. No model is called. The head and tail keep
their markdown. Any change here changes what the gate sees: ``RENDER`` is
hashed into ``pipeline_version`` through the gate's ``version_inputs``.
"""
from __future__ import annotations

import re

FULL_CHARS = 2000
HEAD_CHARS = 600
TAIL_CHARS = 400
MIDDLE_CHARS = 1000
MIN_SENTENCE_CHARS = 25

_SENT = re.compile(r"(?<=[.!?])\s+|\n")
_DEC = re.compile(r"\b(decid\w*|must|approv\w*|block\w*|confirm\w*|agreed|requires?|chose|choose|reject\w*|open|close[sd]?|due|deadline|owner|todo|next step|pending|fail\w*|pass\w*)\b", re.I)
#: Identifier-like tokens (dotted/slashed names) and numbers; common SI unit
#: suffixes count a number as an identifier.
_IDS = re.compile(r"\b[A-Za-z]+[_#./-][\w#./-]+\b|\b\d+(\.\d+)?\s?(V|mV|uA|mA|MHz|GHz|kHz|ns|ps|pF|fF|%|nm|um)?\b")
#: The reference code-block pattern, kept as the render's identity: on unclosed
#: fences ``re`` rescans to the end from every one, so ``_collapse_code_blocks``
#: makes the same replacements with ``str.find`` in linear time.
CODE = r"```[^\n]*\n(.*?)```"
FENCE = "```"
_HASH = re.compile(r"\b[0-9a-f]{12,}\b")
_URL = re.compile(r"https?://\S{40,}")
#: The reference table-rule pattern. ``re`` backtracks on it cubically over a run
#: of blank lines (2,000 newlines: ~40 s), so ``_strip_table_rules`` removes the
#: same spans in linear time; this text stays as the render's identity.
TABLE_RULE = r"^\s*\|?\s*:?-{3,}.*$"
_LINE_START = re.compile(r"^", re.M)
_WHITESPACE = re.compile(r"\s*")
_RULE = re.compile(r"(?:\|\s*)?:?-{3,}[^\n]*")
_DECORATION = re.compile(r"[*_`#>]{1,3}")
_SPACES = re.compile(r"[ \t]+")
_BLANK_LINES = re.compile(r"\n\s*\n+")

#: The render's identity for ``version_inputs``: every number and pattern above.
RENDER: dict[str, object] = {
    "name": "F2",
    "full_chars": FULL_CHARS, "head_chars": HEAD_CHARS, "tail_chars": TAIL_CHARS,
    "middle_chars": MIDDLE_CHARS, "min_sentence_chars": MIN_SENTENCE_CHARS,
    "patterns": {name: [p.pattern, p.flags] for name, p in {
        "sentence": _SENT, "decision": _DEC, "identifier": _IDS, "code": re.compile(CODE, re.S), "hash": _HASH,
        "url": _URL, "table_rule": re.compile(TABLE_RULE, re.M), "decoration": _DECORATION, "spaces": _SPACES,
        "blank_lines": _BLANK_LINES}.items()},
}


def _code(body: str) -> str:
    lines = [line for line in body.splitlines() if line.strip()]
    if len(lines) <= 4:
        return "\n".join(lines) + "\n"
    return "\n".join(lines[:3]) + f"\n[... {len(lines) - 3} more lines of code/file ...]\n"


def _collapse_code_blocks(text: str) -> str:
    """``re.sub(CODE, _code, text, flags=re.S)`` in linear time. A match is
    the leftmost fence, the rest of its line, then everything up to the next
    fence. If no newline or no later fence follows a fence, none follows any
    later fence either, so the first failure ends the scan."""
    parts, done = [], 0
    while (start := text.find(FENCE, done)) >= 0:
        line_end = text.find("\n", start + len(FENCE))
        end = -1 if line_end < 0 else text.find(FENCE, line_end + 1)
        if end < 0:
            break
        parts += [text[done:start], _code(text[line_end + 1:end])]
        done = end + len(FENCE)
    parts.append(text[done:])
    return "".join(parts)


def _strip_table_rules(text: str) -> str:
    """``re.sub(TABLE_RULE, "", text, flags=re.M)`` in linear time. A match
    starts at a line start, takes all whitespace (newlines too), an optional
    ``|`` and whitespace, an optional ``:``, 3+ dashes and the rest of that
    line. Every line start inside whitespace that an earlier failed attempt
    already crossed reaches the same character, so it fails too: skip it."""
    parts, done, failed_to = [], 0, -1
    for line in _LINE_START.finditer(text):
        start = line.start()
        if start < done or start < failed_to:
            continue
        after = _WHITESPACE.match(text, start).end()
        rule = _RULE.match(text, after)
        if rule is None:
            failed_to = after
            continue
        parts.append(text[done:start])
        done = rule.end()
    parts.append(text[done:])
    return "".join(parts)


def _clean(text: str) -> str:
    """Clean the middle before sentence scoring: collapse code blocks, strip table rules, shorten hashes/URLs, remove markdown decoration."""
    text = _collapse_code_blocks(text)
    text = _strip_table_rules(text)
    text = _HASH.sub(lambda m: m.group(0)[:8], text)
    text = _URL.sub(lambda m: m.group(0)[:40] + "…", text)
    text = _DECORATION.sub("", text)
    text = _SPACES.sub(" ", text)
    text = _BLANK_LINES.sub("\n", text)
    return text.strip()


def _middle_sentences(content: str) -> list[str]:
    stripped = (s.strip() for s in _SENT.split(_clean(content[HEAD_CHARS:-TAIL_CHARS])))
    return [s for s in stripped if len(s) > MIN_SENTENCE_CHARS]


def _salience(sentence: str) -> float:
    return len(_IDS.findall(sentence)) + 2 * len(_DEC.findall(sentence)) + min(len(sentence), 200) / 200


def _pick(sentences: list[str], budget: int) -> str:
    """Most salient first while they fit the budget, joined in their original order."""
    scores = [_salience(s) for s in sentences]
    keep, used = set(), 0
    for i in sorted(range(len(sentences)), key=lambda i: -scores[i]):
        if used + len(sentences[i]) <= budget:
            keep.add(i)
            used += len(sentences[i])
    return " … ".join(sentences[i] for i in sorted(keep))


def render_f2(content: str, summary: str) -> str:
    """What the gate reads for one memory (see the module doc)."""
    if len(content) <= FULL_CHARS:
        return content
    head = f"[summary] {summary}\n[head] {content[:HEAD_CHARS]}"
    tail = f"[tail] {content[-TAIL_CHARS:]}"
    sentences = _middle_sentences(content)
    if not sentences:
        return head + "\n" + tail
    middle = _pick(sentences, MIDDLE_CHARS)
    return head + "\n[key middle] " + middle + "\n" + tail
