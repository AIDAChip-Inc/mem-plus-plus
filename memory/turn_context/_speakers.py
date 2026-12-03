"""How a teammate's stored turn names its speakers before a model reads it."""
from __future__ import annotations

import re

USER_MARK = "User: "
AGENT_MARK = "Agent: "
_SPEAKER_RE = re.compile(f"^({re.escape(USER_MARK)}|{re.escape(AGENT_MARK)})", re.MULTILINE)


def name_speakers(text: str, who: str) -> str:
    """A teammate's stored turn with its speakers named: ``User:`` -> ``<who>:``
    and ``Agent:`` -> ``<who>'s agent:``. The turn was written from that
    teammate's seat, so a bare "User" (and its "you") would read as the reader."""
    labels = {USER_MARK: f"{who}: ", AGENT_MARK: f"{who}'s agent: "}
    return _SPEAKER_RE.sub(lambda m: labels[m.group(1)], text)
