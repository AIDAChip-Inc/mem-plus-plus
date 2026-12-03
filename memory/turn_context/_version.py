"""``pipeline_version``: a hash of everything the gate's judgement depends on:
the candidate list it is given and the gate itself. The gate judges each memory
relative to its list, so any change here should be re-measured before results
are compared across versions."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict

from ._config import TurnContextConfig
from ._window import WINDOW

#: Settings that never change a verdict: the gate switch, the time limits, the
#: no-LLM cap and how the chosen rows are delivered (``delivery_char_budget``):
#: the gate judges the same pool either way. ``gate`` is hashed through the
#: gate's own ``version_inputs``. Every other field (and any added later) is hashed.
UNHASHED_FIELDS = frozenset({"enabled", "total_cap_seconds", "search_timeout_seconds", "no_llm_max_rows",
                             "delivery_char_budget", "gate"})


def _canonical(value: object) -> str:
    """Canonical JSON; a value that is not JSON (a set, NaN, an object) raises ``ValueError``."""
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except TypeError as exc:
        raise ValueError(f"pipeline_version: not JSON-able: {exc}") from exc


def pipeline_version(config: TurnContextConfig, gate_inputs: Mapping[str, object]) -> str:
    """16 hex chars over the hashed settings (lanes, their order and params,
    the dedup windows), the window spec and the active gate's inputs."""
    blob = _canonical({
        "config": config.model_dump(mode="json", exclude=set(UNHASHED_FIELDS)),
        "window": asdict(WINDOW),
        "gate": dict(gate_inputs),
    })
    return hashlib.sha256(blob.encode()).hexdigest()[:16]
