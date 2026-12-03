"""Load-proof bounds for tests that guard against slow work: growth ratios and planted hangs.

A wall-clock bound ("400k characters stay under 3 s") fails on a busy runner even for
linear code. A growth ratio does not: a
loaded runner slows the small and the large input alike, while a quadratic scan stays about
k*k times slower on any machine.
"""

from __future__ import annotations

import gc
import time
from collections.abc import Callable
from typing import Any

#: Only catches a hang; the growth ratio is the real check.
HANG_CEILING_S = 60.0

#: A planted hang that a guard (timeout, deadline, kill) must cut short. Tests bound the elapsed time by
#: HANG_BOUND_S, half the hang, not by the guard's own short timeout: a busy runner stretches that timeout.
HANG_S = 30.0
HANG_BOUND_S = HANG_S / 2


def assert_linear(run: Callable[[Any], Any], build: Callable[[int], Any], n: int, *, k: int = 4,
                  attempts: int = 5, baseline: int = 3, slack_s: float = 0.02,
                  ceiling_s: float = HANG_CEILING_S) -> Any:
    """``run(build(n))`` takes under ``2 * k`` times as long as ``run(build(n // k))``.

    Linear work is about ``k`` times, quadratic about ``k * k``. Inputs are built outside the
    timed window and the collector is paused. The baseline is the best of ``baseline`` small
    runs before any ratio is judged, so one stalled small run cannot inflate it and let a
    quadratic pass; then each attempt times one large run and the check uses the best so far,
    so a runner stall on the large side only costs another round.
    ``slack_s`` absorbs timer noise when the small run is microseconds.
    The ceiling only catches a hang. Returns ``run``'s result on the large input.
    """
    small_arg, large_arg = build(max(1, n // k)), build(n)

    def timed(arg: Any) -> tuple[float, Any]:
        t0 = time.perf_counter()
        out = run(arg)
        return time.perf_counter() - t0, out

    large = float("inf")
    gc.collect()
    gc.disable()
    try:
        small = min(timed(small_arg)[0] for _ in range(baseline))
        for _ in range(attempts):
            seconds, result = timed(large_arg)
            assert seconds < ceiling_s, f"{seconds:.2f}s at n={n} (hang ceiling {ceiling_s}s)"
            large = min(large, seconds)
            if large < 2 * k * small + slack_s:
                return result
    finally:
        gc.enable()
    raise AssertionError(f"{k}x the input took {large / max(small, 1e-9):.1f}x the time ({small:.4f}s -> "
                         f"{large:.4f}s, best of {attempts}); linear is ~{k}x, the bound {2 * k}x")
