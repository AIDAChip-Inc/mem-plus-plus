"""Runs this package's ``async def`` tests on a fresh event loop (no plugin
needed) and closes every gate breaker between tests. Pure: no DB, no network."""
from __future__ import annotations

import asyncio
import inspect

import pytest

from memory.turn_context import reset_gate_breakers


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem: pytest.Function):
    if not inspect.iscoroutinefunction(pyfuncitem.obj):
        return None
    names = pyfuncitem._fixtureinfo.argnames
    kwargs = {name: pyfuncitem.funcargs[name] for name in names}
    asyncio.run(pyfuncitem.obj(**kwargs))
    return True


@pytest.fixture(autouse=True)
def _closed_breakers():
    reset_gate_breakers()
    yield
    reset_gate_breakers()
