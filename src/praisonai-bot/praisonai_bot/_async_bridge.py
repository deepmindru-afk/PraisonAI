"""Runs coroutines from synchronous bot code on one background loop.

The class is the core's :class:`~praisonaiagents.utils.background_loop.AsyncBridge`.
The bot keeps its own instance: an HTTP approval server lives on this loop
between calls, and closing a loop of the ``praisonai`` wrapper must not stop it.
"""
import atexit
import contextlib
import contextvars
import logging
from typing import Awaitable, Iterator, Optional, TypeVar

from praisonaiagents.utils.background_loop import AsyncBridge, default_timeout as _default_timeout

T = TypeVar("T")

logger = logging.getLogger(__name__)

# Read once, at import; a value that is not a number is reported and counts as 300.
_DEFAULT_TIMEOUT = _default_timeout(warn_to=logger)

# Shared by every caller, so only the exit hook below shuts it down.
_BG: AsyncBridge = AsyncBridge()

_bridge_var: contextvars.ContextVar[Optional[AsyncBridge]] = contextvars.ContextVar(
    "praisonai_async_bridge", default=None
)


def _default_bridge() -> AsyncBridge:
    """Resolve the active bridge: context-scoped override, else shared default."""
    scoped = _bridge_var.get()
    if scoped is not None:
        return scoped
    return _BG


def current_bridge() -> AsyncBridge:
    """Return the :class:`AsyncBridge` active in the current context."""
    return _default_bridge()


@contextlib.contextmanager
def scoped_bridge(bridge: Optional[AsyncBridge] = None) -> Iterator[AsyncBridge]:
    """Bind ``bridge``, or a new one that is shut down on exit, for the ``with`` block."""
    owns = bridge is None
    if bridge is None:
        bridge = AsyncBridge()
    token = _bridge_var.set(bridge)
    try:
        yield bridge
    finally:
        _bridge_var.reset(token)
        if owns:
            bridge.shutdown(permanent=True)


def _shutdown_default() -> None:
    """Process-exit hook of the shared bridge."""
    _BG.shutdown()


# Registered at import, so it runs after exit hooks that are registered later.
atexit.register(_shutdown_default)


def run_sync(coro: Awaitable[T], *, timeout: float | None = _DEFAULT_TIMEOUT) -> T:
    """Run ``coro`` on the bot's background loop and wait for its result.

    ``timeout`` is in seconds and defaults to PRAISONAI_RUN_SYNC_TIMEOUT as it
    was at import (300 if unset); None waits without a limit.

    Raises RuntimeError inside a running event loop and TimeoutError after
    ``timeout``.
    """
    return _default_bridge().run_sync(coro, timeout=timeout)
