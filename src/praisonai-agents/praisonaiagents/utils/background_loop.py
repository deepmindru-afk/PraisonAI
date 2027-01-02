"""One asyncio loop on a daemon thread that synchronous callers share between calls.

``praisonai`` and ``praisonai-bot`` each keep their own :class:`AsyncBridge`.
This is not :mod:`praisonaiagents.utils.async_bridge`, whose loops are per call
or per thread: here work stays alive on one loop from call to call.
"""

import asyncio
import atexit
import concurrent.futures
import logging
import os
import threading
from concurrent.futures import CancelledError as FutureCancelledError
from typing import Awaitable, Optional, TypeVar

from .._logging import get_logger

logger = get_logger(__name__)

T = TypeVar("T")


class Unset:
    """Sentinel for an *omitted* timeout argument.

    Distinguishes "caller did not pass a timeout" (resolve the configured
    default via :func:`default_timeout`) from an explicit ``timeout=None``
    (an intentional request for an *unbounded* wait). The scheduler bridges
    (``integration/bridges/schedules_runner.py``, ``cli/commands/schedule.py``)
    rely on the latter so a long-running claimed job is never cancelled after
    the 300s default.
    """

    __slots__ = ()

    def __repr__(self) -> str:  # pragma: no cover - debug aid only
        return "<unset>"


UNSET = Unset()


def resolve_timeout(timeout: "float | None | Unset") -> Optional[float]:
    """Map an omitted timeout to the configured default, preserving explicit None.

    - ``UNSET`` (argument omitted) → :func:`default_timeout` (e.g. 300s).
    - explicit ``None`` → ``None`` (unbounded wait; caller opted in).
    - a number → itself.
    """
    if isinstance(timeout, Unset):
        return default_timeout()
    return timeout


def default_timeout(warn_to: logging.Logger = logger) -> float:
    """Resolve the default run_sync timeout lazily, per call.

    Read at call time (not import time) so a malformed ``PRAISONAI_RUN_SYNC_TIMEOUT``
    cannot crash ``import praisonai`` with an unrelated ``ValueError``, and so a
    value set after import (dotenv loaded late, per-request reconfig) is honoured.
    Falls back to 300s on a malformed value, with a warning on ``warn_to``.
    """
    raw = os.environ.get("PRAISONAI_RUN_SYNC_TIMEOUT", "300")
    try:
        return float(raw)
    except ValueError:
        warn_to.warning("PRAISONAI_RUN_SYNC_TIMEOUT=%r is not a number of seconds; using 300", raw)
        return 300.0


class AsyncBridge:
    """Per-instance async runner. Each package's module-level `run_sync()` keeps
    one shared instance; embedders/services should construct their own.

    ``close_at_exit`` registers an ``atexit`` shutdown when the loop first starts.
    """

    def __init__(self, *, close_at_exit: bool = False) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        # Permanently-closed flag. Set by ``shutdown(permanent=True)`` for
        # scope-owned bridges so a leaked context (e.g. an ``asyncio.Task`` that
        # copied the ContextVar inside a ``scoped_bridge`` block) cannot silently
        # resurrect an orphaned loop+thread after the scope exits. The shared
        # default is never marked permanent so its only teardown is the atexit
        # hook at process exit.
        self._closed = False
        # Identity of the thread currently holding ``self._lock``. Set under the
        # lock by ``get()``/``submit()`` so ``_spawn_locked()`` can verify the
        # *caller* (not merely *someone*) owns the lock.
        self._lock_owner: int | None = None
        # The exit hook is registered lazily, on first use, so a bare
        # ``import praisonai`` installs no process-wide hook.
        self._close_at_exit = close_at_exit

    def _spawn_locked(self) -> asyncio.AbstractEventLoop:
        """Create the loop+thread; caller must hold ``self._lock``.

        The thread is marked ``daemon=True`` so that short-lived scripts
        (e.g. CLI commands, smoke tests) exit cleanly without waiting on
        the background loop to be shut down explicitly. Long-running
        server processes should call :meth:`shutdown` explicitly to cancel
        in-flight tasks before process exit.
        """
        # Enforce the "caller must hold the lock" contract. We compare the
        # recorded lock owner against the current thread so the check detects
        # both an unlocked lock *and* a lock held by a different thread (a bare
        # non-blocking acquire could only prove the lock was free for *anyone*).
        if self._lock_owner != threading.get_ident():
            raise AssertionError(
                "_spawn_locked() must be called while holding self._lock"
            )
        # Refuse to resurrect a permanently-closed (scope-owned) bridge. This
        # guards the case where a context copied inside ``scoped_bridge`` outlives
        # the ``with`` block and later tries to run work through the now-shut-down
        # bridge: instead of silently starting an orphaned loop+thread that no
        # scope or atexit hook owns, fail loudly.
        if self._closed:
            raise RuntimeError(
                "AsyncBridge has been shut down and cannot be reused; "
                "this usually means a context outlived its scoped_bridge() block"
            )
        if self._loop is None or self._loop.is_closed():
            self._loop = asyncio.new_event_loop()
            self._thread = threading.Thread(
                target=self._loop.run_forever,
                name="praisonai-async",
                daemon=True,
            )
            self._thread.start()
            # Registering here (first real use) rather than at import keeps an
            # import free of an unrequested atexit hook that would compete with
            # hosts like Django/Airflow/Streamlit for shutdown order.
            if self._close_at_exit:
                atexit.register(self.shutdown)
                self._close_at_exit = False
        return self._loop

    def get(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            self._lock_owner = threading.get_ident()
            try:
                return self._spawn_locked()
            finally:
                self._lock_owner = None

    def submit(self, coro):
        """Atomically (re)spawn loop if needed and submit coro. Returns concurrent.futures.Future."""
        with self._lock:
            self._lock_owner = threading.get_ident()
            try:
                loop = self._spawn_locked()
                return asyncio.run_coroutine_threadsafe(coro, loop)
            finally:
                self._lock_owner = None

    def run_sync(
        self, coro: Awaitable[T], *, timeout: "float | None | Unset" = UNSET
    ) -> T:
        # Omitted → configured default; explicit ``None`` → unbounded wait.
        timeout = resolve_timeout(timeout)
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError(
                "run_sync() cannot be called from a running event loop"
            )
        fut = self.submit(coro)
        try:
            return fut.result(timeout=timeout)
        except (TimeoutError, concurrent.futures.TimeoutError) as exc:
            fut.cancel()
            try:
                fut.exception(timeout=1.0)
            except (
                TimeoutError,
                concurrent.futures.TimeoutError,
                asyncio.CancelledError,
                FutureCancelledError,
            ):
                pass
            if isinstance(exc, TimeoutError):
                raise
            # Python 3.10: concurrent.futures.TimeoutError is not the builtin
            # TimeoutError this function documents, so raise that instead.
            raise TimeoutError(
                f"run_sync() timed out after {timeout} seconds"
            ) from exc
        except BaseException:
            fut.cancel()
            raise

    def shutdown(self, timeout: float = 5.0, *, permanent: bool = False) -> None:
        """Tear down the loop+thread.

        Args:
            timeout: Seconds to wait for in-flight tasks to cancel and the
                background thread to join.
            permanent: When ``True`` the bridge is marked closed and may not be
                reused; a later ``run_sync``/``submit`` raises ``RuntimeError``
                rather than silently resurrecting an orphaned loop. Used by
                :func:`scoped_bridge` for the bridges it owns. The shared default
                is shut down with ``permanent=False`` so it never poisons callers.
        """
        # Snapshot loop and thread outside lock to avoid holding lock during wait
        with self._lock:
            if permanent:
                self._closed = True
            loop, thread = self._loop, self._thread
            if loop is None:
                return
            # Clear references immediately to prevent new submissions
            self._loop = None
            self._thread = None

        # Now do the actual shutdown without holding the lock
        async def _cancel_all() -> None:
            self_task = asyncio.current_task()
            tasks = [t for t in asyncio.all_tasks(loop)
                     if not t.done() and t is not self_task]
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        try:
            asyncio.run_coroutine_threadsafe(_cancel_all(), loop).result(timeout)
        except concurrent.futures.TimeoutError:
            # A task ignored cancellation. Don't raise: shutdown() runs from
            # scoped_bridge's __exit__, so raising would mask the caller's error.
            logger.warning(
                "AsyncBridge: tasks ignored cancellation for %ss during shutdown",
                timeout,
            )
        finally:
            loop.call_soon_threadsafe(loop.stop)
            if thread is not None:
                thread.join(timeout)
            # Closing a still-running loop raises RuntimeError; leak the daemon
            # thread instead of corrupting the caller's error signal.
            if thread is not None and thread.is_alive():
                logger.warning("AsyncBridge: loop thread did not stop; leaving loop open")
            elif not loop.is_closed():
                loop.close()
