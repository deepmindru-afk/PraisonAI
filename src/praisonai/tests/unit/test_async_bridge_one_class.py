"""What the bot's and the wrapper's background loops must both do."""

import asyncio
import importlib
import os
import subprocess
import sys
import threading

import pytest

MODULES = ["praisonai._async_bridge", "praisonai_bot._async_bridge"]

# The timeout case needs a coroutine that really takes time.
pytestmark = pytest.mark.allow_sleep


@pytest.fixture(params=MODULES)
def bridge(request):
    return importlib.import_module(request.param)


async def _loop_id():
    return id(asyncio.get_running_loop())


def test_one_daemon_loop_is_reused(bridge):
    assert bridge.run_sync(_loop_id()) == bridge.run_sync(_loop_id())
    assert bridge._BG._thread.daemon and bridge._BG._thread.name == "praisonai-async"


def test_errors_and_timeouts(bridge):
    ended = threading.Event()

    async def fail():
        raise ValueError("from coro")

    async def slow():
        try:
            await asyncio.sleep(30)
        finally:
            ended.set()

    with pytest.raises(ValueError, match="from coro"):
        bridge.run_sync(fail())
    with pytest.raises(TimeoutError):
        bridge.run_sync(slow(), timeout=0.05)
    assert ended.wait(2)


def test_refused_inside_a_running_loop(bridge):
    async def outer():
        coro = _loop_id()
        try:
            with pytest.raises(RuntimeError, match="cannot be called from a running event loop"):
                bridge.run_sync(coro)
        finally:
            coro.close()

    asyncio.run(outer())


def test_bot_and_wrapper_do_not_share_a_loop():
    wrapper, bot = (importlib.import_module(name) for name in MODULES)
    assert wrapper._BG is not bot._BG
    before = bot.run_sync(_loop_id())
    with wrapper.scoped_bridge():
        assert wrapper.run_sync(_loop_id()) != before
        assert bot.run_sync(_loop_id()) == before
    assert bot.run_sync(_loop_id()) == before


def test_shutdown_ends_the_loop_and_a_permanent_one_stays_closed():
    from praisonai._async_bridge import AsyncBridge

    bridge = AsyncBridge()
    bridge.run_sync(_loop_id())
    thread = bridge._thread
    bridge.shutdown()
    assert not thread.is_alive()
    bridge.run_sync(_loop_id())
    bridge.shutdown(permanent=True)
    coro = _loop_id()
    with pytest.raises(RuntimeError, match="has been shut down"):
        bridge.run_sync(coro)
    coro.close()


def test_the_bot_and_the_wrapper_use_one_class():
    wrapper, bot = (importlib.import_module(name) for name in MODULES)
    assert bot.AsyncBridge is wrapper.AsyncBridge


def _run(code, **env):
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=50,
        env={**os.environ, **env},
    )
    assert done.returncode == 0, done.stderr
    return done


@pytest.mark.parametrize("module", MODULES)
def test_a_wrong_timeout_is_reported(module):
    code = f"""
import asyncio
import {module} as bridge
print(bridge.run_sync(asyncio.sleep(0, "ran")))
"""
    done = _run(code, PRAISONAI_RUN_SYNC_TIMEOUT="5min")
    assert done.stdout.split() == ["ran"]
    assert "PRAISONAI_RUN_SYNC_TIMEOUT='5min' is not a number of seconds" in done.stderr


def test_the_bot_cancels_at_exit_after_hooks_registered_since_its_import():
    code = """
import asyncio, atexit, threading
import praisonai_bot._async_bridge as bridge

atexit.register(print, "later hook", flush=True)
started = threading.Event()

async def running():
    started.set()
    try:
        await asyncio.sleep(60)
    except asyncio.CancelledError:
        print("cancelled", flush=True)
        raise

bridge._BG.submit(running())
assert started.wait(5)
"""
    assert _run(code).stdout.splitlines() == ["later hook", "cancelled"]
