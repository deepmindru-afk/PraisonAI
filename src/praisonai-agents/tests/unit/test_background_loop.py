"""praisonaiagents.utils.background_loop: loaded on demand, exit hook on first use."""

import asyncio
import subprocess
import sys

from praisonaiagents.utils import background_loop


def test_import_praisonaiagents_does_not_load_it():
    code = "import sys, praisonaiagents; print('praisonaiagents.utils.background_loop' in sys.modules)"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=50)
    assert done.stdout.split()[-1:] == ["False"], done.stderr


def test_exit_hook_is_registered_at_the_first_start_and_only_when_asked(monkeypatch):
    hooks = []
    monkeypatch.setattr(background_loop.atexit, "register", hooks.append)
    shared = background_loop.AsyncBridge(close_at_exit=True)
    owned = background_loop.AsyncBridge()
    assert hooks == []
    try:
        for bridge in (shared, owned):
            bridge.get()
            bridge.shutdown()
            bridge.get()
        assert hooks == [shared.shutdown]
    finally:
        shared.shutdown()
        owned.shutdown()
