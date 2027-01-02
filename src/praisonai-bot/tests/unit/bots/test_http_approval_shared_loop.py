"""The approval server lives on the bot's background loop from one ask to the next."""

import json
import socket
import threading
import time
import urllib.request

import pytest

pytest.importorskip("aiohttp")

from praisonaiagents.approval.protocols import ApprovalRequest

from praisonai_bot._async_bridge import run_sync
from praisonai_bot.bots._http_approval import HTTPApproval


def _ask_and_approve(approval, port):
    decisions = []
    asking = threading.Thread(
        target=lambda: decisions.append(approval.request_approval_sync(
            ApprovalRequest(tool_name="write_file", arguments={}, risk_level="high"))),
        daemon=True,
    )
    asking.start()
    deadline = time.monotonic() + 10
    while not approval._pending:
        assert time.monotonic() < deadline, "no approval is waiting"
        time.sleep(0.01)
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/approve/{next(iter(approval._pending))}/decide",
        data=json.dumps({"decision": "approve"}).encode(),
        headers={"Content-Type": "application/json"},
    )
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with direct.open(request, timeout=5) as response:
        assert response.status == 200
    asking.join(10)
    return decisions[0]


def test_a_second_ask_uses_the_server_of_the_first(monkeypatch):
    monkeypatch.delenv("HTTP_APPROVERS", raising=False)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    approval = HTTPApproval(port=port, timeout=20)
    try:
        assert _ask_and_approve(approval, port).approved
        server = approval._runner
        assert _ask_and_approve(approval, port).approved
        assert approval._runner is server
    finally:
        run_sync(approval.shutdown(), timeout=10)
