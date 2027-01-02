"""The approval routes follow the ``agents`` list of an operator grant."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

pytest.importorskip("starlette")
pytest.importorskip("uvicorn")

from praisonaiagents.gateway.config import GatewayConfig
from praisonai_bot.gateway.exec_approval import ExecApprovalManager
from praisonai_bot.gateway.server import WebSocketGateway


LIMITED = "test-limited-operator-token"
FULL = "test-full-operator-token"
PENDING = "/api/approval/pending"
RESOLVE = "/api/approval/resolve"
ALLOW_LIST = "/api/approval/allow-list"


def run(monkeypatch, tmp_path, scenario, agents):
    """Run ``scenario`` on a gateway with ``agents`` (id -> name)."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("ALLOW_LOOPBACK_BYPASS", "false")
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", FULL)
    manager = ExecApprovalManager(durable=False)
    monkeypatch.setattr("praisonai_bot.gateway.exec_approval.get_exec_approval_manager", lambda: manager)
    monkeypatch.setattr("praisonai_bot.gateway.port_utils.check_port_available", lambda *a: (True, None))
    lock = SimpleNamespace(acquire_lock=Mock(return_value=True), release_lock=Mock())
    monkeypatch.setattr("praisonai_bot.gateway.port_utils.GatewayPIDLock", lambda **kw: lock)
    server = SimpleNamespace(serve=AsyncMock(), should_exit=False)

    def capture_server(config):
        server.app = config.app
        return server

    monkeypatch.setattr("uvicorn.Server", capture_server)

    async def main():
        config = GatewayConfig(auth_token=FULL, auth_scopes={
            FULL: ["approvals", "read"],
            LIMITED: {"scopes": ["approvals", "read"], "agents": ["support"]},
        })
        gateway = WebSocketGateway(config=config)
        for agent_id, name in agents.items():
            gateway.register_agent(SimpleNamespace(name=name), agent_id=agent_id)
        await gateway.start()

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server.app), base_url="http://gateway",
        ) as client:
            async def call(method, path, token=LIMITED, **body):
                return await client.request(
                    method, path, json=body or None, headers={"Authorization": f"Bearer {token}"},
                )

            await scenario(call, manager)

    asyncio.run(main())


async def listed(call, token=LIMITED):
    response = await call("GET", PENDING, token)
    assert response.status_code == 200
    return [p["agent_name"] for p in response.json()["pending"]]


@pytest.mark.parametrize("name", ["support", "Support Desk"])
def test_limited_operator_lists_and_answers_its_agents_only(monkeypatch, tmp_path, name):
    async def scenario(call, manager):
        own, own_future = await manager.register(tool_name="send", arguments={}, agent_name=name)
        other, other_future = await manager.register(tool_name="send", arguments={}, agent_name="finance")
        await manager.register(tool_name="send", arguments={}, agent_name="helper")
        await manager.register(tool_name="send", arguments={})

        assert await listed(call) == [name]
        assert await listed(call, FULL) == [name, "finance", "helper", ""]

        refused = await call("POST", RESOLVE, request_id=other, approved=True)
        assert refused.status_code == 404
        assert not other_future.done()

        assert (await call("POST", RESOLVE, request_id=own, approved=True)).status_code == 200
        assert (await own_future).approved is True
        assert (await call("POST", RESOLVE, FULL, request_id=other, approved=False)).status_code == 200
        assert (await other_future).approved is False

    run(monkeypatch, tmp_path, scenario, {"support": name, "finance": "finance"})


def test_name_shared_with_an_unlisted_agent_is_not_covered(monkeypatch, tmp_path):
    async def scenario(call, manager):
        request_id, future = await manager.register(tool_name="send", arguments={}, agent_name="desk")

        assert await listed(call) == []
        assert (await call("POST", RESOLVE, request_id=request_id, approved=True)).status_code == 404
        assert not future.done()
        assert (await call("POST", ALLOW_LIST, tool_name="send", agent_id="desk")).status_code == 403

    run(monkeypatch, tmp_path, scenario, {"support": "desk", "finance": "desk"})


def test_limited_operator_allow_always_is_for_the_agent(monkeypatch, tmp_path):
    async def scenario(call, manager):
        request_id, future = await manager.register(tool_name="send", arguments={}, agent_name="support")
        answer = {"request_id": request_id, "approved": True, "allow_always": True}

        wide = await call("POST", RESOLVE, scope_to_agent=False, **answer)
        assert wide.status_code == 403
        assert not future.done()
        assert manager.allowlist.list_scoped() == []

        assert (await call("POST", RESOLVE, **answer)).status_code == 200
        assert (await future).approved is True
        assert [g["agent_id"] for g in manager.allowlist.list_scoped()] == ["support"]

    run(monkeypatch, tmp_path, scenario, {"support": "support"})


def test_limited_operator_allow_list_is_for_its_agents(monkeypatch, tmp_path):
    async def scenario(call, manager):
        manager.allowlist.add("read_notes")
        manager.allowlist.add_scoped(agent_id="finance", tool_name="pay")

        for method in ("POST", "DELETE"):
            assert (await call(method, ALLOW_LIST, tool_name="pay")).status_code == 403
            assert (await call(method, ALLOW_LIST, tool_name="pay", agent_id="finance")).status_code == 403
        assert manager.allowlist.list_scoped(agent_id="finance")

        assert (await call("POST", ALLOW_LIST, tool_name="send", agent_id="support")).status_code == 200
        grants = (await call("GET", ALLOW_LIST)).json()["grants"]
        assert sorted(g["agent_id"] for g in grants) == ["*", "support"]
        everything = (await call("GET", ALLOW_LIST, FULL)).json()["grants"]
        assert sorted(g["agent_id"] for g in everything) == ["*", "finance", "support"]

        assert (await call("DELETE", ALLOW_LIST, tool_name="send", agent_id="support")).status_code == 200
        assert (await call("POST", ALLOW_LIST, FULL, tool_name="send")).status_code == 200
        assert (await call("DELETE", ALLOW_LIST, FULL, tool_name="pay", agent_id="finance")).status_code == 200

    run(monkeypatch, tmp_path, scenario, {"support": "support", "finance": "finance"})
