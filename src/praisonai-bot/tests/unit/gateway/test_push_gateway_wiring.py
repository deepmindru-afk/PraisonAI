"""The gateway connects the push managers when ``push.enabled`` is set (Issue #6935)."""

import asyncio
import json
import socket
import subprocess
import sys

import pytest
from praisonai_bot.gateway.server import WebSocketGateway
from praisonaiagents.gateway import GatewayConfig
from praisonaiagents.gateway.config import DeliveryConfig, PresenceConfig, PushConfig

TOKEN = "push-wiring-test-token-0123456789"
PUSH_FRAMES = (
    "channel.create", "channel.subscribe", "channel.unsubscribe", "channel.publish",
    "channel.list", "presence.query", "presence.heartbeat", "message_ack", "message_nack",
)


@pytest.fixture(autouse=True)
def _temporary_home(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))


class _WS:
    def __init__(self):
        self.frames = []

    async def send_json(self, data):
        self.frames.append(data)

    async def close(self, code=None, reason=None):
        pass


def _gateway(*, push=True, backend="memory", presence=None, **config):
    push_config = PushConfig(
        enabled=push,
        delivery=DeliveryConfig(store_backend=backend),
        presence=presence or PresenceConfig(),
    )
    return WebSocketGateway(config=GatewayConfig(push=push_config, **config))


async def _send(gateway, client_id, frame):
    """One frame in; what the client got back."""
    ws = gateway._clients[client_id]
    seen = len(ws.frames)
    await gateway._handle_client_message(client_id, frame)
    await _flush(gateway)
    return ws.frames[seen:]


async def _flush(gateway):
    while any(conn._queue.qsize() for conn in gateway._client_conns.values()):
        await asyncio.sleep(0)
    await asyncio.sleep(0)


def _connect(gateway, *client_ids, scopes=None):
    for client_id in client_ids:
        gateway.add_client(client_id, _WS())
        if scopes is not None:
            gateway._client_scopes[client_id] = list(scopes)


def test_push_off_creates_and_imports_nothing():
    script = """
import asyncio, sys
from praisonaiagents.gateway import GatewayConfig
from praisonai_bot.gateway.server import WebSocketGateway

async def main():
    gateway = WebSocketGateway(config=GatewayConfig())
    gateway._start_push()
    for frame in ("channel.subscribe", "presence.heartbeat", "message_ack"):
        await gateway._handle_client_message("c1", {"type": frame})
    await gateway._forget_push_client("c1")
    await gateway._stop_push()
    assert gateway._channel_mgr is gateway._presence_mgr is gateway._delivery_mgr is None
    assert gateway._push_enabled is False
    assert not hasattr(gateway, "_presence_manager")
    assert "push" not in gateway.health()
    loaded = [name for name in sys.modules if ".gateway.push_" in name]
    assert not loaded, loaded

asyncio.run(main())
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=60)


@pytest.mark.asyncio
@pytest.mark.parametrize("frame_type", PUSH_FRAMES)
async def test_push_off_answers_as_for_an_unknown_type(frame_type):
    gateway = _gateway(push=False)
    gateway._start_push()
    _connect(gateway, "reader", scopes=["read"])
    _connect(gateway, "writer", scopes=["read", "write"])
    _connect(gateway, "admin", scopes=["admin"])

    for client_id in ("reader", "writer", "admin"):
        unknown = await _send(gateway, client_id, {"type": "no.such.frame"})
        assert await _send(gateway, client_id, {"type": frame_type}) == unknown


@pytest.mark.asyncio
async def test_push_on_creates_and_stops_the_managers():
    gateway = _gateway()
    gateway._start_push()
    managers = gateway._channel_mgr, gateway._presence_mgr, gateway._delivery_mgr
    assert all(managers) and gateway._push_enabled
    assert gateway._presence_manager is gateway._presence_mgr
    sweepers = [gateway._presence_mgr._sweeper_task, gateway._delivery_mgr._sweeper_task]
    gateway._start_push()  # a second start makes nothing new
    assert (gateway._channel_mgr, gateway._presence_mgr, gateway._delivery_mgr) == managers
    assert gateway.health()["push"] == {"enabled": True, "push_channels": 0, "online_clients": 0}

    await gateway._stop_push()
    await gateway._stop_push()

    assert all(task.done() for task in sweepers)
    assert gateway._channel_mgr is gateway._presence_mgr is gateway._delivery_mgr is None
    assert gateway._push_enabled is False


@pytest.mark.asyncio
async def test_subscribe_publish_and_ack():
    gateway = _gateway()
    gateway._start_push()
    _connect(gateway, "publisher", "subscriber", "other")
    try:
        await _send(gateway, "publisher", {"type": "channel.create", "channel": "alerts"})
        assert (await _send(gateway, "subscriber", {"type": "channel.subscribe", "channel": "alerts"})) == [
            {"type": "channel.subscribed", "channel": "alerts", "ok": True}
        ]
        assert (await _send(gateway, "publisher", {
            "type": "channel.publish", "channel": "alerts", "data": {"n": 1},
        })) == [{"type": "channel.published", "channel": "alerts", "delivered": 1}]

        event = gateway._clients["subscriber"].frames[-1]
        assert (event["type"], event["channel"], event["data"]) == ("channel_message", "alerts", {"n": 1})
        assert gateway._clients["other"].frames == []
        ack = {"type": "message_ack", "event_id": event["event_id"]}

        # Nobody else can acknowledge it, even by naming the subscriber.
        assert (await _send(gateway, "other", {**ack, "client_id": "subscriber"}))[0]["ok"] is False
        assert len(await gateway._delivery_mgr.get_unacknowledged("subscriber")) == 1

        assert (await _send(gateway, "subscriber", ack))[0]["ok"] is True
        assert await gateway._delivery_mgr.get_unacknowledged("subscriber") == []
    finally:
        await gateway._stop_push()


@pytest.mark.asyncio
async def test_read_cannot_create_or_publish():
    gateway = _gateway()
    gateway._start_push()
    _connect(gateway, "reader", scopes=["read"])
    gateway._channel_mgr.add_channel("alerts")
    try:
        for frame in (
            {"type": "channel.create", "channel": "mine"},
            {"type": "channel.publish", "channel": "alerts", "data": {}},
        ):
            reply = await _send(gateway, "reader", frame)
            assert (reply[0]["code"], reply[0]["required_scope"]) == ("insufficient_scope", "write")
        assert gateway._channel_mgr.list_channels() == ["alerts"]
        subscribed = await _send(gateway, "reader", {"type": "channel.subscribe", "channel": "alerts"})
        assert subscribed[0]["ok"] is True
    finally:
        await gateway._stop_push()


@pytest.mark.asyncio
@pytest.mark.parametrize("frame", [
    {"type": "channel.subscribe", "channel": ["a"]},
    {"type": "channel.unsubscribe", "channel": {"a": 1}},
    {"type": "channel.create", "channel": ""},
    {"type": "channel.create", "channel": "x" * 257},
    {"type": "channel.create", "channel": "a", "metadata": [1]},
    {"type": "channel.publish", "channel": "a", "data": "text"},
    {"type": "presence.heartbeat", "status": "buy this"},
    {"type": "presence.heartbeat", "status": ["online"]},
    {"type": "presence.heartbeat", "metadata": "text"},
    {"type": "presence.heartbeat", "metadata": {"a": "x" * 5000}},
    {"type": "presence.query", "channel": 7},
    {"type": "message_ack", "event_id": ["a"]},
    {"type": "message_nack", "event_id": {"a": 1}},
])
async def test_a_malformed_frame_is_refused(frame):
    gateway = _gateway()
    gateway._start_push()
    _connect(gateway, "c1")
    try:
        reply = await _send(gateway, "c1", frame)
        assert reply[0]["code"] == "invalid_frame"
        assert gateway._channel_mgr.list_channels() == []
        assert gateway._presence_mgr.get_all_presence() == []
    finally:
        await gateway._stop_push()


@pytest.mark.asyncio
async def test_presence_changes_are_not_kept_for_redelivery():
    gateway = _gateway()
    gateway._start_push()
    _connect(gateway, "a", "b")
    gateway._channel_mgr.add_channel("room")
    for client_id in ("a", "b"):
        gateway._channel_mgr.subscribe_client(client_id, "room")
    try:
        await _send(gateway, "a", {"type": "presence.heartbeat"})
        assert gateway._clients["b"].frames[-1]["type"] == "presence_join"
        assert await gateway._delivery_mgr.get_unacknowledged("b") == []
    finally:
        await gateway._stop_push()


@pytest.mark.asyncio
async def test_disabled_presence_tracks_nobody():
    gateway = _gateway(presence=PresenceConfig(enabled=False))
    gateway._start_push()
    _connect(gateway, "c1")
    try:
        await _send(gateway, "c1", {"type": "presence.heartbeat"})
        assert gateway._presence_mgr.get_all_presence() == []
    finally:
        await gateway._stop_push()


@pytest.mark.asyncio
async def test_health_counts_dead_letters():
    gateway = _gateway(backend="sqlite")
    gateway._start_push()
    try:
        assert gateway.health()["push"]["dead_letters"] == 0
        gateway._delivery_mgr._sqlite_store.put("e1", {}, 0.0, "c1")
        gateway._delivery_mgr._sqlite_store.mark_dead_letter("e1", "c1")
        assert gateway.health()["push"]["dead_letters"] == 1
    finally:
        await gateway._stop_push()


async def _receive(ws, frame_type):
    while True:
        frame = json.loads(await asyncio.wait_for(ws.recv(), 10))
        if frame.get("type") == frame_type:
            return frame


async def _until(condition):
    for _ in range(1000):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition not met")


@pytest.mark.asyncio
@pytest.mark.parametrize("frame_type", PUSH_FRAMES)
async def test_a_token_limited_to_agents_gets_no_push(frame_type):
    gateway = _gateway()
    gateway._start_push()
    _connect(gateway, "limited", scopes=["read", "write"])
    gateway._client_agents["limited"] = ["support"]

    frame = {"type": frame_type, "channel": "news", "event_id": "e1"}
    (reply,) = await _send(gateway, "limited", frame)

    assert reply["code"] == "forbidden"
    assert gateway._channel_mgr.list_channels() == []
    assert gateway._presence_mgr.get_all_presence() == []
    await gateway._stop_push()


@pytest.mark.asyncio
async def test_served_gateway_starts_forgets_a_client_and_stops():
    websockets = pytest.importorskip("websockets")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    gateway = _gateway(host="127.0.0.1", port=port, auth_token=TOKEN)
    serving = asyncio.create_task(gateway.start())
    try:
        await _until(lambda: gateway._server is not None and gateway._server.started)
        assert gateway._push_enabled
        sweepers = [gateway._presence_mgr._sweeper_task, gateway._delivery_mgr._sweeper_task]
        channels, presence, delivery = (
            gateway._channel_mgr, gateway._presence_mgr, gateway._delivery_mgr
        )
        url = f"ws://127.0.0.1:{port}/ws?token={TOKEN}"
        async with websockets.connect(url) as publisher:
            async with websockets.connect(url) as subscriber:
                await publisher.send(json.dumps({"type": "channel.create", "channel": "room"}))
                await _receive(publisher, "channel.created")
                await subscriber.send(json.dumps({"type": "channel.subscribe", "channel": "room"}))
                await _receive(subscriber, "channel.subscribed")
                await subscriber.send(json.dumps({"type": "presence.heartbeat"}))
                await _receive(subscriber, "presence.heartbeat_ack")
                await publisher.send(json.dumps({"type": "channel.publish", "channel": "room"}))
                await _receive(subscriber, "channel_message")
                (client_id,) = channels.get_subscribers("room")
                assert presence.get_presence(client_id)
                assert await delivery.get_unacknowledged(client_id)

            await _until(lambda: not channels.get_subscribers("room"))
            await _until(lambda: presence.get_presence(client_id) is None)
            assert await delivery.get_unacknowledged(client_id) == []
    finally:
        await gateway.stop(drain_timeout=0.1)
        await asyncio.wait_for(serving, 20)

    assert all(task.done() for task in sweepers)
    assert gateway._push_enabled is False
