"""A custom ``BasePlatformAdapter`` channel keeps its outgoing messages (#7077)."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path

import pytest
from praisonai_bot.bots import _registry
from praisonai_bot.bots._adapter_backend import AdapterOutbox, attach_delivery_backend
from praisonai_bot.bots._delivery import RECOVERED_PREFIX
from praisonai_bot.bots._durable_adapter import DurableAdapterMixin
from praisonai_bot.bots._outbound_resilience import OutboundResilienceMixin
from praisonai_bot.bots._resilience import _outbox_managed_send
from praisonai_bot.bots.bot import Bot
from praisonaiagents.bots import (
    BasePlatformAdapter,
    BotConfig,
    PlatformCapabilities,
    SendResult,
)

TOKEN = "123456:secret-bot-token"


class ChatAdapter(BasePlatformAdapter):
    capabilities = PlatformCapabilities(max_message_length=200)
    retry_base_delay = 0

    def __init__(self, token="", agent=None, config=None, **kwargs):
        self.token = token
        self.config = config
        self.sent = []
        self.failing = False

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        return True

    async def disconnect(self) -> None:
        pass

    async def send(self, chat_id, content, *, reply_to=None, metadata=None):
        if self.failing:
            return SendResult(ok=False, chat_id=chat_id, error="timeout")
        self.sent.append((chat_id, content))
        return SendResult(ok=True, message_id=str(len(self.sent)), chat_id=chat_id)

    async def get_chat_info(self, chat_id):
        return {"id": chat_id}


class _Dies(ChatAdapter):
    async def send(self, chat_id, content, *, reply_to=None, metadata=None):
        os._exit(17)


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    return tmp_path


@pytest.fixture
def platform(monkeypatch):
    """``platform(cls)`` makes *cls* the adapter of the channel type ``mychat``."""
    real = _registry.resolve_adapter

    def use(cls):
        monkeypatch.setattr(
            _registry, "resolve_adapter",
            lambda name: cls if name == "mychat" else real(name),
        )

    use(ChatAdapter)
    return use


def build(token=TOKEN, **kwargs):
    return Bot("mychat", token=token, **kwargs)._build_adapter()


def files(home):
    return sorted(home.glob("state/mychat/*/outbound_queue.sqlite"))


def _send_and_die():
    _registry.resolve_adapter = lambda name: _Dies
    asyncio.run(build().deliver("42", "the answer"))


def test_message_of_a_stopped_process_is_sent_once_after_a_restart(
    platform, home, advance_time,
):
    here = Path(__file__)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(here.parent), *sys.path]))
    child = subprocess.run(
        [sys.executable, "-c", f"import {here.stem} as t; t._send_and_die()"],
        env=env, cwd=home, capture_output=True, timeout=90, check=False,
    )
    assert child.returncode == 17, child.stderr.decode()

    adapter = build()
    advance_time(60)
    assert asyncio.run(adapter.drain_outbox()) == (1, 0)
    assert adapter.sent == [("42", RECOVERED_PREFIX + "the answer")]
    assert asyncio.run(adapter.drain_outbox()) == (0, 0)


def test_a_full_message_is_recovered_without_the_note(platform, home):
    queue = build().delivery_backend

    def annotate(text):
        return queue._annotate(None, {"content": text})["content"]

    assert annotate("short") == RECOVERED_PREFIX + "short"
    assert annotate("x" * 200) == "x" * 200


def test_two_accounts_use_two_files_and_no_path_names_them(platform, home):
    first, second = build(), build("another-token")
    for adapter in (first, second):
        adapter.failing = True
        assert asyncio.run(adapter.deliver("42", "hi")).queued

    assert len(files(home)) == 2
    assert first.delivery_backend.size() == second.delivery_backend.size() == 1
    assert not any(TOKEN in str(p) or "another-token" in str(p) for p in home.rglob("*"))


def test_rebuilding_a_channel_does_not_send_a_message_in_flight(platform, home):
    """A second adapter of the account must not take the row for a crashed send."""

    async def run():
        sending, release = asyncio.Event(), asyncio.Event()

        class Slow(ChatAdapter):
            async def send(self, chat_id, content, **kwargs):
                sending.set()
                await release.wait()
                return await super().send(chat_id, content, **kwargs)

        platform(Slow)
        old = build()
        delivery = asyncio.create_task(old.deliver("42", "hi"))
        await sending.wait()
        platform(ChatAdapter)
        new = build()
        assert await new.drain_outbox() == (0, 0)
        release.set()
        await delivery
        return old.sent + new.sent

    assert asyncio.run(run()) == [("42", "hi")]


def test_a_gateway_managed_send_is_not_stored_again(platform, home):
    adapter = build()
    adapter.failing = True

    async def send():
        _outbox_managed_send.set(True)
        return await adapter.deliver("42", "hi")

    result = asyncio.run(send())
    assert not result.ok and not result.queued
    assert adapter.delivery_backend.size() == 0


@pytest.mark.parametrize("name", ["telegram", "slack", "discord", "whatsapp", "email"])
def test_built_in_adapters_are_untouched(name, home):
    try:
        adapter = Bot(name, token="t")._build_adapter()
    except ImportError:
        pytest.skip(f"{name} library is not installed")
    assert getattr(adapter, "delivery_backend", None) is None
    assert not list(home.glob("state/*/*/outbound_queue.sqlite"))


def test_the_gateway_builds_a_channel_with_the_same_store(platform, home):
    from praisonai_bot.gateway.server import WebSocketGateway

    adapter = WebSocketGateway()._build_channel_adapter(
        "mychat", TOKEN, None, BotConfig(token=TOKEN), {},
    )
    assert isinstance(adapter.delivery_backend, AdapterOutbox)
    assert adapter.delivery_backend is build().delivery_backend


def test_the_gateway_start_sends_stored_messages(platform, home, advance_time, monkeypatch):
    from praisonai_bot.gateway.server import WebSocketGateway

    adapter = build()
    adapter.failing = True
    asyncio.run(adapter.deliver("42", "hi"))
    adapter.failing = False
    advance_time(60)

    async def run():
        real = asyncio.sleep
        monkeypatch.setattr(asyncio, "sleep", lambda seconds, *a: real(0))
        WebSocketGateway()._schedule_outbound_recovery(adapter)
        await asyncio.gather(*(asyncio.all_tasks() - {asyncio.current_task()}))

    asyncio.run(run())
    assert adapter.sent == [("42", "hi")]


def test_an_adapter_keeps_its_own_backend(platform, home):
    own = object()

    class Own(ChatAdapter):
        delivery_backend = own

    platform(Own)
    assert build().delivery_backend is own
    assert not files(home)


class _OwnDrain(ChatAdapter):
    async def drain_outbox(self):
        return 0, 0


class _Parks(OutboundResilienceMixin, ChatAdapter):
    pass


class _Durable(ChatAdapter, DurableAdapterMixin):
    pass


@pytest.mark.parametrize("cls", [_OwnDrain, _Parks, _Durable])
def test_an_adapter_that_stores_messages_another_way_gets_no_second_store(
    cls, platform, home,
):
    platform(cls)
    assert build().delivery_backend is None
    assert not files(home)


def test_outbound_resilience_can_be_turned_off(platform, home):
    assert build(outbound_resilience={"enabled": False}).delivery_backend is None
    assert not files(home)


def test_a_store_that_cannot_be_opened_is_logged_without_the_account(home, caplog):
    (home / "state").write_text("not a directory")
    adapter = ChatAdapter()
    attach_delivery_backend(adapter, "mychat", TOKEN)
    assert adapter.delivery_backend is None
    assert "kept in memory only" in caplog.text
    assert TOKEN not in caplog.text
