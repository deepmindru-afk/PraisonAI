"""Durable store for the outgoing messages of custom channels.

Built-in channels store their replies themselves. A channel built on
``BasePlatformAdapter`` has the ``delivery_backend`` seam instead, and
:func:`attach_delivery_backend` fills it with an :class:`OutboundQueue`.
"""

from __future__ import annotations

import hashlib
import logging
import weakref
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Optional, Tuple, Union

from ._chunk import _calculate_length
from ._delivery import _annotate_recovered_payload
from ._outbox import OutboundQueue
from ._resilience import _outbox_managed_send

logger = logging.getLogger(__name__)

# One queue per file while an adapter uses it: opening the file again treats the
# rows that are being sent as left by a crash, and they would be sent twice.
_open_queues: "weakref.WeakValueDictionary[Path, AdapterOutbox]" = weakref.WeakValueDictionary()


class AdapterOutbox(OutboundQueue):
    """The :class:`OutboundQueue` behind ``BasePlatformAdapter.delivery_backend``."""

    def __init__(
        self, path: Union[str, Path], *, max_length: int = 0, length_unit: str = "codepoints",
    ) -> None:
        super().__init__(path)
        self.max_length = max_length
        self.length_unit = length_unit

    async def enqueue(
        self,
        idempotency_key: str,
        target: str,
        payload: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Store a message that the caller sends now; ``""`` declines it."""
        if _outbox_managed_send.get():
            return ""  # the sender has already stored this message
        # Claimed at once, so that a drain at the same time cannot send it too.
        key, _ = await self._enqueue_for_send(idempotency_key, target, payload, metadata)
        return key

    async def drain(
        self, sender: Callable[..., Awaitable[bool]], limit: Optional[int] = None, **kwargs: Any,
    ) -> Tuple[int, int]:
        kwargs.setdefault("recovery_annotator", self._annotate)
        return await super().drain(sender, limit, **kwargs)

    def _annotate(self, entry: Any, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Add the duplicate note, unless a full message would then be too long."""
        labelled = _annotate_recovered_payload(entry, payload)
        content = labelled.get("content")
        if (
            self.max_length
            and isinstance(content, str)
            and _calculate_length(content, self.length_unit) > self.max_length
        ):
            return payload
        return labelled


def attach_delivery_backend(adapter: Any, platform: str, account: Optional[str]) -> None:
    """Give a custom ``BasePlatformAdapter`` a durable store for what it sends.

    Each ``account`` (the bot token or account name) has its own file, named
    with a hash of it. An adapter is left alone when it already has a backend or
    stores its messages in another way, and when its channel sets
    ``outbound_resilience.enabled: false``.
    """
    try:
        from praisonaiagents.bots import BasePlatformAdapter

        # The default ``False`` skips a core without the attribute.
        if (
            not isinstance(adapter, BasePlatformAdapter)
            or getattr(adapter, "delivery_backend", False) is not None
        ):
            return
        cls = type(adapter)
        if (
            cls.drain_outbox is not BasePlatformAdapter.drain_outbox
            or hasattr(cls, "_ensure_outbound_resilience")  # OutboundResilienceMixin
            or hasattr(cls, "setup_durable_delivery")  # DurableAdapterMixin
        ):
            return  # two stores would send a message twice
        resilience = getattr(getattr(adapter, "config", None), "outbound_resilience", None)
        if resilience is not None and not getattr(resilience, "enabled", True):
            return

        from ._session import resolve_durable_store_dir

        digest = hashlib.sha256((account or "").encode("utf-8", "surrogatepass")).hexdigest()[:16]
        path = resolve_durable_store_dir(platform) / digest / "outbound_queue.sqlite"
        queue = _open_queues.get(path)
        if queue is None:
            caps = adapter.capabilities
            queue = _open_queues[path] = AdapterOutbox(
                path,
                max_length=adapter.max_message_length,
                length_unit=getattr(caps, "length_unit", "codepoints"),
            )
        adapter.delivery_backend = queue
    except Exception as e:
        logger.error(
            "Could not open the store for outgoing messages of '%s' (%s); "
            "they are kept in memory only",
            platform, type(e).__name__,
        )
