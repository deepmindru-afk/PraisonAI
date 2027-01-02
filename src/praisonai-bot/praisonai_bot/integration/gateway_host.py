"""Pattern C — integrated AIUIGateway launcher."""

from __future__ import annotations

import asyncio
import os
from typing import Any, Optional


def _network_bind_ui_config(host: str, ui_config: dict[str, Any]) -> dict[str, Any]:
    """Require a token or sign-in for this gateway on a network bind."""
    from praisonaiagents.agent.launch_security import require_bind_token
    from praisonaiagents.gateway.protocols import assert_gateway_secret_strong, is_loopback

    auth = ui_config.get("auth") or {}
    if is_loopback(host) or auth.get("requireAuth") or auth.get("require_auth"):
        return ui_config
    # The same variables, in the same order, as the token check of the UI app.
    token = os.environ.get("AIUI_URL_TOKEN") or os.environ.get("GATEWAY_AUTH_TOKEN") or ""
    require_bind_token(host, token.strip(), server="serve ui-gateway", hint="Set GATEWAY_AUTH_TOKEN")
    assert_gateway_secret_strong(token, field="GATEWAY_AUTH_TOKEN")
    return {**ui_config, "auth": {**auth, "requireToken": True}}


async def _run_integrated_gateway_async(
    *,
    port: int = 8765,
    host: str = "127.0.0.1",
    static_dir: Optional[str] = None,
    ui_config: Optional[dict[str, Any]] = None,
    **configure_kwargs: Any,
) -> None:
    """Start ``AIUIGateway`` after ``configure_host()`` (Pattern B/C parity)."""
    ui_config = _network_bind_ui_config(host, ui_config or {})
    from praisonai_bot.integration.host_app import configure_host
    from praisonaiui.integration import AIUIGateway

    configure_host(**configure_kwargs)
    gateway = AIUIGateway(
        host=host,
        port=port,
        static_dir=static_dir,
        ui_config=ui_config,
    )
    # start() sets a new provider that knows only the agents of the gateway, so
    # the agents of configure_host() must be registered here too.
    agents = configure_kwargs.get("agents") or []
    names = [getattr(agent, "name", None) or getattr(agent, "agent_id", None) or "agent" for agent in agents]
    reserved = set(names)
    registered = set()
    for agent, name in zip(agents, names):
        agent_id = name
        if agent_id in registered:
            # Keep the first use of each existing name and reserve names that appear later.
            suffix = 2
            while f"{name}-{suffix}" in reserved or f"{name}-{suffix}" in registered:
                suffix += 1
            agent_id = f"{name}-{suffix}"
        gateway.register_agent(agent, agent_id=agent_id)
        registered.add(agent_id)
    await gateway.start()


def run_integrated_gateway(
    *,
    port: int = 8765,
    host: str = "127.0.0.1",
    static_dir: Optional[str] = None,
    ui_config: Optional[dict[str, Any]] = None,
    **configure_kwargs: Any,
) -> None:
    """Sync wrapper for integrated gateway (for CLI usage)."""
    asyncio.run(_run_integrated_gateway_async(
        port=port,
        host=host,
        static_dir=static_dir,
        ui_config=ui_config,
        **configure_kwargs
    ))


# Alias for backward compatibility
async def run_integrated_gateway_async(**kwargs) -> None:
    """Async version (for direct usage)."""
    await _run_integrated_gateway_async(**kwargs)
