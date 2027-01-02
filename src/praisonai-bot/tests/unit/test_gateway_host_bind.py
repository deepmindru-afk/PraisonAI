"""``serve ui-gateway`` asks for a token on a bind other than loopback."""

import os

import pytest

from praisonai_bot.integration import host_app
from praisonai_bot.integration.gateway_host import run_integrated_gateway

TOKEN = "ui-gateway-test-token-0123456789"
DATA_ROUTES = ["/api/agents", "/api/sessions", "/api/config"]


@pytest.fixture
def gateway(monkeypatch, tmp_path):
    """Run the gateway up to ``serve()`` and hand the app to ``probe``."""
    pytest.importorskip("praisonai.gateway")  # AIUIGateway needs the wrapper
    server = pytest.importorskip("praisonaiui.server")
    import uvicorn
    from praisonaiui.features._gateway_ref import set_gateway
    from starlette.testclient import TestClient

    for name in ("GATEWAY_AUTH_TOKEN", "AIUI_URL_TOKEN", "AIUI_REQUIRE_TOKEN", "AUTH_ENFORCE"):
        monkeypatch.setenv(name, "")  # recorded, so teardown removes what a run sets
        monkeypatch.delenv(name)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("AIUI_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(host_app, "setup_bridges", lambda: None)

    def run(probe=None, **kwargs):
        served = []

        async def serve(self, sockets=None):
            served.append(probe(TestClient(self.config.app)) if probe else None)

        monkeypatch.setattr(uvicorn.Server, "serve", serve)
        host_app.reset_configuration()
        run_integrated_gateway(**kwargs)
        assert len(served) == 1
        return served[0]

    try:
        yield run
    finally:
        host_app.reset_configuration()
        server.reset_state()
        set_gateway(None)


def _statuses(client, headers=None):
    return [client.get(route, headers=headers).status_code for route in DATA_ROUTES]


def _websocket_opens(client, url="/ws"):
    from starlette.websockets import WebSocketDisconnect

    try:
        with client.websocket_connect(url):
            return True
    except WebSocketDisconnect:
        return False


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.0.2.10", ""])
def test_network_bind_without_a_token_does_not_start(gateway, host):
    with pytest.raises(ValueError, match="GATEWAY_AUTH_TOKEN"):
        gateway(host=host)
    assert not host_app.is_configured()


def test_network_bind_with_a_placeholder_token_does_not_start(gateway, monkeypatch):
    from praisonaiagents.gateway.protocols import WeakGatewaySecretError

    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", "changeme")
    with pytest.raises(WeakGatewaySecretError, match="GATEWAY_AUTH_TOKEN"):
        gateway(host="0.0.0.0")


@pytest.mark.parametrize("variable", ["GATEWAY_AUTH_TOKEN", "AIUI_URL_TOKEN"])
def test_network_bind_asks_every_caller_for_the_token(gateway, monkeypatch, variable):
    monkeypatch.setenv(variable, TOKEN)
    bearer = {"Authorization": f"Bearer {TOKEN}"}

    def probe(client):
        assert _statuses(client) == [401, 401, 401]
        assert not _websocket_opens(client)
        assert client.get("/health").status_code == 200
        assert _statuses(client, bearer) == [200, 200, 200]
        assert _websocket_opens(client, f"/ws?token={TOKEN}")

    gateway(probe, host="0.0.0.0")


def test_network_bind_with_sign_in_config_starts_without_a_token(gateway):
    gateway(
        lambda client: _statuses(client) == [401, 401, 401] or pytest.fail("open routes"),
        host="0.0.0.0",
        ui_config={"auth": {"requireAuth": True}},
    )


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
def test_loopback_bind_needs_no_token(gateway, host):
    def probe(client):
        assert _statuses(client) == [200, 200, 200]
        assert _websocket_opens(client)

    gateway(probe, host=host)



def test_network_bind_does_not_change_auth_defaults_for_the_next_gateway(gateway, monkeypatch):
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", TOKEN)
    config = {"auth": {"allowSignup": False}}
    gateway(host="0.0.0.0", ui_config=config)

    assert "AIUI_REQUIRE_TOKEN" not in os.environ
    assert config == {"auth": {"allowSignup": False}}

    def probe(client):
        assert _statuses(client) == [200, 200, 200]

    gateway(probe, host="127.0.0.1")
