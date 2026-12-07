"""Open discovery on the hosted gateway: token-less discovery is served, tool calls are not.

FastMCP wraps ``/mcp`` with its own bearer gate, so building the gateway with a
:class:`NimbusOAuthProvider` installs that gate as
:class:`OpenDiscoveryRequireAuthMiddleware`. Directories and registries check a
connector by opening an MCP connection and listing its tools without a token.
Production served them this way from 2026-11-06, then stopped on 2026-12-02
when the next clean build did not contain the change (Glama marked the
connector unhealthy within the hour).
"""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path

import httpx
import pytest
from starlette.testclient import TestClient

from nimbus_mcp.config import McpConfig
from nimbus_mcp.hosted import HeaderCredentialClient
from nimbus_mcp.oauth import (
    _OPEN_DISCOVERY_MAX_BODY_BYTES,
    NimbusOAuthProvider,
    OpenDiscoveryRequireAuthMiddleware,
    install_open_discovery_auth_patch,
    uninstall_open_discovery_auth_patch,
)
from nimbus_mcp.product_telemetry import Telemetry
from nimbus_mcp.public_hosts import ALIASES_ENV
from nimbus_mcp.server import build_server, serve_middleware

SECRET = "unit-gateway-secret-0123456789abcdef0123456789"
GW = "https://gw.test"
ALIAS = "https://mcp.example.com"
ACCEPT = {"Accept": "application/json, text/event-stream"}
INIT = {
    "jsonrpc": "2.0",
    "id": 0,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "registry-check", "version": "0"},
    },
}
INITIALIZED = {"jsonrpc": "2.0", "method": "notifications/initialized"}
LIST = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
CALL = {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "x"}}


def _b64(obj: object) -> str:
    return base64.urlsafe_b64encode(json.dumps(obj).encode()).decode().rstrip("=")


def _token() -> str:
    payload = {"sub": "user_1", "exp": int(time.time()) + 3600}
    return "nimb_" + f"{_b64({'alg': 'HS256'})}.{_b64(payload)}.sig"


class FakeBackend:
    """Just enough of the backend for a token check; records what was asked."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def __call__(self, req: httpx.Request) -> httpx.Response:
        self.calls.append(f"{req.method} {req.url.path}")
        if req.url.path == "/api/me/profile":
            return httpx.Response(200, json={"userId": "user_1"})
        return httpx.Response(404)


def _base() -> McpConfig:
    return McpConfig(api_url="http://backend.test", mcp_key="", export_dir=Path("/tmp/nx"))


def _provider(backend: FakeBackend) -> NimbusOAuthProvider:
    return NimbusOAuthProvider(
        base_url=GW,
        backend_url="http://backend.test",
        studio_url="http://studio.test",
        gateway_secret=SECRET,
        transport=httpx.MockTransport(backend),
    )


def _client(
    backend: FakeBackend | None = None, aliases: str | None = None, host: str = GW
) -> tuple[TestClient, FakeBackend]:
    """The hosted app exactly as ``serve()`` assembles it, and its backend."""
    backend = backend or FakeBackend()
    provider = _provider(backend)
    server = build_server(
        HeaderCredentialClient(_base()), product_telemetry=Telemetry.disabled(), auth=provider
    )
    env = {} if aliases is None else {ALIASES_ENV: aliases}
    app = server.http_app(path="/mcp", middleware=serve_middleware(provider, env))
    return TestClient(app, base_url=host), backend


# ── the real hosted app ──────────────────────────────────────────────────────


def test_the_mcp_endpoint_is_gated_by_open_discovery():
    """FastMCP picks the gate up by name when it assembles the app: pin it there."""
    client, _ = _client()
    route = next(r for r in client.app.routes if getattr(r, "path", None) == "/mcp")
    assert isinstance(route.app, OpenDiscoveryRequireAuthMiddleware)


def test_a_token_less_client_opens_a_session_and_lists_the_catalogue():
    client, backend = _client()
    with client as c:
        init = c.post("/mcp", json=INIT, headers=ACCEPT)
        assert init.status_code == 200, init.text
        session = {**ACCEPT, "mcp-session-id": init.headers["mcp-session-id"]}
        assert c.post("/mcp", json=INITIALIZED, headers=session).status_code == 202
        listed = c.post("/mcp", json=LIST, headers=session)
        assert listed.status_code == 200 and '"tools"' in listed.text
        ping = c.post("/mcp", json={"jsonrpc": "2.0", "id": 3, "method": "ping"}, headers=session)
        assert ping.status_code == 200
        for request_id, method in enumerate(("prompts/list", "resources/list"), start=4):
            listing = c.post("/mcp", json={"jsonrpc": "2.0", "id": request_id, "method": method},
                             headers=session)
            assert listing.status_code == 200, listing.text
    assert backend.calls == []  # nothing here needed the backend


def test_a_token_less_tool_call_is_challenged_before_any_tool_runs():
    client, backend = _client(FakeBackend())
    with client as c:
        init = c.post("/mcp", json=INIT, headers=ACCEPT)
        session = {**ACCEPT, "mcp-session-id": init.headers["mcp-session-id"]}
        # On the anonymous session and without one: the answer is the sign-in challenge.
        for headers in (session, ACCEPT):
            call = c.post("/mcp", json=CALL, headers=headers)
            assert call.status_code == 401
            assert 'resource_metadata="' in call.headers["www-authenticate"]
            # Missing credentials, not a rejected one: this is what starts sign-in.
            assert "error=" not in call.headers["www-authenticate"]
    assert backend.calls == []


def test_the_stream_and_session_delete_stay_behind_the_token():
    with _client()[0] as c:
        init = c.post("/mcp", json=INIT, headers=ACCEPT)
        session = {**ACCEPT, "mcp-session-id": init.headers["mcp-session-id"]}
        assert c.get("/mcp", headers=session).status_code == 401
        assert c.delete("/mcp", headers=session).status_code == 401


@pytest.mark.parametrize(
    "body",
    [
        b"",
        b"not json",
        b"[]",
        b"null",
        b'{"method":["tools/list"]}',
        b'{"method":"tools/call"}',
        b'{"method":"resources/read","params":{"uri":"file:///etc/passwd"}}',
        b'[{"method":"tools/list"}]',
        b'[{"method":"tools/list"},{"method":"tools/call"}]',
    ],
)
def test_anything_but_discovery_is_challenged(body):
    with _client()[0] as c:
        resp = c.post("/mcp", content=body, headers={**ACCEPT, "Content-Type": "application/json"})
        assert resp.status_code == 401, resp.text


@pytest.mark.parametrize("header", ["Authorization", "X-Nimbus-Token"])
def test_an_invalid_token_is_rejected_not_treated_as_a_probe(header):
    value = "Bearer nimb_bogus" if header == "Authorization" else "nimb_bogus"
    with _client()[0] as c:
        for payload in (INIT, LIST, CALL):
            resp = c.post("/mcp", json=payload, headers={**ACCEPT, header: value})
            assert resp.status_code == 401
            assert 'error="invalid_token"' in resp.headers["www-authenticate"]


def test_a_valid_token_still_passes_the_gate_for_tool_calls():
    auth = {**ACCEPT, "Authorization": f"Bearer {_token()}"}
    with _client()[0] as c:
        init = c.post("/mcp", json=INIT, headers=auth)
        assert init.status_code == 200, init.text
        # Reaching the tool layer at all is the point: it answers "no such tool".
        unknown = {**CALL, "params": {"name": "no.such_tool"}}
        resp = c.post(
            "/mcp", json=unknown, headers={**auth, "mcp-session-id": init.headers["mcp-session-id"]}
        )
        assert resp.status_code == 200 and "no.such_tool" in resp.text, resp.text


def test_the_alias_host_serves_discovery_and_advertises_itself_in_its_challenge():
    client, _ = _client(aliases=ALIAS, host=ALIAS)
    with client as c:
        init = c.post("/mcp", json=INIT, headers=ACCEPT)
        assert init.status_code == 200, init.text
        call = c.post(
            "/mcp", json=CALL, headers={**ACCEPT, "mcp-session-id": init.headers["mcp-session-id"]}
        )
        assert call.status_code == 401
        assert f'resource_metadata="{ALIAS}/.well-known/oauth-protected-resource/mcp"' in (
            call.headers["www-authenticate"]
        )


# ── install / uninstall ─────────────────────────────────────────────────────


def test_install_is_idempotent_and_the_gate_is_strict_without_it():
    import fastmcp.server.auth.middleware as auth_middleware
    import fastmcp.server.http as fastmcp_http

    strict = (auth_middleware.RequireAuthMiddleware, fastmcp_http.RequireAuthMiddleware)
    server = build_server(  # building the provider installs the patch
        HeaderCredentialClient(_base()), product_telemetry=Telemetry.disabled(), auth=_provider(
            FakeBackend()
        )
    )
    for module in (auth_middleware, fastmcp_http):
        assert module.RequireAuthMiddleware is OpenDiscoveryRequireAuthMiddleware
    install_open_discovery_auth_patch()  # a second gateway in the same process
    assert fastmcp_http.RequireAuthMiddleware is OpenDiscoveryRequireAuthMiddleware

    uninstall_open_discovery_auth_patch()
    assert (auth_middleware.RequireAuthMiddleware, fastmcp_http.RequireAuthMiddleware) == strict
    # The very same server, assembled without the patch, is FastMCP's gate again.
    with TestClient(server.http_app(path="/mcp"), base_url=GW) as c:
        assert c.post("/mcp", json=INIT, headers=ACCEPT).status_code == 401


# ── the gate alone, over a scripted request ─────────────────────────────────


def _scope(method: str = "POST", headers: list[tuple[bytes, bytes]] = ()) -> dict:
    return {"type": "http", "method": method, "path": "/mcp", "headers": list(headers)}


async def _through_gate(scope: dict, receive, endpoint) -> tuple[list[dict], list[dict]]:
    """Drive the gate alone: what it sent, and what the wrapped app then read."""
    sent: list[dict] = []
    read: list[dict] = []

    async def send(message):
        sent.append(message)

    async def app(_scope, _receive, _send):
        if endpoint is None:
            read.append({"type": "endpoint ran"})
            return
        while True:
            message = await _receive()
            read.append(message)
            if message["type"] == "http.disconnect":
                return

    await OpenDiscoveryRequireAuthMiddleware(app, [])(scope, receive, send)
    return sent, read


def _scripted(messages: list[dict]):
    """A ``receive`` yielding ``messages``, then reporting a disconnect."""
    pulls = []

    async def receive():
        pulls.append(len(pulls))
        if len(pulls) <= len(messages):
            return messages[len(pulls) - 1]
        return {"type": "http.disconnect"}

    return receive, pulls


def _status(sent: list[dict]) -> int:
    assert [message["type"] for message in sent] == ["http.response.start", "http.response.body"]
    return sent[0]["status"]


async def test_a_chunked_discovery_body_reaches_the_endpoint_intact():
    chunks = [b'{"jsonrpc":"2.0","id":1,', b'"method":"tools/list"}']
    receive, _ = _scripted(
        [
            {"type": "http.request", "body": chunks[0], "more_body": True},
            {"type": "http.request", "body": chunks[1], "more_body": False},
        ]
    )
    sent, read = await _through_gate(_scope(), receive, endpoint=True)
    assert sent == []
    assert [m["body"] for m in read[:2]] == chunks
    assert read[2] == {"type": "http.disconnect"}  # the real receive takes over again


async def test_a_body_at_the_cap_is_still_inspected():
    body = json.dumps(LIST).encode().ljust(_OPEN_DISCOVERY_MAX_BODY_BYTES, b" ")
    receive, _ = _scripted([{"type": "http.request", "body": body, "more_body": False}])
    sent, read = await _through_gate(_scope(), receive, endpoint=None)
    assert sent == [] and read == [{"type": "endpoint ran"}]


async def test_a_body_over_the_cap_is_challenged_without_reading_it_all():
    chunk = b" " * 8192
    pulls = 0

    async def endless():
        nonlocal pulls
        pulls += 1
        return {"type": "http.request", "body": chunk, "more_body": True}

    sent, read = await _through_gate(_scope(), endless, endpoint=None)
    assert _status(sent) == 401
    assert read == []
    assert pulls == _OPEN_DISCOVERY_MAX_BODY_BYTES // len(chunk) + 1


async def test_a_client_that_disconnects_mid_body_is_not_served():
    receive, _ = _scripted(
        [
            {"type": "http.request", "body": b'{"method":"tools/', "more_body": True},
            {"type": "http.disconnect"},
        ]
    )
    sent, read = await _through_gate(_scope(), receive, endpoint=None)
    assert _status(sent) == 401 and read == []


async def test_only_a_token_less_post_has_its_body_read():
    receive, pulls = _scripted([{"type": "http.request", "body": b"", "more_body": False}])
    with_token = _scope(headers=[(b"authorization", b"Bearer nimb_bogus")])
    sent, read = await _through_gate(with_token, receive, endpoint=None)
    assert _status(sent) == 401 and read == [] and pulls == []
    assert b'error="invalid_token"' in dict(sent[0]["headers"])[b"www-authenticate"]
    for method in ("GET", "DELETE", "PUT"):
        sent, read = await _through_gate(_scope(method), receive, endpoint=None)
        assert _status(sent) == 401 and read == [] and pulls == []
