"""Unit tests for Glama connector verification endpoint."""

from __future__ import annotations

import httpx
from starlette.testclient import TestClient

from nimbus_mcp.client import NullClient
from nimbus_mcp.glama import DEFAULT_GLAMA_CLAIM
from nimbus_mcp.oauth import NimbusOAuthProvider
from nimbus_mcp.product_telemetry import Telemetry
from nimbus_mcp.server import build_server


def test_glama_claim_public_endpoint_unauthenticated():
    server = build_server(NullClient(), product_telemetry=Telemetry.disabled())
    app = server.http_app(path="/mcp")
    client = TestClient(app)

    # 1. GET /.well-known/glama.json
    res = client.get("/.well-known/glama.json")
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("application/json")
    assert res.headers.get("access-control-allow-origin") == "*"
    assert res.json() == {
        "$schema": "https://glama.ai/mcp/schemas/connector.json",
        "claim": "glama_claim_uYD6sgeNYst1uprhYGW5_VKIPrI2BX7O",
    }

    # 2. Trailing slash works
    res_slash = client.get("/.well-known/glama.json/")
    assert res_slash.status_code == 200
    assert res_slash.json() == res.json()

    # 3. Root fallback works
    res_root = client.get("/glama.json")
    assert res_root.status_code == 200
    assert res_root.json() == res.json()

    # 4. HEAD request works
    res_head = client.head("/.well-known/glama.json")
    assert res_head.status_code == 200
    assert res_head.headers["content-type"].startswith("application/json")

    # 5. OPTIONS request works
    res_options = client.options("/.well-known/glama.json")
    assert res_options.status_code == 204
    assert res_options.headers.get("access-control-allow-origin") == "*"


def test_glama_claim_accessible_when_oauth_enabled():
    provider = NimbusOAuthProvider(
        base_url="https://gw.test",
        backend_url="https://backend.test",
        studio_url="https://studio.test",
        gateway_secret="01234567890123456789012345678901",
        transport=httpx.MockTransport(lambda req: httpx.Response(404)),
    )
    server = build_server(
        NullClient(), product_telemetry=Telemetry.disabled(), auth=provider
    )
    app = server.http_app(path="/mcp")
    client = TestClient(app, base_url="https://gw.test")

    # The MCP endpoint challenges what is not open discovery (401 challenge)
    res_mcp = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "x"}},
        headers={"Accept": "application/json, text/event-stream"},
    )
    assert res_mcp.status_code == 401

    # But /.well-known/glama.json is completely public
    res_glama = client.get("/.well-known/glama.json")
    assert res_glama.status_code == 200
    assert res_glama.json() == DEFAULT_GLAMA_CLAIM
