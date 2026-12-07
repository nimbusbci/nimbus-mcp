"""Gateway public-host aliases: a custom domain advertises itself, not the canonical URL.

The hosted app is assembled exactly as ``serve()`` does (OAuth provider +
``serve_middleware``) and is then reached through different ``Host`` headers.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import time
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from starlette.testclient import TestClient

from nimbus_mcp.config import McpConfig
from nimbus_mcp.hosted import HeaderCredentialClient
from nimbus_mcp.oauth import NimbusOAuthProvider
from nimbus_mcp.product_telemetry import Telemetry
from nimbus_mcp.public_hosts import (
    ALIASES_ENV,
    HostAliasMiddleware,
    PublicHostAliasError,
    public_host_aliases_from_env,
)
from nimbus_mcp.server import build_server, serve_middleware

SECRET = "unit-gateway-secret-0123456789abcdef0123456789"
GW = "https://gw.test"
ALIAS = "https://mcp.example.com"
PRM = "/.well-known/oauth-protected-resource"
ASM = "/.well-known/oauth-authorization-server"
_LIST = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
# Token-less discovery is open (test_open_discovery.py): a tool call is what gets challenged.
_CALL = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "x"}}
_ACCEPT = {"Accept": "application/json, text/event-stream"}
BODY = b'{"issuer":"https://gw.test/","authorization_endpoint":"https://gw.test/authorize"}'
CHALLENGE = (
    b'Bearer error="invalid_token", '
    b'resource_metadata="https://gw.test/.well-known/oauth-protected-resource/mcp"'
)
ALIASED = {"mcp.example.com": b"https://mcp.example.com"}


def _b64(obj: object) -> str:
    return base64.urlsafe_b64encode(json.dumps(obj).encode()).decode().rstrip("=")


def _token() -> str:
    payload = {"sub": "user_1", "exp": int(time.time()) + 3600}
    return "nimb_" + f"{_b64({'alg': 'HS256'})}.{_b64(payload)}.sig"


class FakeBackend:
    """Just enough of the backend for sign-in: client registry + token check."""

    def __init__(self) -> None:
        self.clients: dict[str, dict] = {}

    def __call__(self, req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/mcp/oauth/clients" and req.method == "POST":
            body = json.loads(req.content)
            self.clients[body["clientId"]] = body["clientInfo"]
            return httpx.Response(200, json={"ok": True, **body})
        if req.url.path.startswith("/api/mcp/oauth/clients/"):
            cid = req.url.path.rsplit("/", 1)[1]
            return httpx.Response(200, json={"clientId": cid, "clientInfo": self.clients[cid]})
        if req.url.path == "/api/me/profile":
            return httpx.Response(200, json={"userId": "user_1"})
        return httpx.Response(404)


def _client(aliases: str | None = None, host: str = GW) -> TestClient:
    """The hosted app exactly as ``serve()`` assembles it, reached as ``host``."""
    backend = FakeBackend()
    provider = NimbusOAuthProvider(
        base_url=GW,
        backend_url="http://backend.test",
        studio_url="http://studio.test",
        gateway_secret=SECRET,
        transport=httpx.MockTransport(backend),
    )
    base = McpConfig(api_url="http://backend.test", mcp_key="", export_dir=Path("/tmp/nx"))
    server = build_server(
        HeaderCredentialClient(base), product_telemetry=Telemetry.disabled(), auth=provider
    )
    env = {} if aliases is None else {ALIASES_ENV: aliases}
    app = server.http_app(path="/mcp", middleware=serve_middleware(provider, env))
    return TestClient(app, base_url=host)


def _oauth_surface(c: TestClient) -> list[tuple[int, str | None, str]]:
    """(status, WWW-Authenticate, body) of the 401 challenge and the three documents."""
    challenge = c.post("/mcp", json=_CALL, headers=_ACCEPT)
    out = [(challenge.status_code, challenge.headers.get("www-authenticate"), challenge.text)]
    for path in (PRM, f"{PRM}/mcp", ASM):
        r = c.get(path)
        out.append((r.status_code, r.headers.get("www-authenticate"), r.text))
    return out


# ── the real hosted app ──────────────────────────────────────────────────────


def test_alias_host_advertises_itself():
    with _client(ALIAS, host=ALIAS) as c:
        challenge = c.post("/mcp", json=_CALL, headers=_ACCEPT)
        assert challenge.status_code == 401
        assert f'resource_metadata="{ALIAS}{PRM}/mcp"' in challenge.headers["www-authenticate"]
        for path in (PRM, f"{PRM}/mcp"):
            prm = c.get(path)
            assert prm.status_code == 200
            assert prm.json()["resource"] == f"{ALIAS}/mcp"
            assert prm.json()["authorization_servers"] == [f"{ALIAS}/"]
        asm = c.get(ASM).json()
        assert asm["issuer"] == f"{ALIAS}/"
        assert asm["authorization_endpoint"] == f"{ALIAS}/authorize"
        assert asm["token_endpoint"] == f"{ALIAS}/token"
        assert asm["registration_endpoint"] == f"{ALIAS}/register"
        for path in (PRM, f"{PRM}/mcp", ASM):
            doc = c.get(path)
            assert "gw.test" not in doc.text
            assert int(doc.headers["content-length"]) == len(doc.content)


def test_without_the_setting_an_alias_host_still_advertises_the_canonical_url():
    """The bare-CNAME case: reachable, but a client's resource check rejects the sign-in."""
    with _client(None, host=ALIAS) as c:
        assert c.get(PRM).json()["resource"] == f"{GW}/mcp"
        challenge = c.post("/mcp", json=_CALL, headers=_ACCEPT)
        assert f'resource_metadata="{GW}{PRM}/mcp"' in challenge.headers["www-authenticate"]


def test_canonical_host_is_untouched_by_the_alias_config():
    """The original URL serves byte-for-byte what it served before the alias existed."""
    with _client(None) as before, _client(ALIAS) as after:
        baseline = _oauth_surface(before)
        assert baseline == _oauth_surface(after)
    assert f'resource_metadata="{GW}{PRM}/mcp"' in baseline[0][1]
    assert "https://gw.test" in baseline[1][2] and "https://gw.test" in baseline[3][2]


def test_unknown_host_is_not_rewritten():
    """Only allow-listed hosts get their own origin; a forged Host gets the canonical URLs."""
    with _client(ALIAS, host="https://evil.example.net") as c:
        assert "gw.test" in _oauth_surface(c)[0][1]
        assert c.get(PRM).json()["resource"] == f"{GW}/mcp"


@pytest.mark.parametrize("host", ["MCP.Example.com", "mcp.example.com:443"])
def test_alias_match_ignores_case_and_default_port(host):
    with _client(ALIAS, host=ALIAS) as c:
        prm = c.get(PRM, headers={"host": host})
        assert prm.json()["resource"] == f"{ALIAS}/mcp"


def test_alias_host_still_serves_token_carrying_requests():
    """The rewriter must not disturb the MCP endpoint itself (initialize → tools/list)."""
    auth = {**_ACCEPT, "Authorization": f"Bearer {_token()}"}
    with _client(ALIAS, host=ALIAS) as c:
        init = c.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 0,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "unit", "version": "0"},
                },
            },
            headers=auth,
        )
        assert init.status_code == 200, init.text
        resp = c.post(
            "/mcp", json=_LIST, headers={**auth, "mcp-session-id": init.headers["mcp-session-id"]}
        )
        assert resp.status_code == 200, resp.text
        assert '"tools"' in resp.text


def test_sign_in_flow_through_the_alias_host():
    """Discovery → dynamic registration → authorize all work on the alias host."""
    with _client(ALIAS, host=ALIAS) as c:
        assert c.get(PRM).json()["authorization_servers"] == [f"{ALIAS}/"]
        reg = c.post(
            "/register",
            json={
                "client_name": "Claude",
                "redirect_uris": ["http://127.0.0.1:9/cb"],
                "grant_types": ["authorization_code"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
        )
        assert reg.status_code == 201, reg.text
        resp = c.get(
            "/authorize",
            params={
                "response_type": "code",
                "client_id": reg.json()["client_id"],
                "redirect_uri": "http://127.0.0.1:9/cb",
                "code_challenge": "a" * 43,
                "state": "st",
                # RFC 8707: the client names the server it is connecting to.
                "resource": f"{ALIAS}/mcp",
            },
            follow_redirects=False,
        )
        assert resp.status_code == 302, resp.text
    parts = urlsplit(resp.headers["location"])
    assert f"{parts.scheme}://{parts.netloc}{parts.path}" == "http://studio.test/mcp/authorize"
    payload = parse_qs(parts.query)["request"][0].split(".")[1]
    claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    assert claims["res"] == f"{ALIAS}/mcp"


# ── configuration ────────────────────────────────────────────────────────────


def test_several_aliases_and_the_canonical_one_listed_again():
    aliases = public_host_aliases_from_env(
        {ALIASES_ENV: f"{ALIAS}, https://api.example.org  {GW}"}, base_url=GW
    )
    assert aliases is not None
    assert aliases.canonical == GW.encode()
    assert dict(aliases.origins) == {
        "mcp.example.com": b"https://mcp.example.com",
        "api.example.org": b"https://api.example.org",
    }
    assert aliases.origin_for("api.example.org:443") == b"https://api.example.org"
    assert aliases.origin_for("gw.test") is None
    assert aliases.origin_for("") is None


def test_nothing_to_do():
    assert public_host_aliases_from_env({}, base_url=GW) is None
    assert public_host_aliases_from_env({ALIASES_ENV: " , "}, base_url=GW) is None
    # Only the canonical origin listed: no rewrite is needed.
    assert public_host_aliases_from_env({ALIASES_ENV: GW}, base_url=GW) is None


@pytest.mark.parametrize(
    "value",
    [
        "mcp.example.com",
        "ftp://mcp.example.com",
        "https://",
        "https://mcp.example.com/prefix",
        "https://mcp.example.com?x=1",
        "https://u:p@mcp.example.com",
        "https://mcp.example.com:port",
    ],
)
def test_malformed_alias_fails_fast(value):
    with pytest.raises(PublicHostAliasError, match=ALIASES_ENV) as err:
        public_host_aliases_from_env({ALIASES_ENV: f"{ALIAS}, {value}"}, base_url=GW)
    assert value in str(err.value)  # the good entry listed first does not mask the bad one


def test_malformed_canonical_url_is_named_too():
    with pytest.raises(PublicHostAliasError, match="NIMBUS_MCP_PUBLIC_URL "):
        public_host_aliases_from_env({ALIASES_ENV: ALIAS}, base_url="ftp://gw.test")


def test_cli_serve_reports_a_malformed_alias_as_a_config_error(monkeypatch, capsys):
    """One line and exit 1, no traceback — the rule the CLI already applies to its port."""
    from nimbus_mcp import server as server_module
    from nimbus_mcp.cli import cmd_serve

    def refuse(**_kwargs):
        raise PublicHostAliasError("boom")

    monkeypatch.setattr(server_module, "serve", refuse)
    assert cmd_serve(argparse.Namespace(host=None, port=None, path=None)) == 1
    assert capsys.readouterr().out.strip() == "nimbus-mcp serve: boom."


def test_non_default_port_is_part_of_the_alias():
    aliases = public_host_aliases_from_env({ALIASES_ENV: "http://localhost:8080"}, base_url=GW)
    assert aliases is not None
    assert aliases.origin_for("localhost:8080") == b"http://localhost:8080"
    assert aliases.origin_for("localhost") is None


def test_serve_middleware_wiring(caplog):
    assert len(serve_middleware(None, {})) == 2
    with caplog.at_level(logging.WARNING, logger="nimbus_mcp.server"):
        assert len(serve_middleware(None, {ALIASES_ENV: ALIAS})) == 2
    assert ALIASES_ENV in caplog.text  # ignored while OAuth is off

    provider = NimbusOAuthProvider(
        base_url=GW,
        backend_url="http://backend.test",
        studio_url="http://studio.test",
        gateway_secret=SECRET,
        transport=httpx.MockTransport(FakeBackend()),
    )
    assert len(serve_middleware(provider, {})) == 2
    stack = serve_middleware(provider, {ALIASES_ENV: ALIAS})
    assert [m.cls for m in stack[1:]] == [m.cls for m in serve_middleware(None, {})]
    assert stack[0].cls is HostAliasMiddleware
    assert dict(stack[0].kwargs["aliases"].origins) == ALIASED
    assert stack[0].kwargs["aliases"].canonical == GW.encode()


# ── the middleware alone, against a scripted app ─────────────────────────────


def _echo_app(body: bytes, *, chunks: int = 1, challenge: bytes | None = None):
    async def app(scope, receive, send):
        headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ]
        if challenge is not None:
            headers.append((b"www-authenticate", challenge))
        await send({"type": "http.response.start", "status": 200, "headers": headers})
        size = max(1, -(-len(body) // chunks))
        pieces = [body[i : i + size] for i in range(0, len(body), size)] or [b""]
        for i, piece in enumerate(pieces):
            await send(
                {"type": "http.response.body", "body": piece, "more_body": i < len(pieces) - 1}
            )

    return app


async def _pass(app, *, host: str, path: str = PRM, method: str = "GET", base_url: str = GW):
    aliases = public_host_aliases_from_env({ALIASES_ENV: ALIAS}, base_url=base_url)
    assert aliases is not None
    sent: list[dict] = []

    async def receive():
        return {"type": "http.request"}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": method, "path": path, "headers": [(b"host", host.encode())]}
    await HostAliasMiddleware(app, aliases=aliases)(scope, receive, send)
    return sent


async def test_discovery_document_is_joined_rewritten_and_remeasured():
    sent = await _pass(_echo_app(BODY, chunks=3), host="mcp.example.com")
    rewritten = BODY.replace(b"https://gw.test/", b"https://mcp.example.com/")
    assert [m["type"] for m in sent] == ["http.response.start", "http.response.body"]
    assert sent[1]["body"] == rewritten and sent[1]["more_body"] is False
    headers = dict(sent[0]["headers"])
    assert headers[b"content-length"] == str(len(rewritten)).encode()
    assert headers[b"content-type"] == b"application/json"
    assert sent[0]["status"] == 200


async def test_other_responses_only_get_the_challenge_rewritten():
    """Tool output and everything else outside /.well-known/ is passed through verbatim."""
    sent = await _pass(
        _echo_app(BODY, challenge=CHALLENGE), host="mcp.example.com", path="/mcp", method="POST"
    )
    headers = dict(sent[0]["headers"])
    assert headers[b"www-authenticate"] == CHALLENGE.replace(
        b"https://gw.test/", b"https://mcp.example.com/"
    )
    assert headers[b"content-length"] == str(len(BODY)).encode()
    assert sent[1]["body"] == BODY


async def test_non_alias_hosts_are_untouched():
    half = (len(BODY) + 1) // 2
    for host in ("gw.test", "gw.test.evil", "evil.example.net", ""):
        sent = await _pass(_echo_app(BODY, chunks=2, challenge=CHALLENGE), host=host)
        assert dict(sent[0]["headers"])[b"www-authenticate"] == CHALLENGE
        assert [m["body"] for m in sent[1:]] == [BODY[:half], BODY[half:]]  # not re-chunked


async def test_non_http_scopes_are_passed_through():
    seen: list[dict] = []

    async def app(scope, receive, send):
        seen.append(scope)

    aliases = public_host_aliases_from_env({ALIASES_ENV: ALIAS}, base_url=GW)
    await HostAliasMiddleware(app, aliases=aliases)({"type": "lifespan"}, None, None)
    assert [s["type"] for s in seen] == ["lifespan"]


async def test_only_the_canonical_origin_as_a_url_prefix_is_swapped():
    """Never a bare string replace: ``gw.test.evil`` and free text stay as they are."""
    body = b'{"a":"https://gw.test/x","b":"https://gw.test.evil/x","c":"see gw.test"}'
    sent = await _pass(_echo_app(body), host="mcp.example.com")
    assert sent[1]["body"] == (
        b'{"a":"https://mcp.example.com/x","b":"https://gw.test.evil/x","c":"see gw.test"}'
    )


async def test_canonical_base_url_may_carry_a_path_prefix():
    body = b'{"issuer":"https://gw.test/prefix/"}'
    sent = await _pass(_echo_app(body), host="mcp.example.com", base_url="https://gw.test/prefix")
    assert sent[1]["body"] == b'{"issuer":"https://mcp.example.com/prefix/"}'
