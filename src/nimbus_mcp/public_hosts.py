"""Extra public hostnames for the hosted gateway (a custom domain in front of it).

``nimbus-mcp serve`` derives every OAuth URL from the one static public base
URL (``NIMBUS_MCP_PUBLIC_URL``): the issuer, the authorize / token / register
endpoints, the ``resource`` of the protected-resource metadata and the
``resource_metadata`` of the ``401`` challenge. A second hostname that reaches
the same deployment — a custom domain CNAME'd to the ``*.fly.dev`` one, say —
would answer on that host while advertising the canonical one, and MCP clients
refuse to sign in when the advertised resource is not the URL they connect to
(the official TypeScript SDK raises in ``selectResourceURL``). Token-carrying
requests work on any host either way; only the sign-in flow breaks.

``NIMBUS_MCP_PUBLIC_URL_ALIASES`` lists the extra origins. For a request whose
``Host`` is one of them, :class:`HostAliasMiddleware` swaps the canonical origin
for the requested one in the challenge header and in the ``/.well-known/``
discovery documents — what a first-party deployment on that host would serve.
Every other ``Host`` is passed through untouched, so the canonical URL and the
installs that use it keep working. Only allow-listed hosts are rewritten: a
forged ``Host`` gets the canonical URLs and nothing else.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

ALIASES_ENV = "NIMBUS_MCP_PUBLIC_URL_ALIASES"
_WELL_KNOWN_PREFIX = "/.well-known/"
_DEFAULT_PORTS = {"https": 443, "http": 80}
_DEFAULT_PORT_SUFFIX = re.compile(r":(?:80|443)$")


class PublicHostAliasError(ValueError):
    """An alias (or the canonical base URL) is not an absolute http(s) URL."""


@dataclass(frozen=True)
class PublicHostAliases:
    """Canonical origin of the gateway and the extra hosts with their origins."""

    canonical: bytes
    origins: Mapping[str, bytes]  # normalized Host header -> origin advertised for it

    def origin_for(self, host_header: str) -> bytes | None:
        return self.origins.get(_normalize_host(host_header))


def _origin(url: str, *, allow_path: bool = False) -> tuple[str, bytes]:
    """``(normalized host, origin)`` of an absolute http(s) URL.

    Aliases must be bare origins (scheme, host, optional port). The canonical
    base URL may carry a path prefix: only its origin is swapped, so an alias is
    expected to route that same prefix to this gateway.
    """
    parts = urlsplit(url)
    if parts.scheme not in _DEFAULT_PORTS or not parts.hostname:
        raise PublicHostAliasError(f"{url!r} is not an absolute http(s) URL")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise PublicHostAliasError(
            f"{url!r} must be a bare origin (no userinfo, query or fragment)"
        )
    if parts.path not in ("", "/") and not allow_path:
        raise PublicHostAliasError(f"{url!r} must be a bare origin (no path)")
    try:
        port = parts.port
    except ValueError as err:
        raise PublicHostAliasError(f"{url!r} has an invalid port") from err
    host = parts.hostname.lower()
    if ":" in host:  # IPv6 literal
        host = f"[{host}]"
    if port is not None and port != _DEFAULT_PORTS[parts.scheme]:
        host = f"{host}:{port}"
    return host, f"{parts.scheme}://{host}".encode("ascii")


def _normalize_host(host_header: str) -> str:
    """Fold a ``Host`` header to the alias key: lowercase, default port dropped."""
    host = host_header.strip().lower()
    if not host.startswith("["):
        host = _DEFAULT_PORT_SUFFIX.sub("", host)
    elif host.endswith("]:443") or host.endswith("]:80"):
        host = host[: host.rindex(":")]
    return host


def public_host_aliases_from_env(
    env: dict[str, str] | None = None, *, base_url: str
) -> PublicHostAliases | None:
    """Parse ``NIMBUS_MCP_PUBLIC_URL_ALIASES`` against the canonical ``base_url``.

    ``None`` when the variable is unset or lists nothing but the canonical
    origin; :class:`PublicHostAliasError` when an entry is not a bare origin
    (fail fast: the gateway would otherwise serve a half-configured alias).
    """
    e = env if env is not None else os.environ
    raw = (e.get(ALIASES_ENV) or "").strip()
    if not raw:
        return None
    try:
        _canonical_host, canonical = _origin(base_url, allow_path=True)
    except PublicHostAliasError as err:
        raise PublicHostAliasError(f"NIMBUS_MCP_PUBLIC_URL {err}") from err
    origins: dict[str, bytes] = {}
    for item in filter(None, re.split(r"[,\s]+", raw)):
        try:
            host, origin = _origin(item)
        except PublicHostAliasError as err:
            raise PublicHostAliasError(f"{ALIASES_ENV} entry {err}") from err
        if origin != canonical:
            origins[host] = origin
    return PublicHostAliases(canonical=canonical, origins=origins) if origins else None


class _OriginRewriter:
    """Per-request sender: canonical origin → the alias the request came in on."""

    def __init__(self, send: Any, canonical: bytes, alias: bytes) -> None:
        self._send = send
        # Origin followed by "/": the SDK prints it as ".../.well-known/…" and
        # as the trailing-slash issuer, never as a bare string.
        self._needle = canonical + b"/"
        self._replacement = alias + b"/"
        self._start: dict[str, Any] = {}
        self._body = b""

    def _header(self, name: bytes, value: bytes) -> bytes:
        if name.lower() == b"www-authenticate":
            return value.replace(self._needle, self._replacement)
        return value

    async def challenge_only(self, message: dict[str, Any]) -> None:
        if message["type"] == "http.response.start":
            message = {
                **message,
                "headers": [(k, self._header(k, v)) for k, v in message.get("headers", [])],
            }
        await self._send(message)

    async def discovery_document(self, message: dict[str, Any]) -> None:
        kind = message["type"]
        if kind == "http.response.start":
            self._start = dict(message)
            return
        if kind != "http.response.body":
            await self._send(message)  # pathsend / trailers: nothing of ours in there
            return
        self._body += message.get("body", b"")
        if message.get("more_body"):
            return
        body = self._body.replace(self._needle, self._replacement)
        headers = [
            (k, str(len(body)).encode() if k.lower() == b"content-length" else v)
            for k, v in self._start.get("headers", [])
        ]
        await self._send({**self._start, "headers": headers})
        await self._send({"type": "http.response.body", "body": body, "more_body": False})


def _host_header(scope: dict[str, Any]) -> str:
    for name, value in scope.get("headers") or ():
        if name == b"host":
            return value.decode("latin-1")
    return ""


class HostAliasMiddleware:
    """ASGI middleware: allow-listed ``Host`` values get their own origin advertised.

    Sits in the app's middleware stack (outside the routes), so it sees both the
    ``401``/``403`` challenges and the ``/.well-known/`` documents the OAuth
    routes emit. It is an ASGI class (``app`` as the only constructor argument
    besides keyword options), like the gateway's other ``serve`` middleware.
    """

    def __init__(self, app: Any, *, aliases: PublicHostAliases) -> None:
        self.app = app
        self._aliases = aliases

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        alias = self._aliases.origin_for(_host_header(scope))
        if alias is None:
            await self.app(scope, receive, send)
            return
        rewriter = _OriginRewriter(send, self._aliases.canonical, alias)
        if scope.get("method") in ("GET", "HEAD") and scope.get("path", "").startswith(
            _WELL_KNOWN_PREFIX
        ):
            await self.app(scope, receive, rewriter.discovery_document)
        else:
            await self.app(scope, receive, rewriter.challenge_only)
