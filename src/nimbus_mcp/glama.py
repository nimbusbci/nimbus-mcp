"""Glama connector verification claims for hosted gateways.

Glama (https://glama.ai) verifies connector/server ownership by probing:
    https://<domain>/.well-known/glama.json

The claim must be served publicly over HTTPS and return valid JSON with:
    {
      "$schema": "https://glama.ai/mcp/schemas/connector.json",
      "claim": "glama_claim_..."
    }
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fastmcp import FastMCP

DEFAULT_GLAMA_CLAIM: dict[str, str] = {
    "$schema": "https://glama.ai/mcp/schemas/connector.json",
    "claim": "glama_claim_uYD6sgeNYst1uprhYGW5_VKIPrI2BX7O",
}

GLAMA_WELL_KNOWN_PATHS = (
    "/.well-known/glama.json",
    "/.well-known/glama.json/",
    "/glama.json",
)


def load_glama_claim() -> dict[str, str]:
    """Load claim from glama.json file if available, otherwise return default."""
    candidate = Path(__file__).resolve().parent.parent.parent / "glama.json"
    if candidate.is_file():
        try:
            with candidate.open("r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict) and "claim" in data:
                    return data
        except Exception:
            pass
    return DEFAULT_GLAMA_CLAIM


def register_glama_claim(mcp: FastMCP) -> None:
    """Register public HTTP endpoints for Glama connector claim verification."""
    from starlette.responses import JSONResponse, Response

    claim_payload = load_glama_claim()

    async def _glama_claim_endpoint(request: Any) -> Response:
        method = getattr(request, "method", "GET").upper()
        if method == "OPTIONS":
            return Response(
                status_code=204,
                headers={
                    "Access-Control-Allow-Origin": "*",
                    "Access-Control-Allow-Methods": "GET, HEAD, OPTIONS",
                    "Access-Control-Allow-Headers": "*",
                },
            )
        return JSONResponse(
            claim_payload,
            headers={
                "Access-Control-Allow-Origin": "*",
                "Cache-Control": "public, max-age=3600",
            },
        )

    for path in GLAMA_WELL_KNOWN_PATHS:
        mcp.custom_route(path, methods=["GET", "HEAD", "OPTIONS"])(_glama_claim_endpoint)
