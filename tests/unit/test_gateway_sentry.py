"""Gateway Sentry init: deployment opt-in, stdio never instruments.

The wiring tests inject a fake ``sentry_sdk`` module into ``sys.modules`` so
they run without the dependency. The last one needs the real SDK (the
``sentry`` extra, installed in CI): option validation lives inside the SDK's
``Client``, which a mocked ``init`` never reaches.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import textwrap
import types
from unittest import mock

import pytest

from nimbus_mcp import __version__
from nimbus_mcp.observability import init_gateway_sentry


def _install_fake_sentry_sdk() -> types.ModuleType:
    module = types.ModuleType("sentry_sdk")
    module.init = mock.Mock(name="sentry_sdk.init")
    sys.modules["sentry_sdk"] = module
    return module


def test_no_dsn_is_a_silent_no_op(monkeypatch) -> None:
    monkeypatch.delenv("SENTRY_DSN", raising=False)
    assert init_gateway_sentry() is False


def test_missing_sdk_is_a_silent_no_op(monkeypatch) -> None:
    monkeypatch.setenv("SENTRY_DSN", "https://key@o0.ingest.sentry.io/1")
    monkeypatch.setitem(sys.modules, "sentry_sdk", None)  # ImportError on import
    assert init_gateway_sentry() is False


def test_dsn_initializes_sdk_with_gateway_defaults(monkeypatch) -> None:
    fake = _install_fake_sentry_sdk()
    monkeypatch.setenv("SENTRY_DSN", "https://key@o0.ingest.sentry.io/1")
    monkeypatch.delenv("SENTRY_ENVIRONMENT", raising=False)
    monkeypatch.delenv("SENTRY_TRACES_SAMPLE_RATE", raising=False)
    try:
        assert init_gateway_sentry() is True
    finally:
        del sys.modules["sentry_sdk"]
    fake.init.assert_called_once()
    kwargs = fake.init.call_args.kwargs
    assert kwargs["dsn"] == "https://key@o0.ingest.sentry.io/1"
    assert kwargs["environment"] == "production"
    assert kwargs["release"].startswith("nimbus-mcp@")
    assert kwargs["send_default_pii"] is False
    assert kwargs["traces_sample_rate"] == 0.0


def test_expected_gateway_conditions_are_ignored(monkeypatch) -> None:
    """Fly auto-stop SIGINTs the gateway on every idle cycle (the escaping
    KeyboardInterrupt is a normal shutdown), and tokenless hosted calls raise
    SetupRequired guidance — neither is a Sentry error."""
    fake = _install_fake_sentry_sdk()
    monkeypatch.setenv("SENTRY_DSN", "https://key@o0.ingest.sentry.io/1")
    try:
        assert init_gateway_sentry() is True
    finally:
        del sys.modules["sentry_sdk"]
    kwargs = fake.init.call_args.kwargs
    assert KeyboardInterrupt in kwargs["ignore_errors"]

    from nimbus_mcp.errors import McpToolError
    from nimbus_mcp.setup_mode import SetupRequired

    assert SetupRequired in kwargs["ignore_errors"]
    # Agent-facing tool failures (bad arguments, rejected calls) are the tool
    # result, not gateway defects. FastMCP logs them at error.
    assert McpToolError in kwargs["ignore_errors"]


def test_sdk_rejecting_the_options_is_a_logged_no_op(monkeypatch, caplog) -> None:
    """A sentry-sdk major that drops an option raises from init(). Telemetry
    is optional, so the gateway must still come up — and say why it is dark."""
    fake = _install_fake_sentry_sdk()
    fake.init.side_effect = TypeError("Unknown option 'send_default_pii'")
    monkeypatch.setenv("SENTRY_DSN", "https://key@o0.ingest.sentry.io/1")
    try:
        with caplog.at_level(logging.ERROR, logger="nimbus_mcp.observability"):
            assert init_gateway_sentry() is False
    finally:
        del sys.modules["sentry_sdk"]
    assert "Sentry" in caplog.text and "uninstrumented" in caplog.text
    assert "Unknown option 'send_default_pii'" in caplog.text


def test_installed_sdk_accepts_the_gateway_options() -> None:
    """init() runs against the SDK that is actually installed. A subprocess
    keeps the SDK's integrations (logging, excepthook, worker threads) out of
    the test process; the DSN points at a name that does not resolve, and no
    event is captured, so nothing leaves the machine."""
    pytest.importorskip("sentry_sdk")

    script = textwrap.dedent(
        """
        import json

        import sentry_sdk

        from nimbus_mcp.observability import init_gateway_sentry

        enabled = init_gateway_sentry()
        client = sentry_sdk.get_client()
        result = {"enabled": enabled}
        if client is not None:
            result.update(
                active=bool(client.is_active()),
                release=client.options["release"],
                environment=client.options["environment"],
                traces_sample_rate=client.options["traces_sample_rate"],
            )
            client.close(timeout=5)
        print("NIMBUS_SENTRY_PROBE " + json.dumps(result))
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env={
            **os.environ,
            "SENTRY_DSN": "https://public@sentry.invalid/1",
            "SENTRY_ENVIRONMENT": "test",
            "SENTRY_TRACES_SAMPLE_RATE": "0",
        },
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Traceback" not in proc.stderr, proc.stderr
    (line,) = [row for row in proc.stdout.splitlines() if row.startswith("NIMBUS_SENTRY_PROBE ")]
    assert json.loads(line.split(" ", 1)[1]) == {
        "enabled": True,
        "active": True,
        "release": f"nimbus-mcp@{__version__}",
        "environment": "test",
        "traces_sample_rate": 0.0,
    }
