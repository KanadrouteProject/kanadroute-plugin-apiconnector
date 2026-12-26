"""Unit tests for APIConnector credential import and export."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from kanadroute_sdk import AccountContext, PluginManifest

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = str((PLUGIN_ROOT / "src").resolve())
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from apiconnector_plugin.plugin import APIConnectorPlugin  # noqa: E402


def _make_plugin() -> APIConnectorPlugin:
    manifest = PluginManifest.from_toml_file(PLUGIN_ROOT / "plugin.toml")
    return APIConnectorPlugin(manifest)


async def test_apiconnector_export_import_round_trip() -> None:
    plugin = _make_plugin()
    acc = AccountContext(
        id="api-acc-1234",
        plugin_id="apiconnector",
        external_uid="upstream-1",
        region="default",
        alias="测试上游",
        kind="pat",
        concurrency_limit=4,
        secrets={
            "api_key": "sk-test-secret",
            "base_url": "https://api.example.com/v1",
            "protocol": "anthropic",
            "models": ["claude-3-7-sonnet"],
        },
        state={"protocol": "anthropic", "base_url": "https://api.example.com/v1", "models": ["claude-3-7-sonnet"]},
    )
    exported = await plugin.export_account(acc)
    bundles = await plugin.import_account("apiconnector_json", {"raw_text": exported.content.decode("utf-8")})
    assert len(bundles) == 1
    b = bundles[0]
    assert b.external_uid == "upstream-1"
    assert b.alias == "测试上游"
    assert b.concurrency_limit == 4
    assert b.secrets["api_key"] == "sk-test-secret"
    assert b.secrets["protocol"] == "anthropic"
    assert b.secrets["models"] == ["claude-3-7-sonnet"]


async def test_apiconnector_batch_and_validation() -> None:
    plugin = _make_plugin()
    bundles = await plugin.import_account(
        "apiconnector_json",
        {
            "files": [
                {
                    "filename": "one.json",
                    "data": {"alias": "One", "base_url": "https://o1.example/v1", "protocol": "openai_chat", "api_key": "k1"},
                },
                {
                    "filename": "two.json",
                    "content": json.dumps([
                        {"alias": "Two", "base_url": "https://o2.example/v1", "protocol": "openai_responses", "api_key": "k2"}
                    ]),
                },
            ]
        },
    )
    assert [b.alias for b in bundles] == ["One", "Two"]

    with pytest.raises(ValueError, match="api_key"):
        await plugin.import_account(
            "apiconnector_json",
            {"data": {"base_url": "https://o.example/v1", "protocol": "openai_chat"}},
        )

    with pytest.raises(ValueError, match="协议类型"):
        await plugin.import_account(
            "apiconnector_json",
            {"data": {"base_url": "https://o.example/v1", "protocol": "invalid", "api_key": "k"}},
        )
