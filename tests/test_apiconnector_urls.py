"""APIConnector URL preparation tests across the three supported protocols."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

from kanadroute_sdk import AccountContext, CanonicalChatRequest, PluginManifest

PLUGIN_DIR = Path(__file__).resolve().parents[1]


def _load_plugin():
    pkg = str((PLUGIN_DIR / "src").resolve())
    if pkg not in sys.path:
        sys.path.insert(0, pkg)
    manifest = PluginManifest.from_toml_file(PLUGIN_DIR / "plugin.toml")
    mod_name, cls_name = manifest.entry_point.split(":", 1)
    cls = getattr(importlib.import_module(mod_name), cls_name)
    return cls(manifest)


async def test_apiconnector_prepares_three_protocol_urls() -> None:
    plugin = _load_plugin()
    assert plugin.manifest.id == "apiconnector"
    assert plugin.manifest.name == "APIConnector"

    req = CanonicalChatRequest(model="gpt-4o", messages=[{"role": "user", "content": "hi"}])
    for protocol, suffix in (
        ("openai_chat", "/chat/completions"),
        ("openai_responses", "/responses"),
        ("anthropic", "/messages"),
    ):
        acc = AccountContext(
            id="a1",
            plugin_id="apiconnector",
            region="default",
            secrets={"api_key": "sk-test", "base_url": "https://example.invalid/v1", "protocol": protocol},
        )
        prepared = await plugin.prepare_request(acc, req)
        assert prepared.url.endswith(suffix)
        assert prepared.stream_state["protocol"] == protocol
