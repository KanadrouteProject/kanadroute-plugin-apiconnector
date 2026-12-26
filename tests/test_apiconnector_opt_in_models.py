"""APIConnector must not auto-import upstream /models."""

from __future__ import annotations

import socket
import threading
import time
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from kanadroute.app import create_app
from kanadroute.config import Settings
from kanadroute_sdk import AccountContext
from kanadroute_sdk import PluginManifest
from kanadroute_sdk.testing import DummyKernelContext

import importlib
import sys

PLUGINS_ROOT = Path(__file__).resolve().parents[2]


def _load_plugin(plugin_dir_name: str):
    pdir = PLUGINS_ROOT / plugin_dir_name
    pkg = str((pdir / "src").resolve())
    if pkg not in sys.path:
        sys.path.insert(0, pkg)
    manifest = PluginManifest.from_toml_file(pdir / "plugin.toml")
    mod_name, cls_name = manifest.entry_point.split(":", 1)
    cls = getattr(importlib.import_module(mod_name), cls_name)
    return cls(manifest)


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        builtin_plugins_dir=PLUGINS_ROOT,
        web_dist_dir=tmp_path / "noweb",
        root_username="root",
        root_password="StrongPassword123!",
        metrics_public=True,
    )


def _free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = int(sock.getsockname()[1])
    sock.close()
    return port


def _models_app(*, fail: bool = False) -> FastAPI:
    app = FastAPI()

    @app.get("/v1/models")
    async def models():
        if fail:
            return {"error": "nope"}
        return {"data": [{"id": "upstream-alpha"}, {"id": "upstream-beta"}]}

    return app


class _ServerThread(threading.Thread):
    def __init__(self, port: int, fail: bool = False) -> None:
        super().__init__(daemon=True)
        self.server = uvicorn.Server(
            uvicorn.Config(_models_app(fail=fail), host="127.0.0.1", port=port, log_level="warning")
        )

    def run(self) -> None:
        self.server.run()

    def stop(self) -> None:
        self.server.should_exit = True


def _wait_port(port: int) -> None:
    deadline = time.time() + 8
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.05)
    raise AssertionError("mock upstream failed to start")


async def test_fetch_models_does_not_sniff_upstream(tmp_path: Path) -> None:
    port = _free_port()
    server = _ServerThread(port)
    server.start()
    _wait_port(port)
    plugin = _load_plugin("apiconnector")
    acc = AccountContext(
        id="a1",
        plugin_id="apiconnector",
        region="default",
        secrets={"api_key": "sk-test", "base_url": f"http://127.0.0.1:{port}/v1", "protocol": "openai_chat"},
    )
    try:
        async with httpx.AsyncClient() as client:
            plugin.ctx = DummyKernelContext("apiconnector", tmp_path, plugin.get_config_model()(), client, [acc])
            models = await plugin.fetch_models(acc)
            assert models == []
            fetched = await plugin.execute_action("fetch_upstream", acc, {})
            assert fetched.ok is True
            assert fetched.follow_up is not None
            assert fetched.follow_up.kind == "multi_select"
            assert fetched.follow_up.submit_action_id == "add_models"
            assert fetched.follow_up.submit_field == "models"
            ids = [m["id"] for m in fetched.data["models"]]
            assert ids == ["upstream-alpha", "upstream-beta"]
            still = await plugin.fetch_models(acc)
            assert still == []
            added = await plugin.execute_action("add_models", acc, {"models": ["upstream-beta"]})
            assert added.ok is True
            assert added.refresh_models is True
            acc.state["models"] = added.data["models"]
            acc.secrets["models"] = added.data["models"]
            catalog = await plugin.fetch_models(acc)
            assert [m.id for m in catalog] == ["upstream-beta"]
    finally:
        server.stop()


async def test_custom_models_still_enter_catalog_without_sniff(tmp_path: Path) -> None:
    plugin = _load_plugin("apiconnector")
    acc = AccountContext(
        id="a2",
        plugin_id="apiconnector",
        region="default",
        secrets={
            "api_key": "sk-test",
            "base_url": "https://example.invalid/v1",
            "protocol": "openai_chat",
            "models": ["manual-one"],
        },
        state={"models": ["manual-one"]},
    )
    async with httpx.AsyncClient() as client:
        plugin.ctx = DummyKernelContext("apiconnector", tmp_path, plugin.get_config_model()(), client, [acc])
        models = await plugin.fetch_models(acc)
        assert [m.id for m in models] == ["manual-one"]


async def test_account_save_does_not_auto_import_upstream_models(tmp_path: Path) -> None:
    port = _free_port()
    server = _ServerThread(port)
    server.start()
    _wait_port(port)
    app = create_app(_settings(tmp_path))
    try:
        async with app.router.lifespan_context(app):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                await client.post("/api/auth/login", json={"username": "root", "password": "StrongPassword123!"})
                start = await client.post(
                    "/api/accounts/auth/apiconnector/api_key/start",
                    json={
                        "alias": "no-auto",
                        "api_key": "sk-live-models",
                        "base_url": f"http://127.0.0.1:{port}/v1",
                        "protocol": "openai_chat",
                    },
                )
                sid = start.json()["session_id"]
                poll = await client.get(f"/api/accounts/auth/apiconnector/api_key/poll/{sid}")
                assert poll.json()["status"] == "completed"
                acc_id = poll.json()["account"]["id"]
                catalog = await client.get("/api/models")
                ids = [m["id"] for m in catalog.json()["models"] if m["plugin_id"] == "apiconnector"]
                assert "upstream-alpha" not in ids
                assert "upstream-beta" not in ids

                fetched = await client.post(f"/api/accounts/{acc_id}/actions/fetch_upstream", json={})
                assert fetched.status_code == 200
                assert fetched.json()["ok"] is True
                catalog_after_fetch = await client.get("/api/models")
                ids_after = [m["id"] for m in catalog_after_fetch.json()["models"] if m["plugin_id"] == "apiconnector"]
                assert "upstream-alpha" not in ids_after

                added = await client.post(
                    f"/api/accounts/{acc_id}/actions/add_models",
                    json={"models": ["upstream-alpha"]},
                )
                assert added.json()["ok"] is True
                catalog_added = await client.get("/api/models")
                ids_added = [m["id"] for m in catalog_added.json()["models"] if m["plugin_id"] == "apiconnector"]
                assert "upstream-alpha" in ids_added
                assert "upstream-beta" not in ids_added
    finally:
        server.stop()


async def test_fetch_upstream_failure_does_not_import(tmp_path: Path) -> None:
    port = _free_port()
    server = _ServerThread(port, fail=True)
    server.start()
    _wait_port(port)
    plugin = _load_plugin("apiconnector")
    acc = AccountContext(
        id="a3",
        plugin_id="apiconnector",
        region="default",
        secrets={"api_key": "sk-test", "base_url": f"http://127.0.0.1:{port}/v1", "protocol": "openai_chat"},
    )
    try:
        async with httpx.AsyncClient() as client:
            plugin.ctx = DummyKernelContext("apiconnector", tmp_path, plugin.get_config_model()(), client, [acc])
            # FastAPI returns 200 with {"error":"nope"} and no data list.
            res = await plugin.execute_action("fetch_upstream", acc, {})
            assert res.ok is False
            assert "失败" in res.message
            assert await plugin.fetch_models(acc) == []
    finally:
        server.stop()
