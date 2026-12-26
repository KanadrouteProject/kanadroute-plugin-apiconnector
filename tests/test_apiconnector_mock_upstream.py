"""Mock-upstream integration tests for APIConnector protocol forwarding."""

from __future__ import annotations

import json
import socket
import threading
import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from httpx import ASGITransport, AsyncClient
from kanadroute.app import create_app
from kanadroute.config import Settings


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        builtin_plugins_dir=Path(__file__).resolve().parents[2],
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


def _sse(payload: dict | str) -> str:
    if payload == "[DONE]":
        return "data: [DONE]\n\n"
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _build_mock_upstream() -> FastAPI:
    app = FastAPI()

    @app.get("/v1/models")
    async def models():
        return JSONResponse({"error": "models unsupported"}, status_code=404)

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        assert body.get("stream") is True

        async def gen():
            yield _sse(
                {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_weather",
                                        "type": "function",
                                        "function": {"name": "get_weather", "arguments": ""},
                                    }
                                ]
                            },
                            "finish_reason": None,
                        }
                    ],
                }
            )
            yield _sse(
                {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "function": {"arguments": "{\"city\":\"SF\"}"}}
                                ]
                            },
                            "finish_reason": None,
                        }
                    ],
                }
            )
            yield _sse(
                {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                }
            )
            yield _sse(
                {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 40,
                        "completion_tokens": 8,
                        "total_tokens": 48,
                        "prompt_tokens_details": {"cached_tokens": 12, "cache_creation_tokens": 4},
                    },
                }
            )
            yield _sse("[DONE]")

        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.post("/v1/responses")
    async def responses(request: Request):
        body = await request.json()
        assert body.get("stream") is True

        async def gen():
            yield "event: response.output_item.added\n" + _sse(
                {
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {
                        "type": "function_call",
                        "call_id": "call_resp",
                        "name": "lookup",
                        "arguments": "",
                    },
                }
            )
            yield "event: response.function_call_arguments.delta\n" + _sse(
                {
                    "type": "response.function_call_arguments.delta",
                    "output_index": 0,
                    "delta": "{\"q\":\"kanad\"}",
                }
            )
            yield "event: response.completed\n" + _sse(
                {
                    "type": "response.completed",
                    "response": {
                        "usage": {
                            "input_tokens": 20,
                            "output_tokens": 6,
                            "input_tokens_details": {"cached_tokens": 5, "cache_creation_tokens": 2},
                        }
                    },
                }
            )
            yield _sse("[DONE]")

        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.post("/v1/messages")
    async def messages(request: Request):
        body = await request.json()
        assert body.get("stream") is True

        async def gen():
            yield "event: content_block_start\n" + _sse(
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "tool_use", "id": "toolu_1", "name": "search", "input": {}},
                }
            )
            yield "event: content_block_delta\n" + _sse(
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "input_json_delta", "partial_json": "{\"q\":\"route\"}"},
                }
            )
            yield "event: message_delta\n" + _sse(
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "tool_use"},
                    "usage": {
                        "input_tokens": 18,
                        "output_tokens": 7,
                        "cache_read_input_tokens": 3,
                        "cache_creation_input_tokens": 1,
                    },
                }
            )
            yield _sse("[DONE]")

        return StreamingResponse(gen(), media_type="text/event-stream")

    return app


class _ServerThread(threading.Thread):
    def __init__(self, port: int) -> None:
        super().__init__(daemon=True)
        self.port = port
        self.server = uvicorn.Server(
            uvicorn.Config(_build_mock_upstream(), host="127.0.0.1", port=port, log_level="warning")
        )

    def run(self) -> None:
        self.server.run()

    def stop(self) -> None:
        self.server.should_exit = True


async def _add_account(client: AsyncClient, protocol: str, base_url: str, model: str) -> None:
    start = await client.post(
        "/api/accounts/auth/apiconnector/api_key/start",
        json={
            "alias": f"mock-{protocol}",
            "api_key": "sk-mock",
            "base_url": base_url,
            "protocol": protocol,
            "models": model,
        },
    )
    assert start.status_code == 200, start.text
    sid = start.json()["session_id"]
    poll = await client.get(f"/api/accounts/auth/apiconnector/api_key/poll/{sid}")
    assert poll.status_code == 200, poll.text
    assert poll.json()["status"] == "completed"


async def test_apiconnector_mock_upstreams_stream_tools_and_usage(tmp_path: Path) -> None:
    port = _free_port()
    server = _ServerThread(port)
    server.start()
    deadline = time.time() + 8
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                break
        except OSError:
            time.sleep(0.05)
    else:
        server.stop()
        raise AssertionError("mock upstream failed to start")

    base_url = f"http://127.0.0.1:{port}/v1"
    app = create_app(_settings(tmp_path))
    try:
        async with app.router.lifespan_context(app):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                await client.post("/api/auth/login", json={"username": "root", "password": "StrongPassword123!"})
                tok = await client.post("/api/tokens", json={"name": "mock-key"})
                api_key = tok.json()["key"]

                await _add_account(client, "openai_chat", base_url, "mock-chat")
                sync = await client.post("/api/admin/routes/sync?force=true")
                assert sync.status_code == 200, sync.text

                chat = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": "mock-chat",
                        "stream": True,
                        "stream_options": {"include_usage": True},
                        "messages": [{"role": "user", "content": "weather?"}],
                        "tools": [
                            {
                                "type": "function",
                                "function": {"name": "get_weather", "parameters": {"type": "object"}},
                            }
                        ],
                    },
                )
                assert chat.status_code == 200, chat.text
                assert "get_weather" in chat.text
                assert "cached_tokens" in chat.text
                assert "cache_creation_tokens" in chat.text

                listed = await client.get("/api/accounts?plugin_id=apiconnector")
                for acc in listed.json()["accounts"]:
                    await client.patch(f"/api/accounts/{acc['id']}", json={"enabled": False})
                await _add_account(client, "openai_responses", base_url, "mock-responses")
                sync = await client.post("/api/admin/routes/sync?force=true")
                assert sync.status_code == 200, sync.text

                responses = await client.post(
                    "/v1/responses",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": "mock-responses",
                        "stream": True,
                        "input": "lookup",
                        "tools": [{"type": "function", "name": "lookup", "parameters": {"type": "object"}}],
                    },
                )
                assert responses.status_code == 200, responses.text
                assert "lookup" in responses.text or "call_resp" in responses.text

                listed = await client.get("/api/accounts?plugin_id=apiconnector")
                for acc in listed.json()["accounts"]:
                    await client.patch(f"/api/accounts/{acc['id']}", json={"enabled": False})
                await _add_account(client, "anthropic", base_url, "mock-anthropic")
                sync = await client.post("/api/admin/routes/sync?force=true")
                assert sync.status_code == 200, sync.text

                anthropic = await client.post(
                    "/v1/messages",
                    headers={"x-api-key": api_key},
                    json={
                        "model": "mock-anthropic",
                        "max_tokens": 64,
                        "stream": True,
                        "messages": [{"role": "user", "content": "search"}],
                        "tools": [{"name": "search", "input_schema": {"type": "object"}}],
                    },
                )
                assert anthropic.status_code == 200, anthropic.text
                assert "search" in anthropic.text or "toolu_1" in anthropic.text

                logs = await client.get("/api/logs")
                assert logs.status_code == 200
                items = logs.json()["items"]
                assert items
                assert any((it.get("cached_tokens") or 0) > 0 for it in items)
                assert any((it.get("cache_creation_tokens") or 0) > 0 for it in items)
    finally:
        server.stop()
