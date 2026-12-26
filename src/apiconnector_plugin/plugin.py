"""Forward standard OpenAI Chat / Responses and Anthropic Messages upstreams."""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import urljoin

from kanadroute_sdk import (
    AccountActionSpec,
    AccountContext,
    ActionFollowUp,
    ActionFollowUpOption,
    ActionResult,
    AuthFlowPollResult,
    AuthFlowSession,
    AuthFlowSpec,
    BuiltinPagePayload,
    BuiltinPageSpec,
    CanonicalChatRequest,
    CredentialImportFormat,
    ExportedCredentialFile,
    FieldHint,
    HttpClientProfile,
    ImportedAccountBundle,
    ModelDescriptor,
    PluginManifest,
    PluginUISchema,
    PreparedRequest,
    ProviderPlugin,
    SettingsSectionSpec,
    StreamEvent,
    StreamEventKind,
    UpstreamError,
    UpstreamErrorKind,
    UsageData,
    extract_import_json_documents,
)
from pydantic import BaseModel

from .config import APIConnectorConfig
from .usage import parse_peer_usage

_PROTOCOLS = {"openai_chat", "openai_responses", "anthropic"}


def _join(base: str, path: str) -> str:
    root = (base or "").rstrip("/") + "/"
    return urljoin(root, path.lstrip("/"))


def _protocol_of(account: AccountContext, cfg: APIConnectorConfig) -> str:
    raw = str(account.secrets.get("protocol") or account.state.get("protocol") or cfg.default_protocol)
    return raw if raw in _PROTOCOLS else "openai_chat"


def _base_of(account: AccountContext, cfg: APIConnectorConfig) -> str:
    return str(account.secrets.get("base_url") or cfg.default_base_url).rstrip("/")


def _api_key(account: AccountContext) -> str:
    return str(account.secrets.get("api_key") or account.secrets.get("token") or "")


def _split_models(raw: Any) -> list[str]:
    if isinstance(raw, list):
        values = [str(x).strip() for x in raw]
    else:
        text = str(raw or "")
        values = [part.strip() for part in text.replace(",", "\n").splitlines()]
    seen: set[str] = set()
    out: list[str] = []
    for item in values:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _added_models_of(account: AccountContext, cfg: APIConnectorConfig) -> list[str]:
    """Return only models the user has explicitly added. Never sniff upstream here."""
    account_models = _split_models(account.secrets.get("models") or account.state.get("models"))
    return _split_models([*account_models, *cfg.custom_models])


def _descriptors_for(models: list[str], region: str) -> list[ModelDescriptor]:
    return [ModelDescriptor(id=mid, display_name=mid, region=region, supports_tools=True) for mid in models]


def _headers(account: AccountContext, protocol: str, *, stream: bool) -> dict[str, str]:
    key = _api_key(account)
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream" if stream else "application/json"}
    if protocol == "anthropic":
        headers["x-api-key"] = key
        headers["anthropic-version"] = str(account.secrets.get("anthropic_version") or "2023-06-01")
        headers["Authorization"] = f"Bearer {key}"
    else:
        headers["Authorization"] = f"Bearer {key}"
    return headers


def _canonical_to_chat(req: CanonicalChatRequest) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": req.model,
        "messages": req.messages,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    for key in (
        "tools",
        "tool_choice",
        "temperature",
        "top_p",
        "max_tokens",
        "max_completion_tokens",
        "presence_penalty",
        "frequency_penalty",
        "stop",
        "n",
        "reasoning_effort",
    ):
        val = getattr(req, key, None)
        if val is not None:
            body[key] = val
    if isinstance(req.extra_body, dict):
        body.update(req.extra_body)
    return body


def _canonical_to_responses(req: CanonicalChatRequest) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    instructions = None
    for msg in req.messages:
        role = str(msg.get("role") or "user")
        if role == "system" and instructions is None:
            instructions = msg.get("content")
            continue
        if role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": msg.get("tool_call_id") or "",
                    "output": msg.get("content") or "",
                }
            )
            continue
        if msg.get("tool_calls"):
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                items.append(
                    {
                        "type": "function_call",
                        "call_id": tc.get("id") or "",
                        "name": fn.get("name") or "",
                        "arguments": fn.get("arguments") or "",
                    }
                )
            continue
        items.append({"role": role, "content": msg.get("content") or ""})
    body: dict[str, Any] = {"model": req.model, "input": items, "stream": True}
    if instructions:
        body["instructions"] = instructions
    if req.tools:
        converted = []
        for t in req.tools:
            if t.get("type") == "function" and isinstance(t.get("function"), dict):
                fn = t["function"]
                converted.append(
                    {
                        "type": "function",
                        "name": fn.get("name"),
                        "description": fn.get("description"),
                        "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
                    }
                )
            else:
                converted.append(t)
        body["tools"] = converted
    if req.tool_choice is not None:
        body["tool_choice"] = req.tool_choice
    if req.temperature is not None:
        body["temperature"] = req.temperature
    if req.top_p is not None:
        body["top_p"] = req.top_p
    if req.max_tokens or req.max_completion_tokens:
        body["max_output_tokens"] = req.max_tokens or req.max_completion_tokens
    if req.reasoning_effort:
        body["reasoning"] = {"effort": req.reasoning_effort}
    return body


def _canonical_to_anthropic(req: CanonicalChatRequest) -> dict[str, Any]:
    system_parts: list[str] = []
    messages: list[dict[str, Any]] = []
    pending_tools: list[dict[str, Any]] = []
    for msg in req.messages:
        role = str(msg.get("role") or "user")
        if role == "system":
            system_parts.append(str(msg.get("content") or ""))
            continue
        if role == "tool":
            pending_tools.append(
                {
                    "type": "tool_result",
                    "tool_use_id": msg.get("tool_call_id") or "",
                    "content": str(msg.get("content") or ""),
                }
            )
            continue
        if pending_tools:
            messages.append({"role": "user", "content": pending_tools})
            pending_tools = []
        content: list[dict[str, Any]] = []
        raw = msg.get("content")
        if isinstance(raw, str) and raw:
            content.append({"type": "text", "text": raw})
        elif isinstance(raw, list):
            for part in raw:
                if isinstance(part, dict) and part.get("type") in ("text", "input_text"):
                    content.append({"type": "text", "text": str(part.get("text") or "")})
        if msg.get("reasoning_content"):
            content.insert(0, {"type": "thinking", "thinking": str(msg.get("reasoning_content"))})
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            args = fn.get("arguments") or "{}"
            try:
                parsed = json.loads(args) if isinstance(args, str) else args
            except Exception:
                parsed = {"raw": args}
            content.append(
                {
                    "type": "tool_use",
                    "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}",
                    "name": fn.get("name") or "",
                    "input": parsed if isinstance(parsed, dict) else {"value": parsed},
                }
            )
        if not content:
            content = [{"type": "text", "text": ""}]
        messages.append({"role": "assistant" if role == "assistant" else "user", "content": content})
    if pending_tools:
        messages.append({"role": "user", "content": pending_tools})
    body: dict[str, Any] = {
        "model": req.model,
        "messages": messages,
        "stream": True,
        "max_tokens": int(req.max_tokens or req.max_completion_tokens or 4096),
    }
    if system_parts:
        body["system"] = "\n\n".join(system_parts)
    if req.tools:
        tools = []
        for t in req.tools:
            fn = t.get("function") if isinstance(t.get("function"), dict) else t
            tools.append(
                {
                    "name": fn.get("name") or t.get("name"),
                    "description": fn.get("description") or t.get("description") or "",
                    "input_schema": fn.get("parameters") or t.get("input_schema") or {"type": "object", "properties": {}},
                }
            )
        body["tools"] = tools
    if req.temperature is not None:
        body["temperature"] = req.temperature
    if req.top_p is not None:
        body["top_p"] = req.top_p
    if req.reasoning_effort and req.reasoning_effort not in ("none", "off"):
        budget = {"low": 2048, "medium": 8192, "high": 16000, "max": 32000, "xhigh": 32000, "extra_high": 32000}.get(
            str(req.reasoning_effort).lower(), 8192
        )
        body["thinking"] = {"type": "enabled", "budget_tokens": budget}
    return body


class APIConnectorPlugin(ProviderPlugin):
    """APIConnector plugin that forwards the three standard LLM protocols."""

    def get_config_model(self) -> type[BaseModel]:
        return APIConnectorConfig

    def get_http_profile(self) -> HttpClientProfile:
        return HttpClientProfile(http2=True, connect_timeout=15.0, read_timeout=300.0)

    def get_ui_schema(self) -> PluginUISchema:
        return PluginUISchema(
            auth_flows=[
                AuthFlowSpec(
                    id="api_key",
                    label="API Key 接入",
                    description="填写上游 Base URL、协议类型与 API Key，即可由 APIConnector 转发标准三大协议。",
                    kind="form",
                    supports_reauth=True,
                    fields=[
                        FieldHint(name="alias", label="备注名称", placeholder="我的上游"),
                        FieldHint(name="base_url", label="Base URL", required=True, placeholder="https://api.openai.com/v1"),
                        FieldHint(
                            name="protocol",
                            label="协议类型",
                            input_type="select",
                            required=True,
                            options=[
                                {"label": "OpenAI Chat Completions", "value": "openai_chat"},
                                {"label": "OpenAI Responses", "value": "openai_responses"},
                                {"label": "Anthropic Messages", "value": "anthropic"},
                            ],
                        ),
                        FieldHint(name="api_key", label="API Key", input_type="password", required=True),
                        FieldHint(
                            name="models",
                            label="自定义模型列表",
                            input_type="textarea",
                            placeholder="每行一个模型 ID，保存后才会进入目录",
                            description="仅手动填写的模型会进入目录。需要上游目录时，请在账号页点击「从上游获取」后再勾选添加。",
                        ),
                    ],
                )
            ],
            import_formats=[
                CredentialImportFormat(
                    id="apiconnector_json",
                    label="导入 APIConnector 凭据 JSON",
                    description="支持上传单个或多个导出的 APIConnector 账号 JSON，或直接粘贴 JSON 内容，支持批量导入与单账号凭据替换。",
                    input_mode="file_or_paste",
                    content_format="json",
                    accept=".json",
                    multiple=True,
                    supports_reauth=True,
                    regions=["default"],
                    placeholder='{"type": "apiconnector-auth", "accounts": [{"alias": "...", "base_url": "https://api.openai.com/v1", "protocol": "openai_chat", "api_key": "sk-..."}]}',
                    example='{\n  "type": "apiconnector-auth",\n  "version": 1,\n  "accounts": [\n    {\n      "alias": "我的上游",\n      "base_url": "https://api.openai.com/v1",\n      "protocol": "openai_chat",\n      "api_key": "sk-your-key",\n      "models": ["gpt-4o-mini"]\n    }\n  ]\n}',
                )
            ],
            supports_export=True,
            settings_sections=[
                SettingsSectionSpec(
                    id="defaults",
                    title="默认上游",
                    fields=[
                        FieldHint(name="default_base_url", label="默认 Base URL", input_type="text"),
                        FieldHint(
                            name="default_protocol",
                            label="默认协议",
                            input_type="select",
                            options=[
                                {"label": "OpenAI Chat Completions", "value": "openai_chat"},
                                {"label": "OpenAI Responses", "value": "openai_responses"},
                                {"label": "Anthropic Messages", "value": "anthropic"},
                            ],
                        ),
                        FieldHint(
                            name="custom_models",
                            label="自定义模型列表",
                            input_type="tags",
                            description="手动配置的全局模型 ID。不会自动从上游 /models 导入。",
                        ),
                    ],
                )
            ],
            builtin_pages=[
                BuiltinPageSpec(
                    id="accounts",
                    label="APIConnector 账号",
                    title="APIConnector 标准协议上游",
                    description="管理 OpenAI Chat、OpenAI Responses 与 Anthropic Messages 上游账号。模型需手动添加，或点击「从上游获取」后再勾选导入。",
                    icon="plug",
                    kind="accounts",
                    show_in_sidebar=True,
                    sidebar_order=10,
                    show_health_card=True,
                    show_region_filter=False,
                    inline_actions=["fetch_upstream"],
                    banner="APIConnector 不会自动嗅探上游 /models。请手动填写模型，或点击「从上游获取」后勾选添加。",
                )
            ],
            account_actions=[
                AccountActionSpec(
                    id="fetch_upstream",
                    label="从上游获取",
                    description="主动请求上游 /models，列出结果后由用户勾选添加，不会自动导入。",
                    variant="outline",
                    supports_single=True,
                    supports_batch=False,
                ),
                AccountActionSpec(
                    id="add_models",
                    label="添加所选模型",
                    description="把勾选的上游模型写入该账号的已添加列表。",
                    variant="default",
                    supports_single=True,
                    supports_batch=False,
                    hidden=True,
                ),
            ],
        )

    async def get_builtin_page_data(self, page_id: str, accounts: list[AccountContext]) -> BuiltinPagePayload:
        cfg = self.ctx.get_config() if self.ctx else APIConnectorConfig()
        extras: dict[str, dict[str, Any]] = {}
        for acc in accounts:
            extras[acc.id] = {"added_models": len(_added_models_of(acc, cfg))}
        return BuiltinPagePayload(row_extras=extras)

    async def fetch_models(
        self,
        account: AccountContext | None,
        *,
        region: str = "default",
        force: bool = False,  # noqa: ARG002
    ) -> list[ModelDescriptor]:
        """Catalog sync only sees models the user has already added."""
        if account is None:
            return []
        cfg = self.ctx.get_config() if self.ctx else APIConnectorConfig()
        return _descriptors_for(_added_models_of(account, cfg), region)

    async def _fetch_upstream_models(self, account: AccountContext) -> list[dict[str, Any]]:
        if self.ctx is None:
            raise RuntimeError("插件尚未加载")
        cfg = self.ctx.get_config()
        protocol = _protocol_of(account, cfg)
        url = _join(_base_of(account, cfg), "models")
        try:
            resp = await self.ctx.http_client.get(url, headers=_headers(account, protocol, stream=False))
        except Exception as exc:
            raise RuntimeError(f"从上游获取模型失败：{exc}") from exc
        if resp.status_code != 200:
            raise RuntimeError(f"从上游获取模型失败：HTTP {resp.status_code}")
        try:
            raw = resp.json()
        except Exception as exc:
            raise RuntimeError(f"从上游获取模型失败：响应不是 JSON（{exc}）") from exc
        items = raw.get("data") if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            raise RuntimeError("从上游获取模型失败：响应中没有模型列表")
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in items:
            if not isinstance(item, dict):
                continue
            mid = str(item.get("id") or item.get("name") or "").strip()
            if not mid or mid in seen:
                continue
            seen.add(mid)
            out.append(
                {
                    "id": mid,
                    "display_name": str(item.get("display_name") or item.get("name") or mid),
                    "description": str(item.get("description") or ""),
                }
            )
        if not out:
            raise RuntimeError("从上游获取模型失败：上游返回了空列表")
        return out

    async def execute_action(
        self,
        action_id: str,
        account: AccountContext | None,
        params: dict[str, Any],
    ) -> ActionResult:
        if account is None:
            return ActionResult(ok=False, message="需要指定账号")
        if action_id == "fetch_upstream":
            try:
                models = await self._fetch_upstream_models(account)
            except Exception as exc:
                return ActionResult(ok=False, status="error", message=str(exc))
            added = set(_added_models_of(account, self.ctx.get_config() if self.ctx else APIConnectorConfig()))
            for item in models:
                item["already_added"] = item["id"] in added
            return ActionResult(
                ok=True,
                message=f"已从上游获取 {len(models)} 个模型，请勾选后添加",
                data={"models": models},
                follow_up=ActionFollowUp(
                    kind="multi_select",
                    title="从上游获取",
                    description="勾选后才会加入目录，不会自动导入全部结果。",
                    submit_action_id="add_models",
                    submit_label="添加所选",
                    submit_field="models",
                    select_all_label="全选可添加",
                    empty_title="没有可添加的模型",
                    empty_description="上游没有返回模型列表。",
                    options=[
                        ActionFollowUpOption(
                            value=m["id"],
                            label=m["id"],
                            description=(
                                m.get("description")
                                or (m.get("display_name") if m.get("display_name") != m["id"] else "")
                                or ""
                            ),
                            disabled=bool(m.get("already_added")),
                            badge="已添加" if m.get("already_added") else None,
                        )
                        for m in models
                    ],
                ),
            )
        if action_id == "add_models":
            selected = _split_models(params.get("models"))
            if not selected:
                return ActionResult(ok=False, message="请先勾选要添加的模型")
            current = _split_models(account.secrets.get("models") or account.state.get("models"))
            merged = _split_models([*current, *selected])
            if self.ctx is not None:
                secrets = dict(account.secrets)
                secrets["models"] = merged
                await self.ctx.save_account_secrets(account.id, secrets)
            return ActionResult(
                ok=True,
                message=f"已添加 {len(selected)} 个模型",
                data={"models": merged},
                state_patch={"models": merged},
                refresh_models=True,
            )
        return ActionResult(ok=False, message=f"未知动作: {action_id}")

    async def prepare_request(self, account: AccountContext, req: CanonicalChatRequest) -> PreparedRequest:
        cfg = self.ctx.get_config() if self.ctx else APIConnectorConfig()
        protocol = _protocol_of(account, cfg)
        base = _base_of(account, cfg)
        if protocol == "openai_responses":
            url = _join(base, "responses")
            body = _canonical_to_responses(req)
        elif protocol == "anthropic":
            url = _join(base, "messages")
            body = _canonical_to_anthropic(req)
        else:
            url = _join(base, "chat/completions")
            body = _canonical_to_chat(req)
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        return PreparedRequest(
            url=url,
            method="POST",
            headers=_headers(account, protocol, stream=True),
            body=payload,
            model_id=req.model,
            stream_state={"protocol": protocol},
        )

    def classify_error(
        self,
        *,
        http_status: int,
        body: bytes | str | dict[str, Any],
        headers: dict[str, str] | None = None,
        model_id: str | None = None,
    ) -> UpstreamError:
        text = body.decode("utf-8", errors="replace") if isinstance(body, bytes) else (
            json.dumps(body, ensure_ascii=False) if isinstance(body, dict) else str(body)
        )
        if http_status in (401, 403):
            return UpstreamError(UpstreamErrorKind.AUTH, text[:400], http_status=http_status, model_id=model_id)
        if http_status == 402:
            return UpstreamError(UpstreamErrorKind.HARD_CREDIT, text[:400], http_status=402, model_id=model_id)
        if http_status == 429:
            return UpstreamError(UpstreamErrorKind.SOFT_RATE, text[:400], http_status=429, model_id=model_id)
        if http_status >= 500:
            return UpstreamError(UpstreamErrorKind.SERVER, text[:400], http_status=http_status, model_id=model_id)
        return UpstreamError(UpstreamErrorKind.CLIENT, text[:400], http_status=http_status or 400, model_id=model_id)

    async def stream_chat(self, account: AccountContext, prepared: PreparedRequest) -> AsyncIterator[StreamEvent]:
        assert self.ctx is not None
        protocol = str((prepared.stream_state or {}).get("protocol") or "openai_chat")
        last_usage: UsageData | None = None
        async with self.ctx.http_client.stream(
            prepared.method, prepared.url, headers=prepared.headers, content=prepared.body
        ) as resp:
            if resp.status_code != 200:
                raw = await resp.aread()
                raise self.classify_error(http_status=resp.status_code, body=raw, model_id=prepared.model_id)
            event_name = ""
            async for raw_line in resp.aiter_lines():
                line = raw_line.strip()
                if not line:
                    event_name = ""
                    continue
                if line.startswith("event:"):
                    event_name = line[6:].strip()
                    continue
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except ValueError:
                    continue
                if not isinstance(chunk, dict):
                    continue
                if chunk.get("error") or event_name in ("error", "response.failed"):
                    raise self.classify_error(http_status=200, body=chunk, model_id=prepared.model_id)
                usage = parse_peer_usage(chunk.get("usage") or (chunk.get("response") or {}).get("usage") or chunk.get("message", {}).get("usage"))
                if usage is not None:
                    last_usage = usage
                if protocol == "anthropic":
                    async for ev in self._anthropic_events(chunk, event_name, last_usage):
                        yield ev
                    continue
                if protocol == "openai_responses":
                    async for ev in self._responses_events(chunk, event_name, last_usage):
                        yield ev
                    continue
                for ch in chunk.get("choices") or []:
                    if not isinstance(ch, dict):
                        continue
                    delta = ch.get("delta") or ch.get("message") or {}
                    yield StreamEvent(
                        kind=StreamEventKind.DELTA,
                        content=delta.get("content"),
                        reasoning_content=delta.get("reasoning_content"),
                        tool_calls=delta.get("tool_calls"),
                        finish_reason=ch.get("finish_reason"),
                        usage=last_usage,
                    )
        yield StreamEvent(kind=StreamEventKind.FINISH, finish_reason="stop", usage=last_usage)
        yield StreamEvent(kind=StreamEventKind.DONE)

    async def _anthropic_events(
        self, chunk: dict[str, Any], event_name: str, usage: UsageData | None
    ) -> AsyncIterator[StreamEvent]:
        etype = str(chunk.get("type") or event_name)
        if etype == "content_block_delta":
            delta = chunk.get("delta") or {}
            if delta.get("type") == "thinking_delta":
                yield StreamEvent(kind=StreamEventKind.DELTA, reasoning_content=delta.get("thinking"), usage=usage)
            elif delta.get("type") == "text_delta":
                yield StreamEvent(kind=StreamEventKind.DELTA, content=delta.get("text"), usage=usage)
            elif delta.get("type") == "input_json_delta":
                yield StreamEvent(
                    kind=StreamEventKind.DELTA,
                    tool_calls=[{"index": int(chunk.get("index") or 0), "function": {"arguments": delta.get("partial_json") or ""}}],
                    usage=usage,
                )
        elif etype == "content_block_start":
            block = chunk.get("content_block") or {}
            if block.get("type") == "tool_use":
                yield StreamEvent(
                    kind=StreamEventKind.DELTA,
                    tool_calls=[
                        {
                            "index": int(chunk.get("index") or 0),
                            "id": block.get("id"),
                            "type": "function",
                            "function": {"name": block.get("name") or "", "arguments": ""},
                        }
                    ],
                    usage=usage,
                )
        elif etype == "message_delta":
            stop = ((chunk.get("delta") or {}).get("stop_reason")) or None
            mapped = {"end_turn": "stop", "max_tokens": "length", "tool_use": "tool_calls"}.get(str(stop or ""), stop)
            yield StreamEvent(kind=StreamEventKind.DELTA, finish_reason=mapped, usage=usage)

    async def _responses_events(
        self, chunk: dict[str, Any], event_name: str, usage: UsageData | None
    ) -> AsyncIterator[StreamEvent]:
        etype = str(chunk.get("type") or event_name)
        if etype == "response.output_text.delta":
            yield StreamEvent(kind=StreamEventKind.DELTA, content=chunk.get("delta"), usage=usage)
        elif etype in ("response.reasoning_summary_text.delta", "response.reasoning_text.delta"):
            yield StreamEvent(kind=StreamEventKind.DELTA, reasoning_content=chunk.get("delta"), usage=usage)
        elif etype == "response.output_item.added":
            item = chunk.get("item") or {}
            if item.get("type") == "function_call":
                yield StreamEvent(
                    kind=StreamEventKind.DELTA,
                    tool_calls=[
                        {
                            "index": int(chunk.get("output_index") or 0),
                            "id": item.get("call_id") or item.get("id"),
                            "type": "function",
                            "function": {"name": item.get("name") or "", "arguments": item.get("arguments") or ""},
                        }
                    ],
                    usage=usage,
                )
        elif etype == "response.function_call_arguments.delta":
            yield StreamEvent(
                kind=StreamEventKind.DELTA,
                tool_calls=[{"index": int(chunk.get("output_index") or 0), "function": {"arguments": chunk.get("delta") or ""}}],
                usage=usage,
            )
        elif etype in ("response.completed", "response.incomplete"):
            yield StreamEvent(kind=StreamEventKind.FINISH, finish_reason="stop", usage=usage)

    async def start_auth_flow(
        self,
        flow_id: str,
        params: dict[str, Any],
        *,
        region: str = "default",
        target_account: AccountContext | None = None,
    ) -> AuthFlowSession:
        import time

        cfg = self.ctx.get_config() if self.ctx else APIConnectorConfig()
        api_key = str(params.get("api_key") or "").strip()
        base_url = str(params.get("base_url") or cfg.default_base_url).strip()
        protocol = str(params.get("protocol") or cfg.default_protocol).strip()
        models = _split_models(params.get("models"))
        if not api_key or not base_url:
            raise ValueError("需要 Base URL 与 API Key")
        if protocol not in _PROTOCOLS:
            raise ValueError("协议类型必须是 openai_chat / openai_responses / anthropic")
        bundle = ImportedAccountBundle(
            region=region,
            alias=str(params.get("alias") or protocol),
            kind="pat",
            secrets={"api_key": api_key, "base_url": base_url, "protocol": protocol, "models": models},
            state={"protocol": protocol, "base_url": base_url, "models": models},
        )
        now = time.time()
        return AuthFlowSession(
            session_id=str(uuid.uuid4()),
            plugin_id=self.manifest.id,
            flow_id=flow_id,
            region=region,
            target_account_id=target_account.id if target_account else None,
            status="pending",
            message="正在保存 APIConnector 账号...",
            created_at=now,
            expires_at=now + 60,
            metadata={"bundle": bundle.model_dump(mode="json")},
        )

    async def poll_auth_flow(self, session: AuthFlowSession) -> AuthFlowPollResult:
        bundle_raw = session.metadata.get("bundle")
        if isinstance(bundle_raw, dict):
            return AuthFlowPollResult(
                status="completed",
                message="APIConnector 账号已添加",
                account_bundle=ImportedAccountBundle.model_validate(bundle_raw),
                reauth_account_id=session.target_account_id,
            )
        return AuthFlowPollResult(status="error", message="缺少账号载荷")

    async def import_account(self, format_id: str, payload: dict[str, Any]) -> list[ImportedAccountBundle]:
        if format_id != "apiconnector_json":
            raise NotImplementedError(f"不支持的 APIConnector 导入格式：{format_id}")
        raw_docs = extract_import_json_documents(payload)
        items: list[dict[str, Any]] = []
        for doc in raw_docs:
            if isinstance(doc, list):
                items.extend(x for x in doc if isinstance(x, dict))
            elif isinstance(doc, dict) and isinstance(doc.get("accounts"), list):
                items.extend(x for x in doc["accounts"] if isinstance(x, dict))
            elif isinstance(doc, dict):
                items.append(doc)
        if not items:
            raise ValueError("未在导入内容中找到有效的 APIConnector 账号对象")

        cfg = self.ctx.get_config() if self.ctx else APIConnectorConfig()
        bundles: list[ImportedAccountBundle] = []
        for item in items:
            sec = item.get("secrets") if isinstance(item.get("secrets"), dict) else {}
            st = item.get("state") if isinstance(item.get("state"), dict) else {}
            api_key = str(item.get("api_key") or sec.get("api_key") or "").strip()
            base_url = str(item.get("base_url") or sec.get("base_url") or st.get("base_url") or cfg.default_base_url).strip()
            protocol = str(item.get("protocol") or sec.get("protocol") or st.get("protocol") or cfg.default_protocol).strip()
            if not api_key or not base_url:
                raise ValueError("APIConnector 凭据缺少有效的 base_url 或 api_key")
            if protocol not in _PROTOCOLS:
                raise ValueError("协议类型必须是 openai_chat / openai_responses / anthropic")
            models_raw = item.get("models")
            if models_raw is None:
                models_raw = sec.get("models") if sec.get("models") is not None else st.get("models")
            models = _split_models(models_raw)
            ext_uid = str(item.get("external_uid") or item.get("id") or "").strip() or None
            bundles.append(
                ImportedAccountBundle(
                    external_uid=ext_uid,
                    region="default",
                    alias=str(item.get("alias") or item.get("name") or protocol),
                    kind="pat",
                    enabled=bool(item.get("enabled", True)),
                    concurrency_limit=int(item.get("concurrency_limit") or 0),
                    secrets={"api_key": api_key, "base_url": base_url, "protocol": protocol, "models": models},
                    state={"protocol": protocol, "base_url": base_url, "models": models},
                )
            )
        return bundles

    async def export_account(self, account: AccountContext) -> ExportedCredentialFile:
        cfg = self.ctx.get_config() if self.ctx else APIConnectorConfig()
        doc = {
            "type": "apiconnector-auth",
            "version": 1,
            "accounts": [
                {
                    "id": account.external_uid or account.id,
                    "alias": account.alias,
                    "base_url": _base_of(account, cfg),
                    "protocol": _protocol_of(account, cfg),
                    "api_key": _api_key(account),
                    "models": _added_models_of(account, cfg),
                    "enabled": account.enabled,
                    "concurrency_limit": account.concurrency_limit,
                }
            ],
        }
        return ExportedCredentialFile(
            filename=f"apiconnector-{account.id[:8]}.json",
            content=json.dumps(doc, ensure_ascii=False, indent=2).encode("utf-8"),
        )
