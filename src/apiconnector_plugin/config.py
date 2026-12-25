"""APIConnector plugin configuration."""

from __future__ import annotations

from pydantic import BaseModel, Field


class APIConnectorConfig(BaseModel):
    default_base_url: str = Field(default="https://api.openai.com/v1", description="默认上游 Base URL")
    default_protocol: str = Field(
        default="openai_chat",
        description="openai_chat | openai_responses | anthropic",
    )
    custom_models: list[str] = Field(
        default_factory=list,
        description="上游没有 /models 时使用的自定义模型列表",
    )
