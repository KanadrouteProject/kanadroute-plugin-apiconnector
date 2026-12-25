"""Peer usage mapping shared by the three standard protocols."""

from __future__ import annotations

from typing import Any

from kanadroute_sdk import UsageData


def _as_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def parse_peer_usage(raw: Any) -> UsageData | None:
    if not isinstance(raw, dict):
        return None
    prompt_details = raw.get("prompt_tokens_details") if isinstance(raw.get("prompt_tokens_details"), dict) else {}
    input_details = raw.get("input_tokens_details") if isinstance(raw.get("input_tokens_details"), dict) else {}
    completion_details = (
        raw.get("completion_tokens_details") if isinstance(raw.get("completion_tokens_details"), dict) else {}
    )
    output_details = raw.get("output_tokens_details") if isinstance(raw.get("output_tokens_details"), dict) else {}
    cached = _as_int(
        raw.get("cached_tokens")
        or raw.get("cache_read_input_tokens")
        or raw.get("cache_read_tokens")
        or prompt_details.get("cached_tokens")
        or input_details.get("cached_tokens")
    )
    created = _as_int(
        raw.get("cache_creation_tokens")
        or raw.get("cache_creation_input_tokens")
        or raw.get("cache_write_tokens")
        or prompt_details.get("cache_creation_tokens")
        or input_details.get("cache_creation_tokens")
    )
    reasoning = _as_int(
        raw.get("reasoning_tokens")
        or completion_details.get("reasoning_tokens")
        or output_details.get("reasoning_tokens")
    )
    prompt = _as_int(raw.get("prompt_tokens") or raw.get("input_tokens"))
    completion = _as_int(raw.get("completion_tokens") or raw.get("output_tokens"))
    anthropic_style = "cache_read_input_tokens" in raw or "cache_creation_input_tokens" in raw
    if anthropic_style and "input_tokens" in raw and "prompt_tokens" not in raw and cached:
        prompt = prompt + cached
    total = _as_int(raw.get("total_tokens")) or (prompt + completion)
    if prompt == 0 and completion == 0 and total == 0 and cached == 0 and created == 0:
        return None
    return UsageData(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=total,
        cached_tokens=cached,
        cache_creation_tokens=created,
        reasoning_tokens=reasoning,
    )
