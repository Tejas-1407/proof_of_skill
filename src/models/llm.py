"""Provider-independent Pydantic models for LLM requests and responses."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.models.agent import ChatMessage


class LLMToolSpec(BaseModel):
    """Provider-independent tool schema passed to an LLM."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    parameters_schema: dict[str, Any] = Field(default_factory=dict)


class LLMToolCall(BaseModel):
    """Normalized tool call emitted by an LLM provider."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    call_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)

    @field_validator("arguments")
    @classmethod
    def _ensure_json_compatible(cls, value: dict[str, Any]) -> dict[str, Any]:
        try:
            json.dumps(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Tool call arguments must be JSON-compatible: {exc}") from exc
        return value


class LLMModelConfig(BaseModel):
    """Generation settings for an LLM call."""

    model_config = ConfigDict(extra="forbid", strict=True)

    model: str | None = Field(default=None, min_length=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_output_tokens: int | None = Field(default=None, ge=1)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)


class LLMUsage(BaseModel):
    """Optional token usage reported by an LLM provider."""

    model_config = ConfigDict(extra="forbid", strict=True)

    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)


class LLMRequest(BaseModel):
    """Normalized request sent to any :class:`src.agents.llm_provider.LLMProvider`."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    messages: list[ChatMessage] = Field(..., min_length=1)
    system_instruction: str | None = None
    tools: list[LLMToolSpec] = Field(default_factory=list)
    config: LLMModelConfig = Field(default_factory=LLMModelConfig)


class LLMResponse(BaseModel):
    """Normalized response returned by any :class:`src.agents.llm_provider.LLMProvider`."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    text: str | None = None
    tool_calls: list[LLMToolCall] = Field(default_factory=list)
    provider: str = Field(..., min_length=1)
    model: str = Field(..., min_length=1)
    usage: LLMUsage | None = None
    finish_reason: str | None = None
