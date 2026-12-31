"""Gemini API adapter implementing the provider-independent LLMProvider protocol."""

from __future__ import annotations

import json
import os
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from src.agents.llm_provider import LLMAPIError, LLMConfigurationError
from src.models.agent import ChatMessage
from src.models.llm import LLMRequest, LLMResponse, LLMToolCall, LLMToolSpec, LLMUsage

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
_TRANSIENT_HTTP_CODES = frozenset({429, 500, 502, 503, 504})


def _parse_tool_response_payload(content: str) -> dict[str, Any]:
    """Ensure tool response payloads sent to Gemini are JSON objects."""
    try:
        parsed = json.loads(content)
    except (TypeError, ValueError):
        return {"result": content}
    if isinstance(parsed, dict):
        return parsed
    return {"result": parsed}


def _build_contents_and_system_instruction(
    messages: list[ChatMessage],
    explicit_system: str | None,
) -> tuple[list[types.Content], str | None]:
    """Convert normalized chat messages into Gemini Content objects."""
    system_parts: list[str] = []
    if explicit_system:
        system_parts.append(explicit_system)

    contents: list[types.Content] = []
    pending_calls: dict[str, str] = {}
    for message in messages:
        if message.role == "system":
            if message.content:
                system_parts.append(message.content)
        elif message.role == "user":
            if pending_calls:
                pending_ids = ", ".join(pending_calls)
                raise LLMConfigurationError(
                    f"Gemini history has unresolved function call(s): {pending_ids}."
                )
            contents.append(
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=message.content)],
                )
            )
        elif message.role == "assistant":
            if pending_calls:
                pending_ids = ", ".join(pending_calls)
                raise LLMConfigurationError(
                    f"Gemini history has unresolved function call(s): {pending_ids}."
                )
            parts: list[types.Part] = []
            if message.content or not message.tool_calls:
                parts.append(types.Part.from_text(text=message.content))
            for call in message.tool_calls:
                call_id = call.call_id.strip()
                name = call.name.strip()
                if not call_id:
                    raise LLMConfigurationError(
                        "Gemini assistant function calls must have a non-empty call ID."
                    )
                if not name:
                    raise LLMConfigurationError(
                        f"Gemini function call '{call_id}' must have a non-empty name."
                    )
                if call_id in pending_calls:
                    raise LLMConfigurationError(
                        f"Gemini history contains duplicate pending function call ID '{call_id}'."
                    )
                function_call = types.FunctionCall(
                    id=call_id,
                    name=name,
                    args=call.arguments,
                )
                parts.append(types.Part(function_call=function_call))
                pending_calls[call_id] = name
            contents.append(
                types.Content(
                    role="model",
                    parts=parts,
                )
            )
        elif message.role == "tool":
            call_id = (message.tool_call_id or "").strip()
            name = (message.tool_name or "").strip()
            if not call_id:
                raise LLMConfigurationError(
                    "Gemini function responses must have a non-empty tool_call_id."
                )
            if not name:
                raise LLMConfigurationError(
                    f"Gemini function response '{call_id}' must have a non-empty tool_name."
                )
            expected_name = pending_calls.get(call_id)
            if expected_name is None:
                raise LLMConfigurationError(
                    f"Gemini function response '{call_id}' has no preceding assistant function call."
                )
            if name != expected_name:
                raise LLMConfigurationError(
                    f"Gemini function response '{call_id}' names '{name}', "
                    f"but its assistant call names '{expected_name}'."
                )

            payload = _parse_tool_response_payload(message.content)
            contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_function_response(
                            name=name,
                            response=payload,
                            id=call_id,
                        )
                    ],
                )
            )
            del pending_calls[call_id]

    if pending_calls:
        pending_ids = ", ".join(pending_calls)
        raise LLMConfigurationError(
            f"Gemini history ends with unresolved function call(s): {pending_ids}."
        )

    system_instruction = "\n\n".join(system_parts) if system_parts else None
    return contents, system_instruction


def _build_tools(tool_specs: list[LLMToolSpec]) -> list[types.Tool] | None:
    """Convert normalized tool specifications into Gemini FunctionDeclarations."""
    if not tool_specs:
        return None

    declarations: list[types.FunctionDeclaration] = []
    for spec in tool_specs:
        if spec.parameters_schema:
            declarations.append(
                types.FunctionDeclaration(
                    name=spec.name,
                    description=spec.description,
                    parameters_json_schema=spec.parameters_schema,
                )
            )
        else:
            declarations.append(
                types.FunctionDeclaration(
                    name=spec.name,
                    description=spec.description,
                )
            )
    return [types.Tool(function_declarations=declarations)]


def _normalize_finish_reason(finish_reason: Any) -> str | None:
    if finish_reason is None:
        return None
    value = getattr(finish_reason, "value", None)
    return str(value) if value is not None else str(finish_reason)


def _normalize_usage(usage_metadata: Any) -> LLMUsage | None:
    if usage_metadata is None:
        return None
    prompt_tokens = getattr(usage_metadata, "prompt_token_count", None)
    completion_tokens = getattr(usage_metadata, "candidates_token_count", None)
    total_tokens = getattr(usage_metadata, "total_token_count", None)
    if prompt_tokens is None and completion_tokens is None and total_tokens is None:
        return None
    return LLMUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )


def _normalize_response(response: Any, fallback_model: str) -> LLMResponse:
    """Convert a Gemini GenerateContentResponse into a normalized LLMResponse."""
    text_parts: list[str] = []
    tool_calls: list[LLMToolCall] = []
    finish_reason: str | None = None

    candidates = getattr(response, "candidates", None) or []
    if candidates:
        primary = candidates[0]
        finish_reason = _normalize_finish_reason(getattr(primary, "finish_reason", None))
        content = getattr(primary, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            part_text = getattr(part, "text", None)
            if part_text:
                text_parts.append(part_text)
            fc = getattr(part, "function_call", None)
            if fc is not None:
                fc_name = getattr(fc, "name", None) or ""
                fc_id = getattr(fc, "id", None)
                if not isinstance(fc_id, str) or not fc_id.strip():
                    raise LLMConfigurationError(
                        f"Gemini function call '{fc_name or '(unnamed)'}' did not include a call ID."
                    )
                fc_args = dict(getattr(fc, "args", None) or {})
                tool_calls.append(
                    LLMToolCall(
                        call_id=fc_id,
                        name=fc_name,
                        arguments=fc_args,
                    )
                )

    combined_text = "\n".join(text_parts) if text_parts else None
    model_name = getattr(response, "model_version", None) or fallback_model
    usage = _normalize_usage(getattr(response, "usage_metadata", None))

    return LLMResponse(
        text=combined_text,
        tool_calls=tool_calls,
        provider="gemini",
        model=model_name,
        usage=usage,
        finish_reason=finish_reason,
    )


class GeminiProvider:
    """Google Gemini API provider backed by the installed ``google-genai`` SDK."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        client: Any | None = None,
    ) -> None:
        resolved_model = (
            model if model is not None else os.getenv("GEMINI_MODEL", "")
        ).strip()
        self.default_model = resolved_model or DEFAULT_GEMINI_MODEL

        if client is not None:
            self._client = client
            return

        resolved_key = (
            api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")
        ).strip()
        if not resolved_key:
            raise LLMConfigurationError(
                "GEMINI_API_KEY is not set. Configure it in your environment or .env file."
            )
        self._client = genai.Client(api_key=resolved_key)

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Send a normalized request to Gemini and return a normalized response."""
        model_name = request.config.model or self.default_model
        contents, system_instruction = _build_contents_and_system_instruction(
            request.messages,
            request.system_instruction,
        )
        if not contents:
            raise LLMConfigurationError(
                "LLMRequest must include at least one non-system message for Gemini."
            )

        tools = _build_tools(request.tools)
        config_kwargs: dict[str, Any] = {
            "temperature": request.config.temperature,
        }
        if system_instruction is not None:
            config_kwargs["system_instruction"] = system_instruction
        if request.config.max_output_tokens is not None:
            config_kwargs["max_output_tokens"] = request.config.max_output_tokens
        if request.config.top_p is not None:
            config_kwargs["top_p"] = request.config.top_p
        if tools is not None:
            config_kwargs["tools"] = tools
            # Keep tool execution strictly under the orchestrator's control.
            config_kwargs["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(
                disable=True
            )

        config = types.GenerateContentConfig(**config_kwargs)

        try:
            raw_response = self._client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
        except genai_errors.APIError as exc:
            status_code = getattr(exc, "code", None)
            detail = getattr(exc, "message", None) or "Gemini API request failed."
            is_transient = status_code in _TRANSIENT_HTTP_CODES
            raise LLMAPIError(
                f"Gemini API error (status {status_code}): {detail}",
                status_code=status_code,
                is_transient=is_transient,
            ) from exc

        return _normalize_response(raw_response, fallback_model=model_name)
