"""Unit tests for provider-independent LLM Pydantic models."""

from __future__ import annotations

import unittest

from pydantic import ValidationError

from src.models.agent import ChatMessage
from src.models.llm import (
    LLMModelConfig,
    LLMRequest,
    LLMResponse,
    LLMToolCall,
    LLMToolSpec,
    LLMUsage,
)
from src.models.tool_call import ToolCall


class TestLLMModels(unittest.TestCase):
    def test_tool_spec_validation_and_round_trip(self) -> None:
        spec = LLMToolSpec(
            name="  match_skills  ",
            description="Match loaded candidate against loaded job.",
            parameters_schema={"type": "object", "properties": {}},
        )
        self.assertEqual(spec.name, "match_skills")
        self.assertEqual(LLMToolSpec.model_validate_json(spec.model_dump_json()), spec)

        with self.assertRaises(ValidationError):
            LLMToolSpec(name="   ", description="desc")

        with self.assertRaises(ValidationError):
            LLMToolSpec(name="ok", description="desc", extra_field=1)  # type: ignore[call-arg]

    def test_tool_call_enforces_json_compatible_arguments(self) -> None:
        call = LLMToolCall(
            call_id="call_1",
            name="analyze_resume",
            arguments={"file_path": "resume.pdf"},
        )
        self.assertEqual(LLMToolCall.model_validate_json(call.model_dump_json()), call)

        with self.assertRaises(ValidationError):
            LLMToolCall(
                call_id="call_2",
                name="analyze_resume",
                arguments={"bad": object()},
            )

    def test_existing_llm_tool_call_import_is_compatible_with_shared_model(self) -> None:
        call = LLMToolCall(call_id="call_1", name="match_skills", arguments={})

        self.assertIsInstance(call, ToolCall)
        self.assertEqual(LLMToolCall.model_validate_json(call.model_dump_json()), call)

    def test_model_config_strict_validation(self) -> None:
        config = LLMModelConfig(temperature=0.2, max_output_tokens=512, top_p=0.9)
        self.assertEqual(config.temperature, 0.2)

        with self.assertRaises(ValidationError):
            LLMModelConfig(temperature="0.2")  # type: ignore[arg-type]

        with self.assertRaises(ValidationError):
            LLMModelConfig(temperature=2.5)

        with self.assertRaises(ValidationError):
            LLMModelConfig(max_output_tokens=0)

        with self.assertRaises(ValidationError):
            LLMModelConfig(top_p=1.5)

    def test_request_and_response_serialization(self) -> None:
        req = LLMRequest(
            messages=[ChatMessage(role="user", content="How well do I match?")],
            system_instruction="Only cite verified resume evidence.",
            tools=[
                LLMToolSpec(
                    name="match_skills",
                    description="Run deterministic matching.",
                )
            ],
            config=LLMModelConfig(model="gemini-3.5-flash-lite", temperature=0.0),
        )
        self.assertEqual(LLMRequest.model_validate_json(req.model_dump_json()), req)

        with self.assertRaises(ValidationError):
            LLMRequest(messages=[])

        resp = LLMResponse(
            text="You match Python on page 1.",
            tool_calls=[LLMToolCall(call_id="c1", name="match_skills", arguments={})],
            provider="mock",
            model="mock-v1",
            usage=LLMUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
            finish_reason="STOP",
        )
        restored = LLMResponse.model_validate_json(resp.model_dump_json())
        self.assertEqual(restored, resp)
        self.assertEqual(restored.usage.total_tokens, 120)

        with self.assertRaises(ValidationError):
            LLMResponse(provider="", model="m")

        with self.assertRaises(ValidationError):
            LLMUsage(prompt_tokens=-1)


if __name__ == "__main__":
    unittest.main()
