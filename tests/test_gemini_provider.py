"""Offline unit tests for GeminiProvider using mocked google-genai client."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest import mock

from google.genai import errors as genai_errors
from google.genai import types
from pydantic import ValidationError

from src.agents.gemini_provider import DEFAULT_GEMINI_MODEL, GeminiProvider
from src.agents.llm_provider import (
    LLMAPIError,
    LLMConfigurationError,
    LLMProvider,
)
from src.models.agent import ChatMessage
from src.models.llm import LLMModelConfig, LLMRequest, LLMToolSpec


class _FakeModels:
    def __init__(self, response: object | None = None, exc: Exception | None = None) -> None:
        self.response = response
        self.exc = exc
        self.calls: list[dict[str, object]] = []

    def generate_content(self, *, model: str, contents: object, config: object) -> object:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.exc is not None:
            raise self.exc
        return self.response


class _FakeClient:
    def __init__(self, response: object | None = None, exc: Exception | None = None) -> None:
        self.models = _FakeModels(response=response, exc=exc)


class TestGeminiProvider(unittest.TestCase):
    def test_satisfies_llm_provider_protocol(self) -> None:
        provider = GeminiProvider(client=_FakeClient())
        self.assertIsInstance(provider, LLMProvider)

    def test_missing_api_key_raises_configuration_error_without_exposing_key(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(LLMConfigurationError) as ctx:
                GeminiProvider()
        self.assertIn("GEMINI_API_KEY", str(ctx.exception))

        with self.assertRaises(LLMConfigurationError):
            GeminiProvider(api_key="   ")

    def test_default_model_reads_env_with_documented_fallback(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            provider = GeminiProvider(client=_FakeClient())
            self.assertEqual(provider.default_model, DEFAULT_GEMINI_MODEL)

        with mock.patch.dict(os.environ, {"GEMINI_MODEL": "gemini-2.5-pro"}, clear=True):
            provider = GeminiProvider(client=_FakeClient())
            self.assertEqual(provider.default_model, "gemini-2.5-pro")

    def test_text_response_normalization_and_request_conversion(self) -> None:
        raw_response = SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    finish_reason=types.FinishReason.STOP,
                    content=SimpleNamespace(
                        parts=[SimpleNamespace(text="Matched Python (page 1).", function_call=None)]
                    ),
                )
            ],
            model_version="gemini-2.5-flash-001",
            usage_metadata=SimpleNamespace(
                prompt_token_count=42,
                candidates_token_count=12,
                total_token_count=54,
            ),
        )
        fake_client = _FakeClient(response=raw_response)
        provider = GeminiProvider(client=fake_client, model="gemini-2.5-flash")

        request = LLMRequest(
            messages=[
                ChatMessage(role="system", content="Never fabricate skills."),
                ChatMessage(role="user", content="Summarize my fit."),
                ChatMessage(
                    role="assistant",
                    content="Sure, let me check.",
                    tool_calls=[
                        {
                            "call_id": "call_1",
                            "name": "match_skills",
                            "arguments": {"candidate": "current"},
                        }
                    ],
                ),
                ChatMessage(
                    role="tool",
                    content='{"ok": true, "score": 80}',
                    tool_name="match_skills",
                    tool_call_id="call_1",
                ),
            ],
            system_instruction="Use only verified evidence.",
            config=LLMModelConfig(temperature=0.1, max_output_tokens=256, top_p=0.95),
        )

        result = provider.generate(request)

        self.assertEqual(result.provider, "gemini")
        self.assertEqual(result.model, "gemini-2.5-flash-001")
        self.assertEqual(result.text, "Matched Python (page 1).")
        self.assertEqual(result.tool_calls, [])
        self.assertEqual(result.finish_reason, "STOP")
        self.assertEqual(result.usage.prompt_tokens, 42)
        self.assertEqual(result.usage.completion_tokens, 12)
        self.assertEqual(result.usage.total_tokens, 54)

        sent = fake_client.models.calls[0]
        self.assertEqual(sent["model"], "gemini-2.5-flash")
        config = sent["config"]
        self.assertIsInstance(config, types.GenerateContentConfig)
        self.assertEqual(
            config.system_instruction,
            "Use only verified evidence.\n\nNever fabricate skills.",
        )
        self.assertEqual(config.temperature, 0.1)
        self.assertEqual(config.max_output_tokens, 256)
        self.assertEqual(config.top_p, 0.95)
        self.assertEqual(len(sent["contents"]), 3)
        self.assertEqual(sent["contents"][0].role, "user")
        self.assertEqual(sent["contents"][1].role, "model")
        self.assertEqual(sent["contents"][1].parts[0].text, "Sure, let me check.")
        self.assertEqual(sent["contents"][1].parts[1].function_call.name, "match_skills")
        self.assertEqual(sent["contents"][1].parts[1].function_call.id, "call_1")
        self.assertEqual(
            sent["contents"][1].parts[1].function_call.args,
            {"candidate": "current"},
        )
        self.assertEqual(sent["contents"][2].parts[0].function_response.name, "match_skills")
        self.assertEqual(sent["contents"][2].parts[0].function_response.id, "call_1")

    def test_tool_call_normalization_and_afc_disabled(self) -> None:
        raw_response = SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    finish_reason=types.FinishReason.STOP,
                    content=SimpleNamespace(
                        parts=[
                            SimpleNamespace(
                                text=None,
                                function_call=SimpleNamespace(
                                    id="call_resume",
                                    name="analyze_resume",
                                    args={"file_path": "resume.pdf"},
                                ),
                            )
                        ]
                    ),
                )
            ],
            model_version="gemini-2.5-flash",
            usage_metadata=None,
        )
        fake_client = _FakeClient(response=raw_response)
        provider = GeminiProvider(client=fake_client)

        request = LLMRequest(
            messages=[ChatMessage(role="user", content="Analyze my resume.")],
            tools=[
                LLMToolSpec(
                    name="analyze_resume",
                    description="Parse a local PDF resume.",
                    parameters_schema={
                        "type": "object",
                        "properties": {"file_path": {"type": "string"}},
                        "required": ["file_path"],
                    },
                )
            ],
        )

        result = provider.generate(request)

        self.assertIsNone(result.text)
        self.assertEqual(len(result.tool_calls), 1)
        self.assertEqual(result.tool_calls[0].call_id, "call_resume")
        self.assertEqual(result.tool_calls[0].name, "analyze_resume")
        self.assertEqual(result.tool_calls[0].arguments, {"file_path": "resume.pdf"})
        self.assertIsNone(result.usage)

        sent_config = fake_client.models.calls[0]["config"]
        self.assertTrue(sent_config.automatic_function_calling.disable)
        self.assertEqual(
            sent_config.tools[0].function_declarations[0].name,
            "analyze_resume",
        )

    def test_multiple_tool_calls_and_responses_preserve_order_and_ids(self) -> None:
        fake_client = _FakeClient(
            response=SimpleNamespace(
                candidates=[],
                model_version="gemini-test",
                usage_metadata=None,
            )
        )
        provider = GeminiProvider(client=fake_client)
        request = LLMRequest(
            messages=[
                ChatMessage(role="user", content="Analyze the resume."),
                ChatMessage(
                    role="assistant",
                    content="I will inspect it.",
                    tool_calls=[
                        {
                            "call_id": "resume-1",
                            "name": "parse_resume",
                            "arguments": {"path": "r.pdf"},
                        },
                        {
                            "call_id": "skills-1",
                            "name": "extract_skills",
                            "arguments": {},
                        },
                    ],
                ),
                ChatMessage(
                    role="tool",
                    content='{"pages": 2}',
                    tool_name="parse_resume",
                    tool_call_id="resume-1",
                ),
                ChatMessage(
                    role="tool",
                    content='["Python", "SQL"]',
                    tool_name="extract_skills",
                    tool_call_id="skills-1",
                ),
                ChatMessage(role="assistant", content="The resume has been analyzed."),
                ChatMessage(role="user", content="Now check another file."),
                ChatMessage(
                    role="assistant",
                    content="",
                    tool_calls=[
                        {
                            "call_id": "resume-2",
                            "name": "parse_resume",
                            "arguments": {"path": "b.pdf"},
                        },
                    ],
                ),
                ChatMessage(
                    role="tool",
                    content="not-json",
                    tool_name="parse_resume",
                    tool_call_id="resume-2",
                ),
            ]
        )

        provider.generate(request)

        contents = fake_client.models.calls[0]["contents"]
        self.assertEqual(
            [content.role for content in contents],
            ["user", "model", "user", "user", "model", "user", "model", "user"],
        )
        self.assertEqual(
            [part.function_call.id for part in contents[1].parts if part.function_call],
            ["resume-1", "skills-1"],
        )
        self.assertEqual(
            [
                part.function_response.id
                for content in contents
                for part in content.parts
                if part.function_response
            ],
            ["resume-1", "skills-1", "resume-2"],
        )
        self.assertEqual(contents[1].parts[0].text, "I will inspect it.")
        self.assertEqual(
            contents[3].parts[0].function_response.response,
            {"result": ["Python", "SQL"]},
        )
        self.assertEqual(contents[6].parts[0].function_call.args, {"path": "b.pdf"})
        self.assertEqual(contents[7].parts[0].function_response.response, {"result": "not-json"})

    def test_text_only_history_conversion_remains_unchanged(self) -> None:
        fake_client = _FakeClient(
            response=SimpleNamespace(
                candidates=[],
                model_version="gemini-test",
                usage_metadata=None,
            )
        )
        provider = GeminiProvider(client=fake_client)
        provider.generate(
            LLMRequest(
                messages=[
                    ChatMessage(role="system", content="Be concise."),
                    ChatMessage(role="user", content="Hello."),
                    ChatMessage(role="assistant", content="Hi."),
                ]
            )
        )
        contents = fake_client.models.calls[0]["contents"]
        self.assertEqual([content.role for content in contents], ["user", "model"])
        self.assertEqual(contents[0].parts[0].text, "Hello.")
        self.assertEqual(contents[1].parts[0].text, "Hi.")

    def test_tool_responses_require_a_valid_matching_call_id_and_name(self) -> None:
        provider = GeminiProvider(client=_FakeClient())
        cases = (
            (None, "lookup", "non-empty tool_call_id"),
            ("", "lookup", "non-empty tool_call_id"),
            ("unknown", "lookup", "no preceding assistant function call"),
            ("call-1", "different", "but its assistant call names 'lookup'"),
        )
        for response_id, response_name, expected_error in cases:
            with self.subTest(response_id=response_id, response_name=response_name):
                request = LLMRequest(
                    messages=[
                        ChatMessage(
                            role="assistant",
                            content="",
                            tool_calls=[
                                {
                                    "call_id": "call-1",
                                    "name": "lookup",
                                    "arguments": {},
                                }
                            ],
                        ),
                        ChatMessage(
                            role="tool",
                            content='{"ok": true}',
                            tool_name=response_name,
                            tool_call_id=response_id,
                        ),
                    ]
                )
                with self.assertRaisesRegex(LLMConfigurationError, expected_error):
                    provider.generate(request)

    def test_tool_calls_with_missing_ids_fail_pydantic_validation(self) -> None:
        with self.assertRaises(ValidationError):
            ChatMessage(
                role="assistant",
                content="",
                tool_calls=[{"name": "lookup", "arguments": {}}],
            )
        with self.assertRaises(ValidationError):
            ChatMessage(
                role="assistant",
                content="",
                tool_calls=[{"call_id": " ", "name": "lookup", "arguments": {}}],
            )

    def test_gemini_response_function_call_without_id_is_rejected(self) -> None:
        raw_response = SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    finish_reason=None,
                    content=SimpleNamespace(
                        parts=[
                            SimpleNamespace(
                                text=None,
                                function_call=SimpleNamespace(
                                    id=None,
                                    name="lookup",
                                    args={},
                                ),
                            )
                        ]
                    ),
                )
            ],
            model_version="gemini-test",
            usage_metadata=None,
        )
        provider = GeminiProvider(client=_FakeClient(response=raw_response))
        with self.assertRaisesRegex(LLMConfigurationError, "did not include a call ID"):
            provider.generate(LLMRequest(messages=[ChatMessage(role="user", content="Look up.")]))

    def test_only_system_messages_raises_configuration_error(self) -> None:
        provider = GeminiProvider(client=_FakeClient())
        request = LLMRequest(messages=[ChatMessage(role="system", content="Only system")])

        with self.assertRaises(LLMConfigurationError):
            provider.generate(request)

    def test_api_error_is_normalized_and_unexpected_errors_propagate(self) -> None:
        api_err = genai_errors.APIError(
            429,
            {"error": {"message": "Rate limit exceeded"}},
        )
        provider_429 = GeminiProvider(client=_FakeClient(exc=api_err))
        with self.assertRaises(LLMAPIError) as ctx:
            provider_429.generate(
                LLMRequest(messages=[ChatMessage(role="user", content="Hi")])
            )
        self.assertEqual(ctx.exception.status_code, 429)
        self.assertTrue(ctx.exception.is_transient)

        provider_bug = GeminiProvider(client=_FakeClient(exc=RuntimeError("unexpected bug")))
        with self.assertRaisesRegex(RuntimeError, "unexpected bug"):
            provider_bug.generate(
                LLMRequest(messages=[ChatMessage(role="user", content="Hi")])
            )

    def test_client_init_passes_api_key_without_network_call(self) -> None:
        with mock.patch("src.agents.gemini_provider.genai.Client") as mock_client_cls:
            GeminiProvider(api_key="test-placeholder-key")
        mock_client_cls.assert_called_once_with(api_key="test-placeholder-key")


if __name__ == "__main__":
    unittest.main()
