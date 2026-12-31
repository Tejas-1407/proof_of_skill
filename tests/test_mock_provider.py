"""Unit tests for MockLLMProvider."""

from __future__ import annotations

import unittest

from src.agents.llm_provider import LLMProvider, LLMResponseExhaustedError
from src.agents.mock_provider import MockLLMProvider
from src.models.agent import ChatMessage
from src.models.llm import LLMRequest, LLMResponse, LLMToolCall


def _sample_request(text: str) -> LLMRequest:
    return LLMRequest(messages=[ChatMessage(role="user", content=text)])


class TestMockLLMProvider(unittest.TestCase):
    def test_satisfies_llm_provider_protocol(self) -> None:
        provider = MockLLMProvider()
        self.assertIsInstance(provider, LLMProvider)

    def test_single_response_and_request_recording(self) -> None:
        expected = LLMResponse(
            text="Hello candidate.",
            provider="mock",
            model="mock-1",
            finish_reason="STOP",
        )
        provider = MockLLMProvider([expected])

        req = _sample_request("Hi")
        result = provider.generate(req)

        self.assertEqual(result, expected)
        self.assertEqual(len(provider.requests), 1)
        self.assertEqual(provider.requests[0].messages[0].content, "Hi")

    def test_sequential_responses_support_tool_call_flows(self) -> None:
        first = LLMResponse(
            text=None,
            tool_calls=[
                LLMToolCall(call_id="call_1", name="match_skills", arguments={})
            ],
            provider="mock",
            model="mock-1",
            finish_reason="STOP",
        )
        second = LLMResponse(
            text="You have 100% mandatory skill coverage.",
            provider="mock",
            model="mock-1",
            finish_reason="STOP",
        )
        provider = MockLLMProvider([first, second])

        res_1 = provider.generate(_sample_request("Match me"))
        res_2 = provider.generate(_sample_request("Summarize"))

        self.assertEqual(res_1.tool_calls[0].name, "match_skills")
        self.assertEqual(res_2.text, "You have 100% mandatory skill coverage.")
        self.assertEqual(len(provider.requests), 2)

    def test_exhausted_queue_raises_clear_error(self) -> None:
        provider = MockLLMProvider(
            [LLMResponse(text="Only response", provider="mock", model="mock-1")]
        )
        provider.generate(_sample_request("First"))

        with self.assertRaises(LLMResponseExhaustedError):
            provider.generate(_sample_request("Second"))


if __name__ == "__main__":
    unittest.main()
