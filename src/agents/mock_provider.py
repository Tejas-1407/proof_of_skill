"""Deterministic offline LLM provider for unit tests and local development."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence

from src.agents.llm_provider import LLMResponseExhaustedError
from src.models.llm import LLMRequest, LLMResponse


class MockLLMProvider:
    """Scripted LLM provider returning preconfigured normalized responses.

    Works completely offline without API keys or network access. Each call to
    :meth:`generate` pops the next configured response and records the request
    for assertion in tests.
    """

    def __init__(self, responses: Sequence[LLMResponse] = ()) -> None:
        self._responses: deque[LLMResponse] = deque(
            response.model_copy(deep=True) for response in responses
        )
        self.requests: list[LLMRequest] = []

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Return the next scripted response, or raise when exhausted."""
        self.requests.append(request.model_copy(deep=True))
        if not self._responses:
            raise LLMResponseExhaustedError(
                "MockLLMProvider has no remaining configured responses."
            )
        return self._responses.popleft().model_copy(deep=True)
