"""Provider-independent LLM interface and normalized error hierarchy."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from src.models.llm import LLMRequest, LLMResponse


class LLMProviderError(Exception):
    """Base exception for LLM provider failures."""

    def __init__(self, message: str, *, is_transient: bool = False) -> None:
        super().__init__(message)
        self.is_transient = is_transient


class LLMConfigurationError(LLMProviderError):
    """Raised when a provider is missing required credentials or configuration."""


class LLMResponseExhaustedError(LLMProviderError):
    """Raised when a mock provider has no remaining scripted responses."""


class LLMAPIError(LLMProviderError):
    """Raised when an external LLM API returns an error response."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        is_transient: bool = False,
    ) -> None:
        super().__init__(message, is_transient=is_transient)
        self.status_code = status_code


@runtime_checkable
class LLMProvider(Protocol):
    """Protocol implemented by all Proof-of-Skill LLM providers."""

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate a normalized response for the supplied request."""
        ...
