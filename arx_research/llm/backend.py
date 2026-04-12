"""Abstract LLM backend interface for arx-research.

All LLM calls go through this interface. Concrete implementations
for Anthropic and OpenAI-compatible endpoints in sibling modules.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class LLMResponse:
    """Response from an LLM completion call."""
    content: str
    tokens_in: int
    tokens_out: int
    model: str


class LLMBackend(ABC):
    """Abstract base class for LLM backends.

    Parameters
    ----------
    model : Model identifier string.
    temperature : Sampling temperature (0.0–2.0).
    max_tokens : Maximum tokens in the response.
    """

    def __init__(
        self,
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 4096,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    @abstractmethod
    async def complete(
        self,
        system: str,
        user: str,
        temperature: float | None = None,
    ) -> LLMResponse:
        """Send a completion request and return the response.

        Parameters
        ----------
        system : System prompt.
        user : User message.
        temperature : Override the default temperature for this call.

        Returns
        -------
        LLMResponse with content, token counts, and model name.
        """
        ...
