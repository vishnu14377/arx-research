"""Anthropic Claude backend for arx-research.

3 retries with exponential backoff on 429 (rate limit) and 529 (overloaded).
120s timeout per call. Token usage logged.
"""

from __future__ import annotations

import asyncio
import logging
import os

import anthropic

from arx_research.llm.backend import LLMBackend, LLMResponse

logger = logging.getLogger(__name__)

# Retry config
_MAX_RETRIES = 3
_BASE_DELAY = 2.0  # seconds
_TIMEOUT = 120.0  # seconds
_RETRYABLE_STATUS_CODES = {429, 529}


class AnthropicBackend(LLMBackend):
    """Claude backend via the Anthropic API.

    Parameters
    ----------
    model : Model identifier (e.g. ``claude-opus-4-5``).
    temperature : Default sampling temperature.
    max_tokens : Maximum response tokens.
    api_key_env : Environment variable name holding the API key.
    """

    def __init__(
        self,
        model: str = "claude-opus-4-5",
        temperature: float = 0.7,
        max_tokens: int = 4096,
        api_key_env: str = "ANTHROPIC_API_KEY",
    ) -> None:
        super().__init__(model=model, temperature=temperature, max_tokens=max_tokens)
        api_key = os.environ.get(api_key_env, "")
        self._client = anthropic.AsyncAnthropic(
            api_key=api_key,
            timeout=_TIMEOUT,
        )

    async def complete(
        self,
        system: str,
        user: str,
        temperature: float | None = None,
    ) -> LLMResponse:
        """Send a completion request to Claude with retry logic.

        Retries up to 3 times with exponential backoff on 429/529 errors.
        """
        temp = temperature if temperature is not None else self.temperature
        last_exc: Exception | None = None

        for attempt in range(_MAX_RETRIES + 1):
            try:
                response = await self._client.messages.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    temperature=temp,
                    system=system,
                    messages=[{"role": "user", "content": user}],
                )
                tokens_in = response.usage.input_tokens
                tokens_out = response.usage.output_tokens
                content = ""
                for block in response.content:
                    if block.type == "text":
                        content += block.text

                logger.info(
                    "Anthropic %s: in=%d out=%d",
                    self.model, tokens_in, tokens_out,
                )

                return LLMResponse(
                    content=content,
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    model=self.model,
                )

            except anthropic.RateLimitError as exc:
                last_exc = exc
                delay = _BASE_DELAY * (2 ** attempt)
                logger.warning(
                    "Rate limited (429), retry %d/%d in %.1fs",
                    attempt + 1, _MAX_RETRIES, delay,
                )
                await asyncio.sleep(delay)

            except anthropic.InternalServerError as exc:
                # 529 overloaded comes through as InternalServerError
                last_exc = exc
                delay = _BASE_DELAY * (2 ** attempt)
                logger.warning(
                    "Server overloaded (5xx), retry %d/%d in %.1fs",
                    attempt + 1, _MAX_RETRIES, delay,
                )
                await asyncio.sleep(delay)

            except anthropic.APIStatusError as exc:
                if exc.status_code in _RETRYABLE_STATUS_CODES:
                    last_exc = exc
                    delay = _BASE_DELAY * (2 ** attempt)
                    logger.warning(
                        "Retryable status %d, retry %d/%d in %.1fs",
                        exc.status_code, attempt + 1, _MAX_RETRIES, delay,
                    )
                    await asyncio.sleep(delay)
                else:
                    raise

        # All retries exhausted
        raise RuntimeError(
            f"Anthropic API call failed after {_MAX_RETRIES} retries"
        ) from last_exc
