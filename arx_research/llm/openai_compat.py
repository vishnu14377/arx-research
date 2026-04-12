"""OpenAI-compatible backend for local models (ollama, vLLM, etc.).

Uses the openai Python SDK pointed at a custom base URL.
"""

from __future__ import annotations

import asyncio
import logging
import os

import openai

from arx_research.llm.backend import LLMBackend, LLMResponse

logger = logging.getLogger(__name__)

_MAX_RETRIES = 3
_BASE_DELAY = 2.0
_TIMEOUT = 120.0


class OpenAICompatBackend(LLMBackend):
    """OpenAI-compatible backend for local or third-party models.

    Parameters
    ----------
    model : Model identifier (e.g. ``llama3``, ``mistral``).
    temperature : Default sampling temperature.
    max_tokens : Maximum response tokens.
    api_key_env : Environment variable for API key (default: ``OPENAI_API_KEY``).
    base_url : Custom base URL (e.g. ``http://localhost:11434/v1`` for ollama).
    """

    def __init__(
        self,
        model: str = "llama3",
        temperature: float = 0.7,
        max_tokens: int = 4096,
        api_key_env: str = "OPENAI_API_KEY",
        base_url: str | None = None,
    ) -> None:
        super().__init__(model=model, temperature=temperature, max_tokens=max_tokens)
        api_key = os.environ.get(api_key_env, "not-needed")
        self._client = openai.AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=_TIMEOUT,
        )

    async def complete(
        self,
        system: str,
        user: str,
        temperature: float | None = None,
    ) -> LLMResponse:
        """Send a completion request via OpenAI-compatible API."""
        temp = temperature if temperature is not None else self.temperature
        last_exc: Exception | None = None

        for attempt in range(_MAX_RETRIES + 1):
            try:
                response = await self._client.chat.completions.create(
                    model=self.model,
                    temperature=temp,
                    max_tokens=self.max_tokens,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                )
                choice = response.choices[0]
                content = choice.message.content or ""
                usage = response.usage
                tokens_in = usage.prompt_tokens if usage else 0
                tokens_out = usage.completion_tokens if usage else 0

                logger.info(
                    "OpenAI-compat %s: in=%d out=%d",
                    self.model, tokens_in, tokens_out,
                )

                return LLMResponse(
                    content=content,
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    model=self.model,
                )

            except openai.RateLimitError as exc:
                last_exc = exc
                delay = _BASE_DELAY * (2 ** attempt)
                logger.warning(
                    "Rate limited, retry %d/%d in %.1fs",
                    attempt + 1, _MAX_RETRIES, delay,
                )
                await asyncio.sleep(delay)

            except openai.APIStatusError as exc:
                if exc.status_code in {429, 500, 502, 503, 529}:
                    last_exc = exc
                    delay = _BASE_DELAY * (2 ** attempt)
                    logger.warning(
                        "Retryable status %d, retry %d/%d in %.1fs",
                        exc.status_code, attempt + 1, _MAX_RETRIES, delay,
                    )
                    await asyncio.sleep(delay)
                else:
                    raise

        raise RuntimeError(
            f"OpenAI-compat API call failed after {_MAX_RETRIES} retries"
        ) from last_exc
