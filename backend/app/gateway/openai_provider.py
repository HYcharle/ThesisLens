"""Generic OpenAI-compatible provider (OpenRouter, vLLM, LiteLLM, etc.)."""

from __future__ import annotations

import os

from ._http_provider import HttpModelGateway

_DEFAULT_BASE_URL = "https://api.openai.com/v1"
_DEFAULT_MODEL = "gpt-4o-mini"


class OpenAIProvider(HttpModelGateway):
    """Gateway for any OpenAI-compatible endpoint.

    Works with OpenRouter, vLLM, LiteLLM, LocalAI, or any service that
    implements the /chat/completions API.

    Reads configuration from explicit arguments or environment variables:
      - OPENAI_API_KEY / MODEL_API_KEY
      - OPENAI_BASE_URL / MODEL_BASE_URL
      - OPENAI_MODEL / MODEL_NAME
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
        max_retries: int = 3,
        enable_thinking: bool = False,
    ) -> None:
        resolved_key = (
            api_key
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("MODEL_API_KEY")
            or ""
        )
        if not resolved_key:
            raise ValueError(
                "OpenAI-compatible API key not configured. Set OPENAI_API_KEY or MODEL_API_KEY."
            )

        resolved_url = (
            base_url
            or os.environ.get("OPENAI_BASE_URL")
            or os.environ.get("MODEL_BASE_URL")
            or _DEFAULT_BASE_URL
        )
        resolved_model = (
            model
            or os.environ.get("OPENAI_MODEL")
            or os.environ.get("MODEL_NAME")
            or _DEFAULT_MODEL
        )
        resolved_timeout = timeout or float(os.environ.get("MODEL_TIMEOUT", "120"))

        super().__init__(
            api_key=resolved_key,
            base_url=resolved_url,
            model=resolved_model,
            timeout=resolved_timeout,
            max_retries=max_retries,
            enable_thinking=enable_thinking,
        )
