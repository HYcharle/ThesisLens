"""Qwen / DashScope provider using the OpenAI-compatible API."""

from __future__ import annotations

import os

from ._http_provider import HttpModelGateway

_DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
_DEFAULT_MODEL = "qwen-plus"


class QwenProvider(HttpModelGateway):
    """Gateway for Alibaba Qwen models via DashScope.

    Reads configuration from explicit arguments or environment variables:
      - LLM_API_KEY / DASHSCOPE_API_KEY / QWEN_API_KEY
      - LLM_BASE_URL / QWEN_BASE_URL
      - LLM_MODEL / QWEN_MODEL
      - LLM_TIMEOUT / QWEN_TIMEOUT
      - LLM_ENABLE_THINKING / QWEN_ENABLE_THINKING
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
        max_retries: int = 3,
        enable_thinking: bool | None = None,
    ) -> None:
        resolved_key = (
            api_key
            or os.environ.get("LLM_API_KEY")
            or os.environ.get("DASHSCOPE_API_KEY")
            or os.environ.get("QWEN_API_KEY")
            or ""
        )
        if not resolved_key:
            raise ValueError(
                "Qwen API key not configured. Set LLM_API_KEY, DASHSCOPE_API_KEY, or QWEN_API_KEY."
            )

        resolved_url = (
            base_url
            or os.environ.get("LLM_BASE_URL")
            or os.environ.get("QWEN_BASE_URL")
            or _DEFAULT_BASE_URL
        )
        resolved_model = (
            model
            or os.environ.get("LLM_MODEL")
            or os.environ.get("QWEN_MODEL")
            or _DEFAULT_MODEL
        )
        resolved_timeout = timeout or float(
            os.environ.get("LLM_TIMEOUT", os.environ.get("QWEN_TIMEOUT", "120"))
        )

        if enable_thinking is None:
            enable_thinking = (
                os.environ.get("LLM_ENABLE_THINKING", os.environ.get("QWEN_ENABLE_THINKING", "false")).lower()
                == "true"
            )

        super().__init__(
            api_key=resolved_key,
            base_url=resolved_url,
            model=resolved_model,
            timeout=resolved_timeout,
            max_retries=max_retries,
            enable_thinking=enable_thinking,
        )
