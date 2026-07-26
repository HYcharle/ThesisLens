"""Model Gateway - unified interface for LLM providers.

Usage:
    from app.gateway import create_gateway

    gateway = create_gateway()  # uses settings.model_provider
    result = await gateway.complete([{"role": "user", "content": "Hello"}])
"""

from __future__ import annotations

import logging
from typing import Any

from .base import (
    CompletionResult,
    ModelGateway,
    StreamChunk,
    ToolCallRequest,
    ToolCompletionResult,
)
from .fake_provider import FakeModelProvider, ScriptedResponse
from .openai_provider import OpenAIProvider
from .pricing import MODEL_PRICING, estimate_cost, register_pricing
from .qwen_provider import QwenProvider

logger = logging.getLogger(__name__)

__all__ = [
    "create_gateway",
    "ModelGateway",
    "CompletionResult",
    "StreamChunk",
    "ToolCallRequest",
    "ToolCompletionResult",
    "FakeModelProvider",
    "ScriptedResponse",
    "QwenProvider",
    "OpenAIProvider",
    "MODEL_PRICING",
    "estimate_cost",
    "register_pricing",
]


def create_gateway(provider: str | None = None, **kwargs: Any) -> ModelGateway:
    """Factory function to create a ModelGateway instance.

    Args:
        provider: One of "qwen", "openai", "fake". If None, reads from
                  app settings (settings.model_provider).
        **kwargs: Passed through to the provider constructor.
                  Common keys: api_key, base_url, model, timeout, max_retries.

    Returns:
        A configured ModelGateway instance.

    Raises:
        ValueError: If the provider name is unknown.
    """
    if provider is None:
        try:
            from app.config import settings
            provider = settings.model_provider
        except ImportError:
            provider = "qwen"

    provider = provider.lower().strip()

    if provider == "qwen":
        try:
            return _create_qwen_gateway(**kwargs)
        except (ValueError, Exception) as e:
            logger.warning("Qwen provider unavailable (%s), falling back to FakeProvider", e)
            return FakeModelProvider(**kwargs)
    elif provider == "openai":
        try:
            return _create_openai_gateway(**kwargs)
        except (ValueError, Exception) as e:
            logger.warning("OpenAI provider unavailable (%s), falling back to FakeProvider", e)
            return FakeModelProvider(**kwargs)
    elif provider == "fake":
        return FakeModelProvider(**kwargs)
    else:
        raise ValueError(
            f"Unknown model provider: {provider!r}. Supported: 'qwen', 'openai', 'fake'."
        )


def _create_qwen_gateway(**kwargs: Any) -> QwenProvider:
    """Create QwenProvider, filling defaults from app settings if available."""
    try:
        from app.config import settings

        kwargs.setdefault("api_key", settings.model_api_key or None)
        kwargs.setdefault("base_url", settings.model_base_url or None)
        kwargs.setdefault("model", settings.model_name or None)
    except ImportError:
        pass
    return QwenProvider(**kwargs)


def _create_openai_gateway(**kwargs: Any) -> OpenAIProvider:
    """Create OpenAIProvider, filling defaults from app settings if available."""
    try:
        from app.config import settings

        kwargs.setdefault("api_key", settings.model_fallback_api_key or settings.model_api_key or None)
        kwargs.setdefault("base_url", settings.model_fallback_base_url or None)
        kwargs.setdefault("model", settings.model_fallback_name or None)
    except ImportError:
        pass
    return OpenAIProvider(**kwargs)
