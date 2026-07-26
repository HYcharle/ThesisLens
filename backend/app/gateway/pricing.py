"""Configurable model pricing table (cost per 1K tokens, in USD)."""

from __future__ import annotations

MODEL_PRICING: dict[str, dict[str, float]] = {
    # Qwen / DashScope models
    "qwen-plus": {"input": 0.0008, "output": 0.002},
    "qwen-turbo": {"input": 0.0003, "output": 0.0006},
    "qwen-max": {"input": 0.02, "output": 0.06},
    "qwen-long": {"input": 0.0005, "output": 0.002},
    "qwen3-235b-a22b": {"input": 0.0004, "output": 0.0016},
    "qwen3-30b-a3b": {"input": 0.0002, "output": 0.0008},
    # OpenRouter-style qualified names
    "qwen/qwen3-235b-a22b": {"input": 0.0004, "output": 0.0016},
    "qwen/qwen3-30b-a3b": {"input": 0.0002, "output": 0.0008},
    # OpenAI models (for reference / fallback usage)
    "gpt-4o": {"input": 0.0025, "output": 0.01},
    "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
    "gpt-4-turbo": {"input": 0.01, "output": 0.03},
    # DeepSeek
    "deepseek-chat": {"input": 0.00027, "output": 0.0011},
    "deepseek-reasoner": {"input": 0.00055, "output": 0.00219},
}

# Default pricing when model is unknown
_DEFAULT_PRICING = {"input": 0.001, "output": 0.002}


def estimate_cost(model_name: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate cost in USD for a given model and token counts.

    Pricing is per 1K tokens. Falls back to a default rate for unknown models.
    """
    pricing = MODEL_PRICING.get(model_name, _DEFAULT_PRICING)
    input_cost = (input_tokens / 1000.0) * pricing["input"]
    output_cost = (output_tokens / 1000.0) * pricing["output"]
    return input_cost + output_cost


def register_pricing(model_name: str, input_per_1k: float, output_per_1k: float) -> None:
    """Register or update pricing for a model at runtime."""
    MODEL_PRICING[model_name] = {"input": input_per_1k, "output": output_per_1k}
