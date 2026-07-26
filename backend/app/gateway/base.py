"""Abstract ModelGateway interface and shared data types."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, AsyncIterator


@dataclass
class CompletionResult:
    """Result of a non-streaming completion."""

    text: str
    input_tokens: int
    output_tokens: int
    model: str
    finish_reason: str


@dataclass
class StreamChunk:
    """A single chunk from a streaming response."""

    delta: str
    finish_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass
class ToolCallRequest:
    """A tool/function call requested by the model."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolCompletionResult:
    """Result of a completion that may include tool calls."""

    text: str
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
    finish_reason: str = ""


class ModelGateway(ABC):
    """Abstract interface for LLM providers.

    All providers must implement these methods. The gateway handles
    completion, streaming, tool-calling, token counting, and cost estimation.
    """

    @abstractmethod
    async def complete(self, messages: list[dict], **kwargs) -> CompletionResult:
        """Send messages and return a complete response."""
        ...

    @abstractmethod
    async def stream(self, messages: list[dict], **kwargs) -> AsyncIterator[StreamChunk]:
        """Send messages and yield streaming chunks."""
        ...

    @abstractmethod
    async def complete_with_tools(
        self, messages: list[dict], tools: list[dict], **kwargs
    ) -> ToolCompletionResult:
        """Send messages with tool definitions; may return tool calls."""
        ...

    @abstractmethod
    async def stream_with_tools(
        self, messages: list[dict], tools: list[dict], **kwargs
    ) -> AsyncIterator[StreamChunk]:
        """Stream a response that may include tool calls."""
        ...

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Estimate the number of tokens in the given text."""
        ...

    @abstractmethod
    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Estimate the cost in USD for the given token counts."""
        ...
