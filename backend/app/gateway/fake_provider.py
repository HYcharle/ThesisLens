"""Deterministic fake provider for testing. Never makes real API calls."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from .base import (
    CompletionResult,
    ModelGateway,
    StreamChunk,
    ToolCallRequest,
    ToolCompletionResult,
)
from .pricing import estimate_cost


@dataclass
class CallRecord:
    """Record of a single call made to the fake provider."""

    method: str
    messages: list[dict]
    tools: list[dict] | None = None
    kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class ScriptedResponse:
    """A pre-configured response to return for a call.

    Set exactly one of: text, tool_calls, error, or timeout.
    """

    text: str = ""
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    error: Exception | None = None
    timeout: float | None = None  # simulate a timeout (seconds to sleep then raise)
    empty: bool = False  # return empty text
    finish_reason: str = "stop"


class FakeModelProvider(ModelGateway):
    """Deterministic model provider for unit/integration tests.

    Features:
      - Returns preconfigured responses (queue-based or default)
      - Supports scripting tool call sequences
      - Tracks all calls for assertions
      - Simulates token counts deterministically (len(text) // 4)
      - Can simulate errors, timeouts, and empty results
      - NEVER makes real API calls

    Usage:
        provider = FakeModelProvider(default_response="Hello!")
        result = await provider.complete([{"role": "user", "content": "Hi"}])
        assert result.text == "Hello!"

        # Script a tool-call sequence:
        provider = FakeModelProvider(responses=[
            ScriptedResponse(tool_calls=[ToolCallRequest(id="1", name="search", arguments={"q": "test"})]),
            ScriptedResponse(text="Final answer based on search results."),
        ])
    """

    def __init__(
        self,
        *,
        default_response: str = "This is a fake response.",
        responses: list[ScriptedResponse] | None = None,
        model: str = "fake-model",
        stream_chunk_size: int = 10,
    ) -> None:
        self._default_response = default_response
        self._responses: list[ScriptedResponse] = list(responses) if responses else []
        self._response_index = 0
        self._model = model
        self._stream_chunk_size = stream_chunk_size
        self.calls: list[CallRecord] = []

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _next_response(self) -> ScriptedResponse:
        """Get the next scripted response, or fall back to default."""
        if self._response_index < len(self._responses):
            resp = self._responses[self._response_index]
            self._response_index += 1
            return resp
        return ScriptedResponse(text=self._default_response)

    def _record_call(self, method: str, messages: list[dict], tools: list[dict] | None = None, **kwargs) -> None:
        self.calls.append(CallRecord(method=method, messages=messages, tools=tools, kwargs=kwargs))

    async def _maybe_fail(self, resp: ScriptedResponse) -> None:
        """Raise error or simulate timeout if configured."""
        if resp.timeout is not None:
            await asyncio.sleep(resp.timeout)
            raise TimeoutError(f"Simulated timeout after {resp.timeout}s")
        if resp.error is not None:
            raise resp.error

    @staticmethod
    def _token_count(text: str) -> int:
        """Deterministic token estimate: len // 4."""
        return len(text) // 4

    # ------------------------------------------------------------------
    # ModelGateway interface
    # ------------------------------------------------------------------

    async def complete(self, messages: list[dict], **kwargs) -> CompletionResult:
        self._record_call("complete", messages, **kwargs)
        resp = self._next_response()
        await self._maybe_fail(resp)

        text = "" if resp.empty else resp.text
        input_text = " ".join(m.get("content", "") or "" for m in messages)
        input_tokens = self._token_count(input_text)
        output_tokens = self._token_count(text)

        return CompletionResult(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model=self._model,
            finish_reason=resp.finish_reason,
        )

    async def stream(self, messages: list[dict], **kwargs) -> AsyncIterator[StreamChunk]:
        self._record_call("stream", messages, **kwargs)
        resp = self._next_response()
        await self._maybe_fail(resp)

        text = "" if resp.empty else resp.text
        input_text = " ".join(m.get("content", "") or "" for m in messages)
        input_tokens = self._token_count(input_text)

        # Yield text in chunks
        for i in range(0, len(text), self._stream_chunk_size):
            chunk_text = text[i : i + self._stream_chunk_size]
            yield StreamChunk(delta=chunk_text, finish_reason=None)

        # Final chunk with finish_reason and usage
        yield StreamChunk(
            delta="",
            finish_reason=resp.finish_reason,
            input_tokens=input_tokens,
            output_tokens=self._token_count(text),
        )

    async def complete_with_tools(
        self, messages: list[dict], tools: list[dict], **kwargs
    ) -> ToolCompletionResult:
        self._record_call("complete_with_tools", messages, tools=tools, **kwargs)
        resp = self._next_response()
        await self._maybe_fail(resp)

        text = "" if resp.empty else resp.text
        input_text = " ".join(m.get("content", "") or "" for m in messages)
        input_tokens = self._token_count(input_text)
        output_tokens = self._token_count(text)

        finish_reason = resp.finish_reason
        if resp.tool_calls:
            finish_reason = "tool_calls"

        return ToolCompletionResult(
            text=text,
            tool_calls=resp.tool_calls,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model=self._model,
            finish_reason=finish_reason,
        )

    async def stream_with_tools(
        self, messages: list[dict], tools: list[dict], **kwargs
    ) -> AsyncIterator[StreamChunk]:
        self._record_call("stream_with_tools", messages, tools=tools, **kwargs)
        resp = self._next_response()
        await self._maybe_fail(resp)

        text = "" if resp.empty else resp.text
        input_text = " ".join(m.get("content", "") or "" for m in messages)

        for i in range(0, len(text), self._stream_chunk_size):
            chunk_text = text[i : i + self._stream_chunk_size]
            yield StreamChunk(delta=chunk_text, finish_reason=None)

        finish_reason = resp.finish_reason
        if resp.tool_calls:
            finish_reason = "tool_calls"

        yield StreamChunk(
            delta="",
            finish_reason=finish_reason,
            input_tokens=self._token_count(input_text),
            output_tokens=self._token_count(text),
        )

    def count_tokens(self, text: str) -> int:
        return self._token_count(text)

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        return estimate_cost(self._model, input_tokens, output_tokens)

    # ------------------------------------------------------------------
    # Test utilities
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Reset call history and response index."""
        self.calls.clear()
        self._response_index = 0

    @property
    def call_count(self) -> int:
        return len(self.calls)

    @property
    def last_call(self) -> CallRecord | None:
        return self.calls[-1] if self.calls else None
