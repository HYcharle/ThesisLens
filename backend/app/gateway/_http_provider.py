"""Shared HTTP provider logic for OpenAI-compatible APIs.

Handles request building, SSE stream parsing, retry with exponential backoff,
and token counting. Used by both QwenProvider and OpenAIProvider.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, AsyncIterator

import httpx

from .base import (
    CompletionResult,
    ModelGateway,
    StreamChunk,
    ToolCallRequest,
    ToolCompletionResult,
)
from .pricing import estimate_cost

logger = logging.getLogger(__name__)

# HTTP status codes that warrant a retry
_RETRYABLE_STATUS = {429, 500, 502, 503}
_MAX_RETRIES = 3
_BASE_BACKOFF = 1.0  # seconds


def _count_tokens_fallback(text: str) -> int:
    """Rough token estimate: ~4 chars per token."""
    return len(text) // 4


def _try_tiktoken_count(text: str, model: str) -> int | None:
    """Attempt token counting via tiktoken; returns None if unavailable."""
    try:
        import tiktoken

        try:
            enc = tiktoken.encoding_for_model(model)
        except KeyError:
            enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except ImportError:
        return None


class HttpModelGateway(ModelGateway):
    """Base implementation for OpenAI-compatible HTTP APIs.

    Subclasses set default base_url, model, and any provider-specific headers.
    """

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        timeout: float = 120.0,
        max_retries: int = _MAX_RETRIES,
        enable_thinking: bool = False,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout = timeout
        self._max_retries = max_retries
        self._enable_thinking = enable_thinking
        self._client: httpx.AsyncClient | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            import os
            ssl_verify = os.environ.get("SSL_VERIFY", "true").lower() != "false"
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                timeout=httpx.Timeout(self._timeout, connect=10.0),
                verify=ssl_verify,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
            )
        return self._client

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    # ------------------------------------------------------------------
    # Request helpers
    # ------------------------------------------------------------------

    def _build_payload(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        stream: bool = False,
        **kwargs,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": kwargs.pop("model", None) or self._model,
            "messages": messages,
            "stream": stream,
        }
        if self._enable_thinking:
            payload["enable_thinking"] = True
        else:
            payload.setdefault("temperature", kwargs.pop("temperature", 0))

        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = kwargs.pop("tool_choice", "auto")

        # Pass through common optional params
        for key in ("max_tokens", "top_p", "stop", "presence_penalty", "frequency_penalty"):
            if key in kwargs:
                payload[key] = kwargs.pop(key)

        return payload

    # ------------------------------------------------------------------
    # Retry logic
    # ------------------------------------------------------------------

    async def _request_with_retry(self, payload: dict) -> httpx.Response:
        """POST /chat/completions with retry on transient errors."""
        client = await self._get_client()
        last_exc: Exception | None = None

        for attempt in range(self._max_retries):
            try:
                resp = await client.post("/chat/completions", json=payload)
                if resp.status_code in _RETRYABLE_STATUS:
                    raise httpx.HTTPStatusError(
                        f"Retryable status {resp.status_code}",
                        request=resp.request,
                        response=resp,
                    )
                if resp.status_code >= 400:
                    # Non-retryable client error
                    raise httpx.HTTPStatusError(
                        f"API error {resp.status_code}: {resp.text[:500]}",
                        request=resp.request,
                        response=resp,
                    )
                return resp
            except (httpx.HTTPStatusError, httpx.TransportError) as exc:
                last_exc = exc
                if attempt + 1 < self._max_retries:
                    backoff = _BASE_BACKOFF * (2**attempt)
                    logger.warning(
                        "Request failed (attempt %d/%d), retrying in %.1fs: %s",
                        attempt + 1,
                        self._max_retries,
                        backoff,
                        str(exc)[:200],
                    )
                    await asyncio.sleep(backoff)
                else:
                    logger.error("Request failed after %d attempts: %s", self._max_retries, str(exc)[:200])

        raise RuntimeError(f"Model API request failed after {self._max_retries} retries") from last_exc

    # ------------------------------------------------------------------
    # SSE stream helper
    # ------------------------------------------------------------------

    async def _stream_request(self, payload: dict) -> AsyncIterator[StreamChunk]:
        """POST with stream=True and parse SSE lines."""
        client = await self._get_client()
        last_exc: Exception | None = None

        for attempt in range(self._max_retries):
            try:
                async with client.stream("POST", "/chat/completions", json=payload) as resp:
                    if resp.status_code in _RETRYABLE_STATUS:
                        raise httpx.HTTPStatusError(
                            f"Retryable status {resp.status_code}",
                            request=resp.request,
                            response=resp,
                        )
                    if resp.status_code >= 400:
                        body = await resp.aread()
                        raise httpx.HTTPStatusError(
                            f"API error {resp.status_code}: {body.decode()[:500]}",
                            request=resp.request,
                            response=resp,
                        )

                    async for chunk in self._parse_sse(resp):
                        yield chunk
                    return  # success, exit retry loop

            except (httpx.HTTPStatusError, httpx.TransportError) as exc:
                last_exc = exc
                if attempt + 1 < self._max_retries:
                    backoff = _BASE_BACKOFF * (2**attempt)
                    logger.warning(
                        "Stream failed (attempt %d/%d), retrying in %.1fs: %s",
                        attempt + 1,
                        self._max_retries,
                        backoff,
                        str(exc)[:200],
                    )
                    await asyncio.sleep(backoff)

        raise RuntimeError(f"Stream request failed after {self._max_retries} retries") from last_exc

    @staticmethod
    async def _parse_sse(response: httpx.Response) -> AsyncIterator[StreamChunk]:
        """Parse Server-Sent Events from an httpx streaming response."""
        buffer = ""
        async for raw_bytes in response.aiter_bytes():
            buffer += raw_bytes.decode("utf-8", errors="replace")
            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                line = line.strip()
                if not line or line.startswith(":"):
                    continue
                if line.startswith("data: "):
                    data_str = line[6:]
                    if data_str.strip() == "[DONE]":
                        return
                    try:
                        data = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    yield HttpModelGateway._chunk_from_sse_data(data)

    @staticmethod
    def _chunk_from_sse_data(data: dict) -> StreamChunk:
        choice = (data.get("choices") or [{}])[0]
        delta_obj = choice.get("delta", {})
        delta_text = delta_obj.get("content", "") or ""
        finish_reason = choice.get("finish_reason")
        usage = data.get("usage") or {}
        return StreamChunk(
            delta=delta_text,
            finish_reason=finish_reason,
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
        )

    # ------------------------------------------------------------------
    # Response parsing
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_completion(data: dict, model: str) -> CompletionResult:
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message", {})
        usage = data.get("usage") or {}
        return CompletionResult(
            text=message.get("content", "") or "",
            input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
            model=data.get("model", model),
            finish_reason=choice.get("finish_reason", "stop"),
        )

    @staticmethod
    def _parse_tool_completion(data: dict, model: str) -> ToolCompletionResult:
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message", {})
        usage = data.get("usage") or {}

        tool_calls: list[ToolCallRequest] = []
        for tc in message.get("tool_calls") or []:
            fn = tc.get("function", {})
            args_raw = fn.get("arguments", "{}")
            try:
                arguments = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
            except json.JSONDecodeError:
                arguments = {"_raw": args_raw}
            tool_calls.append(
                ToolCallRequest(
                    id=tc.get("id", ""),
                    name=fn.get("name", ""),
                    arguments=arguments,
                )
            )

        return ToolCompletionResult(
            text=message.get("content", "") or "",
            tool_calls=tool_calls,
            input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
            model=data.get("model", model),
            finish_reason=choice.get("finish_reason", "stop"),
        )

    # ------------------------------------------------------------------
    # ModelGateway interface
    # ------------------------------------------------------------------

    async def complete(self, messages: list[dict], **kwargs) -> CompletionResult:
        payload = self._build_payload(messages, stream=False, **kwargs)
        resp = await self._request_with_retry(payload)
        return self._parse_completion(resp.json(), self._model)

    async def stream(self, messages: list[dict], **kwargs) -> AsyncIterator[StreamChunk]:
        payload = self._build_payload(messages, stream=True, **kwargs)
        async for chunk in self._stream_request(payload):
            yield chunk

    async def complete_with_tools(
        self, messages: list[dict], tools: list[dict], **kwargs
    ) -> ToolCompletionResult:
        payload = self._build_payload(messages, tools=tools, stream=False, **kwargs)
        resp = await self._request_with_retry(payload)
        return self._parse_tool_completion(resp.json(), self._model)

    async def stream_with_tools(
        self, messages: list[dict], tools: list[dict], **kwargs
    ) -> AsyncIterator[StreamChunk]:
        payload = self._build_payload(messages, tools=tools, stream=True, **kwargs)
        async for chunk in self._stream_request(payload):
            yield chunk

    def count_tokens(self, text: str) -> int:
        result = _try_tiktoken_count(text, self._model)
        if result is not None:
            return result
        return _count_tokens_fallback(text)

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        return estimate_cost(self._model, input_tokens, output_tokens)
