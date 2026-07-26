"""Tool registry system with base classes, validation, timeout, and logging."""

import asyncio
import hashlib
import json
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

MAX_RESULT_LENGTH = 4000


@dataclass
class ToolResult:
    """Result of a tool execution."""

    success: bool
    data: dict
    error: str | None = None
    duration_ms: int = 0


class BaseTool(ABC):
    """Abstract base class for all tools."""

    name: str = ""
    description: str = ""
    parameters: type[BaseModel] = BaseModel

    @abstractmethod
    async def execute(self, params: BaseModel, workspace_id: str, **kwargs: Any) -> dict:
        """Execute the tool with validated parameters.

        Args:
            params: Validated Pydantic model instance.
            workspace_id: The workspace context.
            **kwargs: Optional dependencies (db_session, retrieval_engine, etc.)

        Returns:
            JSON-serializable dict with results.
        """
        ...

    def to_openai_schema(self) -> dict:
        """Convert tool to OpenAI function calling format."""
        schema = self.parameters.model_json_schema()
        # Remove pydantic-specific keys
        schema.pop("title", None)
        schema.pop("$defs", None)

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
            },
        }


def truncate_result(data: dict, max_length: int = MAX_RESULT_LENGTH) -> dict:
    """Truncate long string values in result data."""
    serialized = json.dumps(data, ensure_ascii=False)
    if len(serialized) <= max_length:
        return data

    # Truncate list fields
    truncated = {}
    for key, value in data.items():
        if isinstance(value, list) and len(value) > 0:
            # Binary search for how many items fit
            kept = []
            for item in value:
                test = {**truncated, key: kept + [item]}
                if len(json.dumps(test, ensure_ascii=False)) > max_length - 100:
                    break
                kept.append(item)
            total = len(value)
            truncated[key] = kept
            truncated["_truncation_note"] = f"[truncated, showing first {len(kept)} of {total} results]"
        elif isinstance(value, str) and len(value) > max_length:
            truncated[key] = value[:max_length] + f"... [truncated, {len(value)} chars total]"
        else:
            truncated[key] = value
    return truncated


class ToolRegistry:
    """Registry for managing and executing tools."""

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}
        self._recent_calls: list[dict] = []  # For duplicate detection
        self._max_recent: int = 50

    def register(self, tool: BaseTool) -> None:
        """Register a tool instance."""
        if tool.name in self._tools:
            logger.warning(f"Tool '{tool.name}' is being re-registered (overwriting).")
        self._tools[tool.name] = tool
        logger.info(f"Registered tool: {tool.name}")

    def get(self, name: str) -> BaseTool:
        """Get a tool by name. Raises KeyError if not found."""
        if name not in self._tools:
            available = ", ".join(sorted(self._tools.keys()))
            raise KeyError(f"Tool '{name}' not found. Available tools: {available}")
        return self._tools[name]

    @property
    def tools(self) -> dict[str, BaseTool]:
        """Read-only-style access used by the agent orchestration layer."""
        return self._tools

    def get_schema(self, name: str) -> type[BaseModel] | None:
        """Return the Pydantic input model for a registered tool."""
        tool = self._tools.get(name)
        return tool.parameters if tool else None

    def get_definition(self, name: str) -> dict | None:
        """Return one tool in OpenAI function-calling format."""
        tool = self._tools.get(name)
        return tool.to_openai_schema() if tool else None

    def list_tools(self) -> list[dict]:
        """List all tools in OpenAI function calling format."""
        return [tool.to_openai_schema() for tool in self._tools.values()]

    def get_schemas(self) -> list[dict]:
        """Get schemas for model function calling (alias for list_tools)."""
        return self.list_tools()

    def is_duplicate_call(self, name: str, arguments: dict, window_seconds: float = 30.0) -> bool:
        """Check if the same tool+args was called recently."""
        now = time.time()
        call_hash = self._hash_call(name, arguments)

        # Clean old entries
        self._recent_calls = [
            c for c in self._recent_calls if now - c["timestamp"] < window_seconds
        ]

        for call in self._recent_calls:
            if call["hash"] == call_hash:
                return True
        return False

    def _hash_call(self, name: str, arguments: dict) -> str:
        """Create a hash for a tool call."""
        payload = json.dumps({"name": name, "args": arguments}, sort_keys=True, ensure_ascii=False)
        return hashlib.md5(payload.encode()).hexdigest()

    def _record_call(self, name: str, arguments: dict) -> None:
        """Record a tool call for duplicate detection."""
        self._recent_calls.append({
            "hash": self._hash_call(name, arguments),
            "name": name,
            "timestamp": time.time(),
        })
        # Trim to max size
        if len(self._recent_calls) > self._max_recent:
            self._recent_calls = self._recent_calls[-self._max_recent:]

    async def execute(
        self,
        name: str,
        arguments: dict,
        workspace_id: str,
        timeout: float = 60,
        **kwargs: Any,
    ) -> ToolResult:
        """Execute a tool by name with validation, timeout, and logging.

        Args:
            name: Tool name.
            arguments: Raw arguments dict (will be validated via Pydantic).
            workspace_id: Workspace context.
            timeout: Max execution time in seconds.
            **kwargs: Passed to tool.execute (db_session, retrieval_engine, etc.)

        Returns:
            ToolResult with success status, data, error, and duration.
        """
        start_time = time.time()

        # Get tool
        try:
            tool = self.get(name)
        except KeyError as e:
            return ToolResult(success=False, data={}, error=str(e), duration_ms=0)

        # Validate arguments via Pydantic
        try:
            params = tool.parameters.model_validate(arguments)
        except ValidationError as e:
            errors = []
            for err in e.errors():
                loc = " -> ".join(str(l) for l in err["loc"])
                errors.append(f"{loc}: {err['msg']}")
            error_msg = f"Parameter validation failed for tool '{name}': {'; '.join(errors)}"
            logger.warning(error_msg)
            return ToolResult(
                success=False,
                data={},
                error=error_msg,
                duration_ms=int((time.time() - start_time) * 1000),
            )

        # Record call for duplicate detection
        self._record_call(name, arguments)

        # Execute with timeout
        try:
            result_data = await asyncio.wait_for(
                tool.execute(params, workspace_id, **kwargs),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            duration_ms = int((time.time() - start_time) * 1000)
            error_msg = f"Tool '{name}' timed out after {timeout}s"
            logger.error(error_msg)
            return ToolResult(success=False, data={}, error=error_msg, duration_ms=duration_ms)
        except Exception as e:
            duration_ms = int((time.time() - start_time) * 1000)
            error_msg = f"Tool '{name}' execution error: {type(e).__name__}: {e}"
            logger.exception(f"Tool '{name}' failed")
            return ToolResult(success=False, data={}, error=error_msg, duration_ms=duration_ms)

        duration_ms = int((time.time() - start_time) * 1000)

        # Truncate long results
        result_data = truncate_result(result_data)

        # Log execution
        args_summary = json.dumps(arguments, ensure_ascii=False)
        if len(args_summary) > 200:
            args_summary = args_summary[:200] + "..."
        logger.info(
            f"Tool '{name}' executed successfully | args={args_summary} | "
            f"duration={duration_ms}ms | keys={list(result_data.keys())}"
        )

        return ToolResult(success=True, data=result_data, error=None, duration_ms=duration_ms)
