"""AgentHarness – the top-level orchestrator for FinScope agent runs."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from typing import Any, Callable, Coroutine

from app.agent.graph import (
    ANALYZE,
    CLASSIFY,
    COMPLETE,
    DRAFT,
    EVIDENCE_GATE,
    FAILED,
    HUMAN_REVIEW,
    PLAN,
    RESEARCH_LOOP,
    SELECT_DOCUMENTS,
    VERIFY,
    StateGraph,
    build_default_graph,
)
from app.agent.nodes import (
    analyze_node,
    classify_node,
    draft_node,
    evidence_gate_node,
    human_review_node,
    plan_node,
    research_loop_node,
    select_documents_node,
    verify_node,
)
from app.agent.state import AgentState

logger = logging.getLogger(__name__)

# Type for the async event callback used for SSE streaming.
EventCallback = Callable[[dict[str, Any]], Coroutine[Any, Any, None]]

# Error classification constants
MODEL_ERROR = "MODEL_ERROR"
TOOL_ERROR = "TOOL_ERROR"
TIMEOUT = "TIMEOUT"
BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
CANCELLED = "CANCELLED"


class AgentHarness:
    """
    Orchestrates a full agent run: builds the state graph, manages budgets,
    handles retries/fallbacks, persists state, and emits events.
    """

    def __init__(
        self,
        gateway: Any,  # ModelGateway from app.gateway.base
        tool_registry: Any,  # ToolRegistry from app.tools.registry
        db_session: Any = None,
        retrieval_engine: Any = None,
        fallback_gateway: Any = None,
        event_callback: EventCallback | None = None,
        *,
        max_steps: int = 30,
        token_budget: int = 200_000,
        tool_timeout: float = 60.0,
        model_timeout: float = 120.0,
        model_retries: int = 3,
        retry_backoff_base: float = 1.0,
    ) -> None:
        self.gateway = gateway
        self.tool_registry = tool_registry
        self.db_session = db_session
        self.retrieval_engine = retrieval_engine
        self.fallback_gateway = fallback_gateway
        self.event_callback = event_callback

        self.max_steps = max_steps
        self.token_budget = token_budget
        self.tool_timeout = tool_timeout
        self.model_timeout = model_timeout
        self.model_retries = model_retries
        self.retry_backoff_base = retry_backoff_base

        # Active runs keyed by run_id for cancel/resume support.
        self._active_runs: dict[str, AgentState] = {}
        self._cancel_flags: dict[str, bool] = {}
        self._checkpoints: dict[str, dict] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run(
        self,
        workspace_id: str,
        user_query: str,
        task_type: str = "research",
        conversation_id: str | None = None,
        run_id: str | None = None,
        conversation_history: list[dict] | None = None,
        template_id: str | None = None,
    ) -> AgentState:
        """Execute a full agent run and return the final state."""
        state = AgentState(
            run_id=run_id or uuid.uuid4().hex,
            workspace_id=workspace_id,
            user_query=user_query,
            contextualized_query=user_query,
            conversation_history=list(conversation_history or []),
            task_type=task_type,
            conversation_id=conversation_id,
            template_id=template_id,
            max_steps=self.max_steps,
            status="running",
            started_at=time.time(),
        )
        self._active_runs[state.run_id] = state
        self._cancel_flags[state.run_id] = False

        await self._emit("run.started", {
            "run_id": state.run_id,
            "workspace_id": workspace_id,
            "task_type": task_type,
        })

        graph = self._build_graph()

        try:
            state = await graph.run(state)
        except asyncio.CancelledError:
            state.status = "cancelled"
            state.error = "Run cancelled by user."
            state.current_step = FAILED
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unhandled error in agent run %s", state.run_id)
            state.status = "failed"
            state.error = f"{type(exc).__name__}: {exc}"
            state.current_step = FAILED

        # Final event
        if state.status == "completed":
            await self._emit("run.completed", {
                "run_id": state.run_id,
                "answer": state.answer,
                "cost": state.cost,
                "input_tokens": state.input_tokens,
                "output_tokens": state.output_tokens,
                "step_count": state.step_count,
            })
        elif state.status == "paused":
            await self._emit(
                "approval.required",
                {
                    "run_id": state.run_id,
                    "status": "paused",
                    "reason": "Risk review requires human approval.",
                },
            )
        else:
            await self._emit("run.failed", {
                "run_id": state.run_id,
                "status": state.status,
                "error": state.error,
            })

        # Persist final state
        await self._persist_state(state)
        self._active_runs.pop(state.run_id, None)
        self._cancel_flags.pop(state.run_id, None)
        return state

    async def cancel(self, run_id: str) -> None:
        """Request cancellation of an active run."""
        self._cancel_flags[run_id] = True
        state = self._active_runs.get(run_id)
        if state:
            state.status = "cancelled"
            state.error = "Cancelled by user."
            state.current_step = FAILED
        await self._emit("run.failed", {"run_id": run_id, "status": "cancelled", "error": "Cancelled by user."})

    async def resume(self, run_id: str) -> AgentState | None:
        """Resume a paused run from its checkpoint."""
        checkpoint = self._checkpoints.get(run_id)
        if checkpoint is None:
            logger.warning("No checkpoint found for run %s", run_id)
            return None

        state = AgentState.from_dict(checkpoint)
        state.status = "running"
        state.needs_approval = False
        self._active_runs[run_id] = state
        self._cancel_flags[run_id] = False

        graph = self._build_graph()
        state = await graph.run(state)

        await self._persist_state(state)
        self._active_runs.pop(run_id, None)
        return state

    async def approve(self, run_id: str) -> AgentState | None:
        """Approve a run waiting for human review, then resume it."""
        checkpoint = self._checkpoints.get(run_id)
        if checkpoint is None:
            logger.warning("No checkpoint found for run %s", run_id)
            return None

        state = AgentState.from_dict(checkpoint)
        state.needs_approval = False
        state.status = "running"
        # Advance past HUMAN_REVIEW to COMPLETE
        state.current_step = COMPLETE
        state.status = "completed"

        await self._emit("run.completed", {
            "run_id": run_id,
            "answer": state.answer,
            "cost": state.cost,
        })
        await self._persist_state(state)
        self._checkpoints.pop(run_id, None)
        return state

    # ------------------------------------------------------------------
    # Model invocation with retry + fallback
    # ------------------------------------------------------------------

    async def call_model(
        self,
        state: AgentState,
        messages: list[dict],
        tools: list[dict] | None = None,
        stream: bool = False,
    ) -> dict:
        """
        Call the model gateway with retry logic and provider fallback.

        Returns a dict with keys: content, tool_calls, input_tokens, output_tokens.
        """
        last_error: Exception | None = None

        for attempt in range(1, self.model_retries + 1):
            if self._cancel_flags.get(state.run_id, False):
                raise asyncio.CancelledError("Run cancelled.")

            try:
                response = await asyncio.wait_for(
                    self._invoke_gateway(self.gateway, messages, tools=tools, stream=stream, state=state),
                    timeout=self.model_timeout,
                )

                # Track tokens
                usage = response.get("usage", {})
                input_tok = usage.get("input_tokens", 0)
                output_tok = usage.get("output_tokens", 0)
                state.increment_tokens(input_tok, output_tok)

                # Track cost
                if hasattr(self.gateway, "estimate_cost"):
                    state.cost += self.gateway.estimate_cost(input_tok, output_tok)

                # Record first token time
                if state.first_token_at is None and output_tok > 0:
                    state.first_token_at = time.time()

                return response

            except asyncio.TimeoutError:
                last_error = TimeoutError(f"Model call timed out after {self.model_timeout}s (attempt {attempt})")
                logger.warning("Model timeout on attempt %d for run %s", attempt, state.run_id)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                logger.warning("Model error on attempt %d for run %s: %s", attempt, state.run_id, exc)

            # Exponential backoff before retry
            if attempt < self.model_retries:
                backoff = self.retry_backoff_base * (2 ** (attempt - 1))
                await asyncio.sleep(backoff)

        # All retries exhausted – try provider fallback
        fallback = self.fallback_gateway or getattr(self.gateway, "fallback", None)
        if fallback is not None:
            logger.info("Attempting provider fallback for run %s", state.run_id)
            try:
                response = await asyncio.wait_for(
                    self._invoke_gateway(fallback, messages, tools=tools, stream=stream, state=state),
                    timeout=self.model_timeout,
                )
                usage = response.get("usage", {})
                state.increment_tokens(usage.get("input_tokens", 0), usage.get("output_tokens", 0))
                return response
            except Exception as fallback_exc:  # noqa: BLE001
                last_error = fallback_exc

        raise RuntimeError(
            f"Model call failed after {self.model_retries} retries"
            + (f" and fallback: {last_error}" if last_error else "")
        )

    async def _invoke_gateway(
        self,
        gateway: Any,
        messages: list[dict],
        *,
        tools: list[dict] | None,
        stream: bool,
        state: AgentState,
    ) -> dict:
        """Adapt the typed ModelGateway interface to the node response shape."""
        if stream:
            chunks = gateway.stream_with_tools(messages, tools) if tools else gateway.stream(messages)
            parts: list[str] = []
            input_tokens = 0
            output_tokens = 0
            async for chunk in chunks:
                delta = getattr(chunk, "delta", "") or ""
                if delta:
                    parts.append(delta)
                    await self._emit("answer.delta", {"run_id": state.run_id, "delta": delta})
                input_tokens = getattr(chunk, "input_tokens", None) or input_tokens
                output_tokens = getattr(chunk, "output_tokens", None) or output_tokens
            return {
                "content": "".join(parts),
                "tool_calls": [],
                "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
            }

        if tools:
            result = await gateway.complete_with_tools(messages, tools)
            tool_calls = [
                {
                    "id": call.id,
                    "name": call.name,
                    "arguments": call.arguments,
                    "function": {"name": call.name, "arguments": call.arguments},
                }
                for call in getattr(result, "tool_calls", [])
            ]
        else:
            result = await gateway.complete(messages)
            tool_calls = []

        return {
            "content": getattr(result, "text", "") or "",
            "tool_calls": tool_calls,
            "usage": {
                "input_tokens": getattr(result, "input_tokens", 0),
                "output_tokens": getattr(result, "output_tokens", 0),
            },
        }

    # ------------------------------------------------------------------
    # Tool execution with timeout, validation, dedup, empty-recovery
    # ------------------------------------------------------------------

    async def call_tool(
        self,
        state: AgentState,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> dict:
        """
        Execute a tool with timeout, parameter validation, duplicate detection,
        and empty-result recovery.
        """
        # --- Duplicate detection (same tool + same args in last 3 calls) ---
        recent = state.tool_calls[-3:]
        for prev in recent:
            if prev.get("tool") == tool_name and prev.get("arguments") == arguments:
                warning_msg = f"Duplicate call to '{tool_name}' with same arguments skipped."
                logger.warning(warning_msg)
                result = {"status": "skipped", "warning": warning_msg, "result": prev.get("result")}
                state.add_tool_call({"tool": tool_name, "arguments": arguments, **result})
                return result

        # --- Parameter validation via Pydantic schema ---
        validated_args = self._validate_tool_args(tool_name, arguments)

        # --- Emit tool.started ---
        await self._emit("tool.started", {"run_id": state.run_id, "tool": tool_name, "arguments": validated_args})

        # --- Execute with timeout ---
        start_time = time.time()
        try:
            tool_result = await asyncio.wait_for(
                self.tool_registry.execute(
                    tool_name,
                    validated_args,
                    state.workspace_id,
                    db_session=self.db_session,
                    retrieval_engine=self.retrieval_engine,
                ),
                timeout=self.tool_timeout,
            )
        except asyncio.TimeoutError:
            elapsed = time.time() - start_time
            error_info = {"status": "error", "error_type": TIMEOUT, "error": f"Tool '{tool_name}' timed out after {elapsed:.1f}s"}
            state.add_tool_call({"tool": tool_name, "arguments": validated_args, **error_info})
            await self._emit("tool.failed", {"run_id": state.run_id, "tool": tool_name, "error": error_info["error"]})
            return error_info
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            error_info = {"status": "error", "error_type": TOOL_ERROR, "error": f"{type(exc).__name__}: {exc}"}
            state.add_tool_call({"tool": tool_name, "arguments": validated_args, **error_info})
            await self._emit("tool.failed", {"run_id": state.run_id, "tool": tool_name, "error": error_info["error"]})
            return error_info

        elapsed = time.time() - start_time
        if hasattr(tool_result, "success"):
            if not tool_result.success:
                error_info = {
                    "status": "error",
                    "error_type": TOOL_ERROR,
                    "error": tool_result.error or f"Tool '{tool_name}' failed",
                    "elapsed_ms": tool_result.duration_ms,
                }
                state.add_tool_call({"tool": tool_name, "arguments": validated_args, **error_info})
                await self._emit(
                    "tool.failed",
                    {"run_id": state.run_id, "tool": tool_name, "error": error_info["error"]},
                )
                await self._persist_tool_call(state, tool_name, validated_args, error_info)
                return error_info
            raw_result = tool_result.data
            elapsed_ms = tool_result.duration_ms
        else:
            raw_result = tool_result
            elapsed_ms = round(elapsed * 1000)

        # --- Empty result recovery (retry with modified query, max 2 attempts) ---
        if self._is_empty_result(raw_result):
            raw_result = await self._recover_empty(state, tool_name, validated_args, raw_result)

        result = {"status": "ok", "result": raw_result, "elapsed_ms": elapsed_ms}
        state.add_tool_call({"tool": tool_name, "arguments": validated_args, **result})

        await self._emit("tool.completed", {
            "run_id": state.run_id,
            "tool": tool_name,
            "elapsed_ms": result["elapsed_ms"],
        })

        # Persist tool call to DB
        await self._persist_tool_call(state, tool_name, validated_args, result)

        return result

    # ------------------------------------------------------------------
    # Context compression
    # ------------------------------------------------------------------

    def compress_context(self, state: AgentState) -> list[dict]:
        """
        If messages exceed 80% of the token budget, summarize early tool
        results to reduce context size.
        """
        total_tokens = state.input_tokens + state.output_tokens
        threshold = int(self.token_budget * 0.8)

        if total_tokens < threshold:
            return state.messages

        # Summarize early tool results (keep last 4 messages intact)
        messages = state.messages
        if len(messages) <= 4:
            return messages

        keep_recent = messages[-4:]
        early = messages[:-4]

        compressed: list[dict] = []
        for msg in early:
            if msg.get("role") == "tool" and len(json.dumps(msg.get("content", ""))) > 500:
                # Truncate long tool results
                content = msg.get("content", "")
                if isinstance(content, str) and len(content) > 200:
                    msg = {**msg, "content": content[:200] + "... [truncated]"}
                elif isinstance(content, list):
                    msg = {**msg, "content": "[summarized tool output]"}
            compressed.append(msg)

        state.messages = compressed + keep_recent
        return state.messages

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def save_checkpoint(self, state: AgentState) -> None:
        """Serialize state to an in-memory checkpoint (keyed by run_id)."""
        self._checkpoints[state.run_id] = state.to_dict()
        logger.info("Checkpoint saved for run %s at step '%s'.", state.run_id, state.current_step)

    def load_checkpoint(self, run_id: str) -> AgentState | None:
        """Load a checkpoint by run_id."""
        data = self._checkpoints.get(run_id)
        if data is None:
            return None
        return AgentState.from_dict(data)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_graph(self) -> StateGraph:
        """Construct the state graph and register all node handlers."""
        graph = build_default_graph(token_budget=self.token_budget)

        # Bind node handlers with harness context
        graph.register_node(CLASSIFY, lambda s: classify_node(s, self))
        graph.register_node(PLAN, lambda s: plan_node(s, self))
        graph.register_node(SELECT_DOCUMENTS, lambda s: select_documents_node(s, self))
        graph.register_node(RESEARCH_LOOP, lambda s: research_loop_node(s, self))
        graph.register_node(EVIDENCE_GATE, lambda s: evidence_gate_node(s, self))
        graph.register_node(ANALYZE, lambda s: analyze_node(s, self))
        graph.register_node(VERIFY, lambda s: verify_node(s, self))
        graph.register_node(DRAFT, lambda s: draft_node(s, self))
        graph.register_node(HUMAN_REVIEW, lambda s: human_review_node(s, self))

        # Observability hooks
        graph.on_step_start = self._on_step_start
        graph.on_step_end = self._on_step_end

        return graph

    async def _on_step_start(self, step_name: str, state: AgentState) -> None:
        await self._emit("step.started", {"run_id": state.run_id, "step": step_name, "step_count": state.step_count})

    async def _on_step_end(self, step_name: str, state: AgentState) -> None:
        await self._emit("step.completed", {"run_id": state.run_id, "step": step_name, "step_count": state.step_count})

    async def _emit(self, event: str, data: dict[str, Any]) -> None:
        """Emit an event dict via the callback (for SSE)."""
        if self.event_callback is not None:
            payload = {"event": event, "data": data}
            try:
                await self.event_callback(payload)
            except Exception:  # noqa: BLE001
                logger.warning("Event callback failed for event '%s'.", event, exc_info=True)

    def _validate_tool_args(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Validate tool arguments against the Pydantic schema from the registry."""
        schema = None
        if hasattr(self.tool_registry, "get_schema"):
            schema = self.tool_registry.get_schema(tool_name)

        if schema is None:
            return arguments

        # If the registry provides a Pydantic model, use it for validation
        try:
            if hasattr(schema, "model_validate"):
                validated = schema.model_validate(arguments)
                return validated.model_dump()
            elif hasattr(schema, "validate"):
                # Pydantic v1 style
                validated = schema.validate(arguments)
                return validated.dict() if hasattr(validated, "dict") else arguments
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"Tool '{tool_name}' argument validation failed: {exc}") from exc

        return arguments

    def _is_empty_result(self, result: Any) -> bool:
        """Check if a tool result is effectively empty."""
        if result is None:
            return True
        if isinstance(result, (list, dict, str)) and len(result) == 0:
            return True
        if isinstance(result, dict) and result.get("results") == []:
            return True
        return False

    async def _recover_empty(
        self,
        state: AgentState,
        tool_name: str,
        arguments: dict[str, Any],
        original_result: Any,
    ) -> Any:
        """Retry with modified query on empty results (max 2 attempts)."""
        for attempt in range(1, 3):
            modified_args = {**arguments}
            # Broaden search: remove filters, shorten query
            if "query" in modified_args:
                words = modified_args["query"].split()
                if len(words) > 3:
                    modified_args["query"] = " ".join(words[: max(2, len(words) - attempt)])
            if "top_k" in modified_args:
                modified_args["top_k"] = modified_args.get("top_k", 5) + 3
            if "filters" in modified_args:
                modified_args.pop("filters", None)

            logger.info(
                "Empty result recovery attempt %d for tool '%s' with modified args.",
                attempt,
                tool_name,
            )
            try:
                result = await asyncio.wait_for(
                    self.tool_registry.execute(
                        tool_name,
                        modified_args,
                        state.workspace_id,
                        db_session=self.db_session,
                        retrieval_engine=self.retrieval_engine,
                    ),
                    timeout=self.tool_timeout,
                )
                if hasattr(result, "success"):
                    if result.success and not self._is_empty_result(result.data):
                        return result.data
                elif not self._is_empty_result(result):
                    return result
            except Exception:  # noqa: BLE001
                continue

        # Return original (empty) result if recovery fails
        return original_result

    async def _persist_state(self, state: AgentState) -> None:
        """Persist agent state to the database (if session available)."""
        if self.db_session is None:
            return
        try:
            from sqlalchemy import select

            from app.models.agent import AgentRun, RunStatus

            result = await self.db_session.execute(select(AgentRun).where(AgentRun.id == state.run_id))
            run = result.scalar_one_or_none()
            if run is not None:
                status_map = {
                    "pending": RunStatus.PENDING,
                    "running": RunStatus.RUNNING,
                    "paused": RunStatus.PAUSED,
                    "completed": RunStatus.COMPLETED,
                    "failed": RunStatus.FAILED,
                    "cancelled": RunStatus.CANCELLED,
                }
                run.status = status_map.get(state.status, RunStatus.FAILED)
                run.plan = json.dumps(state.plan, ensure_ascii=False) if state.plan else None
                run.current_step = state.current_step
                run.step_count = state.step_count
                run.input_tokens = state.input_tokens
                run.output_tokens = state.output_tokens
                run.total_tokens = state.input_tokens + state.output_tokens
                run.cost = state.cost
                run.answer = state.answer
                run.error = state.error
                run.needs_approval = state.needs_approval
                await self.db_session.commit()
        except Exception:  # noqa: BLE001
            logger.warning("Failed to persist state for run %s.", state.run_id, exc_info=True)

    async def _persist_tool_call(
        self,
        state: AgentState,
        tool_name: str,
        arguments: dict,
        result: dict,
    ) -> None:
        """Persist individual tool calls to the database."""
        if self.db_session is None:
            return
        try:
            from app.models.agent import ToolCall

            status = "completed" if result.get("status") == "ok" else "failed"
            self.db_session.add(
                ToolCall(
                    id=str(uuid.uuid4()),
                    run_id=state.run_id,
                    tool_name=tool_name,
                    arguments=json.dumps(arguments, ensure_ascii=False, default=str),
                    result=json.dumps(result.get("result"), ensure_ascii=False, default=str),
                    status=status,
                    error=result.get("error"),
                    duration_ms=result.get("elapsed_ms"),
                )
            )
            await self.db_session.commit()
        except Exception:  # noqa: BLE001
            logger.warning("Failed to persist tool call '%s' for run %s.", tool_name, state.run_id, exc_info=True)
