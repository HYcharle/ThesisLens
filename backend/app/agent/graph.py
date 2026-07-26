"""Pure Python state machine for the FinScope agent. No LangGraph dependency."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Coroutine

from app.agent.state import AgentState

logger = logging.getLogger(__name__)

# Type alias for node handler functions.
# A handler receives the current state and returns (next_state_name, updated_state).
NodeHandler = Callable[[AgentState], Coroutine[Any, Any, tuple[str, AgentState]]]

# Well-known state names
CLASSIFY = "CLASSIFY"
PLAN = "PLAN"
SELECT_DOCUMENTS = "SELECT_DOCUMENTS"
RESEARCH_LOOP = "RESEARCH_LOOP"
EVIDENCE_GATE = "EVIDENCE_GATE"
ANALYZE = "ANALYZE"
VERIFY = "VERIFY"
DRAFT = "DRAFT"
HUMAN_REVIEW = "HUMAN_REVIEW"
COMPLETE = "COMPLETE"
FAILED = "FAILED"

ALL_STATES = [
    CLASSIFY,
    PLAN,
    SELECT_DOCUMENTS,
    RESEARCH_LOOP,
    EVIDENCE_GATE,
    ANALYZE,
    VERIFY,
    DRAFT,
    HUMAN_REVIEW,
    COMPLETE,
    FAILED,
]

TERMINAL_STATES = {COMPLETE, FAILED}


class Edge:
    """Represents a directed edge between two states with an optional condition."""

    def __init__(
        self,
        from_state: str,
        to_state: str,
        condition: Callable[[AgentState], bool] | None = None,
    ) -> None:
        self.from_state = from_state
        self.to_state = to_state
        self.condition = condition

    def matches(self, state: AgentState) -> bool:
        """Return True if this edge should be taken given the current state."""
        if self.condition is None:
            return True
        return self.condition(state)


class StateGraph:
    """
    A lightweight async state machine.

    Nodes are registered with handler functions. Edges define transitions.
    The graph runs until it reaches a terminal state (COMPLETE or FAILED),
    the step budget is exhausted, or the token budget is exceeded.
    """

    def __init__(self, token_budget: int = 200_000) -> None:
        self._nodes: dict[str, NodeHandler] = {}
        self._edges: list[Edge] = []
        self._token_budget = token_budget
        self._entry_point: str = CLASSIFY
        # Callbacks for observability
        self.on_step_start: Callable[[str, AgentState], Coroutine[Any, Any, None]] | None = None
        self.on_step_end: Callable[[str, AgentState], Coroutine[Any, Any, None]] | None = None

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register_node(self, name: str, handler: NodeHandler) -> None:
        """Register a state node with its async handler function."""
        if name in self._nodes:
            raise ValueError(f"Node '{name}' is already registered.")
        self._nodes[name] = handler

    def register_edge(
        self,
        from_state: str,
        to_state: str,
        condition: Callable[[AgentState], bool] | None = None,
    ) -> None:
        """Register a directed edge, optionally guarded by a condition."""
        self._edges.append(Edge(from_state, to_state, condition))

    def set_entry_point(self, name: str) -> None:
        """Override the default entry point."""
        self._entry_point = name

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    async def run(self, state: AgentState) -> AgentState:
        """
        Execute the state machine from the current state until a terminal
        state is reached or budgets are exhausted.
        """
        current = state.current_step or self._entry_point

        while current not in TERMINAL_STATES:
            # --- Budget / step guards ---
            if state.is_budget_exceeded(self._token_budget):
                logger.warning("Token budget exceeded at step '%s'; routing to DRAFT.", current)
                current = DRAFT
                state.current_step = current
                if current in TERMINAL_STATES:
                    break

            if state.step_count >= state.max_steps:
                logger.warning("Max steps (%d) exceeded at '%s'; routing to DRAFT.", state.max_steps, current)
                current = DRAFT
                state.current_step = current

            # --- Resolve handler ---
            handler = self._nodes.get(current)
            if handler is None:
                state.status = "failed"
                state.error = f"No handler registered for state '{current}'."
                state.current_step = FAILED
                break

            # --- Execute node ---
            state.current_step = current
            state.step_count += 1

            if self.on_step_start:
                await self.on_step_start(current, state)

            try:
                next_state, state = await handler(state)
            except asyncio.CancelledError:
                state.status = "cancelled"
                state.error = "Run cancelled."
                state.current_step = FAILED
                break
            except Exception as exc:  # noqa: BLE001
                logger.exception("Node '%s' raised an exception.", current)
                state.status = "failed"
                state.error = f"{type(exc).__name__}: {exc}"
                state.current_step = FAILED
                break

            if self.on_step_end:
                await self.on_step_end(current, state)

            # --- Determine next state ---
            # The handler explicitly returns the next state name.
            # Edges with conditions can override for branching logic.
            resolved_next = self._resolve_next(current, next_state, state)
            current = resolved_next
            state.current_step = current

        # Ensure terminal status is set
        if state.current_step == COMPLETE and state.status not in ("paused", "cancelled"):
            state.status = "completed"
        elif state.current_step == FAILED and state.status not in ("paused", "cancelled"):
            state.status = "failed"

        return state

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _resolve_next(self, current: str, handler_next: str, state: AgentState) -> str:
        """
        Resolve the actual next state.

        Priority:
        1. Conditional edges from current state (first match wins).
        2. The handler's returned next_state.
        """
        # Check conditional edges first
        for edge in self._edges:
            if edge.from_state == current and edge.condition is not None:
                if edge.matches(state):
                    return edge.to_state

        # Fall back to handler decision
        return handler_next


# ------------------------------------------------------------------
# Default graph builder
# ------------------------------------------------------------------


def build_default_graph(token_budget: int = 200_000) -> StateGraph:
    """
    Construct the default FinScope agent graph with standard branching logic.

    Branch rules:
    - EVIDENCE_GATE: coverage < threshold -> RESEARCH_LOOP (max 3 retries)
    - VERIFY: calculation fail -> ANALYZE; citation fail -> RESEARCH_LOOP
    - Any state: budget exceeded -> DRAFT (handled in run loop)
    - HUMAN_REVIEW: needs_approval -> pause (handled by harness)
    - Max steps exceeded -> DRAFT (handled in run loop)
    """
    graph = StateGraph(token_budget=token_budget)

    # --- Conditional edges ---

    # EVIDENCE_GATE branching
    def evidence_insufficient(state: AgentState) -> bool:
        """Route back to RESEARCH_LOOP if coverage is below threshold and retries remain."""
        coverage = _compute_coverage(state)
        retries = sum(1 for tc in state.tool_calls if tc.get("tool") == "_evidence_retry")
        return coverage < 0.6 and retries < 3

    graph.register_edge(EVIDENCE_GATE, RESEARCH_LOOP, condition=evidence_insufficient)

    # VERIFY branching - calculation failure
    def calculation_failed(state: AgentState) -> bool:
        return any(c.get("verified") is False for c in state.calculations)

    graph.register_edge(VERIFY, ANALYZE, condition=calculation_failed)

    # VERIFY branching - citation failure
    def citation_failed(state: AgentState) -> bool:
        return any(c.get("verified") is False for c in state.citations)

    graph.register_edge(VERIFY, RESEARCH_LOOP, condition=citation_failed)

    return graph


def _compute_coverage(state: AgentState) -> float:
    """
    Estimate evidence coverage as fraction of plan steps that have
    at least one supporting evidence item.
    """
    if not state.plan:
        return 1.0
    covered_steps = set()
    for ev in state.evidence:
        step_ref = ev.get("plan_step")
        if step_ref is not None:
            covered_steps.add(step_ref)
    return len(covered_steps) / len(state.plan)
