"""Agent state management for FinScope."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class AgentState:
    """Holds the full state of an agent run."""

    run_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    workspace_id: str = ""
    conversation_id: str | None = None
    user_query: str = ""
    contextualized_query: str = ""
    conversation_history: list[dict] = field(default_factory=list)
    task_type: str = "research"  # "research" or "risk_review"
    template_id: str | None = None
    plan: list[str] = field(default_factory=list)
    selected_documents: list[str] = field(default_factory=list)
    evidence: list[dict] = field(default_factory=list)
    calculations: list[dict] = field(default_factory=list)
    findings: list[dict] = field(default_factory=list)
    citations: list[dict] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    current_step: str = "CLASSIFY"
    step_count: int = 0
    max_steps: int = 30
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0
    status: str = "pending"  # pending, running, paused, completed, failed, cancelled
    needs_approval: bool = False
    error: str | None = None
    messages: list[dict] = field(default_factory=list)
    answer: str | None = None
    # Timing
    started_at: float | None = None
    first_token_at: float | None = None

    # ------------------------------------------------------------------
    # Methods
    # ------------------------------------------------------------------

    def add_evidence(self, evidence: dict) -> None:
        """Append a piece of evidence to the evidence list."""
        evidence.setdefault("collected_at", time.time())
        self.evidence.append(evidence)

    def add_calculation(self, calculation: dict) -> None:
        """Append a calculation result."""
        calculation.setdefault("created_at", time.time())
        self.calculations.append(calculation)

    def add_tool_call(self, tool_call: dict) -> None:
        """Record a tool call in history."""
        tool_call.setdefault("timestamp", time.time())
        tool_call.setdefault("call_index", len(self.tool_calls))
        self.tool_calls.append(tool_call)

    def increment_tokens(self, input_tokens: int = 0, output_tokens: int = 0) -> None:
        """Accumulate token usage."""
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens

    def is_budget_exceeded(self, token_budget: int = 200_000) -> bool:
        """Check whether total token usage exceeds the budget."""
        return (self.input_tokens + self.output_tokens) >= token_budget

    def to_dict(self) -> dict[str, Any]:
        """Serialize state to a JSON-compatible dict (for checkpoints)."""
        return {
            "run_id": self.run_id,
            "workspace_id": self.workspace_id,
            "conversation_id": self.conversation_id,
            "user_query": self.user_query,
            "contextualized_query": self.contextualized_query,
            "conversation_history": self.conversation_history,
            "task_type": self.task_type,
            "template_id": self.template_id,
            "plan": self.plan,
            "selected_documents": self.selected_documents,
            "evidence": self.evidence,
            "calculations": self.calculations,
            "findings": self.findings,
            "citations": self.citations,
            "tool_calls": self.tool_calls,
            "current_step": self.current_step,
            "step_count": self.step_count,
            "max_steps": self.max_steps,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost": self.cost,
            "status": self.status,
            "needs_approval": self.needs_approval,
            "error": self.error,
            "messages": self.messages,
            "answer": self.answer,
            "started_at": self.started_at,
            "first_token_at": self.first_token_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AgentState:
        """Restore state from a serialized dict."""
        known_fields = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in data.items() if k in known_fields}
        return cls(**filtered)
