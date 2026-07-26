"""Pydantic schemas for agent runs, events, citations, and tool calls."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

# --- Run Schemas ---


class RunCreate(BaseModel):
    workspace_id: str
    conversation_id: str | None = None
    query: str = Field(..., min_length=1, max_length=10000)
    display_query: str | None = Field(default=None, max_length=10000)
    task_type: str = Field(default="research", pattern=r"^(research|risk_review)$")
    template_id: str | None = None


class RunResponse(BaseModel):
    id: str
    workspace_id: str
    conversation_id: str | None = None
    user_id: str
    task_type: str
    user_query: str
    status: str
    plan: str | None = None
    current_step: str | None = None
    step_count: int = 0
    max_steps: int = 30
    answer: str | None = None
    error: str | None = None
    needs_approval: bool = False
    started_at: datetime | None = None
    completed_at: datetime | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


class RunMetrics(BaseModel):
    run_id: str
    status: str
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost: float = 0.0
    step_count: int = 0
    started_at: datetime | None = None
    first_token_at: datetime | None = None
    completed_at: datetime | None = None
    duration_ms: int | None = None


# --- Event Schemas ---


class EventResponse(BaseModel):
    id: str
    run_id: str
    event_seq: int
    event_type: str
    data: dict[str, Any] | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


# --- Citation Schemas ---


class CitationResponse(BaseModel):
    id: str
    claim_id: str
    evidence_id: str
    document_id: str
    page_index: int | None = None
    quote: str | None = None
    status: str = "SUPPORTED"
    claim_text: str | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


# --- Tool Call Schemas ---


class ToolCallResponse(BaseModel):
    id: str
    run_id: str
    tool_name: str
    arguments: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    status: str
    error: str | None = None
    duration_ms: int | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    created_at: datetime

    model_config = {"from_attributes": True}


# --- Conversation Schemas ---


class ConversationCreate(BaseModel):
    workspace_id: str
    title: str | None = Field(None, max_length=500)


class ConversationResponse(BaseModel):
    id: str
    workspace_id: str
    user_id: str
    title: str | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


class MessageResponse(BaseModel):
    id: str
    conversation_id: str
    role: str
    content: str
    run_id: str | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


class MessageListOut(BaseModel):
    items: list[MessageResponse]
    total: int
    skip: int
    limit: int
