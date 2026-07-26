"""Pydantic schemas for risk templates, findings, and reviews."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

# --- Risk Template Schemas ---


class RiskTemplateItemOut(BaseModel):
    id: str
    template_id: str
    risk_code: str
    name: str
    check_objective: str | None = None
    evidence_type: str | None = None
    default_search_terms: list[str] | None = None
    deterministic_rules: dict[str, Any] | None = None
    severity_rules: dict[str, Any] | None = None
    human_review_condition: str | None = None
    sort_order: int = 0

    model_config = {"from_attributes": True}


class RiskTemplateOut(BaseModel):
    id: str
    name: str
    description: str | None = None
    category: str | None = None
    is_active: bool = True
    created_at: datetime
    items: list[RiskTemplateItemOut] = []

    model_config = {"from_attributes": True}


# --- Finding Schemas ---


class FindingOut(BaseModel):
    id: str
    run_id: str
    workspace_id: str
    template_item_id: str | None = None
    risk_code: str | None = None
    risk_type: str | None = None
    title: str
    level: str
    description: str | None = None
    trigger_rule: str | None = None
    supporting_evidence: list[str] | None = None
    contradicting_evidence: list[str] | None = None
    document_ids: list[str] | None = None
    page_refs: list[str] | None = None
    confidence: float | None = None
    status: str
    created_at: datetime

    model_config = {"from_attributes": True}


class FindingDetail(FindingOut):
    reviews: list["FindingReviewOut"] = []


class FindingReviewOut(BaseModel):
    id: str
    finding_id: str
    user_id: str
    action: str
    comment: str | None = None
    new_level: str | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


class FindingListOut(BaseModel):
    items: list[FindingOut]
    total: int
    skip: int
    limit: int


# --- Review Action Schemas ---


class ReviewActionRequest(BaseModel):
    action: str = Field(
        ...,
        description="One of: confirm, reject, modify_level, comment, resolve, request_investigation",
    )
    comment: str | None = None
    new_level: str | None = Field(
        None,
        description="Required when action is modify_level. One of: high, medium, low, info",
    )


# --- Pagination ---


class PaginatedParams(BaseModel):
    skip: int = Field(default=0, ge=0)
    limit: int = Field(default=20, ge=1, le=100)
