"""Pydantic schemas for reports and report versions."""

from datetime import datetime

from pydantic import BaseModel, Field

# --- Report Schemas ---


class ReportCreate(BaseModel):
    workspace_id: str
    run_id: str | None = None
    title: str = Field(..., max_length=500)
    report_type: str = Field(default="research", description="research or risk_review")
    template_name: str | None = None


class ReportOut(BaseModel):
    id: str
    workspace_id: str
    run_id: str | None = None
    title: str
    report_type: str
    template_name: str | None = None
    status: str
    created_at: datetime

    model_config = {"from_attributes": True}


class ReportDetail(ReportOut):
    latest_version: "ReportVersionOut | None" = None


class ReportVersionOut(BaseModel):
    id: str
    report_id: str
    version_num: int
    content: str
    sections_json: str | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


class ReportListOut(BaseModel):
    items: list[ReportOut]
    total: int
    skip: int
    limit: int


# --- Section Edit Schemas ---


class SectionEditRequest(BaseModel):
    section_path: str = Field(..., description="Dot-separated path to the section, e.g. 'summary.risk_overview'")
    content: str = Field(..., description="New markdown content for the section")
    is_locked: bool | None = Field(default=None, description="If true, lock section from regeneration")


class RegenerateSectionRequest(BaseModel):
    section_path: str = Field(..., description="Dot-separated path to the section to regenerate")


# --- Export ---


class ReportExportResponse(BaseModel):
    report_id: str
    format: str
    content: str
    filename: str
