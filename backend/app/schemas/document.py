"""Pydantic schemas for documents."""

from datetime import datetime

from pydantic import BaseModel


class DocumentResponse(BaseModel):
    id: str
    workspace_id: str
    filename: str
    file_size: int
    mime_type: str | None = None
    doc_type: str
    status: str
    error_message: str | None = None
    title: str | None = None
    entity_name: str | None = None
    report_year: int | None = None
    publish_date: str | None = None
    doc_category: str | None = None
    currency: str | None = None
    amount_unit: str | None = None
    total_pages: int | None = None
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class DocumentListResponse(BaseModel):
    documents: list[DocumentResponse]
    total: int


class PageResponse(BaseModel):
    id: str
    document_id: str
    pdf_page_index: int
    printed_page_number: str | None = None
    text_content: str | None = None
    char_count: int

    model_config = {"from_attributes": True}
