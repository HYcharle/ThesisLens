"""Database models for documents, pages, sections, chunks, and tables."""

import enum
import uuid
from datetime import datetime

from sqlalchemy import DateTime, Enum, Float, ForeignKey, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base


class DocumentStatus(str, enum.Enum):
    UPLOADED = "uploaded"
    PARSING = "parsing"
    OCR_PROCESSING = "ocr_processing"
    CHUNKING = "chunking"
    INDEXING = "indexing"
    READY = "ready"
    FAILED = "failed"


class DocumentType(str, enum.Enum):
    PDF = "pdf"
    DOCX = "docx"
    XLSX = "xlsx"
    TXT = "txt"
    HTML = "html"
    SCANNED_PDF = "scanned_pdf"
    IMAGE = "image"


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id"), nullable=False, index=True)
    filename: Mapped[str] = mapped_column(String(500), nullable=False)
    file_path: Mapped[str] = mapped_column(String(1000), nullable=False)
    file_size: Mapped[int] = mapped_column(Integer, default=0)
    mime_type: Mapped[str | None] = mapped_column(String(100))
    doc_type: Mapped[DocumentType] = mapped_column(Enum(DocumentType), default=DocumentType.PDF)
    status: Mapped[DocumentStatus] = mapped_column(Enum(DocumentStatus), default=DocumentStatus.UPLOADED, index=True)
    error_message: Mapped[str | None] = mapped_column(Text)

    # Metadata
    title: Mapped[str | None] = mapped_column(String(500))
    entity_name: Mapped[str | None] = mapped_column(String(200), index=True)
    report_year: Mapped[int | None] = mapped_column(Integer, index=True)
    publish_date: Mapped[str | None] = mapped_column(String(50))
    doc_category: Mapped[str | None] = mapped_column(String(100), index=True)  # financial_report, regulation, etc.
    currency: Mapped[str | None] = mapped_column(String(20))
    amount_unit: Mapped[str | None] = mapped_column(String(50))
    total_pages: Mapped[int | None] = mapped_column(Integer)

    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), onupdate=func.now())

    workspace: Mapped["Workspace"] = relationship(back_populates="documents")
    pages: Mapped[list["DocumentPage"]] = relationship(back_populates="document", cascade="all, delete-orphan")
    sections: Mapped[list["DocumentSection"]] = relationship(back_populates="document", cascade="all, delete-orphan")
    chunks: Mapped[list["DocumentChunk"]] = relationship(back_populates="document", cascade="all, delete-orphan")
    tables: Mapped[list["DocumentTable"]] = relationship(back_populates="document", cascade="all, delete-orphan")


class DocumentPage(Base):
    __tablename__ = "document_pages"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id"), nullable=False, index=True)
    pdf_page_index: Mapped[int] = mapped_column(Integer, nullable=False)  # 0-based physical page
    printed_page_number: Mapped[str | None] = mapped_column(String(20))  # as printed on page
    text_content: Mapped[str | None] = mapped_column(Text)
    char_count: Mapped[int] = mapped_column(Integer, default=0)

    document: Mapped["Document"] = relationship(back_populates="pages")


class DocumentSection(Base):
    __tablename__ = "document_sections"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id"), nullable=False, index=True)
    parent_id: Mapped[str | None] = mapped_column(ForeignKey("document_sections.id"))
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    level: Mapped[int] = mapped_column(Integer, default=1)
    path: Mapped[str | None] = mapped_column(String(1000))  # e.g. "第三章/第二节/一、xxx"
    start_page: Mapped[int | None] = mapped_column(Integer)
    end_page: Mapped[int | None] = mapped_column(Integer)

    document: Mapped["Document"] = relationship(back_populates="sections")
    children: Mapped[list["DocumentSection"]] = relationship()


class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id"), nullable=False, index=True)
    section_id: Mapped[str | None] = mapped_column(ForeignKey("document_sections.id"))
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, default=0)
    start_page: Mapped[int | None] = mapped_column(Integer)
    end_page: Mapped[int | None] = mapped_column(Integer)
    section_path: Mapped[str | None] = mapped_column(String(1000))
    chunk_type: Mapped[str] = mapped_column(String(50), default="text")  # text, table, header
    parent_chunk_id: Mapped[str | None] = mapped_column(ForeignKey("document_chunks.id"))

    document: Mapped["Document"] = relationship(back_populates="chunks")


class DocumentTable(Base):
    __tablename__ = "document_tables"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id"), nullable=False, index=True)
    chunk_id: Mapped[str | None] = mapped_column(ForeignKey("document_chunks.id"))
    table_name: Mapped[str | None] = mapped_column(String(500))
    page_index: Mapped[int | None] = mapped_column(Integer)
    section_path: Mapped[str | None] = mapped_column(String(1000))
    headers: Mapped[str | None] = mapped_column(Text)  # JSON array of column headers
    row_count: Mapped[int] = mapped_column(Integer, default=0)
    col_count: Mapped[int] = mapped_column(Integer, default=0)
    raw_text: Mapped[str | None] = mapped_column(Text)

    document: Mapped["Document"] = relationship(back_populates="tables")
    cells: Mapped[list["DocumentTableCell"]] = relationship(back_populates="table", cascade="all, delete-orphan")


class DocumentTableCell(Base):
    __tablename__ = "document_table_cells"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    table_id: Mapped[str] = mapped_column(ForeignKey("document_tables.id"), nullable=False, index=True)
    row_index: Mapped[int] = mapped_column(Integer, nullable=False)
    col_index: Mapped[int] = mapped_column(Integer, nullable=False)
    row_label: Mapped[str | None] = mapped_column(String(200))
    col_label: Mapped[str | None] = mapped_column(String(200))
    value: Mapped[str | None] = mapped_column(String(500))
    numeric_value: Mapped[float | None] = mapped_column(Float)
    unit: Mapped[str | None] = mapped_column(String(50))

    table: Mapped["DocumentTable"] = relationship(back_populates="cells")


from app.models.user import Workspace  # noqa: E402, F401
