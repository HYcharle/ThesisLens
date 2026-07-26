"""Document processing pipeline orchestration.

Orchestrates: parse -> chunk -> extract tables -> extract metadata.
Document status machine: UPLOADED -> PARSING -> CHUNKING -> INDEXING -> READY / FAILED.
"""

from __future__ import annotations

import asyncio
import json
import logging
import traceback
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document import (
    Document,
    DocumentChunk,
    DocumentPage,
    DocumentSection,
    DocumentStatus,
    DocumentTable,
    DocumentTableCell,
)

from .chunker import ChunkResult, build_structural_chunks
from .metadata import DocumentMetadata, extract_metadata
from .parser import ParseResult, parse_document
from .table_extractor import ExtractedTable, extract_tables_from_chunks
from .vision import enrich_with_vision

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """Result of the full document processing pipeline."""

    document_id: str = ""
    status: str = ""
    parse_result: ParseResult | None = None
    chunk_result: ChunkResult | None = None
    tables: list[ExtractedTable] = field(default_factory=list)
    metadata: DocumentMetadata | None = None
    error: str = ""
    warnings: list[str] = field(default_factory=list)


async def _update_document_status(
    session: AsyncSession,
    document_id: str,
    status: DocumentStatus,
    error_message: str | None = None,
) -> None:
    """Update document status in the database."""
    result = await session.execute(
        select(Document).where(Document.id == document_id)
    )
    doc = result.scalar_one_or_none()
    if doc:
        doc.status = status
        if error_message:
            doc.error_message = error_message
        await session.commit()


async def run_pipeline(
    session: AsyncSession,
    document_id: str,
    file_path: str | Path,
) -> PipelineResult:
    """Run the full document processing pipeline.

    Status transitions: UPLOADED -> PARSING -> CHUNKING -> INDEXING -> READY
    On failure at any stage: -> FAILED (with error_message set)

    Args:
        session: Async database session.
        document_id: The document's database ID.
        file_path: Path to the document file on disk.

    Returns:
        PipelineResult with all extracted data or error information.
    """
    pipeline_result = PipelineResult(document_id=document_id)
    file_path = Path(file_path)

    try:
        # --- Stage 1: PARSING ---
        await _update_document_status(session, document_id, DocumentStatus.PARSING)
        logger.info("Pipeline [%s]: Starting parse stage", document_id)

        parse_result = await asyncio.to_thread(parse_document, file_path)
        needs_visual_recognition = (
            file_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".webp"}
            or (
                file_path.suffix.lower() == ".pdf"
                and any(len(page.text.strip()) < 50 for page in parse_result.pages)
            )
        )
        if needs_visual_recognition:
            await _update_document_status(session, document_id, DocumentStatus.OCR_PROCESSING)
            try:
                recognized = await enrich_with_vision(file_path, parse_result)
                if recognized:
                    parse_result.warnings.append("已使用多模态视觉模型补充图片文字与表格。")
            except Exception as exc:  # noqa: BLE001
                logger.warning("Pipeline [%s]: visual recognition failed: %s", document_id, exc)
                parse_result.warnings.append(f"多模态图片识别失败：{exc}")

        pipeline_result.parse_result = parse_result
        pipeline_result.warnings.extend(parse_result.warnings)

        # Persist pages to database
        await _persist_pages(session, document_id, parse_result)

        # Update document page count
        result = await session.execute(
            select(Document).where(Document.id == document_id)
        )
        doc = result.scalar_one_or_none()
        if doc:
            doc.total_pages = parse_result.total_pages
            await session.commit()

        logger.info(
            "Pipeline [%s]: Parse complete - %d pages, %d chars",
            document_id, parse_result.total_pages, len(parse_result.full_text),
        )

        # --- Stage 2: CHUNKING ---
        await _update_document_status(session, document_id, DocumentStatus.CHUNKING)
        logger.info("Pipeline [%s]: Starting chunk stage", document_id)

        # Prepare page data for chunker
        page_dicts = [
            {"pdf_page_index": p.pdf_page_index, "text": p.text}
            for p in parse_result.pages
        ]
        chunk_result = await asyncio.to_thread(build_structural_chunks, page_dicts)
        pipeline_result.chunk_result = chunk_result

        # Persist sections
        await _persist_sections(session, document_id, chunk_result)

        # Persist chunks
        await _persist_chunks(session, document_id, chunk_result)

        logger.info(
            "Pipeline [%s]: Chunking complete - %d chunks, %d sections",
            document_id, chunk_result.total_chunks, len(chunk_result.sections),
        )

        # --- Stage 3: TABLE EXTRACTION ---
        logger.info("Pipeline [%s]: Starting table extraction", document_id)

        # Extract metadata first (needed for report_year in table extraction)
        doc_metadata = await asyncio.to_thread(
            extract_metadata,
            parse_result.full_text,
            filename=file_path.name,
            parse_metadata=parse_result.metadata,
        )
        pipeline_result.metadata = doc_metadata

        # Extract tables from table-type chunks
        chunk_dicts = [
            {
                "text": c.text,
                "chunk_type": c.chunk_type,
                "chunk_index": c.chunk_index,
                "start_page": c.start_page,
                "section_path": c.section_path,
                "table_header": c.table_header,
            }
            for c in chunk_result.chunks
        ]
        report_year = str(doc_metadata.report_year) if doc_metadata.report_year else ""
        tables = await asyncio.to_thread(
            extract_tables_from_chunks, chunk_dicts, report_year=report_year
        )
        pipeline_result.tables = tables

        # Persist tables
        await _persist_tables(session, document_id, tables)

        logger.info(
            "Pipeline [%s]: Table extraction complete - %d tables",
            document_id, len(tables),
        )

        # --- Stage 4: INDEXING (metadata update) ---
        await _update_document_status(session, document_id, DocumentStatus.INDEXING)
        logger.info("Pipeline [%s]: Starting indexing stage", document_id)

        # Update document with extracted metadata
        await _persist_metadata(session, document_id, doc_metadata)

        # --- Stage 5: READY ---
        await _update_document_status(session, document_id, DocumentStatus.READY)
        pipeline_result.status = "ready"
        logger.info("Pipeline [%s]: Document processing complete", document_id)

    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        pipeline_result.status = "failed"
        pipeline_result.error = error_msg
        logger.error(
            "Pipeline [%s]: Failed - %s\n%s",
            document_id, error_msg, traceback.format_exc(),
        )
        await _update_document_status(
            session, document_id, DocumentStatus.FAILED, error_message=error_msg
        )

    return pipeline_result


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------


async def _persist_pages(
    session: AsyncSession,
    document_id: str,
    parse_result: ParseResult,
) -> None:
    """Persist parsed pages to the database."""
    for page in parse_result.pages:
        db_page = DocumentPage(
            document_id=document_id,
            pdf_page_index=page.pdf_page_index,
            printed_page_number=page.printed_page_number,
            text_content=page.text,
            char_count=page.char_count,
        )
        session.add(db_page)
    await session.commit()


async def _persist_sections(
    session: AsyncSession,
    document_id: str,
    chunk_result: ChunkResult,
) -> None:
    """Persist section hierarchy to the database."""
    for section_data in chunk_result.sections:
        db_section = DocumentSection(
            document_id=document_id,
            title=section_data.get("title", ""),
            level=section_data.get("level", 1),
            path=section_data.get("path", ""),
            start_page=section_data.get("start_page"),
            end_page=section_data.get("end_page"),
        )
        session.add(db_section)
    await session.commit()


async def _persist_chunks(
    session: AsyncSession,
    document_id: str,
    chunk_result: ChunkResult,
) -> None:
    """Persist chunks to the database."""
    for chunk in chunk_result.chunks:
        section_path_str = "/".join(chunk.section_path) if chunk.section_path else None
        db_chunk = DocumentChunk(
            document_id=document_id,
            chunk_index=chunk.chunk_index,
            text=chunk.text,
            token_count=chunk.token_count,
            start_page=chunk.start_page,
            end_page=chunk.end_page,
            section_path=section_path_str,
            chunk_type=chunk.chunk_type,
        )
        session.add(db_chunk)
    await session.commit()


async def _persist_tables(
    session: AsyncSession,
    document_id: str,
    tables: list[ExtractedTable],
) -> None:
    """Persist extracted tables and their cells to the database."""
    for table in tables:
        db_table = DocumentTable(
            document_id=document_id,
            table_name=table.table_name,
            page_index=table.page_index,
            section_path=table.section_path,
            headers=json.dumps(table.headers, ensure_ascii=False) if table.headers else None,
            row_count=table.row_count,
            col_count=table.col_count,
            raw_text=table.raw_text,
        )
        session.add(db_table)
        await session.flush()  # Get the table ID

        # Persist cells
        for cell in table.cells:
            db_cell = DocumentTableCell(
                table_id=db_table.id,
                row_index=cell.row_index,
                col_index=cell.col_index,
                row_label=cell.row_label,
                col_label=cell.col_label,
                value=cell.value,
                numeric_value=cell.numeric_value,
                unit=cell.unit,
            )
            session.add(db_cell)

    await session.commit()


async def _persist_metadata(
    session: AsyncSession,
    document_id: str,
    metadata: DocumentMetadata,
) -> None:
    """Update the document record with extracted metadata."""
    result = await session.execute(
        select(Document).where(Document.id == document_id)
    )
    doc = result.scalar_one_or_none()
    if not doc:
        return

    if metadata.title:
        doc.title = metadata.title
    if metadata.entity_name:
        doc.entity_name = metadata.entity_name
    if metadata.report_year:
        doc.report_year = metadata.report_year
    if metadata.publish_date:
        doc.publish_date = metadata.publish_date
    if metadata.doc_category:
        doc.doc_category = metadata.doc_category
    if metadata.currency:
        doc.currency = metadata.currency
    if metadata.amount_unit:
        doc.amount_unit = metadata.amount_unit

    await session.commit()
