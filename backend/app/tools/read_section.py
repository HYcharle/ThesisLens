"""Read section tool - read all chunks in a document section consecutively."""

from typing import Any

from pydantic import BaseModel, Field

from app.tools.registry import BaseTool


class ReadSectionInput(BaseModel):
    """Input parameters for reading a section."""

    document_id: str = Field(description="The document ID")
    section_path: str | None = Field(default=None, description="Section path (e.g. '第三章/第二节/一、xxx')")
    section_id: str | None = Field(default=None, description="Section ID (alternative to section_path)")


class ReadSectionTool(BaseTool):
    """Read all chunks in a document section to get the full section text."""

    name = "read_section"
    description = (
        "Read the full text of a document section by its path or ID. "
        "Returns all chunks in the section concatenated in order, "
        "useful for getting complete context around a specific section."
    )
    parameters = ReadSectionInput

    async def execute(self, params: ReadSectionInput, workspace_id: str, **kwargs: Any) -> dict:
        db_session = kwargs.get("db_session")
        if db_session is None:
            return {"error": "No database session available", "document_id": params.document_id}

        from sqlalchemy import and_, select

        from app.models.document import DocumentChunk, DocumentSection

        # Resolve section_id from section_path if needed
        section_id = params.section_id
        section_path = params.section_path

        if not section_id and section_path:
            stmt = select(DocumentSection).where(
                and_(
                    DocumentSection.document_id == params.document_id,
                    DocumentSection.path == section_path,
                )
            )
            result = await db_session.execute(stmt)
            section = result.scalar_one_or_none()
            if section is None:
                # Try partial match
                stmt = select(DocumentSection).where(
                    and_(
                        DocumentSection.document_id == params.document_id,
                        DocumentSection.path.ilike(f"%{section_path}%"),
                    )
                )
                result = await db_session.execute(stmt)
                section = result.scalars().first()

            if section is None:
                return {
                    "document_id": params.document_id,
                    "section_path": section_path,
                    "error": f"Section not found: {section_path}",
                }
            section_id = section.id
            section_path = section.path

        if not section_id:
            return {
                "document_id": params.document_id,
                "error": "Either section_path or section_id must be provided",
            }

        # Get all chunks in this section, ordered by chunk_index
        stmt = (
            select(DocumentChunk)
            .where(
                and_(
                    DocumentChunk.document_id == params.document_id,
                    DocumentChunk.section_id == section_id,
                )
            )
            .order_by(DocumentChunk.chunk_index)
        )
        result = await db_session.execute(stmt)
        chunks = result.scalars().all()

        if not chunks:
            return {
                "document_id": params.document_id,
                "section_path": section_path or "",
                "full_text": "",
                "pages": [],
                "chunk_count": 0,
                "note": "No chunks found for this section",
            }

        # Concatenate chunk texts
        full_text = "\n\n".join(chunk.text for chunk in chunks)
        pages = sorted(set(
            p for chunk in chunks
            for p in [chunk.start_page, chunk.end_page]
            if p is not None
        ))

        return {
            "document_id": params.document_id,
            "section_path": section_path or chunks[0].section_path or "",
            "full_text": full_text,
            "pages": pages,
            "chunk_count": len(chunks),
        }
