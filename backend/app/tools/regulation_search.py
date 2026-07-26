"""Regulation search tool - search regulatory documents with metadata filters."""

from typing import Any

from pydantic import BaseModel, Field

from app.tools.registry import BaseTool


class RegulationSearchInput(BaseModel):
    """Input parameters for regulation search."""

    query: str = Field(description="Search query for regulations")
    issuing_authority: str | None = Field(default=None, description="Filter by issuing authority (e.g. 证监会, 银保监会)")
    publish_date: str | None = Field(default=None, description="Filter by publish date (YYYY-MM-DD or partial)")
    effective_date: str | None = Field(default=None, description="Filter by effective date")
    status: str | None = Field(default=None, description="Filter by status (effective, amended, repealed)")
    article_number: str | None = Field(default=None, description="Search for specific article number (e.g. 第十二条)")


class RegulationSearchTool(BaseTool):
    """Search regulatory documents with metadata and content filters."""

    name = "regulation_search"
    description = (
        "Search regulatory documents by query text and metadata filters including "
        "issuing authority, dates, status, and specific article numbers. "
        "Returns matching regulations with relevant article excerpts."
    )
    parameters = RegulationSearchInput

    async def execute(self, params: RegulationSearchInput, workspace_id: str, **kwargs: Any) -> dict:
        db_session = kwargs.get("db_session")
        if db_session is None:
            return {"regulations": [], "total": 0, "note": "No database session available"}

        from sqlalchemy import and_, or_, select

        from app.models.document import Document, DocumentStatus

        # Build document-level filters
        filters = [
            Document.workspace_id == workspace_id,
            Document.status == DocumentStatus.READY,
            Document.doc_category == "regulation",
        ]

        if params.issuing_authority:
            filters.append(Document.entity_name.ilike(f"%{params.issuing_authority}%"))
        if params.publish_date:
            filters.append(Document.publish_date.ilike(f"%{params.publish_date}%"))
        if params.query:
            filters.append(
                or_(
                    Document.title.ilike(f"%{params.query}%"),
                    Document.filename.ilike(f"%{params.query}%"),
                )
            )

        stmt = select(Document).where(and_(*filters)).limit(20)
        result = await db_session.execute(stmt)
        documents = result.scalars().all()

        regulations = []
        for doc in documents:
            # Search for relevant articles within the document
            relevant_articles = await self._find_articles(
                db_session, doc.id, params
            )

            regulations.append({
                "document_id": doc.id,
                "title": doc.title or doc.filename,
                "authority": doc.entity_name or "",
                "publish_date": doc.publish_date or "",
                "effective_date": "",  # Could be extracted from metadata
                "status": params.status or "effective",
                "relevant_articles": relevant_articles,
            })

        return {"regulations": regulations, "total": len(regulations)}

    async def _find_articles(self, db_session: Any, document_id: str, params: RegulationSearchInput) -> list[dict]:
        """Find relevant articles within a regulation document."""
        from sqlalchemy import and_, select

        from app.models.document import DocumentChunk

        filters = [DocumentChunk.document_id == document_id]

        # Search for specific article number
        if params.article_number:
            filters.append(DocumentChunk.text.ilike(f"%{params.article_number}%"))
        elif params.query:
            # Search by query keywords
            filters.append(DocumentChunk.text.ilike(f"%{params.query}%"))

        stmt = (
            select(DocumentChunk)
            .where(and_(*filters))
            .order_by(DocumentChunk.chunk_index)
            .limit(10)
        )
        result = await db_session.execute(stmt)
        chunks = result.scalars().all()

        articles = []
        for chunk in chunks:
            articles.append({
                "section_path": chunk.section_path or "",
                "page": chunk.start_page,
                "text": chunk.text[:800],
            })

        return articles
