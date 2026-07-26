"""Search evidence tool - hybrid retrieval over document chunks."""

from typing import Any

from pydantic import BaseModel, Field

from app.tools.registry import BaseTool


class SearchEvidenceInput(BaseModel):
    """Input parameters for evidence search."""

    query: str = Field(description="Search query for evidence retrieval")
    document_ids: list[str] | None = Field(default=None, description="Restrict search to specific documents")
    top_k: int = Field(default=10, ge=1, le=50, description="Number of results to return")
    section_filter: str | None = Field(default=None, description="Filter by section path keyword")
    year_filter: int | None = Field(default=None, description="Filter by document year")
    table_only: bool = Field(default=False, description="Only return table-type chunks")
    per_document_quota: int = Field(default=5, ge=1, le=20, description="Max chunks per document")


class SearchEvidenceTool(BaseTool):
    """Search for evidence using hybrid retrieval (dense + sparse + metadata)."""

    name = "search_evidence"
    description = (
        "Search for relevant evidence chunks using hybrid retrieval. Supports filtering "
        "by document, section, year, and table-only mode. Returns ranked text chunks "
        "with source metadata."
    )
    parameters = SearchEvidenceInput

    async def execute(self, params: SearchEvidenceInput, workspace_id: str, **kwargs: Any) -> dict:
        retrieval_engine = kwargs.get("retrieval_engine")
        db_session = kwargs.get("db_session")

        # If retrieval engine is available, use it
        if retrieval_engine is not None:
            return await self._search_with_engine(params, workspace_id, retrieval_engine)

        # Fallback: direct database search
        if db_session is not None:
            return await self._search_with_db(params, workspace_id, db_session)

        return {"evidence": [], "total": 0, "note": "No retrieval engine or database session available"}

    async def _search_with_engine(self, params: SearchEvidenceInput, workspace_id: str, engine: Any) -> dict:
        """Use the hybrid retrieval engine."""
        search_kwargs: dict[str, Any] = {
            "query": params.query,
            "workspace_id": workspace_id,
            "top_k": params.top_k,
            "per_document_quota": params.per_document_quota,
        }
        if params.document_ids:
            search_kwargs["document_ids"] = params.document_ids
        if params.section_filter:
            search_kwargs["section_filter"] = params.section_filter
        if params.year_filter:
            search_kwargs["year_filter"] = params.year_filter
        if params.table_only:
            search_kwargs["chunk_type"] = "table"

        results = await engine.search(**search_kwargs)

        evidence = []
        for item in results:
            evidence.append({
                "chunk_id": item.get("chunk_id", ""),
                "document_id": item.get("document_id", ""),
                "title": item.get("title", ""),
                "page": item.get("page"),
                "section_path": item.get("section_path", ""),
                "text": item.get("text", ""),
                "score": round(item.get("score", 0.0), 4),
                "retrieval_method": item.get("method", "hybrid"),
            })

        return {"evidence": evidence, "total": len(evidence)}

    async def _search_with_db(self, params: SearchEvidenceInput, workspace_id: str, db_session: Any) -> dict:
        """Fallback: search chunks directly from database."""
        from sqlalchemy import and_, select

        from app.models.document import Document, DocumentChunk

        filters = [
            Document.workspace_id == workspace_id,
            DocumentChunk.document_id == Document.id,
        ]

        if params.document_ids:
            filters.append(DocumentChunk.document_id.in_(params.document_ids))
        if params.table_only:
            filters.append(DocumentChunk.chunk_type == "table")
        if params.section_filter:
            filters.append(DocumentChunk.section_path.ilike(f"%{params.section_filter}%"))
        if params.query:
            filters.append(DocumentChunk.text.ilike(f"%{params.query}%"))

        stmt = (
            select(DocumentChunk)
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(and_(*filters))
            .limit(params.top_k * 2)
        )

        result = await db_session.execute(stmt)
        chunks = result.scalars().all()

        # Apply per-document quota
        doc_counts: dict[str, int] = {}
        evidence = []
        for chunk in chunks:
            doc_id = chunk.document_id
            count = doc_counts.get(doc_id, 0)
            if count >= params.per_document_quota:
                continue
            doc_counts[doc_id] = count + 1

            evidence.append({
                "chunk_id": chunk.id,
                "document_id": chunk.document_id,
                "title": "",
                "page": chunk.start_page,
                "section_path": chunk.section_path or "",
                "text": chunk.text,
                "score": 0.5,
                "retrieval_method": "keyword_fallback",
            })

            if len(evidence) >= params.top_k:
                break

        return {"evidence": evidence, "total": len(evidence)}
