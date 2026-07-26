"""Search documents tool - search documents table by metadata and full-text search."""

from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import and_, or_, select

from app.tools.registry import BaseTool


class SearchDocumentsInput(BaseModel):
    """Input parameters for document search."""

    query: str = Field(description="Search query text")
    entity_name: str | None = Field(default=None, description="Filter by entity/company name")
    year: int | None = Field(default=None, description="Filter by report year")
    doc_type: str | None = Field(default=None, description="Filter by document category (e.g. financial_report, regulation)")
    regulation_name: str | None = Field(default=None, description="Filter by regulation name keyword")


class SearchDocumentsTool(BaseTool):
    """Search documents by metadata filters and full-text search."""

    name = "search_documents"
    description = (
        "Search the document library by query text and optional metadata filters "
        "(entity name, year, document type, regulation name). Returns matching documents "
        "with relevance scores."
    )
    parameters = SearchDocumentsInput

    async def execute(self, params: SearchDocumentsInput, workspace_id: str, **kwargs: Any) -> dict:
        db_session = kwargs.get("db_session")
        if db_session is None:
            return {"documents": [], "total": 0, "note": "No database session available"}

        from app.models.document import Document, DocumentStatus

        # Build query filters
        filters = [
            Document.workspace_id == workspace_id,
            Document.status == DocumentStatus.READY,
        ]

        if params.entity_name:
            filters.append(Document.entity_name.ilike(f"%{params.entity_name}%"))
        if params.year:
            filters.append(Document.report_year == params.year)
        if params.doc_type:
            filters.append(Document.doc_category == params.doc_type)
        if params.regulation_name:
            filters.append(
                or_(
                    Document.title.ilike(f"%{params.regulation_name}%"),
                    Document.filename.ilike(f"%{params.regulation_name}%"),
                )
            )

        # Text search on title and filename
        if params.query:
            from app.retrieval.fts import tokenize_query

            stop_terms = {
                "什么", "哪些", "如何", "是否", "请问", "本期", "情况",
                "分析", "对比", "引用", "来源", "研究",
            }
            query_terms = [
                term for term in tokenize_query(params.query, max_terms=20)
                if len(term) >= 2 and term not in stop_terms
            ][:10]
            query_filter = or_(
                *[
                    column.ilike(f"%{term}%")
                    for term in query_terms
                    for column in (Document.title, Document.filename, Document.entity_name)
                ]
            ) if query_terms else or_(
                Document.title.ilike(f"%{params.query}%"),
                Document.filename.ilike(f"%{params.query}%"),
                Document.entity_name.ilike(f"%{params.query}%"),
            )
            filters.append(query_filter)

        stmt = select(Document).where(and_(*filters)).limit(50)
        result = await db_session.execute(stmt)
        documents = result.scalars().all()

        # Build results with simple relevance scoring
        results = []
        for doc in documents:
            score = self._compute_relevance(doc, params)
            results.append({
                "document_id": doc.id,
                "title": doc.title or doc.filename,
                "entity_name": doc.entity_name,
                "year": doc.report_year,
                "doc_category": doc.doc_category,
                "relevance_score": round(score, 3),
            })

        # Sort by relevance
        results.sort(key=lambda x: x["relevance_score"], reverse=True)

        return {"documents": results, "total": len(results)}

    def _compute_relevance(self, doc: Any, params: SearchDocumentsInput) -> float:
        """Simple relevance scoring based on filter matches."""
        score = 0.5  # Base score for matching

        title = (doc.title or "").lower()
        query_lower = params.query.lower() if params.query else ""

        if query_lower and query_lower in title:
            score += 0.3
        elif query_lower:
            from app.retrieval.fts import tokenize_query

            searchable = " ".join(
                value for value in (doc.title, doc.filename, doc.entity_name) if value
            ).lower()
            matches = sum(
                1 for term in tokenize_query(query_lower, max_terms=20)
                if len(term) >= 2 and term in searchable
            )
            score += min(matches * 0.04, 0.3)
        if params.entity_name and doc.entity_name and params.entity_name.lower() in doc.entity_name.lower():
            score += 0.1
        if params.year and doc.report_year == params.year:
            score += 0.1

        return min(score, 1.0)
