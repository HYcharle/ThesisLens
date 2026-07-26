"""Workspace-scoped adapter around the in-memory hybrid retriever."""

from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document import Document, DocumentChunk
from app.retrieval.hybrid import HybridRetriever, RetrievalConfig


class WorkspaceRetrievalEngine:
    """Build and query a financial-domain index for one workspace."""

    def __init__(self, retriever: HybridRetriever, document_titles: dict[str, str]) -> None:
        self.retriever = retriever
        self.document_titles = document_titles

    @classmethod
    async def build(cls, session: AsyncSession, workspace_id: str) -> "WorkspaceRetrievalEngine":
        stmt = (
            select(DocumentChunk, Document)
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(Document.workspace_id == workspace_id)
            .order_by(DocumentChunk.document_id, DocumentChunk.chunk_index)
        )
        rows = (await session.execute(stmt)).all()
        chunks: list[dict[str, Any]] = []
        titles: dict[str, str] = {}
        for chunk, document in rows:
            title = document.title or document.filename
            titles[document.id] = title
            chunks.append(
                {
                    "chunk_id": str(chunk.id),
                    "document_id": str(chunk.document_id),
                    "text": chunk.text,
                    "page": chunk.start_page,
                    "section_path": (chunk.section_path or "").split("/") if chunk.section_path else [],
                    "chunk_type": chunk.chunk_type,
                    "year": document.report_year,
                    "domain": document.doc_category,
                    "metadata": {
                        "title": title,
                        "filename": document.filename,
                        "entity_name": document.entity_name,
                        "year": document.report_year,
                    },
                }
            )

        config = RetrievalConfig(max_results=12, max_candidate_docs=20)
        retriever = HybridRetriever(config)
        retriever.load_documents(chunks)
        return cls(retriever, titles)

    async def search(
        self,
        *,
        query: str,
        workspace_id: str,
        top_k: int = 10,
        document_ids: list[str] | None = None,
        section_filter: str | None = None,
        year_filter: int | None = None,
        chunk_type: str | None = None,
        **_: Any,
    ) -> list[dict[str, Any]]:
        """Search using BM25, document recall and financial-domain boosts."""
        results = await self.retriever.retrieve_async(
            query,
            document_ids=document_ids,
            limit=max(top_k * 2, top_k),
        )
        output: list[dict[str, Any]] = []
        for item in results:
            if section_filter and section_filter not in "/".join(item.section_path):
                continue
            if chunk_type and item.chunk_type != chunk_type:
                continue
            if year_filter and item.metadata.get("year") not in (None, year_filter):
                continue
            output.append(
                {
                    **item.to_dict(),
                    "title": self.document_titles.get(item.document_id, item.metadata.get("title", "")),
                }
            )
            if len(output) >= top_k:
                break
        return output
