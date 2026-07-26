"""Compare documents tool - extract and compare specific aspects across documents."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.tools.registry import BaseTool


class CompareDocumentsInput(BaseModel):
    """Input parameters for document comparison."""

    document_ids: list[str] = Field(description="List of document IDs to compare", min_length=2)
    aspect: Literal[
        "numbers",
        "definitions",
        "conditions",
        "obligations",
        "exceptions",
        "risk_statements",
        "regulation_versions",
    ] = Field(description="The aspect to compare across documents")


class CompareDocumentsTool(BaseTool):
    """Compare specific aspects across multiple documents."""

    name = "compare_documents"
    description = (
        "Compare specific aspects (numbers, definitions, conditions, obligations, "
        "exceptions, risk statements, regulation versions) across multiple documents. "
        "Extracts relevant content and identifies differences and similarities."
    )
    parameters = CompareDocumentsInput

    async def execute(self, params: CompareDocumentsInput, workspace_id: str, **kwargs: Any) -> dict:
        db_session = kwargs.get("db_session")
        if db_session is None:
            return {"error": "No database session available", "aspect": params.aspect}

        from sqlalchemy import and_, select

        from app.models.document import Document

        # Fetch documents
        stmt = select(Document).where(
            and_(
                Document.id.in_(params.document_ids),
                Document.workspace_id == workspace_id,
            )
        )
        result = await db_session.execute(stmt)
        documents = {doc.id: doc for doc in result.scalars().all()}

        if len(documents) < 2:
            return {
                "error": f"Need at least 2 valid documents, found {len(documents)}",
                "aspect": params.aspect,
            }

        # Extract aspect-relevant chunks from each document
        items = []
        for doc_id in params.document_ids:
            doc = documents.get(doc_id)
            if not doc:
                items.append({
                    "document_id": doc_id,
                    "title": "NOT FOUND",
                    "content": [],
                })
                continue

            chunks = await self._extract_aspect_chunks(db_session, doc_id, params.aspect)
            items.append({
                "document_id": doc_id,
                "title": doc.title or doc.filename,
                "content": chunks,
            })

        # Compute differences and similarities
        differences, similarities = self._analyze_comparisons(items, params.aspect)

        return {
            "aspect": params.aspect,
            "items": items,
            "differences": differences,
            "similarities": similarities,
        }

    async def _extract_aspect_chunks(self, db_session: Any, document_id: str, aspect: str) -> list[str]:
        """Extract chunks relevant to the specified aspect."""
        from sqlalchemy import and_, or_, select

        from app.models.document import DocumentChunk

        # Define keyword patterns for each aspect
        aspect_keywords = {
            "numbers": ["万元", "亿元", "元", "%", "增长", "下降", "同比", "环比"],
            "definitions": ["是指", "定义", "含义", "即", "所谓"],
            "conditions": ["条件", "满足", "应当", "须", "前提"],
            "obligations": ["应当", "必须", "义务", "责任", "不得"],
            "exceptions": ["除外", "例外", "但是", "不适用", "豁免"],
            "risk_statements": ["风险", "警示", "注意", "可能", "不确定"],
            "regulation_versions": ["修订", "版本", "施行", "废止", "生效"],
        }

        keywords = aspect_keywords.get(aspect, [])
        if not keywords:
            return []

        # Search chunks containing aspect keywords
        keyword_filters = [DocumentChunk.text.ilike(f"%{kw}%") for kw in keywords]

        stmt = (
            select(DocumentChunk)
            .where(
                and_(
                    DocumentChunk.document_id == document_id,
                    or_(*keyword_filters),
                )
            )
            .order_by(DocumentChunk.chunk_index)
            .limit(20)
        )
        result = await db_session.execute(stmt)
        chunks = result.scalars().all()

        return [chunk.text[:500] for chunk in chunks]

    def _analyze_comparisons(self, items: list[dict], aspect: str) -> tuple[list[str], list[str]]:
        """Analyze differences and similarities between document contents."""
        differences = []
        similarities = []

        # Compare content counts
        contents = [(item["title"], item["content"]) for item in items if item["content"]]

        if len(contents) >= 2:
            # Check content volume differences
            lengths = [(title, len(content)) for title, content in contents]
            max_len = max(l for _, l in lengths)
            min_len = min(l for _, l in lengths)

            if max_len > 0 and min_len == 0:
                differences.append("Some documents have no content matching this aspect")
            elif max_len > min_len * 2:
                differences.append(
                    f"Significant difference in {aspect} coverage: "
                    f"max {max_len} items vs min {min_len} items"
                )

            # Check for overlapping content (simple text similarity)
            if len(contents) == 2:
                set_a = set(contents[0][1])
                set_b = set(contents[1][1])
                overlap = set_a & set_b
                if overlap:
                    similarities.append(f"Found {len(overlap)} identical content segments")
                if set_a - set_b:
                    differences.append(
                        f"{contents[0][0]} has {len(set_a - set_b)} unique {aspect} segments"
                    )
                if set_b - set_a:
                    differences.append(
                        f"{contents[1][0]} has {len(set_b - set_a)} unique {aspect} segments"
                    )

        return differences, similarities
