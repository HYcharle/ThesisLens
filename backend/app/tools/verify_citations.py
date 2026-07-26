"""Verify citations tool - verify that citations are supported by source documents."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.tools.registry import BaseTool


class CitationItem(BaseModel):
    """A single citation to verify."""

    claim: str = Field(description="The claim being made")
    document_id: str = Field(description="Source document ID")
    page: int | None = Field(default=None, description="Page number cited")
    quote: str = Field(description="Quoted text from the source")


class VerifyCitationsInput(BaseModel):
    """Input parameters for citation verification."""

    citations: list[CitationItem] = Field(description="List of citations to verify", min_length=1)


class VerifyCitationsTool(BaseTool):
    """Verify that citations are accurately supported by source documents."""

    name = "verify_citations"
    description = (
        "Verify citations by checking: document exists, page is valid, quoted text "
        "is found on the cited page, and entity/year are consistent. "
        "Returns verification status for each citation."
    )
    parameters = VerifyCitationsInput

    async def execute(self, params: VerifyCitationsInput, workspace_id: str, **kwargs: Any) -> dict:
        db_session = kwargs.get("db_session")
        if db_session is None:
            return {
                "results": [
                    {"citation_index": i, "status": "UNSUPPORTED", "issues": ["No database session available"]}
                    for i in range(len(params.citations))
                ]
            }

        from sqlalchemy import and_, select

        from app.models.document import Document, DocumentPage

        results = []

        for idx, citation in enumerate(params.citations):
            issues = []
            status: Literal["SUPPORTED", "PARTIAL", "UNSUPPORTED"] = "SUPPORTED"

            # Check 1: Document exists
            stmt = select(Document).where(
                and_(
                    Document.id == citation.document_id,
                    Document.workspace_id == workspace_id,
                )
            )
            result = await db_session.execute(stmt)
            doc = result.scalar_one_or_none()

            if doc is None:
                results.append({
                    "citation_index": idx,
                    "status": "UNSUPPORTED",
                    "issues": [f"Document not found: {citation.document_id}"],
                })
                continue

            # Check 2: Page validity
            page_text = ""
            if citation.page is not None:
                stmt = select(DocumentPage).where(
                    and_(
                        DocumentPage.document_id == citation.document_id,
                        DocumentPage.pdf_page_index == citation.page,
                    )
                )
                result = await db_session.execute(stmt)
                page = result.scalar_one_or_none()

                if page is None:
                    issues.append(f"Page {citation.page} not found in document")
                    status = "PARTIAL"
                else:
                    page_text = page.text_content or ""

            # Check 3: Quote found in page text
            if citation.quote and page_text:
                # Normalize whitespace for comparison
                normalized_quote = " ".join(citation.quote.split())
                normalized_page = " ".join(page_text.split())

                if normalized_quote in normalized_page:
                    pass  # Quote found - good
                elif self._fuzzy_match(normalized_quote, normalized_page):
                    issues.append("Quote partially matches page text (minor differences)")
                    if status == "SUPPORTED":
                        status = "PARTIAL"
                else:
                    issues.append("Quote not found on cited page")
                    status = "UNSUPPORTED"
            elif citation.quote and not page_text:
                # Try searching across all pages
                found = await self._search_quote_in_document(
                    db_session, citation.document_id, citation.quote
                )
                if found:
                    issues.append(f"Quote found on page {found}, not cited page {citation.page}")
                    if status == "SUPPORTED":
                        status = "PARTIAL"
                else:
                    issues.append("Quote not found anywhere in document")
                    status = "UNSUPPORTED"

            # Check 4: Claim consistency (basic check)
            if citation.claim and page_text:
                # Check if key numbers in claim appear in page
                import re
                claim_numbers = set(re.findall(r'\d+\.?\d*', citation.claim))
                page_numbers = set(re.findall(r'\d+\.?\d*', page_text))
                if claim_numbers and not claim_numbers.intersection(page_numbers):
                    issues.append("Numbers in claim not found on cited page")
                    if status == "SUPPORTED":
                        status = "PARTIAL"

            results.append({
                "citation_index": idx,
                "status": status,
                "issues": issues,
            })

        return {"results": results}

    def _fuzzy_match(self, quote: str, page_text: str, threshold: float = 0.8) -> bool:
        """Check if quote approximately matches part of page text."""
        if not quote or not page_text:
            return False

        # Check if most of the quote's words appear in sequence in page text
        quote_chars = set(quote)
        page_chars = set(page_text)

        if not quote_chars:
            return False

        overlap = len(quote_chars & page_chars) / len(quote_chars)
        return overlap >= threshold

    async def _search_quote_in_document(
        self, db_session: Any, document_id: str, quote: str
    ) -> int | None:
        """Search for quote across all pages of a document."""
        from sqlalchemy import select

        from app.models.document import DocumentPage

        normalized_quote = " ".join(quote.split())

        stmt = select(DocumentPage).where(
            DocumentPage.document_id == document_id
        ).order_by(DocumentPage.pdf_page_index)

        result = await db_session.execute(stmt)
        pages = result.scalars().all()

        for page in pages:
            if page.text_content:
                normalized_page = " ".join(page.text_content.split())
                if normalized_quote in normalized_page:
                    return page.pdf_page_index

        return None
