"""Read page tool - read content of a specific page in a document."""

from typing import Any

from pydantic import BaseModel, Field

from app.tools.registry import BaseTool


class ReadPageInput(BaseModel):
    """Input parameters for reading a page."""

    document_id: str = Field(description="The document ID")
    page_index: int = Field(ge=0, description="0-based physical page index")


class ReadPageTool(BaseTool):
    """Read the text content and tables on a specific page of a document."""

    name = "read_page"
    description = (
        "Read the full text content of a specific page in a document. "
        "Returns the page text, printed page number, and any tables on that page. "
        "Useful for verifying citations or reading surrounding context."
    )
    parameters = ReadPageInput

    async def execute(self, params: ReadPageInput, workspace_id: str, **kwargs: Any) -> dict:
        db_session = kwargs.get("db_session")
        if db_session is None:
            return {"error": "No database session available", "document_id": params.document_id}

        from sqlalchemy import and_, select

        from app.models.document import DocumentPage, DocumentTable

        # Get the page
        stmt = select(DocumentPage).where(
            and_(
                DocumentPage.document_id == params.document_id,
                DocumentPage.pdf_page_index == params.page_index,
            )
        )
        result = await db_session.execute(stmt)
        page = result.scalar_one_or_none()

        if page is None:
            return {
                "document_id": params.document_id,
                "page_index": params.page_index,
                "error": f"Page {params.page_index} not found in document",
            }

        # Get tables on this page
        stmt = select(DocumentTable).where(
            and_(
                DocumentTable.document_id == params.document_id,
                DocumentTable.page_index == params.page_index,
            )
        )
        result = await db_session.execute(stmt)
        tables = result.scalars().all()

        tables_on_page = []
        for table in tables:
            import json
            headers = []
            if table.headers:
                try:
                    headers = json.loads(table.headers)
                except (json.JSONDecodeError, TypeError):
                    headers = [table.headers]

            tables_on_page.append({
                "table_id": table.id,
                "table_name": table.table_name or "",
                "headers": headers,
                "row_count": table.row_count,
                "col_count": table.col_count,
            })

        return {
            "document_id": params.document_id,
            "page_index": params.page_index,
            "printed_page_number": page.printed_page_number,
            "text": page.text_content or "",
            "tables_on_page": tables_on_page,
        }
