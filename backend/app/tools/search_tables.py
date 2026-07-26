"""Search tables tool - search document tables and their cells."""

import json
from typing import Any

from pydantic import BaseModel, Field

from app.tools.registry import BaseTool


class SearchTablesInput(BaseModel):
    """Input parameters for table search."""

    query: str = Field(description="Search query for tables")
    document_ids: list[str] | None = Field(default=None, description="Restrict to specific documents")
    indicator_name: str | None = Field(default=None, description="Filter by financial indicator name")
    year: int | None = Field(default=None, description="Filter by document year")
    entity_name: str | None = Field(default=None, description="Filter by entity name")


class SearchTablesTool(BaseTool):
    """Search document tables and cells for financial data."""

    name = "search_tables"
    description = (
        "Search structured tables in documents. Finds tables matching the query "
        "and returns headers plus matching rows with cell values. Useful for "
        "extracting specific financial figures from tables."
    )
    parameters = SearchTablesInput

    async def execute(self, params: SearchTablesInput, workspace_id: str, **kwargs: Any) -> dict:
        db_session = kwargs.get("db_session")
        if db_session is None:
            return {"tables": [], "total": 0, "note": "No database session available"}

        from sqlalchemy import and_, or_, select

        from app.models.document import Document, DocumentTable

        # Build filters for tables
        filters = [
            Document.workspace_id == workspace_id,
            DocumentTable.document_id == Document.id,
        ]

        if params.document_ids:
            filters.append(DocumentTable.document_id.in_(params.document_ids))
        if params.year:
            filters.append(Document.report_year == params.year)
        if params.entity_name:
            filters.append(Document.entity_name.ilike(f"%{params.entity_name}%"))

        # Text search on table name
        text_filters = []
        if params.query:
            text_filters.append(DocumentTable.table_name.ilike(f"%{params.query}%"))
            text_filters.append(DocumentTable.raw_text.ilike(f"%{params.query}%"))
        if params.indicator_name:
            text_filters.append(DocumentTable.table_name.ilike(f"%{params.indicator_name}%"))
            text_filters.append(DocumentTable.raw_text.ilike(f"%{params.indicator_name}%"))

        if text_filters:
            filters.append(or_(*text_filters))

        stmt = (
            select(DocumentTable)
            .join(Document, DocumentTable.document_id == Document.id)
            .where(and_(*filters))
            .limit(20)
        )
        result = await db_session.execute(stmt)
        tables = result.scalars().all()

        results = []
        for table in tables:
            # Parse headers
            headers = []
            if table.headers:
                try:
                    headers = json.loads(table.headers)
                except (json.JSONDecodeError, TypeError):
                    headers = [table.headers]

            # Get matching cells/rows
            matching_rows = await self._get_matching_rows(
                db_session, table.id, params
            )

            results.append({
                "table_id": table.id,
                "table_name": table.table_name or "",
                "document_id": table.document_id,
                "page": table.page_index,
                "headers": headers,
                "matching_rows": matching_rows,
            })

        return {"tables": results, "total": len(results)}

    async def _get_matching_rows(
        self, db_session: Any, table_id: str, params: SearchTablesInput
    ) -> list[dict]:
        """Get rows from a table that match the search criteria."""
        from sqlalchemy import select

        from app.models.document import DocumentTableCell

        # Get all cells for this table
        stmt = (
            select(DocumentTableCell)
            .where(DocumentTableCell.table_id == table_id)
            .order_by(DocumentTableCell.row_index, DocumentTableCell.col_index)
        )
        result = await db_session.execute(stmt)
        cells = result.scalars().all()

        if not cells:
            return []

        # Group cells by row
        rows: dict[int, list] = {}
        for cell in cells:
            if cell.row_index not in rows:
                rows[cell.row_index] = []
            rows[cell.row_index].append(cell)

        # Filter rows by query/indicator
        search_terms = []
        if params.query:
            search_terms.append(params.query.lower())
        if params.indicator_name:
            search_terms.append(params.indicator_name.lower())

        matching_rows = []
        for row_idx in sorted(rows.keys()):
            row_cells = rows[row_idx]
            row_label = row_cells[0].row_label if row_cells else f"Row {row_idx}"

            # Check if row matches search terms
            if search_terms:
                row_text = " ".join(
                    (c.value or "") + " " + (c.row_label or "") + " " + (c.col_label or "")
                    for c in row_cells
                ).lower()
                if not any(term in row_text for term in search_terms):
                    continue

            # Build values dict
            values = {}
            for cell in row_cells:
                col_key = cell.col_label or f"col_{cell.col_index}"
                values[col_key] = {
                    "value": cell.value,
                    "numeric_value": cell.numeric_value,
                    "unit": cell.unit,
                }

            matching_rows.append({
                "row_label": row_label or f"Row {row_idx}",
                "values": values,
            })

            if len(matching_rows) >= 20:
                break

        return matching_rows
