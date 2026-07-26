"""Create report tool - generate structured markdown reports."""

import uuid
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.tools.registry import BaseTool


class ReportSection(BaseModel):
    """A section of the report."""

    heading: str = Field(description="Section heading")
    content: str = Field(description="Section content (markdown)")


class ReportCitation(BaseModel):
    """A citation reference in the report."""

    document_id: str = Field(default="", description="Source document ID")
    title: str = Field(default="", description="Source document title")
    page: int | None = Field(default=None, description="Page reference")
    quote: str = Field(default="", description="Relevant quote")


class CreateReportInput(BaseModel):
    """Input parameters for report creation."""

    report_type: Literal["research", "risk_review"] = Field(description="Type of report")
    title: str = Field(description="Report title")
    sections: list[ReportSection] = Field(description="Report sections", min_length=1)
    citations: list[ReportCitation] = Field(default_factory=list, description="Citations used in the report")


class CreateReportTool(BaseTool):
    """Generate a structured markdown report from sections and citations."""

    name = "create_report"
    description = (
        "Create a structured markdown report (research or risk review) from provided "
        "sections and citations. Generates formatted markdown with proper headings, "
        "content, and a references section."
    )
    parameters = CreateReportInput

    async def execute(self, params: CreateReportInput, workspace_id: str, **kwargs: Any) -> dict:
        report_id = str(uuid.uuid4())

        # Build markdown content
        content = self._build_markdown(params, report_id)

        # Save to database if available
        db_session = kwargs.get("db_session")
        if db_session is not None:
            await self._save_report(db_session, report_id, workspace_id, params, content)

        return {
            "report_id": report_id,
            "title": params.title,
            "content_markdown": content,
            "section_count": len(params.sections),
            "citation_count": len(params.citations),
        }

    def _build_markdown(self, params: CreateReportInput, report_id: str) -> str:
        """Build the full markdown report."""
        lines = []

        # Title
        lines.append(f"# {params.title}")
        lines.append("")

        # Metadata
        report_type_label = "研究报告" if params.report_type == "research" else "风险审查报告"
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
        lines.append(f"> **报告类型**: {report_type_label}  ")
        lines.append(f"> **生成时间**: {now} UTC  ")
        lines.append(f"> **报告ID**: {report_id}")
        lines.append("")
        lines.append("---")
        lines.append("")

        # Table of contents
        if len(params.sections) > 2:
            lines.append("## 目录")
            lines.append("")
            for i, section in enumerate(params.sections, 1):
                lines.append(f"{i}. [{section.heading}](#{i}-{section.heading})")
            lines.append("")
            lines.append("---")
            lines.append("")

        # Sections
        for i, section in enumerate(params.sections, 1):
            lines.append(f"## {i}. {section.heading}")
            lines.append("")
            lines.append(section.content)
            lines.append("")

        # Citations / References
        if params.citations:
            lines.append("---")
            lines.append("")
            lines.append("## 参考文献")
            lines.append("")
            for i, citation in enumerate(params.citations, 1):
                ref_parts = [f"[{i}]"]
                if citation.title:
                    ref_parts.append(f"**{citation.title}**")
                if citation.page is not None:
                    ref_parts.append(f"第{citation.page}页")
                if citation.quote:
                    quote_short = citation.quote[:100] + ("..." if len(citation.quote) > 100 else "")
                    ref_parts.append(f'"{quote_short}"')
                lines.append(" ".join(ref_parts))
                lines.append("")

        return "\n".join(lines)

    async def _save_report(
        self, db_session: Any, report_id: str, workspace_id: str,
        params: CreateReportInput, content: str
    ) -> None:
        """Save report to database."""
        try:
            import json

            from sqlalchemy import text

            await db_session.execute(
                text("""
                    INSERT INTO reports (id, workspace_id, report_type, title, content, sections, citations, created_at)
                    VALUES (:id, :workspace_id, :report_type, :title, :content, :sections, :citations, :created_at)
                """),
                {
                    "id": report_id,
                    "workspace_id": workspace_id,
                    "report_type": params.report_type,
                    "title": params.title,
                    "content": content,
                    "sections": json.dumps(
                        [{"heading": s.heading, "content": s.content} for s in params.sections],
                        ensure_ascii=False,
                    ),
                    "citations": json.dumps(
                        [{"document_id": c.document_id, "title": c.title, "page": c.page, "quote": c.quote}
                         for c in params.citations],
                        ensure_ascii=False,
                    ),
                    "created_at": datetime.now(timezone.utc),
                },
            )
            await db_session.commit()
        except Exception:
            # Non-critical: don't fail the tool if saving fails
            pass
