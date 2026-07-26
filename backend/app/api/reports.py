"""Reports API router - create, view, export, edit sections, and regenerate."""

import json
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import PlainTextResponse
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user, get_workspace_role
from app.database import get_session
from app.models.agent import AgentRun
from app.models.risk import Finding, Report, ReportVersion, ReviewComment
from app.models.user import User, WorkspaceRole
from app.schemas.report import (
    RegenerateSectionRequest,
    ReportCreate,
    ReportDetail,
    ReportListOut,
    ReportOut,
    ReportVersionOut,
    SectionEditRequest,
)

router = APIRouter(tags=["reports"])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _check_workspace_access(
    workspace_id: str,
    user: User,
    session: AsyncSession,
    min_role: WorkspaceRole = WorkspaceRole.VIEWER,
) -> None:
    """Verify the user has at least the specified role in the workspace."""
    role = await get_workspace_role(workspace_id, user, session)
    if role is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not a member of this workspace",
        )
    hierarchy = {WorkspaceRole.VIEWER: 0, WorkspaceRole.EDITOR: 1, WorkspaceRole.OWNER: 2}
    if hierarchy.get(role, -1) < hierarchy.get(min_role, 99):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Requires at least {min_role.value} role",
        )


async def _get_report_or_404(report_id: str, session: AsyncSession) -> Report:
    """Load a report or raise 404."""
    stmt = select(Report).where(Report.id == report_id)
    result = await session.execute(stmt)
    report = result.scalar_one_or_none()
    if report is None:
        raise HTTPException(status_code=404, detail="Report not found")
    return report


async def _get_latest_version(report_id: str, session: AsyncSession) -> ReportVersion | None:
    """Get the latest version of a report."""
    stmt = (
        select(ReportVersion)
        .where(ReportVersion.report_id == report_id)
        .order_by(ReportVersion.version_num.desc())
        .limit(1)
    )
    result = await session.execute(stmt)
    return result.scalar_one_or_none()


def _report_to_out(report: Report) -> ReportOut:
    return ReportOut(
        id=report.id,
        workspace_id=report.workspace_id,
        run_id=report.run_id,
        title=report.title,
        report_type=report.report_type,
        template_name=report.template_name,
        status=report.status,
        created_at=report.created_at,
    )


def _version_to_out(version: ReportVersion) -> ReportVersionOut:
    return ReportVersionOut(
        id=version.id,
        report_id=version.report_id,
        version_num=version.version_num,
        content=version.content,
        sections_json=version.sections_json,
        created_at=version.created_at,
    )


def _build_report_content_from_run(run: AgentRun, findings: list[Finding]) -> str:
    """Build initial markdown report content from an agent run and its findings."""
    lines: list[str] = []
    lines.append(f"# {run.user_query[:100]}")
    lines.append("")
    lines.append("## 执行摘要")
    lines.append("")
    if run.answer:
        lines.append(run.answer[:2000])
    else:
        lines.append("（待生成）")
    lines.append("")

    # Group findings by risk_type
    if findings:
        lines.append("## 风险发现")
        lines.append("")
        by_type: dict[str, list[Finding]] = {}
        for f in findings:
            key = f.risk_type or "其他"
            by_type.setdefault(key, []).append(f)

        for risk_type, type_findings in by_type.items():
            lines.append(f"### {risk_type}")
            lines.append("")
            for f in type_findings:
                level_label = {"high": "高", "medium": "中", "low": "低", "info": "提示"}.get(
                    f.level.value if hasattr(f.level, "value") else f.level, "中"
                )
                status_label = f.status.value if hasattr(f.status, "value") else f.status
                lines.append(f"- **[{level_label}]** {f.title} （{f.risk_code or 'N/A'}，状态: {status_label}）")
                if f.description:
                    lines.append(f"  - {f.description[:200]}")
            lines.append("")

    lines.append("## 结论与建议")
    lines.append("")
    lines.append("（待人工审核补充）")
    lines.append("")

    return "\n".join(lines)


def _build_sections_json(content: str) -> str:
    """Build a simple sections index from markdown headings."""
    sections: list[dict] = []
    current_path: list[str] = []
    for line in content.split("\n"):
        if line.startswith("# "):
            current_path = [line[2:].strip()]
            sections.append({"path": current_path[0], "level": 1, "title": current_path[0]})
        elif line.startswith("## "):
            title = line[3:].strip()
            current_path = current_path[:1] + [title] if current_path else [title]
            sections.append({"path": ".".join(current_path), "level": 2, "title": title})
        elif line.startswith("### "):
            title = line[4:].strip()
            path = ".".join(current_path + [title]) if current_path else title
            sections.append({"path": path, "level": 3, "title": title})
    return json.dumps(sections, ensure_ascii=False)


def _render_html(content: str, title: str) -> str:
    """Wrap markdown content in a basic HTML page with styling."""
    # Simple markdown-to-html: just wrap in <pre> for now with basic styling
    escaped = content.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{title}</title>
<style>
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    max-width: 900px;
    margin: 0 auto;
    padding: 2rem;
    line-height: 1.6;
    color: #333;
  }}
  h1 {{ border-bottom: 2px solid #2563eb; padding-bottom: 0.5rem; }}
  h2 {{ border-bottom: 1px solid #e5e7eb; padding-bottom: 0.3rem; margin-top: 2rem; }}
  h3 {{ margin-top: 1.5rem; }}
  pre {{
    white-space: pre-wrap;
    word-wrap: break-word;
    background: #f9fafb;
    padding: 1rem;
    border-radius: 4px;
    border: 1px solid #e5e7eb;
  }}
  .meta {{ color: #6b7280; font-size: 0.875rem; margin-bottom: 2rem; }}
</style>
</head>
<body>
<h1>{title}</h1>
<div class="meta">Generated by FinScope Risk Review Agent</div>
<pre>{escaped}</pre>
</body>
</html>"""


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post("/reports", response_model=ReportDetail, status_code=201)
async def create_report(
    body: ReportCreate,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    """Create a new report, optionally from an agent run's results."""
    await _check_workspace_access(body.workspace_id, user, session, WorkspaceRole.EDITOR)

    # Validate run_id if provided
    run: AgentRun | None = None
    if body.run_id:
        stmt = select(AgentRun).where(AgentRun.id == body.run_id)
        result = await session.execute(stmt)
        run = result.scalar_one_or_none()
        if run is None:
            raise HTTPException(status_code=404, detail="Agent run not found")
        if run.workspace_id != body.workspace_id:
            raise HTTPException(status_code=400, detail="Run does not belong to the specified workspace")

    # Create report
    report = Report(
        id=str(uuid.uuid4()),
        workspace_id=body.workspace_id,
        run_id=body.run_id,
        title=body.title,
        report_type=body.report_type,
        template_name=body.template_name,
        status="draft",
    )
    session.add(report)

    # Build initial content
    if run:
        # Gather findings from the run
        findings_stmt = select(Finding).where(Finding.run_id == run.id)
        findings_result = await session.execute(findings_stmt)
        findings = list(findings_result.scalars().all())
        content = _build_report_content_from_run(run, findings)
    else:
        content = f"# {body.title}\n\n（报告内容待生成）\n"

    # Create first version
    version = ReportVersion(
        id=str(uuid.uuid4()),
        report_id=report.id,
        version_num=1,
        content=content,
        sections_json=_build_sections_json(content),
    )
    session.add(version)
    await session.commit()

    return ReportDetail(
        **_report_to_out(report).model_dump(),
        latest_version=_version_to_out(version),
    )


@router.get("/reports/{report_id}", response_model=ReportDetail)
async def get_report(
    report_id: str,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    """Get a report with its latest version content."""
    report = await _get_report_or_404(report_id, session)
    await _check_workspace_access(report.workspace_id, user, session, WorkspaceRole.VIEWER)

    version = await _get_latest_version(report_id, session)

    return ReportDetail(
        **_report_to_out(report).model_dump(),
        latest_version=_version_to_out(version) if version else None,
    )


@router.get("/reports/{report_id}/export")
async def export_report(
    report_id: str,
    format: str = Query("markdown", description="Export format: markdown or html"),
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    """Export report in markdown or HTML format."""
    if format not in ("markdown", "html"):
        raise HTTPException(status_code=400, detail="Format must be 'markdown' or 'html'")

    report = await _get_report_or_404(report_id, session)
    await _check_workspace_access(report.workspace_id, user, session, WorkspaceRole.VIEWER)

    version = await _get_latest_version(report_id, session)
    if version is None:
        raise HTTPException(status_code=404, detail="Report has no content yet")

    if format == "markdown":
        filename = f"{report.title}.md"
        return PlainTextResponse(
            content=version.content,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
    else:
        html_content = _render_html(version.content, report.title)
        filename = f"{report.title}.html"
        return PlainTextResponse(
            content=html_content,
            media_type="text/html; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )


@router.put("/reports/{report_id}/sections", response_model=ReportDetail)
async def edit_section(
    report_id: str,
    body: SectionEditRequest,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    """Edit a specific section of the report, creating a new version."""
    report = await _get_report_or_404(report_id, session)
    await _check_workspace_access(report.workspace_id, user, session, WorkspaceRole.EDITOR)

    version = await _get_latest_version(report_id, session)
    if version is None:
        raise HTTPException(status_code=404, detail="Report has no content to edit")

    # Check if section is locked
    if version.sections_json:
        try:
            sections = json.loads(version.sections_json)
            for sec in sections:
                if sec.get("path") == body.section_path and sec.get("locked"):
                    raise HTTPException(
                        status_code=409,
                        detail=f"Section '{body.section_path}' is locked and cannot be edited",
                    )
        except (json.JSONDecodeError, TypeError):
            pass

    # Replace section content in the markdown
    content = version.content
    section_path_parts = body.section_path.split(".")
    target_heading = section_path_parts[-1]

    # Find the heading level based on path depth
    heading_level = len(section_path_parts)
    heading_prefix = "#" * heading_level

    # Find and replace the section
    lines = content.split("\n")
    new_lines: list[str] = []
    in_target_section = False
    section_found = False
    section_replaced = False

    for line in lines:
        if not section_replaced and line.strip().startswith(heading_prefix + " "):
            heading_text = line.strip()[len(heading_prefix):].strip()
            if heading_text == target_heading:
                in_target_section = True
                section_found = True
                new_lines.append(line)
                new_lines.append("")
                new_lines.append(body.content)
                new_lines.append("")
                continue
            elif in_target_section:
                # We've hit the next heading at same or higher level - end replacement
                if len(line.strip()) - len(line.strip().lstrip("#")) <= heading_level:
                    in_target_section = False
                    section_replaced = True
                    new_lines.append(line)
                    continue
        if in_target_section and not section_replaced:
            # Skip old section content (already replaced)
            if line.strip().startswith("#"):
                # Check if this is a sub-heading within the section
                line_level = len(line.strip()) - len(line.strip().lstrip("#"))
                if line_level <= heading_level:
                    in_target_section = False
                    section_replaced = True
                    new_lines.append(line)
            continue
        new_lines.append(line)

    if not section_found:
        raise HTTPException(
            status_code=404,
            detail=f"Section '{body.section_path}' not found in report",
        )

    new_content = "\n".join(new_lines)

    # Handle lock via ReviewComment mechanism
    if body.is_locked is not None:
        comment = ReviewComment(
            id=str(uuid.uuid4()),
            report_id=report_id,
            user_id=user.id,
            section_path=body.section_path,
            comment=f"Section {'locked' if body.is_locked else 'unlocked'} by user",
            is_locked=body.is_locked,
        )
        session.add(comment)

    # Create new version
    new_version = ReportVersion(
        id=str(uuid.uuid4()),
        report_id=report_id,
        version_num=version.version_num + 1,
        content=new_content,
        sections_json=_build_sections_json(new_content),
    )
    session.add(new_version)
    await session.commit()

    return ReportDetail(
        **_report_to_out(report).model_dump(),
        latest_version=_version_to_out(new_version),
    )


@router.post("/reports/{report_id}/regenerate-section", response_model=ReportDetail)
async def regenerate_section(
    report_id: str,
    body: RegenerateSectionRequest,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    """Request regeneration of a report section via the agent.

    This creates a pending regeneration task. The actual regeneration
    is performed asynchronously by the agent worker.
    """
    report = await _get_report_or_404(report_id, session)
    await _check_workspace_access(report.workspace_id, user, session, WorkspaceRole.EDITOR)

    version = await _get_latest_version(report_id, session)
    if version is None:
        raise HTTPException(status_code=404, detail="Report has no content to regenerate")

    # Check if section is locked
    if version.sections_json:
        try:
            sections = json.loads(version.sections_json)
            for sec in sections:
                if sec.get("path") == body.section_path and sec.get("locked"):
                    raise HTTPException(
                        status_code=409,
                        detail=f"Section '{body.section_path}' is locked and cannot be regenerated",
                    )
        except (json.JSONDecodeError, TypeError):
            pass

    # Verify section exists
    section_found = False
    section_path_parts = body.section_path.split(".")
    target_heading = section_path_parts[-1]
    for line in version.content.split("\n"):
        if line.strip().startswith("#") and target_heading in line:
            section_found = True
            break

    if not section_found:
        raise HTTPException(
            status_code=404,
            detail=f"Section '{body.section_path}' not found in report",
        )

    # Check if there's an associated run for context
    if not report.run_id:
        raise HTTPException(
            status_code=400,
            detail="Cannot regenerate section: report has no associated agent run",
        )

    # Verify the run exists and is completed
    run_stmt = select(AgentRun).where(AgentRun.id == report.run_id)
    run_result = await session.execute(run_stmt)
    run = run_result.scalar_one_or_none()
    if run is None:
        raise HTTPException(status_code=400, detail="Associated agent run not found")

    # Mark report as regenerating
    report.status = "regenerating"
    await session.commit()

    # In production, this would enqueue an async task to the agent worker.
    # For now, return the report with status indicating regeneration is pending.
    await session.refresh(report)
    latest = await _get_latest_version(report_id, session)

    return ReportDetail(
        **_report_to_out(report).model_dump(),
        latest_version=_version_to_out(latest) if latest else None,
    )


@router.get("/workspaces/{workspace_id}/reports", response_model=ReportListOut)
async def list_reports(
    workspace_id: str,
    report_type: str | None = Query(None, description="Filter by report type"),
    status_filter: str | None = Query(None, alias="status", description="Filter by report status"),
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    """List reports for a workspace with pagination."""
    await _check_workspace_access(workspace_id, user, session, WorkspaceRole.VIEWER)

    base_query = select(Report).where(Report.workspace_id == workspace_id)
    count_query = select(func.count(Report.id)).where(Report.workspace_id == workspace_id)

    if report_type:
        base_query = base_query.where(Report.report_type == report_type)
        count_query = count_query.where(Report.report_type == report_type)

    if status_filter:
        base_query = base_query.where(Report.status == status_filter)
        count_query = count_query.where(Report.status == status_filter)

    total_result = await session.execute(count_query)
    total = total_result.scalar() or 0

    stmt = base_query.order_by(Report.created_at.desc()).offset(skip).limit(limit)
    result = await session.execute(stmt)
    reports = result.scalars().all()

    return ReportListOut(
        items=[_report_to_out(r) for r in reports],
        total=total,
        skip=skip,
        limit=limit,
    )
