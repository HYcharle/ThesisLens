"""Findings API router - list, detail, and review actions for risk findings."""

import json
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.api.deps import get_current_user, get_workspace_role
from app.database import get_session
from app.models.risk import Finding, FindingReview, FindingStatus, RiskLevel
from app.models.user import User, WorkspaceRole
from app.schemas.risk import (
    FindingDetail,
    FindingListOut,
    FindingOut,
    FindingReviewOut,
    ReviewActionRequest,
)

router = APIRouter(tags=["findings"])

# ---------------------------------------------------------------------------
# Status transition rules
# ---------------------------------------------------------------------------
# Valid transitions:
#   DETECTED -> NEEDS_REVIEW
#   NEEDS_REVIEW -> CONFIRMED | REJECTED
#   CONFIRMED -> RESOLVED
#   REJECTED -> (terminal, no further transitions except comment)
#   RESOLVED -> (terminal)
# ---------------------------------------------------------------------------

VALID_TRANSITIONS: dict[FindingStatus, set[FindingStatus]] = {
    FindingStatus.DETECTED: {FindingStatus.NEEDS_REVIEW},
    FindingStatus.NEEDS_REVIEW: {FindingStatus.CONFIRMED, FindingStatus.REJECTED},
    FindingStatus.CONFIRMED: {FindingStatus.RESOLVED},
    FindingStatus.REJECTED: set(),
    FindingStatus.RESOLVED: set(),
}

# Map review actions to resulting status
ACTION_TO_STATUS: dict[str, FindingStatus | None] = {
    "confirm": FindingStatus.CONFIRMED,
    "reject": FindingStatus.REJECTED,
    "resolve": FindingStatus.RESOLVED,
    "modify_level": None,  # No status change
    "comment": None,  # No status change
    "request_investigation": FindingStatus.NEEDS_REVIEW,
}

VALID_ACTIONS = set(ACTION_TO_STATUS.keys())
VALID_LEVELS = {level.value for level in RiskLevel}


def _parse_json_field(value: str | None) -> list | None:
    """Parse a JSON array stored as text."""
    if value is None:
        return None
    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return None


def _finding_to_out(finding: Finding) -> FindingOut:
    """Convert a Finding ORM object to its Pydantic schema."""
    return FindingOut(
        id=finding.id,
        run_id=finding.run_id,
        workspace_id=finding.workspace_id,
        template_item_id=finding.template_item_id,
        risk_code=finding.risk_code,
        risk_type=finding.risk_type,
        title=finding.title,
        level=finding.level.value if isinstance(finding.level, RiskLevel) else finding.level,
        description=finding.description,
        trigger_rule=finding.trigger_rule,
        supporting_evidence=_parse_json_field(finding.supporting_evidence),
        contradicting_evidence=_parse_json_field(finding.contradicting_evidence),
        document_ids=_parse_json_field(finding.document_ids),
        page_refs=_parse_json_field(finding.page_refs),
        confidence=finding.confidence,
        status=finding.status.value if isinstance(finding.status, FindingStatus) else finding.status,
        created_at=finding.created_at,
    )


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


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.get("/workspaces/{workspace_id}/findings", response_model=FindingListOut)
async def list_findings(
    workspace_id: str,
    status_filter: str | None = Query(None, alias="status", description="Filter by finding status"),
    level: str | None = Query(None, description="Filter by risk level: high, medium, low, info"),
    risk_type: str | None = Query(None, description="Filter by risk type category"),
    risk_code: str | None = Query(None, description="Filter by risk code (e.g. FIN-001)"),
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    """List findings for a workspace with optional filters and pagination."""
    await _check_workspace_access(workspace_id, user, session, WorkspaceRole.VIEWER)

    # Build query
    base_query = select(Finding).where(Finding.workspace_id == workspace_id)
    count_query = select(func.count(Finding.id)).where(Finding.workspace_id == workspace_id)

    if status_filter:
        try:
            status_enum = FindingStatus(status_filter)
            base_query = base_query.where(Finding.status == status_enum)
            count_query = count_query.where(Finding.status == status_enum)
        except ValueError:
            raise HTTPException(status_code=400, detail=f"Invalid status: {status_filter}")

    if level:
        try:
            level_enum = RiskLevel(level)
            base_query = base_query.where(Finding.level == level_enum)
            count_query = count_query.where(Finding.level == level_enum)
        except ValueError:
            raise HTTPException(status_code=400, detail=f"Invalid level: {level}")

    if risk_type:
        base_query = base_query.where(Finding.risk_type == risk_type)
        count_query = count_query.where(Finding.risk_type == risk_type)

    if risk_code:
        base_query = base_query.where(Finding.risk_code == risk_code)
        count_query = count_query.where(Finding.risk_code == risk_code)

    # Get total count
    total_result = await session.execute(count_query)
    total = total_result.scalar() or 0

    # Get paginated results
    stmt = base_query.order_by(Finding.created_at.desc()).offset(skip).limit(limit)
    result = await session.execute(stmt)
    findings = result.scalars().all()

    return FindingListOut(
        items=[_finding_to_out(f) for f in findings],
        total=total,
        skip=skip,
        limit=limit,
    )


@router.get("/findings/{finding_id}", response_model=FindingDetail)
async def get_finding_detail(
    finding_id: str,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    """Get a single finding with its reviews."""
    stmt = (
        select(Finding)
        .where(Finding.id == finding_id)
        .options(selectinload(Finding.reviews))
    )
    result = await session.execute(stmt)
    finding = result.scalar_one_or_none()

    if finding is None:
        raise HTTPException(status_code=404, detail="Finding not found")

    # Check workspace access
    await _check_workspace_access(finding.workspace_id, user, session, WorkspaceRole.VIEWER)

    finding_out = _finding_to_out(finding)
    reviews = [
        FindingReviewOut(
            id=r.id,
            finding_id=r.finding_id,
            user_id=r.user_id,
            action=r.action,
            comment=r.comment,
            new_level=r.new_level,
            created_at=r.created_at,
        )
        for r in finding.reviews
    ]

    return FindingDetail(**finding_out.model_dump(), reviews=reviews)


@router.post("/findings/{finding_id}/review", response_model=FindingDetail)
async def review_finding(
    finding_id: str,
    body: ReviewActionRequest,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    """Perform a review action on a finding.

    Actions: confirm, reject, modify_level, comment, resolve, request_investigation.
    Requires editor+ role in the finding's workspace.
    Enforces the finding status state machine.
    """
    # Validate action
    if body.action not in VALID_ACTIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid action: {body.action}. Must be one of: {sorted(VALID_ACTIONS)}",
        )

    # Validate new_level for modify_level action
    if body.action == "modify_level":
        if not body.new_level:
            raise HTTPException(status_code=400, detail="new_level is required for modify_level action")
        if body.new_level not in VALID_LEVELS:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid level: {body.new_level}. Must be one of: {sorted(VALID_LEVELS)}",
            )

    # Load finding
    stmt = (
        select(Finding)
        .where(Finding.id == finding_id)
        .options(selectinload(Finding.reviews))
    )
    result = await session.execute(stmt)
    finding = result.scalar_one_or_none()

    if finding is None:
        raise HTTPException(status_code=404, detail="Finding not found")

    # Check workspace editor+ permission
    await _check_workspace_access(finding.workspace_id, user, session, WorkspaceRole.EDITOR)

    # Determine target status
    current_status = finding.status if isinstance(finding.status, FindingStatus) else FindingStatus(finding.status)
    target_status = ACTION_TO_STATUS[body.action]

    # Enforce state machine for actions that change status
    if target_status is not None:
        allowed = VALID_TRANSITIONS.get(current_status, set())
        if target_status not in allowed:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Invalid status transition: cannot move from '{current_status.value}' "
                    f"to '{target_status.value}' via action '{body.action}'. "
                    f"Allowed transitions from '{current_status.value}': "
                    f"{[s.value for s in allowed] if allowed else 'none (terminal state)'}"
                ),
            )
        finding.status = target_status

    # Apply level modification
    if body.action == "modify_level" and body.new_level:
        finding.level = RiskLevel(body.new_level)

    # Create review record
    review = FindingReview(
        id=str(uuid.uuid4()),
        finding_id=finding.id,
        user_id=user.id,
        action=body.action,
        comment=body.comment,
        new_level=body.new_level,
    )
    session.add(review)
    await session.commit()

    # Reload with reviews
    await session.refresh(finding)
    stmt = (
        select(Finding)
        .where(Finding.id == finding_id)
        .options(selectinload(Finding.reviews))
    )
    result = await session.execute(stmt)
    finding = result.scalar_one()

    finding_out = _finding_to_out(finding)
    reviews = [
        FindingReviewOut(
            id=r.id,
            finding_id=r.finding_id,
            user_id=r.user_id,
            action=r.action,
            comment=r.comment,
            new_level=r.new_level,
            created_at=r.created_at,
        )
        for r in finding.reviews
    ]

    return FindingDetail(**finding_out.model_dump(), reviews=reviews)
