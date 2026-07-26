"""Agent Runs API router – create, monitor, control, and stream agent runs."""

import asyncio
import json

from fastapi import APIRouter, Depends, HTTPException, Request, status
from jose import JWTError
from jose import jwt as jose_jwt
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.responses import StreamingResponse

from app.api.deps import get_current_user, get_workspace_role
from app.api.sse import create_sse_response
from app.config import settings
from app.database import get_session
from app.models.agent import AgentRun, Conversation, RunStatus, ToolCall
from app.models.evidence import Citation, Claim
from app.models.user import User, WorkspaceRole
from app.schemas.run import (
    CitationResponse,
    RunCreate,
    RunMetrics,
    RunResponse,
    ToolCallResponse,
)
from app.services import run_service

router = APIRouter()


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


async def _get_run_with_access(
    run_id: str,
    user: User,
    session: AsyncSession,
    min_role: WorkspaceRole = WorkspaceRole.VIEWER,
) -> AgentRun:
    """Load a run and verify workspace access."""
    stmt = select(AgentRun).where(AgentRun.id == run_id)
    result = await session.execute(stmt)
    run = result.scalar_one_or_none()
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found")
    await _check_workspace_access(run.workspace_id, user, session, min_role)
    return run


async def _check_conversation_access(
    conversation_id: str | None,
    workspace_id: str,
    user: User,
    session: AsyncSession,
) -> None:
    """Ensure a supplied conversation belongs to this user and workspace."""
    if not conversation_id:
        return
    conversation = (
        await session.execute(
            select(Conversation).where(Conversation.id == conversation_id)
        )
    ).scalar_one_or_none()
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    if conversation.workspace_id != workspace_id or conversation.user_id != user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Conversation does not belong to this user and workspace",
        )


def _run_to_response(run: AgentRun) -> RunResponse:
    """Convert an AgentRun ORM object to its response schema."""
    task_type = run.task_type.value if hasattr(run.task_type, "value") else str(run.task_type)
    run_status = run.status.value if hasattr(run.status, "value") else str(run.status)
    return RunResponse(
        id=run.id,
        workspace_id=run.workspace_id,
        conversation_id=run.conversation_id,
        user_id=run.user_id,
        task_type=task_type,
        user_query=run.user_query,
        status=run_status,
        plan=run.plan,
        current_step=run.current_step,
        step_count=run.step_count,
        max_steps=run.max_steps,
        answer=run.answer,
        error=run.error,
        needs_approval=run.needs_approval,
        started_at=run.started_at,
        completed_at=run.completed_at,
        created_at=run.created_at,
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post("", response_model=RunResponse, status_code=status.HTTP_202_ACCEPTED)
async def create_run(
    body: RunCreate,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    """
    Create and start an agent run. Returns immediately with run_id (202 Accepted).
    The agent executes in the background; use GET /runs/{id}/events for SSE streaming.
    """
    await _check_workspace_access(body.workspace_id, user, session, WorkspaceRole.VIEWER)
    await _check_conversation_access(body.conversation_id, body.workspace_id, user, session)

    run = await run_service.create_and_start_run(
        workspace_id=body.workspace_id,
        user_id=user.id,
        query=body.query,
        task_type=body.task_type,
        conversation_id=body.conversation_id,
        template_id=body.template_id,
        display_query=body.display_query,
    )

    return _run_to_response(run)


@router.post("/chat/stream")
async def chat_stream(
    body: RunCreate,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    """
    Smart-sweep style: create run + stream events in one POST request.
    Frontend uses fetch + ReadableStream (supports Authorization header).
    Events: thinking / answer / done / error
    """
    await _check_workspace_access(body.workspace_id, user, session, WorkspaceRole.VIEWER)
    await _check_conversation_access(body.conversation_id, body.workspace_id, user, session)

    # Create the run record first (without starting the background task yet)
    # We need the run_id to subscribe before events start flowing
    run = await run_service.create_and_start_run(
        workspace_id=body.workspace_id,
        user_id=user.id,
        query=body.query,
        task_type=body.task_type,
        conversation_id=body.conversation_id,
        template_id=body.template_id,
        display_query=body.display_query,
    )
    run_id = run.id

    # Subscribe AFTER create_and_start_run (the task is already running via asyncio.create_task)
    # But events are buffered in the queue, so we won't miss them as long as we subscribe
    # before the queue fills up. The queue has maxsize=256 which is plenty.
    queue = run_service.subscribe(run_id)

    async def event_generator():
        try:
            # Send session info first
            yield f"data: {json.dumps({'type': 'session', 'run_id': run_id}, ensure_ascii=False)}\n\n"

            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=90)
                except asyncio.TimeoutError:
                    yield f"data: {json.dumps({'type': 'error', 'message': 'timeout'})}\n\n"
                    break

                if item is run_service._STREAM_END:
                    break

                event_type, data, _seq = item
                # Map internal events to simple frontend events
                if event_type in (
                    "step.started",
                    "step.completed",
                    "tool.started",
                    "tool.completed",
                    "plan.created",
                    "run.started",
                ):
                    payload = {"type": "thinking", "event": event_type, "data": data}
                    yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                elif event_type == "answer.delta":
                    payload = {"type": "answer", "content": data.get("delta", "")}
                    yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                elif event_type == "approval.required":
                    payload = {"type": "approval", "data": data}
                    yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                    break
                elif event_type == "run.completed":
                    yield f"data: {json.dumps({'type': 'done'}, ensure_ascii=False)}\n\n"
                    break
                elif event_type == "run.failed":
                    payload = {"type": "error", "message": data.get("error", "failed")}
                    yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                    break
        finally:
            run_service.unsubscribe(run_id, queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


@router.get("/{run_id}", response_model=RunResponse)
async def get_run(
    run_id: str,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    """Get run status, answer, and metadata."""
    run = await _get_run_with_access(run_id, user, session)
    return _run_to_response(run)


@router.get("/{run_id}/events")
async def stream_run_events(
    run_id: str,
    request: Request,
    token: str | None = None,
    session: AsyncSession = Depends(get_session),
):
    """
    SSE endpoint for real-time run events.

    Supports auth via Authorization header OR ?token= query param (for EventSource).
    Supports Last-Event-ID header for reconnection.
    """
    # Auth: try query param token first (EventSource can't send headers)
    user = None
    if token:
        try:
            payload = jose_jwt.decode(token, settings.jwt_secret_key, algorithms=[settings.jwt_algorithm])
            user_id = payload.get("sub")
            if user_id:
                result = await session.execute(select(User).where(User.id == user_id))
                user = result.scalar_one_or_none()
        except JWTError:
            pass
    if not user:
        # Fallback to header-based auth
        auth_header = request.headers.get("authorization", "")
        if auth_header.startswith("Bearer "):
            try:
                payload = jose_jwt.decode(auth_header[7:], settings.jwt_secret_key, algorithms=[settings.jwt_algorithm])
                user_id = payload.get("sub")
                if user_id:
                    result = await session.execute(select(User).where(User.id == user_id))
                    user = result.scalar_one_or_none()
            except JWTError:
                pass
    if not user:
        raise HTTPException(status_code=401, detail="Unauthorized")

    await _get_run_with_access(run_id, user, session)

    # Parse Last-Event-ID for reconnection support
    last_event_id: int | None = None
    last_event_header = request.headers.get("Last-Event-ID")
    if last_event_header:
        try:
            last_event_id = int(last_event_header)
        except (ValueError, TypeError):
            pass

    return create_sse_response(run_id, last_event_id, request)


@router.get("/{run_id}/events/list")
async def list_run_events(
    run_id: str,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    """Get all events for a run as JSON array (for polling)."""
    from app.models.agent import RunEvent

    await _get_run_with_access(run_id, user, session)
    stmt = (
        select(RunEvent)
        .where(RunEvent.run_id == run_id)
        .order_by(RunEvent.event_seq.asc())
    )
    result = await session.execute(stmt)
    events = result.scalars().all()
    return [
        {"event_seq": e.event_seq, "event_type": e.event_type, "data": e.data}
        for e in events
    ]


@router.post("/{run_id}/cancel", status_code=status.HTTP_200_OK)
async def cancel_run(
    run_id: str,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    """Cancel a running or paused agent."""
    run = await _get_run_with_access(run_id, user, session, WorkspaceRole.EDITOR)

    run_status = run.status if isinstance(run.status, RunStatus) else RunStatus(run.status)
    if run_status in (RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Cannot cancel run in '{run_status.value}' state",
        )

    success = await run_service.cancel_run(run_id)
    if not success:
        raise HTTPException(status_code=500, detail="Failed to cancel run")

    return {"detail": "Run cancellation initiated", "run_id": run_id}


@router.post("/{run_id}/resume", status_code=status.HTTP_200_OK)
async def resume_run(
    run_id: str,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    """Resume a paused agent (after checkpoint)."""
    run = await _get_run_with_access(run_id, user, session, WorkspaceRole.EDITOR)

    run_status = run.status if isinstance(run.status, RunStatus) else RunStatus(run.status)
    if run_status != RunStatus.PAUSED:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Cannot resume run in '{run_status.value}' state; must be 'paused'",
        )

    success = await run_service.resume_run(run_id)
    if not success:
        raise HTTPException(status_code=500, detail="Failed to resume run (no active harness)")

    return {"detail": "Run resumed", "run_id": run_id}


@router.post("/{run_id}/approve", status_code=status.HTTP_200_OK)
async def approve_run(
    run_id: str,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    """Approve a human-review checkpoint and complete the run."""
    run = await _get_run_with_access(run_id, user, session, WorkspaceRole.EDITOR)

    run_status = run.status if isinstance(run.status, RunStatus) else RunStatus(run.status)
    if run_status != RunStatus.PAUSED or not run.needs_approval:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Run is not awaiting approval",
        )

    success = await run_service.approve_run(run_id)
    if not success:
        raise HTTPException(status_code=500, detail="Failed to approve run (no active harness)")

    return {"detail": "Run approved", "run_id": run_id}


@router.get("/{run_id}/citations", response_model=list[CitationResponse])
async def get_run_citations(
    run_id: str,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    """Get all citations for this run (via claims linked to the run)."""
    await _get_run_with_access(run_id, user, session)

    # Citations are linked to claims, which are linked to runs
    stmt = (
        select(Citation, Claim.text.label("claim_text"))
        .join(Claim, Citation.claim_id == Claim.id)
        .where(Claim.run_id == run_id)
        .order_by(Citation.created_at.asc())
    )
    result = await session.execute(stmt)
    rows = result.all()

    return [
        CitationResponse(
            id=citation.id,
            claim_id=citation.claim_id,
            evidence_id=citation.evidence_id,
            document_id=citation.document_id,
            page_index=citation.page_index,
            quote=citation.quote,
            status=citation.status,
            claim_text=claim_text,
            created_at=citation.created_at,
        )
        for citation, claim_text in rows
    ]


@router.get("/{run_id}/tool-calls", response_model=list[ToolCallResponse])
async def get_run_tool_calls(
    run_id: str,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    """Get all tool calls with timing for this run."""
    await _get_run_with_access(run_id, user, session)

    stmt = (
        select(ToolCall)
        .where(ToolCall.run_id == run_id)
        .order_by(ToolCall.created_at.asc())
    )
    result = await session.execute(stmt)
    tool_calls = result.scalars().all()

    responses = []
    for tc in tool_calls:
        # Parse JSON fields
        arguments = None
        if tc.arguments:
            try:
                arguments = json.loads(tc.arguments)
            except (json.JSONDecodeError, TypeError):
                arguments = {"raw": tc.arguments}

        result_data = None
        if tc.result:
            try:
                result_data = json.loads(tc.result)
            except (json.JSONDecodeError, TypeError):
                result_data = {"raw": tc.result}

        responses.append(
            ToolCallResponse(
                id=tc.id,
                run_id=tc.run_id,
                tool_name=tc.tool_name,
                arguments=arguments,
                result=result_data,
                status=tc.status,
                error=tc.error,
                duration_ms=tc.duration_ms,
                input_tokens=tc.input_tokens,
                output_tokens=tc.output_tokens,
                created_at=tc.created_at,
            )
        )

    return responses


@router.get("/{run_id}/metrics", response_model=RunMetrics)
async def get_run_metrics(
    run_id: str,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    """Get token usage, cost, timing, and step count for a run."""
    run = await _get_run_with_access(run_id, user, session)

    # Calculate duration
    duration_ms = None
    if run.started_at and run.completed_at:
        delta = run.completed_at - run.started_at
        duration_ms = int(delta.total_seconds() * 1000)

    run_status = run.status.value if hasattr(run.status, "value") else str(run.status)

    return RunMetrics(
        run_id=run.id,
        status=run_status,
        input_tokens=run.input_tokens,
        output_tokens=run.output_tokens,
        total_tokens=run.total_tokens,
        cost=run.cost,
        step_count=run.step_count,
        started_at=run.started_at,
        first_token_at=run.first_token_at,
        completed_at=run.completed_at,
        duration_ms=duration_ms,
    )
