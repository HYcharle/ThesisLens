"""SSE (Server-Sent Events) streaming for agent run events.

Supports:
- Real-time event streaming via StreamingResponse
- Last-Event-ID header for reconnection (resume from a given seq)
- Periodic heartbeat (every 15s) to keep connection alive
- Automatic stream close when run reaches terminal state
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import AsyncGenerator

from fastapi import Request
from sqlalchemy import select
from starlette.responses import StreamingResponse

from app.database import async_session_factory
from app.models.agent import AgentRun, RunEvent, RunStatus
from app.services import run_service

logger = logging.getLogger(__name__)

# Terminal states that signal stream closure
TERMINAL_STATES = {RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED}

# Heartbeat interval in seconds
HEARTBEAT_INTERVAL = 15.0


async def sse_event_generator(
    run_id: str,
    last_event_id: int | None = None,
    request: Request | None = None,
) -> AsyncGenerator[str, None]:
    """
    Generate SSE-formatted events for a run.

    If last_event_id is provided, first replays persisted events after that seq,
    then switches to live streaming from the in-memory queue.
    """
    # Phase 1: Replay missed events from DB (for reconnection)
    if last_event_id is not None:
        async for event_str in _replay_events(run_id, last_event_id):
            yield event_str

    # Check if run is already in terminal state before subscribing
    if await _is_terminal(run_id):
        return

    # Phase 2: Subscribe to live events
    queue = run_service.subscribe(run_id)
    try:
        while True:
            # Check if client disconnected
            if request and await request.is_disconnected():
                break

            try:
                # Wait for next event with timeout for heartbeat
                payload = await asyncio.wait_for(queue.get(), timeout=HEARTBEAT_INTERVAL)
            except asyncio.TimeoutError:
                # Send heartbeat comment to keep connection alive
                yield ": heartbeat\n\n"
                # Re-check terminal state during idle periods
                if await _is_terminal(run_id):
                    break
                continue

            # Check for stream-end sentinel
            if payload is run_service.get_stream_end_sentinel():
                break

            # Format as SSE
            event_type = payload.get("event", "message")
            data = payload.get("data", {})
            seq = payload.get("id", 0)

            yield _format_sse(event_type, data, seq)

    finally:
        run_service.unsubscribe(run_id, queue)


async def _replay_events(run_id: str, after_seq: int) -> AsyncGenerator[str, None]:
    """Replay persisted events with event_seq > after_seq."""
    async with async_session_factory() as session:
        stmt = (
            select(RunEvent)
            .where(RunEvent.run_id == run_id, RunEvent.event_seq > after_seq)
            .order_by(RunEvent.event_seq.asc())
        )
        result = await session.execute(stmt)
        events = result.scalars().all()

        for event in events:
            data = {}
            if event.data:
                try:
                    data = json.loads(event.data)
                except (json.JSONDecodeError, TypeError):
                    data = {"raw": event.data}
            yield _format_sse(event.event_type, data, event.event_seq)


async def _is_terminal(run_id: str) -> bool:
    """Check if a run has reached a terminal state."""
    async with async_session_factory() as session:
        stmt = select(AgentRun.status).where(AgentRun.id == run_id)
        result = await session.execute(stmt)
        status = result.scalar_one_or_none()
        if status is None:
            return True  # Run not found, treat as terminal
        if isinstance(status, str):
            status = RunStatus(status)
        return status in TERMINAL_STATES


def _format_sse(event_type: str, data: dict, seq: int) -> str:
    """Format a single SSE message."""
    json_data = json.dumps(data, default=str, ensure_ascii=False)
    return f"event: {event_type}\ndata: {json_data}\nid: {seq}\n\n"


def create_sse_response(
    run_id: str,
    last_event_id: int | None = None,
    request: Request | None = None,
) -> StreamingResponse:
    """Create a StreamingResponse for SSE."""
    return StreamingResponse(
        sse_event_generator(run_id, last_event_id, request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # Disable nginx buffering
        },
    )
