"""Run orchestration service – manages agent run lifecycle and SSE event bus."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import or_, select

from app.agent.harness import AgentHarness
from app.database import async_session_factory
from app.gateway import create_gateway
from app.models.agent import AgentRun, Conversation, Message, RunEvent, RunStatus, TaskType
from app.tools import create_default_registry

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# In-memory SSE pub/sub: run_id -> list of asyncio.Queue subscribers
# ---------------------------------------------------------------------------

_subscribers: dict[str, list[asyncio.Queue]] = {}

# Per-run event buffer for late subscribers (chat/stream race condition fix)
_event_buffers: dict[str, list] = {}

# Track active harness instances for cancel/resume/approve
_active_harnesses: dict[str, AgentHarness] = {}
_active_tasks: dict[str, asyncio.Task] = {}

# Sentinel to signal stream end
_STREAM_END = object()


def subscribe(run_id: str) -> asyncio.Queue:
    """Create a new subscriber queue for a run's events. Replays buffered events."""
    queue: asyncio.Queue = asyncio.Queue(maxsize=512)
    if run_id not in _subscribers:
        _subscribers[run_id] = []
    _subscribers[run_id].append(queue)
    # Replay any buffered events (fixes race: task emits before subscriber connects)
    for item in _event_buffers.get(run_id, []):
        try:
            queue.put_nowait(item)
        except asyncio.QueueFull:
            break
    return queue


def unsubscribe(run_id: str, queue: asyncio.Queue) -> None:
    """Remove a subscriber queue."""
    queues = _subscribers.get(run_id, [])
    if queue in queues:
        queues.remove(queue)
    if not queues:
        _subscribers.pop(run_id, None)
        # Clean up buffer after all subscribers gone
        _event_buffers.pop(run_id, None)


def _publish(run_id: str, event_type: str, data: dict[str, Any], seq: int) -> None:
    """Publish an event to all subscribers of a run. Also buffers for late subscribers."""
    payload = (event_type, data, seq)
    # Buffer the event
    if run_id not in _event_buffers:
        _event_buffers[run_id] = []
    _event_buffers[run_id].append(payload)
    # Publish to existing subscribers
    queues = _subscribers.get(run_id, [])
    for q in queues:
        try:
            q.put_nowait(payload)
        except asyncio.QueueFull:
            logger.warning("SSE queue full for run %s, dropping event seq=%d", run_id, seq)


def _publish_end(run_id: str) -> None:
    """Signal all subscribers that the stream has ended."""
    # Buffer the end sentinel too
    if run_id not in _event_buffers:
        _event_buffers[run_id] = []
    _event_buffers[run_id].append(_STREAM_END)
    queues = _subscribers.get(run_id, [])
    for q in queues:
        try:
            q.put_nowait(_STREAM_END)
        except asyncio.QueueFull:
            pass


def get_stream_end_sentinel() -> object:
    """Return the sentinel object used to signal stream termination."""
    return _STREAM_END


# ---------------------------------------------------------------------------
# Run lifecycle
# ---------------------------------------------------------------------------


async def create_and_start_run(
    workspace_id: str,
    user_id: str,
    query: str,
    task_type: str = "research",
    conversation_id: str | None = None,
    template_id: str | None = None,
    display_query: str | None = None,
) -> AgentRun:
    """
    Create an AgentRun DB record, persist the user message, and launch the
    agent harness as a background asyncio task.

    Returns the AgentRun record immediately (status=pending).
    """
    run_id = str(uuid.uuid4())

    async with async_session_factory() as session:
        # Create the run record
        run = AgentRun(
            id=run_id,
            workspace_id=workspace_id,
            conversation_id=conversation_id,
            user_id=user_id,
            task_type=TaskType(task_type),
            user_query=query,
            status=RunStatus.PENDING,
        )
        session.add(run)

        # Persist user message in the conversation
        if conversation_id:
            visible_query = (display_query or query).strip()
            msg = Message(
                id=str(uuid.uuid4()),
                conversation_id=conversation_id,
                role="user",
                content=visible_query,
                run_id=run_id,
            )
            session.add(msg)
            conversation = (
                await session.execute(
                    select(Conversation).where(Conversation.id == conversation_id)
                )
            ).scalar_one_or_none()
            if conversation and not conversation.title:
                conversation.title = visible_query[:80]

        await session.commit()
        await session.refresh(run)

    # Launch the harness in the background
    task = asyncio.create_task(
        _execute_run(run_id, workspace_id, query, task_type, conversation_id, template_id)
    )
    _active_tasks[run_id] = task

    return run


async def _tavily_search(query: str) -> list[dict]:
    """Search the web via Tavily API."""
    import os

    import httpx

    from app.config import settings
    api_key = settings.tavily_api_key or os.environ.get("TAVILY_API_KEY", "")
    if not api_key:
        return []
    try:
        async with httpx.AsyncClient(verify=False, timeout=15) as client:
            r = await client.post("https://api.tavily.com/search", json={
                "api_key": api_key, "query": query, "max_results": 5, "search_depth": "basic"
            })
            if r.status_code == 200:
                return r.json().get("results", [])
    except Exception:
        pass
    return []


async def _execute_run(
    run_id: str,
    workspace_id: str,
    query: str,
    task_type: str,
    conversation_id: str | None,
    template_id: str | None = None,
) -> None:
    """Execute chat/web requests directly and financial research via AgentHarness."""
    from app.config import settings
    from app.models.document import Document
    from app.retrieval.workspace import WorkspaceRetrievalEngine
    from app.services.llm_service import classify_intent, llm_chat_stream

    event_seq = 0
    history: list[dict] = []

    async def emit(event_type: str, data: dict[str, Any]) -> None:
        nonlocal event_seq
        event_seq += 1
        safe_data = _sanitize_event_data(event_type, data)
        async with async_session_factory() as event_session:
            event_session.add(
                RunEvent(
                    id=str(uuid.uuid4()),
                    run_id=run_id,
                    event_seq=event_seq,
                    event_type=event_type,
                    data=json.dumps(safe_data, ensure_ascii=False, default=str),
                )
            )
            await event_session.commit()
        _publish(run_id, event_type, safe_data, event_seq)

    async def harness_event(payload: dict[str, Any]) -> None:
        await emit(payload.get("event", "agent.event"), payload.get("data", {}))

    async def stream_simple(messages: list[dict], system_prompt: str, step_count: int) -> None:
        full_answer = ""
        metadata: dict[str, Any] = {}
        async for chunk in llm_chat_stream(
            messages=messages,
            system_prompt=system_prompt,
            max_tokens=2400,
        ):
            if isinstance(chunk, dict):
                metadata = chunk
            else:
                full_answer += chunk
                await emit("answer.delta", {"run_id": run_id, "delta": chunk})

        async with async_session_factory() as finish_session:
            result = await finish_session.execute(select(AgentRun).where(AgentRun.id == run_id))
            run = result.scalar_one_or_none()
            if run:
                run.status = RunStatus.COMPLETED
                run.answer = full_answer
                run.step_count = step_count
                run.current_step = "COMPLETE"
                run.input_tokens = max(1, sum(len(m.get("content", "")) for m in messages) // 4)
                run.output_tokens = metadata.get("tokens", max(1, len(full_answer) // 2))
                run.total_tokens = run.input_tokens + run.output_tokens
                run.completed_at = datetime.now(timezone.utc)
                run.first_token_at = run.first_token_at or datetime.now(timezone.utc)
                if conversation_id:
                    finish_session.add(
                        Message(
                            id=str(uuid.uuid4()),
                            conversation_id=conversation_id,
                            role="assistant",
                            content=full_answer,
                            run_id=run_id,
                        )
                    )
                await finish_session.commit()
        await emit("run.completed", {"run_id": run_id, "status": "completed", "answer": full_answer})

    try:
        async with async_session_factory() as session:
            result = await session.execute(select(AgentRun).where(AgentRun.id == run_id))
            run = result.scalar_one_or_none()
            if run:
                run.status = RunStatus.RUNNING
                run.started_at = datetime.now(timezone.utc)
                await session.commit()

            if conversation_id:
                history_result = await session.execute(
                    select(Message)
                    .where(
                        Message.conversation_id == conversation_id,
                        or_(Message.run_id.is_(None), Message.run_id != run_id),
                    )
                    .order_by(Message.created_at.desc(), Message.id.desc())
                    .limit(30)
                )
                history = [
                    {"role": message.role, "content": message.content}
                    for message in reversed(history_result.scalars().all())
                ]

            has_docs = (
                await session.execute(
                    select(Document.id).where(Document.workspace_id == workspace_id).limit(1)
                )
            ).scalar_one_or_none() is not None

        intent = (
            "domain"
            if task_type == "risk_review"
            else await classify_intent(query, has_documents=has_docs, history=history)
        )

        if intent == "chat":
            await emit("run.started", {"run_id": run_id, "query": query, "task_type": task_type})
            await emit("step.started", {"run_id": run_id, "step": "CONTEXT", "step_count": 1})
            await emit("step.completed", {"run_id": run_id, "step": "CONTEXT", "step_count": 1})
            await stream_simple(
                history[-12:] + [{"role": "user", "content": query}],
                "你是 FinScope 金融研究助手。延续当前会话上下文，简洁、专业地回答。不要编造文档事实。",
                2,
            )
            return

        if intent == "web":
            await emit("run.started", {"run_id": run_id, "query": query, "task_type": task_type})
            await emit("plan.created", {"run_id": run_id, "plan": ["理解实时问题", "检索公开信息", "核对来源并回答"]})
            await emit("tool.started", {"run_id": run_id, "tool": "tavily_web_search"})
            web_results = await _tavily_search(query)
            await emit(
                "tool.completed",
                {"run_id": run_id, "tool": "tavily_web_search", "result_count": len(web_results)},
            )
            web_text = "\n".join(
                f"【{idx}】{item.get('title', '')}\n{item.get('url', '')}\n{item.get('content', '')[:700]}"
                for idx, item in enumerate(web_results[:6], 1)
            )
            await stream_simple(
                history[-8:]
                + [
                    {
                        "role": "user",
                        "content": f"问题：{query}\n\n联网检索结果：\n{web_text or '未检索到结果'}",
                    }
                ],
                "你是金融研究助手。仅基于给出的联网结果回答，标注来源链接，并说明信息日期与不确定性。",
                4,
            )
            return

        async with async_session_factory() as agent_session:
            retrieval_engine = await WorkspaceRetrievalEngine.build(agent_session, workspace_id)
            gateway = create_gateway()
            fallback_gateway = None
            if settings.model_fallback_api_key:
                fallback_gateway = create_gateway("openai")
            harness = AgentHarness(
                gateway=gateway,
                fallback_gateway=fallback_gateway,
                tool_registry=create_default_registry(),
                db_session=agent_session,
                retrieval_engine=retrieval_engine,
                event_callback=harness_event,
                max_steps=settings.agent_max_steps,
                token_budget=settings.agent_token_budget,
                tool_timeout=settings.agent_tool_timeout,
                model_timeout=settings.agent_model_timeout,
            )
            _active_harnesses[run_id] = harness
            state = await harness.run(
                workspace_id=workspace_id,
                user_query=query,
                task_type=task_type,
                conversation_id=conversation_id,
                run_id=run_id,
                conversation_history=history,
                template_id=template_id,
            )
            await _finalize_run(run_id, state)
            await _persist_agent_artifacts(run_id, workspace_id, state)

    except asyncio.CancelledError:
        async with async_session_factory() as cancel_session:
            result = await cancel_session.execute(select(AgentRun).where(AgentRun.id == run_id))
            run = result.scalar_one_or_none()
            if run and run.status not in (RunStatus.COMPLETED, RunStatus.FAILED):
                run.status = RunStatus.CANCELLED
                run.error = "Cancelled by user."
                run.completed_at = datetime.now(timezone.utc)
                await cancel_session.commit()
        await emit("run.failed", {"run_id": run_id, "status": "cancelled", "error": "Cancelled by user."})
    except Exception as exc:
        logger.exception("Agent run %s failed", run_id)
        async with async_session_factory() as fail_session:
            result = await fail_session.execute(select(AgentRun).where(AgentRun.id == run_id))
            run = result.scalar_one_or_none()
            if run:
                run.status = RunStatus.FAILED
                run.error = f"{type(exc).__name__}: {exc}"
                run.completed_at = datetime.now(timezone.utc)
                await fail_session.commit()
        await emit("run.failed", {"run_id": run_id, "error": str(exc)})
    finally:
        _active_tasks.pop(run_id, None)
        harness = _active_harnesses.get(run_id)
        checkpoint = harness.load_checkpoint(run_id) if harness else None
        if checkpoint is None or checkpoint.status != "paused":
            _active_harnesses.pop(run_id, None)
        _publish_end(run_id)


async def _finalize_run(run_id: str, state: Any) -> None:
    """Persist the final agent state to the database."""
    async with async_session_factory() as session:
        stmt = select(AgentRun).where(AgentRun.id == run_id)
        result = await session.execute(stmt)
        run = result.scalar_one_or_none()
        if run is None:
            return

        status_map = {
            "completed": RunStatus.COMPLETED,
            "failed": RunStatus.FAILED,
            "cancelled": RunStatus.CANCELLED,
            "paused": RunStatus.PAUSED,
        }
        run.status = status_map.get(getattr(state, "status", "failed"), RunStatus.FAILED)
        run.answer = getattr(state, "answer", None)
        run.error = getattr(state, "error", None)
        run.input_tokens = getattr(state, "input_tokens", 0)
        run.output_tokens = getattr(state, "output_tokens", 0)
        run.total_tokens = run.input_tokens + run.output_tokens
        run.cost = getattr(state, "cost", 0.0)
        run.step_count = getattr(state, "step_count", 0)
        run.current_step = getattr(state, "current_step", None)
        run.needs_approval = getattr(state, "needs_approval", False)
        if run.status in (RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED):
            run.completed_at = datetime.now(timezone.utc)

        if getattr(state, "first_token_at", None):
            run.first_token_at = datetime.fromtimestamp(state.first_token_at, tz=timezone.utc)

        # Persist plan if available
        plan = getattr(state, "plan", None)
        if plan:
            run.plan = json.dumps(plan, default=str) if not isinstance(plan, str) else plan

        # Save assistant message to conversation
        if run.conversation_id and run.answer:
            msg = Message(
                id=str(uuid.uuid4()),
                conversation_id=run.conversation_id,
                role="assistant",
                content=run.answer,
                run_id=run_id,
            )
            session.add(msg)

        await session.commit()


async def _persist_agent_artifacts(run_id: str, workspace_id: str, state: Any) -> None:
    """Persist structured evidence, claims, citations, calculations and risks."""
    from app.models.evidence import Calculation, Citation, Claim, Evidence
    from app.models.risk import Finding, FindingStatus, RiskLevel

    async with async_session_factory() as session:
        existing = (
            await session.execute(select(Evidence.id).where(Evidence.run_id == run_id).limit(1))
        ).scalar_one_or_none()
        if existing:
            return

        persisted_evidence: list[Evidence] = []
        persisted_keys: set[tuple[str, str | None, int | None]] = set()
        for item in getattr(state, "evidence", []):
            document_id = item.get("document_id")
            text = item.get("text") or item.get("content")
            if not document_id or not isinstance(text, str) or not text.strip():
                continue
            evidence_key = (str(document_id), item.get("chunk_id"), item.get("page"))
            if evidence_key in persisted_keys:
                continue
            persisted_keys.add(evidence_key)
            evidence = Evidence(
                id=str(uuid.uuid4()),
                run_id=run_id,
                document_id=document_id,
                chunk_id=item.get("chunk_id"),
                text=text[:12000],
                page_index=item.get("page"),
                section_path=(
                    "/".join(item.get("section_path", []))
                    if isinstance(item.get("section_path"), list)
                    else item.get("section_path")
                ),
                score=item.get("score"),
                retrieval_method=item.get("retrieval_method") or item.get("source"),
            )
            session.add(evidence)
            persisted_evidence.append(evidence)

        claims: list[Claim] = []
        for item in getattr(state, "findings", []):
            text = item.get("claim") or item.get("title") or item.get("description")
            if not text:
                continue
            claim = Claim(
                id=str(uuid.uuid4()),
                run_id=run_id,
                text=str(text),
                claim_type="risk" if getattr(state, "task_type", "research") == "risk_review" else "fact",
                is_verified=item.get("confidence") == "high",
            )
            session.add(claim)
            claims.append(claim)

            if getattr(state, "task_type", "research") == "risk_review":
                confidence = item.get("confidence", "medium")
                level = RiskLevel.HIGH if confidence == "high" else RiskLevel.MEDIUM
                session.add(
                    Finding(
                        id=str(uuid.uuid4()),
                        run_id=run_id,
                        workspace_id=workspace_id,
                        risk_type=item.get("risk_type") or "financial_review",
                        title=str(text)[:500],
                        level=level,
                        description=str(item.get("support") or item.get("description") or "")[:4000],
                        supporting_evidence=json.dumps(
                            [ev.id for ev in persisted_evidence[:3]], ensure_ascii=False
                        ),
                        document_ids=json.dumps(
                            list({ev.document_id for ev in persisted_evidence}), ensure_ascii=False
                        ),
                        confidence={"high": 0.9, "medium": 0.65, "low": 0.4}.get(confidence, 0.5),
                        status=FindingStatus.NEEDS_REVIEW,
                    )
                )

        if not claims and getattr(state, "answer", None):
            claim = Claim(
                id=str(uuid.uuid4()),
                run_id=run_id,
                text=str(state.answer)[:1000],
                claim_type="summary",
                is_verified=bool(persisted_evidence),
            )
            session.add(claim)
            claims.append(claim)

        for idx, item in enumerate(getattr(state, "citations", [])):
            if not claims or not persisted_evidence:
                break
            document_id = item.get("document_id")
            evidence = next(
                (ev for ev in persisted_evidence if ev.document_id == document_id),
                persisted_evidence[min(idx, len(persisted_evidence) - 1)],
            )
            status = item.get("status", "SUPPORTED" if item.get("verified") else "PARTIAL")
            session.add(
                Citation(
                    id=str(uuid.uuid4()),
                    claim_id=claims[min(idx, len(claims) - 1)].id,
                    evidence_id=evidence.id,
                    document_id=evidence.document_id,
                    page_index=item.get("page", evidence.page_index),
                    quote=(item.get("quote") or evidence.text)[:1000],
                    status=status,
                )
            )

        for item in getattr(state, "calculations", []):
            if not item.get("formula"):
                continue
            result_value = item.get("result")
            session.add(
                Calculation(
                    id=str(uuid.uuid4()),
                    run_id=run_id,
                    metric_name=str(item.get("metric_name", "financial_calculation")),
                    formula=str(item.get("formula", "")),
                    input_values=json.dumps(item.get("input_values", {}), ensure_ascii=False),
                    unit=item.get("unit"),
                    result=str(result_value),
                    numeric_result=float(result_value) if isinstance(result_value, (int, float)) else None,
                    is_verified=item.get("verified") is True,
                )
            )

        await session.commit()


async def _update_run_status_from_event(run_id: str, event_type: str, data: dict) -> None:
    """Update run record fields based on incoming events."""
    try:
        async with async_session_factory() as session:
            stmt = select(AgentRun).where(AgentRun.id == run_id)
            result = await session.execute(stmt)
            run = result.scalar_one_or_none()
            if run is None:
                return

            updated = False
            if event_type == "step.started":
                run.current_step = data.get("step")
                run.step_count = data.get("step_count", run.step_count)
                updated = True
            elif event_type == "approval.required":
                run.status = RunStatus.PAUSED
                run.needs_approval = True
                updated = True
            elif event_type == "run.completed":
                run.status = RunStatus.COMPLETED
                run.completed_at = datetime.now(timezone.utc)
                updated = True
            elif event_type == "run.failed":
                status_str = data.get("status", "failed")
                if status_str == "cancelled":
                    run.status = RunStatus.CANCELLED
                else:
                    run.status = RunStatus.FAILED
                run.error = data.get("error")
                run.completed_at = datetime.now(timezone.utc)
                updated = True

            if updated:
                await session.commit()
    except Exception:
        logger.warning("Failed to update run status from event for run %s", run_id, exc_info=True)


def _sanitize_event_data(event_type: str, data: dict[str, Any]) -> dict[str, Any]:
    """
    Remove chain-of-thought and internal reasoning from event data.
    Only expose business-level information: plan steps, tool names,
    result counts, verification status.
    """
    safe = dict(data)

    # Remove internal reasoning fields
    for key in ("reasoning", "chain_of_thought", "thinking", "internal_notes", "raw_prompt"):
        safe.pop(key, None)

    # For tool events, only expose tool name and summary info
    if event_type.startswith("tool."):
        allowed_keys = {"run_id", "tool", "elapsed_ms", "error", "status", "result_count"}
        safe = {k: v for k, v in safe.items() if k in allowed_keys}

    # For step events, only expose step name and count
    if event_type.startswith("step."):
        allowed_keys = {"run_id", "step", "step_count", "status"}
        safe = {k: v for k, v in safe.items() if k in allowed_keys}

    # For answer.delta, keep only the delta text
    if event_type == "answer.delta":
        allowed_keys = {"run_id", "delta"}
        safe = {k: v for k, v in safe.items() if k in allowed_keys}

    return safe


# ---------------------------------------------------------------------------
# Cancel / Resume / Approve
# ---------------------------------------------------------------------------


async def cancel_run(run_id: str) -> bool:
    """Cancel a running agent. Returns True if cancellation was initiated."""
    task = _active_tasks.get(run_id)
    if task is not None and not task.done():
        task.cancel()
        return True

    harness = _active_harnesses.get(run_id)
    if harness is None:
        # Check if run is still in a cancellable state in DB
        async with async_session_factory() as session:
            stmt = select(AgentRun).where(AgentRun.id == run_id)
            result = await session.execute(stmt)
            run = result.scalar_one_or_none()
            if run and run.status in (RunStatus.PENDING, RunStatus.RUNNING, RunStatus.PAUSED):
                run.status = RunStatus.CANCELLED
                run.error = "Cancelled by user."
                run.completed_at = datetime.now(timezone.utc)
                await session.commit()
                _publish_end(run_id)
                return True
        return False

    await harness.cancel(run_id)
    return True


async def resume_run(run_id: str) -> bool:
    """Resume a paused agent from its checkpoint. Returns True if resumed."""
    harness = _active_harnesses.get(run_id)
    if harness is None:
        return False

    # Update DB status
    async with async_session_factory() as session:
        stmt = select(AgentRun).where(AgentRun.id == run_id)
        result = await session.execute(stmt)
        run = result.scalar_one_or_none()
        if run and run.status == RunStatus.PAUSED:
            run.status = RunStatus.RUNNING
            run.needs_approval = False
            await session.commit()

    # Resume in background
    asyncio.create_task(_resume_harness(run_id, harness))
    return True


async def _resume_harness(run_id: str, harness: AgentHarness) -> None:
    """Background task to resume a harness from checkpoint."""
    try:
        state = await harness.resume(run_id)
        if state:
            await _finalize_run(run_id, state)
    except Exception as exc:
        logger.exception("Failed to resume run %s", run_id)
        async with async_session_factory() as session:
            stmt = select(AgentRun).where(AgentRun.id == run_id)
            result = await session.execute(stmt)
            run = result.scalar_one_or_none()
            if run:
                run.status = RunStatus.FAILED
                run.error = f"Resume failed: {exc}"
                run.completed_at = datetime.now(timezone.utc)
                await session.commit()
    finally:
        _publish_end(run_id)


async def approve_run(run_id: str) -> bool:
    """Approve a human-review checkpoint and complete the run."""
    harness = _active_harnesses.get(run_id)
    if harness is None:
        return False

    # Update DB status
    async with async_session_factory() as session:
        stmt = select(AgentRun).where(AgentRun.id == run_id)
        result = await session.execute(stmt)
        run = result.scalar_one_or_none()
        if run and run.status == RunStatus.PAUSED:
            run.needs_approval = False
            await session.commit()

    # Approve in background
    asyncio.create_task(_approve_harness(run_id, harness))
    return True


async def _approve_harness(run_id: str, harness: AgentHarness) -> None:
    """Background task to approve and finalize a harness."""
    try:
        state = await harness.approve(run_id)
        if state:
            await _finalize_run(run_id, state)
    except Exception as exc:
        logger.exception("Failed to approve run %s", run_id)
        async with async_session_factory() as session:
            stmt = select(AgentRun).where(AgentRun.id == run_id)
            result = await session.execute(stmt)
            run = result.scalar_one_or_none()
            if run:
                run.status = RunStatus.FAILED
                run.error = f"Approval failed: {exc}"
                run.completed_at = datetime.now(timezone.utc)
                await session.commit()
    finally:
        _publish_end(run_id)
