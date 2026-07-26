"""Regression test for separating visible chat text from hidden agent instructions."""

import pytest
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.models.agent import AgentRun, Conversation, Message
from app.services import run_service


@pytest.mark.asyncio
async def test_run_persists_display_query_but_executes_effective_query(
    client: AsyncClient,
    auth_headers: dict,
    workspace_id: str,
    db_engine,
    monkeypatch,
):
    response = await client.post(
        "/api/conversations",
        json={"workspace_id": workspace_id, "title": "附件研究"},
        headers=auth_headers,
    )
    conversation_id = response.json()["id"]
    session_factory = async_sessionmaker(
        db_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    monkeypatch.setattr(run_service, "async_session_factory", session_factory)

    async def no_op_execute(*_args, **_kwargs):
        return None

    monkeypatch.setattr(run_service, "_execute_run", no_op_execute)
    async with session_factory() as session:
        conversation = (
            await session.execute(
                select(Conversation).where(Conversation.id == conversation_id)
            )
        ).scalar_one()
        user_id = conversation.user_id

    visible = "分析这份文件\n[[document:doc-1:年报.pdf]]"
    hidden = "分析这份文件\n\n请优先基于以下附件文档回答：年报.pdf"
    run = await run_service.create_and_start_run(
        workspace_id=workspace_id,
        user_id=user_id,
        query=hidden,
        display_query=visible,
        conversation_id=conversation_id,
    )
    await run_service._active_tasks[run.id]

    async with session_factory() as session:
        saved_run = await session.get(AgentRun, run.id)
        message = (
            await session.execute(
                select(Message).where(Message.run_id == run.id)
            )
        ).scalar_one()

    assert saved_run.user_query == hidden
    assert message.content == visible
