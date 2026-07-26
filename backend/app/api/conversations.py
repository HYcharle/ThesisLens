"""Conversations API router – create and retrieve conversations and messages."""

import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user, get_workspace_role
from app.database import get_session
from app.models.agent import Conversation, Message
from app.models.user import User, WorkspaceRole
from app.schemas.run import (
    ConversationCreate,
    ConversationResponse,
    MessageListOut,
    MessageResponse,
)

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


@router.get("", response_model=list[ConversationResponse])
async def list_conversations(
    workspace_id: str = Query(..., description="Workspace to list conversations for"),
    limit: int = Query(30, ge=1, le=100),
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    """List the current user's recent conversations in a workspace."""
    await _check_workspace_access(workspace_id, user, session, WorkspaceRole.VIEWER)
    result = await session.execute(
        select(Conversation)
        .where(
            Conversation.workspace_id == workspace_id,
            Conversation.user_id == user.id,
        )
        .order_by(Conversation.created_at.desc())
        .limit(limit)
    )
    return [
        ConversationResponse(
            id=conversation.id,
            workspace_id=conversation.workspace_id,
            user_id=conversation.user_id,
            title=conversation.title,
            created_at=conversation.created_at,
        )
        for conversation in result.scalars().all()
    ]


@router.post("", response_model=ConversationResponse, status_code=status.HTTP_201_CREATED)
async def create_conversation(
    body: ConversationCreate,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    """Create a new conversation in a workspace."""
    await _check_workspace_access(body.workspace_id, user, session, WorkspaceRole.VIEWER)

    conversation = Conversation(
        id=str(uuid.uuid4()),
        workspace_id=body.workspace_id,
        user_id=user.id,
        title=body.title,
    )
    session.add(conversation)
    await session.commit()
    await session.refresh(conversation)

    return ConversationResponse(
        id=conversation.id,
        workspace_id=conversation.workspace_id,
        user_id=conversation.user_id,
        title=conversation.title,
        created_at=conversation.created_at,
    )


@router.get("/{conversation_id}", response_model=ConversationResponse)
async def get_conversation(
    conversation_id: str,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    """Get conversation detail."""
    stmt = select(Conversation).where(Conversation.id == conversation_id)
    result = await session.execute(stmt)
    conversation = result.scalar_one_or_none()

    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")

    await _check_workspace_access(conversation.workspace_id, user, session, WorkspaceRole.VIEWER)
    if conversation.user_id != user.id:
        raise HTTPException(status_code=403, detail="Conversation does not belong to this user")

    return ConversationResponse(
        id=conversation.id,
        workspace_id=conversation.workspace_id,
        user_id=conversation.user_id,
        title=conversation.title,
        created_at=conversation.created_at,
    )


@router.get("/{conversation_id}/messages", response_model=MessageListOut)
async def list_messages(
    conversation_id: str,
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    """List messages in a conversation (paginated, oldest first)."""
    # Verify conversation exists and check workspace access
    conv_stmt = select(Conversation).where(Conversation.id == conversation_id)
    conv_result = await session.execute(conv_stmt)
    conversation = conv_result.scalar_one_or_none()

    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")

    await _check_workspace_access(conversation.workspace_id, user, session, WorkspaceRole.VIEWER)
    if conversation.user_id != user.id:
        raise HTTPException(status_code=403, detail="Conversation does not belong to this user")

    # Count total messages
    count_stmt = select(func.count(Message.id)).where(Message.conversation_id == conversation_id)
    count_result = await session.execute(count_stmt)
    total = count_result.scalar() or 0

    # Fetch paginated messages (oldest first for natural conversation order)
    stmt = (
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at.asc())
        .offset(skip)
        .limit(limit)
    )
    result = await session.execute(stmt)
    messages = result.scalars().all()

    return MessageListOut(
        items=[
            MessageResponse(
                id=m.id,
                conversation_id=m.conversation_id,
                role=m.role,
                content=m.content,
                run_id=m.run_id,
                created_at=m.created_at,
            )
            for m in messages
        ],
        total=total,
        skip=skip,
        limit=limit,
    )
