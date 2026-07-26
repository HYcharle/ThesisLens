"""Shared API dependencies: authentication and authorization."""

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database import get_session
from app.models.user import User, WorkspaceMember, WorkspaceRole

security = HTTPBearer()

# Role hierarchy: owner > editor > viewer
ROLE_HIERARCHY: dict[WorkspaceRole, int] = {
    WorkspaceRole.OWNER: 3,
    WorkspaceRole.EDITOR: 2,
    WorkspaceRole.VIEWER: 1,
}


async def get_workspace_role(
    workspace_id: str, user: "User", session: AsyncSession
) -> WorkspaceRole | None:
    """Return the user's role in the workspace, or None if not a member."""
    result = await session.execute(
        select(WorkspaceMember).where(
            WorkspaceMember.workspace_id == workspace_id,
            WorkspaceMember.user_id == user.id,
        )
    )
    membership = result.scalar_one_or_none()
    return membership.role if membership else None


async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
    session: AsyncSession = Depends(get_session),
) -> User:
    """Extract and validate JWT from Authorization header, return the User."""
    token = credentials.credentials
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(
            token, settings.jwt_secret_key, algorithms=[settings.jwt_algorithm]
        )
        user_id: str | None = payload.get("sub")
        if user_id is None:
            raise credentials_exception
    except JWTError:
        raise credentials_exception

    result = await session.execute(select(User).where(User.id == user_id))
    user = result.scalar_one_or_none()
    if user is None:
        raise credentials_exception
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is disabled",
        )
    return user


def require_workspace_role(min_role: WorkspaceRole):
    """Dependency factory: check that the current user has at least `min_role` in the workspace.

    Usage:
        @router.get("/workspaces/{workspace_id}/...", dependencies=[Depends(require_workspace_role(WorkspaceRole.EDITOR))])
    Or inject the membership:
        async def endpoint(membership=Depends(require_workspace_role(WorkspaceRole.VIEWER))):
    """

    async def _check_role(
        workspace_id: str,
        current_user: User = Depends(get_current_user),
        session: AsyncSession = Depends(get_session),
    ) -> WorkspaceMember:
        result = await session.execute(
            select(WorkspaceMember).where(
                WorkspaceMember.workspace_id == workspace_id,
                WorkspaceMember.user_id == current_user.id,
            )
        )
        membership = result.scalar_one_or_none()
        if membership is None:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Not a member of this workspace",
            )
        if ROLE_HIERARCHY[membership.role] < ROLE_HIERARCHY[min_role]:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Requires at least '{min_role.value}' role",
            )
        return membership

    return _check_role
