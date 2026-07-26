"""Pydantic schemas for workspaces."""

from datetime import datetime

from pydantic import BaseModel, Field


class WorkspaceCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    description: str | None = None


class WorkspaceUpdate(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=200)
    description: str | None = None


class MemberAdd(BaseModel):
    user_email: str
    role: str = Field(default="viewer", pattern="^(owner|editor|viewer)$")


class MemberResponse(BaseModel):
    id: str
    user_id: str
    role: str
    created_at: datetime
    username: str | None = None
    email: str | None = None

    model_config = {"from_attributes": True}


class WorkspaceResponse(BaseModel):
    id: str
    name: str
    description: str | None = None
    owner_id: str
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class WorkspaceDetailResponse(WorkspaceResponse):
    members: list[MemberResponse] = []
