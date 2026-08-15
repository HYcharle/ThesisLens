"""API router aggregation."""

from fastapi import APIRouter

from app.api.auth import router as auth_router
from app.api.conversations import router as conversations_router
from app.api.documents import router as documents_router
from app.api.evaluations import router as evaluations_router
from app.api.findings import router as findings_router
from app.api.reports import router as reports_router
from app.api.runs import router as runs_router
from app.api.vision import router as vision_router
from app.api.workspaces import router as workspaces_router
from app.api.thesis_lens import router as thesis_lens_router

api_router = APIRouter()


@api_router.get("/ping")
async def ping():
    return {"message": "pong"}


# Auth, workspaces, documents
api_router.include_router(auth_router, prefix="/auth", tags=["auth"])
api_router.include_router(workspaces_router, prefix="/workspaces", tags=["workspaces"])
api_router.include_router(documents_router, tags=["documents"])
api_router.include_router(vision_router, tags=["vision"])

# Risk review workflow
api_router.include_router(findings_router)
api_router.include_router(reports_router)

# Conversations and agent runs
api_router.include_router(conversations_router, prefix="/conversations", tags=["conversations"])
api_router.include_router(runs_router, prefix="/runs", tags=["runs"])

# Evaluation and benchmarking
api_router.include_router(evaluations_router, prefix="/evaluations", tags=["evaluations"])
api_router.include_router(thesis_lens_router)
