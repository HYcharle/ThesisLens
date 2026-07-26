"""Evaluation API endpoints for FinScope.

Provides endpoints to trigger benchmark evaluations and retrieve results.
"""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from app.api.deps import get_current_user
from app.evaluation.runner import EvaluationRunner
from app.models.user import User

router = APIRouter()

# In-memory store for evaluation runs (production would use DB + background tasks)
_eval_store: dict[str, dict[str, Any]] = {}

# Default benchmark file location
DEFAULT_BENCHMARK = Path(__file__).resolve().parents[3] / "benchmark" / "tasks.jsonl"


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class EvalRunRequest(BaseModel):
    """Request body for starting an evaluation run."""

    workspace_id: str = Field(..., description="Workspace to evaluate against")
    benchmark_file: str | None = Field(
        None, description="Path to benchmark JSONL file (defaults to benchmark/tasks.jsonl)"
    )


class EvalRunResponse(BaseModel):
    """Response after starting an evaluation."""

    eval_id: str
    status: str
    message: str


class EvalResultResponse(BaseModel):
    """Full evaluation result."""

    eval_id: str
    status: str  # "running", "completed", "failed"
    report: dict[str, Any] | None = None
    error: str | None = None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post("/run", response_model=EvalRunResponse, status_code=status.HTTP_202_ACCEPTED)
async def start_evaluation(
    body: EvalRunRequest,
    user: User = Depends(get_current_user),
):
    """Start a benchmark evaluation run.

    The evaluation runs in the background using FakeModelProvider for
    deterministic results. Use GET /api/evaluations/{id} to poll for results.
    """
    eval_id = uuid.uuid4().hex[:12]

    # Resolve benchmark file
    benchmark_path = body.benchmark_file or str(DEFAULT_BENCHMARK)
    if not Path(benchmark_path).exists():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Benchmark file not found: {benchmark_path}",
        )

    # Store initial state
    _eval_store[eval_id] = {
        "eval_id": eval_id,
        "status": "running",
        "workspace_id": body.workspace_id,
        "benchmark_file": benchmark_path,
        "report": None,
        "error": None,
    }

    # Run evaluation in background
    asyncio.create_task(_run_evaluation(eval_id, benchmark_path, body.workspace_id))

    return EvalRunResponse(
        eval_id=eval_id,
        status="running",
        message=f"Evaluation started with benchmark: {benchmark_path}",
    )


@router.get("/{eval_id}", response_model=EvalResultResponse)
async def get_evaluation(
    eval_id: str,
    user: User = Depends(get_current_user),
):
    """Get evaluation results by ID.

    Returns the full benchmark report if completed, or current status if still running.
    """
    if eval_id not in _eval_store:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Evaluation {eval_id} not found",
        )

    entry = _eval_store[eval_id]
    return EvalResultResponse(
        eval_id=entry["eval_id"],
        status=entry["status"],
        report=entry.get("report"),
        error=entry.get("error"),
    )


# ---------------------------------------------------------------------------
# Background execution
# ---------------------------------------------------------------------------


async def _run_evaluation(eval_id: str, benchmark_path: str, workspace_id: str) -> None:
    """Execute evaluation in background and store results."""
    try:
        runner = EvaluationRunner(
            benchmark_path=benchmark_path,
            workspace_id=workspace_id,
        )
        runner.load_tasks()
        report = await runner.run_all()

        _eval_store[eval_id]["status"] = "completed"
        _eval_store[eval_id]["report"] = report.to_dict()

    except Exception as e:
        _eval_store[eval_id]["status"] = "failed"
        _eval_store[eval_id]["error"] = str(e)
