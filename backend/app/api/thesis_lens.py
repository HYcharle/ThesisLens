"""ThesisLens research-workspace API.

Excel is read only as a reference fixture. Research materials are uploaded as
PDFs, announcements, reports, text/CSV data, or simulated demo materials.
"""

from __future__ import annotations

from pathlib import Path
import shutil
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.thesis_lens.research_workspace import DECISIONS, MATERIAL_EXTENSIONS, ResearchWorkspace


router = APIRouter(prefix="/thesis-lens", tags=["ThesisLens"])
_workspace: ResearchWorkspace | None = None


def _default_reference() -> Path:
    local_dir = Path(__file__).resolve().parents[2] / "data" / "thesis_lens"
    preferred = local_dir / "隆基绿能_投研材料抓取与数据整理.xlsx"
    if preferred.exists():
        return preferred
    candidates = sorted(local_dir.glob("*.xlsx"))
    if candidates:
        return candidates[0]
    external_dir = Path(r"D:\xwechat_files\wxid_s3ukh3yqpxlc22_254b\msg\file\2026-08")
    candidates = sorted(external_dir.glob("*.xlsx")) if external_dir.exists() else []
    return candidates[0] if candidates else preferred


def get_workspace() -> ResearchWorkspace:
    global _workspace
    if _workspace is None:
        reference = _default_reference()
        _workspace = ResearchWorkspace(reference, reference.parent / "workspace_state.json")
    return _workspace


class CompanyCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    ticker: str = Field(..., min_length=1, max_length=40)
    direction: str = Field(..., min_length=1, max_length=1000)


class CandidateConfirmation(BaseModel):
    action: str = Field(..., description="confirm、edit 或 delete")
    name: str | None = None
    statement: str | None = None


class IndicatorSelection(BaseModel):
    indicator_ids: list[str]


class ConditionsConfirmation(BaseModel):
    support: list[str]
    failure: list[str]


class EventDecision(BaseModel):
    decision: str
    reason: str = Field(..., min_length=1, max_length=3000)
    revised_impact: str | None = None


@router.get("/workspace")
async def workspace() -> dict[str, Any]:
    return get_workspace().snapshot()


@router.post("/workspace/reset")
async def reset_workspace() -> dict[str, Any]:
    return get_workspace().reset()


@router.post("/company")
async def create_company(body: CompanyCreate) -> dict[str, Any]:
    try:
        return get_workspace().set_company(body.name, body.ticker, body.direction)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/materials/demo-initial")
async def create_demo_initial_materials() -> dict[str, Any]:
    try:
        return get_workspace().demo_initial_materials()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _safe_uploaded_path(workspace: ResearchWorkspace, filename: str) -> Path:
    safe_name = Path(filename or "research_material").name
    return workspace.material_dir / f"upload_{uuid4().hex[:10]}_{safe_name}"


@router.post("/materials/upload")
async def upload_materials(
    files: list[UploadFile] = File(...),
    stage: str = Form("initial"),
    material_type: str | None = Form(None),
) -> dict[str, Any]:
    if stage not in {"initial", "new"}:
        raise HTTPException(status_code=400, detail="stage 必须是 initial 或 new")
    current = get_workspace()
    results: list[dict[str, Any]] = []
    for file in files:
        filename = file.filename or "research_material"
        target = _safe_uploaded_path(current, filename)
        try:
            with target.open("wb") as output:
                shutil.copyfileobj(file.file, output)
            results.append(current.add_material(filename, target, stage, material_type=material_type))
        except (OSError, ValueError, ImportError) as exc:
            target.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=f"{filename}：{exc}") from exc
    return {"items": results, "state": current.snapshot()}


@router.post("/candidates/generate")
async def generate_candidates() -> dict[str, Any]:
    try:
        return get_workspace().generate_candidates()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/candidates/{candidate_id}/confirm")
async def confirm_candidate(candidate_id: str, body: CandidateConfirmation) -> dict[str, Any]:
    try:
        return get_workspace().confirm_candidate(candidate_id, body.action, body.name, body.statement)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/theses/{thesis_id}/indicators/recommend")
async def recommend_indicators(thesis_id: str) -> dict[str, Any]:
    try:
        return {"thesis_id": thesis_id, "items": get_workspace().recommend_indicators(thesis_id)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/theses/{thesis_id}/indicators/select")
async def select_indicators(thesis_id: str, body: IndicatorSelection) -> dict[str, Any]:
    try:
        return get_workspace().select_indicators(thesis_id, body.indicator_ids)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/theses/{thesis_id}/conditions/recommend")
async def recommend_conditions(thesis_id: str) -> dict[str, Any]:
    try:
        return get_workspace().generate_conditions(thesis_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/theses/{thesis_id}/conditions/confirm")
async def confirm_conditions(thesis_id: str, body: ConditionsConfirmation) -> dict[str, Any]:
    try:
        return get_workspace().confirm_conditions(thesis_id, body.support, body.failure)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/events/demo")
async def receive_demo_event() -> dict[str, Any]:
    try:
        return get_workspace().demo_event()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/tracking")
async def tracking() -> dict[str, Any]:
    return get_workspace().tracking()


@router.post("/events/{event_id}/decision")
async def save_event_decision(event_id: str, body: EventDecision) -> dict[str, Any]:
    if body.decision not in DECISIONS:
        raise HTTPException(status_code=400, detail=f"研究员决策必须是：{'、'.join(DECISIONS)}")
    try:
        return get_workspace().save_decision(event_id, body.decision, body.reason, body.revised_impact)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# Compatibility/read-only endpoints retained for bookmarked demo links. They
# now expose the research workspace and do not treat the workbook as evidence.
@router.get("/overview")
async def overview() -> dict[str, Any]:
    return get_workspace().snapshot()


@router.get("/analyze")
async def analyze(phase: str = "full") -> dict[str, Any]:
    state = get_workspace().snapshot()
    state["phase_requested"] = phase
    state["source_policy"] = "研究结论来自用户上传材料；Excel 仅提供参考配置。"
    return state


@router.get("/config")
async def config() -> dict[str, Any]:
    current = get_workspace()
    return {
        "product": "ThesisLens",
        "excel_role": "参考输入，不是用户研究材料",
        "research_material_extensions": sorted(MATERIAL_EXTENSIONS),
        "allowed_decisions": list(DECISIONS),
        "workflow": [
            "COMPANY_PROFILE", "INGEST_INITIAL_MATERIALS", "GENERATE_THESIS_CANDIDATES", "RESEARCHER_CONFIRM_THESIS",
            "RECOMMEND_INDICATORS", "RESEARCHER_SELECT_INDICATORS", "GENERATE_CONDITIONS", "RESEARCHER_CONFIRM_CONDITIONS",
            "RECEIVE_NEW_MATERIAL", "EXTRACT_FACTS", "MATCH_THESIS", "SEARCH_SUPPORTING_EVIDENCE", "SEARCH_COUNTER_EVIDENCE",
            "RULE_CALCULATION", "AI_IMPACT_SUGGESTION", "RESEARCHER_REVIEW", "SAVE_VERSION", "CONTINUE_TRACKING",
        ],
    }
