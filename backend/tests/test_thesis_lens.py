from pathlib import Path

from app.thesis_lens.engine import ThesisLensEngine
from app.thesis_lens.research_workspace import ResearchWorkspace
from app.thesis_lens.workbook import REQUIRED_SHEETS, WorkbookKnowledgeBase


WORKBOOK = Path(__file__).parents[2] / "backend" / "data" / "thesis_lens" / "隆基绿能_投研材料抓取与数据整理.xlsx"


def test_workbook_has_required_sheets_and_stages():
    kb = WorkbookKnowledgeBase(WORKBOOK)
    assert kb.loaded is True
    assert kb.load_error is None
    assert set(REQUIRED_SHEETS).issubset(kb.overview()["sheets"])
    assert kb.overview()["initial_evidence_count"] > 0
    assert kb.overview()["validation_evidence_count"] > 0


def test_workbook_reference_validation_is_cell_based():
    kb = WorkbookKnowledgeBase(WORKBOOK)
    valid = kb.validate_reference("隆基核心材料", "A15:K15", expected_stage="验证证据")
    assert valid["sheet_exists"] is True
    assert valid["range_exists"] is True
    assert valid["stage_matches"] is True
    assert valid["valid"] is True
    assert kb.validate_reference("不存在", "A1:B2")["valid"] is False


def test_thesis_lens_replay_is_workbook_only_and_deterministic():
    engine = ThesisLensEngine(WORKBOOK)
    result = engine.analyze("full")
    assert result["status"] == "ok"
    assert result["source_policy"].startswith("仅使用指定 XLSX")
    assert [item["impact"] for item in result["theses"]] == ["证据不足", "削弱", "削弱"]
    assert result["calculations"]
    assert all(item["url_accessed"] is False for item in result["evidence"])


def test_researcher_decision_creates_new_version():
    engine = ThesisLensEngine(WORKBOOK)
    saved = engine.save_decision("T1", "继续观察", "BC 良率、出货和盈利贡献尚未在工作簿中给出")
    assert saved["researcher_decision"] == "继续观察"
    assert saved["version"] == "v2"
    assert engine.analyze("review")["theses"][0]["version"] == "v2"


def test_research_workspace_demo_flow_uses_materials_and_saves_version(tmp_path):
    state_path = tmp_path / "workspace_state.json"
    workspace = ResearchWorkspace(WORKBOOK, state_path)
    workspace.set_company("隆基绿能", "601012.SH", "光伏行业周期、BC/HPBC技术路线、盈利能力、现金流和竞争格局")
    workspace.demo_initial_materials()
    candidates = workspace.generate_candidates()["candidates"]
    assert len(candidates) == 3
    assert all(candidate["reference_basis"]["origin"] == "Excel参考输入" for candidate in candidates)
    assert all(candidate["generation_basis"] for candidate in candidates)

    for candidate in candidates:
        workspace.confirm_candidate(candidate["id"], "confirm")
    for thesis in workspace.state["theses"]:
        indicators = workspace.recommend_indicators(thesis["id"])
        workspace.select_indicators(thesis["id"], [item["id"] for item in indicators])
        conditions = workspace.generate_conditions(thesis["id"])
        workspace.confirm_conditions(
            thesis["id"],
            [item["text"] for item in conditions["support"]],
            [item["text"] for item in conditions["failure"]],
        )

    event_result = workspace.demo_event()
    event = event_result["event"]
    assert event["primary_thesis_id"] == "T1"
    assert event["ai_recommendation"] == "支持但仍需观察"
    assert event["researcher_decision"] == "待审核"
    assert event["related_assessments"][0]["counter_evidence"]

    saved = workspace.save_decision(event["id"], "继续观察", "项目推进尚不足以证明产能、良率、出货和盈利贡献已经兑现。")
    assert saved["version"]["version"] == "V1"
    assert saved["event"]["status"] == "已审核"
    assert workspace.tracking()["versions"]
