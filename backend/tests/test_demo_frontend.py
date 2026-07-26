"""Static contract tests for the production demo page served at `/`."""

from pathlib import Path


def _demo_html() -> str:
    return (Path(__file__).parents[2] / "frontend" / "demo.html").read_text(encoding="utf-8")


def test_demo_stages_attachments_and_restores_history():
    html = _demo_html()

    assert "await loadConversations()" in html
    assert "document.addEventListener('paste'" in html
    assert "stageFiles(files)" in html
    assert "/vision/analyze" in html
    assert r"\[\[(image|document):" in html
    assert "localPreviews=new Map()" in html
    assert "display_query:displayQuery" in html
    assert "restoreActiveRun()" in html


def test_demo_uses_wide_agent_layout_and_project_logo():
    html = _demo_html()

    assert "width:min(1180px,100%)" in html
    assert "--sidebar:#f3f4f0" in html
    assert "Agent 自动路由" not in html
    assert "Enter 发送" not in html
    assert "可溯源金融研究 Agent" not in html
    assert "qwen3-vl-flash" not in html  # model routing stays server-side
    assert ">审查</button>" in html
    assert "approveRun(" in html
