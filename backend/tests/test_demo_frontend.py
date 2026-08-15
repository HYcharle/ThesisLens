"""Static contract tests for the ThesisLens research workspace page."""

from pathlib import Path


def _demo_html() -> str:
    return (Path(__file__).parents[2] / "frontend" / "demo.html").read_text(encoding="utf-8")


def test_demo_uses_materials_not_excel_as_user_input():
    html = _demo_html()

    assert "Excel ≠ 用户输入" in html
    assert "上传初始材料" in html
    assert "上传新材料" in html
    assert "/thesis-lens/materials/upload" in html
    assert "accept=\".pdf,.docx,.txt,.csv,.json,.html,.png,.jpg,.jpeg,.webp\"" in html
    assert "模拟接收 BC 项目公告" in html
    assert "研究员最终审核" in html


def test_demo_covers_thesislens_workflow_and_keeps_human_review():
    html = _demo_html()

    assert "候选假设" in html
    assert "推荐关键指标" in html
    assert "生成支持/失效条件" in html
    assert "确认并开始跟踪" in html
    assert "支持证据" in html
    assert "反对证据" in html
    assert "保存观点版本" in html
    assert "Excel 只在后台提供参考字段" in html
