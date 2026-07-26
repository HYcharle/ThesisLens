"""Targeted tests for multimodal image and scanned-page enrichment."""

import pytest

from app.documents import vision
from app.documents.parser import ParsedPage, ParseResult


@pytest.mark.asyncio
async def test_image_is_enriched_with_multimodal_text(tmp_path, monkeypatch):
    image_path = tmp_path / "income_statement.png"
    image_path.write_bytes(b"fake-image-bytes")
    parsed = ParseResult(
        pages=[ParsedPage(pdf_page_index=0)],
        total_pages=1,
        parser_used="image",
    )

    monkeypatch.setattr(vision.settings, "vision_api_key", "test-key")

    async def fake_recognize(data_url: str, page_label: str) -> str:
        assert data_url.startswith("data:image/png;base64,")
        assert page_label == "income_statement.png"
        return "| 项目 | 2023年 |\n| 营业收入 | 6023.15亿元 |"

    monkeypatch.setattr(vision, "_recognize", fake_recognize)

    enriched = await vision.enrich_with_vision(image_path, parsed)

    assert enriched is True
    assert "6023.15亿元" in parsed.full_text
    assert parsed.pages[0].char_count == len(parsed.pages[0].text)
    assert parsed.metadata["vision_pages"] == 1


@pytest.mark.asyncio
async def test_vision_reports_missing_configuration(tmp_path, monkeypatch):
    image_path = tmp_path / "chart.png"
    image_path.write_bytes(b"fake-image-bytes")
    parsed = ParseResult(
        pages=[ParsedPage(pdf_page_index=0)],
        total_pages=1,
        parser_used="image",
    )
    monkeypatch.setattr(vision.settings, "vision_api_key", "")
    monkeypatch.setattr(vision.settings, "model_api_key", "")

    enriched = await vision.enrich_with_vision(image_path, parsed)

    assert enriched is False
    assert any("无法启用多模态图片识别" in warning for warning in parsed.warnings)


@pytest.mark.asyncio
async def test_analyze_images_uses_question_and_conversation_context(monkeypatch):
    captured = {}

    async def fake_request(data_urls: list[str], prompt: str):
        captured["data_urls"] = data_urls
        captured["prompt"] = prompt
        return (
            '```json\n{"answer":"图中收入同比增长 12%。","extracted_text":"收入 112","content_type":"财务图表"}\n```',
            "qwen3-vl-flash",
        )

    monkeypatch.setattr(vision, "_request_vision", fake_request)
    result = await vision.analyze_images(
        ["data:image/png;base64,ZmFrZQ=="],
        "结合上一轮，这一列增长多少？",
        [{"role": "assistant", "content": "上一轮讨论的是 2024 年收入。"}],
    )

    assert result["answer"] == "图中收入同比增长 12%。"
    assert result["extracted_text"] == "收入 112"
    assert result["model"] == "qwen3-vl-flash"
    assert captured["data_urls"] == ["data:image/png;base64,ZmFrZQ=="]
    assert "上一轮讨论的是 2024 年收入" in captured["prompt"]
    assert "这一列增长多少" in captured["prompt"]
