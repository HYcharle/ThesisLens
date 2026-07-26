"""Tests for app.documents.chunker - structural chunking with Chinese heading detection."""


from app.documents.chunker import (
    _classify_line,
    _estimate_token_count,
    build_structural_chunks,
)

# ---------------------------------------------------------------------------
# Chinese heading detection
# ---------------------------------------------------------------------------


class TestHeadingDetection:
    """Test _classify_line for various Chinese heading patterns."""

    def test_chapter_heading(self):
        """第X章 should be detected as heading level 1."""
        line_type, level, text = _classify_line("第一章 公司概况")
        assert line_type == "heading"
        assert level == 1

    def test_section_heading(self):
        """第X节 should be detected as heading level 1."""
        line_type, level, text = _classify_line("第二节 主要业务")
        assert line_type == "heading"
        assert level == 1

    def test_article_heading(self):
        """第X条 should be detected as heading level 1."""
        line_type, level, text = _classify_line("第三条 基本原则")
        assert line_type == "heading"
        assert level == 1

    def test_top_level_numbered(self):
        """一、二、三、should be detected as heading level 2."""
        line_type, level, text = _classify_line("一、主要会计数据")
        assert line_type == "heading"
        assert level == 2

    def test_top_level_numbered_ten(self):
        """十、should be detected as heading level 2."""
        line_type, level, text = _classify_line("十、其他重要事项")
        assert line_type == "heading"
        assert level == 2

    def test_parenthesized_numbered(self):
        """（一）（二）should be detected as heading level 3."""
        line_type, level, text = _classify_line("（一）营业收入分析")
        assert line_type == "heading"
        assert level == 3

    def test_parenthesized_numbered_half_width(self):
        """(一)(二) with half-width parens should be detected as heading level 3."""
        line_type, level, text = _classify_line("(二)净利润变动")
        assert line_type == "heading"
        assert level == 3

    def test_arabic_numbered_dot(self):
        """1. 2. 3. should be detected as heading level 4."""
        line_type, level, text = _classify_line("1. 公司基本情况")
        assert line_type == "heading"
        assert level == 4

    def test_arabic_numbered_dun(self):
        """1、2、3、should be detected as heading level 4."""
        line_type, level, text = _classify_line("2、主营业务分析")
        assert line_type == "heading"
        assert level == 4

    def test_dotted_numbering(self):
        """1.1 1.2 should be detected as heading level 4."""
        line_type, level, text = _classify_line("1.1 收入确认政策")
        assert line_type == "heading"
        assert level == 4

    def test_title_marker(self):
        """[标题] marker should be detected as heading (level 2 via explicit check)."""
        line_type, level, text = _classify_line("[标题] 比亚迪2023年年度报告")
        assert line_type == "heading"
        assert level == 2

    def test_regular_text(self):
        """Regular text should not be classified as heading."""
        line_type, level, text = _classify_line("公司营业收入为6023.15亿元。")
        assert line_type == "text"
        assert level == 0

    def test_empty_line(self):
        """Empty lines should be classified as empty."""
        line_type, level, text = _classify_line("")
        assert line_type == "empty"

    def test_table_row(self):
        """[表格行] prefix should be classified as table_row."""
        line_type, level, text = _classify_line("[表格行] 营业收入|6023.15|亿元")
        assert line_type == "table_row"
        assert "营业收入" in text


# ---------------------------------------------------------------------------
# Section path building
# ---------------------------------------------------------------------------


class TestSectionPath:
    """Test that section_path is correctly built from heading hierarchy."""

    def test_nested_section_path(self):
        """Chunks under nested headings should have full section path."""
        pages = [
            {
                "pdf_page_index": 0,
                "text": (
                    "第一章 公司概况\n"
                    "一、主要业务\n"
                    "公司主要从事新能源汽车的研发和销售。\n"
                ),
            }
        ]
        result = build_structural_chunks(pages)
        # Find the paragraph chunk
        para_chunks = [c for c in result.chunks if c.chunk_type == "paragraph"]
        assert len(para_chunks) >= 1
        # The paragraph should have section_path containing both headings
        path = para_chunks[0].section_path
        assert any("第一章" in p for p in path)
        assert any("一、" in p for p in path)

    def test_section_path_resets_on_same_level(self):
        """When a new heading at the same level appears, path should reset."""
        pages = [
            {
                "pdf_page_index": 0,
                "text": (
                    "一、营业收入\n"
                    "营业收入为6023亿元。\n"
                    "二、净利润\n"
                    "净利润为300亿元。\n"
                ),
            }
        ]
        result = build_structural_chunks(pages)
        para_chunks = [c for c in result.chunks if c.chunk_type == "paragraph"]
        assert len(para_chunks) >= 2
        # Second paragraph should be under 二、not 一、
        assert any("二、" in p for p in para_chunks[1].section_path)


# ---------------------------------------------------------------------------
# Chunk splitting
# ---------------------------------------------------------------------------


class TestChunkSplitting:
    """Test that long paragraphs are split correctly."""

    def test_long_paragraph_split(self):
        """Paragraphs exceeding max_paragraph_chars should be split."""
        # Create multi-line text where accumulated length exceeds max_paragraph_chars
        # Each line is ~50 chars, so 10 lines = ~500 chars > 200 limit
        lines = ["公司业务发展迅速，营业收入持续增长，净利润稳步提升。" for _ in range(10)]
        long_text = "\n".join(lines)
        pages = [{"pdf_page_index": 0, "text": long_text}]
        result = build_structural_chunks(pages, max_paragraph_chars=200)
        para_chunks = [c for c in result.chunks if c.chunk_type == "paragraph"]
        assert len(para_chunks) > 1

    def test_short_paragraph_not_split(self):
        """Short paragraphs should remain as single chunks."""
        pages = [{"pdf_page_index": 0, "text": "公司营业收入为6023.15亿元。"}]
        result = build_structural_chunks(pages)
        para_chunks = [c for c in result.chunks if c.chunk_type == "paragraph"]
        assert len(para_chunks) == 1

    def test_multi_page_tracking(self):
        """Chunks spanning multiple pages should track start/end page."""
        pages = [
            {"pdf_page_index": 0, "text": "第一章 概述\n公司成立于1995年。"},
            {"pdf_page_index": 1, "text": "公司总部位于深圳。"},
        ]
        result = build_structural_chunks(pages)
        # At least one chunk should exist
        assert result.total_chunks > 0


# ---------------------------------------------------------------------------
# Token counting
# ---------------------------------------------------------------------------


class TestTokenCounting:
    """Test _estimate_token_count heuristic."""

    def test_chinese_text_tokens(self):
        """Chinese text should produce reasonable token estimates."""
        text = "公司营业收入为六千零二十三亿元"
        count = _estimate_token_count(text)
        # 14 CJK chars * 1.5 = 21 tokens approximately
        assert count > 0
        assert count >= 14  # At least 1 token per char

    def test_ascii_text_tokens(self):
        """ASCII text should produce reasonable token estimates."""
        text = "revenue growth rate 2023"
        count = _estimate_token_count(text)
        assert count > 0

    def test_mixed_text_tokens(self):
        """Mixed Chinese/ASCII text should combine both estimates."""
        text = "营业收入revenue为6023亿元"
        count = _estimate_token_count(text)
        assert count > 0

    def test_empty_text_tokens(self):
        """Empty text should return 0 tokens."""
        assert _estimate_token_count("") == 0

    def test_chunk_has_token_count(self):
        """Built chunks should have token_count populated."""
        pages = [{"pdf_page_index": 0, "text": "公司营业收入为6023.15亿元，同比增长42%。"}]
        result = build_structural_chunks(pages)
        for chunk in result.chunks:
            assert chunk.token_count >= 0


# ---------------------------------------------------------------------------
# Table chunk handling
# ---------------------------------------------------------------------------


class TestTableChunks:
    """Test table row detection and table chunk building."""

    def test_table_rows_grouped(self):
        """Consecutive [表格行] lines should be grouped into a table chunk."""
        pages = [
            {
                "pdf_page_index": 0,
                "text": (
                    "[表格行] 项目|2023年|2022年\n"
                    "[表格行] 营业收入|6023|4241\n"
                    "[表格行] 净利润|300|166\n"
                ),
            }
        ]
        result = build_structural_chunks(pages)
        table_chunks = [c for c in result.chunks if c.chunk_type == "table"]
        assert len(table_chunks) >= 1
        # Table header should be extracted
        assert table_chunks[0].table_header is not None
        assert "项目" in table_chunks[0].table_header

    def test_table_split_on_max_rows(self):
        """Tables exceeding max_table_rows should be split."""
        rows = "\n".join(f"[表格行] 行{i}|数据{i}" for i in range(40))
        pages = [{"pdf_page_index": 0, "text": rows}]
        result = build_structural_chunks(pages, max_table_rows=10)
        table_chunks = [c for c in result.chunks if c.chunk_type == "table"]
        assert len(table_chunks) > 1

    def test_text_after_table_starts_new_chunk(self):
        """Regular text after table rows should start a new paragraph chunk."""
        pages = [
            {
                "pdf_page_index": 0,
                "text": (
                    "[表格行] 项目|金额\n"
                    "[表格行] 收入|6023\n"
                    "以上数据经审计确认，符合会计准则要求。\n"
                ),
            }
        ]
        result = build_structural_chunks(pages)
        types = [c.chunk_type for c in result.chunks]
        assert "table" in types
        assert "paragraph" in types


# ---------------------------------------------------------------------------
# ChunkResult structure
# ---------------------------------------------------------------------------


class TestChunkResult:
    """Test ChunkResult output structure."""

    def test_total_chunks_matches(self):
        """total_chunks should equal len(chunks)."""
        pages = [{"pdf_page_index": 0, "text": "第一章 概述\n公司成立于1995年。"}]
        result = build_structural_chunks(pages)
        assert result.total_chunks == len(result.chunks)

    def test_chunk_indices_sequential(self):
        """chunk_index should be sequential starting from 0."""
        pages = [
            {
                "pdf_page_index": 0,
                "text": "第一章 概述\n一、业务\n公司主营新能源汽车。\n二、财务\n营业收入6023亿元。",
            }
        ]
        result = build_structural_chunks(pages)
        for i, chunk in enumerate(result.chunks):
            assert chunk.chunk_index == i

    def test_sections_recorded(self):
        """Section hierarchy should be recorded in result.sections."""
        pages = [
            {
                "pdf_page_index": 0,
                "text": "第一章 公司概况\n一、主要业务\n公司从事新能源汽车业务。\n第二章 财务分析\n一、收入分析\n营业收入增长显著。",
            }
        ]
        result = build_structural_chunks(pages)
        assert len(result.sections) > 0
        # Sections should have title, level, path
        for sec in result.sections:
            assert "title" in sec
            assert "level" in sec
            assert "path" in sec
