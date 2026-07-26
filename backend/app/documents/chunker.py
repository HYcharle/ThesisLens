"""Structural chunker: recovers heading hierarchy and splits documents into chunks.

Preserves Chinese heading detection (第X章, 一、, （一）, 1., etc.) and
section path tracking. Each chunk gets: text, section_path, start_page,
end_page, chunk_type, token_count.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Heading patterns for Chinese financial/legal documents
# ---------------------------------------------------------------------------

HEADING_PATTERNS: list[tuple[re.Pattern, int]] = [
    # 第X章/节/条
    (re.compile(r"^(第[一二三四五六七八九十百千]+[章节条])\s*(.{0,40})$"), 1),
    # 一、二、三、... (top-level numbered sections)
    (re.compile(r"^([一二三四五六七八九十]+、)\s*(.{0,40})$"), 2),
    # （一）（二）... or (一)(二)...
    (re.compile(r"^[（(]([一二三四五六七八九十]+)[）)]\s*(.{0,40})$"), 3),
    # 1. 2. 3. or 1、2、3、
    (re.compile(r"^(\d{1,3})[、.．]\s*(.{0,50})$"), 4),
    # 1.1 1.2 or 1.1.1
    (re.compile(r"^(\d{1,3}(?:\.\d{1,3}){1,2})\s*(.{0,50})$"), 4),
    # [标题] marker from parser output
    (re.compile(r"^\[标题\]\s*(.{0,60})$"), 0),
]

TABLE_ROW_RE = re.compile(r"^\[表格行\]\s*")
CLAUSE_RE = re.compile(r"^第[一二三四五六七八九十百千]+条")

# Maximum characters per paragraph chunk before forced split
MAX_PARAGRAPH_CHARS = 800
# Maximum rows per table chunk before forced split
MAX_TABLE_ROWS = 30


@dataclass
class Chunk:
    """A structural chunk extracted from a document."""

    text: str
    section_path: list[str] = field(default_factory=list)
    start_page: int = 0
    end_page: int = 0
    chunk_type: str = "text"  # text, table, heading, clause
    token_count: int = 0
    chunk_index: int = 0
    table_header: list[str] | None = None


@dataclass
class ChunkResult:
    """Result of structural chunking."""

    chunks: list[Chunk] = field(default_factory=list)
    sections: list[dict[str, Any]] = field(default_factory=list)
    total_chunks: int = 0


def _estimate_token_count(text: str) -> int:
    """Estimate token count for Chinese text.

    Uses a heuristic: ~1.5 tokens per CJK character, ~0.75 per ASCII word.
    """
    cjk_chars = len(re.findall(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]", text))
    ascii_words = len(re.findall(r"[a-zA-Z0-9]+", text))
    return int(cjk_chars * 1.5 + ascii_words * 1.3)


def _classify_line(line: str) -> tuple[str, int, str]:
    """Classify a line as heading/table/clause/text.

    Returns:
        (line_type, heading_level, cleaned_text)
    """
    stripped = line.strip()
    if not stripped:
        return ("empty", 0, "")

    if TABLE_ROW_RE.match(stripped):
        return ("table_row", 0, TABLE_ROW_RE.sub("", stripped))

    if stripped.startswith("[标题]"):
        text = stripped[4:].strip()
        return ("heading", 2, text)

    for pattern, level in HEADING_PATTERNS:
        m = pattern.match(stripped)
        if m:
            text = m.group(0) if level == 0 else stripped
            return ("heading", level, text)

    if CLAUSE_RE.match(stripped):
        return ("clause", 3, stripped)

    return ("text", 0, stripped)


def _split_table_cells(row_text: str) -> list[str]:
    """Split a table row into cells by pipe delimiter."""
    return [c.strip() for c in row_text.split("|") if c.strip()]


def build_structural_chunks(
    pages: list[dict[str, Any]],
    *,
    max_paragraph_chars: int = MAX_PARAGRAPH_CHARS,
    max_table_rows: int = MAX_TABLE_ROWS,
) -> ChunkResult:
    """Build structural chunks from a list of page-level parsed data.

    Each page dict should have: pdf_page_index (int), text (str).
    Re-splits by structure, preserving page provenance and heading hierarchy.

    Args:
        pages: List of page dicts with 'pdf_page_index' and 'text' keys.
        max_paragraph_chars: Maximum chars before splitting a paragraph chunk.
        max_table_rows: Maximum rows before splitting a table chunk.

    Returns:
        ChunkResult with chunks and section hierarchy.
    """
    # Flatten all lines with page tracking
    lines_with_page: list[tuple[int, str]] = []
    for page_data in pages:
        page_no = page_data.get("pdf_page_index", 0)
        text = page_data.get("text", "")
        for line in text.splitlines():
            if line.strip():
                lines_with_page.append((page_no, line))

    # Build structural segments
    segments: list[dict[str, Any]] = []
    section_stack: list[str] = []  # heading hierarchy
    section_records: list[dict[str, Any]] = []  # for section tree
    current_segment: dict[str, Any] | None = None
    current_table_header: list[str] = []
    in_table = False

    def flush_segment() -> None:
        nonlocal current_segment
        if current_segment and current_segment["lines"]:
            current_segment["text"] = "\n".join(current_segment["lines"])
            current_segment["section_path"] = list(section_stack)
            segments.append(current_segment)
        current_segment = None

    for page_no, line in lines_with_page:
        line_type, level, cleaned = _classify_line(line)

        if line_type == "empty":
            continue

        if line_type == "heading":
            flush_segment()
            # Update section stack: trim to parent level
            if level > 0:
                while len(section_stack) >= level:
                    section_stack.pop()
                section_stack.append(cleaned)
                # Record section for hierarchy
                section_records.append({
                    "title": cleaned,
                    "level": level,
                    "path": "/".join(section_stack),
                    "start_page": page_no,
                })
            current_segment = {
                "type": "heading",
                "start_page": page_no,
                "end_page": page_no,
                "lines": [cleaned],
                "level": level,
            }
            flush_segment()
            in_table = False
            continue

        if line_type == "table_row":
            if not in_table:
                # Start new table segment
                flush_segment()
                cells = _split_table_cells(cleaned)
                current_table_header = cells
                current_segment = {
                    "type": "table",
                    "start_page": page_no,
                    "end_page": page_no,
                    "lines": [cleaned],
                    "table_header": cells,
                }
                in_table = True
            else:
                # Continue existing table
                if current_segment is None:
                    current_segment = {
                        "type": "table",
                        "start_page": page_no,
                        "end_page": page_no,
                        "lines": [],
                        "table_header": current_table_header,
                    }
                current_segment["lines"].append(cleaned)
                current_segment["end_page"] = page_no
                # Split very long tables
                if len(current_segment["lines"]) > max_table_rows:
                    flush_segment()
                    in_table = False
            continue

        if line_type == "clause":
            flush_segment()
            in_table = False
            current_segment = {
                "type": "clause",
                "start_page": page_no,
                "end_page": page_no,
                "lines": [cleaned],
            }
            continue

        # Regular text
        if in_table:
            # Short text after table rows is likely table continuation
            if len(cleaned) <= 30 and not re.search(r"[。！？；]$", cleaned):
                if current_segment:
                    current_segment["lines"][-1] += " " + cleaned
                continue
            else:
                flush_segment()
                in_table = False

        if current_segment is None or current_segment["type"] != "paragraph":
            flush_segment()
            current_segment = {
                "type": "paragraph",
                "start_page": page_no,
                "end_page": page_no,
                "lines": [],
            }
        current_segment["lines"].append(cleaned)
        current_segment["end_page"] = page_no

        # Split long paragraphs
        total_len = sum(len(l) for l in current_segment["lines"])
        if total_len > max_paragraph_chars:
            flush_segment()
            current_segment = {
                "type": "paragraph",
                "start_page": page_no,
                "end_page": page_no,
                "lines": [],
            }

    flush_segment()

    # Build Chunk objects with indices and token counts
    chunks: list[Chunk] = []
    for i, seg in enumerate(segments):
        text = seg["text"]
        chunk = Chunk(
            text=text,
            section_path=seg.get("section_path", []),
            start_page=seg.get("start_page", 0),
            end_page=seg.get("end_page", 0),
            chunk_type=seg["type"],
            token_count=_estimate_token_count(text),
            chunk_index=i,
            table_header=seg.get("table_header"),
        )
        chunks.append(chunk)

    # Close section end pages
    for j, sec in enumerate(section_records):
        # Find the next section at same or higher level to determine end
        end_page = pages[-1].get("pdf_page_index", 0) if pages else 0
        for k in range(j + 1, len(section_records)):
            if section_records[k]["level"] <= sec["level"]:
                end_page = section_records[k]["start_page"]
                break
        sec["end_page"] = end_page

    return ChunkResult(
        chunks=chunks,
        sections=section_records,
        total_chunks=len(chunks),
    )
