"""Document parser supporting PDF, DOCX, XLSX, TXT, and HTML formats.

Extracts text per page, tracks pdf_page_index and printed_page_number,
and returns structured results with pages, text, and metadata.
"""

from __future__ import annotations

import logging
import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Regex to detect printed page numbers (e.g., "第 3 页", "- 12 -", "45")
PRINTED_PAGE_RE = re.compile(r"^(?:第?\s*)?[-—]?\s*(\d{1,4})\s*[-—]?(?:\s*页)?$")


@dataclass
class ParsedPage:
    """A single parsed page from a document."""

    pdf_page_index: int  # 0-based physical page index
    printed_page_number: str | None = None  # page number as printed on the page
    text: str = ""
    char_count: int = 0


@dataclass
class ParseResult:
    """Structured result from document parsing."""

    pages: list[ParsedPage] = field(default_factory=list)
    full_text: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    total_pages: int = 0
    parser_used: str = ""
    warnings: list[str] = field(default_factory=list)


def _detect_printed_page_number(text: str) -> str | None:
    """Detect a printed page number from the first or last lines of page text."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    candidates = []
    if lines:
        candidates.append(lines[0])
        candidates.append(lines[-1])
    for candidate in candidates:
        m = PRINTED_PAGE_RE.fullmatch(candidate)
        if m:
            return m.group(1)
    return None


def _normalize_space(text: str) -> str:
    """Normalize whitespace while preserving paragraph structure."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------------------------------------------------------------------------
# PDF Parser (pymupdf / fitz)
# ---------------------------------------------------------------------------


def parse_pdf(file_path: Path) -> ParseResult:
    """Parse a PDF document using pymupdf (fitz).

    Falls back to text extraction mode if layout mode is unavailable.
    Attempts OCR for scanned pages if pytesseract is available.
    """
    try:
        import fitz  # pymupdf
    except ImportError:
        raise ImportError(
            "pymupdf (fitz) is required for PDF parsing. Install with: pip install pymupdf"
        )

    result = ParseResult(parser_used="pymupdf")
    doc = fitz.open(str(file_path))
    result.total_pages = len(doc)
    result.metadata["page_count"] = len(doc)

    # Extract document-level metadata from PDF info dict
    pdf_meta = doc.metadata or {}
    if pdf_meta.get("title"):
        result.metadata["pdf_title"] = pdf_meta["title"]
    if pdf_meta.get("author"):
        result.metadata["pdf_author"] = pdf_meta["author"]
    if pdf_meta.get("creator"):
        result.metadata["pdf_creator"] = pdf_meta["creator"]

    ocr_available = _check_ocr_available()
    if not ocr_available:
        result.warnings.append(
            "OCR (pytesseract) not available. Scanned pages will have empty text."
        )
        logger.warning("OCR not available for document: %s", file_path.name)

    all_text_parts: list[str] = []

    for page_index in range(len(doc)):
        page = doc[page_index]
        text = ""

        try:
            # Try layout-preserving extraction first
            text = page.get_text("text") or ""
        except Exception as exc:
            logger.warning(
                "Text extraction failed for page %d of %s: %s",
                page_index, file_path.name, exc,
            )
            text = ""

        # If page has very little text, it might be scanned - try OCR
        if len(text.strip()) < 50 and ocr_available:
            text = _ocr_page(page) or text

        text = _normalize_space(text)
        printed_number = _detect_printed_page_number(text)

        parsed_page = ParsedPage(
            pdf_page_index=page_index,
            printed_page_number=printed_number,
            text=text,
            char_count=len(text),
        )
        result.pages.append(parsed_page)
        all_text_parts.append(text)

    doc.close()
    result.full_text = "\n\n".join(all_text_parts)
    return result


def _check_ocr_available() -> bool:
    """Check if OCR dependencies are available."""
    try:
        import pytesseract  # noqa: F401
        return True
    except ImportError:
        return False


def _ocr_page(page: Any) -> str | None:
    """Attempt OCR on a fitz page. Returns extracted text or None."""
    try:
        import io

        import pytesseract
        from PIL import Image

        pix = page.get_pixmap(dpi=200)
        img_data = pix.tobytes("png")
        image = Image.open(io.BytesIO(img_data))
        text = pytesseract.image_to_string(image, lang="chi_sim+eng")
        return text.strip() if text else None
    except Exception as exc:
        logger.warning("OCR failed for page: %s", exc)
        return None


# ---------------------------------------------------------------------------
# DOCX Parser (python-docx)
# ---------------------------------------------------------------------------


def parse_docx(file_path: Path) -> ParseResult:
    """Parse a DOCX document using python-docx.

    Extracts paragraphs and tables, treating the entire document as a
    single logical page (DOCX has no physical page boundaries).
    """
    try:
        from docx import Document as DocxDocument
    except ImportError:
        raise ImportError(
            "python-docx is required for DOCX parsing. Install with: pip install python-docx"
        )

    result = ParseResult(parser_used="python-docx")
    doc = DocxDocument(str(file_path))

    # Extract core properties
    core = doc.core_properties
    if core.title:
        result.metadata["docx_title"] = core.title
    if core.author:
        result.metadata["docx_author"] = core.author
    if core.created:
        result.metadata["docx_created"] = str(core.created)

    text_parts: list[str] = []

    # Extract paragraphs
    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            # Preserve heading style information
            style_name = (para.style.name or "").lower() if para.style else ""
            if "heading" in style_name or "标题" in style_name:
                text_parts.append(f"[标题] {text}")
            else:
                text_parts.append(text)

    # Extract tables
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            row_text = " | ".join(c for c in cells if c)
            if row_text:
                text_parts.append(f"[表格行] {row_text}")

    full_text = "\n".join(text_parts)
    result.full_text = full_text

    # DOCX is treated as a single page
    parsed_page = ParsedPage(
        pdf_page_index=0,
        printed_page_number=None,
        text=full_text,
        char_count=len(full_text),
    )
    result.pages.append(parsed_page)
    result.total_pages = 1

    return result


# ---------------------------------------------------------------------------
# XLSX Parser (openpyxl)
# ---------------------------------------------------------------------------


def parse_xlsx(file_path: Path) -> ParseResult:
    """Parse an XLSX spreadsheet using openpyxl.

    Each sheet becomes a page. Cell values are extracted row by row.
    """
    try:
        from openpyxl import load_workbook
    except ImportError:
        raise ImportError(
            "openpyxl is required for XLSX parsing. Install with: pip install openpyxl"
        )

    result = ParseResult(parser_used="openpyxl")
    wb = load_workbook(str(file_path), read_only=True, data_only=True)

    result.metadata["sheet_names"] = wb.sheetnames
    all_text_parts: list[str] = []

    for sheet_index, sheet_name in enumerate(wb.sheetnames):
        ws = wb[sheet_name]
        sheet_lines: list[str] = [f"[工作表: {sheet_name}]"]

        for row in ws.iter_rows(values_only=True):
            cells = [str(cell).strip() if cell is not None else "" for cell in row]
            # Skip completely empty rows
            if not any(cells):
                continue
            row_text = " | ".join(cells)
            sheet_lines.append(f"[表格行] {row_text}")

        sheet_text = "\n".join(sheet_lines)
        all_text_parts.append(sheet_text)

        parsed_page = ParsedPage(
            pdf_page_index=sheet_index,
            printed_page_number=None,
            text=sheet_text,
            char_count=len(sheet_text),
        )
        result.pages.append(parsed_page)

    wb.close()
    result.full_text = "\n\n".join(all_text_parts)
    result.total_pages = len(wb.sheetnames)

    return result


# ---------------------------------------------------------------------------
# TXT Parser
# ---------------------------------------------------------------------------


def parse_txt(file_path: Path) -> ParseResult:
    """Parse a plain text file with encoding detection.

    Tries utf-8-sig first, then gb18030 for Chinese documents.
    """
    result = ParseResult(parser_used="txt")
    raw = file_path.read_bytes()

    text = None
    for encoding in ("utf-8-sig", "gb18030", "utf-8"):
        try:
            text = raw.decode(encoding)
            result.metadata["encoding"] = encoding
            break
        except (UnicodeDecodeError, LookupError):
            continue

    if text is None:
        text = raw.decode("utf-8", errors="replace")
        result.metadata["encoding"] = "utf-8 (lossy)"
        result.warnings.append("Could not detect encoding; used lossy UTF-8 decoding.")

    text = _normalize_space(text)
    result.full_text = text

    parsed_page = ParsedPage(
        pdf_page_index=0,
        printed_page_number=None,
        text=text,
        char_count=len(text),
    )
    result.pages.append(parsed_page)
    result.total_pages = 1

    return result


def parse_csv(file_path: Path) -> ParseResult:
    """Parse a UTF-8/GB18030 CSV as structured research material."""
    result = ParseResult(parser_used="csv")
    raw = file_path.read_bytes()
    text = None
    for encoding in ("utf-8-sig", "gb18030", "utf-8"):
        try:
            text = raw.decode(encoding)
            result.metadata["encoding"] = encoding
            break
        except UnicodeDecodeError:
            continue
    text = text or raw.decode("utf-8", errors="replace")
    rows = list(csv.reader(text.splitlines()))
    lines = [" | ".join(cell.strip() for cell in row) for row in rows if any(cell.strip() for cell in row)]
    result.full_text = "\n".join(lines)
    result.pages = [ParsedPage(pdf_page_index=0, text=result.full_text, char_count=len(result.full_text))]
    result.total_pages = 1
    result.metadata["row_count"] = len(rows)
    if rows:
        headers = [cell.strip() or f"列{i + 1}" for i, cell in enumerate(rows[0])]
        result.metadata["structured_rows"] = [
            {
                "row_number": row_number,
                "values": {
                    headers[i]: (row[i].strip() if i < len(row) else "")
                    for i in range(len(headers))
                },
                "raw": " | ".join(cell.strip() for cell in row),
            }
            for row_number, row in enumerate(rows[1:], start=2)
            if any(cell.strip() for cell in row)
        ]
    return result


def parse_json(file_path: Path) -> ParseResult:
    """Parse JSON structured data while preserving an auditable text view."""
    result = ParseResult(parser_used="json")
    raw = file_path.read_bytes()
    text = None
    for encoding in ("utf-8-sig", "gb18030", "utf-8"):
        try:
            text = raw.decode(encoding)
            result.metadata["encoding"] = encoding
            break
        except UnicodeDecodeError:
            continue
    try:
        payload = json.loads(text or "")
        normalized = json.dumps(payload, ensure_ascii=False, indent=2)
    except (TypeError, ValueError):
        normalized = text or ""
        result.warnings.append("JSON 无法完整解析，已按文本保留，需研究员核验。")
    result.full_text = normalized
    result.pages = [ParsedPage(pdf_page_index=0, text=normalized, char_count=len(normalized))]
    result.total_pages = 1
    result.metadata["line_count"] = len(normalized.splitlines())
    return result


# ---------------------------------------------------------------------------
# HTML Parser
# ---------------------------------------------------------------------------


def parse_html(file_path: Path) -> ParseResult:
    """Parse an HTML file, stripping scripts/styles and extracting text."""
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        raise ImportError(
            "beautifulsoup4 is required for HTML parsing. Install with: pip install beautifulsoup4"
        )

    result = ParseResult(parser_used="beautifulsoup4")
    raw = file_path.read_bytes()

    # Try common encodings
    text_content = None
    for encoding in ("utf-8-sig", "gb18030", "utf-8"):
        try:
            text_content = raw.decode(encoding)
            break
        except (UnicodeDecodeError, LookupError):
            continue
    if text_content is None:
        text_content = raw.decode("utf-8", errors="replace")

    soup = BeautifulSoup(text_content, "html.parser")

    # Extract title
    title_tag = soup.find("title")
    if title_tag and title_tag.string:
        result.metadata["html_title"] = title_tag.string.strip()

    # Remove non-content elements
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header"]):
        tag.decompose()

    text = soup.get_text("\n")
    text = _normalize_space(text)
    result.full_text = text

    parsed_page = ParsedPage(
        pdf_page_index=0,
        printed_page_number=None,
        text=text,
        char_count=len(text),
    )
    result.pages.append(parsed_page)
    result.total_pages = 1

    return result


# ---------------------------------------------------------------------------
# Image Parser (OCR via pytesseract, optional)
# ---------------------------------------------------------------------------


def parse_image(file_path: Path) -> ParseResult:
    """Parse an image file. Attempts OCR text extraction if pytesseract is available.

    Images without extractable text still parse successfully with a placeholder,
    so uploads (e.g. pasted screenshots) don't end up in 'failed' status.
    """
    result = ParseResult(parser_used="image")
    text = ""

    try:
        from PIL import Image

        image = Image.open(str(file_path))
        result.metadata["image_size"] = f"{image.width}x{image.height}"
        result.metadata["image_mode"] = image.mode

        if _check_ocr_available():
            try:
                import pytesseract

                text = pytesseract.image_to_string(image, lang="chi_sim+eng") or ""
                text = _normalize_space(text)
            except Exception as exc:
                logger.warning("OCR failed for image %s: %s", file_path.name, exc)
                result.warnings.append(f"OCR failed: {exc}")
        else:
            result.warnings.append("OCR (pytesseract) not available; image stored without text.")
        image.close()
    except Exception as exc:
        logger.warning("Image open failed for %s: %s", file_path.name, exc)
        result.warnings.append(f"Image could not be opened: {exc}")

    if not text:
        text = f"[图片文件: {file_path.name}]"

    result.full_text = text
    result.pages.append(
        ParsedPage(
            pdf_page_index=0,
            printed_page_number=None,
            text=text,
            char_count=len(text),
        )
    )
    result.total_pages = 1
    return result


# ---------------------------------------------------------------------------
# Unified entry point
# ---------------------------------------------------------------------------

PARSER_REGISTRY: dict[str, Any] = {
    ".pdf": parse_pdf,
    ".docx": parse_docx,
    ".xlsx": parse_xlsx,
    ".txt": parse_txt,
    ".csv": parse_csv,
    ".json": parse_json,
    ".html": parse_html,
    ".htm": parse_html,
    ".png": parse_image,
    ".jpg": parse_image,
    ".jpeg": parse_image,
    ".gif": parse_image,
    ".webp": parse_image,
}


def parse_document(file_path: Path) -> ParseResult:
    """Parse a document based on its file extension.

    Args:
        file_path: Path to the document file.

    Returns:
        ParseResult with pages, full text, and metadata.

    Raises:
        ValueError: If the file extension is not supported.
        FileNotFoundError: If the file does not exist.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")

    suffix = file_path.suffix.lower()
    parser_fn = PARSER_REGISTRY.get(suffix)
    if parser_fn is None:
        raise ValueError(
            f"Unsupported file format: '{suffix}'. "
            f"Supported: {', '.join(sorted(PARSER_REGISTRY.keys()))}"
        )

    logger.info("Parsing document: %s (format: %s)", file_path.name, suffix)
    result = parser_fn(file_path)
    result.metadata["filename"] = file_path.name
    result.metadata["file_size"] = file_path.stat().st_size
    result.metadata["suffix"] = suffix

    logger.info(
        "Parsed %s: %d pages, %d chars",
        file_path.name, result.total_pages, len(result.full_text),
    )
    return result
