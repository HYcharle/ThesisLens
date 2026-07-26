"""Table extraction from parsed documents.

Migrates table detection and structuring logic for financial documents.
Output: table_name, headers, rows with cells (row_label, col_label, value,
numeric_value, unit).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Patterns for financial table parsing
# ---------------------------------------------------------------------------

# Year column detection
YEAR_RE = re.compile(r"(?:19|20)\d{2}")

# Numeric values with optional units
VALUE_RE = re.compile(
    r"(-?[\d,]+(?:\.\d+)?)\s*(%|元|万元|亿元|千元|百万元|股|倍|天|年|月|日|次|人|件|项)?"
)

# Common financial indicators for validation
INDICATOR_KEYWORDS = [
    "营业收入", "营业总收入", "营业成本", "净利润", "归母净利润",
    "归属于上市公司股东的净利润", "扣非净利润", "经营活动产生的现金流量净额",
    "投资活动产生的现金流量净额", "筹资活动产生的现金流量净额",
    "研发投入", "研发费用", "毛利率", "净利率", "资产负债率",
    "总资产", "总负债", "净资产", "每股收益", "基本每股收益",
    "加权平均净资产收益率", "现金分红", "每10股派发", "转股价格",
    "发行金额", "注册资本", "利润总额", "营业利润",
]

# Short but valid financial row labels
SHORT_VALID_INDICATORS = {
    "净利润", "总资产", "总负债", "净资产", "存货", "合计", "总计", "小计",
    "毛利率", "净利率", "保费", "罚款", "利息", "本金",
}

# Generic terms that are NOT valid indicators
GENERIC_INDICATORS = {
    "项目", "金额", "其他", "客户", "截至", "公司", "其中", "其中：",
    "序号", "日期", "时间", "名称", "类别", "代码", "编号", "年度", "月份",
}

# Metadata fields that should not be treated as indicators
METADATA_INDICATOR_RE = re.compile(
    r"(?:注册地址|办公地址|公司住所|住所|联系地址|邮政编码|邮编|联系电话|电话|传真|"
    r"电子邮箱|邮箱|网址|法定代表人|统一社会信用代码|身份证号|成立日期|登记日期|"
    r"证券代码|股票代码|债券代码|联系人|开户银行|银行账号)"
)


@dataclass
class TableCell:
    """A single cell in an extracted table."""

    row_label: str = ""
    col_label: str = ""
    value: str = ""
    numeric_value: float | None = None
    unit: str = ""
    row_index: int = 0
    col_index: int = 0


@dataclass
class ExtractedTable:
    """A structured table extracted from a document chunk."""

    table_name: str = ""
    headers: list[str] = field(default_factory=list)
    rows: list[list[TableCell]] = field(default_factory=list)
    cells: list[TableCell] = field(default_factory=list)
    page_index: int = 0
    section_path: str = ""
    chunk_index: int = 0
    row_count: int = 0
    col_count: int = 0
    raw_text: str = ""


def _is_valid_indicator(indicator: str) -> bool:
    """Validate whether a string is a meaningful financial indicator name.

    Rejects obvious table/header metadata while preserving short metrics.
    """
    normalized = re.sub(r"\s+", "", indicator.strip())
    # Strip leading numbering (一、, 1., etc.)
    normalized = re.sub(r"^[一二三四五六七八九十]+[、.．]", "", normalized)
    normalized = re.sub(r"^\d+(?:[.．]\d+)*[、.．]?", "", normalized)
    if not normalized:
        return False

    # Explicit financial terms always valid
    if any(keyword in normalized for keyword in INDICATOR_KEYWORDS):
        return True
    if normalized in SHORT_VALID_INDICATORS:
        return True

    cjk_count = len(re.findall(r"[\u4e00-\u9fff]", normalized))
    if cjk_count == 0:
        # Only retain standard financial acronyms
        return bool(re.fullmatch(r"(?:EBITDA|EBIT|ROE|ROA|EPS)", normalized, re.I))
    if cjk_count < 2:
        return False
    if normalized in GENERIC_INDICATORS:
        return False
    # Pure year patterns
    if re.fullmatch(r"(?:19|20)\d{2}(?:[-—至](?:19|20)\d{2})?", normalized):
        return False
    # Month patterns
    if re.fullmatch(r"\d{1,2}(?:月|月份)?", normalized):
        return False
    # Unit declarations
    if re.search(r"单位[:：].*(?:项目|金额|名称)$", normalized):
        return False
    # Contact/metadata fields
    if METADATA_INDICATOR_RE.search(normalized):
        return False
    # Overly long strings
    if len(normalized) > 80:
        return False

    # Rows dominated by digits/punctuation are usually dates or IDs
    non_cjk = len(re.findall(r"[^\u4e00-\u9fff]", normalized))
    if len(normalized) >= 6 and non_cjk / len(normalized) > 0.65:
        return False
    return True


def parse_number(text: str) -> float | None:
    """Parse a number string, handling commas and parentheses for negatives.

    Examples:
        "1,234.56" -> 1234.56
        "(1,234)" -> -1234.0
        "（567）" -> -567.0
    """
    text = text.strip()
    if not text:
        return None

    # Handle parentheses as negatives
    negative = False
    if (text.startswith("(") and text.endswith(")")) or (
        text.startswith("（") and text.endswith("）")
    ):
        negative = True
        text = text[1:-1]

    # Remove commas
    text = text.replace(",", "").replace("，", "")
    # Remove common unit suffixes for numeric parsing
    text = re.sub(r"[%元万元亿元千元百万元股倍天年月日次人件项]", "", text)

    try:
        val = float(text)
        return -val if negative else val
    except ValueError:
        return None


def _detect_year_columns(header_cells: list[str]) -> list[tuple[int, str]]:
    """Detect which columns contain year labels.

    Returns:
        List of (col_index, year_string) tuples.
    """
    year_cols = []
    for i, cell in enumerate(header_cells):
        years = YEAR_RE.findall(cell)
        if years:
            year_cols.append((i, years[0]))
    return year_cols


def _extract_unit(text: str) -> str:
    """Extract unit from a cell or context string."""
    units = re.findall(r"(千元|百万元|万元|亿元|元|%|股|倍)", text)
    return units[0] if units else ""


def _infer_table_name(section_path: str, headers: list[str]) -> str:
    """Infer a table name from section path or header content."""
    if section_path:
        # Use the last section in the path
        parts = section_path.split("/")
        return parts[-1] if parts else ""
    if headers:
        return " | ".join(headers[:3])
    return ""


def extract_table_from_chunk(
    chunk_text: str,
    *,
    chunk_index: int = 0,
    page_index: int = 0,
    section_path: str = "",
    table_header: list[str] | None = None,
    report_year: str = "",
) -> ExtractedTable | None:
    """Extract a structured table from a table-type chunk.

    Args:
        chunk_text: The raw text of the table chunk (pipe-delimited rows).
        chunk_index: Index of the source chunk.
        page_index: Page where the table appears.
        section_path: Section path string (e.g., "第三章/一、xxx").
        table_header: Pre-detected header cells, if available.
        report_year: Known report year for fallback column assignment.

    Returns:
        ExtractedTable or None if no valid table data found.
    """
    if not chunk_text:
        return None

    lines = chunk_text.splitlines()
    header = table_header or []
    data_start = 0

    # Detect header from first line if not provided
    if not header and lines:
        first_cells = [c.strip() for c in lines[0].split("|") if c.strip()]
        has_years = any(YEAR_RE.search(c) for c in first_cells)
        has_text = any(re.search(r"[\u4e00-\u9fff]{2,}", c) for c in first_cells)
        if has_years or (has_text and len(first_cells) >= 2):
            header = first_cells
            data_start = 1

    year_cols = _detect_year_columns(header) if header else []
    unit = _extract_unit(" ".join(header)) if header else ""

    # Fallback year assignment for standard annual report layout
    fallback_years: list[str] = []
    if not year_cols and report_year:
        try:
            ry = int(report_year)
            fallback_years = [str(ry), str(ry - 1), "", str(ry - 2)]
        except ValueError:
            pass

    # Parse data rows into cells
    all_cells: list[TableCell] = []
    rows: list[list[TableCell]] = []
    max_col = 0

    for line in lines[data_start:]:
        cells = [c.strip() for c in line.split("|") if c.strip()]
        if len(cells) < 2:
            continue

        # First cell is the row label (indicator name)
        row_label = cells[0]
        row_label = re.sub(r"^\[表格行\]\s*", "", row_label).strip()

        if not _is_valid_indicator(row_label):
            continue

        row_cells: list[TableCell] = []
        row_idx = len(rows)

        if year_cols:
            for col_idx, year in year_cols:
                if col_idx < len(cells):
                    val_text = cells[col_idx]
                    numeric_val = parse_number(val_text)
                    cell_unit = _extract_unit(val_text) or unit
                    col_label = header[col_idx] if col_idx < len(header) else year

                    cell = TableCell(
                        row_label=row_label,
                        col_label=col_label,
                        value=val_text,
                        numeric_value=numeric_val,
                        unit=cell_unit,
                        row_index=row_idx,
                        col_index=col_idx,
                    )
                    row_cells.append(cell)
                    all_cells.append(cell)
                    max_col = max(max_col, col_idx)
        else:
            # No explicit year columns - use positional assignment
            numeric_col_idx = 0
            for i, cell_text in enumerate(cells[1:], 1):
                numeric_val = parse_number(cell_text)
                if numeric_val is None:
                    continue

                col_label = header[i] if i < len(header) else f"col{i}"
                cell_unit = _extract_unit(cell_text) or unit

                # Determine year for this column
                year_match = YEAR_RE.search(col_label)
                if year_match:
                    year = year_match.group(0)
                elif numeric_col_idx < len(fallback_years):
                    year = fallback_years[numeric_col_idx]
                else:
                    year = ""

                # Skip percentage-change columns (small values with %)
                if "%" in cell_text and abs(numeric_val) < 200:
                    numeric_col_idx += 1
                    continue

                cell = TableCell(
                    row_label=row_label,
                    col_label=col_label if not year else f"{col_label}({year})" if col_label else year,
                    value=cell_text,
                    numeric_value=numeric_val,
                    unit=cell_unit,
                    row_index=row_idx,
                    col_index=i,
                )
                row_cells.append(cell)
                all_cells.append(cell)
                max_col = max(max_col, i)
                numeric_col_idx += 1

        if row_cells:
            rows.append(row_cells)

    if not all_cells:
        return None

    table_name = _infer_table_name(section_path, header)

    return ExtractedTable(
        table_name=table_name,
        headers=header,
        rows=rows,
        cells=all_cells,
        page_index=page_index,
        section_path=section_path,
        chunk_index=chunk_index,
        row_count=len(rows),
        col_count=max_col + 1 if max_col > 0 else len(header),
        raw_text=chunk_text,
    )


def extract_tables_from_chunks(
    chunks: list[dict[str, Any]],
    *,
    report_year: str = "",
) -> list[ExtractedTable]:
    """Extract all tables from a list of chunk dicts.

    Only processes chunks with chunk_type == 'table'.

    Args:
        chunks: List of chunk dicts with keys: text, chunk_type, chunk_index,
                start_page, section_path, table_header.
        report_year: Known report year for fallback column assignment.

    Returns:
        List of ExtractedTable objects.
    """
    tables: list[ExtractedTable] = []

    for chunk in chunks:
        if chunk.get("chunk_type") != "table":
            continue

        section_path_list = chunk.get("section_path", [])
        section_path_str = "/".join(section_path_list) if isinstance(section_path_list, list) else str(section_path_list)

        table = extract_table_from_chunk(
            chunk_text=chunk.get("text", ""),
            chunk_index=chunk.get("chunk_index", 0),
            page_index=chunk.get("start_page", 0),
            section_path=section_path_str,
            table_header=chunk.get("table_header"),
            report_year=report_year,
        )
        if table:
            tables.append(table)

    return tables
