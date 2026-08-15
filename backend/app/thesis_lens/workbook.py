"""Workbook-only knowledge base for ThesisLens.

The workbook is deliberately treated as a closed world. URLs found in cells are
metadata only and are never fetched. This module does not walk the project tree
or consult the existing document/index pipeline.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
import re
from typing import Any, Iterable

from openpyxl import load_workbook
from openpyxl.utils import get_column_letter, range_boundaries


REQUIRED_SHEETS = (
    "使用说明",
    "研报目录",
    "隆基核心材料",
    "InfoLink价格",
    "行业资料",
    "同行对比",
    "下载清单",
    "来源与限制",
)
NON_EVIDENCE_SHEETS = {"使用说明", "下载清单", "来源与限制"}
RESEARCH_DATE = date(2023, 11, 30)
VALIDATION_START = date(2023, 12, 1)
VALIDATION_END = date(2025, 5, 31)


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return str(value).strip()


def _date(value: Any) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    raw = _text(value)
    if not raw:
        return None
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y.%m.%d", "%Y-%m", "%Y/%m"):
        try:
            return datetime.strptime(raw[:10], fmt).date()
        except ValueError:
            continue
    match = re.search(r"(20\d{2})[-年](\d{1,2})", raw)
    if match:
        try:
            return date(int(match.group(1)), int(match.group(2)), 1)
        except ValueError:
            return None
    return None


def _json_value(value: Any) -> Any:
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return value


@dataclass(frozen=True)
class Cell:
    address: str
    value: Any
    displayed_value: Any
    formula: str | None = None

    def as_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["value"] = _json_value(result["value"])
        result["displayed_value"] = _json_value(result["displayed_value"])
        return result


@dataclass(frozen=True)
class WorkbookRow:
    sheet: str
    row: int
    cell_range: str
    values: dict[str, Any]
    cells: tuple[Cell, ...]
    stage: str | None = None
    priority: str | None = None
    observed_date: date | None = None
    source_type: str = "workbook"
    evidence_eligible: bool = True

    @property
    def evidence_id(self) -> str:
        return f"{self.sheet}:{self.cell_range}"

    @property
    def text(self) -> str:
        return " | ".join(f"{key}: {_text(value)}" for key, value in self.values.items() if _text(value))

    def as_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "sheet": self.sheet,
            "row": self.row,
            "cell_range": self.cell_range,
            "values": {key: _json_value(value) for key, value in self.values.items()},
            "cells": [cell.as_dict() for cell in self.cells],
            "stage": self.stage,
            "priority": self.priority,
            "observed_date": self.observed_date.isoformat() if self.observed_date else None,
            "source_type": self.source_type,
            "evidence_eligible": self.evidence_eligible,
            "url_accessed": False,
            "text": self.text,
        }


class WorkbookKnowledgeBase:
    """Read and index one XLSX file without external retrieval."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._rows: list[WorkbookRow] = []
        self._cells: dict[str, Cell] = {}
        self._headers: dict[str, dict[str, int]] = {}
        self._dimensions: dict[str, tuple[int, int]] = {}
        self.loaded = False
        self.load_error: str | None = None
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            self.load_error = f"工作簿不存在：{self.path}"
            return
        if self.path.suffix.lower() != ".xlsx":
            self.load_error = "ThesisLens 只接受 .xlsx 工作簿"
            return
        try:
            formula_wb = load_workbook(self.path, data_only=False, read_only=False)
            value_wb = load_workbook(self.path, data_only=True, read_only=False)
            try:
                missing = [sheet for sheet in REQUIRED_SHEETS if sheet not in formula_wb.sheetnames]
                if missing:
                    self.load_error = f"工作簿缺少必需工作表：{', '.join(missing)}"
                    return
                for sheet_name in formula_wb.sheetnames:
                    formula_ws = formula_wb[sheet_name]
                    value_ws = value_wb[sheet_name]
                    max_row = formula_ws.max_row or 0
                    max_col = formula_ws.max_column or 0
                    self._dimensions[sheet_name] = (max_row, max_col)
                    for row_index in range(1, max_row + 1):
                        for col_index in range(1, max_col + 1):
                            formula_cell = formula_ws.cell(row_index, col_index)
                            value_cell = value_ws.cell(row_index, col_index)
                            if formula_cell.value is None and value_cell.value is None:
                                continue
                            address = f"{get_column_letter(col_index)}{row_index}"
                            cell = Cell(
                                address=address,
                                value=formula_cell.value,
                                displayed_value=value_cell.value,
                                formula=formula_cell.value if isinstance(formula_cell.value, str) and formula_cell.value.startswith("=") else None,
                            )
                            self._cells[f"{sheet_name}!{address}"] = cell
                    self._parse_sheet(sheet_name, formula_ws, value_ws)
                self.loaded = True
            finally:
                formula_wb.close()
                value_wb.close()
        except Exception as exc:  # pragma: no cover - error is surfaced to API
            self.load_error = f"工作簿解析失败：{exc}"

    def _find_header_row(self, sheet_name: str, ws: Any) -> int | None:
        preferred = {
            "研报目录": 4,
            "隆基核心材料": 4,
            "InfoLink价格": 4,
            "行业资料": 4,
            "同行对比": 4,
            "下载清单": 4,
            "来源与限制": 4,
        }.get(sheet_name)
        if preferred and ws.max_row >= preferred:
            return preferred
        for row_index in range(1, (ws.max_row or 0) + 1):
            values = [_text(ws.cell(row_index, col).value) for col in range(1, (ws.max_column or 0) + 1)]
            joined = "|".join(values)
            if "发布" in joined and ("阶段" in joined or "材料" in joined):
                return row_index
        return None

    def _parse_sheet(self, sheet_name: str, formula_ws: Any, value_ws: Any) -> None:
        header_row = self._find_header_row(sheet_name, formula_ws)
        if not header_row:
            return
        # The peer comparison sheet has a second, display-only comparison block
        # in columns K:N with a duplicate "年度" header. The auditable source
        # table is the first block A:I; keep that block intact instead of
        # allowing the duplicate header to overwrite the annual field.
        if sheet_name == "同行对比":
            headers = {
                _text(formula_ws.cell(header_row, col).value): col
                for col in range(1, 10)
                if _text(formula_ws.cell(header_row, col).value)
            }
        else:
            headers = {}
            for col in range(1, (formula_ws.max_column or 0) + 1):
                label = _text(formula_ws.cell(header_row, col).value)
                if label:
                    headers[label] = col
        self._headers[sheet_name] = headers
        for row_index in range(header_row + 1, (formula_ws.max_row or 0) + 1):
            row_cells: list[Cell] = []
            values: dict[str, Any] = {}
            has_value = False
            for label, col in headers.items():
                formula_cell = formula_ws.cell(row_index, col)
                value_cell = value_ws.cell(row_index, col)
                if formula_cell.value is not None or value_cell.value is not None:
                    has_value = True
                address = f"{get_column_letter(col)}{row_index}"
                cell = self._cells.get(f"{sheet_name}!{address}") or Cell(
                    address=address,
                    value=formula_cell.value,
                    displayed_value=value_cell.value,
                    formula=formula_cell.value if isinstance(formula_cell.value, str) and formula_cell.value.startswith("=") else None,
                )
                row_cells.append(cell)
                values[label] = value_cell.value if value_cell.value is not None else formula_cell.value
            if not has_value:
                continue
            stage = _text(values.get("阶段")) or None
            observed_date = _date(values.get("发布日期")) or _date(values.get("观察日期"))
            if sheet_name == "同行对比":
                # Annual 2023/2024 values were not known at the 2023-11-30 cut-off.
                observed_date = date(int(_text(values.get("年度"))), 12, 31) if _text(values.get("年度")).isdigit() else None
                stage = "初始证据" if observed_date and observed_date <= date(2022, 12, 31) else "验证证据"
            if sheet_name == "InfoLink价格" and stage is None:
                stage = "初始证据" if (observed_date and observed_date <= RESEARCH_DATE) else "验证证据"
            source_type = "workbook"
            evidence_eligible = sheet_name not in NON_EVIDENCE_SHEETS
            if sheet_name == "研报目录":
                source_type = "券商外部观点"
            elif sheet_name == "同行对比":
                source_type = "同行财务对比"
            elif sheet_name == "InfoLink价格":
                source_type = "行业价格观察点"
            elif sheet_name == "行业资料":
                source_type = "行业资料"
            self._rows.append(
                WorkbookRow(
                    sheet=sheet_name,
                    row=row_index,
                    cell_range=f"A{row_index}:{get_column_letter(formula_ws.max_column or 1)}{row_index}",
                    values=values,
                    cells=tuple(row_cells),
                    stage=stage,
                    priority=_text(values.get("优先级")) or None,
                    observed_date=observed_date,
                    source_type=source_type,
                    evidence_eligible=evidence_eligible,
                )
            )

    @property
    def rows(self) -> list[WorkbookRow]:
        return list(self._rows)

    def rows_for(self, sheet: str | None = None, stage: str | None = None) -> list[WorkbookRow]:
        return [
            row
            for row in self._rows
            if row.evidence_eligible and (sheet is None or row.sheet == sheet) and (stage is None or row.stage == stage)
        ]

    def search(self, query: str, stage: str | None = None, sheet: str | None = None, limit: int = 20) -> list[WorkbookRow]:
        terms = [term.lower() for term in re.split(r"\s+|[,，、]", query.strip()) if term]
        candidates = self.rows_for(sheet=sheet, stage=stage)
        scored: list[tuple[int, WorkbookRow]] = []
        for row in candidates:
            haystack = row.text.lower()
            score = sum(1 for term in terms if term in haystack)
            if score:
                scored.append((score, row))
        scored.sort(key=lambda item: (-item[0], item[1].observed_date or date.min, item[1].row))
        return [row for _, row in scored[:limit]]

    def validate_reference(self, sheet: str, cell_range: str, expected_stage: str | None = None, quote: str | None = None) -> dict[str, Any]:
        result: dict[str, Any] = {
            "sheet_exists": sheet in self._dimensions,
            "range_exists": False,
            "quote_found": None if not quote else False,
            "stage_matches": None,
            "valid": False,
        }
        if sheet not in self._dimensions:
            return result
        try:
            min_col, min_row, max_col, max_row = range_boundaries(cell_range)
        except ValueError:
            return result
        sheet_max_row, sheet_max_col = self._dimensions[sheet]
        result["range_exists"] = 1 <= min_row <= max_row <= sheet_max_row and 1 <= min_col <= max_col <= sheet_max_col
        if quote:
            quoted = quote.lower()
            content = " ".join(
                _text(self._cells.get(f"{sheet}!{get_column_letter(col)}{row}").displayed_value)
                for row in range(min_row, max_row + 1)
                for col in range(min_col, max_col + 1)
                if self._cells.get(f"{sheet}!{get_column_letter(col)}{row}")
            ).lower()
            result["quote_found"] = quoted in content
        matching_rows = [row for row in self._rows if row.sheet == sheet and row.row >= min_row and row.row <= max_row]
        if expected_stage is not None:
            result["stage_matches"] = bool(matching_rows) and all(row.stage == expected_stage for row in matching_rows)
        checks = [result["sheet_exists"], result["range_exists"]]
        if quote is not None:
            checks.append(result["quote_found"])
        if expected_stage is not None:
            checks.append(result["stage_matches"])
        result["valid"] = all(checks)
        return result

    def overview(self) -> dict[str, Any]:
        sheet_rows = {sheet: sum(1 for row in self._rows if row.sheet == sheet) for sheet in REQUIRED_SHEETS}
        initial = len(self.rows_for(stage="初始证据"))
        validation = len(self.rows_for(stage="验证证据"))
        return {
            "workbook": self.path.name,
            "workbook_path": str(self.path),
            "loaded": self.loaded,
            "load_error": self.load_error,
            "sheets": list(self._dimensions),
            "required_sheets": list(REQUIRED_SHEETS),
            "sheet_rows": sheet_rows,
            "initial_evidence_count": initial,
            "validation_evidence_count": validation,
            "non_evidence_sheets": sorted(NON_EVIDENCE_SHEETS),
            "research_date": RESEARCH_DATE.isoformat(),
            "validation_start": VALIDATION_START.isoformat(),
            "validation_end": VALIDATION_END.isoformat(),
            "rules": [
                "只读取当前工作簿，不访问 URL，不读取其他文件",
                "研报目录只作为券商外部观点，不直接作为公司事实",
                "下载清单只作为任务计划，不作为事实证据",
                "初始证据与验证证据严格分开",
                "引用必须包含 Sheet 和单元格范围",
            ],
        }

    def export_rows(self, rows: Iterable[WorkbookRow]) -> list[dict[str, Any]]:
        return [row.as_dict() for row in rows]
