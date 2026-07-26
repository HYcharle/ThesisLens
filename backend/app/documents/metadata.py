"""Metadata extraction from financial documents.

Extracts: document title, type, entity_name, report_year, publish_date,
doc_category, currency, amount_unit using regex patterns tuned for
Chinese financial documents.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class DocumentMetadata:
    """Extracted metadata for a financial document."""

    title: str = ""
    doc_type: str = ""  # pdf, docx, xlsx, txt, html
    entity_name: str = ""
    report_year: int | None = None
    publish_date: str = ""
    doc_category: str = ""  # financial_report, regulation, contract, research, insurance
    currency: str = ""
    amount_unit: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Regex patterns for Chinese financial document metadata
# ---------------------------------------------------------------------------

# Entity name patterns (company/institution names)
ENTITY_PATTERNS = [
    # Explicit labels
    re.compile(r"(?:公司名称|企业名称|发行人|借款人|投保人|被保险人|甲方|委托方)[:：\s]*([^\s,，。；;]{2,30}(?:公司|集团|银行|保险|证券|基金|有限|股份))"),
    # Title-embedded entity (e.g., "中国平安2024年年度报告")
    re.compile(r"([\u4e00-\u9fff]{2,20}(?:公司|集团|银行|保险|证券|基金))\s*(?:\d{4}\s*年)?(?:度)?(?:年度|半年度|季度)?(?:报告|年报)"),
    # Stock/bond issuer
    re.compile(r"(?:证券简称|股票简称|债券简称)[:：\s]*([\u4e00-\u9fff]{2,20})"),
]

# Report year patterns
YEAR_PATTERNS = [
    re.compile(r"(\d{4})\s*年\s*(?:度)?(?:年度|半年度|第[一二三四]季度)?(?:报告|年报|财务报告)"),
    re.compile(r"(?:报告期|会计年度|财务年度)[:：\s]*(\d{4})"),
    re.compile(r"(\d{4})\s*[-/年]\s*(?:\d{1,2}\s*[-/月])?\s*(?:\d{1,2}\s*日?)?\s*(?:至|到|—|[-~])\s*(?:\d{4}\s*[-/年]?\s*)?\d{1,2}\s*[-/月]\s*\d{1,2}"),
    re.compile(r"(?:19|20)\d{2}"),  # fallback: any 4-digit year
]

# Publish date patterns
DATE_PATTERNS = [
    re.compile(r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日"),
    re.compile(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})"),
    re.compile(r"(?:发布日期|披露日期|签署日期|报告日期)[:：\s]*(\d{4}[-/年]\d{1,2}[-/月]\d{1,2})"),
]

# Document category patterns
CATEGORY_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"(?:年度报告|年报|半年度报告|季度报告|财务报告|审计报告)"), "financial_report"),
    (re.compile(r"(?:招股说明书|募集说明书|发行公告|上市公告)"), "prospectus"),
    (re.compile(r"(?:合同|协议|契约|条款|保单|保险合同|借款合同|担保合同)"), "contract"),
    (re.compile(r"(?:管理办法|规定|通知|细则|条例|法规|监管|指引|准则|办法)"), "regulation"),
    (re.compile(r"(?:研究报告|分析报告|评级报告|尽调报告|调研报告)"), "research"),
    (re.compile(r"(?:保险条款|理赔|承保|保单|保费|赔付)"), "insurance"),
    (re.compile(r"(?:债券|可转债|公司债|企业债|中期票据|短融)"), "bond"),
]

# Currency patterns
CURRENCY_PATTERNS = [
    (re.compile(r"(?:人民币|RMB|CNY|元)"), "CNY"),
    (re.compile(r"(?:美元|USD|US\$|\$)"), "USD"),
    (re.compile(r"(?:欧元|EUR|€)"), "EUR"),
    (re.compile(r"(?:港币|港元|HKD|HK\$)"), "HKD"),
    (re.compile(r"(?:英镑|GBP|£)"), "GBP"),
    (re.compile(r"(?:日元|JPY|¥)"), "JPY"),
]

# Amount unit patterns
UNIT_PATTERNS = [
    (re.compile(r"(?:单位[:：]\s*)?(?:人民币)?亿元"), "亿元"),
    (re.compile(r"(?:单位[:：]\s*)?(?:人民币)?万元"), "万元"),
    (re.compile(r"(?:单位[:：]\s*)?(?:人民币)?百万元"), "百万元"),
    (re.compile(r"(?:单位[:：]\s*)?(?:人民币)?千元"), "千元"),
    (re.compile(r"(?:单位[:：]\s*)?(?:人民币)?元(?![/每])"), "元"),
]

# Title extraction patterns
TITLE_PATTERNS = [
    # Explicit title markers
    re.compile(r"(?:标题|文件标题|文档标题|报告名称)[:：\s]*(.{4,100})"),
    # Common financial document title formats
    re.compile(r"^([\u4e00-\u9fff]{2,30}(?:公司|集团|银行|保险|证券)?\s*(?:\d{4}\s*年)?(?:度)?(?:年度|半年度|第[一二三四]季度)?(?:报告|年报|财务报告|审计报告|公告))", re.MULTILINE),
    re.compile(r"^([\u4e00-\u9fff]{2,50}(?:合同|协议|条款|办法|规定|通知|细则|条例))", re.MULTILINE),
    re.compile(r"^([\u4e00-\u9fff]{2,50}(?:说明书|计划书|方案))", re.MULTILINE),
]


def extract_metadata(
    text: str,
    *,
    filename: str = "",
    parse_metadata: dict[str, Any] | None = None,
) -> DocumentMetadata:
    """Extract metadata from document text and auxiliary sources.

    Args:
        text: Full document text (or first N characters for efficiency).
        filename: Original filename for fallback title extraction.
        parse_metadata: Metadata dict from the parser (PDF properties, etc.).

    Returns:
        DocumentMetadata with all extractable fields populated.
    """
    meta = DocumentMetadata()
    parse_metadata = parse_metadata or {}

    # Use first 5000 chars for pattern matching (metadata is usually at the top)
    head_text = text[:5000] if text else ""

    # --- Title ---
    meta.title = _extract_title(head_text, filename, parse_metadata)

    # --- Entity name ---
    meta.entity_name = _extract_entity(head_text, filename)

    # --- Report year ---
    meta.report_year = _extract_year(head_text, filename)

    # --- Publish date ---
    meta.publish_date = _extract_date(head_text)

    # --- Document category ---
    meta.doc_category = _extract_category(head_text, filename)

    # --- Currency ---
    meta.currency = _extract_currency(head_text)

    # --- Amount unit ---
    meta.amount_unit = _extract_unit(head_text)

    # --- Doc type from filename ---
    if filename:
        suffix = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
        if suffix in ("pdf", "docx", "xlsx", "txt", "html", "htm"):
            meta.doc_type = suffix if suffix != "htm" else "html"

    return meta


def _extract_title(text: str, filename: str, parse_metadata: dict[str, Any]) -> str:
    """Extract document title from text, PDF metadata, or filename."""
    # Try PDF/DOCX metadata first
    for key in ("pdf_title", "docx_title", "html_title"):
        val = parse_metadata.get(key, "")
        if val and len(val) >= 4:
            return val.strip()

    # Try text patterns
    for pattern in TITLE_PATTERNS:
        m = pattern.search(text)
        if m:
            title = m.group(1).strip()
            if len(title) >= 4:
                return title

    # Fallback: use filename without extension
    if filename:
        name = re.sub(r"\.[^.]+$", "", filename)
        # Clean up common filename artifacts
        name = re.sub(r"[_\-]+", " ", name).strip()
        if len(name) >= 2:
            return name

    return ""


def _extract_entity(text: str, filename: str) -> str:
    """Extract entity (company/institution) name."""
    for pattern in ENTITY_PATTERNS:
        m = pattern.search(text)
        if m:
            entity = m.group(1).strip()
            if len(entity) >= 2:
                return entity

    # Try filename
    if filename:
        for pattern in ENTITY_PATTERNS:
            m = pattern.search(filename)
            if m:
                return m.group(1).strip()

    return ""


def _extract_year(text: str, filename: str) -> int | None:
    """Extract report year."""
    # Try text patterns (most specific first)
    for pattern in YEAR_PATTERNS[:-1]:  # exclude the generic fallback
        m = pattern.search(text)
        if m:
            year_str = m.group(1)
            year = int(year_str)
            if 1990 <= year <= 2030:
                return year

    # Try filename
    if filename:
        m = re.search(r"((?:19|20)\d{2})", filename)
        if m:
            year = int(m.group(1))
            if 1990 <= year <= 2030:
                return year

    # Fallback: generic year in text (first reasonable one)
    for m in re.finditer(r"((?:19|20)\d{2})", text[:2000]):
        year = int(m.group(1))
        if 2000 <= year <= 2030:
            return year

    return None


def _extract_date(text: str) -> str:
    """Extract publish/disclosure date."""
    for pattern in DATE_PATTERNS:
        m = pattern.search(text)
        if m:
            groups = m.groups()
            if len(groups) == 3:
                # Normalized format: YYYY-MM-DD
                return f"{groups[0]}-{int(groups[1]):02d}-{int(groups[2]):02d}"
            elif len(groups) == 1:
                # Already formatted date string
                date_str = groups[0]
                date_str = date_str.replace("年", "-").replace("月", "-").replace("日", "")
                date_str = date_str.replace("/", "-")
                return date_str
    return ""


def _extract_category(text: str, filename: str) -> str:
    """Determine document category."""
    combined = f"{filename} {text[:3000]}"
    for pattern, category in CATEGORY_PATTERNS:
        if pattern.search(combined):
            return category
    return "other"


def _extract_currency(text: str) -> str:
    """Detect primary currency."""
    # Count occurrences to determine dominant currency
    counts: dict[str, int] = {}
    for pattern, currency in CURRENCY_PATTERNS:
        found = len(pattern.findall(text[:5000]))
        if found > 0:
            counts[currency] = found

    if counts:
        # Default to CNY for Chinese financial documents unless clearly foreign
        if "CNY" in counts:
            return "CNY"
        return max(counts, key=counts.get)  # type: ignore[arg-type]
    return "CNY"  # default for Chinese documents


def _extract_unit(text: str) -> str:
    """Detect the primary amount unit."""
    for pattern, unit in UNIT_PATTERNS:
        if pattern.search(text[:5000]):
            return unit
    return ""
