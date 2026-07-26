"""Financial numerical utilities for FinScope.

Unit normalization (万元/亿元/百万), percentage parsing, financial metric
calculation (YoY growth, CAGR, ratios). All computation is deterministic
and explainable - no model calls.

Usage:
    from app.retrieval.numerical import (
        parse_number, normalize_to_yuan, compute_yoy_growth,
        compute_cagr, extract_financial_values,
    )

    value = parse_number("1,234.56万元")  # 1234.56
    normalized = normalize_to_yuan(1234.56, "万元")  # 12345600.0
    growth = compute_yoy_growth(150.0, 120.0)  # 25.0 (%)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# --- Number Parsing ---

# Number pattern: handles commas, decimals, percentages, parentheses for negatives
NUMBER_RE = re.compile(
    r"(-?\(?\d[\d,]*(?:\.\d+)?\)?)"
    r"\s*(%|百分点|元|万元|亿元|千元|百万元|股|倍|天|年|个月|月|日|次|人|件|项|户|笔|家|条|工作日)?"
)

YEAR_RE = re.compile(r"(?:19|20)\d{2}")

# Unit conversion factors to base unit (元)
UNIT_FACTORS: dict[str, float] = {
    "元": 1.0,
    "千元": 1_000.0,
    "万元": 10_000.0,
    "百万元": 1_000_000.0,
    "亿元": 100_000_000.0,
}

# Percentage-related units
PERCENT_UNITS = {"%", "百分点"}


@dataclass
class FinancialValue:
    """A parsed financial value with context."""

    value: float
    unit: str = ""
    raw: str = ""
    context: str = ""
    position: int = 0
    year: str | None = None
    indicator: str | None = None

    @property
    def is_percentage(self) -> bool:
        return self.unit in PERCENT_UNITS

    @property
    def is_monetary(self) -> bool:
        return self.unit in UNIT_FACTORS

    def to_yuan(self) -> float | None:
        """Convert to base unit (元) if monetary."""
        if not self.is_monetary:
            return None
        return self.value * UNIT_FACTORS[self.unit]

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "unit": self.unit,
            "raw": self.raw,
            "context": self.context,
            "position": self.position,
            "year": self.year,
            "indicator": self.indicator,
        }


@dataclass
class CalculationResult:
    """Result of a financial calculation."""

    calc_type: str  # growth_rate, cagr, ratio, difference, sum, comparison
    description: str
    result: float
    unit: str = ""
    inputs: dict[str, Any] = field(default_factory=dict)
    confidence: str = "medium"  # high, medium, low

    def to_dict(self) -> dict[str, Any]:
        return {
            "calc_type": self.calc_type,
            "description": self.description,
            "result": self.result,
            "unit": self.unit,
            "inputs": self.inputs,
            "confidence": self.confidence,
        }


# --- Core Parsing Functions ---


def parse_number(text: str) -> float | None:
    """Parse a number string handling commas, parentheses (negatives), percentages.

    Examples:
        parse_number("1,234.56") -> 1234.56
        parse_number("(500)") -> -500.0
        parse_number("12.5%") -> 12.5
        parse_number("3.2亿元") -> 3.2
    """
    text = text.strip()
    if not text:
        return None

    negative = False
    if (text.startswith("(") and text.endswith(")")) or (
        text.startswith("（") and text.endswith("）")
    ):
        negative = True
        text = text[1:-1]

    text = text.replace(",", "").replace("，", "")
    # Remove trailing unit characters
    text = re.sub(
        r"[%百分点元万元亿元千元百万元股倍天年个月月日次人件项户笔家条工作日]+$", "", text
    )
    text = text.strip()

    try:
        val = float(text)
        return -val if negative else val
    except ValueError:
        return None


def normalize_to_yuan(value: float, unit: str) -> float | None:
    """Convert a monetary value to base unit (元).

    Args:
        value: Numeric value.
        unit: Unit string (万元, 亿元, 千元, 百万元, 元).

    Returns:
        Value in 元, or None if unit is not recognized.
    """
    factor = UNIT_FACTORS.get(unit)
    if factor is None:
        return None
    return value * factor


def convert_unit(value: float, from_unit: str, to_unit: str) -> float | None:
    """Convert between monetary units.

    Args:
        value: Numeric value.
        from_unit: Source unit.
        to_unit: Target unit.

    Returns:
        Converted value, or None if either unit is not recognized.
    """
    from_factor = UNIT_FACTORS.get(from_unit)
    to_factor = UNIT_FACTORS.get(to_unit)
    if from_factor is None or to_factor is None:
        return None
    if to_factor == 0:
        return None
    return value * from_factor / to_factor


def parse_percentage(text: str) -> float | None:
    """Parse a percentage string.

    Examples:
        parse_percentage("12.5%") -> 12.5
        parse_percentage("增长3.2个百分点") -> 3.2
        parse_percentage("-5.1%") -> -5.1
    """
    m = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:%|个百分点|百分点)", text)
    if m:
        return float(m.group(1))
    return None


# --- Financial Calculations ---


def compute_yoy_growth(current: float, previous: float) -> float | None:
    """Compute year-over-year growth rate as percentage.

    Formula: (current - previous) / |previous| * 100

    Args:
        current: Current period value.
        previous: Previous period value.

    Returns:
        Growth rate in %, or None if previous is zero.
    """
    if previous == 0:
        return None
    return (current - previous) / abs(previous) * 100


def compute_cagr(
    start_value: float, end_value: float, num_years: int
) -> float | None:
    """Compute Compound Annual Growth Rate (CAGR).

    Formula: (end_value / start_value) ^ (1/num_years) - 1

    Args:
        start_value: Value at start of period.
        end_value: Value at end of period.
        num_years: Number of years in the period.

    Returns:
        CAGR as percentage, or None if inputs are invalid.
    """
    if start_value <= 0 or end_value <= 0 or num_years <= 0:
        return None
    ratio = end_value / start_value
    if ratio <= 0:
        return None
    cagr = (ratio ** (1.0 / num_years) - 1) * 100
    return cagr


def compute_ratio(numerator: float, denominator: float) -> float | None:
    """Compute ratio as percentage.

    Formula: numerator / denominator * 100

    Args:
        numerator: Numerator value.
        denominator: Denominator value.

    Returns:
        Ratio in %, or None if denominator is zero.
    """
    if denominator == 0:
        return None
    return numerator / denominator * 100


def compute_difference(a: float, b: float) -> float:
    """Compute difference: a - b."""
    return a - b


def compute_sum(values: list[float]) -> float:
    """Compute sum of values."""
    return sum(values)


def compute_average(values: list[float]) -> float | None:
    """Compute average of values."""
    if not values:
        return None
    return sum(values) / len(values)


# --- Value Extraction ---


def extract_financial_values(text: str) -> list[FinancialValue]:
    """Extract all numeric values with context from text.

    Returns list of FinancialValue with value, unit, raw text, context,
    and position information.
    """
    results: list[FinancialValue] = []

    for m in NUMBER_RE.finditer(text):
        raw = m.group(0)
        val = parse_number(m.group(1))
        unit = m.group(2) or ""
        if val is None:
            continue

        # Get surrounding context (40 chars before and after)
        start = max(0, m.start() - 40)
        end = min(len(text), m.end() + 40)
        context = text[start:end].replace("\n", " ").strip()

        # Try to detect associated year
        year = None
        year_context = text[max(0, m.start() - 60) : m.end() + 20]
        year_matches = YEAR_RE.findall(year_context)
        if year_matches:
            year = year_matches[-1]  # Nearest year before the number

        # Try to detect indicator name
        indicator = _detect_indicator(text, m.start())

        results.append(
            FinancialValue(
                value=val,
                unit=unit,
                raw=raw,
                context=context,
                position=m.start(),
                year=year,
                indicator=indicator,
            )
        )

    return results


def _detect_indicator(text: str, position: int) -> str | None:
    """Detect the financial indicator name associated with a number at position."""
    # Look backwards from the number for an indicator name
    preceding = text[max(0, position - 30) : position]

    # Known indicators
    known_indicators = [
        "营业收入", "营业总收入", "净利润", "归母净利润", "研发投入", "研发费用",
        "经营活动产生的现金流量净额", "毛利率", "净利率", "资产负债率",
        "总资产", "净资产", "每股收益", "现金分红", "股份回购",
        "发行金额", "注册资本", "利润总额", "营业利润", "营业成本",
        "现金价值", "保费收入", "票面利率",
    ]

    for indicator in known_indicators:
        if indicator in preceding:
            return indicator

    # Pattern-based: look for Chinese term ending before the number
    m = re.search(r"([\u4e00-\u9fff]{2,10}(?:收入|利润|现金|资产|负债|比例|金额|总额|净额|费用|成本|价值|保费|利率))\s*(?:为|是|达|约)?\s*$", preceding)
    if m:
        return m.group(1)

    return None


# --- Batch Analysis ---


def analyze_financial_text(
    text: str,
    query: str | None = None,
) -> list[CalculationResult]:
    """Analyze financial text and compute relevant metrics.

    Extracts values and attempts to compute growth rates, ratios,
    and comparisons based on available data.

    Args:
        text: Financial text to analyze.
        query: Optional query to guide which calculations to perform.

    Returns:
        List of CalculationResult with computed metrics.
    """
    values = extract_financial_values(text)
    if not values:
        return []

    results: list[CalculationResult] = []

    # Group values by indicator
    by_indicator: dict[str, list[FinancialValue]] = {}
    for v in values:
        if v.indicator:
            by_indicator.setdefault(v.indicator, []).append(v)

    # Compute YoY growth for indicators with multiple year values
    for indicator, vals in by_indicator.items():
        # Sort by year
        year_vals = [(v.year, v) for v in vals if v.year]
        year_vals.sort(key=lambda x: x[0])

        for i in range(1, len(year_vals)):
            prev_year, prev_val = year_vals[i - 1]
            curr_year, curr_val = year_vals[i]

            # Ensure same unit
            if prev_val.unit != curr_val.unit:
                continue

            growth = compute_yoy_growth(curr_val.value, prev_val.value)
            if growth is not None:
                results.append(
                    CalculationResult(
                        calc_type="growth_rate",
                        description=f"{indicator} {curr_year}年较{prev_year}年同比增长率",
                        result=round(growth, 2),
                        unit="%",
                        inputs={
                            "indicator": indicator,
                            "year_prev": prev_year,
                            "value_prev": prev_val.value,
                            "year_curr": curr_year,
                            "value_curr": curr_val.value,
                            "unit": curr_val.unit,
                        },
                        confidence="high",
                    )
                )

        # Compute CAGR if span > 1 year
        if len(year_vals) >= 3:
            first_year, first_val = year_vals[0]
            last_year, last_val = year_vals[-1]
            if first_val.unit == last_val.unit:
                num_years = int(last_year) - int(first_year)
                if num_years > 1:
                    cagr = compute_cagr(first_val.value, last_val.value, num_years)
                    if cagr is not None:
                        results.append(
                            CalculationResult(
                                calc_type="cagr",
                                description=f"{indicator} {first_year}-{last_year}年复合增长率",
                                result=round(cagr, 2),
                                unit="%",
                                inputs={
                                    "indicator": indicator,
                                    "start_year": first_year,
                                    "start_value": first_val.value,
                                    "end_year": last_year,
                                    "end_value": last_val.value,
                                    "num_years": num_years,
                                },
                                confidence="high",
                            )
                        )

    # Detect explicit growth/comparison statements in text
    growth_patterns = [
        (r"同比增长\s*(\d+(?:\.\d+)?)\s*%", "同比增长"),
        (r"同比下降\s*(\d+(?:\.\d+)?)\s*%", "同比下降"),
        (r"增长\s*(\d+(?:\.\d+)?)\s*%", "增长"),
        (r"下降\s*(\d+(?:\.\d+)?)\s*%", "下降"),
    ]
    for pattern, label in growth_patterns:
        for m in re.finditer(pattern, text):
            val = float(m.group(1))
            if "下降" in label:
                val = -val
            context_start = max(0, m.start() - 30)
            context = text[context_start : m.end() + 10]
            results.append(
                CalculationResult(
                    calc_type="stated_growth",
                    description=f"文中明确表述: {label} {abs(val)}%",
                    result=val,
                    unit="%",
                    inputs={"context": context, "label": label},
                    confidence="high",
                )
            )

    return results[:20]  # Limit output


# --- Unit Formatting ---


def format_monetary(value_yuan: float, target_unit: str = "万元") -> str:
    """Format a value in 元 to a human-readable string in target unit.

    Args:
        value_yuan: Value in base unit (元).
        target_unit: Target unit for display.

    Returns:
        Formatted string like "1,234.56万元".
    """
    factor = UNIT_FACTORS.get(target_unit, 1.0)
    converted = value_yuan / factor
    # Format with appropriate precision
    if abs(converted) >= 10000:
        formatted = f"{converted:,.0f}"
    elif abs(converted) >= 100:
        formatted = f"{converted:,.2f}"
    else:
        formatted = f"{converted:.4f}".rstrip("0").rstrip(".")
    return f"{formatted}{target_unit}"


def format_percentage(value: float, precision: int = 2) -> str:
    """Format a percentage value.

    Args:
        value: Percentage value (e.g., 25.0 for 25%).
        precision: Decimal places.

    Returns:
        Formatted string like "25.00%".
    """
    return f"{value:.{precision}f}%"


# --- Indicator Term Extraction ---


KNOWN_INDICATORS = [
    "营业收入", "营业总收入", "净利润", "归母净利润", "研发", "现金流",
    "经营活动", "投资活动", "筹资活动", "毛利率", "净利率", "资产负债率",
    "总资产", "净资产", "每股收益", "分红", "回购", "转股", "发行金额",
    "注册资本", "利润总额", "营业利润", "现金价值", "保费", "保险金",
    "等待期", "免赔额", "罚款", "票面利率", "信用评级",
]


def extract_indicator_terms(text: str) -> list[str]:
    """Extract likely financial indicator terms from text.

    Used for matching against table records and structured data.
    """
    terms: list[str] = []

    # Check known indicators
    for kw in KNOWN_INDICATORS:
        if kw in text:
            terms.append(kw)

    # Pattern-based extraction
    for m in re.finditer(
        r"[\u4e00-\u9fff]{2,8}(?:收入|利润|现金|资产|负债|比例|比率|金额|总额|净额|增速|增长率|费用|成本)",
        text,
    ):
        term = m.group(0)
        if term not in terms:
            terms.append(term)

    return terms if terms else [text[:10]]
