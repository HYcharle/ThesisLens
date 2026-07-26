"""Tests for app.retrieval.numerical - financial numerical utilities."""

import pytest

from app.retrieval.numerical import (
    FinancialValue,
    compute_average,
    compute_cagr,
    compute_difference,
    compute_ratio,
    compute_sum,
    compute_yoy_growth,
    convert_unit,
    extract_financial_values,
    format_monetary,
    format_percentage,
    normalize_to_yuan,
    parse_number,
    parse_percentage,
)

# ---------------------------------------------------------------------------
# Unit normalization
# ---------------------------------------------------------------------------


class TestUnitNormalization:
    """Test normalize_to_yuan and convert_unit."""

    def test_wan_yuan_to_yuan(self):
        """万元 -> 元 conversion."""
        assert normalize_to_yuan(1.0, "万元") == 10_000.0

    def test_yi_yuan_to_yuan(self):
        """亿元 -> 元 conversion."""
        assert normalize_to_yuan(1.0, "亿元") == 100_000_000.0

    def test_qian_yuan_to_yuan(self):
        """千元 -> 元 conversion."""
        assert normalize_to_yuan(1.0, "千元") == 1_000.0

    def test_baiwan_yuan_to_yuan(self):
        """百万元 -> 元 conversion."""
        assert normalize_to_yuan(1.0, "百万元") == 1_000_000.0

    def test_yuan_to_yuan(self):
        """元 -> 元 (identity)."""
        assert normalize_to_yuan(123.45, "元") == 123.45

    def test_unknown_unit_returns_none(self):
        """Unknown unit should return None."""
        assert normalize_to_yuan(1.0, "美元") is None

    def test_convert_wan_to_yi(self):
        """万元 -> 亿元 conversion."""
        result = convert_unit(10000.0, "万元", "亿元")
        assert result == pytest.approx(1.0)

    def test_convert_yi_to_wan(self):
        """亿元 -> 万元 conversion."""
        result = convert_unit(1.0, "亿元", "万元")
        assert result == pytest.approx(10000.0)

    def test_convert_unknown_unit_returns_none(self):
        """Conversion with unknown unit should return None."""
        assert convert_unit(1.0, "万元", "英镑") is None
        assert convert_unit(1.0, "英镑", "万元") is None


# ---------------------------------------------------------------------------
# Number parsing
# ---------------------------------------------------------------------------


class TestParseNumber:
    """Test parse_number with various formats."""

    def test_simple_integer(self):
        assert parse_number("1234") == 1234.0

    def test_decimal(self):
        assert parse_number("1234.56") == 1234.56

    def test_comma_separated(self):
        assert parse_number("1,234,567.89") == 1234567.89

    def test_parentheses_negative(self):
        """Parenthesized numbers are negative (accounting convention)."""
        assert parse_number("(500)") == -500.0

    def test_chinese_parentheses_negative(self):
        """Chinese parentheses also indicate negative."""
        assert parse_number("（500）") == -500.0

    def test_percentage_suffix(self):
        """Trailing % should be stripped."""
        assert parse_number("12.5%") == 12.5

    def test_unit_suffix_stripped(self):
        """Trailing unit characters should be stripped."""
        assert parse_number("3.2亿元") == 3.2

    def test_empty_string(self):
        assert parse_number("") is None

    def test_non_numeric(self):
        assert parse_number("abc") is None


# ---------------------------------------------------------------------------
# Percentage parsing
# ---------------------------------------------------------------------------


class TestParsePercentage:
    """Test parse_percentage."""

    def test_simple_percentage(self):
        assert parse_percentage("12.5%") == 12.5

    def test_negative_percentage(self):
        assert parse_percentage("-5.1%") == -5.1

    def test_percentage_points(self):
        """增长X个百分点 should extract the number."""
        assert parse_percentage("增长3.2个百分点") == 3.2

    def test_no_percentage_returns_none(self):
        assert parse_percentage("没有百分比") is None

    def test_integer_percentage(self):
        assert parse_percentage("42%") == 42.0


# ---------------------------------------------------------------------------
# YoY growth calculation
# ---------------------------------------------------------------------------


class TestYoYGrowth:
    """Test compute_yoy_growth."""

    def test_positive_growth(self):
        """(150 - 120) / 120 * 100 = 25%."""
        result = compute_yoy_growth(150.0, 120.0)
        assert result == pytest.approx(25.0)

    def test_negative_growth(self):
        """(80 - 100) / 100 * 100 = -20%."""
        result = compute_yoy_growth(80.0, 100.0)
        assert result == pytest.approx(-20.0)

    def test_zero_previous_returns_none(self):
        """Division by zero should return None."""
        assert compute_yoy_growth(100.0, 0.0) is None

    def test_negative_previous(self):
        """Growth from negative base uses abs(previous)."""
        # (50 - (-100)) / |-100| * 100 = 150%
        result = compute_yoy_growth(50.0, -100.0)
        assert result == pytest.approx(150.0)

    def test_zero_growth(self):
        """Same value = 0% growth."""
        assert compute_yoy_growth(100.0, 100.0) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# CAGR calculation
# ---------------------------------------------------------------------------


class TestCAGR:
    """Test compute_cagr."""

    def test_basic_cagr(self):
        """100 -> 200 over 3 years: (200/100)^(1/3) - 1 ≈ 25.99%."""
        result = compute_cagr(100.0, 200.0, 3)
        assert result == pytest.approx(25.9921, rel=1e-3)

    def test_single_year_cagr(self):
        """1 year CAGR equals simple growth rate."""
        result = compute_cagr(100.0, 120.0, 1)
        assert result == pytest.approx(20.0)

    def test_zero_start_returns_none(self):
        """start_value <= 0 should return None."""
        assert compute_cagr(0.0, 100.0, 3) is None

    def test_negative_start_returns_none(self):
        assert compute_cagr(-100.0, 200.0, 3) is None

    def test_zero_years_returns_none(self):
        assert compute_cagr(100.0, 200.0, 0) is None

    def test_negative_end_returns_none(self):
        """end_value <= 0 should return None."""
        assert compute_cagr(100.0, -50.0, 3) is None

    def test_declining_cagr(self):
        """Declining value should produce negative CAGR."""
        result = compute_cagr(200.0, 100.0, 3)
        assert result < 0


# ---------------------------------------------------------------------------
# Financial ratios
# ---------------------------------------------------------------------------


class TestFinancialRatios:
    """Test compute_ratio and related functions."""

    def test_current_ratio(self):
        """current_assets / current_liabilities."""
        result = compute_ratio(200.0, 100.0)
        assert result == pytest.approx(200.0)  # As percentage

    def test_debt_ratio(self):
        """total_liabilities / total_assets * 100."""
        result = compute_ratio(60.0, 100.0)
        assert result == pytest.approx(60.0)

    def test_zero_denominator_returns_none(self):
        """Division by zero should return None."""
        assert compute_ratio(100.0, 0.0) is None

    def test_compute_difference(self):
        assert compute_difference(150.0, 100.0) == 50.0

    def test_compute_sum(self):
        assert compute_sum([10.0, 20.0, 30.0]) == 60.0

    def test_compute_average(self):
        assert compute_average([10.0, 20.0, 30.0]) == pytest.approx(20.0)

    def test_compute_average_empty(self):
        assert compute_average([]) is None


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_very_large_numbers(self):
        """Should handle very large financial values."""
        result = normalize_to_yuan(99999999.99, "亿元")
        assert result == pytest.approx(99999999.99 * 1e8)

    def test_very_small_numbers(self):
        """Should handle very small values."""
        result = normalize_to_yuan(0.0001, "万元")
        assert result == pytest.approx(1.0)

    def test_financial_value_to_yuan(self):
        """FinancialValue.to_yuan() should convert correctly."""
        fv = FinancialValue(value=5.0, unit="亿元")
        assert fv.to_yuan() == pytest.approx(500_000_000.0)

    def test_financial_value_non_monetary(self):
        """Non-monetary FinancialValue.to_yuan() should return None."""
        fv = FinancialValue(value=12.5, unit="%")
        assert fv.to_yuan() is None

    def test_financial_value_is_percentage(self):
        fv = FinancialValue(value=12.5, unit="%")
        assert fv.is_percentage is True
        assert fv.is_monetary is False

    def test_financial_value_is_monetary(self):
        fv = FinancialValue(value=100.0, unit="万元")
        assert fv.is_monetary is True
        assert fv.is_percentage is False


# ---------------------------------------------------------------------------
# Value extraction
# ---------------------------------------------------------------------------


class TestExtractFinancialValues:
    """Test extract_financial_values from text."""

    def test_extract_with_unit(self):
        """Should extract value with unit from Chinese text."""
        text = "公司营业收入为6023.15亿元"
        values = extract_financial_values(text)
        assert len(values) >= 1
        # Find the 6023.15 value
        found = [v for v in values if abs(v.value - 6023.15) < 0.01]
        assert len(found) >= 1
        assert found[0].unit == "亿元"

    def test_extract_percentage(self):
        """Should extract percentage values."""
        text = "同比增长42.04%"
        values = extract_financial_values(text)
        found = [v for v in values if abs(v.value - 42.04) < 0.01]
        assert len(found) >= 1

    def test_extract_with_year_context(self):
        """Should detect associated year."""
        text = "2023年营业收入为6023亿元"
        values = extract_financial_values(text)
        found = [v for v in values if v.year == "2023"]
        assert len(found) >= 1

    def test_extract_indicator(self):
        """Should detect financial indicator name."""
        text = "营业收入为6023亿元"
        values = extract_financial_values(text)
        found = [v for v in values if v.indicator == "营业收入"]
        assert len(found) >= 1

    def test_empty_text(self):
        """Empty text should return empty list."""
        assert extract_financial_values("") == []


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------


class TestFormatting:
    """Test format_monetary and format_percentage."""

    def test_format_monetary_wan(self):
        result = format_monetary(12_345_600.0, "万元")
        assert "万元" in result
        assert "1" in result  # Should contain the number

    def test_format_percentage(self):
        assert format_percentage(25.0) == "25.00%"

    def test_format_percentage_precision(self):
        assert format_percentage(33.333, precision=1) == "33.3%"
