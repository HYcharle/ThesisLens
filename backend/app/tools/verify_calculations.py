"""Verify calculations tool - re-execute calculations and verify correctness."""

from typing import Any

from pydantic import BaseModel, Field

from app.tools.registry import BaseTool


class CalculationItem(BaseModel):
    """A single calculation to verify."""

    metric_name: str = Field(description="Name of the metric being calculated")
    formula: str = Field(description="Formula used (e.g. '(current - previous) / previous * 100')")
    input_values: dict = Field(description="Input values used in the calculation")
    result: float | str = Field(description="Claimed result of the calculation")
    entity: str | None = Field(default=None, description="Entity name for context")
    year: int | None = Field(default=None, description="Year for context")
    unit: str | None = Field(default=None, description="Unit of the result")


class VerifyCalculationsInput(BaseModel):
    """Input parameters for calculation verification."""

    calculations: list[CalculationItem] = Field(description="List of calculations to verify", min_length=1)


class VerifyCalculationsTool(BaseTool):
    """Verify calculations by re-executing them deterministically. No model calls."""

    name = "verify_calculations"
    description = (
        "Re-execute financial calculations to verify correctness. Checks input values, "
        "formula application, unit consistency, and result accuracy. "
        "Purely deterministic - no AI model involved."
    )
    parameters = VerifyCalculationsInput

    async def execute(self, params: VerifyCalculationsInput, workspace_id: str, **kwargs: Any) -> dict:
        results = []

        for idx, calc in enumerate(params.calculations):
            verification = self._verify_single(calc)
            verification["calc_index"] = idx
            results.append(verification)

        return {"results": results}

    def _verify_single(self, calc: CalculationItem) -> dict:
        """Verify a single calculation."""
        issues = []

        # Try to parse and re-execute the formula
        expected_result = None
        formula_correct = True
        result_correct = True
        input_correct = True
        unit_correct = True

        # Validate inputs are numeric where expected
        numeric_inputs = {}
        for key, value in calc.input_values.items():
            if isinstance(value, (int, float)):
                numeric_inputs[key] = float(value)
            elif isinstance(value, str):
                try:
                    numeric_inputs[key] = float(value.replace(",", ""))
                except ValueError:
                    issues.append(f"Input '{key}' is not numeric: {value}")
                    input_correct = False

        # Attempt to re-execute based on formula pattern
        try:
            expected_result = self._recompute(calc.formula, numeric_inputs)
        except (ValueError, ZeroDivisionError, KeyError) as e:
            issues.append(f"Cannot re-execute formula: {e}")
            formula_correct = False
            expected_result = None

        # Compare results
        if expected_result is not None:
            try:
                claimed = float(calc.result) if isinstance(calc.result, str) else calc.result
                tolerance = abs(expected_result) * 0.001 + 0.0001  # 0.1% tolerance
                if abs(claimed - expected_result) > tolerance:
                    result_correct = False
                    issues.append(
                        f"Result mismatch: claimed {claimed}, expected {expected_result:.6f}"
                    )
            except (ValueError, TypeError):
                result_correct = False
                issues.append(f"Cannot parse claimed result: {calc.result}")

        # Unit consistency check
        if calc.unit:
            expected_unit = self._infer_unit(calc.formula)
            if expected_unit and calc.unit != expected_unit:
                unit_correct = False
                issues.append(f"Unit mismatch: claimed '{calc.unit}', expected '{expected_unit}'")

        return {
            "calc_index": 0,  # Will be overwritten
            "metric_name": calc.metric_name,
            "input_correct": input_correct,
            "formula_correct": formula_correct,
            "unit_correct": unit_correct,
            "result_correct": result_correct,
            "expected_result": round(expected_result, 6) if expected_result is not None else None,
            "claimed_result": calc.result,
            "issues": issues,
        }

    def _recompute(self, formula: str, inputs: dict) -> float:
        """Re-execute a formula with given inputs.

        Supports common financial formula patterns.
        """
        formula_lower = formula.lower().strip()

        # Pattern: (a - b) / b * 100 or (a - b) / |b| * 100 (YoY growth)
        if self._matches_pattern(formula_lower, ["current", "previous"]):
            current = inputs.get("current", 0)
            previous = inputs.get("previous", 0)
            if previous == 0:
                raise ZeroDivisionError("Division by zero: previous = 0")
            return (current - previous) / abs(previous) * 100

        # Pattern: (end / start) ^ (1/years) - 1 (CAGR)
        if self._matches_pattern(formula_lower, ["start_value", "end_value", "years"]):
            start = inputs.get("start_value", 0)
            end = inputs.get("end_value", 0)
            years = inputs.get("years", 1)
            if start <= 0 or years <= 0:
                raise ValueError("Invalid CAGR inputs")
            return ((end / start) ** (1 / years) - 1) * 100

        # Pattern: (a - b) / a * 100 (margin)
        if self._matches_pattern(formula_lower, ["revenue", "cost_of_goods"]):
            revenue = inputs.get("revenue", 0)
            cogs = inputs.get("cost_of_goods", 0)
            if revenue == 0:
                raise ZeroDivisionError("Revenue is zero")
            return (revenue - cogs) / revenue * 100

        # Pattern: a / b * 100 (net margin, debt ratio)
        if self._matches_pattern(formula_lower, ["net_profit", "revenue"]):
            np_ = inputs.get("net_profit", 0)
            rev = inputs.get("revenue", 0)
            if rev == 0:
                raise ZeroDivisionError("Revenue is zero")
            return np_ / rev * 100

        if self._matches_pattern(formula_lower, ["total_liabilities", "total_assets"]):
            tl = inputs.get("total_liabilities", 0)
            ta = inputs.get("total_assets", 0)
            if ta == 0:
                raise ZeroDivisionError("Total assets is zero")
            return tl / ta * 100

        # Pattern: a / b (ratios)
        if self._matches_pattern(formula_lower, ["current_assets", "current_liabilities"]):
            ca = inputs.get("current_assets", 0)
            cl = inputs.get("current_liabilities", 0)
            if cl == 0:
                raise ZeroDivisionError("Current liabilities is zero")
            if "inventory" in inputs:
                inv = inputs.get("inventory", 0)
                return (ca - inv) / cl
            return ca / cl

        if self._matches_pattern(formula_lower, ["operating_cash_flow", "net_profit"]):
            ocf = inputs.get("operating_cash_flow", 0)
            np_ = inputs.get("net_profit", 0)
            if np_ == 0:
                raise ZeroDivisionError("Net profit is zero")
            return ocf / np_

        if self._matches_pattern(formula_lower, ["ebit", "interest_expense"]):
            ebit = inputs.get("ebit", 0)
            interest = inputs.get("interest_expense", 0)
            if interest == 0:
                raise ZeroDivisionError("Interest expense is zero")
            return ebit / interest

        # Generic: try to evaluate simple arithmetic expression
        # Replace variable names with values
        expr = formula
        for key, value in sorted(inputs.items(), key=lambda x: -len(x[0])):
            expr = expr.replace(key, str(value))

        # Safe evaluation of arithmetic expressions
        try:
            # Only allow basic math operations
            import re
            if re.match(r'^[\d\s\+\-\*/\.\(\)\^\|]+$', expr):
                expr = expr.replace("^", "**")
                result = eval(expr)  # noqa: S307 - sanitized input
                return float(result)
        except Exception:
            pass

        raise ValueError(f"Cannot parse formula: {formula}")

    def _matches_pattern(self, formula: str, expected_keys: list[str]) -> bool:
        """Check if formula likely uses the given parameter names."""
        formula_lower = formula.lower()
        matches = sum(1 for key in expected_keys if key in formula_lower)
        return matches >= len(expected_keys) // 2 + 1

    def _infer_unit(self, formula: str) -> str | None:
        """Infer expected unit from formula."""
        formula_lower = formula.lower()
        if "* 100" in formula_lower or "*100" in formula_lower:
            return "%"
        if "/" in formula_lower and "* 100" not in formula_lower:
            return "ratio"
        return None
