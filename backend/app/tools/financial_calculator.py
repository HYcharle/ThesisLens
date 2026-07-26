"""Financial calculator tool - deterministic calculations with no model involvement."""

import uuid
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.tools.registry import BaseTool


class FinancialCalculatorInput(BaseModel):
    """Input parameters for financial calculations."""

    operation: Literal[
        "yoy_growth",
        "cagr",
        "gross_margin",
        "net_margin",
        "current_ratio",
        "quick_ratio",
        "debt_ratio",
        "ocf_to_profit",
        "interest_coverage",
        "unit_convert",
    ] = Field(description="The calculation operation to perform")
    params: dict = Field(description="Operation-specific parameters as key-value pairs")


# Formula definitions for each operation
OPERATIONS = {
    "yoy_growth": {
        "formula": "(current - previous) / |previous| * 100",
        "required_params": ["current", "previous"],
        "unit": "%",
    },
    "cagr": {
        "formula": "(end_value / start_value) ^ (1 / years) - 1",
        "required_params": ["start_value", "end_value", "years"],
        "unit": "%",
    },
    "gross_margin": {
        "formula": "(revenue - cost_of_goods) / revenue * 100",
        "required_params": ["revenue", "cost_of_goods"],
        "unit": "%",
    },
    "net_margin": {
        "formula": "net_profit / revenue * 100",
        "required_params": ["net_profit", "revenue"],
        "unit": "%",
    },
    "current_ratio": {
        "formula": "current_assets / current_liabilities",
        "required_params": ["current_assets", "current_liabilities"],
        "unit": "ratio",
    },
    "quick_ratio": {
        "formula": "(current_assets - inventory) / current_liabilities",
        "required_params": ["current_assets", "inventory", "current_liabilities"],
        "unit": "ratio",
    },
    "debt_ratio": {
        "formula": "total_liabilities / total_assets * 100",
        "required_params": ["total_liabilities", "total_assets"],
        "unit": "%",
    },
    "ocf_to_profit": {
        "formula": "operating_cash_flow / net_profit",
        "required_params": ["operating_cash_flow", "net_profit"],
        "unit": "ratio",
    },
    "interest_coverage": {
        "formula": "ebit / interest_expense",
        "required_params": ["ebit", "interest_expense"],
        "unit": "ratio",
    },
    "unit_convert": {
        "formula": "value * factor",
        "required_params": ["value", "from_unit", "to_unit"],
        "unit": "converted",
    },
}

# Unit conversion factors (to base unit: yuan)
UNIT_FACTORS = {
    "yuan": 1.0,
    "wan_yuan": 10_000.0,
    "yi_yuan": 100_000_000.0,
    "thousand": 1_000.0,
    "million": 1_000_000.0,
    "billion": 1_000_000_000.0,
    "percent": 0.01,
}


class FinancialCalculatorTool(BaseTool):
    """Perform deterministic financial calculations. No model calls involved."""

    name = "financial_calculator"
    description = (
        "Perform deterministic financial calculations: YoY growth, CAGR, margins, "
        "ratios, and unit conversions. Returns the formula, steps, and numeric result. "
        "No AI model is involved - purely mathematical computation."
    )
    parameters = FinancialCalculatorInput

    async def execute(self, params: FinancialCalculatorInput, workspace_id: str, **kwargs: Any) -> dict:
        operation = params.operation
        calc_params = params.params

        op_def = OPERATIONS.get(operation)
        if not op_def:
            return {"error": f"Unknown operation: {operation}"}

        # Validate required params
        missing = [p for p in op_def["required_params"] if p not in calc_params]
        if missing:
            return {
                "error": f"Missing required parameters for '{operation}': {', '.join(missing)}",
                "required_params": op_def["required_params"],
            }

        # Perform calculation
        try:
            result = self._calculate(operation, calc_params)
        except (ValueError, ZeroDivisionError, TypeError) as e:
            return {"error": f"Calculation error: {e}", "operation": operation}

        # Save to database if session available
        db_session = kwargs.get("db_session")
        calc_id = str(uuid.uuid4())
        if db_session is not None:
            await self._save_calculation(db_session, calc_id, workspace_id, operation, calc_params, result)

        return {
            "operation": operation,
            "formula": op_def["formula"],
            "input_values": calc_params,
            "unit": result.get("unit", op_def["unit"]),
            "calculation_steps": result.get("steps", []),
            "result": result.get("display", ""),
            "numeric_result": result.get("numeric", 0.0),
        }

    def _calculate(self, operation: str, params: dict) -> dict:
        """Perform the actual calculation."""
        steps = []

        if operation == "yoy_growth":
            current = float(params["current"])
            previous = float(params["previous"])
            if previous == 0:
                raise ZeroDivisionError("Previous value is zero, cannot compute YoY growth")
            result = (current - previous) / abs(previous) * 100
            steps = [
                f"current = {current}",
                f"previous = {previous}",
                f"growth = ({current} - {previous}) / |{previous}| * 100",
                f"growth = {current - previous} / {abs(previous)} * 100",
                f"growth = {result:.4f}%",
            ]
            return {"numeric": round(result, 4), "display": f"{result:.2f}%", "unit": "%", "steps": steps}

        elif operation == "cagr":
            start = float(params["start_value"])
            end = float(params["end_value"])
            years = float(params["years"])
            if start <= 0 or years <= 0:
                raise ValueError("start_value must be > 0 and years must be > 0")
            result = ((end / start) ** (1 / years) - 1) * 100
            steps = [
                f"start_value = {start}",
                f"end_value = {end}",
                f"years = {years}",
                f"CAGR = ({end}/{start})^(1/{years}) - 1",
                f"CAGR = {(end/start):.6f}^{1/years:.6f} - 1",
                f"CAGR = {result:.4f}%",
            ]
            return {"numeric": round(result, 4), "display": f"{result:.2f}%", "unit": "%", "steps": steps}

        elif operation == "gross_margin":
            revenue = float(params["revenue"])
            cogs = float(params["cost_of_goods"])
            if revenue == 0:
                raise ZeroDivisionError("Revenue is zero")
            result = (revenue - cogs) / revenue * 100
            steps = [
                f"revenue = {revenue}",
                f"cost_of_goods = {cogs}",
                f"gross_profit = {revenue} - {cogs} = {revenue - cogs}",
                f"gross_margin = {revenue - cogs} / {revenue} * 100 = {result:.4f}%",
            ]
            return {"numeric": round(result, 4), "display": f"{result:.2f}%", "unit": "%", "steps": steps}

        elif operation == "net_margin":
            net_profit = float(params["net_profit"])
            revenue = float(params["revenue"])
            if revenue == 0:
                raise ZeroDivisionError("Revenue is zero")
            result = net_profit / revenue * 100
            steps = [
                f"net_profit = {net_profit}",
                f"revenue = {revenue}",
                f"net_margin = {net_profit} / {revenue} * 100 = {result:.4f}%",
            ]
            return {"numeric": round(result, 4), "display": f"{result:.2f}%", "unit": "%", "steps": steps}

        elif operation == "current_ratio":
            ca = float(params["current_assets"])
            cl = float(params["current_liabilities"])
            if cl == 0:
                raise ZeroDivisionError("Current liabilities is zero")
            result = ca / cl
            steps = [
                f"current_assets = {ca}",
                f"current_liabilities = {cl}",
                f"current_ratio = {ca} / {cl} = {result:.4f}",
            ]
            return {"numeric": round(result, 4), "display": f"{result:.4f}", "unit": "ratio", "steps": steps}

        elif operation == "quick_ratio":
            ca = float(params["current_assets"])
            inv = float(params["inventory"])
            cl = float(params["current_liabilities"])
            if cl == 0:
                raise ZeroDivisionError("Current liabilities is zero")
            result = (ca - inv) / cl
            steps = [
                f"current_assets = {ca}",
                f"inventory = {inv}",
                f"current_liabilities = {cl}",
                f"quick_assets = {ca} - {inv} = {ca - inv}",
                f"quick_ratio = {ca - inv} / {cl} = {result:.4f}",
            ]
            return {"numeric": round(result, 4), "display": f"{result:.4f}", "unit": "ratio", "steps": steps}

        elif operation == "debt_ratio":
            tl = float(params["total_liabilities"])
            ta = float(params["total_assets"])
            if ta == 0:
                raise ZeroDivisionError("Total assets is zero")
            result = tl / ta * 100
            steps = [
                f"total_liabilities = {tl}",
                f"total_assets = {ta}",
                f"debt_ratio = {tl} / {ta} * 100 = {result:.4f}%",
            ]
            return {"numeric": round(result, 4), "display": f"{result:.2f}%", "unit": "%", "steps": steps}

        elif operation == "ocf_to_profit":
            ocf = float(params["operating_cash_flow"])
            np_ = float(params["net_profit"])
            if np_ == 0:
                raise ZeroDivisionError("Net profit is zero")
            result = ocf / np_
            steps = [
                f"operating_cash_flow = {ocf}",
                f"net_profit = {np_}",
                f"ocf_to_profit = {ocf} / {np_} = {result:.4f}",
            ]
            return {"numeric": round(result, 4), "display": f"{result:.4f}", "unit": "ratio", "steps": steps}

        elif operation == "interest_coverage":
            ebit = float(params["ebit"])
            interest = float(params["interest_expense"])
            if interest == 0:
                raise ZeroDivisionError("Interest expense is zero")
            result = ebit / interest
            steps = [
                f"ebit = {ebit}",
                f"interest_expense = {interest}",
                f"interest_coverage = {ebit} / {interest} = {result:.4f}",
            ]
            return {"numeric": round(result, 4), "display": f"{result:.4f}", "unit": "ratio", "steps": steps}

        elif operation == "unit_convert":
            value = float(params["value"])
            from_unit = params["from_unit"]
            to_unit = params["to_unit"]

            from_factor = UNIT_FACTORS.get(from_unit)
            to_factor = UNIT_FACTORS.get(to_unit)

            if from_factor is None:
                raise ValueError(f"Unknown unit: {from_unit}. Available: {list(UNIT_FACTORS.keys())}")
            if to_factor is None:
                raise ValueError(f"Unknown unit: {to_unit}. Available: {list(UNIT_FACTORS.keys())}")

            # Convert: value in from_unit -> base -> to_unit
            base_value = value * from_factor
            result = base_value / to_factor
            steps = [
                f"value = {value} {from_unit}",
                f"base_value = {value} * {from_factor} = {base_value} (in base unit)",
                f"result = {base_value} / {to_factor} = {result} {to_unit}",
            ]
            return {"numeric": result, "display": f"{result} {to_unit}", "unit": to_unit, "steps": steps}

        raise ValueError(f"Unsupported operation: {operation}")

    async def _save_calculation(
        self, db_session: Any, calc_id: str, workspace_id: str,
        operation: str, params: dict, result: dict
    ) -> None:
        """Save calculation record to database."""
        try:
            import json

            from sqlalchemy import text

            await db_session.execute(
                text("""
                    INSERT INTO calculations (id, workspace_id, operation, params, result, numeric_result, created_at)
                    VALUES (:id, :workspace_id, :operation, :params, :result, :numeric_result, :created_at)
                """),
                {
                    "id": calc_id,
                    "workspace_id": workspace_id,
                    "operation": operation,
                    "params": json.dumps(params, ensure_ascii=False),
                    "result": result.get("display", ""),
                    "numeric_result": result.get("numeric", 0.0),
                    "created_at": datetime.now(timezone.utc),
                },
            )
            await db_session.commit()
        except Exception:
            # Non-critical: don't fail the tool if logging fails
            pass
