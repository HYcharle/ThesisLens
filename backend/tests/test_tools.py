"""Tests for app.tools.registry and app.tools.financial_calculator."""

import asyncio
import time

import pytest
from pydantic import BaseModel, Field

from app.tools.financial_calculator import FinancialCalculatorTool
from app.tools.registry import BaseTool, ToolRegistry, truncate_result

# ---------------------------------------------------------------------------
# Helper: a simple test tool
# ---------------------------------------------------------------------------


class EchoInput(BaseModel):
    message: str = Field(description="Message to echo back")
    count: int = Field(default=1, ge=1, le=10, description="Repeat count")


class EchoTool(BaseTool):
    name = "echo"
    description = "Echoes a message back."
    parameters = EchoInput

    async def execute(self, params: EchoInput, workspace_id: str, **kwargs) -> dict:
        return {"echoed": params.message * params.count}


class SlowTool(BaseTool):
    name = "slow_tool"
    description = "A tool that takes a long time."
    parameters = EchoInput

    async def execute(self, params: EchoInput, workspace_id: str, **kwargs) -> dict:
        await asyncio.sleep(10)  # Simulate slow execution
        return {"result": "done"}


# ---------------------------------------------------------------------------
# ToolRegistry registration and listing
# ---------------------------------------------------------------------------


class TestToolRegistry:
    """Test ToolRegistry registration, listing, and retrieval."""

    def test_register_and_get(self):
        registry = ToolRegistry()
        tool = EchoTool()
        registry.register(tool)
        assert registry.get("echo") is tool

    def test_get_nonexistent_raises(self):
        registry = ToolRegistry()
        with pytest.raises(KeyError, match="not found"):
            registry.get("nonexistent")

    def test_list_tools_openai_format(self):
        registry = ToolRegistry()
        registry.register(EchoTool())
        schemas = registry.list_tools()
        assert len(schemas) == 1
        schema = schemas[0]
        assert schema["type"] == "function"
        assert schema["function"]["name"] == "echo"
        assert "parameters" in schema["function"]

    def test_register_overwrites(self):
        """Re-registering same name should overwrite."""
        registry = ToolRegistry()
        tool1 = EchoTool()
        tool2 = EchoTool()
        registry.register(tool1)
        registry.register(tool2)
        assert registry.get("echo") is tool2

    def test_multiple_tools(self):
        registry = ToolRegistry()
        registry.register(EchoTool())
        registry.register(FinancialCalculatorTool())
        schemas = registry.list_tools()
        assert len(schemas) == 2
        names = {s["function"]["name"] for s in schemas}
        assert names == {"echo", "financial_calculator"}


# ---------------------------------------------------------------------------
# Parameter validation
# ---------------------------------------------------------------------------


class TestParameterValidation:
    """Test Pydantic parameter validation during execution."""

    @pytest.mark.asyncio
    async def test_valid_params(self):
        registry = ToolRegistry()
        registry.register(EchoTool())
        result = await registry.execute("echo", {"message": "hello", "count": 2}, "ws1")
        assert result.success is True
        assert result.data["echoed"] == "hellohello"

    @pytest.mark.asyncio
    async def test_invalid_params_missing_required(self):
        registry = ToolRegistry()
        registry.register(EchoTool())
        result = await registry.execute("echo", {}, "ws1")
        assert result.success is False
        assert "validation failed" in result.error.lower() or "Parameter validation" in result.error

    @pytest.mark.asyncio
    async def test_invalid_params_wrong_type(self):
        registry = ToolRegistry()
        registry.register(EchoTool())
        result = await registry.execute("echo", {"message": 12345, "count": "abc"}, "ws1")
        # Pydantic may coerce 12345 to str, but "abc" for int should fail
        assert result.success is False

    @pytest.mark.asyncio
    async def test_invalid_params_out_of_range(self):
        registry = ToolRegistry()
        registry.register(EchoTool())
        # count has ge=1, le=10
        result = await registry.execute("echo", {"message": "hi", "count": 99}, "ws1")
        assert result.success is False

    @pytest.mark.asyncio
    async def test_nonexistent_tool(self):
        registry = ToolRegistry()
        result = await registry.execute("ghost_tool", {}, "ws1")
        assert result.success is False
        assert "not found" in result.error


# ---------------------------------------------------------------------------
# Financial calculator tool - all operations
# ---------------------------------------------------------------------------


class TestFinancialCalculator:
    """Test FinancialCalculatorTool operations."""

    @pytest.fixture
    def calc_registry(self):
        registry = ToolRegistry()
        registry.register(FinancialCalculatorTool())
        return registry

    @pytest.mark.asyncio
    async def test_yoy_growth(self, calc_registry):
        result = await calc_registry.execute(
            "financial_calculator",
            {"operation": "yoy_growth", "params": {"current": 150, "previous": 120}},
            "ws1",
        )
        assert result.success is True
        assert result.data["numeric_result"] == pytest.approx(25.0)
        assert result.data["unit"] == "%"

    @pytest.mark.asyncio
    async def test_cagr(self, calc_registry):
        result = await calc_registry.execute(
            "financial_calculator",
            {"operation": "cagr", "params": {"start_value": 100, "end_value": 200, "years": 3}},
            "ws1",
        )
        assert result.success is True
        assert result.data["numeric_result"] == pytest.approx(25.9921, rel=1e-3)

    @pytest.mark.asyncio
    async def test_gross_margin(self, calc_registry):
        result = await calc_registry.execute(
            "financial_calculator",
            {"operation": "gross_margin", "params": {"revenue": 1000, "cost_of_goods": 600}},
            "ws1",
        )
        assert result.success is True
        assert result.data["numeric_result"] == pytest.approx(40.0)

    @pytest.mark.asyncio
    async def test_net_margin(self, calc_registry):
        result = await calc_registry.execute(
            "financial_calculator",
            {"operation": "net_margin", "params": {"net_profit": 200, "revenue": 1000}},
            "ws1",
        )
        assert result.success is True
        assert result.data["numeric_result"] == pytest.approx(20.0)

    @pytest.mark.asyncio
    async def test_current_ratio(self, calc_registry):
        result = await calc_registry.execute(
            "financial_calculator",
            {"operation": "current_ratio", "params": {"current_assets": 500, "current_liabilities": 250}},
            "ws1",
        )
        assert result.success is True
        assert result.data["numeric_result"] == pytest.approx(2.0)

    @pytest.mark.asyncio
    async def test_quick_ratio(self, calc_registry):
        result = await calc_registry.execute(
            "financial_calculator",
            {"operation": "quick_ratio", "params": {"current_assets": 500, "inventory": 100, "current_liabilities": 200}},
            "ws1",
        )
        assert result.success is True
        assert result.data["numeric_result"] == pytest.approx(2.0)

    @pytest.mark.asyncio
    async def test_debt_ratio(self, calc_registry):
        result = await calc_registry.execute(
            "financial_calculator",
            {"operation": "debt_ratio", "params": {"total_liabilities": 600, "total_assets": 1000}},
            "ws1",
        )
        assert result.success is True
        assert result.data["numeric_result"] == pytest.approx(60.0)

    @pytest.mark.asyncio
    async def test_ocf_to_profit(self, calc_registry):
        result = await calc_registry.execute(
            "financial_calculator",
            {"operation": "ocf_to_profit", "params": {"operating_cash_flow": 300, "net_profit": 200}},
            "ws1",
        )
        assert result.success is True
        assert result.data["numeric_result"] == pytest.approx(1.5)

    @pytest.mark.asyncio
    async def test_interest_coverage(self, calc_registry):
        result = await calc_registry.execute(
            "financial_calculator",
            {"operation": "interest_coverage", "params": {"ebit": 500, "interest_expense": 50}},
            "ws1",
        )
        assert result.success is True
        assert result.data["numeric_result"] == pytest.approx(10.0)

    @pytest.mark.asyncio
    async def test_unit_convert(self, calc_registry):
        result = await calc_registry.execute(
            "financial_calculator",
            {"operation": "unit_convert", "params": {"value": 5, "from_unit": "yi_yuan", "to_unit": "wan_yuan"}},
            "ws1",
        )
        assert result.success is True
        assert result.data["numeric_result"] == pytest.approx(50000.0)

    @pytest.mark.asyncio
    async def test_division_by_zero(self, calc_registry):
        """YoY growth with previous=0 should return error."""
        result = await calc_registry.execute(
            "financial_calculator",
            {"operation": "yoy_growth", "params": {"current": 100, "previous": 0}},
            "ws1",
        )
        assert result.success is True  # Tool executes, returns error in data
        assert "error" in result.data

    @pytest.mark.asyncio
    async def test_missing_params(self, calc_registry):
        """Missing required params should return error."""
        result = await calc_registry.execute(
            "financial_calculator",
            {"operation": "cagr", "params": {"start_value": 100}},
            "ws1",
        )
        assert result.success is True  # Tool executes, returns error in data
        assert "error" in result.data
        assert "Missing" in result.data["error"] or "missing" in result.data["error"].lower()

    @pytest.mark.asyncio
    async def test_calculation_steps_included(self, calc_registry):
        """Result should include calculation_steps for transparency."""
        result = await calc_registry.execute(
            "financial_calculator",
            {"operation": "yoy_growth", "params": {"current": 150, "previous": 100}},
            "ws1",
        )
        assert result.success is True
        assert "calculation_steps" in result.data
        assert len(result.data["calculation_steps"]) > 0


# ---------------------------------------------------------------------------
# Duplicate call detection
# ---------------------------------------------------------------------------


class TestDuplicateDetection:
    """Test ToolRegistry duplicate call detection."""

    def test_first_call_not_duplicate(self):
        registry = ToolRegistry()
        assert registry.is_duplicate_call("echo", {"message": "hi"}) is False

    def test_same_call_is_duplicate(self):
        registry = ToolRegistry()
        registry._record_call("echo", {"message": "hi"})
        assert registry.is_duplicate_call("echo", {"message": "hi"}) is True

    def test_different_args_not_duplicate(self):
        registry = ToolRegistry()
        registry._record_call("echo", {"message": "hi"})
        assert registry.is_duplicate_call("echo", {"message": "bye"}) is False

    def test_different_tool_not_duplicate(self):
        registry = ToolRegistry()
        registry._record_call("echo", {"message": "hi"})
        assert registry.is_duplicate_call("other_tool", {"message": "hi"}) is False

    def test_expired_call_not_duplicate(self):
        """Calls older than window_seconds should not count."""
        registry = ToolRegistry()
        registry._record_call("echo", {"message": "hi"})
        # Manually age the record
        registry._recent_calls[0]["timestamp"] = time.time() - 60
        assert registry.is_duplicate_call("echo", {"message": "hi"}, window_seconds=30) is False


# ---------------------------------------------------------------------------
# Timeout enforcement
# ---------------------------------------------------------------------------


class TestTimeoutEnforcement:
    """Test tool execution timeout."""

    @pytest.mark.asyncio
    async def test_timeout_returns_error(self):
        registry = ToolRegistry()
        registry.register(SlowTool())
        result = await registry.execute(
            "slow_tool", {"message": "test", "count": 1}, "ws1", timeout=0.1
        )
        assert result.success is False
        assert "timed out" in result.error.lower()

    @pytest.mark.asyncio
    async def test_fast_tool_no_timeout(self):
        registry = ToolRegistry()
        registry.register(EchoTool())
        result = await registry.execute(
            "echo", {"message": "fast", "count": 1}, "ws1", timeout=5.0
        )
        assert result.success is True


# ---------------------------------------------------------------------------
# Result truncation
# ---------------------------------------------------------------------------


class TestResultTruncation:
    """Test truncate_result for long outputs."""

    def test_short_result_unchanged(self):
        data = {"key": "short value"}
        assert truncate_result(data) == data

    def test_long_list_truncated(self):
        data = {"items": [{"id": i, "text": f"item {i} " * 50} for i in range(100)]}
        result = truncate_result(data, max_length=2000)
        assert "_truncation_note" in result
        assert len(result["items"]) < 100

    def test_long_string_truncated(self):
        data = {"content": "x" * 10000}
        result = truncate_result(data, max_length=4000)
        assert len(result["content"]) < 10000
        assert "truncated" in result["content"]

    def test_mixed_data_truncated(self):
        data = {
            "summary": "short",
            "details": "y" * 5000,
        }
        result = truncate_result(data, max_length=4000)
        assert result["summary"] == "short"
        assert len(result["details"]) < 5000
