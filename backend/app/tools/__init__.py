"""FinScope tool system - 14 tools for financial document analysis.

Usage:
    from app.tools import create_default_registry

    registry = create_default_registry()
    schemas = registry.list_tools()  # For model function calling
    result = await registry.execute("search_documents", {...}, workspace_id="...")
"""

from app.tools.compare_documents import CompareDocumentsTool
from app.tools.compare_metrics import CompareMetricsTool
from app.tools.create_report import CreateReportTool
from app.tools.detect_conflicts import DetectConflictsTool
from app.tools.evidence_coverage import EvidenceCoverageTool
from app.tools.financial_calculator import FinancialCalculatorTool
from app.tools.read_page import ReadPageTool
from app.tools.read_section import ReadSectionTool
from app.tools.registry import BaseTool, ToolRegistry, ToolResult, truncate_result
from app.tools.regulation_search import RegulationSearchTool
from app.tools.search_documents import SearchDocumentsTool
from app.tools.search_evidence import SearchEvidenceTool
from app.tools.search_tables import SearchTablesTool
from app.tools.verify_calculations import VerifyCalculationsTool
from app.tools.verify_citations import VerifyCitationsTool


def create_default_registry() -> ToolRegistry:
    """Create a ToolRegistry with all 14 default tools registered."""
    registry = ToolRegistry()

    tools: list[BaseTool] = [
        # Retrieval tools
        SearchDocumentsTool(),
        SearchEvidenceTool(),
        ReadSectionTool(),
        ReadPageTool(),
        SearchTablesTool(),
        # Analysis tools
        FinancialCalculatorTool(),
        CompareMetricsTool(),
        CompareDocumentsTool(),
        RegulationSearchTool(),
        # Verification tools
        DetectConflictsTool(),
        EvidenceCoverageTool(),
        VerifyCitationsTool(),
        VerifyCalculationsTool(),
        # Output tools
        CreateReportTool(),
    ]

    for tool in tools:
        registry.register(tool)

    return registry


__all__ = [
    "BaseTool",
    "ToolRegistry",
    "ToolResult",
    "truncate_result",
    "create_default_registry",
    # Individual tools
    "SearchDocumentsTool",
    "SearchEvidenceTool",
    "ReadSectionTool",
    "ReadPageTool",
    "SearchTablesTool",
    "FinancialCalculatorTool",
    "CompareMetricsTool",
    "CompareDocumentsTool",
    "RegulationSearchTool",
    "DetectConflictsTool",
    "EvidenceCoverageTool",
    "VerifyCitationsTool",
    "VerifyCalculationsTool",
    "CreateReportTool",
]
