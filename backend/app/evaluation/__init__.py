"""FinScope evaluation framework.

Provides metrics computation, benchmark running, and reporting
for evaluating the financial research agent.
"""

from app.evaluation.metrics import (
    calculation_accuracy,
    citation_completeness,
    citation_precision,
    document_recall_at_k,
    evidence_recall_at_k,
    latency_stats,
    page_accuracy,
    percentile,
    report_adoption_rate,
    risk_precision_recall_f1,
    task_success_rate,
    token_cost_stats,
    tool_call_stats,
)
from app.evaluation.runner import (
    BenchmarkTask,
    EvaluationReport,
    EvaluationRunner,
    TaskResult,
)

__all__ = [
    # Metrics
    "calculation_accuracy",
    "citation_completeness",
    "citation_precision",
    "document_recall_at_k",
    "evidence_recall_at_k",
    "latency_stats",
    "page_accuracy",
    "percentile",
    "report_adoption_rate",
    "risk_precision_recall_f1",
    "task_success_rate",
    "token_cost_stats",
    "tool_call_stats",
    # Runner
    "BenchmarkTask",
    "EvaluationReport",
    "EvaluationRunner",
    "TaskResult",
]
