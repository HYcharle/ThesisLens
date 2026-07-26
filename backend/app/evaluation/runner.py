"""Evaluation runner for FinScope benchmark.

Loads benchmark tasks from JSONL, runs the agent with FakeModelProvider
for deterministic testing, collects results, and computes all metrics.

Usage:
    python -m app.evaluation.runner --benchmark benchmark/tasks.jsonl --output benchmark-report.json
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.agent.state import AgentState
from app.evaluation import metrics
from app.gateway.base import ToolCallRequest
from app.gateway.fake_provider import FakeModelProvider, ScriptedResponse

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class BenchmarkTask:
    """A single benchmark task loaded from JSONL."""

    task_id: str
    task_type: str
    query: str
    gold_documents: list[str] = field(default_factory=list)
    gold_evidence: list[dict] = field(default_factory=list)
    gold_claims: list[dict] = field(default_factory=list)
    gold_calculations: list[dict] = field(default_factory=list)
    gold_risks: list[dict] = field(default_factory=list)
    gold_pages: list[dict] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict) -> "BenchmarkTask":
        return cls(
            task_id=data.get("task_id", ""),
            task_type=data.get("task_type", "financial_research"),
            query=data.get("query", ""),
            gold_documents=data.get("gold_documents", []),
            gold_evidence=data.get("gold_evidence", []),
            gold_claims=data.get("gold_claims", []),
            gold_calculations=data.get("gold_calculations", []),
            gold_risks=data.get("gold_risks", []),
            gold_pages=data.get("gold_pages", []),
        )


@dataclass
class TaskResult:
    """Result of running a single benchmark task."""

    task_id: str
    status: str = "pending"
    error: str | None = None
    # Agent outputs
    retrieved_documents: list[str] = field(default_factory=list)
    retrieved_evidence: list[dict] = field(default_factory=list)
    citations: list[dict] = field(default_factory=list)
    claims: list[dict] = field(default_factory=list)
    calculations: list[dict] = field(default_factory=list)
    detected_risks: list[dict] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    answer: str | None = None
    # Timing & cost
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0
    ttft_ms: float = 0.0
    e2e_ms: float = 0.0
    # Per-task metric scores
    scores: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationReport:
    """Full benchmark evaluation report."""

    eval_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    timestamp: str = ""
    model: str = "fake-model"
    benchmark_file: str = ""
    task_count: int = 0
    task_results: list[dict] = field(default_factory=list)
    aggregate_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "eval_id": self.eval_id,
            "timestamp": self.timestamp,
            "model": self.model,
            "benchmark_file": self.benchmark_file,
            "task_count": self.task_count,
            "task_results": self.task_results,
            "aggregate_metrics": self.aggregate_metrics,
        }


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


class EvaluationRunner:
    """Runs benchmark tasks against the agent and computes metrics.

    Uses FakeModelProvider for deterministic, reproducible evaluation.
    The fake model will produce low scores - this is expected and honest.
    """

    def __init__(
        self,
        benchmark_path: str | Path,
        workspace_id: str = "eval-workspace",
        model: str = "fake-model",
    ) -> None:
        self.benchmark_path = Path(benchmark_path)
        self.workspace_id = workspace_id
        self.model = model
        self.tasks: list[BenchmarkTask] = []
        self.results: list[TaskResult] = []

    def load_tasks(self) -> list[BenchmarkTask]:
        """Load benchmark tasks from a JSONL file."""
        self.tasks = []
        with open(self.benchmark_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                self.tasks.append(BenchmarkTask.from_dict(data))
        return self.tasks

    def _create_fake_provider(self, task: BenchmarkTask) -> FakeModelProvider:
        """Create a FakeModelProvider scripted for the given task.

        The fake provider simulates a basic agent workflow:
        1. First call: returns a tool call to search documents
        2. Second call: returns a final text answer

        This is intentionally simplistic - the fake model won't produce
        perfect answers, resulting in honestly low benchmark scores.
        """
        responses = [
            # Step 1: Agent decides to search
            ScriptedResponse(
                tool_calls=[
                    ToolCallRequest(
                        id=f"call_{task.task_id}_1",
                        name="search_documents",
                        arguments={"query": task.query, "top_k": 5},
                    )
                ]
            ),
            # Step 2: Agent produces a basic answer
            ScriptedResponse(
                text=f"根据文档分析，针对问题「{task.query}」的回答：基于检索到的信息，已完成分析。"
            ),
        ]
        return FakeModelProvider(responses=responses, model=self.model)

    async def run_task(self, task: BenchmarkTask) -> TaskResult:
        """Run a single benchmark task and collect results."""
        result = TaskResult(task_id=task.task_id)
        start_time = time.time()

        try:
            # Create agent state
            state = AgentState(
                workspace_id=self.workspace_id,
                user_query=task.query,
                task_type=task.task_type,
            )
            state.status = "running"
            state.started_at = start_time

            # Create fake provider
            provider = self._create_fake_provider(task)

            # Simulate agent execution
            messages = [{"role": "user", "content": task.query}]

            # Step 1: Get tool call
            first_token_time = time.time()
            tool_result = await provider.complete_with_tools(
                messages,
                tools=[{"name": "search_documents", "description": "Search"}],
            )
            result.ttft_ms = (first_token_time - start_time) * 1000

            state.increment_tokens(tool_result.input_tokens, tool_result.output_tokens)

            # Record tool call
            if tool_result.tool_calls:
                for tc in tool_result.tool_calls:
                    tool_call_record = {
                        "tool_name": tc.name,
                        "arguments": tc.arguments,
                        "status": "success",
                        "duration_ms": 50.0,  # Simulated
                    }
                    result.tool_calls.append(tool_call_record)
                    state.add_tool_call(tool_call_record)

            # Step 2: Get final answer
            messages.append({"role": "assistant", "content": tool_result.text})
            messages.append({"role": "user", "content": "Tool results: [simulated search results]"})

            final_result = await provider.complete(messages)
            state.increment_tokens(final_result.input_tokens, final_result.output_tokens)
            state.answer = final_result.text

            # Collect outputs from state
            result.retrieved_documents = state.selected_documents
            result.retrieved_evidence = state.evidence
            result.citations = state.citations
            result.claims = []
            result.calculations = state.calculations
            result.detected_risks = state.findings
            result.answer = state.answer
            result.input_tokens = state.input_tokens
            result.output_tokens = state.output_tokens
            result.cost = provider.estimate_cost(state.input_tokens, state.output_tokens)
            result.status = "completed"

        except Exception as e:
            result.status = "failed"
            result.error = str(e)

        end_time = time.time()
        result.e2e_ms = (end_time - start_time) * 1000

        # Compute per-task scores
        result.scores = self._compute_task_scores(task, result)

        return result

    def _compute_task_scores(
        self, task: BenchmarkTask, result: TaskResult
    ) -> dict[str, Any]:
        """Compute all applicable metrics for a single task."""
        scores: dict[str, Any] = {}

        # Document recall
        if task.gold_documents:
            scores["document_recall_at_5"] = metrics.document_recall_at_k(
                result.retrieved_documents, task.gold_documents, k=5
            )

        # Evidence recall
        if task.gold_evidence:
            scores["evidence_recall_at_10"] = metrics.evidence_recall_at_k(
                result.retrieved_evidence, task.gold_evidence, k=10
            )

        # Citation precision
        if result.citations:
            scores["citation_precision"] = metrics.citation_precision(result.citations)

        # Citation completeness
        if task.gold_claims:
            scores["citation_completeness"] = metrics.citation_completeness(
                task.gold_claims, result.citations
            )

        # Page accuracy
        if task.gold_pages:
            scores["page_accuracy"] = metrics.page_accuracy(
                result.citations, task.gold_pages
            )

        # Calculation accuracy
        if task.gold_calculations:
            scores["calculation_accuracy"] = metrics.calculation_accuracy(
                result.calculations, task.gold_calculations
            )

        # Risk detection
        if task.gold_risks:
            scores["risk_detection"] = metrics.risk_precision_recall_f1(
                result.detected_risks, task.gold_risks
            )

        return scores

    async def run_all(self) -> EvaluationReport:
        """Run all benchmark tasks and produce the evaluation report."""
        if not self.tasks:
            self.load_tasks()

        self.results = []
        for task in self.tasks:
            result = await self.run_task(task)
            self.results.append(result)

        return self._build_report()

    def _build_report(self) -> EvaluationReport:
        """Aggregate results into a benchmark report."""
        report = EvaluationReport(
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            model=self.model,
            benchmark_file=str(self.benchmark_path),
            task_count=len(self.results),
        )

        # Serialize task results
        for r in self.results:
            report.task_results.append({
                "task_id": r.task_id,
                "status": r.status,
                "error": r.error,
                "scores": r.scores,
                "input_tokens": r.input_tokens,
                "output_tokens": r.output_tokens,
                "cost": r.cost,
                "ttft_ms": r.ttft_ms,
                "e2e_ms": r.e2e_ms,
                "tool_call_count": len(r.tool_calls),
            })

        # Aggregate metrics
        report.aggregate_metrics = self._compute_aggregate_metrics()

        return report

    def _compute_aggregate_metrics(self) -> dict[str, Any]:
        """Compute aggregate metrics across all task results."""
        agg: dict[str, Any] = {}

        # Task success rate
        runs = [{"status": r.status, "error": r.error} for r in self.results]
        agg["task_success_rate"] = metrics.task_success_rate(runs)

        # Tool call stats
        all_tool_calls = []
        for r in self.results:
            all_tool_calls.extend(r.tool_calls)
        agg["tool_call_stats"] = metrics.tool_call_stats(all_tool_calls)

        # Token/cost stats
        token_runs = [
            {
                "input_tokens": r.input_tokens,
                "output_tokens": r.output_tokens,
                "cost": r.cost,
            }
            for r in self.results
        ]
        agg["token_cost_stats"] = metrics.token_cost_stats(token_runs)

        # Latency stats
        latency_runs = [
            {"ttft_ms": r.ttft_ms, "e2e_ms": r.e2e_ms}
            for r in self.results
        ]
        agg["latency_stats"] = metrics.latency_stats(latency_runs)

        # Report adoption rate (None - no human data in automated eval)
        agg["report_adoption_rate"] = metrics.report_adoption_rate([])

        # Average per-metric scores across tasks
        metric_keys = set()
        for r in self.results:
            metric_keys.update(r.scores.keys())

        avg_scores: dict[str, Any] = {}
        for key in sorted(metric_keys):
            values = [
                r.scores[key]
                for r in self.results
                if key in r.scores
            ]
            if not values:
                continue
            # Handle dict-valued scores (e.g., calculation_accuracy, risk_detection)
            if isinstance(values[0], dict):
                avg_dict = {}
                for sub_key in values[0]:
                    sub_vals = [v[sub_key] for v in values if sub_key in v]
                    avg_dict[sub_key] = (
                        sum(sub_vals) / len(sub_vals) if sub_vals else 0.0
                    )
                avg_scores[key] = avg_dict
            else:
                avg_scores[key] = sum(values) / len(values)

        agg["avg_scores"] = avg_scores

        return agg


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


async def main(
    benchmark_path: str = "benchmark/tasks.jsonl",
    output_path: str = "benchmark-report.json",
) -> None:
    """Run evaluation and write report to JSON file."""
    runner = EvaluationRunner(benchmark_path=benchmark_path)
    runner.load_tasks()
    print(f"Loaded {len(runner.tasks)} benchmark tasks from {benchmark_path}")

    report = await runner.run_all()

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump(report.to_dict(), f, ensure_ascii=False, indent=2)

    print(f"Evaluation complete. Report written to {output_path}")
    print(f"  Tasks: {report.task_count}")
    print(f"  Success rate: {report.aggregate_metrics.get('task_success_rate', 0):.2%}")
    print(f"  Model: {report.model}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run FinScope benchmark evaluation")
    parser.add_argument(
        "--benchmark",
        default="benchmark/tasks.jsonl",
        help="Path to benchmark JSONL file",
    )
    parser.add_argument(
        "--output",
        default="benchmark-report.json",
        help="Path to output report JSON file",
    )
    args = parser.parse_args()
    asyncio.run(main(args.benchmark, args.output))
