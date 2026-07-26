"""Compare metrics tool - compare financial metrics across entities and years."""

from typing import Any

from pydantic import BaseModel, Field

from app.tools.registry import BaseTool


class MetricItem(BaseModel):
    """A single metric data point."""

    entity_name: str = Field(description="Entity/company name")
    year: int = Field(description="Report year")
    metric_name: str = Field(description="Metric name (e.g. revenue, net_profit)")
    value: float = Field(description="Numeric value")
    unit: str = Field(default="", description="Unit of measurement")


class CompareMetricsInput(BaseModel):
    """Input parameters for metric comparison."""

    metrics: list[MetricItem] = Field(description="List of metrics to compare", min_length=2)


class CompareMetricsTool(BaseTool):
    """Compare financial metrics across entities and time periods."""

    name = "compare_metrics"
    description = (
        "Compare financial metrics across different entities or time periods. "
        "Computes differences, percentage changes, and identifies notable trends. "
        "Useful for cross-company or year-over-year analysis."
    )
    parameters = CompareMetricsInput

    async def execute(self, params: CompareMetricsInput, workspace_id: str, **kwargs: Any) -> dict:
        metrics = params.metrics

        # Group by metric_name
        by_metric: dict[str, list[MetricItem]] = {}
        for m in metrics:
            by_metric.setdefault(m.metric_name, []).append(m)

        comparison_table = []
        trends = []
        notable_changes = []

        for metric_name, items in by_metric.items():
            # Sort by year for trend analysis
            items_sorted = sorted(items, key=lambda x: (x.entity_name, x.year))

            # Build comparison rows
            for item in items_sorted:
                comparison_table.append({
                    "entity_name": item.entity_name,
                    "year": item.year,
                    "metric_name": metric_name,
                    "value": item.value,
                    "unit": item.unit,
                })

            # Compute trends per entity
            by_entity: dict[str, list[MetricItem]] = {}
            for item in items_sorted:
                by_entity.setdefault(item.entity_name, []).append(item)

            for entity, entity_items in by_entity.items():
                entity_items_sorted = sorted(entity_items, key=lambda x: x.year)
                if len(entity_items_sorted) >= 2:
                    first = entity_items_sorted[0]
                    last = entity_items_sorted[-1]
                    if first.value != 0:
                        change_pct = (last.value - first.value) / abs(first.value) * 100
                        trend_direction = "increasing" if change_pct > 0 else "decreasing" if change_pct < 0 else "stable"
                        trends.append({
                            "entity_name": entity,
                            "metric_name": metric_name,
                            "period": f"{first.year}-{last.year}",
                            "start_value": first.value,
                            "end_value": last.value,
                            "change_percent": round(change_pct, 2),
                            "direction": trend_direction,
                        })

                        # Notable changes (>20% change)
                        if abs(change_pct) > 20:
                            notable_changes.append({
                                "entity_name": entity,
                                "metric_name": metric_name,
                                "period": f"{first.year}-{last.year}",
                                "change_percent": round(change_pct, 2),
                                "description": (
                                    f"{entity}'s {metric_name} {'increased' if change_pct > 0 else 'decreased'} "
                                    f"by {abs(change_pct):.1f}% from {first.year} to {last.year} "
                                    f"({first.value} -> {last.value} {first.unit})"
                                ),
                            })

            # Cross-entity comparison for same year
            by_year: dict[int, list[MetricItem]] = {}
            for item in items_sorted:
                by_year.setdefault(item.year, []).append(item)

            for year, year_items in by_year.items():
                if len(year_items) >= 2:
                    values = [(item.entity_name, item.value) for item in year_items]
                    values_sorted = sorted(values, key=lambda x: x[1], reverse=True)
                    if len(values_sorted) >= 2 and values_sorted[-1][1] != 0:
                        ratio = values_sorted[0][1] / values_sorted[-1][1]
                        if ratio > 2 or ratio < 0.5:
                            notable_changes.append({
                                "entity_name": f"{values_sorted[0][0]} vs {values_sorted[-1][0]}",
                                "metric_name": metric_name,
                                "period": str(year),
                                "change_percent": round((ratio - 1) * 100, 2),
                                "description": (
                                    f"In {year}, {values_sorted[0][0]}'s {metric_name} "
                                    f"({values_sorted[0][1]}) is {ratio:.1f}x of "
                                    f"{values_sorted[-1][0]}'s ({values_sorted[-1][1]})"
                                ),
                            })

        return {
            "comparison_table": comparison_table,
            "trends": trends,
            "notable_changes": notable_changes,
        }
