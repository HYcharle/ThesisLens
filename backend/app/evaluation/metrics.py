"""Evaluation metrics for FinScope benchmark.

All metrics handle edge cases gracefully:
- Empty lists return 0.0 (or appropriate zero-value dict)
- Division by zero returns 0.0
- report_adoption_rate returns None when no human data exists (never faked)
"""

from __future__ import annotations

import math
from difflib import SequenceMatcher

# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------


def percentile(values: list[float], p: float) -> float:
    """Compute the p-th percentile (0-100) of a list of values.

    Returns 0.0 for empty lists. Uses linear interpolation between
    closest ranks (same as numpy's default 'linear' method).
    """
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    # Rank in 0-based index space
    rank = (p / 100.0) * (n - 1)
    lower = int(math.floor(rank))
    upper = int(math.ceil(rank))
    if lower == upper:
        return sorted_vals[lower]
    frac = rank - lower
    return sorted_vals[lower] * (1 - frac) + sorted_vals[upper] * frac


def _text_overlap(a: str, b: str) -> float:
    """Compute fuzzy text overlap ratio between two strings (0.0 to 1.0).

    Uses SequenceMatcher for fuzzy matching rather than exact string equality.
    """
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a.strip(), b.strip()).ratio()


def _safe_div(numerator: float, denominator: float) -> float:
    """Safe division: returns 0.0 when denominator is zero."""
    if denominator == 0:
        return 0.0
    return numerator / denominator


# ---------------------------------------------------------------------------
# Retrieval Metrics
# ---------------------------------------------------------------------------


def document_recall_at_k(retrieved: list[str], gold: list[str], k: int = 5) -> float:
    """Compute document recall@k.

    Args:
        retrieved: List of document IDs retrieved by the system (ordered by rank).
        gold: List of gold-standard document IDs that should be retrieved.
        k: Cutoff rank.

    Returns:
        Fraction of gold documents found in the top-k retrieved documents.
        Returns 0.0 if gold is empty.
    """
    if not gold:
        return 0.0
    top_k = set(retrieved[:k])
    gold_set = set(gold)
    hits = len(top_k & gold_set)
    return _safe_div(hits, len(gold_set))


def evidence_recall_at_k(
    retrieved: list[dict], gold: list[dict], k: int = 10
) -> float:
    """Compute evidence recall@k with fuzzy text matching.

    Each gold evidence item is matched at most once. Matching criteria:
    - Same document_id AND same page AND text overlap >= 0.6

    Args:
        retrieved: List of retrieved evidence dicts with keys:
            {document_id, page, text}
        gold: List of gold evidence dicts with keys:
            {document_id, page, text}
        k: Cutoff rank for retrieved evidence.

    Returns:
        Fraction of gold evidence items matched. Returns 0.0 if gold is empty.
    """
    if not gold:
        return 0.0

    top_k = retrieved[:k]
    matched_gold = set()

    for gi, gold_item in enumerate(gold):
        gold_doc = gold_item.get("document_id", "")
        gold_page = gold_item.get("page", -1)
        gold_text = gold_item.get("text", "")

        for ret_item in top_k:
            ret_doc = ret_item.get("document_id", "")
            ret_page = ret_item.get("page", -1)
            ret_text = ret_item.get("text", "")

            if ret_doc != gold_doc:
                continue
            if ret_page != gold_page:
                continue
            if _text_overlap(gold_text, ret_text) >= 0.6:
                matched_gold.add(gi)
                break

    return _safe_div(len(matched_gold), len(gold))


# ---------------------------------------------------------------------------
# Citation Metrics
# ---------------------------------------------------------------------------


def citation_precision(citations: list[dict]) -> float:
    """Compute citation precision: fraction of citations marked SUPPORTED.

    Args:
        citations: List of citation dicts, each with a 'status' field.
            Expected status values: "SUPPORTED", "UNSUPPORTED", "PARTIAL", etc.

    Returns:
        SUPPORTED count / total citations. Returns 0.0 if no citations.
    """
    if not citations:
        return 0.0
    supported = sum(
        1 for c in citations if c.get("status", "").upper() == "SUPPORTED"
    )
    return _safe_div(supported, len(citations))


def citation_completeness(claims: list[dict], citations: list[dict]) -> float:
    """Compute citation completeness: fraction of claims that have valid citations.

    A claim "needs citation" if it has needs_citation=True (default True).
    A claim has a "valid citation" if at least one citation references it
    with status SUPPORTED or PARTIAL.

    Args:
        claims: List of claim dicts with keys: {id, text, needs_citation?}
        citations: List of citation dicts with keys: {claim_id, status}

    Returns:
        Fraction of citation-needing claims that have at least one valid citation.
        Returns 0.0 if no claims need citation.
    """
    claims_needing = [
        c for c in claims if c.get("needs_citation", True)
    ]
    if not claims_needing:
        return 0.0

    # Build set of claim_ids that have at least one valid citation
    valid_statuses = {"SUPPORTED", "PARTIAL"}
    cited_claim_ids = set()
    for cit in citations:
        if cit.get("status", "").upper() in valid_statuses:
            cited_claim_ids.add(cit.get("claim_id"))

    covered = sum(1 for c in claims_needing if c.get("id") in cited_claim_ids)
    return _safe_div(covered, len(claims_needing))


def page_accuracy(citations: list[dict], gold_pages: list[dict]) -> dict:
    """Compute page-level accuracy of citations.

    Args:
        citations: List of citation dicts with keys: {document_id, page_index}
        gold_pages: List of gold page annotations with keys: {document_id, page_index}

    Returns:
        {
            "strict": exact page match rate,
            "lenient_plus_1": match rate allowing +/- 1 page tolerance
        }
        Returns {"strict": 0.0, "lenient_plus_1": 0.0} if no gold_pages.
    """
    if not gold_pages:
        return {"strict": 0.0, "lenient_plus_1": 0.0}

    # Build lookup: document_id -> set of gold page indices
    gold_lookup: dict[str, set[int]] = {}
    for gp in gold_pages:
        doc_id = gp.get("document_id", "")
        page = gp.get("page_index", -1)
        gold_lookup.setdefault(doc_id, set()).add(page)

    strict_hits = 0
    lenient_hits = 0

    for cit in citations:
        doc_id = cit.get("document_id", "")
        page = cit.get("page_index", -1)
        gold_set = gold_lookup.get(doc_id, set())

        if page in gold_set:
            strict_hits += 1
            lenient_hits += 1
        elif (page - 1) in gold_set or (page + 1) in gold_set:
            lenient_hits += 1

    total = len(citations)
    return {
        "strict": _safe_div(strict_hits, total),
        "lenient_plus_1": _safe_div(lenient_hits, total),
    }


# ---------------------------------------------------------------------------
# Calculation Metrics
# ---------------------------------------------------------------------------


def calculation_accuracy(calculations: list[dict], gold: list[dict]) -> dict:
    """Evaluate calculation accuracy across multiple dimensions.

    Matching: calculations are matched to gold by 'description' or 'id' field
    using fuzzy text overlap >= 0.5.

    Args:
        calculations: System-produced calculations with keys:
            {id?, description, inputs, formula, unit, result}
        gold: Gold-standard calculations with keys:
            {id?, description, inputs, formula, unit, result}

    Returns:
        {
            "overall": fraction of gold calculations fully matched,
            "input_accuracy": fraction with correct inputs,
            "formula_accuracy": fraction with correct formula,
            "unit_accuracy": fraction with correct unit,
            "result_accuracy": fraction with correct result (within 1% tolerance)
        }
        Returns all 0.0 if gold is empty.
    """
    zero_result = {
        "overall": 0.0,
        "input_accuracy": 0.0,
        "formula_accuracy": 0.0,
        "unit_accuracy": 0.0,
        "result_accuracy": 0.0,
    }
    if not gold:
        return zero_result

    input_hits = 0
    formula_hits = 0
    unit_hits = 0
    result_hits = 0
    full_hits = 0

    for gold_item in gold:
        gold_desc = gold_item.get("description", "")
        gold_id = gold_item.get("id", "")

        # Find best matching calculation
        best_match = None
        best_score = 0.0
        for calc in calculations:
            calc_desc = calc.get("description", "")
            calc_id = calc.get("id", "")
            # Try ID match first
            if gold_id and calc_id and gold_id == calc_id:
                best_match = calc
                best_score = 1.0
                break
            # Fuzzy description match
            score = _text_overlap(gold_desc, calc_desc)
            if score > best_score:
                best_score = score
                best_match = calc

        if best_match is None or best_score < 0.5:
            continue

        # Check inputs
        gold_inputs = gold_item.get("inputs", {})
        calc_inputs = best_match.get("inputs", {})
        inputs_match = _inputs_match(gold_inputs, calc_inputs)
        if inputs_match:
            input_hits += 1

        # Check formula (fuzzy)
        gold_formula = str(gold_item.get("formula", ""))
        calc_formula = str(best_match.get("formula", ""))
        formula_match = _text_overlap(gold_formula, calc_formula) >= 0.7
        if formula_match:
            formula_hits += 1

        # Check unit
        gold_unit = str(gold_item.get("unit", "")).strip().lower()
        calc_unit = str(best_match.get("unit", "")).strip().lower()
        unit_match = gold_unit == calc_unit
        if unit_match:
            unit_hits += 1

        # Check result (numeric tolerance 1%)
        gold_result = gold_item.get("result")
        calc_result = best_match.get("result")
        result_match = _numeric_close(gold_result, calc_result, tolerance=0.01)
        if result_match:
            result_hits += 1

        # Full match: all four dimensions
        if inputs_match and formula_match and unit_match and result_match:
            full_hits += 1

    n = len(gold)
    return {
        "overall": _safe_div(full_hits, n),
        "input_accuracy": _safe_div(input_hits, n),
        "formula_accuracy": _safe_div(formula_hits, n),
        "unit_accuracy": _safe_div(unit_hits, n),
        "result_accuracy": _safe_div(result_hits, n),
    }


def _inputs_match(gold_inputs: dict, calc_inputs: dict) -> bool:
    """Check if calculation inputs match (numeric tolerance 1%)."""
    if not gold_inputs:
        return not calc_inputs
    for key, gold_val in gold_inputs.items():
        calc_val = calc_inputs.get(key)
        if calc_val is None:
            return False
        if not _numeric_close(gold_val, calc_val, tolerance=0.01):
            # Try string comparison as fallback
            if str(gold_val).strip() != str(calc_val).strip():
                return False
    return True


def _numeric_close(a, b, tolerance: float = 0.01) -> bool:
    """Check if two values are numerically close within relative tolerance."""
    try:
        fa = float(a)
        fb = float(b)
    except (TypeError, ValueError):
        return str(a).strip() == str(b).strip()
    if fa == 0 and fb == 0:
        return True
    if fa == 0:
        return abs(fb) < 1e-9
    return abs(fa - fb) / max(abs(fa), 1e-9) <= tolerance


# ---------------------------------------------------------------------------
# Risk Detection Metrics
# ---------------------------------------------------------------------------


def risk_precision_recall_f1(detected: list[dict], gold: list[dict]) -> dict:
    """Compute precision, recall, and F1 for risk detection.

    Matching: detected risks are matched to gold by 'description' or 'type'
    using fuzzy text overlap >= 0.5.

    Args:
        detected: System-detected risks with keys: {type, description, severity?}
        gold: Gold-standard risks with keys: {type, description, severity?}

    Returns:
        {
            "precision": TP / (TP + FP),
            "recall": TP / (TP + FN),
            "f1": harmonic mean of precision and recall,
            "high_risk_recall": recall for high/critical severity items,
            "weighted_recall": recall weighted by severity (critical=3, high=2, medium=1, low=0.5)
        }
        Returns all 0.0 if both detected and gold are empty.
    """
    zero_result = {
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "high_risk_recall": 0.0,
        "weighted_recall": 0.0,
    }
    if not gold and not detected:
        return zero_result
    if not gold:
        return {**zero_result, "precision": 0.0}
    if not detected:
        return zero_result

    # Match detected to gold (each gold matched at most once)
    matched_gold = set()
    true_positives = 0

    for det in detected:
        det_desc = det.get("description", "")
        det_type = det.get("type", "")
        best_idx = -1
        best_score = 0.0

        for gi, gold_item in enumerate(gold):
            if gi in matched_gold:
                continue
            gold_desc = gold_item.get("description", "")
            gold_type = gold_item.get("type", "")

            # Score: combination of type match and description overlap
            type_bonus = 0.2 if det_type and gold_type and det_type == gold_type else 0.0
            desc_score = _text_overlap(det_desc, gold_desc)
            score = desc_score + type_bonus

            if score > best_score:
                best_score = score
                best_idx = gi

        if best_idx >= 0 and best_score >= 0.5:
            matched_gold.add(best_idx)
            true_positives += 1

    precision = _safe_div(true_positives, len(detected))
    recall = _safe_div(true_positives, len(gold))
    f1 = _safe_div(2 * precision * recall, precision + recall) if (precision + recall) > 0 else 0.0

    # High-risk recall (severity in {"high", "critical"})
    high_severities = {"high", "critical"}
    gold_high = [
        (i, g) for i, g in enumerate(gold)
        if g.get("severity", "").lower() in high_severities
    ]
    high_matched = sum(1 for i, _ in gold_high if i in matched_gold)
    high_risk_recall = _safe_div(high_matched, len(gold_high))

    # Weighted recall
    severity_weights = {"critical": 3.0, "high": 2.0, "medium": 1.0, "low": 0.5}
    total_weight = 0.0
    matched_weight = 0.0
    for i, g in enumerate(gold):
        w = severity_weights.get(g.get("severity", "medium").lower(), 1.0)
        total_weight += w
        if i in matched_gold:
            matched_weight += w
    weighted_recall = _safe_div(matched_weight, total_weight)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "high_risk_recall": high_risk_recall,
        "weighted_recall": weighted_recall,
    }


# ---------------------------------------------------------------------------
# Task-level Metrics
# ---------------------------------------------------------------------------


def task_success_rate(runs: list[dict]) -> float:
    """Compute task success rate.

    A run is "successful" if status == "completed" and error is None/empty.

    Args:
        runs: List of run dicts with keys: {status, error?}

    Returns:
        Fraction of successful runs. Returns 0.0 if no runs.
    """
    if not runs:
        return 0.0
    successful = sum(
        1
        for r in runs
        if r.get("status") == "completed" and not r.get("error")
    )
    return _safe_div(successful, len(runs))


# ---------------------------------------------------------------------------
# Tool Call Metrics
# ---------------------------------------------------------------------------


def tool_call_stats(tool_calls: list[dict]) -> dict:
    """Compute statistics over tool calls.

    Args:
        tool_calls: List of tool call dicts with keys:
            {duration_ms, status ("success"/"failure"/"duplicate"/"invalid")}

    Returns:
        {
            "mean": mean duration_ms,
            "p50": median duration_ms,
            "p95": 95th percentile duration_ms,
            "success_mean": mean duration for successful calls,
            "failure_mean": mean duration for failed calls,
            "duplicate_rate": fraction of calls marked duplicate,
            "invalid_rate": fraction of calls marked invalid
        }
        Returns all 0.0 if no tool_calls.
    """
    zero_result = {
        "mean": 0.0,
        "p50": 0.0,
        "p95": 0.0,
        "success_mean": 0.0,
        "failure_mean": 0.0,
        "duplicate_rate": 0.0,
        "invalid_rate": 0.0,
    }
    if not tool_calls:
        return zero_result

    durations = [tc.get("duration_ms", 0.0) for tc in tool_calls]
    success_durations = [
        tc.get("duration_ms", 0.0)
        for tc in tool_calls
        if tc.get("status") == "success"
    ]
    failure_durations = [
        tc.get("duration_ms", 0.0)
        for tc in tool_calls
        if tc.get("status") == "failure"
    ]
    duplicates = sum(1 for tc in tool_calls if tc.get("status") == "duplicate")
    invalids = sum(1 for tc in tool_calls if tc.get("status") == "invalid")

    n = len(tool_calls)
    return {
        "mean": _safe_div(sum(durations), n),
        "p50": percentile(durations, 50),
        "p95": percentile(durations, 95),
        "success_mean": _safe_div(sum(success_durations), len(success_durations)),
        "failure_mean": _safe_div(sum(failure_durations), len(failure_durations)),
        "duplicate_rate": _safe_div(duplicates, n),
        "invalid_rate": _safe_div(invalids, n),
    }


# ---------------------------------------------------------------------------
# Cost Metrics
# ---------------------------------------------------------------------------


def token_cost_stats(runs: list[dict]) -> dict:
    """Compute token usage and cost statistics across runs.

    Args:
        runs: List of run dicts with keys:
            {input_tokens, output_tokens, cost}

    Returns:
        {
            "avg_input": average input tokens,
            "avg_output": average output tokens,
            "avg_total": average total tokens,
            "p95_total": 95th percentile total tokens,
            "avg_cost": average cost,
            "p95_cost": 95th percentile cost
        }
        Returns all 0.0 if no runs.
    """
    zero_result = {
        "avg_input": 0.0,
        "avg_output": 0.0,
        "avg_total": 0.0,
        "p95_total": 0.0,
        "avg_cost": 0.0,
        "p95_cost": 0.0,
    }
    if not runs:
        return zero_result

    inputs = [r.get("input_tokens", 0) for r in runs]
    outputs = [r.get("output_tokens", 0) for r in runs]
    totals = [i + o for i, o in zip(inputs, outputs)]
    costs = [r.get("cost", 0.0) for r in runs]

    n = len(runs)
    return {
        "avg_input": _safe_div(sum(inputs), n),
        "avg_output": _safe_div(sum(outputs), n),
        "avg_total": _safe_div(sum(totals), n),
        "p95_total": percentile(totals, 95),
        "avg_cost": _safe_div(sum(costs), n),
        "p95_cost": percentile(costs, 95),
    }


# ---------------------------------------------------------------------------
# Latency Metrics
# ---------------------------------------------------------------------------


def latency_stats(runs: list[dict]) -> dict:
    """Compute latency statistics across runs.

    Args:
        runs: List of run dicts with keys:
            {ttft_ms, e2e_ms}
            ttft_ms = time to first token in milliseconds
            e2e_ms = end-to-end latency in milliseconds

    Returns:
        {
            "ttft_p50": median time-to-first-token,
            "ttft_p95": 95th percentile TTFT,
            "e2e_p50": median end-to-end latency,
            "e2e_p95": 95th percentile E2E latency
        }
        Returns all 0.0 if no runs.
    """
    zero_result = {
        "ttft_p50": 0.0,
        "ttft_p95": 0.0,
        "e2e_p50": 0.0,
        "e2e_p95": 0.0,
    }
    if not runs:
        return zero_result

    ttfts = [r.get("ttft_ms", 0.0) for r in runs]
    e2es = [r.get("e2e_ms", 0.0) for r in runs]

    return {
        "ttft_p50": percentile(ttfts, 50),
        "ttft_p95": percentile(ttfts, 95),
        "e2e_p50": percentile(e2es, 50),
        "e2e_p95": percentile(e2es, 95),
    }


# ---------------------------------------------------------------------------
# Human Adoption Metrics
# ---------------------------------------------------------------------------


def report_adoption_rate(reviews: list[dict]) -> dict | None:
    """Compute report adoption rate from human review data.

    IMPORTANT: Returns None (N/A) when there is no human review data.
    This metric is NEVER faked or estimated.

    Args:
        reviews: List of human review dicts with keys:
            {adopted: bool, edited: bool, rejected: bool}
            Each review represents one human evaluation of a generated report.

    Returns:
        None if reviews is empty (no human data available).
        Otherwise:
        {
            "adoption_rate": fraction fully adopted without edits,
            "edit_rate": fraction adopted with edits,
            "rejection_rate": fraction rejected,
            "total_reviews": number of reviews
        }
    """
    if not reviews:
        return None

    total = len(reviews)
    adopted = sum(1 for r in reviews if r.get("adopted", False))
    edited = sum(1 for r in reviews if r.get("edited", False))
    rejected = sum(1 for r in reviews if r.get("rejected", False))

    return {
        "adoption_rate": _safe_div(adopted, total),
        "edit_rate": _safe_div(edited, total),
        "rejection_rate": _safe_div(rejected, total),
        "total_reviews": total,
    }
