"""Tests for evaluation metrics: recall, precision, accuracy, F1, percentiles.

Since the evaluation module is minimal, these tests define and verify the
metric calculation logic that FinScope uses for quality assessment.
"""

import math

import pytest

# ---------------------------------------------------------------------------
# Metric calculation helpers (pure functions under test)
# ---------------------------------------------------------------------------


def document_recall_at_k(retrieved_doc_ids: list[str], relevant_doc_ids: list[str], k: int = 5) -> float:
    """Compute Document Recall@K.

    Fraction of relevant documents found in the top-K retrieved documents.
    """
    if not relevant_doc_ids:
        return 1.0
    top_k = set(retrieved_doc_ids[:k])
    relevant = set(relevant_doc_ids)
    hits = len(top_k & relevant)
    return hits / len(relevant)


def evidence_recall_at_k(
    retrieved_evidence: list[dict],
    gold_evidence: list[dict],
    k: int = 10,
    match_key: str = "text",
) -> float:
    """Compute Evidence Recall@K.

    Fraction of gold evidence items found in top-K retrieved evidence.
    Matching is done by substring containment of match_key.
    """
    if not gold_evidence:
        return 1.0
    top_k = retrieved_evidence[:k]
    top_k_texts = [e.get(match_key, "") for e in top_k]

    hits = 0
    for gold in gold_evidence:
        gold_text = gold.get(match_key, "")
        if any(gold_text in t or t in gold_text for t in top_k_texts):
            hits += 1
    return hits / len(gold_evidence)


def citation_precision(
    predicted_citations: list[dict],
    gold_citations: list[dict],
) -> float:
    """Compute Citation Precision.

    Fraction of predicted citations that are correct (match a gold citation).
    A citation matches if document_id and page_index match.
    """
    if not predicted_citations:
        return 0.0
    correct = 0
    for pred in predicted_citations:
        for gold in gold_citations:
            if (
                pred.get("document_id") == gold.get("document_id")
                and pred.get("page_index") == gold.get("page_index")
            ):
                correct += 1
                break
    return correct / len(predicted_citations)


def page_accuracy_strict(predicted_pages: list[int], gold_pages: list[int]) -> float:
    """Compute strict Page Accuracy.

    Fraction of predictions where page_index exactly matches gold.
    """
    if not gold_pages:
        return 1.0
    if not predicted_pages:
        return 0.0
    correct = 0
    for pred, gold in zip(predicted_pages, gold_pages):
        if pred == gold:
            correct += 1
    return correct / len(gold_pages)


def page_accuracy_tolerance(predicted_pages: list[int], gold_pages: list[int], tolerance: int = 1) -> float:
    """Compute Page Accuracy with ±tolerance.

    Fraction of predictions where |predicted - gold| <= tolerance.
    """
    if not gold_pages:
        return 1.0
    if not predicted_pages:
        return 0.0
    correct = 0
    for pred, gold in zip(predicted_pages, gold_pages):
        if abs(pred - gold) <= tolerance:
            correct += 1
    return correct / len(gold_pages)


def calculation_accuracy(predicted_values: list[float], gold_values: list[float], rel_tol: float = 0.01) -> float:
    """Compute Calculation Accuracy.

    Fraction of predicted numeric values within relative tolerance of gold.
    """
    if not gold_values:
        return 1.0
    if not predicted_values:
        return 0.0
    correct = 0
    for pred, gold in zip(predicted_values, gold_values):
        if gold == 0:
            if pred == 0:
                correct += 1
        elif abs(pred - gold) / abs(gold) <= rel_tol:
            correct += 1
    return correct / len(gold_values)


def risk_precision_recall_f1(
    predicted_risks: list[str],
    gold_risks: list[str],
) -> dict:
    """Compute Risk Precision, Recall, and F1.

    Risks are identified by risk_code strings.
    """
    if not predicted_risks and not gold_risks:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}

    pred_set = set(predicted_risks)
    gold_set = set(gold_risks)
    true_positives = len(pred_set & gold_set)

    precision = true_positives / len(pred_set) if pred_set else 0.0
    recall = true_positives / len(gold_set) if gold_set else 0.0

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return {"precision": precision, "recall": recall, "f1": f1}


def percentile(values: list[float], p: float) -> float:
    """Compute the p-th percentile of a list of values.

    Uses linear interpolation between closest ranks.
    """
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]

    # Rank (0-indexed)
    rank = (p / 100.0) * (n - 1)
    lower = int(math.floor(rank))
    upper = int(math.ceil(rank))

    if lower == upper:
        return sorted_vals[lower]

    fraction = rank - lower
    return sorted_vals[lower] + fraction * (sorted_vals[upper] - sorted_vals[lower])


# ---------------------------------------------------------------------------
# Tests: Document Recall@5
# ---------------------------------------------------------------------------


class TestDocumentRecallAtK:
    """Test Document Recall@5 calculation."""

    def test_perfect_recall(self):
        retrieved = ["doc1", "doc2", "doc3", "doc4", "doc5"]
        relevant = ["doc1", "doc2", "doc3"]
        assert document_recall_at_k(retrieved, relevant, k=5) == pytest.approx(1.0)

    def test_partial_recall(self):
        retrieved = ["doc1", "docX", "doc3", "docY", "docZ"]
        relevant = ["doc1", "doc2", "doc3", "doc4"]
        # Found doc1, doc3 out of 4 relevant
        assert document_recall_at_k(retrieved, relevant, k=5) == pytest.approx(0.5)

    def test_zero_recall(self):
        retrieved = ["docX", "docY", "docZ", "docW", "docV"]
        relevant = ["doc1", "doc2"]
        assert document_recall_at_k(retrieved, relevant, k=5) == pytest.approx(0.0)

    def test_empty_relevant(self):
        retrieved = ["doc1", "doc2"]
        assert document_recall_at_k(retrieved, [], k=5) == pytest.approx(1.0)

    def test_k_smaller_than_retrieved(self):
        retrieved = ["doc1", "doc2", "doc3", "doc4", "doc5", "doc6"]
        relevant = ["doc5", "doc6"]
        # Only top-5 considered, doc5 is at position 5 (included), doc6 not
        assert document_recall_at_k(retrieved, relevant, k=5) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Tests: Evidence Recall@10
# ---------------------------------------------------------------------------


class TestEvidenceRecallAtK:
    """Test Evidence Recall@10 calculation."""

    def test_perfect_recall(self):
        retrieved = [{"text": "营业收入6023亿元"}, {"text": "净利润300亿元"}]
        gold = [{"text": "营业收入6023亿元"}, {"text": "净利润300亿元"}]
        assert evidence_recall_at_k(retrieved, gold, k=10) == pytest.approx(1.0)

    def test_partial_recall(self):
        retrieved = [{"text": "营业收入6023亿元"}, {"text": "无关内容"}]
        gold = [{"text": "营业收入6023亿元"}, {"text": "净利润300亿元"}]
        assert evidence_recall_at_k(retrieved, gold, k=10) == pytest.approx(0.5)

    def test_zero_recall(self):
        retrieved = [{"text": "完全无关的内容"}]
        gold = [{"text": "营业收入6023亿元"}]
        assert evidence_recall_at_k(retrieved, gold, k=10) == pytest.approx(0.0)

    def test_empty_gold(self):
        retrieved = [{"text": "something"}]
        assert evidence_recall_at_k(retrieved, [], k=10) == pytest.approx(1.0)

    def test_k_limits_results(self):
        retrieved = [{"text": f"unique_chunk_number_{i}_content"} for i in range(20)]
        gold = [{"text": "unique_chunk_number_15_content"}]
        # unique_chunk_number_15_content is at index 15, beyond k=10
        # But unique_chunk_number_1_content (at index 1) is NOT a substring match
        assert evidence_recall_at_k(retrieved, gold, k=10) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Tests: Citation Precision
# ---------------------------------------------------------------------------


class TestCitationPrecision:
    """Test Citation Precision calculation."""

    def test_perfect_precision(self):
        predicted = [
            {"document_id": "doc1", "page_index": 5},
            {"document_id": "doc2", "page_index": 10},
        ]
        gold = [
            {"document_id": "doc1", "page_index": 5},
            {"document_id": "doc2", "page_index": 10},
        ]
        assert citation_precision(predicted, gold) == pytest.approx(1.0)

    def test_partial_precision(self):
        predicted = [
            {"document_id": "doc1", "page_index": 5},
            {"document_id": "doc3", "page_index": 99},  # Wrong
        ]
        gold = [{"document_id": "doc1", "page_index": 5}]
        assert citation_precision(predicted, gold) == pytest.approx(0.5)

    def test_zero_precision(self):
        predicted = [{"document_id": "docX", "page_index": 1}]
        gold = [{"document_id": "doc1", "page_index": 5}]
        assert citation_precision(predicted, gold) == pytest.approx(0.0)

    def test_empty_predicted(self):
        gold = [{"document_id": "doc1", "page_index": 5}]
        assert citation_precision([], gold) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Tests: Page Accuracy
# ---------------------------------------------------------------------------


class TestPageAccuracy:
    """Test Page Accuracy (strict and ±1)."""

    def test_strict_perfect(self):
        assert page_accuracy_strict([1, 5, 10], [1, 5, 10]) == pytest.approx(1.0)

    def test_strict_partial(self):
        assert page_accuracy_strict([1, 6, 10], [1, 5, 10]) == pytest.approx(2 / 3)

    def test_strict_zero(self):
        assert page_accuracy_strict([2, 6, 11], [1, 5, 10]) == pytest.approx(0.0)

    def test_tolerance_perfect(self):
        """All within ±1 should be 100%."""
        assert page_accuracy_tolerance([1, 6, 11], [1, 5, 10], tolerance=1) == pytest.approx(1.0)

    def test_tolerance_partial(self):
        """Some within ±1, some not."""
        assert page_accuracy_tolerance([1, 8, 10], [1, 5, 10], tolerance=1) == pytest.approx(2 / 3)

    def test_tolerance_zero(self):
        assert page_accuracy_tolerance([5, 10, 15], [1, 2, 3], tolerance=1) == pytest.approx(0.0)

    def test_empty_gold(self):
        assert page_accuracy_strict([], []) == pytest.approx(1.0)

    def test_empty_predicted(self):
        assert page_accuracy_strict([], [1, 2, 3]) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Tests: Calculation Accuracy
# ---------------------------------------------------------------------------


class TestCalculationAccuracy:
    """Test Calculation Accuracy with relative tolerance."""

    def test_perfect_accuracy(self):
        assert calculation_accuracy([25.0, 50.0], [25.0, 50.0]) == pytest.approx(1.0)

    def test_within_tolerance(self):
        """Values within 1% relative tolerance should count as correct."""
        assert calculation_accuracy([25.1, 50.4], [25.0, 50.0], rel_tol=0.01) == pytest.approx(1.0)

    def test_outside_tolerance(self):
        """Values outside tolerance should not count."""
        assert calculation_accuracy([30.0, 50.0], [25.0, 50.0], rel_tol=0.01) == pytest.approx(0.5)

    def test_zero_gold_value(self):
        """Zero gold value: only exact zero matches."""
        assert calculation_accuracy([0.0, 1.0], [0.0, 1.0]) == pytest.approx(1.0)
        assert calculation_accuracy([0.1, 1.0], [0.0, 1.0]) == pytest.approx(0.5)

    def test_empty_gold(self):
        assert calculation_accuracy([], []) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Tests: Risk Precision/Recall/F1
# ---------------------------------------------------------------------------


class TestRiskMetrics:
    """Test Risk Precision, Recall, and F1."""

    def test_perfect_scores(self):
        result = risk_precision_recall_f1(
            ["FIN-001", "FIN-002", "REG-001"],
            ["FIN-001", "FIN-002", "REG-001"],
        )
        assert result["precision"] == pytest.approx(1.0)
        assert result["recall"] == pytest.approx(1.0)
        assert result["f1"] == pytest.approx(1.0)

    def test_partial_overlap(self):
        result = risk_precision_recall_f1(
            ["FIN-001", "FIN-002", "EXTRA-001"],
            ["FIN-001", "FIN-002", "REG-001"],
        )
        # TP=2, precision=2/3, recall=2/3
        assert result["precision"] == pytest.approx(2 / 3)
        assert result["recall"] == pytest.approx(2 / 3)
        assert result["f1"] == pytest.approx(2 / 3)

    def test_no_overlap(self):
        result = risk_precision_recall_f1(["A", "B"], ["C", "D"])
        assert result["precision"] == pytest.approx(0.0)
        assert result["recall"] == pytest.approx(0.0)
        assert result["f1"] == pytest.approx(0.0)

    def test_empty_both(self):
        result = risk_precision_recall_f1([], [])
        assert result["precision"] == pytest.approx(1.0)
        assert result["recall"] == pytest.approx(1.0)
        assert result["f1"] == pytest.approx(1.0)

    def test_high_precision_low_recall(self):
        result = risk_precision_recall_f1(
            ["FIN-001"],
            ["FIN-001", "FIN-002", "FIN-003", "FIN-004"],
        )
        assert result["precision"] == pytest.approx(1.0)
        assert result["recall"] == pytest.approx(0.25)
        # F1 = 2 * 1.0 * 0.25 / (1.0 + 0.25) = 0.4
        assert result["f1"] == pytest.approx(0.4)

    def test_low_precision_high_recall(self):
        result = risk_precision_recall_f1(
            ["FIN-001", "FIN-002", "EXTRA-1", "EXTRA-2", "EXTRA-3"],
            ["FIN-001", "FIN-002"],
        )
        assert result["precision"] == pytest.approx(2 / 5)
        assert result["recall"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Tests: Percentile calculations
# ---------------------------------------------------------------------------


class TestPercentiles:
    """Test percentile calculations (P50, P95)."""

    def test_p50_odd_count(self):
        """Median of [1,2,3,4,5] = 3."""
        assert percentile([1, 2, 3, 4, 5], 50) == pytest.approx(3.0)

    def test_p50_even_count(self):
        """Median of [1,2,3,4] = 2.5."""
        assert percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)

    def test_p0_is_min(self):
        assert percentile([10, 20, 30], 0) == pytest.approx(10.0)

    def test_p100_is_max(self):
        assert percentile([10, 20, 30], 100) == pytest.approx(30.0)

    def test_p95(self):
        """P95 of 1..100 should be ~95.05."""
        values = list(range(1, 101))
        p95 = percentile(values, 95)
        assert p95 == pytest.approx(95.05, rel=1e-2)

    def test_p25(self):
        values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        p25 = percentile(values, 25)
        assert p25 == pytest.approx(3.25)

    def test_single_value(self):
        assert percentile([42.0], 50) == pytest.approx(42.0)
        assert percentile([42.0], 95) == pytest.approx(42.0)

    def test_empty_list(self):
        assert percentile([], 50) == pytest.approx(0.0)

    def test_unsorted_input(self):
        """Should handle unsorted input correctly."""
        assert percentile([5, 1, 3, 2, 4], 50) == pytest.approx(3.0)

    def test_p75(self):
        values = [10, 20, 30, 40, 50, 60, 70, 80]
        p75 = percentile(values, 75)
        # rank = 0.75 * 7 = 5.25 -> interpolate between index 5 (60) and 6 (70)
        assert p75 == pytest.approx(62.5)
