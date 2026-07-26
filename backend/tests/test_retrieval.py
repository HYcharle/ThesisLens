"""Tests for app.retrieval - FTS, query parser, compression, and hybrid retrieval."""

import pytest

from app.retrieval.compress import (
    compress_chunk_text,
    compress_results,
    deduplicate_results,
)
from app.retrieval.fts import FTSIndex, tokenize, tokenize_query
from app.retrieval.hybrid import HybridRetriever, RetrievalResult
from app.retrieval.query_parser import (
    DocumentType,
    IntentType,
    parse_query,
)

# ---------------------------------------------------------------------------
# Sample data
# ---------------------------------------------------------------------------

SAMPLE_CHUNKS = [
    {
        "chunk_id": "0",
        "document_id": "doc_byd_2023",
        "text": "比亚迪股份有限公司2023年年度报告。公司营业收入为6023.15亿元，同比增长42.04%。",
        "page": 0,
        "section_path": ["第一章 公司概况"],
        "chunk_type": "paragraph",
        "year": "2023",
        "domain": "financial_report",
    },
    {
        "chunk_id": "1",
        "document_id": "doc_byd_2023",
        "text": "净利润为300.41亿元，同比增长80.72%。归属于上市公司股东的净利润为300.41亿元。",
        "page": 1,
        "section_path": ["第一章 公司概况", "一、主要会计数据"],
        "chunk_type": "paragraph",
        "year": "2023",
        "domain": "financial_report",
    },
    {
        "chunk_id": "2",
        "document_id": "doc_byd_2023",
        "text": "公司新能源汽车销量达到302.44万辆，同比增长61.86%。研发投入为186.54亿元。",
        "page": 2,
        "section_path": ["第二章 业务回顾"],
        "chunk_type": "paragraph",
        "year": "2023",
        "domain": "financial_report",
    },
    {
        "chunk_id": "0",
        "document_id": "doc_regulation",
        "text": "《反洗钱法》第三条规定：金融机构应当依法采取预防、监控措施，建立健全客户身份识别制度。",
        "page": 0,
        "section_path": ["第一章 总则"],
        "chunk_type": "clause",
        "domain": "regulation",
    },
    {
        "chunk_id": "1",
        "document_id": "doc_regulation",
        "text": "金融机构不得为身份不明的客户提供服务或者与其进行交易，不得为客户开立匿名账户或者假名账户。",
        "page": 1,
        "section_path": ["第二章 客户身份识别"],
        "chunk_type": "clause",
        "domain": "regulation",
    },
]


# ---------------------------------------------------------------------------
# BM25 FTS index building and search
# ---------------------------------------------------------------------------


class TestFTSIndex:
    """Test FTSIndex build and search."""

    @pytest.fixture
    def fts_index(self):
        index = FTSIndex()
        index.build(SAMPLE_CHUNKS)
        return index

    def test_build_sets_built_flag(self, fts_index):
        assert fts_index.is_built is True

    def test_build_counts_chunks(self, fts_index):
        assert fts_index.chunk_count == len(SAMPLE_CHUNKS)

    def test_search_relevant_result(self, fts_index):
        """Search for 营业收入 should return the relevant chunk."""
        results = fts_index.search("营业收入同比增长")
        assert len(results) > 0
        # Top result should mention 营业收入
        assert "营业收入" in results[0].text

    def test_search_with_document_filter(self, fts_index):
        """Filtering by document_id should restrict results."""
        results = fts_index.search("营业收入", document_ids=["doc_byd_2023"])
        assert all(r.document_id == "doc_byd_2023" for r in results)

    def test_search_no_results_for_gibberish(self, fts_index):
        """Nonsense query should return empty or very low results."""
        results = fts_index.search("xyzzy foobar baz")
        # May return empty or very low-score results
        assert len(results) == 0 or results[0].score < 1.0

    def test_search_respects_limit(self, fts_index):
        results = fts_index.search("公司", limit=2)
        assert len(results) <= 2

    def test_search_scores_descending(self, fts_index):
        results = fts_index.search("营业收入 净利润")
        if len(results) > 1:
            for i in range(len(results) - 1):
                assert results[i].score >= results[i + 1].score

    def test_get_document_ids(self, fts_index):
        doc_ids = fts_index.get_document_ids()
        assert "doc_byd_2023" in doc_ids
        assert "doc_regulation" in doc_ids

    def test_get_chunks_for_document(self, fts_index):
        chunks = fts_index.get_chunks_for_document("doc_byd_2023")
        assert len(chunks) == 3

    def test_multi_probe_search(self, fts_index):
        """Multi-probe search should merge results from multiple queries."""
        results = fts_index.search_multi_probe(
            ["营业收入", "净利润"],
            document_ids=["doc_byd_2023"],
        )
        assert len(results) > 0

    def test_empty_index_search(self):
        """Searching an empty index should return empty list."""
        index = FTSIndex()
        results = index.search("test")
        assert results == []


# ---------------------------------------------------------------------------
# Tokenization
# ---------------------------------------------------------------------------


class TestTokenization:
    """Test tokenize and tokenize_query functions."""

    def test_tokenize_chinese(self):
        tokens = tokenize("营业收入同比增长")
        assert len(tokens) > 0
        # Should contain meaningful terms
        assert any("营业" in t or "收入" in t for t in tokens)

    def test_tokenize_numbers(self):
        tokens = tokenize("6023.15亿元")
        assert any("6023" in t for t in tokens)

    def test_tokenize_query_dedup(self):
        tokens = tokenize_query("营业收入营业收入")
        # Should deduplicate
        assert tokens.count("营业收入") <= 2  # May appear as n-gram + full

    def test_tokenize_query_max_terms(self):
        long_text = " ".join(f"词语{i}" for i in range(100))
        tokens = tokenize_query(long_text, max_terms=10)
        assert len(tokens) <= 10


# ---------------------------------------------------------------------------
# Query parser
# ---------------------------------------------------------------------------


class TestQueryParser:
    """Test parse_query entity extraction, year extraction, indicator detection."""

    def test_entity_extraction(self):
        intent = parse_query("比亚迪股份有限公司2023年营业收入是多少？")
        assert len(intent.entities) > 0
        assert any("比亚迪" in e for e in intent.entities)

    def test_year_extraction(self):
        intent = parse_query("比亚迪2023年营业收入是多少？")
        assert "2023" in intent.years

    def test_year_range_extraction(self):
        intent = parse_query("2020-2023年营业收入变化")
        assert "2020" in intent.years
        assert "2023" in intent.years
        assert "2021" in intent.years
        assert "2022" in intent.years

    def test_indicator_detection(self):
        intent = parse_query("比亚迪2023年营业收入同比增长多少？")
        assert "营业收入" in intent.indicators

    def test_intent_type_growth(self):
        intent = parse_query("营业收入同比增长多少？")
        assert intent.intent_type == IntentType.GROWTH_RATE

    def test_intent_type_comparison(self):
        intent = parse_query("比亚迪和特斯拉的营业收入对比")
        assert intent.intent_type == IntentType.COMPARISON

    def test_intent_type_regulation(self):
        intent = parse_query("反洗钱法对金融机构有什么规定？")
        assert intent.intent_type == IntentType.REGULATION

    def test_intent_type_calculation(self):
        intent = parse_query("计算营业收入占总资产的比例")
        assert intent.intent_type == IntentType.CALCULATION

    def test_document_type_detection_financial(self):
        intent = parse_query("比亚迪2023年年度报告中的营业收入")
        assert intent.document_type == DocumentType.FINANCIAL_REPORT

    def test_document_type_detection_regulation(self):
        intent = parse_query("反洗钱法规对金融机构的合规要求")
        assert intent.document_type == DocumentType.REGULATION

    def test_regulation_name_extraction(self):
        intent = parse_query("《反洗钱法》对金融机构有什么要求？")
        assert len(intent.regulation_names) > 0
        assert any("反洗钱" in r for r in intent.regulation_names)

    def test_probes_generated(self):
        intent = parse_query("比亚迪2023年营业收入同比增长多少？")
        assert len(intent.probes) >= 1
        assert intent.raw_query in intent.probes

    def test_empty_query(self):
        intent = parse_query("")
        assert intent.raw_query == ""
        assert intent.entities == []

    def test_negation_detection(self):
        intent = parse_query("金融机构不得为身份不明的客户提供服务")
        assert intent.is_negation is True

    def test_temporal_scope(self):
        intent = parse_query("2023年营业收入")
        assert intent.has_temporal_scope is True


# ---------------------------------------------------------------------------
# Evidence compression
# ---------------------------------------------------------------------------


class TestCompression:
    """Test evidence compression and deduplication."""

    def _make_result(self, chunk_id, doc_id, text, score=1.0, **kwargs):
        return RetrievalResult(
            chunk_id=chunk_id,
            document_id=doc_id,
            text=text,
            score=score,
            **kwargs,
        )

    def test_short_text_not_compressed(self):
        """Text shorter than max_chars should not be modified."""
        text = "营业收入为6023亿元。"
        result = compress_chunk_text(text, "营业收入", max_chars=800)
        assert result == text

    def test_long_text_compressed(self):
        """Text longer than max_chars should be compressed."""
        text = "公司营业收入为6023亿元。" * 100  # Very long
        result = compress_chunk_text(text, "营业收入", max_chars=200)
        assert len(result) <= 250  # Allow some overhead for prefix

    def test_compression_preserves_numbers(self):
        """Compression should preserve sentences with matching numbers."""
        text = (
            "公司成立于1995年。"
            "2023年营业收入为6023.15亿元。"
            "公司有很多员工。"
            "净利润为300.41亿元。"
            "公司总部位于深圳。" * 20
        )
        result = compress_chunk_text(text, "2023年营业收入6023", max_chars=300)
        # Should preserve the sentence with 6023
        assert "6023" in result

    def test_compression_preserves_negation(self):
        """Compression should preserve negation patterns."""
        text = (
            "金融机构不得为身份不明的客户提供服务。"
            + "这是一段普通的描述文本。" * 50
        )
        result = compress_chunk_text(text, "客户服务", max_chars=200)
        assert "不得" in result

    def test_dedup_exact_duplicates(self):
        """Exact duplicate (same doc_id + chunk_id) should be removed."""
        results = [
            self._make_result("0", "doc1", "text A", score=2.0),
            self._make_result("0", "doc1", "text A", score=1.0),
        ]
        deduped = deduplicate_results(results)
        assert len(deduped) == 1
        assert deduped[0].score == 2.0  # Keep highest score

    def test_dedup_near_duplicates(self):
        """Near-duplicate texts should be removed."""
        text_base = "公司营业收入为6023亿元同比增长42%"
        results = [
            self._make_result("0", "doc1", text_base, score=2.0),
            self._make_result("1", "doc1", text_base + "。", score=1.0),  # Nearly identical
        ]
        deduped = deduplicate_results(results, text_similarity_threshold=0.8)
        assert len(deduped) == 1

    def test_dedup_different_texts_kept(self):
        """Genuinely different texts should be kept."""
        results = [
            self._make_result("0", "doc1", "营业收入为6023亿元", score=2.0),
            self._make_result("1", "doc1", "反洗钱法第三条规定金融机构应当", score=1.0),
        ]
        deduped = deduplicate_results(results)
        assert len(deduped) == 2

    def test_compress_results_batch(self):
        """Batch compression should respect total char budget."""
        results = [
            self._make_result(str(i), "doc1", "x" * 500, score=float(10 - i))
            for i in range(20)
        ]
        compressed = compress_results(results, "test", max_per_chunk=200, max_total_chars=2000)
        total_chars = sum(len(r.text) for r in compressed)
        assert total_chars <= 2100  # Allow small overhead


# ---------------------------------------------------------------------------
# Hybrid retrieval with FTS only (no vector)
# ---------------------------------------------------------------------------


class TestHybridRetrieval:
    """Test HybridRetriever with FTS only (no vector search configured)."""

    @pytest.fixture
    def retriever(self):
        r = HybridRetriever()
        r.load_documents(SAMPLE_CHUNKS)
        return r

    def test_is_loaded(self, retriever):
        assert retriever.is_loaded is True

    def test_retrieve_returns_results(self, retriever):
        results = retriever.retrieve("比亚迪2023年营业收入是多少？")
        assert len(results) > 0

    def test_retrieve_relevant_content(self, retriever):
        results = retriever.retrieve("比亚迪2023年营业收入")
        # Top result should contain 营业收入
        assert any("营业收入" in r.text for r in results[:3])

    def test_retrieve_with_document_filter(self, retriever):
        results = retriever.retrieve(
            "营业收入",
            document_ids=["doc_byd_2023"],
        )
        assert all(r.document_id == "doc_byd_2023" for r in results)

    def test_retrieve_respects_limit(self, retriever):
        results = retriever.retrieve("公司", limit=2)
        assert len(results) <= 2

    def test_retrieve_empty_when_not_loaded(self):
        r = HybridRetriever()
        results = r.retrieve("test")
        assert results == []

    def test_list_documents(self, retriever):
        docs = retriever.list_documents()
        assert "doc_byd_2023" in docs
        assert "doc_regulation" in docs

    def test_retrieve_regulation_query(self, retriever):
        """Regulation queries should find regulation documents."""
        results = retriever.retrieve("反洗钱法对金融机构的要求")
        assert any(r.document_id == "doc_regulation" for r in results)

    def test_results_have_scores(self, retriever):
        results = retriever.retrieve("营业收入")
        for r in results:
            assert r.score > 0

    def test_results_sorted_by_score(self, retriever):
        results = retriever.retrieve("营业收入 净利润 研发")
        if len(results) > 1:
            for i in range(len(results) - 1):
                assert results[i].score >= results[i + 1].score
