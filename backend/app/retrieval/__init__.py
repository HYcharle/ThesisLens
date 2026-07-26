"""FinScope Hybrid Retrieval Engine.

A hybrid retrieval system combining BM25 full-text search with optional
vector search and domain-specific rules for financial document retrieval.

Architecture:
    query -> QueryParser -> DocumentCatalog (Stage 1) -> FTSIndex + Vector (Stage 2)
          -> Domain Rules -> Section Expansion -> Compress + Dedup -> Results

Graceful degradation: works with FTS + domain rules only when Embedding API
is not configured.

Usage:
    from app.retrieval import HybridRetriever, RetrievalResult, parse_query

    retriever = HybridRetriever()
    retriever.load_documents(chunks)
    results = retriever.retrieve("比亚迪2023年营业收入是多少？")
"""

from .compress import (
    compress_and_dedup,
    compress_chunk_text,
    compress_results,
    deduplicate_results,
)
from .fts import FTSIndex, SearchResult, tokenize, tokenize_query
from .hybrid import (
    DocumentCatalog,
    DocumentProfile,
    HybridRetriever,
    RetrievalConfig,
    RetrievalResult,
)
from .numerical import (
    CalculationResult,
    FinancialValue,
    analyze_financial_text,
    compute_cagr,
    compute_ratio,
    compute_yoy_growth,
    convert_unit,
    extract_financial_values,
    extract_indicator_terms,
    normalize_to_yuan,
    parse_number,
    parse_percentage,
)
from .query_parser import (
    DocumentType,
    IntentType,
    QueryIntent,
    expand_query_for_domain,
    parse_query,
)

__all__ = [
    # Hybrid retriever (main entry point)
    "HybridRetriever",
    "RetrievalResult",
    "RetrievalConfig",
    "DocumentCatalog",
    "DocumentProfile",
    # FTS
    "FTSIndex",
    "SearchResult",
    "tokenize",
    "tokenize_query",
    # Query parser
    "QueryIntent",
    "IntentType",
    "DocumentType",
    "parse_query",
    "expand_query_for_domain",
    # Compression
    "compress_results",
    "compress_chunk_text",
    "deduplicate_results",
    "compress_and_dedup",
    # Numerical
    "FinancialValue",
    "CalculationResult",
    "parse_number",
    "parse_percentage",
    "normalize_to_yuan",
    "convert_unit",
    "compute_yoy_growth",
    "compute_cagr",
    "compute_ratio",
    "extract_financial_values",
    "extract_indicator_terms",
    "analyze_financial_text",
]
