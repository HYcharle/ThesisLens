"""Document parsing pipeline for FinScope.

Provides multi-format document parsing, structural chunking with Chinese
heading hierarchy recovery, financial table extraction, and metadata
extraction for Chinese financial documents.

Pipeline stages: parse -> chunk -> extract tables -> extract metadata
Status machine: UPLOADED -> PARSING -> CHUNKING -> INDEXING -> READY / FAILED
"""

from .chunker import Chunk, ChunkResult, build_structural_chunks
from .metadata import DocumentMetadata, extract_metadata
from .parser import ParsedPage, ParseResult, parse_document
from .pipeline import PipelineResult, run_pipeline
from .table_extractor import ExtractedTable, TableCell, extract_tables_from_chunks

__all__ = [
    # Parser
    "ParsedPage",
    "ParseResult",
    "parse_document",
    # Chunker
    "Chunk",
    "ChunkResult",
    "build_structural_chunks",
    # Table extraction
    "ExtractedTable",
    "TableCell",
    "extract_tables_from_chunks",
    # Metadata
    "DocumentMetadata",
    "extract_metadata",
    # Pipeline
    "PipelineResult",
    "run_pipeline",
]
