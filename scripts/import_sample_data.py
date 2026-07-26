"""FinScope sample data import script.

Imports sample documents from the samples/ directory, runs the parsing
pipeline on each, and prints a summary of results.

Usage:
    cd backend
    python ../scripts/import_sample_data.py

Prerequisites:
    - Database must be initialized (run scripts/init_db.py first)
    - Demo workspace must exist
"""

import asyncio
import sys
import time
from pathlib import Path

# Support both the repository layout (backend/app) and the container layout
# (/app/app) without relying on the process working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_ROOT = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND_ROOT if (BACKEND_ROOT / "app").is_dir() else PROJECT_ROOT))

from sqlalchemy import select

from app.database import async_session_factory, engine
from app.documents.pipeline import run_pipeline
from app.models.document import Document, DocumentStatus, DocumentType
from app.models.user import User, Workspace

# Directory containing sample documents
SAMPLES_DIR = PROJECT_ROOT / "samples"

# Map file extensions to document types
EXT_TO_DOC_TYPE = {
    ".pdf": DocumentType.PDF,
    ".docx": DocumentType.DOCX,
    ".xlsx": DocumentType.XLSX,
    ".txt": DocumentType.TXT,
    ".html": DocumentType.HTML,
}

SUPPORTED_EXTENSIONS = set(EXT_TO_DOC_TYPE.keys())


async def find_demo_workspace(session) -> Workspace | None:
    """Find the demo workspace created by init_db.py."""
    result = await session.execute(
        select(Workspace).where(Workspace.name == "演示工作区")
    )
    return result.scalar_one_or_none()


async def import_document(session, workspace: Workspace, file_path: Path) -> Document:
    """Create a document record and run the parsing pipeline."""
    doc_type = EXT_TO_DOC_TYPE.get(file_path.suffix.lower(), DocumentType.TXT)

    # Create storage directory
    storage_dir = Path("./data/uploads") / workspace.id
    storage_dir.mkdir(parents=True, exist_ok=True)

    # Copy file to storage
    import shutil
    dest_path = storage_dir / file_path.name
    shutil.copy2(file_path, dest_path)

    # Create document record
    document = Document(
        workspace_id=workspace.id,
        filename=file_path.name,
        file_path=str(dest_path),
        file_size=file_path.stat().st_size,
        mime_type="text/plain" if file_path.suffix == ".txt" else "application/octet-stream",
        doc_type=doc_type,
        status=DocumentStatus.UPLOADED,
    )
    session.add(document)
    await session.commit()
    await session.refresh(document)

    return document


async def main():
    """Import all sample documents and run the parsing pipeline."""
    print("=" * 60)
    print("FinScope Sample Data Import")
    print("=" * 60)

    # Check samples directory
    if not SAMPLES_DIR.exists():
        print(f"\n[error] Samples directory not found: {SAMPLES_DIR}")
        print("  Please ensure the samples/ directory exists at the project root.")
        sys.exit(1)

    # Find sample files
    sample_files = sorted(
        f for f in SAMPLES_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not sample_files:
        print(f"\n[warning] No supported sample files found in {SAMPLES_DIR}")
        print(f"  Supported extensions: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
        sys.exit(0)

    print(f"\nFound {len(sample_files)} sample file(s):")
    for f in sample_files:
        size_kb = f.stat().st_size / 1024
        print(f"  - {f.name} ({size_kb:.1f} KB)")

    # Find demo workspace
    print("\n[1/3] Locating demo workspace...")
    async with async_session_factory() as session:
        workspace = await find_demo_workspace(session)

    if not workspace:
        print("  [error] Demo workspace not found. Run scripts/init_db.py first.")
        sys.exit(1)

    print(f"  [ok] Found workspace: '{workspace.name}' (id={workspace.id})")

    # Import and process each document
    print(f"\n[2/3] Importing and processing documents...")
    results = []

    for file_path in sample_files:
        print(f"\n  Processing: {file_path.name}")
        start_time = time.time()

        async with async_session_factory() as session:
            # Create document record
            document = await import_document(session, workspace, file_path)
            print(f"    Document ID: {document.id}")

            # Run parsing pipeline
            pipeline_result = await run_pipeline(session, document.id, str(document.file_path))

        elapsed = time.time() - start_time

        status_info = {
            "filename": file_path.name,
            "document_id": document.id,
            "status": pipeline_result.status,
            "elapsed_s": round(elapsed, 2),
        }

        if pipeline_result.status == "ready":
            parse = pipeline_result.parse_result
            chunk = pipeline_result.chunk_result
            status_info["pages"] = parse.total_pages if parse else 0
            status_info["chunks"] = chunk.total_chunks if chunk else 0
            status_info["sections"] = len(chunk.sections) if chunk else 0
            status_info["tables"] = len(pipeline_result.tables)
            status_info["entity"] = pipeline_result.metadata.entity_name if pipeline_result.metadata else None
            status_info["year"] = pipeline_result.metadata.report_year if pipeline_result.metadata else None
            print(f"    [ok] Status: READY ({elapsed:.1f}s)")
            print(f"         Pages: {status_info['pages']}, Chunks: {status_info['chunks']}, "
                  f"Sections: {status_info['sections']}, Tables: {status_info['tables']}")
            if status_info["entity"]:
                print(f"         Entity: {status_info['entity']}, Year: {status_info['year']}")
        else:
            status_info["error"] = pipeline_result.error
            print(f"    [fail] Status: FAILED ({elapsed:.1f}s)")
            print(f"           Error: {pipeline_result.error}")

        if pipeline_result.warnings:
            for w in pipeline_result.warnings[:3]:
                print(f"    [warn] {w}")

        results.append(status_info)

    # Print summary
    print(f"\n[3/3] Import Summary")
    print("-" * 60)
    print(f"{'File':<35} {'Status':<10} {'Pages':<7} {'Chunks':<8} {'Time':<8}")
    print("-" * 60)
    for r in results:
        pages = r.get("pages", "-")
        chunks = r.get("chunks", "-")
        print(f"{r['filename']:<35} {r['status']:<10} {str(pages):<7} {str(chunks):<8} {r['elapsed_s']:<8.1f}s")
    print("-" * 60)

    success_count = sum(1 for r in results if r["status"] == "ready")
    fail_count = len(results) - success_count
    total_time = sum(r["elapsed_s"] for r in results)

    print(f"\nTotal: {len(results)} files | Success: {success_count} | Failed: {fail_count} | Time: {total_time:.1f}s")

    if success_count > 0:
        print(f"\nDocuments are now ready for querying. You can:")
        print(f"  1. Start the API server: uvicorn app.main:app --reload")
        print(f"  2. Login with demo@finscope.ai / demo123")
        print(f"  3. Open the workspace '{workspace.name}' and start a research run")

    print("\n" + "=" * 60)

    # Dispose engine
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
