"""Document management routes: upload, list, detail, delete, reprocess, page content."""

import asyncio
import os
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, UploadFile, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user, require_workspace_role
from app.config import settings
from app.database import async_session_factory, get_session
from app.models.document import Document, DocumentPage, DocumentStatus, DocumentType
from app.models.user import User, WorkspaceMember, WorkspaceRole
from app.schemas.document import DocumentListResponse, DocumentResponse, PageResponse

router = APIRouter()

ALLOWED_EXTENSIONS = {"pdf", "docx", "xlsx", "txt", "html", "png", "jpg", "jpeg", "gif", "webp"}
MAX_FILE_SIZE = 100 * 1024 * 1024  # 100 MB

EXTENSION_TO_DOC_TYPE = {
    "pdf": DocumentType.PDF,
    "docx": DocumentType.DOCX,
    "xlsx": DocumentType.XLSX,
    "txt": DocumentType.TXT,
    "html": DocumentType.HTML,
    "png": DocumentType.IMAGE,
    "jpg": DocumentType.IMAGE,
    "jpeg": DocumentType.IMAGE,
    "gif": DocumentType.IMAGE,
    "webp": DocumentType.IMAGE,
}


def _sanitize_filename(filename: str) -> str:
    """Sanitize filename to prevent path traversal. Returns uuid-prefixed basename."""
    basename = os.path.basename(filename)
    # Remove any remaining path separators or dangerous chars
    basename = basename.replace("..", "").replace("/", "").replace("\\", "")
    if not basename:
        basename = "unnamed"
    return f"{uuid.uuid4().hex[:12]}_{basename}"


def _get_extension(filename: str) -> str:
    """Extract lowercase file extension."""
    return filename.rsplit(".", 1)[-1].lower() if "." in filename else ""


async def _run_pipeline_background(document_id: str, file_path: str) -> None:
    """Run the document processing pipeline in a background task with its own session."""
    from app.documents.pipeline import run_pipeline

    async with async_session_factory() as session:
        await run_pipeline(session, document_id, file_path)


@router.get(
    "/workspaces/{workspace_id}/documents",
    response_model=DocumentListResponse,
)
async def list_documents(
    workspace_id: str,
    status_filter: str | None = None,
    _membership: WorkspaceMember = Depends(require_workspace_role(WorkspaceRole.VIEWER)),
    session: AsyncSession = Depends(get_session),
):
    """List documents in a workspace, optionally filtered by status."""
    query = select(Document).where(Document.workspace_id == workspace_id)

    if status_filter:
        try:
            doc_status = DocumentStatus(status_filter)
            query = query.where(Document.status == doc_status)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid status filter: '{status_filter}'",
            )

    # Count total
    count_query = select(func.count()).select_from(query.subquery())
    total_result = await session.execute(count_query)
    total = total_result.scalar() or 0

    # Fetch documents
    query = query.order_by(Document.created_at.desc())
    result = await session.execute(query)
    documents = result.scalars().all()

    return DocumentListResponse(
        documents=[DocumentResponse.model_validate(d) for d in documents],
        total=total,
    )


@router.post(
    "/workspaces/{workspace_id}/documents",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    workspace_id: str,
    file: UploadFile,
    _membership: WorkspaceMember = Depends(require_workspace_role(WorkspaceRole.EDITOR)),
    session: AsyncSession = Depends(get_session),
):
    """Upload a document file, create a record, and trigger async parsing."""
    # Validate extension
    original_filename = file.filename or "unnamed"
    ext = _get_extension(original_filename)
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File type '.{ext}' not allowed. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )

    # Read file content and validate size
    content = await file.read()
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File too large. Maximum size is {MAX_FILE_SIZE // (1024 * 1024)}MB",
        )

    # Sanitize filename and save to storage
    safe_filename = _sanitize_filename(original_filename)
    storage_dir = Path(settings.storage_path) / workspace_id
    storage_dir.mkdir(parents=True, exist_ok=True)
    file_path = storage_dir / safe_filename

    with open(file_path, "wb") as f:
        f.write(content)

    # Create document record
    doc_type = EXTENSION_TO_DOC_TYPE.get(ext, DocumentType.PDF)
    document = Document(
        workspace_id=workspace_id,
        filename=original_filename,
        file_path=str(file_path),
        file_size=len(content),
        mime_type=file.content_type,
        doc_type=doc_type,
        status=DocumentStatus.UPLOADED,
    )
    session.add(document)
    await session.commit()
    await session.refresh(document)

    # Trigger async parsing pipeline in background
    asyncio.create_task(_run_pipeline_background(document.id, str(file_path)))

    return DocumentResponse.model_validate(document)


@router.get("/documents/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: str,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    """Get document detail with metadata. Requires workspace membership."""
    result = await session.execute(select(Document).where(Document.id == document_id))
    document = result.scalar_one_or_none()
    if not document:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")

    # Verify workspace membership
    membership_result = await session.execute(
        select(WorkspaceMember).where(
            WorkspaceMember.workspace_id == document.workspace_id,
            WorkspaceMember.user_id == current_user.id,
        )
    )
    if not membership_result.scalar_one_or_none():
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not a member of this workspace",
        )

    return DocumentResponse.model_validate(document)


@router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    document_id: str,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    """Delete a document (requires editor+ in the document's workspace)."""
    result = await session.execute(select(Document).where(Document.id == document_id))
    document = result.scalar_one_or_none()
    if not document:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")

    # Verify editor+ role
    membership_result = await session.execute(
        select(WorkspaceMember).where(
            WorkspaceMember.workspace_id == document.workspace_id,
            WorkspaceMember.user_id == current_user.id,
        )
    )
    membership = membership_result.scalar_one_or_none()
    if not membership:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not a member of this workspace",
        )
    from app.api.deps import ROLE_HIERARCHY

    if ROLE_HIERARCHY[membership.role] < ROLE_HIERARCHY[WorkspaceRole.EDITOR]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Requires at least 'editor' role",
        )

    # Use direct sqlite3 to delete (bypasses aiosqlite lock issues)
    from app.database import execute_write

    file_path = document.file_path
    await execute_write("DELETE FROM document_chunks WHERE document_id = ?", (document_id,))
    await execute_write("DELETE FROM document_pages WHERE document_id = ?", (document_id,))
    await execute_write("DELETE FROM documents WHERE id = ?", (document_id,))

    # Remove file from disk
    try:
        if file_path and os.path.exists(file_path):
            os.remove(file_path)
    except Exception:
        pass


@router.post("/documents/{document_id}/reprocess", response_model=DocumentResponse)
async def reprocess_document(
    document_id: str,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    """Re-trigger the parsing pipeline for a document (requires editor+)."""
    result = await session.execute(select(Document).where(Document.id == document_id))
    document = result.scalar_one_or_none()
    if not document:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")

    # Verify editor+ role
    membership_result = await session.execute(
        select(WorkspaceMember).where(
            WorkspaceMember.workspace_id == document.workspace_id,
            WorkspaceMember.user_id == current_user.id,
        )
    )
    membership = membership_result.scalar_one_or_none()
    if not membership:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not a member of this workspace",
        )
    from app.api.deps import ROLE_HIERARCHY

    if ROLE_HIERARCHY[membership.role] < ROLE_HIERARCHY[WorkspaceRole.EDITOR]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Requires at least 'editor' role",
        )

    # Verify file still exists
    if not Path(document.file_path).exists():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Source file no longer exists on disk",
        )

    # Reset status and clear previous data
    document.status = DocumentStatus.UPLOADED
    document.error_message = None
    await session.commit()
    await session.refresh(document)

    # Trigger pipeline in background
    asyncio.create_task(_run_pipeline_background(document.id, document.file_path))

    return DocumentResponse.model_validate(document)


@router.get("/documents/{document_id}/pages/{page_index}", response_model=PageResponse)
async def get_page_content(
    document_id: str,
    page_index: int,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    """Get text content of a specific page (0-based index). Requires workspace membership."""
    # Verify document exists
    doc_result = await session.execute(select(Document).where(Document.id == document_id))
    document = doc_result.scalar_one_or_none()
    if not document:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")

    # Verify workspace membership
    membership_result = await session.execute(
        select(WorkspaceMember).where(
            WorkspaceMember.workspace_id == document.workspace_id,
            WorkspaceMember.user_id == current_user.id,
        )
    )
    if not membership_result.scalar_one_or_none():
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not a member of this workspace",
        )

    # Fetch page
    page_result = await session.execute(
        select(DocumentPage).where(
            DocumentPage.document_id == document_id,
            DocumentPage.pdf_page_index == page_index,
        )
    )
    page = page_result.scalar_one_or_none()
    if not page:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Page {page_index} not found for this document",
        )

    return PageResponse.model_validate(page)


@router.get("/documents/{document_id}/file")
async def download_document_file(
    document_id: str,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    """Serve the original uploaded file (for PDF.js viewer). Requires workspace membership."""
    from fastapi.responses import FileResponse

    doc_result = await session.execute(select(Document).where(Document.id == document_id))
    document = doc_result.scalar_one_or_none()
    if not document:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")

    # Verify workspace membership
    membership_result = await session.execute(
        select(WorkspaceMember).where(
            WorkspaceMember.workspace_id == document.workspace_id,
            WorkspaceMember.user_id == current_user.id,
        )
    )
    if not membership_result.scalar_one_or_none():
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not a member of this workspace",
        )

    file_path = Path(document.file_path)
    if not file_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="File not found on disk",
        )

    return FileResponse(
        path=str(file_path),
        filename=document.filename,
        media_type=document.mime_type or "application/octet-stream",
    )
