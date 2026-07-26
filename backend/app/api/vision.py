"""Direct multimodal chat endpoint for staged image attachments."""

from __future__ import annotations

import base64
import mimetypes
import os
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user, require_workspace_role
from app.config import settings
from app.database import get_session
from app.documents.vision import analyze_images
from app.models.agent import Conversation, Message
from app.models.document import (
    Document,
    DocumentChunk,
    DocumentPage,
    DocumentStatus,
    DocumentType,
)
from app.models.user import User, WorkspaceMember, WorkspaceRole

router = APIRouter()

ALLOWED_IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "gif", "webp"}
MAX_IMAGE_SIZE = 20 * 1024 * 1024
MAX_IMAGES = 4


def _extension(filename: str) -> str:
    return filename.rsplit(".", 1)[-1].lower() if "." in filename else ""


def _safe_filename(filename: str) -> str:
    basename = os.path.basename(filename).replace("..", "").replace("/", "").replace("\\", "")
    return f"{uuid.uuid4().hex[:12]}_{basename or 'image.png'}"


def _data_url(content: bytes, filename: str, content_type: str | None) -> str:
    mime = content_type or mimetypes.guess_type(filename)[0] or "image/png"
    encoded = base64.b64encode(content).decode("ascii")
    return f"data:{mime};base64,{encoded}"


@router.post("/workspaces/{workspace_id}/vision/analyze")
async def analyze_image_attachments(
    workspace_id: str,
    files: list[UploadFile] | None = File(None),
    document_ids: list[str] = Form(default=[]),
    prompt: str = Form(""),
    conversation_id: str | None = Form(None),
    _membership: WorkspaceMember = Depends(require_workspace_role(WorkspaceRole.EDITOR)),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    """Analyze original image bytes, persist the exchange, and index OCR text."""
    uploads = files or []
    if (not uploads and not document_ids) or len(uploads) + len(document_ids) > MAX_IMAGES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Attach between 1 and {MAX_IMAGES} images",
        )
    if conversation_id:
        conversation = (
            await session.execute(
                select(Conversation).where(Conversation.id == conversation_id)
            )
        ).scalar_one_or_none()
        if conversation is None:
            raise HTTPException(status_code=404, detail="Conversation not found")
        if (
            conversation.workspace_id != workspace_id
            or conversation.user_id != current_user.id
        ):
            raise HTTPException(status_code=403, detail="Conversation access denied")

    validated: list[tuple[UploadFile, bytes]] = []
    prepared: list[tuple[UploadFile, bytes, Path]] = []
    data_urls: list[str] = []
    existing_documents: list[Document] = []
    if document_ids:
        existing_result = await session.execute(
            select(Document).where(
                Document.id.in_(document_ids),
                Document.workspace_id == workspace_id,
            )
        )
        by_id = {document.id: document for document in existing_result.scalars().all()}
        for document_id in document_ids:
            document = by_id.get(document_id)
            if document is None or document.doc_type != DocumentType.IMAGE:
                raise HTTPException(status_code=400, detail=f"Image document not found: {document_id}")
            path = Path(document.file_path)
            if not path.exists():
                raise HTTPException(status_code=404, detail=f"Image file missing: {document.filename}")
            content = path.read_bytes()
            if not content or len(content) > MAX_IMAGE_SIZE:
                raise HTTPException(status_code=400, detail=f"Invalid image: {document.filename}")
            existing_documents.append(document)
            data_urls.append(_data_url(content, document.filename, document.mime_type))

    storage_dir = Path(settings.storage_path) / workspace_id
    for upload in uploads:
        filename = upload.filename or "image.png"
        if _extension(filename) not in ALLOWED_IMAGE_EXTENSIONS:
            raise HTTPException(status_code=400, detail=f"Not an image: {filename}")
        content = await upload.read()
        if not content or len(content) > MAX_IMAGE_SIZE:
            raise HTTPException(
                status_code=400,
                detail=f"Image {filename} is empty or exceeds 20MB",
            )
        validated.append((upload, content))
        data_urls.append(_data_url(content, filename, upload.content_type))

    storage_dir.mkdir(parents=True, exist_ok=True)
    for upload, content in validated:
        filename = upload.filename or "image.png"
        path = storage_dir / _safe_filename(filename)
        path.write_bytes(content)
        prepared.append((upload, content, path))

    history: list[dict] = []
    if conversation_id:
        history_result = await session.execute(
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.created_at.desc(), Message.id.desc())
            .limit(16)
        )
        history = [
            {"role": item.role, "content": item.content}
            for item in reversed(history_result.scalars().all())
        ]

    question = prompt.strip() or "请识别并说明图片内容"
    try:
        analysis = await analyze_images(data_urls, question, history)
    except Exception as exc:  # noqa: BLE001
        for _upload, _content, path in prepared:
            path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"图片识别失败：{exc}",
        ) from exc

    documents: list[Document] = list(existing_documents)
    for index, (upload, content, path) in enumerate(prepared):
        document = Document(
            id=str(uuid.uuid4()),
            workspace_id=workspace_id,
            filename=upload.filename or path.name,
            file_path=str(path),
            file_size=len(content),
            mime_type=upload.content_type,
            doc_type=DocumentType.IMAGE,
            status=DocumentStatus.READY,
            title=upload.filename or "图片附件",
            doc_category="image",
            total_pages=1,
        )
        session.add(document)
        await session.flush()
        indexed_text = (
            analysis["extracted_text"]
            if index == 0
            else f"同一轮多图附件：{upload.filename or path.name}"
        )
        session.add(
            DocumentPage(
                document_id=document.id,
                pdf_page_index=0,
                text_content=indexed_text,
                char_count=len(indexed_text),
            )
        )
        session.add(
            DocumentChunk(
                document_id=document.id,
                chunk_index=0,
                text=indexed_text,
                token_count=max(1, len(indexed_text) // 2),
                start_page=0,
                end_page=0,
                chunk_type="image_vision",
            )
        )
        documents.append(document)

    if conversation_id:
        attachment_markers = "\n".join(
            f"[[image:{document.id}:{document.filename}]]"
            for document in documents
        )
        message_time = datetime.now(timezone.utc)
        session.add(
            Message(
                id=str(uuid.uuid4()),
                conversation_id=conversation_id,
                role="user",
                content=f"{question}\n{attachment_markers}",
                created_at=message_time,
            )
        )
        session.add(
            Message(
                id=str(uuid.uuid4()),
                conversation_id=conversation_id,
                role="assistant",
                content=analysis["answer"],
                created_at=message_time + timedelta(microseconds=1),
            )
        )
        conversation = (
            await session.execute(
                select(Conversation).where(Conversation.id == conversation_id)
            )
        ).scalar_one()
        if not conversation.title:
            conversation.title = question[:80]

    await session.commit()
    return {
        **analysis,
        "documents": [
            {
                "id": document.id,
                "filename": document.filename,
                "status": document.status.value,
            }
            for document in documents
        ],
    }
