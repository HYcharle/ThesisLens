"""Multimodal OCR fallback for images and scanned PDF pages."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import mimetypes
from pathlib import Path
from typing import Any

import httpx

from app.config import settings

from .parser import ParseResult

logger = logging.getLogger(__name__)

VISION_PROMPT = """你是金融文档视觉解析器。请完整识别图片中的可见内容：
1. 按阅读顺序转写所有文字，不要概括或省略数字；
2. 表格用 Markdown 表格表示，保留表头、年份、金额单位、百分比和负数；
3. 对图表补充标题、图例和关键数值；
4. 无法确认的字符用 [无法识别] 标记，禁止猜测。
只输出识别结果，不要解释处理过程。"""


def _image_data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def _render_pdf_pages(path: Path, page_indexes: list[int]) -> dict[int, str]:
    import fitz

    rendered: dict[int, str] = {}
    document = fitz.open(str(path))
    try:
        for page_index in page_indexes:
            page = document[page_index]
            pixmap = page.get_pixmap(matrix=fitz.Matrix(1.8, 1.8), alpha=False)
            encoded = base64.b64encode(pixmap.tobytes("jpeg", jpg_quality=85)).decode("ascii")
            rendered[page_index] = f"data:image/jpeg;base64,{encoded}"
    finally:
        document.close()
    return rendered


def _configured_models() -> list[str]:
    """Return a stable, de-duplicated Alibaba vision fallback chain."""
    candidates = [
        settings.vision_model,
        *settings.vision_fallback_models.split(","),
    ]
    return list(dict.fromkeys(model.strip() for model in candidates if model.strip()))


async def _request_vision(
    data_urls: list[str],
    prompt: str,
) -> tuple[str, str]:
    api_key = settings.vision_api_key or settings.model_api_key
    if not api_key:
        return "", ""
    base_url = (settings.vision_base_url or settings.model_base_url).rstrip("/")
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    content.extend(
        {"type": "image_url", "image_url": {"url": data_url}}
        for data_url in data_urls
    )
    last_error = "No vision model attempted"
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(120, connect=15),
        verify=settings.ssl_verify,
    ) as client:
        for model in _configured_models():
            payload = {
                "model": model,
                "temperature": 0,
                "max_tokens": 6000,
                "messages": [{"role": "user", "content": content}],
            }
            try:
                response = await client.post(
                    f"{base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
                if response.status_code != 200:
                    last_error = f"{model}: HTTP {response.status_code} {response.text[:300]}"
                    logger.warning("Vision route failed, trying next model: %s", last_error)
                    continue
                result_content = (
                    response.json()
                    .get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                )
                if isinstance(result_content, list):
                    text = "\n".join(
                        str(item.get("text", ""))
                        for item in result_content
                        if isinstance(item, dict)
                    )
                else:
                    text = str(result_content or "").strip()
                if text:
                    return text, model
                last_error = f"{model}: empty response"
            except Exception as exc:  # noqa: BLE001
                last_error = f"{model}: {type(exc).__name__}: {exc}"
                logger.warning("Vision route failed, trying next model: %s", last_error)
    raise RuntimeError(f"All Alibaba vision models failed. Last error: {last_error}")


async def _recognize(data_url: str, page_label: str) -> str:
    content, _model = await _request_vision(
        [data_url],
        f"{VISION_PROMPT}\n当前内容：{page_label}",
    )
    return content


async def analyze_images(
    data_urls: list[str],
    question: str,
    conversation_history: list[dict] | None = None,
) -> dict[str, str]:
    """Answer a user question from original image bytes and return OCR text."""
    history = json.dumps(
        (conversation_history or [])[-8:],
        ensure_ascii=False,
    )[:4000]
    prompt = f"""你是 FinScope 金融研究 Agent 的视觉分析模块。
请直接查看所附原始图片，先识别其中的文字、表格、数字、图表和界面元素，再回答用户问题。
如果是截图，应明确说明它是什么界面或对象；如果无法确定，应具体说明看到了什么，不要泛泛解释词语。
延续会话上下文，但以图片可见内容为事实依据。

会话上下文：
{history or "无"}

用户问题：{question or "请识别并说明图片内容"}

只输出严格 JSON：
{{
  "answer": "针对问题的中文回答",
  "extracted_text": "按阅读顺序提取的可见文字、表格与关键数字",
  "content_type": "图片类型，例如财务报表、网页截图、软件界面、图表或照片"
}}"""
    raw_content, model = await _request_vision(data_urls, prompt)
    normalized = raw_content.strip()
    if normalized.startswith("```"):
        normalized = "\n".join(
            line for line in normalized.splitlines()
            if not line.strip().startswith("```")
        ).strip()
    try:
        parsed = json.loads(normalized)
        answer = str(parsed.get("answer") or "").strip()
        extracted_text = str(parsed.get("extracted_text") or "").strip()
        content_type = str(parsed.get("content_type") or "image").strip()
    except (json.JSONDecodeError, TypeError, AttributeError):
        answer = raw_content.strip()
        extracted_text = raw_content.strip()
        content_type = "image"
    return {
        "answer": answer or "未能从图片中获得有效回答。",
        "extracted_text": extracted_text or answer,
        "content_type": content_type,
        "model": model,
    }


async def enrich_with_vision(path: Path, parse_result: ParseResult) -> bool:
    """Fill missing image/scanned-page text through a multimodal model."""
    api_key = settings.vision_api_key or settings.model_api_key
    if not api_key:
        parse_result.warnings.append(
            "未配置 VISION_API_KEY/MODEL_API_KEY，无法启用多模态图片识别。"
        )
        return False

    suffix = path.suffix.lower()
    if suffix in {".png", ".jpg", ".jpeg", ".gif", ".webp"}:
        text = await _recognize(_image_data_url(path), path.name)
        if not text:
            return False
        parse_result.pages[0].text = text
        parse_result.pages[0].char_count = len(text)
        parse_result.full_text = text
        parse_result.metadata["vision_model"] = "auto:" + ",".join(_configured_models())
        parse_result.metadata["vision_pages"] = 1
        return True

    if suffix != ".pdf":
        return False

    low_text_pages = [
        page.pdf_page_index for page in parse_result.pages if len(page.text.strip()) < 50
    ]
    if not low_text_pages:
        return False

    selected = low_text_pages[: settings.vision_max_pages]
    rendered = await asyncio.to_thread(_render_pdf_pages, path, selected)
    semaphore = asyncio.Semaphore(2)

    async def recognize_page(page_index: int) -> tuple[int, str]:
        async with semaphore:
            try:
                return page_index, await _recognize(
                    rendered[page_index],
                    f"{path.name} 第 {page_index + 1} 页",
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Vision OCR failed for %s page %d: %s", path.name, page_index + 1, exc)
                return page_index, ""

    recognized = await asyncio.gather(*(recognize_page(index) for index in selected))
    success_count = 0
    by_index = {page.pdf_page_index: page for page in parse_result.pages}
    for page_index, text in recognized:
        if text:
            page = by_index[page_index]
            page.text = text
            page.char_count = len(text)
            success_count += 1

    if not success_count:
        return False
    parse_result.full_text = "\n\n".join(page.text for page in parse_result.pages)
    parse_result.metadata["vision_model"] = "auto:" + ",".join(_configured_models())
    parse_result.metadata["vision_pages"] = success_count
    if len(low_text_pages) > len(selected):
        parse_result.warnings.append(
            f"扫描页共 {len(low_text_pages)} 页，本次按配置识别前 {len(selected)} 页。"
        )
    return True
