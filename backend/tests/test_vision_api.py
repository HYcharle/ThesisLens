"""API regression tests for direct multimodal image chat."""

import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_image_chat_persists_documents_and_conversation(
    client: AsyncClient,
    auth_headers: dict,
    workspace_id: str,
    tmp_path,
    monkeypatch,
):
    conversation = await client.post(
        "/api/conversations",
        json={"workspace_id": workspace_id, "title": "图片研究"},
        headers=auth_headers,
    )
    assert conversation.status_code == 201
    conversation_id = conversation.json()["id"]

    from app.api import vision as vision_api

    captured = {}

    async def fake_analyze(data_urls, question, history):
        captured["data_urls"] = data_urls
        captured["question"] = question
        captured["history"] = history
        return {
            "answer": "这是一张收入趋势图，2024 年数值最高。",
            "extracted_text": "收入趋势：2022 80，2023 95，2024 112",
            "content_type": "财务图表",
            "model": "qwen3-vl-flash",
        }

    monkeypatch.setattr(vision_api, "analyze_images", fake_analyze)
    monkeypatch.setattr(vision_api.settings, "storage_path", str(tmp_path))

    response = await client.post(
        f"/api/workspaces/{workspace_id}/vision/analyze",
        headers=auth_headers,
        data={"prompt": "这张图表达了什么？", "conversation_id": conversation_id},
        files=[("files", ("收入趋势.png", b"fake-png-content", "image/png"))],
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model"] == "qwen3-vl-flash"
    assert body["documents"][0]["status"] == "ready"
    assert captured["question"] == "这张图表达了什么？"
    assert captured["data_urls"][0].startswith("data:image/png;base64,")

    history = await client.get(
        f"/api/conversations/{conversation_id}/messages",
        headers=auth_headers,
    )
    assert history.status_code == 200
    messages = history.json()["items"]
    assert [message["role"] for message in messages] == ["user", "assistant"]
    assert "[[image:" in messages[0]["content"]
    assert "收入趋势图" in messages[1]["content"]

    existing = await client.post(
        f"/api/workspaces/{workspace_id}/vision/analyze",
        headers=auth_headers,
        data={
            "prompt": "再看一次原图",
            "conversation_id": conversation_id,
            "document_ids": body["documents"][0]["id"],
        },
    )
    assert existing.status_code == 200, existing.text
    assert existing.json()["documents"][0]["id"] == body["documents"][0]["id"]
