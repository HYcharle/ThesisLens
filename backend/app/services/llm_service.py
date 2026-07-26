"""LLM Service - real model calls via DashScope (Qwen) with automatic fallback."""

import os
import httpx
import logging

logger = logging.getLogger(__name__)

# Model priority list - try in order, fallback when quota exhausted
MODEL_PRIORITY = [
    "qwen-turbo",
    "qwen-plus",
    "qwen-long",
    "qwen-max",
]

_current_model_idx = 0


def _get_api_key() -> str:
    from app.config import settings
    return settings.model_api_key or os.environ.get("MODEL_API_KEY", "")


def _get_base_url() -> str:
    from app.config import settings
    return settings.model_base_url or os.environ.get("MODEL_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")


async def llm_chat(
    messages: list[dict],
    max_tokens: int = 2000,
    temperature: float = 0.7,
    system_prompt: str | None = None,
) -> dict:
    """Call LLM with automatic model fallback. Returns {content, model, tokens}."""
    global _current_model_idx
    api_key = _get_api_key()
    base_url = _get_base_url()

    if not api_key:
        return {"content": "错误：未配置 MODEL_API_KEY", "model": "none", "tokens": 0}

    msgs = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.extend(messages)

    # Try models in priority order starting from current index
    for attempt in range(len(MODEL_PRIORITY)):
        idx = (_current_model_idx + attempt) % len(MODEL_PRIORITY)
        model = MODEL_PRIORITY[idx]
        try:
            async with httpx.AsyncClient(verify=False, timeout=60) as client:
                r = await client.post(
                    f"{base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={
                        "model": model,
                        "messages": msgs,
                        "max_tokens": max_tokens,
                        "temperature": temperature,
                    },
                )
                if r.status_code == 200:
                    data = r.json()
                    content = data["choices"][0]["message"]["content"]
                    tokens = data.get("usage", {}).get("total_tokens", 0)
                    _current_model_idx = idx  # stick with working model
                    return {"content": content, "model": model, "tokens": tokens}
                elif r.status_code == 429 or "quota" in r.text.lower() or "limit" in r.text.lower():
                    logger.warning(f"Model {model} quota exhausted, trying next...")
                    continue
                else:
                    logger.warning(f"Model {model} returned {r.status_code}: {r.text[:100]}")
                    continue
        except Exception as e:
            logger.warning(f"Model {model} failed: {e}")
            continue

    return {"content": "所有模型额度已用完，暂时无法回答。", "model": "none", "tokens": 0}


async def llm_chat_stream(
    messages: list[dict],
    max_tokens: int = 2000,
    temperature: float = 0.7,
    system_prompt: str | None = None,
):
    """Streaming LLM call. Yields content chunks as they arrive. Final yield is a dict with metadata."""
    global _current_model_idx
    import json as _json
    api_key = _get_api_key()
    base_url = _get_base_url()

    if not api_key:
        yield "错误：未配置 MODEL_API_KEY"
        yield {"model": "none", "tokens": 0}
        return

    msgs = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.extend(messages)

    for attempt in range(len(MODEL_PRIORITY)):
        idx = (_current_model_idx + attempt) % len(MODEL_PRIORITY)
        model = MODEL_PRIORITY[idx]
        try:
            async with httpx.AsyncClient(verify=False, timeout=90) as client:
                async with client.stream(
                    "POST",
                    f"{base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={
                        "model": model,
                        "messages": msgs,
                        "max_tokens": max_tokens,
                        "temperature": temperature,
                        "stream": True,
                    },
                ) as r:
                    if r.status_code == 200:
                        _current_model_idx = idx
                        total_content = ""
                        async for line in r.aiter_lines():
                            if not line.startswith("data: "):
                                continue
                            payload = line[6:]
                            if payload.strip() == "[DONE]":
                                break
                            try:
                                chunk = _json.loads(payload)
                                delta = chunk.get("choices", [{}])[0].get("delta", {})
                                content = delta.get("content", "")
                                if content:
                                    total_content += content
                                    yield content
                            except _json.JSONDecodeError:
                                continue
                        yield {"model": model, "tokens": len(total_content) // 2}
                        return
                    elif r.status_code == 429 or "quota" in (await r.aread()).decode(errors="ignore").lower():
                        continue
                    else:
                        continue
        except Exception as e:
            logger.warning(f"Stream model {model} failed: {e}")
            continue

    yield "所有模型额度已用完，暂时无法回答。"
    yield {"model": "none", "tokens": 0}


async def classify_intent(
    query: str,
    has_documents: bool = False,
    history: list[dict] | None = None,
) -> str:
    """Use LLM to classify user intent: chat / domain / web."""
    doc_context = ""
    if has_documents:
        doc_context = "\n重要上下文：用户已经上传了金融文档到工作空间。如果用户的问题可能是在询问已上传文档的内容（如'讲了啥'、'内容是什么'、'总结一下'、'里面说了什么'、'营业收入'等），应分类为 domain。"
    recent_history = history[-6:] if history else []
    history_context = ""
    if recent_history:
        import json

        history_context = (
            "\n会话上下文："
            + json.dumps(recent_history, ensure_ascii=False)[:3000]
            + "\n如果最新输入是省略主语的追问，应继承上一轮主题并保持其意图类型。"
        )
    result = await llm_chat(
        messages=[{
            "role": "user",
            "content": f"{history_context}\n最新输入：{query}",
        }],
        max_tokens=10,
        temperature=0,
        system_prompt=f"""你是一个意图分类器。根据用户输入，只输出以下三个词之一：
- chat：闲聊、问候、问你是谁、与金融文档完全无关的通用问答
- domain：需要从用户上传的金融文档（年报、合同、法规、保险条款、研报）中检索信息的问题
- web：需要联网搜索最新实时信息的问题（最新政策、今日行情等）
{doc_context}
只输出一个词，不要解释。""",
    )
    intent = result["content"].strip().lower()
    if intent in ("chat", "domain", "web"):
        return intent
    # Fallback heuristic
    if any(kw in query for kw in ["营收", "利润", "资产", "保险", "法规", "合同", "债券", "年报", "财务"]):
        return "domain"
    if any(kw in query for kw in ["最新", "今天", "最近", "新闻", "实时"]):
        return "web"
    return "chat"


async def chat_respond(query: str, history: list[dict] | None = None) -> dict:
    """General chat response via LLM."""
    msgs = history or []
    msgs.append({"role": "user", "content": query})
    return await llm_chat(
        messages=msgs,
        max_tokens=1000,
        system_prompt="你是 FinScope，一个金融长文档研究与风险审查 Agent。你接入了14万+条结构化金融文档（年报、合同、法规、保险条款、研报），也支持联网搜索。用中文自然回答用户问题，简洁专业。如果用户问你能做什么，介绍你的能力。",
    )


async def domain_respond(query: str, evidence_blocks: list[dict]) -> dict:
    """Generate answer from retrieved evidence via LLM."""
    evidence_text = ""
    for i, ev in enumerate(evidence_blocks[:6], 1):
        evidence_text += f"\n【证据{i}】来源: {ev.get('source','')}, 第{ev.get('page',0)+1}页, 章节: {ev.get('section_path','')}\n{ev.get('text','')[:500]}\n"

    return await llm_chat(
        messages=[{"role": "user", "content": f"用户问题：{query}\n\n以下是从金融文档中检索到的相关证据：\n{evidence_text}\n\n请基于以上证据回答用户问题。要求：\n1. 直接回答问题，引用具体数据和来源\n2. 标注证据出处（文档名+页码）\n3. 如果证据不足以完全回答，说明哪些信息缺失\n4. 用中文回答，专业简洁"}],
        max_tokens=2000,
        system_prompt="你是 FinScope 金融研究助手。基于检索到的文档证据回答用户问题。必须引用证据来源，不能编造数据。",
    )


async def web_respond(query: str, web_results: list[dict]) -> dict:
    """Generate answer from web search results via LLM."""
    web_text = ""
    for i, wr in enumerate(web_results[:5], 1):
        web_text += f"\n【结果{i}】{wr.get('title','')}\n来源: {wr.get('url','')}\n{wr.get('content','')[:400]}\n"

    return await llm_chat(
        messages=[{"role": "user", "content": f"用户问题：{query}\n\n以下是联网搜索到的最新信息：\n{web_text}\n\n请基于搜索结果回答用户问题，标注信息来源。"}],
        max_tokens=1500,
        system_prompt="你是 FinScope 金融研究助手。基于联网搜索结果回答用户关于最新信息的问题。标注来源链接。",
    )
