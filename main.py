import os
import json
import httpx
from typing import List, Optional, Union, Dict, Any
from fastapi import FastAPI, HTTPException, Header
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel

# ==== ENV ====
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
PROXY_API_KEY   = os.getenv("PROXY_API_KEY")
MISTRAL_URL     = "https://api.mistral.ai/v1/chat/completions"

app = FastAPI(title="Mistral Proxy API")

# ==== Модели ====
class Message(BaseModel):
    role: str
    content: Union[str, List[Dict[str, Any]]]

class ChatRequest(BaseModel):
    model: str = "mistral-small-latest"
    messages: List[Message]
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = None
    top_p: Optional[float] = None
    stream: Optional[bool] = False

class SimpleChat(BaseModel):
    prompt: str
    model: str = "mistral-small-latest"
    system: Optional[str] = "Ты полезный ассистент. Отвечай по-русски."

# ==== Проверка авторизации ====
def check_auth(authorization: Optional[str]):
    if not PROXY_API_KEY:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token")
    token = authorization.split(" ", 1)[1].strip()
    if token != PROXY_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")

# ==== Эндпоинт в стиле OpenAI с исправленным стримингом ====
@app.post("/v1/chat/completions")
async def chat_completions(req: ChatRequest, authorization: Optional[str] = Header(None)):
    check_auth(authorization)
    if not MISTRAL_API_KEY:
        raise HTTPException(status_code=500, detail="MISTRAL_API_KEY not set")

    payload = req.model_dump(exclude_none=True)
    headers = {
        "Authorization": f"Bearer {MISTRAL_API_KEY}",
        "Content-Type": "application/json",
    }

    if req.stream:
        async def stream_generator():
            async with httpx.AsyncClient(timeout=120) as client:
                try:
                    async with client.stream("POST", MISTRAL_URL, json=payload, headers=headers) as r:
                        r.raise_for_status()
                        async for line in r.aiter_lines():
                            if line.startswith("data: "):
                                data_str = line[len("data: "):]
                                if data_str == "[DONE]":
                                    yield "data: [DONE]\n\n"
                                    break
                                try:
                                    chunk = json.loads(data_str)
                                    # Гарантируем наличие finish_reason в каждом чанке (null для промежуточных)
                                    for choice in chunk.get("choices", []):
                                        if "finish_reason" not in choice:
                                            choice["finish_reason"] = None
                                    yield f"data: {json.dumps(chunk)}\n\n"
                                except json.JSONDecodeError:
                                    yield f"data: {data_str}\n\n"
                except httpx.HTTPStatusError as e:
                    # Прокидываем ошибку от Mistral, чтобы клиент её увидел
                    error_detail = await e.response.aread()
                    yield f"data: {json.dumps({'error': error_detail.decode()})}\n\n"
                except Exception as e:
                    yield f"data: {json.dumps({'error': str(e)})}\n\n"

        return StreamingResponse(stream_generator(), media_type="text/event-stream")

    # Не-стриминговый режим (без изменений)
    async with httpx.AsyncClient(timeout=120) as client:
        r = await client.post(MISTRAL_URL, json=payload, headers=headers)
        return JSONResponse(content=r.json(), status_code=r.status_code)

# ==== Простой эндпоинт и список моделей (без изменений) ====
@app.post("/chat")
async def simple_chat(req: SimpleChat, authorization: Optional[str] = Header(None)):
    check_auth(authorization)
    if not MISTRAL_API_KEY:
        raise HTTPException(status_code=500, detail="MISTRAL_API_KEY not set")
    messages = []
    if req.system:
        messages.append({"role": "system", "content": req.system})
    messages.append({"role": "user", "content": req.prompt})
    payload = {"model": req.model, "messages": messages}
    headers = {"Authorization": f"Bearer {MISTRAL_API_KEY}", "Content-Type": "application/json"}
    async with httpx.AsyncClient(timeout=120) as client:
        r = await client.post(MISTRAL_URL, json=payload, headers=headers)
        data = r.json()
    try:
        answer = data["choices"][0]["message"]["content"]
    except Exception:
        answer = data
    return {"answer": answer, "raw": data}

@app.get("/v1/models")
@app.get("/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {"id": "mistral-small-latest", "object": "model", "created": 1677610602, "owned_by": "mistralai"},
            {"id": "mistral-medium-latest", "object": "model", "created": 1677610602, "owned_by": "mistralai"},
            {"id": "mistral-large-latest", "object": "model", "created": 1677610602, "owned_by": "mistralai"},
            {"id": "open-mistral-nemo", "object": "model", "created": 1677610602, "owned_by": "mistralai"}
        ]
    }

@app.get("/")
async def root():
    return {"status": "ok", "service": "Mistral Proxy", "endpoints": ["/v1/chat/completions", "/chat", "/docs"]}
