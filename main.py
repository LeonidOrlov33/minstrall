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

def check_auth(authorization: Optional[str]):
    if not PROXY_API_KEY:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token")
    token = authorization.split(" ", 1)[1].strip()
    if token != PROXY_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")

# ==== Основной эндпоинт чата ====
@app.post("/v1/chat/completions")
async def chat_completions(req: ChatRequest, authorization: Optional[str] = Header(None)):
    check_auth(authorization)
    if not MISTRAL_API_KEY:
        raise HTTPException(status_code=500, detail="MISTRAL_API_KEY not set")

    payload = req.model_dump(exclude_none=True)
    
    # Защита: если harness передает левую модель, принудительно меняем на Mistral
    if "deepseek" in payload.get("model", "").lower() or not payload.get("model"):
        payload["model"] = "mistral-small-latest"

    headers = {
        "Authorization": f"Bearer {MISTRAL_API_KEY}",
        "Content-Type": "application/json",
    }

    if req.stream:
        async def stream_generator():
            saw_finish_reason = False
            async with httpx.AsyncClient(timeout=120) as client:
                try:
                    async with client.stream("POST", MISTRAL_URL, json=payload, headers=headers) as r:
                        if r.status_code != 200:
                            error_body = await r.aread()
                            err_chunk = {
                                "id": "chatcmpl-error", "object": "chat.completion.chunk", "created": 1677610602, "model": payload["model"],
                                "choices": [{"index": 0, "delta": {"content": f"Ошибка API Mistral: {error_body.decode()}"}, "finish_reason": "stop"}]
                            }
                            yield f"data: {json.dumps(err_chunk)}\n\n"
                            yield "data: [DONE]\n\n"
                            return

                        async for line in r.aiter_lines():
                            if line.startswith("data: "):
                                data_str = line[len("data: "):]
                                if data_str == "[DONE]":
                                    break
                                try:
                                    chunk = json.loads(data_str)
                                    for choice in chunk.get("choices", []):
                                        if choice.get("finish_reason") is not None:
                                            saw_finish_reason = True
                                        elif "finish_reason" not in choice:
                                            choice["finish_reason"] = None
                                    yield f"data: {json.dumps(chunk)}\n\n"
                                except json.JSONDecodeError:
                                    pass
                    
                    if not saw_finish_reason:
                        final_chunk = {
                            "id": f"chatcmpl-{os.urandom(12).hex()}", "object": "chat.completion.chunk", "created": 1677610602, "model": payload["model"],
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
                        }
                        yield f"data: {json.dumps(final_chunk)}\n\n"
                    yield "data: [DONE]\n\n"
                except Exception as e:
                    err_chunk = {
                        "id": "chatcmpl-error", "object": "chat.completion.chunk", "created": 1677610602, "model": payload.get("model", "mistral-small-latest"),
                        "choices": [{"index": 0, "delta": {"content": f"Ошибка прокси: {str(e)}"}, "finish_reason": "stop"}]
                    }
                    yield f"data: {json.dumps(err_chunk)}\n\n"
                    yield "data: [DONE]\n\n"

        return StreamingResponse(stream_generator(), media_type="text/event-stream")

    async with httpx.AsyncClient(timeout=120) as client:
        r = await client.post(MISTRAL_URL, json=payload, headers=headers)
        return JSONResponse(content=r.json(), status_code=r.status_code)

# ==== Простой эндпоинт ====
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

# ==== Эндпоинты для получения списка моделей (со всех возможных путей) ====
AVAILABLE_MODELS = {
    "object": "list",
    "data": [
        {"id": "mistral-small-latest", "object": "model", "created": 1677610602, "owned_by": "mistralai"},
        {"id": "mistral-medium-latest", "object": "model", "created": 1677610602, "owned_by": "mistralai"},
        {"id": "mistral-large-latest", "object": "model", "created": 1677610602, "owned_by": "mistralai"},
        {"id": "open-mistral-nemo", "object": "model", "created": 1677610602, "owned_by": "mistralai"}
    ]
}

@app.get("/models")
@app.get("/v1/models")
@app.get("/model")
@app.get("/v1/model")
async def list_models():
    return AVAILABLE_MODELS

# Получение информации о конкретной модели (например, /v1/models/mistral-small-latest)
@app.get("/models/{model_id}")
@app.get("/v1/models/{model_id}")
async def get_model(model_id: str):
    return {"id": model_id, "object": "model", "created": 1677610602, "owned_by": "mistralai"}

@app.get("/")
async def root():
    return {"status": "ok", "service": "Mistral Proxy"}
