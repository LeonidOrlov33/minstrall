import os
import httpx
from typing import List, Optional, Union, Dict, Any
from fastapi import FastAPI, HTTPException, Header, Request
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel

# ==== ENV ====
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")      # ключ от Mistral
PROXY_API_KEY   = os.getenv("PROXY_API_KEY")        # свой ключ для защиты (необязательно)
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
        return  # защита выключена
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token")
    token = authorization.split(" ", 1)[1].strip()
    if token != PROXY_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")


# ==== Эндпоинт в стиле OpenAI ====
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
        async def streamer():
            async with httpx.AsyncClient(timeout=120) as client:
                async with client.stream("POST", MISTRAL_URL, json=payload, headers=headers) as r:
                    async for chunk in r.aiter_bytes():
                        yield chunk
        return StreamingResponse(streamer(), media_type="text/event-stream")

    async with httpx.AsyncClient(timeout=120) as client:
        r = await client.post(MISTRAL_URL, json=payload, headers=headers)
        return JSONResponse(content=r.json(), status_code=r.status_code)


# ==== Простой эндпоинт: просто отправь строку ====
@app.post("/chat")
async def simple_chat(req: SimpleChat, authorization: Optional[str] = Header(None)):
    check_auth(authorization)

    if not MISTRAL_API_KEY:
        raise HTTPException(status_code=500, detail="MISTRAL_API_KEY not set")

    messages = []
    if req.system:
        messages.append({"role": "system", "content": req.system})
    messages.append({"role": "user", "content": req.prompt})

    payload = {
        "model": req.model,
        "messages": messages,
    }
    headers = {
        "Authorization": f"Bearer {MISTRAL_API_KEY}",
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(timeout=120) as client:
        r = await client.post(MISTRAL_URL, json=payload, headers=headers)
        data = r.json()

    try:
        answer = data["choices"][0]["message"]["content"]
    except Exception:
        answer = data

    return {"answer": answer, "raw": data}


@app.get("/")
async def root():
    return {
        "status": "ok",
        "service": "Mistral Proxy",
        "endpoints": ["/v1/chat/completions", "/chat", "/docs"],
        "auth_required": bool(PROXY_API_KEY),
    }
