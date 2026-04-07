from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:0.5b"

app = FastAPI(title="LLM Spam Detection Service")


class ChatRequest(BaseModel):
    """Тело запроса для эндпоинта /chat."""

    prompt: str


class ChatResponse(BaseModel):
    """Тело ответа, возвращаемого эндпоинтом /chat."""

    response: str


def query_ollama(prompt: str) -> str:
    """Отправить промпт на локальный сервер Ollama и вернуть ответ модели.

    Args:
        prompt: Сообщение пользователя для отправки в LLM.

    Returns:
        Текстовый ответ, сгенерированный моделью.

    Raises:
        HTTPException: Если сервер Ollama вернул ошибку или недоступен.
    """
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
    }
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
        resp.raise_for_status()
    except requests.exceptions.ConnectionError:
        raise HTTPException(status_code=503, detail="Ollama server is not reachable")
    except requests.exceptions.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"Ollama error: {e}")

    return resp.json().get("response", "")


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Переслать промпт пользователя в Ollama LLM и вернуть ответ.

    Args:
        request: ChatRequest, содержащий промпт пользователя.

    Returns:
        ChatResponse с текстом, сгенерированным моделью.
    """
    text = query_ollama(request.prompt)
    return ChatResponse(response=text)


@app.get("/health")
def health() -> dict:
    """Эндпоинт проверки работоспособности сервиса.

    Returns:
        Словарь со статусом 'ok', если сервис запущен.
    """
    return {"status": "ok"}
