## Лабораторная работа 2: NLP
Работу выполнил студент группы М8О-412Б-22 студент Баталин Дмитрий

---

## Запуск

```bash
# Собрать и запустить контейнер (первый раз примерно 700 мб загрузки)
docker compose up --build
```

Дождаться в логах строки `Model ready.` и старта uvicorn.

## Проверка Ollama внутри контейнера

```bash
docker exec -it nlp-nlp-1 bash
curl http://localhost:11434/api/generate -d '{"model":"qwen2.5:0.5b","prompt":"Hello","stream":false}'
```

## Запуск инференса

```bash
python scripts/inference.py
```

Скрипт отправит 10 смс-сообщений на `http://localhost:8000/chat` и сохранит результаты в `inference_report.md`.

## Эндпоинты FastAPI

| Метод | Путь | Описание |
|-------|------|----------|
| POST | `/chat` | Отправить промпт, получить ответ LLM |
| GET | `/health` | Проверка работоспособности сервиса |
