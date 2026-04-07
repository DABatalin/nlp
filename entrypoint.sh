#!/bin/bash
set -e

# запускаем ollama в фоне
ollama serve &

# Ждем пока он по-настоящему запустится
echo "Waiting for Ollama to start..."
until curl -sf http://localhost:11434/api/tags > /dev/null 2>&1; do
    sleep 2
done
echo "Ollama is up."

# Подтягиваем модельку
echo "Pulling qwen2.5:0.5b..."
for i in 1 2 3; do
    ollama pull qwen2.5:0.5b && break
    echo "Pull attempt $i failed, retrying in 5s..."
    sleep 5
done

# Проверяем что моделька существует
if ! ollama list | grep -q "qwen2.5"; then
    echo "ERROR: Model qwen2.5:0.5b not available after pull attempts"
    exit 1
fi
echo "Model ready."

# Запускаем фастапи
exec uvicorn main:app --host 0.0.0.0 --port 8000
