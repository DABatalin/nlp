FROM python:3.12-bookworm

RUN apt-get update && apt-get install -y \
    curl \
    ca-certificates \
    zstd \
    && rm -rf /var/lib/apt/lists/*

# Устаавливаем ollama
RUN curl -fsSL https://ollama.com/install.sh | sh

# Устанавлиавем зависимости питона
RUN pip install --no-cache-dir fastapi uvicorn requests

WORKDIR /app
COPY app/main.py .

COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

EXPOSE 8000

ENTRYPOINT ["/entrypoint.sh"]
