FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs

RUN uv pip install --system --no-cache ".[serve]"

EXPOSE 8080

CMD ["toolforge", "serve", "--host", "0.0.0.0", "--port", "8080"]
