# Backend: FastAPI + Discord bot. The MCP server is its own service (mcp_server/Dockerfile).
# Build context: the project root (docker compose does this), because the backend also needs
# migrations/, alembic.ini and data/.
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY backend/requirements.txt backend/requirements.txt
RUN pip install -r backend/requirements.txt

COPY alembic.ini ./
COPY migrations/ migrations/
COPY data/ data/
COPY backend/ backend/

EXPOSE 8000

# Run from /app: REFERENCE_PDF (./data/docs/...) is relative to it (the vector DB is the chroma service).
# No --reload in the container.
CMD ["uvicorn", "main:app", "--app-dir", "backend", "--host", "0.0.0.0", "--port", "8000"]
