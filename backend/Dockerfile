# Backend: FastAPI + Discord bot (+ the MCP server, started by the backend as a subprocess).
# Build context: the project root (docker compose does this), because the backend also needs
# mcp_server/, migrations/, alembic.ini and data/.
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY backend/requirements.txt backend/requirements.txt
RUN pip install -r backend/requirements.txt

COPY alembic.ini ./
COPY migrations/ migrations/
COPY mcp_server/ mcp_server/
COPY data/ data/
COPY backend/ backend/

EXPOSE 8000

# Run from /app: DB_PATH (./chroma_db) and REFERENCE_PDF (./data/docs/...) are relative to it.
# No --reload in the container.
CMD ["uvicorn", "main:app", "--app-dir", "backend", "--host", "0.0.0.0", "--port", "8000"]
