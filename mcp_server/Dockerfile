# MCP server (read-only stock tools) over HTTP. Build context: the project root, because the
# server reuses the backend's settings, DB connection and models (backend/my_init.py, database/).
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MCP_TRANSPORT=http \
    MCP_PORT=8002

WORKDIR /app

COPY mcp_server/requirements.txt mcp_server/requirements.txt
RUN pip install -r mcp_server/requirements.txt

# Only what the server imports from the backend
COPY backend/my_init.py backend/
COPY backend/database/sql_db.py backend/database/models.py backend/database/
COPY mcp_server/server.py mcp_server/

EXPOSE 8002

CMD ["python", "mcp_server/server.py"]
