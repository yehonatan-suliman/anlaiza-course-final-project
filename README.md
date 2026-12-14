# FreshMart AI Assistant

A Discord assistant for a supermarket, built with LangChain and LangGraph on a local LLM (Ollama).

- **Customers** ask about the store (answered from the store's documents with RAG), check
  products and stock, and place orders. Every order is confirmed in chat, then paid with a button.
- **Admins** (staff with the admin role) add stock and add new store information, which is
  cleaned, split and saved to the knowledge base.

Architecture: [ARCHITECTURE.md](ARCHITECTURE.md) · Components, tools and decisions: [Documentation.md](Documentation.md)

## Requirements

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (for the Docker setup)
- [Ollama](https://ollama.com) on the host machine, with the two models:
  ```bash
  ollama pull qwen3:4b-instruct
  ollama pull nomic-embed-text
  ```
- A Discord bot token: [Discord Developer Portal](https://discord.com/developers/applications) →
  New Application → Bot → Reset Token. Under **Privileged Gateway Intents** turn on
  **Message Content Intent**, then invite the bot to your server (OAuth2 → URL Generator →
  scope `bot`, permissions *Send Messages* and *Read Message History*).

## Run with Docker Compose

```bash
git clone <this repo> && cd anlaiza-course-final-project
cp backend/.env.example backend/.env      # then set DISCORD_TOKEN in backend/.env
docker compose up -d --build
```

| Service | Address | What it is |
|---|---|---|
| backend | http://localhost:8000 (`/health`) | FastAPI + the Discord bot |
| chunking-api | http://localhost:8001/docs | PDF and text chunking |
| mcp | http://localhost:8002/mcp | read-only MCP server over the stock table |
| migrate | (exits) | runs the database migrations once |
| postgres | localhost:5432 | stock, staff, paused conversations |
| redis | localhost:6379 | the active conversation per customer |

On the first start:
- the `migrate` service runs the database migrations (tables + seed products and admin) and exits;
  the backend and the MCP server start only after it succeeded;
- the store PDF (`data/docs/store_info.pdf`) is sent to the chunking API and loaded into ChromaDB.
  This takes a few minutes the first time (Docling downloads its models).

Run migrations again (e.g. after adding one): `docker compose run --rm migrate`

Logs: `docker compose logs -f backend` · Stop: `docker compose down` (add `-v` to delete the data).

## Run locally (without Docker for the Python code)

Python 3.14. From the project root:

```bash
python -m venv .venv
.venv\Scripts\activate                      # Linux/macOS: source .venv/bin/activate
pip install -r backend/requirements.txt -r chunking_api/requirements.txt
cp backend/.env.example backend/.env        # set DISCORD_TOKEN
docker compose up -d redis                  # Redis (or any local Redis)

python chunking_api/main.py                 # terminal 1: http://127.0.0.1:8001
python backend/main.py                      # terminal 2: http://127.0.0.1:8000
```

With `SQL_HOST` empty, the backend uses a local SQLite file (`store.db`) instead of PostgreSQL.

## Admins

Admin-only requests (add stock, add info) check the `staff` table. The migration
`migrations/versions/f026bc9762c5_seed_admin_staff.py` seeds the first admin; change its Discord
user id to yours (Discord → Settings → Advanced → Developer Mode, then right-click your name →
Copy User ID) before the first start.

## Try it in Discord

| Message | What happens |
|---|---|
| `When do you open on Friday?` | RAG answer from the store document |
| `Do you sell phones?` | "Sorry, I don't have that information." |
| `Do you have oat milk? How much is it?` | stock agent with MCP tools |
| `I want 2 milk 3% and 1 kg bananas` | priced order → `continue` → **Pay** button |
| `add 2 hummus` (while an order waits) | the order is updated and shown again |
| `We received 20 cartons of milk 3%` (admin) | **Confirm** button → stock is increased |
| `add info: the store manager's name is Dan` (admin) | saved to the knowledge base with a heading |

## Project layout

```
backend/            FastAPI app, Discord bot, LangGraph flow (graph.py)
  nodes/            the graph's steps: classification, orders, stock, add info, RAG answers
  database/         SQL models, Chroma vector DB, Redis, LangGraph checkpointer
  utils/            MCP client helpers, PDF upload to the chunking API
chunking_api/       FastAPI service: PDF -> chunks (Docling), text -> pieces
mcp_server/         read-only MCP server over the stock table
migrations/         Alembic migrations (tables + seed data)
data/docs/          the store document for RAG
docker-compose.yml
```
