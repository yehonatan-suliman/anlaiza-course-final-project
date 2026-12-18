# FreshMart AI Assistant

A Discord assistant for a supermarket, built with LangChain and LangGraph on a local LLM (Ollama).

- **Customers** ask about the store (answered from the store's documents with RAG), check
  products and stock, and place orders. Every order is confirmed in chat, then paid with a button.
- **Admins** (staff with the admin role) add stock and add new store information, which is
  cleaned, split and saved to the knowledge base.

Architecture diagrams: [ARCHITECTURE.md](ARCHITECTURE.md) · Components, tools, integrations,
challenges and decisions: [Documentation.md](Documentation.md)

## How it works

```
Discord ──► backend (FastAPI + bot) ──► LangGraph flow
                                          ├─ classify the request (LLM, Pydantic)
                                          ├─ admin check (staff table, in code)
                                          ├─ questions ─► RAG over ChromaDB
                                          ├─ stock / orders ─► agents with MCP tools ─► PostgreSQL
                                          └─ add info ─► chunking API tool ─► ChromaDB
              Ollama (host): qwen3:4b-instruct + nomic-embed-text
```

- The LLM only reads language; **code** checks ids, converts amounts, prices orders and writes to
  the database, in one transaction, **after the user confirms** (Continue → Pay, or Confirm).
- Orders pause and wait for the customer (LangGraph `interrupt()` + a checkpointer), so a
  conversation survives a restart.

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
| mcp | http://localhost:8002/mcp | read-only MCP server over the products and inventory tables |
| migrate | (exits when done) | runs the database migrations, then backend and mcp start |
| postgres | localhost:5432 | products, inventory, staff, paused conversations |
| redis | localhost:6379 | the active conversation per customer |

On the first start:
- the `migrate` service runs the database migrations (tables + seed products and admin) and exits;
  the backend and the MCP server start only after it succeeded;
- the store PDF (`data/docs/store_info.pdf`) is sent to the chunking API and loaded into ChromaDB.
  This takes a few minutes the first time (Docling downloads its models).

Run migrations again (e.g. after adding one): `docker compose run --rm migrate`

Logs: `docker compose logs -f backend` · Status: `docker compose ps -a` (`migrate` shows
"Exited (0)": that is normal) · Stop: `docker compose down` (add `-v` to delete all the data).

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

- With `SQL_HOST` empty, the backend uses a local SQLite file (`store.db`) instead of PostgreSQL,
  and runs the migrations itself at startup.
- With `MCP_URL` empty, the backend starts the MCP server itself (stdio). To run it as its own
  HTTP server instead: `MCP_TRANSPORT=http python mcp_server/server.py` (port 8002) and set
  `MCP_URL=http://localhost:8002/mcp` in `backend/.env`.

## Admins

Admin-only requests (add stock, add info) check the `staff` table. The migration
`migrations/versions/f026bc9762c5_seed_admin_staff.py` seeds the first admin; change its Discord
user id to yours (Discord → Settings → Advanced → Developer Mode, then right-click your name →
Copy User ID) before the first start. Non-admins who ask for these get "Sorry, only staff admins
can do that."

## Try it in Discord

| Message | What happens |
|---|---|
| `When do you open on Friday?` | RAG answer from the store document |
| `What is the store manager's phone number?` | "Sorry, I don't have that information." (not in the store document) |
| `Do you sell phones?` | stock agent: the store doesn't sell it (product questions never go to the store document) |
| `Do you have oat milk? How much is it?` | stock agent with MCP tools |
| `I want 2 milk 3% and 1 kg bananas` | priced order → `continue` → **Pay** button |
| `add 2 hummus` (while an order waits) | the order is updated and shown again |
| `We received 20 cartons of milk 3%` (admin) | **Confirm** button → stock is increased |
| `Add a new product: almond milk, 14.90 per 1 liter carton, we have 20` (admin) | product card → **Confirm** button → the product is added to the store |
| `add pepper` (admin) → `6.90, we have 30` | card with guessed category / packaging, asks the price and stock → typed answers update the card → **Confirm** |
| `add info: the store manager's name is Dan` (admin) | saved to the knowledge base with a heading |

## Troubleshooting

| Problem | Fix |
|---|---|
| The bot doesn't answer | `DISCORD_TOKEN` set? **Message Content Intent** on? `docker compose logs backend` |
| `Connection refused` to Ollama | Ollama running on the host? (`ollama list`); in Docker it is `host.docker.internal:11434` |
| Backend or mcp doesn't start | `docker compose logs migrate`: a failed migration stops them |
| Checking the AI after a prompt change | `.venv/Scripts/python.exe tests/buy_eval.py` from the project root (needs Ollama, ~2 min) |
| First start is slow | the chunking API downloads Docling's models once (kept in the `hf-models` volume) |
| Answers are slow | every request makes several LLM calls; a GPU for Ollama helps a lot |

## Project layout

```
backend/            FastAPI app, Discord bot, Dockerfile
  graph/            the LangGraph flow: build.py (wiring), state.py, run.py (one message)
  nodes/            the graph's steps, one folder per flow: classify, buy, add_stock,
                    add_product, add_info, questions; shared (cancel, buttons, packaging, logs)
  database/         SQL models, Chroma vector DB, Redis, LangGraph checkpointer
  utils/            MCP client helpers, PDF upload to the chunking API
chunking_api/       FastAPI service: PDF -> chunks (Docling), text -> pieces, Dockerfile
mcp_server/         read-only MCP server over the products and inventory tables, Dockerfile
migrations/         Alembic migrations (tables + seed data)
data/docs/          the store document for RAG
docker-compose.yml  all services: migrate, backend, mcp, chunking-api, postgres, redis
README.md · ARCHITECTURE.md · Documentation.md
```
