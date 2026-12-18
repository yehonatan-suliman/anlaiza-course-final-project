# FreshMart AI Assistant

A Discord assistant for a supermarket, built with LangChain and LangGraph on a local LLM (Ollama).

- **Customers** ask about the store (answered from the store's documents with RAG), check
  products and stock, and place orders. Every order is confirmed in chat, then paid with a button.
- **Admins** (staff with the admin role) add stock, add new products (a product card they
  change and confirm), and add new store information, which is cleaned, split and saved to the
  knowledge base.

## Architecture

### Services

```mermaid
flowchart TB
    user["Customer / staff<br/>(Discord)"]

    subgraph compose["Docker Compose"]
        subgraph backend["backend container: FastAPI + Discord bot"]
            bot["Discord bot<br/>discord_bot.py"]
            api["FastAPI<br/>main.py"]
            flow["LangGraph flow<br/>graph/"]
        end
        mcp["mcp<br/>MCP server over HTTP<br/>mcp_server/server.py<br/>read-only tools"]
        chunk["chunking-api<br/>FastAPI + Docling<br/>/chunk  /split"]
        pg[("PostgreSQL<br/>products, inventory, staff,<br/>graph checkpoints")]
        redis[("Redis<br/>active conversation<br/>per customer")]
        chroma[("chroma (ChromaDB server)<br/>store documents + admin info,<br/>products (vector search)")]
        ollama["ollama<br/>qwen3:4b-instruct<br/>nomic-embed-text<br/>(CPU)"]
    end

    user <--> bot
    bot --> flow
    api -- "starts at startup" --> bot
    flow -- "search_stock / list_stock" --> mcp
    mcp --> pg
    flow -- "buy / add stock / add product<br/>(code, one transaction)" --> pg
    flow -- "pause / resume orders" --> pg
    flow --> redis
    flow -- "RAG search, add info,<br/>search_products tool" --> chroma
    flow -- "split_text tool, PDF at startup" --> chunk
    flow -- "LLM calls, embeddings" --> ollama
```

### Request flow (LangGraph)

```mermaid
flowchart LR
    start([message]) --> classify["classify<br/>(LLM, Pydantic)"]
    classify --> auth{"router_auth<br/>admin check in code"}

    auth -->|get_info / stock_question| full["follow-up → complete question<br/>(LLM + code check)"]
    full -->|get_info| rag["RAG answer<br/>from ChromaDB"] --> e1([reply])
    full -->|stock_question| agent["agent +<br/>MCP tools"] --> e2([reply])
    auth -->|not admin| deny["deny"] --> e3([reply])

    auth -->|buy| buy["buy<br/>AI: split → match → amount"] --> val["validate_order<br/>(code)"] --> price["calculate_price<br/>(code)"] --> confirm["confirm_order<br/>⏸ wait for customer"]
    confirm --> ans{"classify_answer<br/>(LLM)"}
    ans -->|change| change["change_order"] --> val
    ans -->|undo| undo["undo_change<br/>(code: order before<br/>the last change)"] --> confirm
    ans -->|confirm| pay["payment<br/>⏸ Pay / Cancel buttons"] -->|pay| done["confirm_buy<br/>inventory − items"] --> e4([reply])
    ans -->|cancel| cancel["cancel<br/>(one node for every flow)"] --> e5([reply])
    pay -->|cancel| cancel
    ans -->|other| other["answer_other"] --> classify

    auth -->|add_stock, admin| addstock["add_stock<br/>AI: split → match → amount"] --> vs["validate_stock<br/>(code)"] --> sc["stock_confirm<br/>⏸ Confirm / Cancel"] -->|confirm| asd["add_stock_done<br/>inventory + items"] --> e6([reply])
    sc -->|cancel| cancel

    auth -->|add_product, admin| addprod["add_product<br/>AI: details + packaging,<br/>guessed like similar products"] --> vp["validate_product<br/>(code: checks, duplicates)"]
    vp -->|no name| e8([question to admin])
    vp --> pc["product_confirm<br/>⏸ product card<br/>(buttons only when complete)"]
    pc -->|typed answer| cpa{"classify_product_answer<br/>(LLM, card prompt)"}
    cpa -->|change| cprod["change_product<br/>AI: card + change"] --> vp
    cpa -->|confirm| apd
    cpa -->|cancel / no| cancel
    cpa -->|other| other
    pc -->|confirm| apd["add_product_done<br/>products + inventory rows,<br/>vector search entry"] --> e9([reply])
    pc -->|cancel| cancel

    auth -->|add_info, admin| split["add_info<br/>split_text tool"] --> simp["add_info_simplify<br/>(LLM)"] --> head["add_info_heading<br/>get_headings tool"] --> save["add_info_save<br/>(code)"] --> e7([reply])
```

⏸ = human in the loop: the graph pauses with `interrupt()`, is saved by the checkpointer, and the
customer's next message (or button click) resumes it.

The diagrams alone: [ARCHITECTURE.md](ARCHITECTURE.md) · Components, tools, integrations,
challenges and decisions: [Documentation.md](Documentation.md)

## How it works

```
Discord ──► backend (FastAPI + bot) ──► LangGraph flow
                                          ├─ classify the request (LLM, Pydantic)
                                          ├─ admin check (staff table, in code)
                                          ├─ questions ─► follow-up made complete ─► RAG over ChromaDB
                                          ├─ stock questions ─► follow-up made complete ─► agent with MCP tools ─► PostgreSQL
                                          ├─ orders / add stock / add product ─► small AI steps + code ─► PostgreSQL
                                          └─ add info ─► chunking API tool ─► ChromaDB
              Ollama (container, CPU): qwen3:4b-instruct + nomic-embed-text
```

- The LLM only reads language; **code** checks ids, converts amounts, prices orders and writes to
  the database, in one transaction, **after the user confirms** (Continue → Pay, or Confirm).
- The AI steps that read the user get the last 3 exchanges of the chat, so follow-ups work ("and on Saturday?",
  "how much is it?", "1%" after "which milk?").
- Orders pause and wait for the customer (LangGraph `interrupt()` + a checkpointer), so a
  conversation survives a restart.

## Requirements

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (for the Docker setup). Ollama
  and its models come with it (the `ollama` service, on the CPU: no GPU needed).
- Only to run the Python code without Docker: [Ollama](https://ollama.com) on the host, with
  `ollama pull qwen3:4b-instruct` and `ollama pull nomic-embed-text`.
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
| chroma | http://localhost:8003 | ChromaDB server: the store documents, admin info and products for search |
| ollama | (inside Docker only: `ollama:11434`) | the LLM and the embedding model |
| ollama-pull | (exits when done) | downloads the two models into the `ollama-models` volume, then the backend starts |

On the first start:
- `ollama-pull` downloads the models (about 3 GB, once: they stay in the `ollama-models` volume);
- the `migrate` service runs the database migrations (tables + seed products and admin) and exits;
  the backend and the MCP server start only after it succeeded;
- the store PDF (`data/docs/store_info.pdf`) is sent to the chunking API and loaded into ChromaDB.
  This takes a few minutes the first time (Docling downloads its models).

Run migrations again (e.g. after adding one): `docker compose run --rm migrate`

Logs: `docker compose logs -f backend` · Status: `docker compose ps -a` (`migrate` and `ollama-pull`
show "Exited (0)": that is normal) · Models: `docker compose exec ollama ollama list` · Stop: `docker compose down` (add `-v` to delete all the data, including the downloaded models,
which are then downloaded again).

## Run locally (without Docker for the Python code)

Python 3.14. From the project root:

```bash
python -m venv .venv
.venv\Scripts\activate                      # Linux/macOS: source .venv/bin/activate
pip install -r backend/requirements.txt -r chunking_api/requirements.txt
cp backend/.env.example backend/.env        # set DISCORD_TOKEN
docker compose up -d redis                  # Redis (or any local Redis); Ollama runs on the host

python chunking_api/main.py                 # terminal 1: http://127.0.0.1:8001
python backend/main.py                      # terminal 2: http://127.0.0.1:8000
```

- With `SQL_HOST` empty, the backend uses a local SQLite file (`store.db`) instead of PostgreSQL,
  and runs the migrations itself at startup.
- With `MCP_URL` empty, the backend starts the MCP server itself (stdio). To run it as its own
  HTTP server instead: `MCP_TRANSPORT=http python mcp_server/server.py` (port 8002) and set
  `MCP_URL=http://localhost:8002/mcp` in `backend/.env`.
- With `CHROMA_HOST` empty, the vector DB is the folder `./chroma_db`. To use the Docker one instead:
  `docker compose up -d chroma` and set `CHROMA_HOST=localhost`, `CHROMA_PORT=8003`.

## Admins

Admin-only requests (add stock, add product, add info) check the `staff` table. The migration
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
| `When do you open on Friday?` → `and on Saturday?` | the follow-up is made a complete question from the chat, then answered |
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
| `Connection refused` to Ollama | In Docker: `docker compose ps -a ollama ollama-pull` and `docker compose logs ollama-pull` (the backend waits for the models). Without Docker: is Ollama running on the host? (`ollama list`) |
| Backend or mcp doesn't start | `docker compose logs migrate`: a failed migration stops them |
| Checking the AI after a prompt change | `.venv/Scripts/python.exe tests/buy_eval.py` from the project root (needs Ollama on the host: the `ollama` container has no host port; ~15 min on CPU) |
| Locally, every store question gets "I don't have that information" | without `CHROMA_HOST`, start from the project root: `DB_PATH=./chroma_db` is relative to the folder you start in, so starting inside `backend/` makes a new, empty `backend/chroma_db` (delete it) |
| First start is slow | it downloads models once: about 3 GB for Ollama (`ollama-models` volume) and Docling's for the chunking API (`hf-models` volume). Follow it: `docker compose logs -f ollama-pull` |
| Answers are slow | every request makes several LLM calls, and Ollama in Docker runs on the CPU |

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
docker-compose.yml  all services: migrate, backend, mcp, chunking-api, postgres, redis, chroma, ollama, ollama-pull
README.md · ARCHITECTURE.md · Documentation.md
```
