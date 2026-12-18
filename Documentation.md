# Documentation

FreshMart AI Assistant: a supermarket assistant on Discord. Customers get answers from the store's
documents and place orders; admins add stock, new products and new store information. Everything runs on a local
LLM (`qwen3:4b-instruct` through Ollama). The diagrams are below and in [ARCHITECTURE.md](ARCHITECTURE.md).

## Requirements → where they are

| Requirement | Implementation |
|---|---|
| RAG pipeline | Store PDF → chunking API (Docling) → `nomic-embed-text` embeddings → ChromaDB → grounded answer, or "I don't have that information" |
| LangChain agent, ≥ 3 tools | Agents built with `create_agent`: `search_stock`, `get_stock_item`, `list_stock` (MCP), `split_text` (chunking API), `get_headings` (vector DB) |
| Tool with external API / MCP | Our MCP server (`mcp_server/server.py`) and the chunking API (`/split`) |
| Structured output (Pydantic) | Request type, buy/stock extraction, answer intent, new product details + packaging, complete follow-up question, headings, simplified info: all Pydantic schemas |
| External integration | Discord bot (messages + Pay/Confirm buttons), end to end |
| FastAPI backend | `backend/main.py` (runs the bot and the flow, `/health`); `chunking_api/main.py`: `/chunk`, `/split` |
| Docker | `docker-compose.yml`: migrate and ollama-pull (one-off), backend, mcp, chunking-api, postgres, redis, chroma, ollama (on the CPU) |

## Architecture

### Services

Everything runs in Docker Compose, Ollama included (on the CPU).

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

### Request flow

Every Discord message runs through one LangGraph graph (`backend/graph/`).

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

## Main components

### Backend (`backend/main.py`)
One FastAPI process that also runs the Discord bot. At startup it checks the Alembic migrations
(in Docker the `migrate` service has already applied them, so this does nothing), loads the store PDF into ChromaDB if it is empty, opens the LangGraph
checkpointer and starts the bot. The bot calls the flow directly in the same process (no HTTP hop).
In Docker it starts only after `migrate` and `ollama-pull` finished and `chroma` and the chunking API
are healthy, so the tables, the models and the vector DB are there before the first message.

### The flow (`backend/graph/`, LangGraph)
`graph/build.py` only wires the nodes together; `graph/state.py` is what the graph remembers;
`graph/run.py` runs it for one message. Every node lives with its flow in `backend/nodes/`
(see *Code layout* below). Every message goes through one graph:

1. **classify**: the LLM picks the request type as a Pydantic object, using the last 3 Discord
   request/reply pairs (a short answer like "1%" or "4.90" continues the type it answers):

   | Type | When |
   |---|---|
   | `buy` | wanting to order or get products, also asked as a question ("can I order 3 hummus?", "could I get a pizza delivered?") |
   | `stock_question` | **any** other question about the products: sold?, in stock?, how many left, price, size, details |
   | `get_info` | **only** questions about the store itself: hours, location, delivery, payment, policies, staff, the assistant |
   | `add_stock` | (admins) adding quantity of products the store sells |
   | `add_product` | (admins) a new product for the catalog |
   | `add_info` | (admins) a statement of a fact about the store or the assistant |

   So a question about a product never goes to the store document (RAG): "do you sell pizza?" is
   answered from the database, and "delivery" alone is get_info but "bring me 2 milks" is buy.
2. **router_auth**: admin-only types (`add_stock`, `add_product`, `add_info`) are checked against the `staff`
   table *in code*; non-admins go to `deny`.
3. The handler for the type runs (below).

### Conversations: `run_graph` and the interaction id
`run_graph` (`backend/graph/run.py`) is the entry point: the Discord bot calls it for every message
and button click. It decides whether the message **starts a new run** of the graph or **answers a
run that is paused** (an order waiting for "continue", or for the Pay button).

Each run gets an **interaction id** (a random `uuid4`), created when the run starts. It links
three places:

| Where | Key | Purpose |
|---|---|---|
| Checkpointer (PostgreSQL) | `thread_id = <channel>:<user>:<interaction id>` | the run's saved state: the order, where it paused. A new id = a clean state |
| Redis | `interaction:<channel>:<user>` → interaction id (24 h TTL) | which run a *typed* message continues. Set when the graph pauses, cleared when it ends |
| Discord button | `custom_id = btn:<button>:<user>:<interaction id>` | a click resumes *exactly* the run it was shown for, only by the user who ordered, even after a restart |

How a message is handled:
1. Find the active interaction id: from the button, or from Redis.
2. If that run is paused, resume it with the message (`Command(resume=...)`); otherwise create a
   new id and start the graph from `classify`. A click on a run that is no longer waiting gets
   "This order is no longer waiting for an answer."
3. If the graph paused again, save the id in Redis as active and return the question (with
   buttons); if it finished, clear the active id and return the reply.

Example (one order):

| Message | Interaction id | Redis active | Result |
|---|---|---|---|
| "I want 2 milk 3%" | new `A` | `A` | paused: "Your order: … continue?" |
| "continue" | `A` (from Redis) | `A` | paused: Pay / Cancel buttons |
| click **Pay** | `A` (from the button) | cleared | "Order confirmed" |
| "When do you open?" | new `B` | — | answered at once |

### Chat history
The bot reads the user's last 3 answered requests in the channel, each with the bot's reply
(`recent_messages` in `discord_bot.py`; other users' messages are ignored). The graph gets them as
`history`, and every AI step that reads the user uses them, **only to understand the current
message**, never as a new request:

| Step | Example the history explains |
|---|---|
| `classify` | "1%" after "Which milk do you want?" → still `buy` |
| buy / add stock *split* | "the same as before", "add 20" after "how much ketchop left?" |
| add product *read* | "6.90" answers the card's "What is the price?" |
| order / card answers | the earlier order or card, to read "no, I wanted milk 1%" |
| follow-up questions | "and on saturday?" after a question about Friday's hours |

Only add info doesn't use it: an admin's info is saved exactly as written.

### Orders (`nodes/buy/`)
- **buy** (`understand.py`: `split.py` → `match.py` → `amount.py`): three small AI steps, each with one job.
  1. *split*: the message, with the last 3 Discord request/reply pairs as context, becomes one short
     text per item ("6 eggs and a 6-pack of water" → `["6 eggs", "a 6-pack of water"]`; "the same as
     before" → the earlier items).
  2. *match* (per item; the whole catalog is never in a prompt): an agent with one tool,
     `search_products`, a vector search over the products in ChromaDB (`products` collection, by
     meaning: "soda" → Cola, "beaf" → Ground beef, "meat" → the meats). The tool returns only the
     results close to the best one ("eggs" → Eggs, not Butter), plus every product whose name has
     the searched word ("water" → Salt water *and* Mineral water). The agent returns the ids the item
     could mean; code keeps only ids the search really showed and checks two exact things first:
     a product whose full name is in the item is taken directly, and if exactly one found product
     is spelled almost like a word of the item it is taken ("beaf" → Ground beef, "katchop" →
     Ketchop; the vector search alone ranks spelling mistakes badly). Then code decides: one id →
     found, several → "Which milk do you want: …?", none → "We don't sell pizza."
  3. *amount* (per item, knowing the product): the number and what it counts ("a 6-pack of water"
     → 1 pack, "half a kilo of cheese" → 0.5 kg, "40 bag of maku" → 40 bags, even when a bag holds 40).
  Steps 2–3 run for all items at once. The questions are written by code, so the model can't invent them.
- **validate_order** (`validate.py`, code, no LLM): the id must exist; the amount is converted to containers with
  the real container sizes ("6 eggs" with cartons of 12 → a question, not a guess); stock is checked.
- **calculate_price** (`price.py`, code): prices come from the database, never from the LLM. Every line shows
  how much one container holds: "1 x Maku (bag of 40): 17.00 NIS / bag" (by-weight lines: "1 kg Bananas").
- **confirm_order**: the graph pauses (`interrupt`) and shows the priced order. The customer's answer
  is classified (confirm / cancel / change / undo / other); "add 2 hummus" changes the order and loops
  back to validation.
- **payment** (`pay.py`): a second pause with Pay / Cancel buttons. **confirm_buy** then removes the items from the
  `inventory` table in one transaction (`WHERE quantity >= q`), so two customers can't buy the last item.

### Add product (admins, `nodes/add_product/`)
A new product for the catalog. It works like a buy cart: the product is a **card** the admin sees,
changes by typing, and confirms.

```
> add pepper
New product: Pepper
- Category: Produce (my guess)
- Sold as: sold by weight (price per kg) (my guess)
- Price: missing
- Starting stock: missing
What is the price, in NIS?
How many are in stock now? (write e.g. 'we have 20', or 'none')

> 6.90, we have 30          -> the card again, now with [Confirm] [Cancel]
```

1. **add_product** (AI, `read.py`): two small calls at the same time read the *details* (name, price,
   category, starting stock) and the *packaging* (container, size, unit; "per kilo" → by weight).
   - **Guesses:** the category and packaging are guessed when not said, *like the most similar
     existing products* (`lookup.py`): ChromaDB finds the 5 closest products, their rows are read from the
     database, and both prompts get them ("- Apples (Produce): container 'by_weight'" → a new kiwi
     is sold by weight too).
   - **Never guessed:** the price and the starting stock.
2. **validate_product** (code, `checks.py`, one function per check) returns the card and **all** its problems at once:
   - *written or guessed* (`written.py`): a price or stock the admin never wrote is removed; a
     category / packaging not written is marked "(my guess)". "none in stock" → 0; "18 pieces"
     counts pieces; one size written in the message ("a 200 g pack") wins over the AI's.
   - *name* (`_clean_name`): a container word ("package") is never the name.
   - *price* (`_price_problems`): missing, not in NIS ("4$" → "Prices are in NIS…"), or ≤ 0.
   - *stock* (`_stock_problems`): missing.
   - *packaging* (`_packaging_problems`): "a bottle of 18 pieces?" → did you mean a pack of 18?
   - *duplicates* (`_duplicate_check`): the same name, also with the size ("Cola" + 1.5 liter =
     Cola 1.5L) is a problem; a very similar product (vector distance < 0.25) is a note. The whole
     catalog is never loaded: ChromaDB's 5 closest products + their database rows, and one exact
     database query (name, lower-case, without spaces) as the safety net.
3. **product_confirm**: shows the card (`card.py`) and pauses.
   - While anything is missing or wrong: plain text, no buttons ("Cancel (write 'cancel')").
   - When it is complete: Confirm and Cancel buttons.
   - A typed message is interpreted by the AI in **classify_product_answer** (the same intents as
     an order's answer, but its own prompt about the product card: any value, "we have 12" or
     just "15", is a change, never a confirm. With the order prompt, "we have 12" was read as a new
     request and the card was lost):
     - *change* ("price 4.90", "category snacks", "we have 12") → **change_product** (AI gets the card + the
       change and returns the whole card) → validate_product → the card again. A change that doesn't
       mention packaging (no container, size, pieces or weight) keeps the card's packaging without
       asking the AI: it once read "we have 12" as a pack of 12 g;
     - *cancel* ("no", "forget it") → cancelled;
     - *confirm* ("yes, save it") → saved, only when the card is complete (else the card again);
     - *other* (a question, a new request) → the card is dropped and the message is handled as a new request.
4. **add_product_done** (`save.py`): the product and its inventory row are inserted in one transaction, then the
   product is added to the vector search right away (never a duplicate entry: id = product id).

### Add stock (admins, `nodes/add_stock/`)
The same extraction and validation as buying (without the stock check), with its own split prompt
("add 20" right after "how much ketchop left?" → 20 Ketchop; "add 20 bottles to the cola"). Then a
Confirm button with the container sizes ("- 40 x Maku (bag of 40)", "- 30 kg Bananas"), then the
items are *added* to the `inventory` table in one transaction (a row is created for a product that has none yet).

### Follow-up questions (`nodes/questions/standalone.py`)
Both question nodes below first make a follow-up a complete question, from the last Discord
messages: "and on saturday?" after "when do you open on friday?" → "What time do you open on
Saturday?"; "how much is it?" after "do you have oat milk?" → "How much is oat milk?". The vector
search and the stock agent see only one question, so the follow-up alone would find nothing.
- One small AI step with one job. Without history the message is used as it is (no AI call).
- Still a fragment ("What about Sunday?": the small model often leaves those unchanged) → a second,
  narrower AI job: the earlier question again, asked about the new thing.
- Code checks the result keeps the message's own topic words ("pizza", "saturday", "3%"); if not,
  the message is used as it is. The AI once turned "do you sell pizza?" into the earlier "do you
  have oat milk?", which would have answered the wrong question.

### Store questions: RAG (`nodes/questions/store_info.py`)
The (complete) question is embedded and the closest chunks are fetched from ChromaDB. Chunks farther than a
distance threshold are ignored; with nothing left, the bot answers "Sorry, I don't have that
information" without calling the LLM. Otherwise the LLM answers only from those chunks.

### Stock questions (`nodes/questions/stock.py`)
An agent with the MCP server's read tools answers the (complete) question: "Do you have oat milk?",
then "how much is it?" → "How much is oat milk?".

### Add info (admins, `nodes/add_info/`), four nodes
1. **add_info** (`split.py`): an agent calls `split_text` (the chunking API's `/split`) and chooses the split
   parameters (chunk size, overlap, separators).
2. **add_info_simplify** (`simplify.py`): each piece, one at a time, is rewritten as short, correct statements:
   no request words, fixed spelling. A piece that isn't store information (insults, chit-chat) is dropped.
3. **add_info_heading** (`headings.py`): an agent gives each piece a heading. Its `get_headings` tool returns the
   headings already in the knowledge base, so it can reuse one or create a new one.
4. **add_info_save** (code, `records.py`): the pieces and their metadata are added to ChromaDB.

### Code layout (`backend/graph/`, `backend/nodes/`)
One folder per flow; inside it, every file has one job and every function does one thing. Each
flow's graph nodes are in its `nodes.py`; the other files are the steps those nodes call.

| Folder | Files |
|---|---|
| `graph/` | `build.py` (wiring only), `state.py` (what the graph remembers), `run.py` (one message: start or resume) |
| `nodes/classify/` | `request.py` (request type), `answer.py` (an answer's intent: one prompt for orders, one for product cards), `router.py` (admin check, answer routes), `nodes.py` |
| `nodes/buy/` | `models.py`, `split.py`, `match.py`, `amount.py`, `understand.py`, `validate.py`, `price.py`, `lines.py` (order text), `pay.py`, `nodes.py` |
| `nodes/add_stock/` | `save.py` (adds to the stock), `nodes.py` (reuses buy's understanding and checks) |
| `nodes/add_product/` | `models.py`, `lookup.py`, `read.py`, `written.py`, `checks.py`, `card.py`, `save.py`, `nodes.py` |
| `nodes/add_info/` | `split.py`, `simplify.py`, `headings.py`, `records.py`, `nodes.py` |
| `nodes/questions/` | `standalone.py` (a follow-up → a complete question), `store_info.py` (RAG), `stock.py` (MCP agent) |
| `nodes/shared/` | `nodes.py` (one `cancel` node for every flow, `answer_other`, `deny`), `buttons.py`, `packaging.py`, `logs.py` |
| `nodes/llm.py` | the one local model, the shared history placeholder, `structured()` (schema + one retry), `agent_answer()` (an agent's plain-text answer → the schema) |

### Chunking API (`chunking_api/`)
A separate FastAPI service: `POST /chunk` turns a PDF into chunks (Docling conversion,
`HybridChunker` with the embedding model's tokenizer, long text split into sentences);
`POST /split` splits one string with parameters given in the request.

### MCP server (`mcp_server/server.py`)
A FastMCP server over the `products` and `inventory` tables. In Docker it is its own service (`mcp`, HTTP on port
8002, `MCP_URL`); run locally without `MCP_URL`, the backend starts it as a subprocess (stdio). It is
**read-only**: `search_stock`, `get_stock_item`, `list_stock`.

### Storage
| Store | Holds | Docker volume (locally) |
|---|---|---|
| PostgreSQL | `products` (what the store sells: name, category, price, container), `inventory` (how many containers of each product are in stock; deleted with its product), `staff`, and the LangGraph checkpoints (paused orders) | `postgres-data` (`store.db`, SQLite) |
| ChromaDB (`chroma` service) | `reference`: the store document's chunks and admin-added information; `products`: the catalog for search by meaning | `chroma-data` (`./chroma_db` folder) |
| Redis | which conversation each customer is in now (expires after 24 h) | `redis-data` |
| Ollama | the LLM and the embedding model, downloaded once by `ollama-pull` | `ollama-models` (the host's Ollama) |
| Chunking API | Docling's and the tokenizer's models, downloaded once | `hf-models` |

`docker compose down -v` deletes all these volumes: the data, and the models (downloaded again at the next start).

### Database migrations (Alembic, `migrations/`)
The SQL tables and their seed data (the products and the first admin) are created by Alembic
migrations, never by hand. Each change to the schema is one migration file, applied in order, and
Alembic records which ones the database already has. So the same steps build the database on
SQLite (local) and PostgreSQL (Docker), and running them again changes nothing.

- **Docker:** a one-off `migrate` service runs `alembic upgrade head` and exits; `backend` and
  `mcp` start only after it succeeded. To apply a new migration: `docker compose run --rm migrate`.
- **Locally:** the backend applies them at startup.
- **Adding one:** change `database/models.py`, then `alembic revision --autogenerate -m "..."`.

LangGraph's checkpoint tables are managed by the checkpointer itself, so the migrations skip them.

SQLite ignores foreign keys unless every connection switches them on, so `database/sql_db.py` runs
`PRAGMA foreign_keys=ON` on each SQLite connection. Without it, deleting a product left its
`inventory` row behind, and the next new product (SQLite reuses the id) failed to insert.
PostgreSQL always enforces them.

### Understanding test (`tests/buy_eval.py`)
Runs the real AI steps + the code checks on fixed messages and compares them with what's expected
(no database writes). Seven sections:

| Section | What it checks |
|---|---|
| Buy | split → match → amount → validation ("6-pack", eggs, "the same as before", changes) |
| Add stock | spelling ("beaf", "katchop"), "add 20" after a question about one product, "40 bag of maku" |
| Add product | cart conversations: the first message makes the card, every next one is a change (guesses, missing price / stock, NIS, duplicates) |
| Request type | every type of `classify`, incl. follow-ups from the history and "product questions are never get_info" |
| Order answer | every intent of `classify_answer`: confirm, cancel, change, undo, other |
| Product answer | the product-card prompt, on the card exactly as the bot shows it (missing price + stock, missing stock, complete): cancel ("no"), change ("we have 12", "15", "none right now"), confirm, other |
| Follow-up | `standalone_question`: follow-ups ("and on saturday?", "how much is it?", "what about sunday?") become complete questions; a new topic ("do you sell pizza?") and a message without history stay as they are |

Test messages are worded differently from the prompts' examples, so a pass means the AI understood
and didn't just copy an example. Run it from the project root after any prompt change (it uses the
same ChromaDB folder as the bot run locally): `.venv/Scripts/python.exe tests/buy_eval.py`. It needs Ollama on
the host (the `ollama` container has no host port, so only the backend in Docker reaches it) and takes about 15 minutes on a CPU-only machine (longer when the model is loading).
One section can also be run alone, e.g. `python -c "import asyncio, sys; sys.path.insert(0, 'tests');
import buy_eval; print(asyncio.run(buy_eval.followup_tests()))"`.

## Tools

| Tool | Used by | Backed by | Writes? |
|---|---|---|---|
| `search_stock(query)` | stock agent | MCP server | no |
| `search_products(query)` | buy / add-stock match agent | ChromaDB (vector search) | no |
| `get_stock_item(product_name)` | stock agent | MCP server | no |
| `list_stock(category)` | stock agent, catalog loading | MCP server | no |
| `split_text(info, chunk_size, ...)` | add_info | chunking API `/split` | no |
| `get_headings()` | add_info_heading | ChromaDB | no |

**No tool writes.** Every database change (buy, add stock, add product, save info) is done by code in its own
graph node, after validation and after the user confirms.

## Integrations

- **Discord** (`discord_bot.py`): messages go to `run_graph`. When the graph pauses for a click,
  the bot sends buttons whose `custom_id` holds the button, the user and the interaction id, so
  buttons keep working after a restart. Only the user who placed an order can click its buttons.
- **Ollama**: the LLM and the embeddings run locally, in the `ollama` container (`ollama-pull` downloads
  the models once into a volume). Running the backend without Docker, it uses an Ollama on the host.
- **MCP**: the backend talks to its MCP server with `fastmcp`, over HTTP in Docker (stdio locally); the server's tools are
  turned into LangChain tools (`utils/mcp_tools.py`).
- **Chunking API**: HTTP from the backend, for the PDF at startup and for `split_text`.

## Decisions

- **A graph, not one big agent.** Each step has one job: the LLM only reads language
  (classify, extract, simplify, pick a heading), and code does what must be exact (ids, unit
  conversion, stock, prices, writes). A 4B local model is not reliable enough for one agent to do
  everything.
- **The LLM never changes data.** Tools are read-only; writes happen in code, in one transaction,
  after a human confirms (order → continue → Pay; stock → Confirm; new product → Confirm).
- **Roles are checked in code.** The admin check is a SQL lookup in the router, not a prompt rule.
- **Human in the loop with `interrupt()`.** Orders pause and are saved by the checkpointer, so a
  customer can answer minutes later, or after a restart, in the same conversation.
- **Amounts are copied, not converted, by the LLM.** It returns "6" + "eggs"; code converts with
  the real container size, and asks instead of guessing when it isn't exact.
- **Chunking as its own service.** Docling and PyTorch are large; keeping them out of the backend
  keeps the backend image small and lets `/split` serve the add-info tool too.
- **Understanding split into small AI steps; exact work in code.** Reading the customer (which
  items, which product, how much) is done by the model, one small job per call, which a small local
  model handles much better than one big prompt. Everything exact (ids exist, unit conversion,
  stock, prices, the questions to the customer) is code. Products are found through search
  (a ChromaDB vector search tool), so the catalog never has to fit in a prompt. A word-based
  search (`search_stock`) was tried first and was less accurate: it can't find 'coke' or 'beaf'.

- **ChromaDB as its own service.** In Docker the backend talks to the `chroma` server over HTTP
  (`CHROMA_HOST`), like PostgreSQL and Redis: the data has one owner, and the backend container holds
  no state. Locally, without `CHROMA_HOST`, it is a folder (`DB_PATH`), so nothing extra has to run.
  The embeddings are made by the backend with Ollama; the server only stores and searches them.
  The client is pinned to the server's version (`chromadb==1.5.9`), because they must match.
- **Ollama in Compose, on the CPU.** `docker compose up` starts everything, models included, on any
  machine: no GPU, driver or NVIDIA toolkit needed. The price is speed (see the limitations).
- **Migrations as their own step.** A one-off `migrate` container runs before the services that
  use the tables, so the MCP server never starts against a database without them, and a failed
  migration stops the start instead of failing later at the first request.

## Challenges

- **A small local model and structured output.** `qwen3:4b-instruct` often answers in plain text
  instead of the requested schema, or skips a tool call. Fixes: retries, and a second
  structured-output call that formats the plain answer; for headings, one piece per call.
- **The model invented a fact.** When "add info" got a piece with no store information (an
  insult), the simplify step wrote its prompt example ("The store is closed on Saturday") instead.
  Fixes: the prompt says to return nothing for non-store text, and code drops a rewrite whose
  words are mostly not in the original piece.
- **Units copied from tool results.** With search results in context, the model wrote the
  product's unit ("unit", "liter") instead of the customer's word, which broke the conversion.
  Code now clears any unit word the customer didn't write.
- **Ambiguous products.** "milk" matches three products; with the catalog in the prompt the
  model asked which one, but with the search tool it sometimes adds all of them. This is a known
  open issue (see below).
- **One prompt for two kinds of answers.** The product card first reused the order's answer
  classifier. Its prompt only knew orders, so "we have 12" (the stock the card asks for) was read
  as a new request and the card was lost. Fix: the same intents with a separate prompt for the
  card. The test had missed it because its card used shorter problem texts than the real card;
  it now uses the exact texts.
- **A fix shows the next bug.** Once "we have 12" reached the card, the packaging AI read the 12 as
  the size ("pack of 12 g"). Fix in code: a change that doesn't mention packaging keeps the card's
  packaging, and the packaging AI isn't asked.
- **Follow-up questions.** `classify` used the history, so "and on saturday?" was routed to the store
  questions, but the answering step got only "and on saturday?", and the search found nothing.
  Fix: a step that makes it a complete question first. Two lessons from it: the model left
  "what about sunday?" unchanged whatever the prompt said, which a second, narrower job ("ask the
  earlier question about X") fixed; and it once swapped a new question for the earlier one, so code
  checks that the message's own words are kept.
- **Testing async LLM code.** Running several `asyncio.run` calls in one test made every call after
  the first fail ("Event loop is closed"), because the shared Ollama client is tied to the first
  loop. Tests must run in one event loop, as the app does.

## Known limitations

- "milk" (several matching products) can add all matches instead of asking which one.
- Headings are chosen per piece, so two pieces on the same topic can get different headings.
- Every order and add-info request makes several LLM calls, and Ollama in Compose runs on the CPU,
  so answers are slow.
- Wrong admin entries in the knowledge base can't be deleted from Discord yet.
