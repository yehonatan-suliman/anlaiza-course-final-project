# Architecture

## Services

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

## Request flow (LangGraph)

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
