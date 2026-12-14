# Architecture

## Services

```mermaid
flowchart TB
    user["Customer / staff<br/>(Discord)"]

    subgraph compose["Docker Compose"]
        subgraph backend["backend container: FastAPI + Discord bot"]
            bot["Discord bot<br/>discord_bot.py"]
            api["FastAPI<br/>main.py"]
            graph["LangGraph flow<br/>graph.py"]
        end
        mcp["mcp<br/>MCP server over HTTP<br/>mcp_server/server.py<br/>read-only tools"]
        chunk["chunking-api<br/>FastAPI + Docling<br/>/chunk  /split"]
        pg[("PostgreSQL<br/>stock, staff,<br/>graph checkpoints")]
        redis[("Redis<br/>active conversation<br/>per customer")]
        chroma[("ChromaDB<br/>store documents<br/>+ admin info")]
    end

    ollama["Ollama (host)<br/>qwen3:4b-instruct<br/>nomic-embed-text"]

    user <--> bot
    bot --> graph
    api -- "starts at startup" --> bot
    graph -- "search_stock / list_stock" --> mcp
    mcp --> pg
    graph -- "buy / add stock (code, one transaction)" --> pg
    graph -- "pause / resume orders" --> pg
    graph --> redis
    graph -- "RAG search, add info" --> chroma
    graph -- "split_text tool, PDF at startup" --> chunk
    graph -- "LLM calls" --> ollama
    chroma -- "embeddings" --> ollama
```

## Request flow (LangGraph)

```mermaid
flowchart LR
    start([message]) --> classify["classify<br/>(LLM, Pydantic)"]
    classify --> auth{"router_auth<br/>admin check in code"}

    auth -->|get_info| rag["RAG answer<br/>from ChromaDB"] --> e1([reply])
    auth -->|stock_question| agent["agent +<br/>MCP tools"] --> e2([reply])
    auth -->|not admin| deny["deny"] --> e3([reply])

    auth -->|buy| buy["buy<br/>agent + search_stock"] --> val["validate_order<br/>(code)"] --> price["calculate_price<br/>(code)"] --> confirm["confirm_order<br/>⏸ wait for customer"]
    confirm --> ans{"classify_answer<br/>(LLM)"}
    ans -->|change| change["change_order"] --> val
    ans -->|confirm| pay["payment<br/>⏸ Pay / Cancel buttons"] --> done["confirm_buy<br/>stock − items"] --> e4([reply])
    ans -->|cancel| cancel["cancel_order"] --> e5([reply])
    ans -->|other| other["answer_other"] --> classify

    auth -->|add_stock, admin| as["add_stock<br/>agent + search_stock"] --> vs["validate_stock<br/>(code)"] --> sc["stock_confirm<br/>⏸ Confirm / Cancel"] --> asd["add_stock_done<br/>stock + items"] --> e6([reply])

    auth -->|add_info, admin| split["add_info<br/>split_text tool"] --> simp["add_info_simplify<br/>(LLM)"] --> head["add_info_heading<br/>get_headings tool"] --> save["add_info_save<br/>(code)"] --> e7([reply])
```

⏸ = human in the loop: the graph pauses with `interrupt()`, is saved by the checkpointer, and the
customer's next message (or button click) resumes it.
