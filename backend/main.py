import asyncio
from contextlib import asynccontextmanager

from database.checkpointer import open_checkpointer
from database.sql_db import init_db
from database.vector_db import db
from discord_bot import client
from fastapi import FastAPI
from graph.run import init_graph
from my_init import settings
from utils.mcp_tools import load_catalog
from utils.upload_data import build_references


@asynccontextmanager
async def lifespan(app: FastAPI):
    await asyncio.to_thread(init_db)

    # Load the reference PDF into the vector DB once (Chroma persists it on disk)
    if db.has_reference():
        print("Reference data already in the vector DB - skipping upload")
    else:
        texts, metadatas = await build_references()
        await asyncio.to_thread(db.set_reference, texts, metadatas)
        print(f"Loaded {len(texts)} reference chunks into the vector DB")

    # The products, for the buy / add-stock search by meaning (only new, renamed or removed ones are written)
    catalog = await load_catalog()
    await asyncio.to_thread(db.sync_products, catalog)
    print(f"Product vector search ready ({len(catalog)} products)")

    # The checkpointer (paused orders) stays open while the app runs
    async with open_checkpointer() as checkpointer:
        init_graph(checkpointer)

        # Start the Discord bot alongside the API, stop it on shutdown
        task = None
        if settings.discord_token:
            task = asyncio.create_task(client.start(settings.discord_token))
        else:
            print("DISCORD_TOKEN not set - running API without the Discord bot")
        try:
            yield
        finally:  # runs even when shutdown cancels the lifespan (Ctrl+C, reload)
            if task:
                await client.close()  # stops the heartbeat thread before the loop closes
                task.cancel()


app = FastAPI(title="AI Business Assistant", lifespan=lifespan)


@app.get("/")
def root():
    return {"message": "AI Business Assistant API is running"}


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
