import asyncio
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel

from chat import get_reply
from discord_bot import client

load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Start the Discord bot alongside the API, stop it on shutdown
    token = os.getenv("DISCORD_TOKEN")
    task = None
    if token:
        task = asyncio.create_task(client.start(token))
    else:
        print("DISCORD_TOKEN not set - running API without the Discord bot")
    yield
    if task:
        await client.close()
        task.cancel()


app = FastAPI(title="AI Business Assistant", lifespan=lifespan)


class ChatRequest(BaseModel):
    user_id: str
    text: str


class ChatResponse(BaseModel):
    reply: str


@app.get("/")
def root():
    return {"message": "AI Business Assistant API is running"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    return ChatResponse(reply=get_reply(req.user_id, req.text))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
