"""add_info step 1: the admin's message -> pieces, with the chunking API (chunking_api/main.py).

An agent with one tool, split_text, which calls the API's /split endpoint with split parameters the
AI chooses. The AI drops the request words ("add that ...") and keeps every fact, then answers with
the final pieces and parameters: the code saves what it answers. If the AI fails, the code splits
the message itself with the default parameters.
"""
from typing import Literal

import httpx
from langchain.agents import create_agent
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from my_init import settings
from nodes.llm import agent_answer, llm
from pydantic import BaseModel, Field


class SplitParams(BaseModel):
    """The /split parameters (chunking_api/main.py SplitRequest, without the text)."""
    chunk_size: int = Field(200, gt=0, description="Max characters per piece (100-300).")
    chunk_overlap: int = Field(0, ge=0, description="Characters repeated between neighbouring pieces.")
    separators: list[str] | None = Field(None, description=(
        "Where to split, tried in order. null = sentence ends (the default). "
        "E.g. ['\\n'] for one fact per line, [';', ','] for a list in one line."
    ))
    is_separator_regex: bool = Field(False, description="True only if the separators are regular expressions.")
    keep_separator: Literal["start", "end", False] = Field("end", description="Where the separator stays.")
    strip_whitespace: bool = Field(True, description="Trim spaces around each piece.")


class SplitTextArgs(SplitParams):
    """The split_text tool's arguments: the text + the split parameters."""
    info: str = Field(description="The information to store, already without the request words.")


class SplitResult(BaseModel):
    """The AI's final answer: the pieces to save and the split parameters it used."""
    pieces: list[str] = Field(description="The pieces to save, as split_text returned them.")
    params: SplitParams = Field(default_factory=SplitParams, description="The split parameters you used.")


_SPLIT_PROMPT = (
    "A supermarket admin sends new store information to save in the store's knowledge base. "
    "Your only job: call the split_text tool once with the information. "
    "In 'info', write the information itself as clear statements about the store, WITHOUT the "
    "request words. Examples:\n"
    "'Add that we are closed on Saturday' -> info 'The store is closed on Saturday.'\n"
    "'Please add our new return policy: items can be returned within 14 days' -> "
    "info 'Items can be returned within 14 days.'\n"
    "Keep EVERY fact in the message (all of them, even on different topics), and don't add facts "
    "that aren't in it. Choose split parameters that fit the text: "
    "chunk_size 50-300: for separate facts use a small size (about 50-80) so EACH fact becomes "
    "its own piece; larger (200-300) only for one connected text; "
    "chunk_overlap 0 for separate facts, 20-50 for long connected text; "
    "separators null (sentence ends) unless the text is a list: then e.g. ['\\n'] or [';', ',']. "
    "If the pieces look wrong (facts cut in the middle), call it again with other parameters. "
    "Then answer with the final pieces (as split_text returned them) and the split parameters you used."
)


async def split_with_api(text: str, params: SplitParams) -> list[str]:
    """POST /split on the chunking API: the text's pieces."""
    async with httpx.AsyncClient(base_url=settings.chunking_api_url, timeout=30) as client:
        response = await client.post("/split", json={"text": text, **params.model_dump()})
        response.raise_for_status()
    return response.json()["pieces"]


@tool(args_schema=SplitTextArgs)
async def split_text(info: str, **params) -> str:
    """Split the store information into pieces for the knowledge base, with the given split parameters."""
    try:
        pieces = await split_with_api(info, SplitParams(**params))
    except httpx.HTTPStatusError as e:
        return f"Error: {e.response.text}"  # e.g. bad separator regex: the AI can retry
    except httpx.HTTPError as e:
        return f"Error: the chunking API is not reachable ({e})"
    return "\n".join(f"{i + 1}. {p}" for i, p in enumerate(pieces))


async def _split_by_default(text: str) -> tuple[list[str], SplitParams]:
    """The admin's own message, split with the default parameters (the simplify step cleans it after)."""
    return await split_with_api(text, SplitParams()), SplitParams()


async def _ai_split(text: str) -> SplitResult | None:
    """The agent's pieces and parameters; None when it never called split_text (its answer is
    chat, not the admin's info)."""
    agent = create_agent(model=llm, tools=[split_text], system_prompt=_SPLIT_PROMPT, response_format=SplitResult)
    result = await agent.ainvoke({"messages": [{"role": "user", "content": text}]})
    if not any(isinstance(m, ToolMessage) for m in result["messages"]):
        return None
    return await agent_answer(result, SplitResult, "Write this answer as the pieces and the split parameters:")


async def split_info(text: str) -> tuple[list[str], SplitParams]:
    """The admin's message as pieces + the parameters used, as the AI answers them."""
    try:
        split = await _ai_split(text)
    except Exception:  # the AI failed: split the message ourselves
        split = None
    if split is None:
        return await _split_by_default(text)
    return [p for p in split.pieces if p.strip()], split.params
