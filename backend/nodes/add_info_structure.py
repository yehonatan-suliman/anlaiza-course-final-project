"""add_info: an admin's new store information -> chunks for the vector DB, in three steps.

1. split_info (graph node add_info): an agent with one tool, split_text, which calls the chunking
   API's /split endpoint (chunking_api/main.py) with split parameters the LLM chooses. The LLM drops
   the request words ("add that ...") and keeps every fact, then answers with the final pieces
   and parameters (SplitResult): the code saves what the LLM answers. If the LLM fails, the code
   splits the message itself with the default parameters.
2. simplify_info (graph node add_info_simplify): an LLM (no tools) rewrites every piece as short,
   simple statements: no request words, fixed spelling, every fact kept; a piece with no fact is dropped.
3. heading_info (graph node add_info_heading): an agent that gives every piece a heading. Its only
   tool, get_headings, is READ-ONLY: all the headings already in the vector DB, as a hint.
   The LLM may reuse one or create a new heading.

The LLM never changes the database: the code saves the result (graph.py, add_info_heading_node).
"""
import difflib
import re
import uuid
from typing import Literal

import httpx
from database.vector_db import db
from langchain.agents import create_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from my_init import settings
from pydantic import BaseModel, Field

SPLIT_METHOD = "admin_split"
DEFAULT_HEADING = "Store information"

_llm = ChatOllama(model=settings.llm_model, base_url=settings.ollama_base_url, temperature=0)


# ---------- step 1: split ----------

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


class SplitResult(BaseModel):
    """The LLM's final answer: the pieces to save and the split parameters it used."""
    pieces: list[str] = Field(description="The pieces to save, as split_text returned them.")
    params: SplitParams = Field(default_factory=SplitParams, description="The split parameters you used.")


@tool(args_schema=SplitTextArgs)
async def split_text(info: str, **params) -> str:
    """Split the store information into pieces for the knowledge base, with the given split parameters."""
    try:
        pieces = await split_with_api(info, SplitParams(**params))
    except httpx.HTTPStatusError as e:
        return f"Error: {e.response.text}"  # e.g. bad separator regex: the LLM can retry
    except httpx.HTTPError as e:
        return f"Error: the chunking API is not reachable ({e})"
    return "\n".join(f"{i + 1}. {p}" for i, p in enumerate(pieces))


# Turns the agent's plain-text answer into SplitResult (the local model often skips the format)
_format_split = _llm.with_structured_output(SplitResult).with_retry(stop_after_attempt=2)


async def split_info(text: str) -> tuple[list[str], SplitParams]:
    """Step 1: the admin's message as pieces + the parameters used, as the LLM answers them."""
    agent = create_agent(model=_llm, tools=[split_text], system_prompt=_SPLIT_PROMPT, response_format=SplitResult)
    try:
        result = await agent.ainvoke({"messages": [{"role": "user", "content": text}]})
        if not any(type(m).__name__ == "ToolMessage" for m in result["messages"]):
            # The LLM never called split_text: its answer is chat, not the admin's info.
            # Split the admin's own message instead (the simplify step cleans it after).
            return await split_with_api(text, SplitParams()), SplitParams()
        structured = result.get("structured_response")
        if structured is None:
            structured = await _format_split.ainvoke(
                "Write this answer as the pieces and the split parameters:\n" + str(result["messages"][-1].content))
    except Exception:  # the LLM failed: split the message ourselves with the defaults
        return await split_with_api(text, SplitParams()), SplitParams()
    return [p for p in structured.pieces if p.strip()], structured.params


# ---------- step 2: simplify ----------

class SimplePiece(BaseModel):
    text: str = Field(description=(
        "The piece rewritten as short, simple statements. Empty if it has no fact about the store."
    ))


_SIMPLIFY_PROMPT = (
    "You get ONE piece of new store information, to save in the store's knowledge base. "
    "Rewrite it as short, simple, correct statements about the store:\n"
    "- remove request words ('add info:', 'add that', 'please add our new ... policy:'),\n"
    "- remove list numbering ('1. ', '2) '),\n"
    "- fix spelling and grammar, start sentences with a capital letter, and capitalize names,\n"
    "- write it about the store ('we' -> 'the store'), in plain words; a fact about the store's "
    "assistant ('you', 'your') is store information too: write it about 'the assistant'.\n"
    "Keep EVERY fact and detail (numbers, days, names) and don't add facts. "
    "Use ONLY what is written in the piece: the examples below are not facts about this store.\n"
    "Return an EMPTY text if the piece has no fact about the store: only request words, or text "
    "that isn't store information (insults, swearing, jokes, chit-chat, questions).\n"
    "Examples:\n"
    "'the store menager name is yehonatan' -> 'The store manager's name is Yehonatan.'\n"
    "'add that we sell fresh bread every morning' -> 'The store sells fresh bread every morning.'\n"
    "'items can be returned within 14 days' -> 'Items can be returned within 14 days.'\n"
    "'your name is dana-bot' -> 'The assistant's name is dana-bot.'\n"
    "'Please add our new return policy:' -> '' (no fact)\n"
    "'and you are stupid' -> '' (not store information)"
)


def _from_piece(simple: str, piece: str) -> bool:
    """True if most words of the rewritten text are in the original piece (allowing typo fixes
    like 'menager' -> 'manager'): an LLM that invents a fact (e.g. copies a prompt example) fails."""
    original = re.findall(r"[a-z0-9]+", piece.lower())
    words = [w for w in re.findall(r"[a-z0-9]+", simple.lower()) if w not in _REWRITE_WORDS]
    if not words:
        return True
    found = sum(1 for w in words if difflib.get_close_matches(w, original, n=1, cutoff=0.75))
    return found / len(words) >= 0.5


# Words the rewrite may add without them being in the piece ('we' -> 'the store', grammar)
_REWRITE_WORDS = {
    "the", "a", "an", "store", "store's", "is", "are", "was", "s", "it", "its", "of", "to", "be", "can",
    "and", "for", "on", "in", "at", "by", "with", "if", "per", "has", "have", "offers", "provides",
    "all", "any", "this", "that", "there", "not", "cannot", "t",
}

_simplify = (
    ChatPromptTemplate.from_messages([("system", _SIMPLIFY_PROMPT), ("human", "{piece}")])
    | _llm.with_structured_output(SimplePiece)
).with_retry(stop_after_attempt=2)


async def simplify_info(pieces: list[str]) -> list[str]:
    """Step 2: every piece, one at a time, as short, simple statements (no tools, no DB).
    A piece the LLM fails on is kept as it is. A piece with no store fact, or whose rewrite
    isn't based on the piece (an invented fact), is dropped: the result may be empty."""
    simple = []
    for piece in pieces:
        try:
            text = (await _simplify.ainvoke({"piece": piece})).text.strip()
        except Exception:
            text = piece
        if text and _from_piece(text, piece):
            simple.append(text)
    return simple


# ---------- step 3: headings ----------

class Heading(BaseModel):
    heading: str = Field(description="One short heading (topic) for the piece.")


_HEADING_PROMPT = (
    "You give a heading (a short topic) to ONE piece of new store information, "
    "e.g. 'Opening hours', 'Delivery', 'Returns'. "
    "First call get_headings once: it returns all the headings already in the knowledge base. "
    "They are ONLY a help. Reuse one, exactly as written, only if its topic is the SAME topic as the "
    "piece (what the piece is about), not just because they share a word. If none has the same "
    "topic, create a new short heading that names the piece's topic. Examples:\n"
    "'The store manager's name is Dan.' with 'Store name' in the list -> NOT 'Store name' "
    "(that is about the store's name); a fitting existing heading like 'About the store', or a new "
    "'Store manager'.\n"
    "'On Friday we close at 14:00.' with 'Opening hours' in the list -> 'Opening hours'.\n"
    "A heading is a TOPIC of 1-4 words, never the fact itself: 'Store manager', not "
    "'Store manager's name is Dan'.\n"
    "You may also get the headings given to the other pieces of the same message: if the piece has "
    "the same topic as one of them, use that heading too.\n"
    "Answer with the piece's heading."
)


# Turns the agent's plain-text answer into a Heading (no tools, no DB)
_format_heading = _llm.with_structured_output(Heading).with_retry(stop_after_attempt=2)


@tool
def get_headings() -> str:
    """All the headings already in the knowledge base (read-only)."""
    try:
        headings = db.headings()
    except Exception as e:
        return f"Error: {e}"
    if not headings:
        return "The knowledge base has no headings yet: create new headings."
    return "\n".join(f"- {h}" for h in headings)


async def _heading_for(agent, piece: str, earlier: list[str]) -> str:
    """One piece's heading; `earlier` are the headings given to this message's earlier pieces."""
    content = f"Piece: {piece}"
    if earlier:
        content += "\nHeadings of the other pieces of this message: " + ", ".join(dict.fromkeys(earlier))
    try:
        result = await agent.ainvoke({"messages": [{"role": "user", "content": content}]})
        structured = result.get("structured_response")
        if structured is None:  # the local model often answers in plain text: format that answer
            structured = await _format_heading.ainvoke(
                f"{content}\n\nHeading chosen for it:\n{result['messages'][-1].content}")
        return structured.heading.strip() or DEFAULT_HEADING
    except Exception:  # a small local model may fail the format
        return DEFAULT_HEADING


async def heading_info(pieces: list[str]) -> list[str]:
    """Step 3: a heading for every piece, one at a time. get_headings only reads the DB;
    nothing is written here."""
    agent = create_agent(model=_llm, tools=[get_headings], system_prompt=_HEADING_PROMPT,
                         response_format=Heading)
    headings: list[str] = []
    for piece in pieces:
        headings.append(await _heading_for(agent, piece, headings))
    return headings


# ---------- records for the vector DB ----------

def to_records(pieces: list[str], headings: list[str], params: SplitParams,
               user_id: str) -> tuple[list[str], list[dict]]:
    """Texts and metadatas in the same shape as the PDF chunks (text = heading + piece)."""
    batch = uuid.uuid4().hex[:8]
    texts, metadatas = [], []
    for i, (piece, heading) in enumerate(zip(pieces, headings)):
        texts.append(f"{heading}\n{piece}")
        metadatas.append({
            "chunk_id": f"admin-{batch}-{i}", "chunk": piece, "headings": heading,
            "split_method": SPLIT_METHOD, "split_params": params.model_dump_json(),
            "source": "admin", "added_by": str(user_id),
        })
    return texts, metadatas
