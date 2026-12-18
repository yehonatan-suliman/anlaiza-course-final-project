"""add_info step 3: an agent gives every piece a heading. Its only tool, get_headings, is READ-ONLY:
all the headings already in the vector DB, as a hint. The AI may reuse one or create a new heading."""
from database.vector_db import db
from langchain.agents import create_agent
from langchain_core.tools import tool
from nodes.llm import agent_answer, llm
from pydantic import BaseModel, Field

DEFAULT_HEADING = "Store information"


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


def _request(piece: str, earlier: list[str]) -> str:
    """The message to the agent: the piece, and the headings given to this message's earlier pieces."""
    if not earlier:
        return f"Piece: {piece}"
    return f"Piece: {piece}\nHeadings of the other pieces of this message: " + ", ".join(dict.fromkeys(earlier))


async def _heading_for(agent, piece: str, earlier: list[str]) -> str:
    """One piece's heading; the default heading when the AI fails."""
    request = _request(piece, earlier)
    try:
        result = await agent.ainvoke({"messages": [{"role": "user", "content": request}]})
        answer = await agent_answer(result, Heading, f"{request}\n\nHeading chosen for it:")
        return answer.heading.strip() or DEFAULT_HEADING
    except Exception:  # a small local model may fail the format
        return DEFAULT_HEADING


async def heading_info(pieces: list[str]) -> list[str]:
    """A heading for every piece, one at a time. get_headings only reads the DB; nothing is written here."""
    agent = create_agent(model=llm, tools=[get_headings], system_prompt=_HEADING_PROMPT, response_format=Heading)
    headings: list[str] = []
    for piece in pieces:
        headings.append(await _heading_for(agent, piece, headings))
    return headings
