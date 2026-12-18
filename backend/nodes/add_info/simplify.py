"""add_info step 2: the AI (no tools, no DB) rewrites every piece as short, simple statements: no
request words, fixed spelling, every fact kept. A piece with no store fact is dropped."""
import difflib
import re

from langchain_core.prompts import ChatPromptTemplate
from nodes.llm import structured
from pydantic import BaseModel, Field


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

_simplify = structured(SimplePiece, ChatPromptTemplate.from_messages([("system", _SIMPLIFY_PROMPT), ("human", "{piece}")]))

# Words the rewrite may add without them being in the piece ('we' -> 'the store', grammar)
_REWRITE_WORDS = {
    "the", "a", "an", "store", "store's", "is", "are", "was", "s", "it", "its", "of", "to", "be", "can",
    "and", "for", "on", "in", "at", "by", "with", "if", "per", "has", "have", "offers", "provides",
    "all", "any", "this", "that", "there", "not", "cannot", "t",
}


def _from_piece(simple: str, piece: str) -> bool:
    """True if most words of the rewritten text are in the original piece (allowing typo fixes
    like 'menager' -> 'manager'): an AI that invents a fact (e.g. copies a prompt example) fails."""
    original = re.findall(r"[a-z0-9]+", piece.lower())
    words = [w for w in re.findall(r"[a-z0-9]+", simple.lower()) if w not in _REWRITE_WORDS]
    if not words:
        return True
    found = sum(1 for w in words if difflib.get_close_matches(w, original, n=1, cutoff=0.75))
    return found / len(words) >= 0.5


async def _rewrite(piece: str) -> str:
    """One piece as simple statements; the piece itself when the AI fails."""
    try:
        return (await _simplify.ainvoke({"piece": piece})).text.strip()
    except Exception:
        return piece


async def simplify_info(pieces: list[str]) -> list[str]:
    """Every piece, one at a time, as short, simple statements. A piece with no store fact, or whose
    rewrite isn't based on the piece (an invented fact), is dropped: the result may be empty."""
    simple = []
    for piece in pieces:
        text = await _rewrite(piece)
        if text and _from_piece(text, piece):
            simple.append(text)
    return simple
