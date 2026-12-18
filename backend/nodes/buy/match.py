"""Understanding step 2 (AI agent, per item): which store products the item could mean.

The agent has ONE tool, search_products (vector search in ChromaDB, by meaning: 'soda' -> Cola,
'beaf' -> Ground beef) and answers with ids; the whole catalog is never in a prompt. Code then
checks the answer: only ids the search really showed count, and a product whose name is written
in the item (or spelled almost like it) is taken directly.
"""
import asyncio
import json
import re
from collections.abc import Callable
from difflib import SequenceMatcher

from database.vector_db import db
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from nodes.llm import llm, structured
from nodes.shared.packaging import described
from pydantic import BaseModel, Field


class ProductMatch(BaseModel):
    product_words: str = Field(description="Only the product's name words, without amounts or words "
                                           "like 'more', 'some': '2 cartons of milk' -> 'milk', "
                                           "'more meat' -> 'meat', 'a pizza' -> 'pizza'.")
    product_ids: list[int] = Field(default_factory=list, description=(
        "The ids of the found products the item could mean: ONE id when it is clear, several ids "
        "when it could be more than one product, [] when none of them fits."
    ))


_MATCH_PROMPT = (
    "Match one item from a supermarket order to the store's products and return their ids. "
    "Ignore the amount at the start ('2 ...', 'half a kilo of ...').\n"
    "Find the products with the search_products tool, never guess an id. Search with the product "
    "word ('milk', 'water', 'cheese'); the search understands spelling mistakes and other names. "
    "If the results don't fit, search again with another word ('coke' -> 'cola').\n"
    "Then answer with the ids from the results:\n"
    "- clear -> one id: 'water' -> Mineral water 6-pack, 'coke' -> Cola 1.5L, 'eggs' -> Eggs L (12), "
    "'2 milk 3%' -> only Milk 3%, 'beaf' -> Ground beef\n"
    "- could be several -> all their ids: 'milk' -> Milk 3%, Milk 1%, Oat milk; 'bread' -> every bread; "
    "a general word -> every product of that kind: 'meat' -> Chicken breast, Ground beef\n"
    "- none of the results is meant -> []: 'pizza'\n"
    "The search also returns products that don't fit: leave those out."
)

# Fills ProductMatch from the agent's searches when its own answer doesn't fit the format
# (the local model often answers in loose text after tool calls)
_format_match = structured(ProductMatch)


# ---------- the search tool ----------

def _words(text: str) -> set[str]:
    """The words of 3+ letters ('2 Milk 3%' -> {'milk'}): what name checks compare."""
    return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) >= 3}


def _search_ids(query: str, catalog: dict[int, dict]) -> list[int]:
    """Up to 8 products: the vector search's closest ones, plus every product whose name has a
    searched word ('water' -> Salt water AND Mineral water 6-pack: the vector search's cutoff can
    drop a product that really has the word)."""
    ids = [i for i in db.search_products(query, 5) if i in catalog]
    words = _words(query)
    ids += [i for i, p in catalog.items() if i not in ids and words & _words(p["name"])]
    return ids[:8]


def _search_tool(catalog: dict[int, dict], seen: set[int]):
    """The agent's tool. Every id it shows is put in `seen`, so the agent's answer can be checked."""
    @tool
    async def search_products(query: str) -> str:
        """Search the store's products by meaning. Spelling mistakes and other names are fine
        ('beaf', 'soda'). Returns the closest products (up to 5) as 'id: name, container'."""
        ids = await asyncio.to_thread(_search_ids, query, catalog)
        seen.update(ids)
        return "\n".join(f"{i}: {described(catalog[i])}" for i in ids) or "nothing found"
    return search_products


# ---------- the agent's answer ----------

def _without_amount(item: str) -> str:
    """'20 katchop' -> 'katchop' (for the reply 'We don't sell katchop.')."""
    return re.sub(r"^\s*\d+(?:\.\d+)?\s*", "", item) or item


def _ids_from_text(answer: str, item: str) -> ProductMatch | None:
    """The agent often answers with just the ids as text: '[2]', '[1, 2, 3]' or '["2"]'."""
    try:
        return ProductMatch(product_ids=[int(i) for i in json.loads(answer)], product_words=_without_amount(item))
    except (ValueError, TypeError):
        return None


async def _format_answer(result: dict, item: str) -> ProductMatch:
    """The agent's loose answer + what its searches found -> ProductMatch (one more model call)."""
    found = "\n".join(m.content for m in result["messages"] if isinstance(m, ToolMessage)) or "nothing"
    answer = str(result["messages"][-1].content).strip()
    return await _format_match.ainvoke([
        SystemMessage(_MATCH_PROMPT + "\n\nThe searches already found these products (use ONLY "
                      "these ids):\n" + found + "\n\nThe searcher's answer: " + answer),
        HumanMessage(f"Item: {item}"),
    ])


async def _run_agent(item: str, catalog: dict[int, dict], seen: set[int]) -> ProductMatch:
    """The agent searches and answers; its answer as ProductMatch, whatever form it came in."""
    agent = create_agent(model=llm, tools=[_search_tool(catalog, seen)],
                         system_prompt=_MATCH_PROMPT, response_format=ProductMatch)
    result = await agent.ainvoke({"messages": [HumanMessage(f"Item: {item}")]})
    return (result.get("structured_response")
            or _ids_from_text(str(result["messages"][-1].content).strip(), item)
            or await _format_answer(result, item))


# ---------- code checks ----------

def _named_in(product: dict, item: str) -> bool:
    """The product's full name is written in the item, in any word order ('2 hummus', '2 Milk 1%')."""
    name = product["name"].lower()
    return name in item.lower() or set(name.split()) <= set(item.lower().split())


def _spelled_alike(product: dict, item: str) -> bool:
    """A word of the product name is a small spelling change of an item word: 'beef'~'beaf',
    'ketchop'~'ketchup', 'chicken'~'chiken'. 'bread'/'breast' are not alike."""
    return any(SequenceMatcher(None, w, iw).ratio() >= 0.75 for w in _words(product["name"]) for iw in _words(item))


def _the_only(ids, test: Callable[[dict, str], bool], item: str, catalog: dict[int, dict]) -> list[int] | None:
    """[id] when exactly ONE of the products passes `test`, else None."""
    passing = [i for i in ids if test(catalog[i], item)]
    return passing if len(passing) == 1 else None


async def match_item(item: str, catalog: dict[int, dict]) -> tuple[list[int], str]:
    """(the ids the item could mean, the product words for messages: 'milk', 'pizza')."""
    seen: set[int] = set()
    match = await _run_agent(item, catalog, seen)
    what = match.product_words.strip() or item
    # the vector search alone ranks spelling mistakes badly ('beaf' ~ Ground beef): checked by code
    for test in (_named_in, _spelled_alike):
        if one := _the_only(seen, test, item, catalog):
            return one, what
    ids = [i for i in dict.fromkeys(match.product_ids) if i in seen]  # only ids the search really showed
    return _the_only(ids, _named_in, item, catalog) or ids, what
