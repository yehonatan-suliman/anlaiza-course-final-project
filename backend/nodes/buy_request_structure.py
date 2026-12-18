"""Buy requests, step 1: understand the customer's message, one small AI job at a time.

1. split  (AI, once):     the message -> one short text per item, using the earlier messages
                          ("6 eggs and a 6-pack of water" -> ["6 eggs", "a 6-pack of water"]).
2. match  (AI agent, per item): searches the store's products with ONE tool, search_products
                          (vector search in ChromaDB, by meaning: 'soda' -> Cola, 'beaf' -> Ground
                          beef), and returns the ids the item could mean. The whole catalog is
                          never in a prompt. Code decides: one -> found, several -> ask which,
                          none -> not sold.
3. amount (AI, per item): the number and the word it counts, knowing the product
                          ("a 6-pack of water" -> 1 pack, "half a kilo of cheese" -> 0.5 kg).
Steps 2-3 run for all items at the same time.

Code then only builds the questions for the customer ("Which milk do you want: ...?",
"We don't sell pizza.") and returns an Extraction; buy_request_validation.py checks it
(real ids, amounts in containers, stock), as before.
"""
import asyncio
import json
import re
from difflib import SequenceMatcher

from database.vector_db import db
from langchain.agents import create_agent
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from my_init import settings
from nodes.buy_request_validation import BuyRequest, container_size, containers_word
from pydantic import BaseModel, Field

# ---------- the result (unchanged: validation, pricing, change and undo use it) ----------

class ExtractedItem(BaseModel):
    product_id: int = Field(description="The id of the matching product from the catalog.")
    product_name: str = Field(description="The product's name exactly as in the catalog, e.g. 'Milk 3%'.")
    amount: float = Field(gt=0, description="The number the customer wrote, as digits. 1 if not said.")
    unit_word: str | None = Field(default=None, description=(
        "The word the amount counts: 'kg', 'g', 'liters', 'cartons', 'bottles', 'eggs'... null if none."
    ))


class Extraction(BaseModel):
    items: list[ExtractedItem] = Field(default_factory=list)
    unclear: str | None = None  # questions for the customer, built by code


# ---------- what each AI step fills ----------

class ItemList(BaseModel):
    items: list[str] = Field(default_factory=list, description=(
        "One short text per product asked for, with its amount, in the customer's words, "
        "e.g. ['6 eggs', 'a 6-pack of water', '2 Milk 1%']. Empty if the message asks for no product."
    ))


class ProductMatch(BaseModel):
    product_words: str = Field(description="Only the product's name words, without amounts or words "
                                           "like 'more', 'some': '2 cartons of milk' -> 'milk', "
                                           "'more meat' -> 'meat', 'a pizza' -> 'pizza'.")
    product_ids: list[int] = Field(default_factory=list, description=(
        "The ids of the found products the item could mean: ONE id when it is clear, several ids "
        "when it could be more than one product, [] when none of them fits."
    ))


class Amount(BaseModel):
    amount: float = Field(gt=0, description="How many, as a number: 'two' -> 2, 'half' -> 0.5, 'a dozen' -> 12. 1 if no amount is said.")
    unit_word: str | None = Field(default=None, description=(
        "What the amount counts: a weight or volume ('kg', 'g', 'liter'), a container ('carton', 'pack', "
        "'bottle', 'bag') or the pieces inside ('eggs', 'pitas'). null if only the product is named."
    ))


# ---------- prompts ----------

_SPLIT_SYSTEM = (
    "You read messages a customer sends to a supermarket and list the products they want to buy.\n"
    "Return one short text per product, with its amount, in the customer's own words. "
    "Don't match products, don't convert amounts, don't add products.\n"
    "Examples:\n"
    "'6 eggs and a 6-pack of water' -> ['6 eggs', 'a 6-pack of water']\n"
    "'I want 2 milk 3%, half a kilo of yellow cheese and pizza' -> ['2 milk 3%', 'half a kilo of yellow cheese', 'pizza']\n"
    "'add water' -> ['water'] (the customer adds it to their order)\n"
    "'hello' -> []\n\n"
    "The chat may start with earlier messages. List what the LAST message asks for; use the "
    "earlier messages only to understand it:\n"
    "- an answer to the store's question: the store asked 'Which milk do you want: Milk 1%, Milk 3% or "
    "Oat milk?' and the answer is '3%, 2 of them' -> ['2 Milk 3%']\n"
    "- a reference: 'the same as before', 'another one of those', 'that milk' -> the items meant, "
    "written with their amount and full name, e.g. ['2 Milk 1%', '1 Hummus']\n"
    "A product named in the last message by itself is read on its own ('I want milk' -> ['milk']).\n\n"
    "A change to an order: the message shows 'My current order' and a change. List the COMPLETE "
    "updated order: every item of the current order that stays (with its amount), changed as asked, "
    "plus what is added. E.g. current order '1 pack of Mineral water 6-pack', '2 tubs of Hummus', "
    "change 'remove the water' -> ['2 tubs of Hummus']."
)
_SPLIT_STOCK_SYSTEM = (
    "You read messages a supermarket staff member sends to ADD products to the stock (a delivery "
    "arrived, or 'add ... to the stock') and list those products.\n"
    "Return one short text per product, with its amount, in the staff member's own words. "
    "Don't match products, don't convert amounts, don't add products.\n"
    "Examples:\n"
    "'we received 20 cartons of milk 3% and 30 kg bananas' -> ['20 cartons of milk 3%', '30 kg bananas']\n"
    "'add to the stock more meat' -> ['meat']\n"
    "'add 5 packs of butter' -> ['5 packs of butter']\n"
    "'add 20 bottles to the cola' -> ['20 bottles of cola']\n"
    "'hello' -> []; 'add 20' with no product in it or in the earlier messages -> []\n\n"
    "The chat may start with earlier messages. List what the LAST message asks for; use the "
    "earlier messages only to understand it:\n"
    "- an answer to the store's question: the store asked 'Which meat do you want: Chicken breast "
    "or Ground beef?' and the answer is 'beef' -> ['Ground beef']; the store asked 'How much?' and "
    "the answer is '10 kg' -> the product asked about, e.g. ['10 kg Ground beef']\n"
    "- only an amount, about the product of the earlier messages: the staff asked 'how much butter "
    "left?', the store answered 'Butter is out of stock.', then 'add 20' -> ['20 Butter']\n"
    "- a reference: 'the same as last time', 'more of that' -> the items meant, with their full name"
)
_HISTORY = MessagesPlaceholder("history", optional=True)  # earlier Discord messages (Human/AI)
_split_prompt = ChatPromptTemplate.from_messages([("system", _SPLIT_SYSTEM), _HISTORY, ("human", "{text}")])
_split_stock_prompt = ChatPromptTemplate.from_messages([("system", _SPLIT_STOCK_SYSTEM), _HISTORY, ("human", "{text}")])

_MATCH_SYSTEM = (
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

_AMOUNT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "Read the amount of one item of a supermarket order. The product is already known.\n"
        "amount: the number the customer asked for. unit_word: what that number counts.\n"
        "A number that is part of the product's NAME is not an amount: for 'Mineral water 6-pack', "
        "'a 6-pack of water' -> amount 1, unit_word 'pack'; for 'Eggs L (12)', 'eggs' -> amount 1, "
        "unit_word null.\n"
        "Examples:\n"
        "'6 eggs' -> 6, 'eggs'\n"
        "'2 cartons of eggs' -> 2, 'cartons'\n"
        "A number BEFORE a container word counts containers, also when the word is written singular: "
        "'40 bag of maku' -> 40, 'bag' (40 bags, even if one bag holds 40)\n"
        "'2 dozen eggs' -> 24, 'eggs' (a dozen is 12)\n"
        "'half a kilo of yellow cheese' -> 0.5, 'kg'\n"
        "'500 g cheese' -> 500, 'g'\n"
        "'2 milk 3%' -> 2, null\n"
        "'cola' -> 1, null"
    )),
    ("human", "Product: {product}\nItem: {item}"),
])

_llm = ChatOllama(
    model=settings.llm_model,
    base_url=settings.ollama_base_url,
    temperature=0,
)

# One retry each: a small local model occasionally returns output that doesn't match the schema
_split = (_split_prompt | _llm.with_structured_output(ItemList)).with_retry(stop_after_attempt=2)
_split_stock = (_split_stock_prompt | _llm.with_structured_output(ItemList)).with_retry(stop_after_attempt=2)
# Fills ProductMatch from the agent's searches when its own answer doesn't fit the format
# (the local model often answers in loose text after tool calls)
_format_match = _llm.with_structured_output(ProductMatch).with_retry(stop_after_attempt=2)
_amount = (_AMOUNT_PROMPT | _llm.with_structured_output(Amount)).with_retry(stop_after_attempt=2)


def _product_text(product: dict) -> str:
    """'Eggs L (12), sold as carton of 12' / 'Bananas, sold by weight (kg)'."""
    if product["container"] == "by_weight":
        return f"{product['name']}, sold by weight (kg)"
    return f"{product['name']}, sold as {product['container']} of {container_size(product)}"


# ---------- steps 2-3 for one item, and the questions (code) ----------

def _search_tool(catalog: dict[int, dict], seen: set[int]):
    """The agent's tool: vector search over the products (ChromaDB). Every id it shows is put in
    `seen`, so the agent's answer can be checked: only products it actually found count."""
    @tool
    async def search_products(query: str) -> str:
        """Search the store's products by meaning. Spelling mistakes and other names are fine
        ('beaf', 'soda'). Returns the closest products (up to 5) as 'id: name, container'."""
        ids = [i for i in await asyncio.to_thread(db.search_products, query, 5) if i in catalog]
        # + every product whose name has the searched word ('water' -> Salt water AND Mineral water
        # 6-pack): the vector search's cutoff can drop a product that really has the word
        words = {w for w in re.findall(r"[a-z]+", query.lower()) if len(w) >= 3}
        ids += [i for i, p in catalog.items() if i not in ids and words & set(re.findall(r"[a-z]+", p["name"].lower()))]
        ids = ids[:8]
        seen.update(ids)
        return "\n".join(f"{i}: {_product_text(catalog[i])}" for i in ids) or "nothing found"
    return search_products


def _spelled_alike(name: str, item_words: set[str]) -> bool:
    """A word of the product name (3+ letters) is the same as, or a small spelling change of, an item
    word: 'beef'~'beaf', 'ketchop'~'ketchup', 'chicken'~'chiken'. 'bread'/'breast' are not alike."""
    words = [w for w in re.findall(r"[a-z]+", name.lower()) if len(w) >= 3]
    return any(SequenceMatcher(None, w, iw).ratio() >= 0.75 for w in words for iw in item_words if len(iw) >= 3)


def _without_amount(item: str) -> str:
    """'20 katchop' -> 'katchop' (for the reply 'We don't sell katchop.')."""
    return re.sub(r"^\s*\d+(?:\.\d+)?\s*", "", item) or item


async def _match_item(item: str, catalog: dict[int, dict]) -> tuple[list[int], str]:
    """Step 2: an agent searches with search_products and returns (ids, product words)."""
    seen: set[int] = set()
    agent = create_agent(model=_llm, tools=[_search_tool(catalog, seen)],
                         system_prompt=_MATCH_SYSTEM, response_format=ProductMatch)
    result = await agent.ainvoke({"messages": [HumanMessage(f"Item: {item}")]})

    match = result.get("structured_response")
    if match is None:
        answer = str(result["messages"][-1].content).strip()
        try:  # the agent often answers with just the ids as text, e.g. '[2]' or '[1, 2, 3]'
            ids = [int(i) for i in json.loads(answer)]  # '[2]' or '["2"]'
            match = ProductMatch(product_ids=ids, product_words=_without_amount(item))
        except (ValueError, TypeError):
            pass
    if match is None:
        found = "\n".join(m.content for m in result["messages"] if isinstance(m, ToolMessage)) or "nothing"
        match = await _format_match.ainvoke([
            SystemMessage(_MATCH_SYSTEM + "\n\nThe searches already found these products (use ONLY "
                          "these ids):\n" + found + "\n\nThe searcher's answer: " + answer),
            HumanMessage(f"Item: {item}"),
        ])
    what = match.product_words.strip() or item
    # exact check: a found product's full name is written in the item ('2 hummus', '2 Milk 1%') -> that one
    item_words = set(item.lower().split())
    exact = [i for i in seen if set(catalog[i]["name"].lower().split()) <= item_words]  # any word order
    if len(exact) == 1:
        return exact, what
    # spelling check: ONE found product has a name word spelled almost like an item word -> that one
    # ('beaf' ~ Ground beef, 'katchop' / 'ketchup' ~ Ketchop); the vector search alone ranks these badly
    close = [i for i in seen if _spelled_alike(catalog[i]["name"], item_words)]
    if len(close) == 1:
        return close, what
    return [i for i in match.product_ids if i in seen], what  # only ids the search really showed


async def _understand_item(item: str, catalog: dict[int, dict]) -> ExtractedItem | str:
    """One item -> an ExtractedItem, or a message for the customer (several fit / not sold)."""
    try:
        ids, what = await _match_item(item, catalog)
    except Exception:
        return f"I couldn't understand '{item}'."

    options = [catalog[i] for i in dict.fromkeys(ids)]
    if not options:
        return f"We don't sell {what}."
    if len(options) > 1:  # exact check: one option's full name written in the item ('2 Milk 1%') -> that one
        exact = [p for p in options if p["name"].lower() in item.lower()]
        options = exact if len(exact) == 1 else options
    if len(options) > 1:
        names = [p["name"] for p in options]
        return f"Which {what} do you want: {', '.join(names[:-1])} or {names[-1]}?"
    product = options[0]

    try:
        amount: Amount = await _amount.ainvoke({"item": item, "product": _product_text(product)})
    except Exception:
        return f"I'm not sure how much {product['name']} you want."
    return ExtractedItem(product_id=product["id"], product_name=product["name"],
                         amount=amount.amount, unit_word=amount.unit_word)


async def _structure(split, text: str, catalog: dict[int, dict], history: list[BaseMessage] | None) -> Extraction:
    listed: ItemList = await split.ainvoke({"text": text, "history": history or []})  # step 1
    results = await asyncio.gather(*(_understand_item(i, catalog) for i in listed.items if i.strip()))
    items = [r for r in results if isinstance(r, ExtractedItem)]
    questions = [r for r in results if isinstance(r, str)]
    return Extraction(items=items, unclear=" ".join(questions) or None)


def _with_current_order(change: str, current: BuyRequest, catalog: dict[int, dict]) -> str:
    """Message for a correction: the current order (in containers, so it converts back 1:1) + the change."""
    lines = []
    for item in current.items:
        product = catalog[item.product_id]
        if product["container"] == "by_weight":
            lines.append(f"- {item.quantity:g} kg {product['name']}")
        else:
            lines.append(f"- {item.quantity:g} {containers_word(product, item.quantity)} of {product['name']}")
    return (
        "My current order:\n" + "\n".join(lines) + f"\n\nChange to my order: {change}\n\n"
        "(List my COMPLETE updated order: keep the items I didn't change.)"
    )


async def structure_buy_request(
    text: str,
    catalog: dict[int, dict],
    current: BuyRequest | None = None,
    history: list[BaseMessage] | None = None,
) -> Extraction:
    """The customer's products as the AI understood them (not checked yet).

    With `current`, `text` is a change to that order and the result is the full updated order.
    history: earlier chat messages (HumanMessage / AIMessage), only to understand `text`.
    """
    if current is not None:
        text = _with_current_order(text, current, catalog)
    try:
        return await _structure(_split, text, catalog, history)
    except Exception:
        return Extraction(unclear="I couldn't understand your order. Try e.g. '2 milk 3% and 1 kg bananas'.")


async def structure_stock_request(
    text: str, catalog: dict[int, dict], history: list[BaseMessage] | None = None,
) -> Extraction:
    """add_stock: the products a staff member wants to add to the stock (not checked yet).
    history: earlier chat messages (HumanMessage / AIMessage), only to understand `text`."""
    try:
        return await _structure(_split_stock, text, catalog, history)
    except Exception:
        return Extraction(unclear="I couldn't understand what to add. Try e.g. '20 cartons of milk 3% and 30 kg bananas'.")
