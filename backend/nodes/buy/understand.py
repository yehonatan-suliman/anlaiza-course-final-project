"""Understand a buy (or add-stock) message, one small AI job at a time:

1. split  (split.py, once):     the message -> one short text per item.
2. match  (match.py, per item): the store products the item could mean.
3. amount (amount.py, per item): the number and the word it counts.
Steps 2-3 run for all items at the same time. Code only writes the questions for the user
("Which milk do you want: ...?", "We don't sell pizza.") and returns an Extraction; validate.py
then checks it (real ids, amounts in containers, stock).
"""
import asyncio

from langchain_core.messages import BaseMessage
from nodes.buy.amount import read_amount
from nodes.buy.match import match_item
from nodes.buy.models import BuyRequest, ExtractedItem, Extraction
from nodes.buy.split import split_items
from nodes.shared.packaging import containers_word, is_by_weight


def _which_question(what: str, options: list[dict]) -> str:
    """'Which milk do you want: Milk 1%, Milk 3% or Oat milk?'"""
    names = [p["name"] for p in options]
    return f"Which {what} do you want: {', '.join(names[:-1])} or {names[-1]}?"


async def _understand_item(item: str, catalog: dict[int, dict]) -> ExtractedItem | str:
    """One item -> an ExtractedItem, or a message for the user (several fit / not sold / unclear)."""
    try:
        ids, what = await match_item(item, catalog)
    except Exception:
        return f"I couldn't understand '{item}'."
    if not ids:
        return f"We don't sell {what}."
    if len(ids) > 1:
        return _which_question(what, [catalog[i] for i in ids])
    product = catalog[ids[0]]
    try:
        amount = await read_amount(item, product)
    except Exception:
        return f"I'm not sure how much {product['name']} you want."
    return ExtractedItem(product_id=product["id"], product_name=product["name"],
                         amount=amount.amount, unit_word=amount.unit_word)


async def _understand(text: str, catalog: dict[int, dict], history: list[BaseMessage] | None,
                      for_stock: bool) -> Extraction:
    """Split the message, then understand every item at the same time."""
    items = await split_items(text, history, for_stock)
    results = await asyncio.gather(*(_understand_item(item, catalog) for item in items))
    questions = [r for r in results if isinstance(r, str)]
    return Extraction(items=[r for r in results if isinstance(r, ExtractedItem)], unclear=" ".join(questions) or None)


def _with_current_order(change: str, current: BuyRequest, catalog: dict[int, dict]) -> str:
    """Message for a change: the current order (in containers, so it converts back 1:1) + the change."""
    lines = []
    for item in current.items:
        product = catalog[item.product_id]
        if is_by_weight(product):
            lines.append(f"- {item.quantity:g} kg {product['name']}")
        else:
            lines.append(f"- {item.quantity:g} {containers_word(product, item.quantity)} of {product['name']}")
    return (
        "My current order:\n" + "\n".join(lines) + f"\n\nChange to my order: {change}\n\n"
        "(List my COMPLETE updated order: keep the items I didn't change.)"
    )


async def structure_buy_request(
    text: str, catalog: dict[int, dict], current: BuyRequest | None = None, history: list[BaseMessage] | None = None,
) -> Extraction:
    """The customer's products as the AI understood them (not checked yet).
    With `current`, `text` is a change to that order and the result is the full updated order."""
    if current is not None:
        text = _with_current_order(text, current, catalog)
    try:
        return await _understand(text, catalog, history, for_stock=False)
    except Exception:
        return Extraction(unclear="I couldn't understand your order. Try e.g. '2 milk 3% and 1 kg bananas'.")


async def structure_stock_request(text: str, catalog: dict[int, dict], history: list[BaseMessage] | None = None) -> Extraction:
    """add_stock: the products a staff member wants to add to the stock (not checked yet)."""
    try:
        return await _understand(text, catalog, history, for_stock=True)
    except Exception:
        return Extraction(unclear="I couldn't understand what to add. Try e.g. '20 cartons of milk 3% and 30 kg bananas'.")
