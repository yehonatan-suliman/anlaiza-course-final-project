"""add_product, AI step: read the new product from the admin's message, with two small AI calls at
once (one job each is more reliable with a small model):
- details: name, price, category, starting stock;
- packaging: container, size, unit.
The AI GUESSES the category and packaging when they aren't said, like the most similar existing
products (lookup.py); it never guesses the price or the starting stock. With `current` (the card),
the message is a change to it ('price 4.90', 'category snacks') and the AI returns the whole card.
"""
import asyncio

from database.models import Product
from database.sql_db import SessionLocal
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from nodes.add_product.lookup import similar_text
from nodes.add_product.models import NewProduct, Unit
from nodes.add_product.written import mentions_packaging
from nodes.llm import HISTORY, structured
from pydantic import BaseModel, Field
from sqlalchemy import select


class _Details(BaseModel):
    # All required (null allowed): the small model skips optional fields
    name: str | None = Field(description="The new product's name, e.g. 'Almond milk', 'Cola Zero 1.5L'.")
    price: float | None = Field(description="The price in NIS, e.g. 14.9. null if not said: never guess it.")
    category: str = Field(description="The store category it belongs to: one of the existing categories "
                                      "when one fits. Guess it when not said.")
    starting_stock: float | None = Field(ge=0, description="How many are in stock now ('we have 20' -> 20, "
                                                           "'none in stock' -> 0). null if not said: never guess it.")


class _Packaging(BaseModel):
    # All required (null allowed): the small model skips optional fields
    container: str = Field(description=(
        "What one unit is sold in: 'carton', 'bottle', 'bag', 'pack', 'jar', 'box'..., or 'by_weight' "
        "when it is sold loose by the kilo. Guess the usual one when not said."
    ))
    size: float = Field(description="The number of how much one container holds: '1 liter carton' -> 1, "
                                    "'200 g pack' -> 200, 'carton of 12' -> 12, '1.5L' -> 1.5. Guess the usual size when not said.")
    unit: Unit = Field(description="The unit of size: liter, kg, g, or unit (pieces: 'carton of 12 eggs' -> unit).")


_HISTORY_NOTE = (
    "\n\nThe chat may start with earlier messages: the admin may be answering the store's question "
    "about a product they started adding. Combine the details from all those messages.\n"
    "The message may show 'Current product' and a 'Change': return the WHOLE product with the change "
    "applied, everything else as it is in the current product ('price 4.90' changes only the price)."
)
_DETAILS_PROMPT = (
    "A supermarket admin is adding a NEW product. Read its name, price, category and starting stock.\n"
    "Category: when not said, take it from the most similar product already in the store (below). "
    "Price and starting stock: only what the admin wrote, else null: never guess them.\n"
    "Existing categories: {categories}.\n"
    "The most similar products already in the store:\n{similar}\n"
    "Examples:\n"
    "'add almond milk, 14.90 per 1 liter carton, we have 20' -> 'Almond milk', 14.9, 'Dairy', 20\n"
    "'we now sell mango, 12.90 per kilo' -> 'Mango', 12.9, 'Produce', null\n"
    "'add cookies' -> 'Cookies', null, 'Bakery', null\n"
    "Sizes are not stock: 'cookies, 9.90 for a 200 g pack' -> starting_stock null (200 g is the "
    "pack's size); only 'we have 20' / '20 in stock' / 'none in stock' is a starting stock.\n"
    "The name comes from the message that started adding the product: answers to the store's "
    "questions only give the missing details. After 'add cookies', the answer 'package' or '500g' "
    "-> the name is still 'Cookies' (a container is never the name)." + _HISTORY_NOTE
)
_PACKAGING_PROMPT = (
    "A supermarket admin is adding a NEW product. Read only HOW it is sold: the container, how much "
    "one holds, and the unit. When it isn't said: find the product below that is the same KIND of "
    "product (a fruit like a fruit, a soda like a soda, a soft cheese like a soft cheese) and copy "
    "its container, size and unit. E.g. 'add kiwi' with \"- Apples (Produce): container 'by_weight'\" below "
    "-> 'by_weight', 1, 'kg'. Only when none below is the same kind, guess how a supermarket "
    "usually sells it.\n"
    "Containers already used: {containers}.\n"
    "The most similar products already in the store:\n{similar}\n"
    "Examples:\n"
    "'almond milk, 14.90 per 1 liter carton' -> container 'carton', size 1, unit 'liter'\n"
    "'mango, 12.90 per kilo' -> 'by_weight', 1, 'kg'\n"
    "'cookies, 9.90 for a 200 g pack' -> 'pack', 200, 'g'\n"
    "'free range eggs, 24.90 for a carton of 12' -> 'carton', 12, 'unit'\n"
    "'add pepsi' (not said: guess) -> 'bottle', 1.5, 'liter'\n"
    "A stock amount is not the size: 'we have 20' / '20 in stock' never changes the size." + _HISTORY_NOTE
)


def _reader(system_prompt: str, schema):
    return structured(schema, ChatPromptTemplate.from_messages([("system", system_prompt), HISTORY, ("human", "{text}")]))


_details = _reader(_DETAILS_PROMPT, _Details)
_packaging = _reader(_PACKAGING_PROMPT, _Packaging)


def _categories_and_containers() -> tuple[str, str]:
    """The store's categories and containers, for the prompts (two DISTINCT queries, not the catalog)."""
    with SessionLocal() as session:
        categories = session.scalars(select(Product.category).distinct().order_by(Product.category)).all()
        containers = session.scalars(select(Product.container).distinct().order_by(Product.container)).all()
    return ", ".join(categories), ", ".join(c for c in containers if c != "by_weight")


def _card_text(card: dict) -> str:
    """The card for the AI, when the admin changes it."""
    def show(value):
        return "unknown" if value is None else f"{value:g}" if isinstance(value, float) else value
    return "\n".join(f"{label}: {show(card.get(key))}" for label, key in [
        ("name", "name"), ("category", "category"), ("container", "container"), ("size", "container_amount"),
        ("unit", "unit"), ("price (NIS)", "price"), ("starting stock", "starting_stock")])


def _admin_text(text: str, history: list[BaseMessage] | None, admin_texts: list[str] | None) -> str:
    """Everything the admin wrote: the earlier Discord messages, this flow's messages and this one."""
    return "\n".join([*(m.content for m in history or [] if m.type == "human"), *(admin_texts or []), text])


async def _read_packaging(shared: dict, containers: str, text: str, current: dict | None) -> _Packaging:
    """How it is sold. A change that doesn't mention packaging ('we have 12', 'price 6.5') keeps the
    card's: the AI isn't asked, so it can't take the 12 for the size."""
    if current and not mentions_packaging(text):
        return _Packaging(container=current["container"], size=current["container_amount"], unit=current["unit"])
    return await _packaging.ainvoke({**shared, "containers": containers})


async def structure_new_product(text: str, history: list[BaseMessage] | None,
                                current: dict | None = None, admin_texts: list[str] | None = None) -> NewProduct:
    """The product as the AI understood it (not checked yet).
    current: the card the admin is changing (text is then the change).
    admin_texts: what the admin wrote earlier in this flow (to know what was written, not guessed)."""
    categories, containers = await asyncio.to_thread(_categories_and_containers)
    # searched by the card's name on a change, else by the message
    similar = await asyncio.to_thread(similar_text, current["name"] if current else text)
    message = f"Current product:\n{_card_text(current)}\n\nChange: {text}" if current else text
    shared = {"text": message, "history": history or [], "similar": similar}
    details, packaging = await asyncio.gather(
        _details.ainvoke({**shared, "categories": categories}),
        _read_packaging(shared, containers, text, current),
    )
    new = NewProduct(**details.model_dump(), container=packaging.container, container_amount=packaging.size,
                     unit=packaging.unit, admin_text=_admin_text(text, history, admin_texts))
    if current and not new.name:  # a change never removes the name
        new.name = current.get("name")
    return new
