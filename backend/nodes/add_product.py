"""add_product (admins): add a new product to the catalog. Works like a buy cart: the product is
a card the admin sees, changes with typed messages, and confirms with a button.

1. structure_new_product (AI, two small calls at once): the admin's message (+ earlier messages)
   -> details (name, price, category, starting stock) and packaging (container, size, unit).
   The AI GUESSES the category and the packaging when they aren't said ('add pepsi' -> bottle of
   1.5 liter); it never guesses the price or the starting stock. With `current` (the card), the
   message is a change to it ('price 4.90', 'category snacks') and the AI returns the whole card.
2. validate_new_product (code): the card + its problems, all at once. Code decides what was
   guessed (not written by the admin) and removes a price / stock the admin never wrote; asks for
   NIS prices; refuses 'a bottle of 18 pieces' and names that already exist; notes a very similar
   product. The whole catalog is never loaded: ChromaDB finds the closest products, their rows
   come from the database by id, and one exact query is the safety net for duplicates.
3. product_confirm_node: shows the card and pauses. A typed message is a change (-> the AI again),
   Confirm (only when nothing is missing) saves it, Cancel drops it.
4. save_new_product (code, one transaction): the products row + its inventory row, then the
   product is added to the vector search (sync_products: never a duplicate entry).
"""
import asyncio
import re
from decimal import Decimal
from typing import Literal

from database.models import Inventory, Product
from database.sql_db import SessionLocal
from database.vector_db import db
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import ChatOllama
from langgraph.types import Command, interrupt
from my_init import settings
from pydantic import BaseModel, Field
from sqlalchemy import func, select

SIMILAR_DISTANCE = 0.25  # vector distance below which an existing product counts as "very similar"


# ---------- 1. what the AI fills ----------

class NewProduct(BaseModel):
    """The new product as the AI understood it (filled by two small AI calls, see below)."""
    name: str | None = None
    category: str | None = None
    price: float | None = None
    container: str | None = None
    container_amount: float | None = None
    unit: Literal["liter", "kg", "g", "unit"] | None = None
    admin_text: str = ""  # everything the admin wrote about it (code fills it): what was written, what guessed
    starting_stock: float | None = None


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
    unit: Literal["liter", "kg", "g", "unit"] = Field(description=(
        "The unit of size: liter, kg, g, or unit (pieces: 'carton of 12 eggs' -> unit)."
    ))


_HISTORY_NOTE = (
    "\n\nThe chat may start with earlier messages: the admin may be answering the store's question "
    "about a product they started adding. Combine the details from all those messages.\n"
    "The message may show 'Current product' and a 'Change': return the WHOLE product with the change "
    "applied, everything else as it is in the current product ('price 4.90' changes only the price)."
)
_DETAILS_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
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
    )),
    MessagesPlaceholder("history", optional=True),
    ("human", "{text}"),
])
_PACKAGING_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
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
        "'add pepsi' (not said: guess) -> 'bottle', 1.5, 'liter'" + _HISTORY_NOTE
    )),
    MessagesPlaceholder("history", optional=True),
    ("human", "{text}"),
])

_llm = ChatOllama(model=settings.llm_model, base_url=settings.ollama_base_url, temperature=0)
# One retry each: a small local model occasionally returns output that doesn't match the schema
_details = (_DETAILS_PROMPT | _llm.with_structured_output(_Details)).with_retry(stop_after_attempt=2)
_packaging = (_PACKAGING_PROMPT | _llm.with_structured_output(_Packaging)).with_retry(stop_after_attempt=2)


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


async def structure_new_product(text: str, history: list[BaseMessage] | None,
                                current: dict | None = None, admin_texts: list[str] | None = None) -> NewProduct:
    """Two small AI calls at the same time (one job each is more reliable with a small model).
    current: the card the admin is changing (text is then the change).
    admin_texts: what the admin wrote earlier in this flow (to know what was written, not guessed)."""
    categories, containers = await asyncio.to_thread(_categories_and_containers)
    # the closest existing products (ChromaDB top 5 -> their rows from the database): the AI guesses
    # category and packaging like them. Searched by the card's name on a change, else by the message.
    similar = await asyncio.to_thread(_similar_text, current["name"] if current else text)
    message = f"Current product:\n{_card_text(current)}\n\nChange: {text}" if current else text
    details, packaging = await asyncio.gather(
        _details.ainvoke({"text": message, "history": history or [], "categories": categories, "similar": similar}),
        _packaging.ainvoke({"text": message, "history": history or [], "containers": containers, "similar": similar}),
    )
    written = [*(m.content for m in history or [] if m.type == "human"), *(admin_texts or []), text]
    new = NewProduct(**details.model_dump(), container=packaging.container,
                     container_amount=packaging.size, unit=packaging.unit, admin_text="\n".join(written))
    if current and not new.name:  # a change never removes the name
        new.name = current.get("name")
    return new


# ---------- 2. checks (code) ----------

def _key(name: str) -> str:
    """'Cola 1.5 L' and 'cola 1.5l' are the same name."""
    return re.sub(r"[^a-z0-9%.]", "", name.lower())


def _same_name_in_db(keys: set[str]) -> str | None:
    """Safety net for the duplicate check, straight from the database (not the vector copy):
    a product whose name, lower-case without spaces, is one of `keys`."""
    plain = {k.replace(" ", "") for k in keys}
    with SessionLocal() as session:
        return session.scalar(select(Product.name).where(
            func.replace(func.lower(Product.name), " ", "").in_(plain)))


def _closest_products(queries: list[str]) -> list[tuple[dict, float]]:
    """ChromaDB finds the top 5 closest products for each query; their real rows are then read from
    the database by id. Returns (product, distance), closest first, each product once."""
    best: dict[int, float] = {}
    for query in queries:
        for product_id, distance in db.closest_products(query, k=5):
            best[product_id] = min(distance, best.get(product_id, distance))
    if not best:
        return []
    with SessionLocal() as session:
        rows = session.scalars(select(Product).where(Product.id.in_(best))).unique().all()
    found = [({"id": p.id, "name": p.name, "category": p.category, "container": p.container,
               "container_amount": float(p.container_amount), "unit": p.unit}, best[p.id]) for p in rows]
    return sorted(found, key=lambda pair: pair[1])


def _similar_text(query: str) -> str:
    """'- Hummus (Pantry): tub of 400 g' lines: the closest existing products, for the AI's guesses."""
    lines = [f"- {p['name']} ({p['category']}): " + ("container 'by_weight' (sold loose by the kg)" if p["container"] == "by_weight"
             else f"container '{p['container']}', size {p['container_amount']:g}, unit '{p['unit']}'")
             for p, _ in _closest_products([query])]
    return "\n".join(lines) or "(none)"


_NUMBER = r"\d+(?:\.\d+)?"
_CURRENCY = r"(?:\$|usd\b|dollars?\b|€|eur\b|euros?\b)"
# Containers that hold one thing: 'a bottle of 18 pieces' is a mistake ('a pack of 18 bottles'?)
_SINGLE_CONTAINERS = {"bottle", "can", "jar", "cup", "tub", "loaf", "piece"}
# Words that say how a product is sold, never what it is (the name check, without a final 's')
_CONTAINER_WORDS = _SINGLE_CONTAINERS | {"pack", "package", "packet", "carton", "bag", "box", "bundle", "byweight"}
# A size written by the admin: word -> (unit, factor). Longest words first, so 'kg' isn't read as 'g'
_SIZE_UNITS = {"kilograms": ("kg", 1), "kilogram": ("kg", 1), "kilo": ("kg", 1), "kg": ("kg", 1),
               "grams": ("g", 1), "gram": ("g", 1), "gr": ("g", 1), "g": ("g", 1),
               "liters": ("liter", 1), "liter": ("liter", 1), "litres": ("liter", 1), "litre": ("liter", 1),
               "ml": ("liter", 0.001), "l": ("liter", 1)}
_NO_STOCK =r"\b(?:none|zero|nothing|empty|no stock|out of stock)\b"


def _was_written(number: float, text: str) -> bool:
    """Did the admin write this number? ('1.5' in '1.5L', '12' in 'carton of 12')"""
    return any(float(n) == number for n in re.findall(_NUMBER, text))


def _in_foreign_currency(price: float, text: str) -> bool:
    """Was THIS price written with $ / dollar / € / euro next to it? ('4$', '$4', '4 dollars')
    Only this number counts: an earlier '4$' doesn't block a later '4.90'."""
    for match in re.finditer(rf"(\$|€)?\s*({_NUMBER})\s*({_CURRENCY})?", text, re.I):
        if float(match.group(2)) == price and (match.group(1) or match.group(3)):
            return True
    return False


def _guessed(new: NewProduct) -> list[str]:
    """Exact checks against what the admin wrote. The price and the stock must be written (else they
    are removed: the card asks for them); the category and packaging may be guessed (returned, so
    the card can show '(my guess)')."""
    text = new.admin_text.lower()
    last = text.splitlines()[-1] if text else ""  # the admin's latest message
    if new.starting_stock is None and re.search(_NO_STOCK, last):
        new.starting_stock = 0  # 'none in stock': the AI often leaves 0 empty
    sizes = re.findall(rf"({_NUMBER})\s*({'|'.join(_SIZE_UNITS)})\b", last)
    if len(sizes) == 1 and new.container != "by_weight":  # the admin wrote ONE size ('a 200 g pack'): it wins over the AI's
        number, unit = sizes[0]
        unit, factor = _SIZE_UNITS[unit]
        new.container_amount, new.unit = float(number) * factor, unit
    pieces = re.search(rf"({_NUMBER})\s*(?:pieces?|pcs|units?)\b", last)
    if pieces and new.container_amount == float(pieces.group(1)):
        new.unit = "unit"  # '18 pieces' counts pieces, whatever unit the AI picked
    if new.price is not None and not _was_written(new.price, text):
        new.price = None
    if new.starting_stock is not None and not (
            _was_written(new.starting_stock, text) or (new.starting_stock == 0 and re.search(_NO_STOCK, text))):
        new.starting_stock = None
    guessed = []
    if new.category and new.category.lower() not in text:
        guessed.append("category")
    if new.container == "by_weight":
        written = re.search(r"kilo|kg|weight", text)
    else:
        written = (new.container or "").rstrip("s") in text and _was_written(new.container_amount or 0, text)
    if not written:
        guessed.append("packaging")
    return guessed


def _clean_name(new: NewProduct) -> str | None:
    """The product name, or None when there isn't a real one. 'package' is how it is sold, not its
    name; 'cookies' -> 'Cookies' (the rest as written: 'Cola Zero 1.5L')."""
    if not new.name or _key(new.name).rstrip("s") in _CONTAINER_WORDS | {_key(new.container or "")}:
        return None
    name = new.name.strip()
    return name[0].upper() + name[1:]


def _price_problems(new: NewProduct) -> list[str]:
    """Missing, not in NIS (the price is then removed), or not more than 0."""
    if new.price is not None and _in_foreign_currency(new.price, new.admin_text):
        new.price = None
        return ["Prices are in NIS: what is the price in NIS?"]
    if new.price is None:
        return ["What is the price, in NIS?"]
    if new.price <= 0:
        return ["The price must be more than 0."]
    return []


def _stock_problems(new: NewProduct) -> list[str]:
    if new.starting_stock is None:
        return ["How many are in stock now? (write e.g. 'we have 20', or 'none')"]
    return []


def _packaging_problems(new: NewProduct) -> list[str]:
    """'A bottle of 18 pieces' (a pack of 18 bottles?) and a size that isn't more than 0."""
    problems = []
    if (new.container or "").lower() in _SINGLE_CONTAINERS and new.unit == "unit" and (new.container_amount or 0) > 1:
        n = f"{new.container_amount:g}"
        problems.append(f"A {new.container} of {n} pieces? Did you mean a pack of {n} {new.container}s "
                        f"(write 'pack of {n}'), or a {new.container} of 1.5 liter?")
    if (new.container_amount or 0) <= 0:
        problems.append("How much does one hold? (e.g. 1 liter, 500 g, 12 pieces)")
    return problems


def _duplicate_check(name: str, new: NewProduct) -> tuple[list[str], str]:
    """(problems, note): a product with the same name is a problem; a very similar one is a note.
    The same name also when the size is in one name and not the other ('Cola' + 1.5 liter = 'Cola 1.5L').
    ChromaDB finds the closest products; one exact database query is the safety net."""
    if not new.unit or (new.container_amount or 0) <= 0:
        return [], ""  # no size yet: checked again once the card has one
    short_unit = {"liter": "l", "kg": "kg", "g": "g", "unit": ""}[new.unit]
    with_size = f"{name} {new.container_amount:g}{short_unit}"
    keys = {_key(name), _key(with_size)}
    closest = _closest_products([name, with_size])
    duplicate = next((p["name"] for p, _ in closest if _key(p["name"]) in keys), None)
    duplicate = duplicate or _same_name_in_db({name.lower(), with_size.lower()})
    if duplicate:
        return [(f"{duplicate} is already in the store: change the name, or cancel and add "
                 f"stock instead (e.g. 'we received 10 {duplicate}').")], ""
    if closest and closest[0][1] < SIMILAR_DISTANCE:
        return [], f"Note: it looks similar to {closest[0][0]['name']}, which is already in the store."
    return [], ""


def _to_card(name: str, new: NewProduct, guessed: list[str]) -> dict:
    """The product card: what the admin sees, changes and confirms."""
    return {
        "name": name, "category": (new.category or "Other").strip().title(),
        "price": round(new.price, 2) if new.price is not None else None,
        "container": (new.container or "").strip().lower(),
        "container_amount": new.container_amount, "unit": new.unit,
        "starting_stock": new.starting_stock, "guessed": guessed,
    }


def validate_new_product(new: NewProduct) -> tuple[dict | None, list[str], str]:
    """(the card, its problems, a note). The card is None only when there is no name at all.

    The card may be incomplete (price / stock missing): the problems say what to fix, all at once."""
    if new.container == "by_weight":  # sold by the kilo: always 1 kg per "container"
        new.container_amount, new.unit = 1, "kg"
    name = _clean_name(new)
    if not name:
        return None, ["What is the name of the product you want to add?"], ""

    guessed = _guessed(new)  # first: removes a price / stock the admin never wrote
    duplicate_problems, note = _duplicate_check(name, new)
    problems = [*_price_problems(new), *_stock_problems(new), *_packaging_problems(new), *duplicate_problems]
    return _to_card(name, new, guessed), problems, note


def _packaging_text(card: dict) -> str:
    if card["container"] == "by_weight":
        return "sold by weight (price per kg)"
    amount = f"{card['container_amount']:g}" + ("" if card["unit"] == "unit" else f" {card['unit']}")
    return f"{card['container']} of {amount}"


def product_summary(card: dict) -> str:
    """'Almond milk (Dairy): carton of 1 liter, 14.90 NIS per carton. Starting stock: 20.'"""
    per = "kg" if card["container"] == "by_weight" else card["container"]
    return (f"{card['name']} ({card['category']}): {_packaging_text(card)}, {card['price']:.2f} NIS per {per}. "
            f"Starting stock: {card['starting_stock']:g}.")


def product_card(card: dict, problems: list[str], note: str = "") -> str:
    """The product as the admin sees it while adding it (like the order of a buy)."""
    guess = set(card.get("guessed", []))
    mark = " (my guess)"
    price = f"{card['price']:.2f} NIS" if card["price"] is not None else "missing"
    stock = f"{card['starting_stock']:g}" if card["starting_stock"] is not None else "missing"
    lines = [
        f"New product: {card['name']}",
        f"- Category: {card['category']}" + (mark if "category" in guess else ""),
        f"- Sold as: {_packaging_text(card)}" + (mark if "packaging" in guess else ""),
        f"- Price: {price}",
        f"- Starting stock: {stock}",
    ]
    text = "\n".join(lines)
    if problems:
        text += "\n\n" + "\n".join(problems)
    if note:
        text += f"\n\n{note}"
    text += ("\n\nWhat would you like to do?\n"
             "- Change or add something (write it, e.g. 'price 4.90', 'we have 20', 'category snacks')\n")
    text += "- Confirm or Cancel (buttons)" if not problems else "- Cancel (write 'cancel')"
    return text


# ---------- 3. confirm (graph node) ----------

def product_confirm_node(state: dict) -> Command:
    """Show the card and pause. No side effects (re-run on resume).
    Buttons: Confirm (only without problems) -> add_product_done; Cancel -> cancel_product.
    Typed text -> classify_product_answer (confirm / cancel / change / other, like an order's answer)."""
    card, problems = state["new_product"], state.get("product_problems") or []
    question = product_card(card, problems, state.get("product_note") or "")
    # buttons only when it can be saved; while something is missing the admin just writes
    answer = interrupt(question if problems else {"question": question, "buttons": ["confirm", "cancel"]})

    if isinstance(answer, dict):  # a button click
        if answer.get("button") == "confirm" and not problems:
            return Command(goto="add_product_done")
        if answer.get("button") == "cancel":
            return Command(goto="cancel_product")
        return Command(goto="product_confirm")
    # typed text: the AI interprets it in classify_product_answer (an AI call can't be in this node)
    return Command(goto="classify_product_answer", update={"answer": answer})


# ---------- 4. save (code) ----------

def _insert(card: dict) -> dict[int, dict]:
    """Insert the product and its inventory row (one transaction); return the catalog for the vector search."""
    with SessionLocal() as session, session.begin():
        if session.scalar(select(Product.id).where(func.lower(Product.name) == card["name"].lower())):
            raise ValueError(f"{card['name']} is already in the store.")  # added meanwhile
        product = Product(
            name=card["name"], category=card["category"], price=Decimal(str(card["price"])),
            container=card["container"], container_amount=Decimal(str(card["container_amount"])),
            unit=card["unit"],
        )
        session.add(product)
        session.flush()  # gives product.id
        session.add(Inventory(product_id=product.id, quantity=Decimal(str(card["starting_stock"]))))
        rows = session.scalars(select(Product)).unique().all()
        return {p.id: {"id": p.id, "name": p.name, "category": p.category} for p in rows}


async def save_new_product(card: dict) -> None:
    catalog = await asyncio.to_thread(_insert, card)
    await asyncio.to_thread(db.sync_products, catalog)  # findable by buy / add-stock right away
