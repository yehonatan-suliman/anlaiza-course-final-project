"""Buy requests, step 2: check the LLM's structured order with code (no LLM here).

- Every product id must exist in the catalog; the name is taken from the catalog.
- The amount is converted into containers with the real container sizes. From the word the
  customer wrote after the number, the code decides whether they counted containers
  ("2 milk", "2 cartons") or what's inside ("6 eggs", "500 g").
- When it doesn't come out exact (6 eggs, cartons of 12), the customer gets a question
  instead of a guess.
- There must be enough in stock (containers_in_stock from the catalog); if not, the item is
  left out and the customer is told how much is left.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

if TYPE_CHECKING:  # only for type hints: buy_request_structure imports this module
    from nodes.buy_request_structure import ExtractedItem, Extraction


# ---------- the validated order ----------

class OrderItem(BaseModel):
    product_id: int
    product_name: str
    quantity: float  # number of containers (kg for by_weight products)
    by_weight: bool = False            # quantity is kg
    container: str | None = None       # 'bag', 'carton' ... (None: by weight / older saved orders)
    container_size: str | None = None  # how much one holds, for messages: '40', '1 liter', '500 g'


class BuyRequest(BaseModel):
    items: list[OrderItem] = Field(default_factory=list)
    unclear: str | None = None  # questions for the customer


# ---------- unit conversion ----------

# word -> (kind, factor to the kind's base unit: g, ml, or a count)
_UNITS = {
    "g": ("mass", 1), "gr": ("mass", 1), "gram": ("mass", 1), "grams": ("mass", 1),
    "kg": ("mass", 1000), "kilo": ("mass", 1000), "kilos": ("mass", 1000),
    "kilogram": ("mass", 1000), "kilograms": ("mass", 1000),
    "ml": ("volume", 1), "l": ("volume", 1000), "liter": ("volume", 1000), "liters": ("volume", 1000),
    "litre": ("volume", 1000), "litres": ("volume", 1000),
    "dozen": ("count", 12), "dozens": ("count", 12),  # '1 dozen eggs' = 12 eggs
}

_CONTAINER_WORDS = {
    "carton", "bag", "pack", "package", "bottle", "tub", "cup", "jar", "loaf", "loaves",
    "box", "can", "packet", "piece",
}


def _unit(word: str | None) -> tuple[str, float]:
    """Kind and factor of a unit word. Anything that isn't a mass/volume ('egg', 'pita') is a count."""
    return _UNITS.get((word or "").strip().lower(), ("count", 1))


def _is_container_word(word: str) -> bool:
    w = word.strip().lower()
    return w in _CONTAINER_WORDS or w.rstrip("s") in _CONTAINER_WORDS or w.removesuffix("es") in _CONTAINER_WORDS


def _counts_containers(item: ExtractedItem, product: dict) -> bool:
    """Did the customer count containers ('2 milk', '2 cartons') or what's inside ('6 eggs', '500 g')?"""
    word = item.unit_word
    if word and _unit(word)[0] != "count":
        return False  # a weight / volume
    if word and _is_container_word(word):
        return True
    if product["container"] == "by_weight":
        return True  # '3 bananas' -> 3 kg (by_weight items are counted in kg)
    # Product word or no word: products sold as a pack of pieces (eggs, pita) are counted in pieces
    return not (product["unit"] == "unit" and product["container_amount"] > 1)


def container_size(product: dict) -> str:
    """How much one container holds, for messages: '12', '1 liter', '500 g'."""
    amount = f"{product['container_amount']:g}"
    return amount if product["unit"] == "unit" else f"{amount} {product['unit']}"


def containers_word(product: dict, n: float) -> str:
    """'carton' / 'cartons', 'loaf' / 'loaves'."""
    word = product["container"]
    if n == 1:
        return word
    return "loaves" if word == "loaf" else f"{word}s"


def _to_containers(item: ExtractedItem, product: dict) -> float | str:
    """How many containers the customer wants, or a question for them when it isn't exact."""
    by_weight = product["container"] == "by_weight"

    if _counts_containers(item, product):
        containers = item.amount
    else:
        kind, factor = _unit(item.unit_word)
        p_kind, p_factor = _unit(product["unit"])
        if kind != p_kind:
            what = product["unit"] if by_weight else containers_word(product, 2)
            return f"I'm not sure how much {product['name']} you want. Please write how many {what}."
        containers = item.amount * factor / (product["container_amount"] * p_factor)

    if by_weight:  # no package: any amount is fine
        return round(containers, 3)
    if abs(containers - round(containers)) < 1e-9 and round(containers) >= 1:
        return float(round(containers))

    return (
        f"{product['name']} comes in {containers_word(product, 2)} of {container_size(product)}, "
        f"so I left it out."
    )


# ---------- stock ----------

def _stock_problem(product: dict, quantity: float) -> str | None:
    """A message for the customer if there isn't enough stock for `quantity`, else None."""
    available = product["containers_in_stock"]
    if quantity <= available:
        return None
    if available <= 0:
        return f"Sorry, {product['name']} is out of stock."
    if product["container"] == "by_weight":
        have = f"{available:g} kg"
    else:
        have = f"{available:g} {containers_word(product, available)}"
    return f"We only have {have} of {product['name']} left, so I left it out."


# ---------- validation ----------

def validate_buy_request(extraction: Extraction, catalog: dict[int, dict], check_stock: bool = True) -> BuyRequest:
    """Turn the LLM's extraction into a checked order: real products, quantities in containers,
    and enough in stock (unless check_stock=False, for add_stock). Items that fail a check are left out and explained in `unclear`.
    The same product listed twice (e.g. 'add more water' -> the LLM repeats the water) becomes one
    item with the quantities added up; the stock is checked against that total."""
    totals: dict[int, float] = {}  # product id -> containers, in the order first listed
    notes, unknown = [], []
    for item in extraction.items:
        product = catalog.get(item.product_id)
        if product is None:  # made-up id
            unknown.append(item.product_name)
            continue
        quantity = _to_containers(item, product)
        if isinstance(quantity, str):
            notes.append(quantity)
        else:
            totals[product["id"]] = totals.get(product["id"], 0) + quantity

    items = []
    for product_id, quantity in totals.items():
        product = catalog[product_id]
        if check_stock and (problem := _stock_problem(product, quantity)):
            notes.append(problem)
        else:
            # The name comes from the catalog, not from the LLM
            by_weight = product["container"] == "by_weight"
            items.append(OrderItem(product_id=product_id, product_name=product["name"], quantity=quantity, by_weight=by_weight,
                                   container=None if by_weight else product["container"],
                                   container_size=None if by_weight else container_size(product)))

    if unknown:
        notes.append(f"I couldn't find these in our store: {', '.join(unknown)}.")
    unclear = " ".join(n for n in [extraction.unclear, *notes] if n) or None
    return BuyRequest(items=items, unclear=unclear)
