"""Check what the AI understood, with code (no AI here). Buying and adding stock use it.

- Every product id must exist in the catalog; the name is taken from the catalog.
- The amount is converted into containers with the real container sizes. From the word the
  user wrote after the number, code decides whether they counted containers ("2 milk",
  "2 cartons") or what's inside ("6 eggs", "500 g").
- When it doesn't come out exact (6 eggs, cartons of 12), the user gets a question instead of a guess.
- When buying, there must be enough in stock; if not, the item is left out and the customer is
  told how much is left.
"""
from nodes.buy.models import BuyRequest, ExtractedItem, Extraction, OrderItem
from nodes.shared.packaging import container_size, containers_word, is_by_weight, is_container_word

# word -> (kind, factor to the kind's base unit: g, ml, or a count)
_UNITS = {
    "g": ("mass", 1), "gr": ("mass", 1), "gram": ("mass", 1), "grams": ("mass", 1),
    "kg": ("mass", 1000), "kilo": ("mass", 1000), "kilos": ("mass", 1000),
    "kilogram": ("mass", 1000), "kilograms": ("mass", 1000),
    "ml": ("volume", 1), "l": ("volume", 1000), "liter": ("volume", 1000), "liters": ("volume", 1000),
    "litre": ("volume", 1000), "litres": ("volume", 1000),
    "dozen": ("count", 12), "dozens": ("count", 12),  # '1 dozen eggs' = 12 eggs
}


def _unit(word: str | None) -> tuple[str, float]:
    """Kind and factor of a unit word. Anything that isn't a mass/volume ('egg', 'pita') is a count."""
    return _UNITS.get((word or "").strip().lower(), ("count", 1))


def _counts_containers(item: ExtractedItem, product: dict) -> bool:
    """Did the user count containers ('2 milk', '2 cartons') or what's inside ('6 eggs', '500 g')?"""
    word = item.unit_word
    if word and _unit(word)[0] != "count":
        return False  # a weight / volume
    if word and is_container_word(word):
        return True
    if is_by_weight(product):
        return True  # '3 bananas' -> 3 kg (by_weight items are counted in kg)
    # Product word or no word: products sold as a pack of pieces (eggs, pita) are counted in pieces
    return not (product["unit"] == "unit" and product["container_amount"] > 1)


def _amount_in_containers(item: ExtractedItem, product: dict) -> float | str:
    """The amount converted to containers (may not be whole), or a question when the units don't fit."""
    if _counts_containers(item, product):
        return item.amount
    kind, factor = _unit(item.unit_word)
    p_kind, p_factor = _unit(product["unit"])
    if kind != p_kind:
        what = product["unit"] if is_by_weight(product) else containers_word(product, 2)
        return f"I'm not sure how much {product['name']} you want. Please write how many {what}."
    return item.amount * factor / (product["container_amount"] * p_factor)


def _to_containers(item: ExtractedItem, product: dict) -> float | str:
    """How many containers the user wants, or a question for them when it isn't exact."""
    containers = _amount_in_containers(item, product)
    if isinstance(containers, str):
        return containers
    if is_by_weight(product):  # no package: any amount is fine
        return round(containers, 3)
    if abs(containers - round(containers)) < 1e-9 and round(containers) >= 1:
        return float(round(containers))
    return f"{product['name']} comes in {containers_word(product, 2)} of {container_size(product)}, so I left it out."


def _stock_problem(product: dict, quantity: float) -> str | None:
    """A message for the customer if there isn't enough stock for `quantity`, else None."""
    available = product["containers_in_stock"]
    if quantity <= available:
        return None
    if available <= 0:
        return f"Sorry, {product['name']} is out of stock."
    have = f"{available:g} kg" if is_by_weight(product) else f"{available:g} {containers_word(product, available)}"
    return f"We only have {have} of {product['name']} left, so I left it out."


def _order_item(product: dict, quantity: float) -> OrderItem:
    """One checked line; the name and packaging come from the catalog, not from the AI."""
    by_weight = is_by_weight(product)
    return OrderItem(product_id=product["id"], product_name=product["name"], quantity=quantity, by_weight=by_weight,
                     container=None if by_weight else product["container"],
                     container_size=None if by_weight else container_size(product))


def _total_containers(extraction: Extraction, catalog: dict[int, dict]) -> tuple[dict[int, float], list[str]]:
    """(product id -> containers, notes for the user). The same product listed twice ('add more
    water' -> the AI repeats the water) is added up into one total."""
    totals: dict[int, float] = {}  # in the order first listed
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
    if unknown:
        notes.append(f"I couldn't find these in our store: {', '.join(unknown)}.")
    return totals, notes


def validate_buy_request(extraction: Extraction, catalog: dict[int, dict], check_stock: bool = True) -> BuyRequest:
    """The AI's extraction as a checked order: real products, quantities in containers, and enough in
    stock (check_stock=False for add_stock). Items that fail a check are left out and explained in `unclear`."""
    totals, notes = _total_containers(extraction, catalog)
    items = []
    for product_id, quantity in totals.items():
        product = catalog[product_id]
        if check_stock and (problem := _stock_problem(product, quantity)):
            notes.append(problem)
        else:
            items.append(_order_item(product, quantity))
    unclear = " ".join(n for n in [extraction.unclear, *notes] if n) or None
    return BuyRequest(items=items, unclear=unclear)
