"""add_product, code checks: the AI's reading -> the product card + ALL its problems at once.
The card may be incomplete (price / stock missing): the problems say what to fix."""
from nodes.add_product.lookup import closest_products, name_key, same_name_in_db
from nodes.add_product.models import NewProduct
from nodes.add_product.written import apply_admin_words, drop_unwritten, guessed_fields, in_foreign_currency
from nodes.shared.packaging import CONTAINER_WORDS, SINGLE_CONTAINERS

SIMILAR_DISTANCE = 0.25  # vector distance below which an existing product counts as "very similar"
NO_NAME = "What is the name of the product you want to add?"


def _clean_name(new: NewProduct) -> str | None:
    """The product name, or None when there isn't a real one. 'package' is how it is sold, not its
    name; 'cookies' -> 'Cookies' (the rest as written: 'Cola Zero 1.5L')."""
    if not new.name or name_key(new.name).rstrip("s") in CONTAINER_WORDS | {"byweight", name_key(new.container or "")}:
        return None
    name = new.name.strip()
    return name[0].upper() + name[1:]


def _price_problems(new: NewProduct) -> list[str]:
    """Missing, not in NIS (the price is then removed), or not more than 0."""
    if new.price is not None and in_foreign_currency(new.price, new.admin_text):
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
    if (new.container or "").lower() in SINGLE_CONTAINERS and new.unit == "unit" and (new.container_amount or 0) > 1:
        n = f"{new.container_amount:g}"
        problems.append(f"A {new.container} of {n} pieces? Did you mean a pack of {n} {new.container}s "
                        f"(write 'pack of {n}'), or a {new.container} of 1.5 liter?")
    if (new.container_amount or 0) <= 0:
        problems.append("How much does one hold? (e.g. 1 liter, 500 g, 12 pieces)")
    return problems


def _with_size(name: str, new: NewProduct) -> str:
    """'Cola' + 1.5 liter -> 'Cola 1.5l': the name as it may be stored with its size."""
    short_unit = {"liter": "l", "kg": "kg", "g": "g", "unit": ""}[new.unit]
    return f"{name} {new.container_amount:g}{short_unit}"


def _duplicate_check(name: str, new: NewProduct) -> tuple[list[str], str]:
    """(problems, note): a product with the same name, also with the size in one name and not the
    other ('Cola' + 1.5 liter = 'Cola 1.5L'), is a problem; a very similar one is a note."""
    if not new.unit or (new.container_amount or 0) <= 0:
        return [], ""  # no size yet: checked again once the card has one
    names = {name, _with_size(name, new)}
    closest = closest_products(list(names))
    keys = {name_key(n) for n in names}
    duplicate = next((p["name"] for p, _ in closest if name_key(p["name"]) in keys), None) or same_name_in_db(names)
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
    """(the card, its problems, a note). The card is None only when there is no name at all."""
    if new.container == "by_weight":  # sold by the kilo: always 1 kg per "container"
        new.container_amount, new.unit = 1, "kg"
    name = _clean_name(new)
    if not name:
        return None, [NO_NAME], ""
    apply_admin_words(new)
    drop_unwritten(new)  # before the price / stock checks: a value the admin never wrote counts as missing
    guessed = guessed_fields(new)
    duplicate_problems, note = _duplicate_check(name, new)
    problems = [*_price_problems(new), *_stock_problems(new), *_packaging_problems(new), *duplicate_problems]
    return _to_card(name, new, guessed), problems, note
