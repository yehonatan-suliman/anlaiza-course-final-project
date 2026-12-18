"""What the admin actually wrote, checked by code against the AI's reading:
- the admin's own words win over the AI ('none in stock', 'a 200 g pack', '18 pieces');
- a price or stock the admin never wrote is removed (never guessed: the card asks for it);
- a category or packaging the admin never wrote is a guess (the card marks it '(my guess)').
- a change that doesn't mention packaging keeps the card's packaging (mentions_packaging).
"""
import re

from nodes.add_product.models import NewProduct
from nodes.shared.packaging import is_container_word

NUMBER = r"\d+(?:\.\d+)?"
_CURRENCY = r"(?:\$|usd\b|dollars?\b|€|eur\b|euros?\b)"
_NO_STOCK = r"\b(?:none|zero|nothing|empty|no stock|out of stock)\b"
# A size written by the admin: word -> (unit, factor). Longest words first, so 'kg' isn't read as 'g'
_SIZE_UNITS = {"kilograms": ("kg", 1), "kilogram": ("kg", 1), "kilo": ("kg", 1), "kg": ("kg", 1),
               "grams": ("g", 1), "gram": ("g", 1), "gr": ("g", 1), "g": ("g", 1),
               "liters": ("liter", 1), "liter": ("liter", 1), "litres": ("liter", 1), "litre": ("liter", 1),
               "ml": ("liter", 0.001), "l": ("liter", 1)}
# Other words about how a product is sold
_PACKAGING_WORDS = r"\b(?:pieces?|pcs|units?|weight|weighed|kilos?|loose|size)\b"


def was_written(number: float, text: str) -> bool:
    """Did the admin write this number? ('1.5' in '1.5L', '12' in 'carton of 12')"""
    return any(float(n) == number for n in re.findall(NUMBER, text))


def mentions_packaging(text: str) -> bool:
    """Does the message say how the product is sold? A container ('make it a bottle'), a size
    ('500 g', '1.5L'), pieces or by weight. 'we have 12' / 'price 6.5' don't."""
    text = text.lower()
    return (any(is_container_word(word) for word in re.findall(r"[a-z]+", text))
            or bool(re.search(rf"{NUMBER}\s*(?:{'|'.join(_SIZE_UNITS)})\b", text))
            or bool(re.search(_PACKAGING_WORDS, text)))


def in_foreign_currency(price: float, text: str) -> bool:
    """Was THIS price written with $ / dollar / € / euro next to it? ('4$', '$4', '4 dollars')
    Only this number counts: an earlier '4$' doesn't block a later '4.90'."""
    for match in re.finditer(rf"(\$|€)?\s*({NUMBER})\s*({_CURRENCY})?", text, re.I):
        if float(match.group(2)) == price and (match.group(1) or match.group(3)):
            return True
    return False


# ---------- the admin's words win ----------

def _no_stock(new: NewProduct, last: str) -> None:
    """'none in stock' -> 0: the AI often leaves 0 empty."""
    if new.starting_stock is None and re.search(_NO_STOCK, last):
        new.starting_stock = 0


def _written_size(new: NewProduct, last: str) -> None:
    """The admin wrote ONE size ('a 200 g pack'): it wins over the AI's."""
    sizes = re.findall(rf"({NUMBER})\s*({'|'.join(_SIZE_UNITS)})\b", last)
    if len(sizes) == 1 and new.container != "by_weight":
        number, word = sizes[0]
        unit, factor = _SIZE_UNITS[word]
        new.container_amount, new.unit = float(number) * factor, unit


def _counted_pieces(new: NewProduct, last: str) -> None:
    """'18 pieces' counts pieces, whatever unit the AI picked."""
    pieces = re.search(rf"({NUMBER})\s*(?:pieces?|pcs|units?)\b", last)
    if pieces and new.container_amount == float(pieces.group(1)):
        new.unit = "unit"


def apply_admin_words(new: NewProduct) -> None:
    """Fix the AI's reading with what the admin's latest message says exactly."""
    last = new.admin_text.lower().splitlines()[-1] if new.admin_text else ""
    for fix in (_no_stock, _written_size, _counted_pieces):
        fix(new, last)


# ---------- never guessed / guessed ----------

def drop_unwritten(new: NewProduct) -> None:
    """A price or starting stock the admin never wrote is removed: those are never guessed."""
    text = new.admin_text.lower()
    if new.price is not None and not was_written(new.price, text):
        new.price = None
    stock = new.starting_stock
    if stock is not None and not (was_written(stock, text) or (stock == 0 and re.search(_NO_STOCK, text))):
        new.starting_stock = None


def guessed_fields(new: NewProduct) -> list[str]:
    """'category' / 'packaging' when the admin didn't write them (the AI guessed)."""
    text = new.admin_text.lower()
    guessed = []
    if new.category and new.category.lower() not in text:
        guessed.append("category")
    if new.container == "by_weight":
        written = re.search(r"kilo|kg|weight", text)
    else:
        written = (new.container or "").rstrip("s") in text and was_written(new.container_amount or 0, text)
    if not written:
        guessed.append("packaging")
    return guessed
