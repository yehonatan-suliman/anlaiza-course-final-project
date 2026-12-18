"""How a product is packed, in words. Shared by buying, adding stock and adding products.

A product (or a product card) has: container ('carton', 'bag', ... or 'by_weight'),
container_amount (how much one holds) and unit ('liter', 'kg', 'g' or 'unit' = pieces).
"""

# Words that name a container, never a product ('2 cartons', 'a package')
CONTAINER_WORDS = {
    "carton", "bag", "pack", "package", "packet", "bottle", "tub", "cup", "jar", "loaf", "loaves",
    "box", "can", "piece", "bundle",
}
# Containers that hold one thing: 'a bottle of 18 pieces' is a mistake ('a pack of 18 bottles'?)
SINGLE_CONTAINERS = {"bottle", "can", "jar", "cup", "tub", "loaf", "piece"}


def is_by_weight(product: dict) -> bool:
    """Sold loose by the kilo (no container)."""
    return product["container"] == "by_weight"


def is_container_word(word: str) -> bool:
    """'carton', 'cartons', 'boxes' -> True; 'eggs', 'kg' -> False."""
    w = word.strip().lower()
    return any(form in CONTAINER_WORDS for form in (w, w.rstrip("s"), w.removesuffix("es")))


def container_size(product: dict) -> str:
    """How much one container holds: '12', '1 liter', '500 g'."""
    amount = f"{product['container_amount']:g}"
    return amount if product["unit"] == "unit" else f"{amount} {product['unit']}"


def containers_word(product: dict, n: float) -> str:
    """'carton' / 'cartons', 'loaf' / 'loaves'."""
    word = product["container"]
    if n == 1:
        return word
    return "loaves" if word == "loaf" else f"{word}s"


def packaging_text(product: dict) -> str:
    """'carton of 1 liter', 'bag of 40'; 'sold by weight' for loose products."""
    if is_by_weight(product):
        return "sold by weight"
    return f"{product['container']} of {container_size(product)}"


def described(product: dict) -> str:
    """The product for an AI step: 'Eggs L (12), sold as carton of 12' / 'Bananas, sold by weight (kg)'."""
    if is_by_weight(product):
        return f"{product['name']}, sold by weight (kg)"
    return f"{product['name']}, sold as {packaging_text(product)}"
