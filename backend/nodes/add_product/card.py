"""add_product, what the admin sees: the product card (like an order's cart) and the final summary."""
from nodes.shared.packaging import is_by_weight, packaging_text

GUESS_MARK = " (my guess)"


def _sold_as(card: dict) -> str:
    """'carton of 1 liter'; 'sold by weight (price per kg)' for loose products."""
    return packaging_text(card) + (" (price per kg)" if is_by_weight(card) else "")


def _card_lines(card: dict) -> list[str]:
    """The product's fields, '(my guess)' after the ones the AI guessed, 'missing' for the empty ones."""
    guessed = set(card.get("guessed", []))
    price = f"{card['price']:.2f} NIS" if card["price"] is not None else "missing"
    stock = f"{card['starting_stock']:g}" if card["starting_stock"] is not None else "missing"
    return [
        f"New product: {card['name']}",
        f"- Category: {card['category']}" + (GUESS_MARK if "category" in guessed else ""),
        f"- Sold as: {_sold_as(card)}" + (GUESS_MARK if "packaging" in guessed else ""),
        f"- Price: {price}",
        f"- Starting stock: {stock}",
    ]


def _choices(complete: bool) -> str:
    """What the admin can do: the buttons only once nothing is missing or wrong."""
    return ("What would you like to do?\n"
            "- Change or add something (write it, e.g. 'price 4.90', 'we have 20', 'category snacks')\n"
            + ("- Confirm or Cancel (buttons)" if complete else "- Cancel (write 'cancel')"))


def product_card(card: dict, problems: list[str], note: str = "") -> str:
    """The product as the admin sees it while adding it, with what is missing / wrong and a note."""
    parts = ["\n".join(_card_lines(card))]
    if problems:
        parts.append("\n".join(problems))
    if note:
        parts.append(note)
    parts.append(_choices(complete=not problems))
    return "\n\n".join(parts)


def product_summary(card: dict) -> str:
    """'Almond milk (Dairy): carton of 1 liter, 14.90 NIS per carton. Starting stock: 20.'"""
    per = "kg" if is_by_weight(card) else card["container"]
    return (f"{card['name']} ({card['category']}): {_sold_as(card)}, {card['price']:.2f} NIS per {per}. "
            f"Starting stock: {card['starting_stock']:g}.")
