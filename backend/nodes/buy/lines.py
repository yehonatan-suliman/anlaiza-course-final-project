"""An order as text for the user: one line per item, with the container size and, once priced, the prices.
Buying and adding stock show their items the same way."""
from nodes.buy.models import BuyRequest, OrderItem, PricedOrder


def item_line(item: OrderItem) -> str:
    """'40 x Maku (bag of 40)' / '30 kg Bananas'."""
    if item.by_weight:
        return f"{item.quantity:g} kg {item.product_name}"
    size = f" ({item.container} of {item.container_size})" if item.container_size else ""
    return f"{item.quantity:g} x {item.product_name}{size}"


def item_lines(order: BuyRequest) -> str:
    """'- 40 x Maku (bag of 40)' lines (add stock)."""
    return "\n".join(f"- {item_line(item)}" for item in order.items)


def priced_lines(order: PricedOrder) -> str:
    """'- 1 x Maku (bag of 40): 17.00 NIS / bag = 17.00 NIS' lines and the total (buy)."""
    lines = [f"- {item_line(item)}: {item.unit_price:.2f} NIS / {item.price_unit} = {item.line_total:.2f} NIS"
             for item in order.items]
    return "\n".join([*lines, f"Total: {order.total:.2f} NIS"])
