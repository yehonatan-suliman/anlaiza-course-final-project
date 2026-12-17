"""Buy requests, step 3: the price of every product in the order, and the total (code, no LLM).

Prices come from the catalog (price_per_container: NIS per container, or per kg for by_weight
products). Amounts are rounded to agorot (2 decimals) with Decimal, so 3 x 6.90 is 20.70 exactly.
"""
from decimal import ROUND_HALF_UP, Decimal

from pydantic import Field

from nodes.buy_request_validation import BuyRequest, OrderItem, container_size

_AGOROT = Decimal("0.01")


class PricedItem(OrderItem):
    unit_price: float  # NIS per container (per kg for by_weight products)
    price_unit: str    # what unit_price is per: 'carton', 'bag', 'kg', ...
    line_total: float  # quantity * unit_price, NIS
    container_size: str | None = None  # how much one container holds: '40', '1 liter', '500 g' (None by weight)


class PricedOrder(BuyRequest):
    items: list[PricedItem] = Field(default_factory=list)
    total: float = 0.0  # sum of line_total, NIS


def _money(value: Decimal) -> Decimal:
    return value.quantize(_AGOROT, rounding=ROUND_HALF_UP)


def price_order(order: BuyRequest, catalog: dict[int, dict]) -> PricedOrder:
    """The order with the price of every product (unit price, line total) and the total."""
    items: list[PricedItem] = []
    total = Decimal(0)
    for item in order.items:
        product = catalog[item.product_id]
        unit_price = Decimal(str(product["price_per_container"]))
        line_total = _money(Decimal(str(item.quantity)) * unit_price)
        total += line_total
        items.append(PricedItem(
            **item.model_dump(),
            unit_price=float(_money(unit_price)),
            price_unit="kg" if product["container"] == "by_weight" else product["container"],
            line_total=float(line_total),
            container_size=None if product["container"] == "by_weight" else container_size(product),
        ))
    return PricedOrder(items=items, unclear=order.unclear, total=float(total))
