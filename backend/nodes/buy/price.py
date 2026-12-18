"""The price of every product in the order, and the total (code, no AI).

Prices come from the catalog (price_per_container: NIS per container, or per kg for by_weight
products). Amounts are rounded to agorot (2 decimals) with Decimal, so 3 x 6.90 is 20.70 exactly.
"""
from decimal import ROUND_HALF_UP, Decimal

from nodes.buy.models import BuyRequest, OrderItem, PricedItem, PricedOrder
from nodes.shared.packaging import is_by_weight

_AGOROT = Decimal("0.01")


def _money(value: Decimal) -> Decimal:
    return value.quantize(_AGOROT, rounding=ROUND_HALF_UP)


def _priced_item(item: OrderItem, product: dict) -> PricedItem:
    """One line with its unit price and line total."""
    unit_price = Decimal(str(product["price_per_container"]))
    return PricedItem(
        **item.model_dump(),
        unit_price=float(_money(unit_price)),
        price_unit="kg" if is_by_weight(product) else product["container"],
        line_total=float(_money(Decimal(str(item.quantity)) * unit_price)),
    )


def price_order(order: BuyRequest, catalog: dict[int, dict]) -> PricedOrder:
    """The order with the price of every product (unit price, line total) and the total."""
    items = [_priced_item(item, catalog[item.product_id]) for item in order.items]
    total = sum((Decimal(str(i.line_total)) for i in items), Decimal(0))
    return PricedOrder(items=items, unclear=order.unclear, total=float(total))
