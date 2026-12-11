"""Buy requests, last step: the order is final (no problems, or the customer said yes).

For now it only returns the order.
TODO: create the order and reduce stock (needs a write tool on the MCP server); check stock
again at that moment, because it may have changed since validation.
"""
from nodes.buy_request_validation import BuyRequest


def confirm_buy(order: BuyRequest) -> BuyRequest:
    """Place the order. For now: return it unchanged."""
    return order
