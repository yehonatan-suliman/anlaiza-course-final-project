"""Buy, last steps: the Pay button, then the (simulated) purchase.
TODO: save the order itself (an orders table)."""
from decimal import Decimal

from database.models import Inventory
from database.sql_db import SessionLocal
from langgraph.types import Command
from nodes.buy.models import BuyRequest, PricedOrder
from nodes.shared.buttons import ask_with_buttons
from sqlalchemy import update


def payment_node(state: dict) -> Command:
    """Second confirmation, after the customer confirmed the order in chat: Pay / Cancel buttons."""
    order = PricedOrder.model_validate(state["order"])
    question = f"Total to pay: {order.total:.2f} NIS. Click Pay to complete the purchase."
    return ask_with_buttons(question, {"pay": "confirm_buy", "cancel": "cancel"}, node="payment")


class OutOfStockError(Exception):
    """Stock ran out between validation and payment; the message is for the customer."""


def take_from_stock(order: BuyRequest) -> BuyRequest:
    """Place the order: take every item out of the inventory table, all or nothing.

    One transaction; each row is reduced only if it still has enough (WHERE quantity >= q),
    so two customers can't buy the same last item. If any item is short, nothing is taken
    and OutOfStockError says which. Written in code, not through the read-only MCP server.
    """
    short = []
    with SessionLocal() as session, session.begin():  # commits at the end, rolls back on error
        for item in order.items:
            q = Decimal(str(item.quantity))
            taken = session.execute(
                update(Inventory)
                .where(Inventory.product_id == item.product_id, Inventory.quantity >= q)
                .values(quantity=Inventory.quantity - q)
            ).rowcount
            if not taken:
                short.append(item.product_name)
        if short:  # raising inside session.begin() rolls back everything taken above
            raise OutOfStockError(
                f"Sorry, there isn't enough {', '.join(short)} in stock any more. "
                "Your order was not placed; please order again."
            )
    return order
