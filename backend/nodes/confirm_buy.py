"""Buy requests, last steps: the payment button, then the (simulated) purchase.

payment_node (graph node, after the customer confirmed the order in chat): pauses the graph
  with interrupt({"question": ..., "buttons": [...]}). The Discord bot (discord_bot.py) shows the
  question with Pay / Cancel buttons; a click resumes the graph with {"button": "pay"|"cancel"}.
confirm_buy: the order is final (the customer clicked Pay): removes the items from the stock.
TODO: save the order itself (an orders table).
"""
from decimal import Decimal

from langgraph.types import Command, interrupt
from sqlalchemy import update

from database.models import Inventory
from database.sql_db import SessionLocal
from nodes.buy_request_validation import BuyRequest
from nodes.order_price import PricedOrder

BUTTONS = ["pay", "cancel"]


def payment_node(state: dict) -> Command:
    """Second confirmation: pause until the customer clicks Pay or Cancel.

    On resume LangGraph runs this node again from the start, so no side effects here.
    A typed message instead of a click shows the buttons again.
    """
    order = PricedOrder.model_validate(state["order"])
    question = f"Total to pay: {order.total:.2f} NIS. Click Pay to complete the purchase."
    answer = interrupt({"question": question, "buttons": BUTTONS})

    button = answer.get("button") if isinstance(answer, dict) else None
    if button == "pay":
        return Command(goto="confirm_buy")
    if button == "cancel":
        return Command(goto="cancel_order")
    return Command(goto="payment")  # not a click: ask again


class OutOfStockError(Exception):
    """Stock ran out between validation and payment; the message is for the customer."""


def confirm_buy(order: BuyRequest) -> BuyRequest:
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
