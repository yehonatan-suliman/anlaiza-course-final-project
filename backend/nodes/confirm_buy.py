"""Buy requests, last steps: the payment button, then the (simulated) purchase.

payment_node (graph node, after the customer confirmed the order in chat): pauses the graph
  with interrupt({"question": ..., "buttons": [...]}). The Discord bot (discord_bot.py) shows the
  question with Pay / Cancel buttons; a click resumes the graph with {"button": "pay"|"cancel"}.
confirm_buy: the order is final (the customer clicked Pay). Simulates the transaction.
TODO: create the order and reduce stock (needs a write tool on the MCP server); check stock
again at that moment, because it may have changed since validation.
"""
from langgraph.types import Command, interrupt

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


def confirm_buy(order: BuyRequest) -> BuyRequest:
    """Place the order. For now: simulated, return it unchanged."""
    return order
