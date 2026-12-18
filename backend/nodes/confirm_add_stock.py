"""add_stock, last steps: the staff member confirms with a button, then the stock is increased.

The opposite of confirm_buy.py: the same structured + validated items, but added to the stock.

stock_confirm_node (graph node): pauses with interrupt({"question": ..., "buttons": [...]}); the Discord
  bot shows Confirm / Cancel buttons, and a click resumes the graph with {"button": ...}.
confirm_add_stock: adds every item to the inventory table, all in one transaction.
"""
from decimal import Decimal

from langgraph.types import Command, interrupt
from sqlalchemy import update

from database.models import Inventory
from database.sql_db import SessionLocal
from nodes.buy_request_validation import BuyRequest

BUTTONS = ["confirm", "cancel"]


def stock_lines(order: BuyRequest) -> str:
    """'- 40 x Maku (bag of 40)' / '- 30 kg Bananas': what each line adds, with the container size."""
    lines = []
    for item in order.items:
        if item.container_size:
            lines.append(f"- {item.quantity:g} x {item.product_name} ({item.container} of {item.container_size})")
        elif item.by_weight:
            lines.append(f"- {item.quantity:g} kg {item.product_name}")
        else:
            lines.append(f"- {item.quantity:g} x {item.product_name}")
    return "\n".join(lines)


def stock_confirm_node(state: dict) -> Command:
    """Pause until the staff member clicks Confirm or Cancel. No side effects (re-run on resume)."""
    order = BuyRequest.model_validate(state["order"])
    question = f"Add to the stock:\n{stock_lines(order)}"
    if order.unclear:
        question += f"\n\n{order.unclear}"
    answer = interrupt({"question": question, "buttons": BUTTONS})

    button = answer.get("button") if isinstance(answer, dict) else None
    if button == "confirm":
        return Command(goto="add_stock_done")
    if button == "cancel":
        return Command(goto="cancel_order")
    return Command(goto="stock_confirm")  # not a click: ask again


def confirm_add_stock(order: BuyRequest) -> BuyRequest:
    """Add every item to the inventory table, all or nothing (one transaction)."""
    with SessionLocal() as session, session.begin():
        for item in order.items:
            q = Decimal(str(item.quantity))
            updated = session.execute(
                update(Inventory)
                .where(Inventory.product_id == item.product_id)
                .values(quantity=Inventory.quantity + q)
            ).rowcount
            if not updated:  # first delivery of this product: create its inventory row
                session.add(Inventory(product_id=item.product_id, quantity=q))
    return order
