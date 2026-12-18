"""add_stock, last step: add the confirmed items to the stock (the opposite of buy's take_from_stock)."""
from decimal import Decimal

from database.models import Inventory
from database.sql_db import SessionLocal
from nodes.buy.models import BuyRequest
from sqlalchemy import update


def add_to_stock(order: BuyRequest) -> BuyRequest:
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
