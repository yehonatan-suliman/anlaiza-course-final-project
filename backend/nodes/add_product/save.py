"""add_product, last step (code): save the confirmed card in the database and the vector search."""
import asyncio
from decimal import Decimal

from database.models import Inventory, Product
from database.sql_db import SessionLocal
from database.vector_db import db
from sqlalchemy import func, select


def _insert(card: dict) -> dict[int, dict]:
    """Insert the product and its inventory row in one transaction; return the catalog for the vector search.
    Raises ValueError when a product with the same name was added meanwhile."""
    with SessionLocal() as session, session.begin():
        if session.scalar(select(Product.id).where(func.lower(Product.name) == card["name"].lower())):
            raise ValueError(f"{card['name']} is already in the store.")
        product = Product(
            name=card["name"], category=card["category"], price=Decimal(str(card["price"])),
            container=card["container"], container_amount=Decimal(str(card["container_amount"])),
            unit=card["unit"],
        )
        session.add(product)
        session.flush()  # gives product.id
        session.add(Inventory(product_id=product.id, quantity=Decimal(str(card["starting_stock"]))))
        rows = session.scalars(select(Product)).unique().all()
        return {p.id: {"id": p.id, "name": p.name, "category": p.category} for p in rows}


async def save_new_product(card: dict) -> None:
    """Save the product; it is findable by buying / adding stock right away."""
    catalog = await asyncio.to_thread(_insert, card)
    await asyncio.to_thread(db.sync_products, catalog)
