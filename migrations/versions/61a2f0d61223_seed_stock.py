"""seed stock

Revision ID: 61a2f0d61223
Revises: 4518a0b7e6a8
Create Date: 2026-12-10 18:40:09.331332

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '61a2f0d61223'
down_revision: Union[str, Sequence[str], None] = '4518a0b7e6a8'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


stock_table = sa.table(
    "stock",
    sa.column("name", sa.String),
    sa.column("category", sa.String),
    sa.column("price", sa.Numeric),
    sa.column("quantity", sa.Numeric),
    sa.column("unit", sa.String),
)

# Fabricated demo data (prices in NIS)
SEED_STOCK = [
    # name, category, price, quantity, unit
    ("Milk 3%", "Dairy", 6.90, 120, "liter"),
    ("Milk 1%", "Dairy", 6.90, 80, "liter"),
    ("Oat milk", "Dairy", 13.90, 25, "liter"),
    ("Cottage cheese 5%", "Dairy", 5.90, 60, "unit"),
    ("Yellow cheese", "Dairy", 49.90, 15, "kg"),
    ("Greek yogurt", "Dairy", 7.50, 40, "unit"),
    ("Eggs L (12)", "Dairy", 14.90, 50, "pack"),
    ("Butter", "Dairy", 9.90, 30, "unit"),
    ("White bread", "Bakery", 7.90, 40, "unit"),
    ("Whole wheat bread", "Bakery", 11.90, 25, "unit"),
    ("Gluten-free bread", "Bakery", 22.90, 8, "unit"),
    ("Pita (10)", "Bakery", 8.50, 35, "pack"),
    ("Croissant", "Bakery", 5.50, 0, "unit"),
    ("Bananas", "Produce", 7.90, 45, "kg"),
    ("Apples", "Produce", 9.90, 60, "kg"),
    ("Tomatoes", "Produce", 6.90, 70, "kg"),
    ("Cucumbers", "Produce", 5.90, 65, "kg"),
    ("Avocado", "Produce", 14.90, 20, "kg"),
    ("Potatoes", "Produce", 4.90, 100, "kg"),
    ("Onions", "Produce", 4.50, 80, "kg"),
    ("Chicken breast", "Meat", 39.90, 30, "kg"),
    ("Ground beef", "Meat", 54.90, 20, "kg"),
    ("Salmon fillet", "Fish", 89.90, 10, "kg"),
    ("Rice 1kg", "Pantry", 9.90, 70, "pack"),
    ("Pasta 500g", "Pantry", 5.90, 90, "pack"),
    ("Olive oil 1L", "Pantry", 39.90, 25, "unit"),
    ("Sugar 1kg", "Pantry", 4.90, 50, "pack"),
    ("Hummus", "Pantry", 8.90, 45, "unit"),
    ("Coffee 200g", "Drinks", 29.90, 30, "pack"),
    ("Orange juice 1L", "Drinks", 12.90, 35, "unit"),
    ("Mineral water 6-pack", "Drinks", 15.90, 60, "pack"),
    ("Cola 1.5L", "Drinks", 8.90, 0, "unit"),
]


def upgrade() -> None:
    """Fill the stock table with demo products."""
    op.bulk_insert(stock_table, [
        {"name": n, "category": c, "price": p, "quantity": q, "unit": u}
        for n, c, p, q, u in SEED_STOCK
    ])


def downgrade() -> None:
    """Remove the demo products."""
    op.execute(stock_table.delete().where(stock_table.c.name.in_([row[0] for row in SEED_STOCK])))
