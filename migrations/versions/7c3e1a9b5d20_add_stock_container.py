"""add stock container

Each product is now counted in containers: quantity = how many containers,
container = what it comes in (carton, bag, by_weight...), container_amount + unit = how much
one container holds (e.g. 1 liter). price is per container.

Revision ID: 7c3e1a9b5d20
Revises: 61a2f0d61223
Create Date: 2026-12-10 19:45:00

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = '7c3e1a9b5d20'
down_revision: Union[str, Sequence[str], None] = '61a2f0d61223'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


stock_table = sa.table(
    "stock",
    sa.column("name", sa.String),
    sa.column("unit", sa.String),
    sa.column("container", sa.String),
    sa.column("container_amount", sa.Numeric),
)

# name: (container, container_amount, unit). by_weight items have no package: 1 kg per "container".
CONTAINERS = {
    "Milk 3%": ("carton", 1, "liter"),
    "Milk 1%": ("carton", 1, "liter"),
    "Oat milk": ("carton", 1, "liter"),
    "Cottage cheese 5%": ("cup", 250, "g"),
    "Yellow cheese": ("by_weight", 1, "kg"),
    "Greek yogurt": ("cup", 200, "g"),
    "Eggs L (12)": ("carton", 12, "unit"),
    "Butter": ("pack", 200, "g"),
    "White bread": ("loaf", 750, "g"),
    "Whole wheat bread": ("loaf", 750, "g"),
    "Gluten-free bread": ("loaf", 500, "g"),
    "Pita (10)": ("bag", 10, "unit"),
    "Croissant": ("piece", 1, "unit"),
    "Bananas": ("by_weight", 1, "kg"),
    "Apples": ("by_weight", 1, "kg"),
    "Tomatoes": ("by_weight", 1, "kg"),
    "Cucumbers": ("by_weight", 1, "kg"),
    "Avocado": ("by_weight", 1, "kg"),
    "Potatoes": ("by_weight", 1, "kg"),
    "Onions": ("by_weight", 1, "kg"),
    "Chicken breast": ("by_weight", 1, "kg"),
    "Ground beef": ("by_weight", 1, "kg"),
    "Salmon fillet": ("by_weight", 1, "kg"),
    "Rice 1kg": ("bag", 1, "kg"),
    "Pasta 500g": ("bag", 500, "g"),
    "Olive oil 1L": ("bottle", 1, "liter"),
    "Sugar 1kg": ("bag", 1, "kg"),
    "Hummus": ("tub", 400, "g"),
    "Coffee 200g": ("jar", 200, "g"),
    "Orange juice 1L": ("bottle", 1, "liter"),
    "Mineral water 6-pack": ("pack", 9, "liter"),
    "Cola 1.5L": ("bottle", 1.5, "liter"),
}

# The old unit values, for downgrade
OLD_UNITS = {
    "Cottage cheese 5%": "unit", "Greek yogurt": "unit", "Eggs L (12)": "pack", "Butter": "unit",
    "White bread": "unit", "Whole wheat bread": "unit", "Gluten-free bread": "unit",
    "Pita (10)": "pack", "Croissant": "unit", "Rice 1kg": "pack", "Pasta 500g": "pack",
    "Olive oil 1L": "unit", "Sugar 1kg": "pack", "Hummus": "unit", "Coffee 200g": "pack",
    "Orange juice 1L": "unit", "Mineral water 6-pack": "pack", "Cola 1.5L": "unit",
}


def upgrade() -> None:
    with op.batch_alter_table("stock") as batch:
        batch.add_column(sa.Column("container", sa.String(20), nullable=False, server_default="unit"))
        batch.add_column(sa.Column("container_amount", sa.Numeric(10, 3), nullable=False, server_default="1"))

    for name, (container, amount, unit) in CONTAINERS.items():
        op.execute(
            stock_table.update()
            .where(stock_table.c.name == name)
            .values(container=container, container_amount=amount, unit=unit)
        )

    with op.batch_alter_table("stock") as batch:
        batch.alter_column("container", server_default=None)
        batch.alter_column("container_amount", server_default=None)
        batch.create_check_constraint("ck_stock_container_amount_positive", "container_amount > 0")


def downgrade() -> None:
    for name, unit in OLD_UNITS.items():
        op.execute(stock_table.update().where(stock_table.c.name == name).values(unit=unit))

    with op.batch_alter_table("stock") as batch:
        batch.drop_constraint("ck_stock_container_amount_positive", type_="check")
        batch.drop_column("container_amount")
        batch.drop_column("container")
