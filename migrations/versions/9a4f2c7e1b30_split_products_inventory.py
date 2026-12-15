"""split stock into products and inventory

products  = what the store sells (name, category, price, container, container_amount, unit).
inventory = how much of each product is in stock (product_id -> quantity).
Existing rows of the stock table are copied, keeping their ids.

Revision ID: 9a4f2c7e1b30
Revises: 7c3e1a9b5d20
Create Date: 2026-12-15 12:00:00

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = '9a4f2c7e1b30'
down_revision: Union[str, Sequence[str], None] = '7c3e1a9b5d20'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "products",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("name", sa.String(100), nullable=False),
        sa.Column("category", sa.String(50), nullable=False),
        sa.Column("price", sa.Numeric(10, 2), nullable=False),
        sa.Column("container", sa.String(20), nullable=False),
        sa.Column("container_amount", sa.Numeric(10, 3), nullable=False),
        sa.Column("unit", sa.String(20), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("name"),
        sa.CheckConstraint("container_amount > 0", name="ck_products_container_amount_positive"),
    )
    op.create_table(
        "inventory",
        sa.Column("product_id", sa.Integer(), nullable=False),
        sa.Column("quantity", sa.Numeric(10, 2), nullable=False),
        sa.PrimaryKeyConstraint("product_id"),
        sa.ForeignKeyConstraint(["product_id"], ["products.id"], ondelete="CASCADE"),
        sa.CheckConstraint("quantity >= 0", name="ck_inventory_quantity_non_negative"),
    )

    op.execute(
        "INSERT INTO products (id, name, category, price, container, container_amount, unit) "
        "SELECT id, name, category, price, container, container_amount, unit FROM stock"
    )
    op.execute("INSERT INTO inventory (product_id, quantity) SELECT id, quantity FROM stock")
    op.drop_table("stock")

    # PostgreSQL: move the id sequence past the copied ids
    if op.get_bind().dialect.name == "postgresql":
        op.execute("SELECT setval(pg_get_serial_sequence('products', 'id'), "
                   "COALESCE((SELECT MAX(id) FROM products), 1))")


def downgrade() -> None:
    op.create_table(
        "stock",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("name", sa.String(100), nullable=False),
        sa.Column("category", sa.String(50), nullable=False),
        sa.Column("price", sa.Numeric(10, 2), nullable=False),
        sa.Column("quantity", sa.Numeric(10, 2), nullable=False),
        sa.Column("unit", sa.String(20), nullable=False),
        sa.Column("container", sa.String(20), nullable=False),
        sa.Column("container_amount", sa.Numeric(10, 3), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("name"),
        sa.CheckConstraint("quantity >= 0", name="ck_stock_quantity_non_negative"),
        sa.CheckConstraint("container_amount > 0", name="ck_stock_container_amount_positive"),
    )
    op.execute(
        "INSERT INTO stock (id, name, category, price, quantity, unit, container, container_amount) "
        "SELECT p.id, p.name, p.category, p.price, COALESCE(i.quantity, 0), p.unit, p.container, "
        "p.container_amount FROM products p LEFT JOIN inventory i ON i.product_id = p.id"
    )
    op.drop_table("inventory")
    op.drop_table("products")
