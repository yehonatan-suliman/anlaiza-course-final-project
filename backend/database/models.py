"""SQL table models. Every model here inherits from Base so Alembic can detect it.

After adding or changing a model, create a migration from the project root:
    alembic revision --autogenerate -m "describe the change"
"""
from decimal import Decimal

from sqlalchemy import CheckConstraint, Numeric, String
from sqlalchemy.orm import Mapped, mapped_column

from database.sql_db import Base


class Staff(Base):
    __tablename__ = "staff"

    user_id: Mapped[str] = mapped_column(String(32), primary_key=True)  # Discord user id
    role: Mapped[str] = mapped_column(String(20), default="staff")


class Stock(Base):
    __tablename__ = "stock"
    __table_args__ = (
        CheckConstraint("quantity >= 0", name="ck_stock_quantity_non_negative"),
        CheckConstraint("container_amount > 0", name="ck_stock_container_amount_positive"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100), unique=True)
    category: Mapped[str] = mapped_column(String(50))
    price: Mapped[Decimal] = mapped_column(Numeric(10, 2))  # price per container
    quantity: Mapped[Decimal] = mapped_column(Numeric(10, 2), default=0)  # number of containers
    container: Mapped[str] = mapped_column(String(20))  # e.g. carton, bottle, bag, by_weight (no package, counted in kg)
    container_amount: Mapped[Decimal] = mapped_column(Numeric(10, 3))  # how much one container holds
    unit: Mapped[str] = mapped_column(String(20))  # unit of container_amount: liter, kg, g, unit
