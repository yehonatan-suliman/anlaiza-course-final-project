"""SQL table models. Every model here inherits from Base so Alembic can detect it.

After adding or changing a model, create a migration from the project root:
    alembic revision --autogenerate -m "describe the change"
"""
from decimal import Decimal

from sqlalchemy import CheckConstraint, ForeignKey, Numeric, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database.sql_db import Base


class Staff(Base):
    __tablename__ = "staff"

    user_id: Mapped[str] = mapped_column(String(32), primary_key=True)  # Discord user id
    role: Mapped[str] = mapped_column(String(20), default="staff")


class Product(Base):
    """What the store sells (the catalog). How much is on the shelf is in Inventory."""
    __tablename__ = "products"
    __table_args__ = (
        CheckConstraint("container_amount > 0", name="ck_products_container_amount_positive"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100), unique=True)
    category: Mapped[str] = mapped_column(String(50))
    price: Mapped[Decimal] = mapped_column(Numeric(10, 2))  # price per container
    container: Mapped[str] = mapped_column(String(20))  # e.g. carton, bottle, bag, by_weight (no package, counted in kg)
    container_amount: Mapped[Decimal] = mapped_column(Numeric(10, 3))  # how much one container holds
    unit: Mapped[str] = mapped_column(String(20))  # unit of container_amount: liter, kg, g, unit

    inventory: Mapped["Inventory | None"] = relationship(back_populates="product", uselist=False, lazy="joined")

    @property
    def quantity(self) -> Decimal:
        """Containers in stock (0 if the product has no inventory row)."""
        return self.inventory.quantity if self.inventory else Decimal(0)


class Inventory(Base):
    """How much of each product is in stock: one row per product."""
    __tablename__ = "inventory"
    __table_args__ = (
        CheckConstraint("quantity >= 0", name="ck_inventory_quantity_non_negative"),
    )

    product_id: Mapped[int] = mapped_column(ForeignKey("products.id", ondelete="CASCADE"), primary_key=True)
    quantity: Mapped[Decimal] = mapped_column(Numeric(10, 2), default=0)  # number of containers

    product: Mapped[Product] = relationship(back_populates="inventory")
