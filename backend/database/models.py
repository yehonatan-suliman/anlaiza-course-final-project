"""SQL table models. Every model here inherits from Base so Alembic can detect it.

After adding or changing a model, create a migration from the project root:
    alembic revision --autogenerate -m "describe the change"
"""
from sqlalchemy import String
from sqlalchemy.orm import Mapped, mapped_column

from database.sql_db import Base


class Staff(Base):
    __tablename__ = "staff"

    user_id: Mapped[str] = mapped_column(String(32), primary_key=True)  # Discord user id
    role: Mapped[str] = mapped_column(String(20), default="staff")
