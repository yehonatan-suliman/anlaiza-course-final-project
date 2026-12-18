"""The new product as the AI understood it (read.py), before the checks (checks.py) make it a card."""
from typing import Literal

from pydantic import BaseModel

Unit = Literal["liter", "kg", "g", "unit"]


class NewProduct(BaseModel):
    name: str | None = None
    category: str | None = None
    price: float | None = None
    container: str | None = None
    container_amount: float | None = None
    unit: Unit | None = None
    starting_stock: float | None = None
    admin_text: str = ""  # everything the admin wrote about it (code fills it): what was written, what guessed
