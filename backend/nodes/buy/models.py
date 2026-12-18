"""The shapes an order has on its way: what the AI understood -> checked order -> priced order.
Buying and adding stock use the same ones."""
from pydantic import BaseModel, Field


# ---------- what the AI understood (not checked yet) ----------

class ExtractedItem(BaseModel):
    product_id: int = Field(description="The id of the matching product from the catalog.")
    product_name: str = Field(description="The product's name exactly as in the catalog, e.g. 'Milk 3%'.")
    amount: float = Field(gt=0, description="The number the customer wrote, as digits. 1 if not said.")
    unit_word: str | None = Field(default=None, description=(
        "The word the amount counts: 'kg', 'g', 'liters', 'cartons', 'bottles', 'eggs'... null if none."
    ))


class Extraction(BaseModel):
    items: list[ExtractedItem] = Field(default_factory=list)
    unclear: str | None = None  # questions for the customer, built by code


# ---------- the checked order (validate.py) ----------

class OrderItem(BaseModel):
    product_id: int
    product_name: str
    quantity: float  # number of containers (kg for by_weight products)
    by_weight: bool = False            # quantity is kg
    container: str | None = None       # 'bag', 'carton' ... (None: by weight / older saved orders)
    container_size: str | None = None  # how much one holds, for messages: '40', '1 liter', '500 g'


class BuyRequest(BaseModel):
    items: list[OrderItem] = Field(default_factory=list)
    unclear: str | None = None  # questions for the customer


# ---------- the priced order (price.py) ----------

class PricedItem(OrderItem):
    unit_price: float  # NIS per container (per kg for by_weight products)
    price_unit: str    # what unit_price is per: 'carton', 'bag', 'kg', ...
    line_total: float  # quantity * unit_price, NIS


class PricedOrder(BuyRequest):
    items: list[PricedItem] = Field(default_factory=list)
    total: float = 0.0  # sum of line_total, NIS
