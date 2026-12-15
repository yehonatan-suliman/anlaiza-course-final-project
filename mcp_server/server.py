"""Read-only FastMCP server for the store's products and inventory tables
(PostgreSQL, or local SQLite when SQL_HOST is empty).

Run from the project root:
    python mcp_server/server.py                         stdio (the backend starts it itself)
    MCP_TRANSPORT=http python mcp_server/server.py      HTTP on :8002, endpoint /mcp (Docker service)

It only gives information: there are no tools that change data.
The LLM never writes SQL: it can only call these typed tools, and every tool validates input.
"""
import sys
from pathlib import Path

# Reuse the backend's models, DB connection and settings (backend/ is a sibling folder)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from fastmcp import FastMCP  # noqa: E402
from fastmcp.exceptions import ToolError  # noqa: E402
from pydantic import BaseModel  # noqa: E402
from sqlalchemy import func, select  # noqa: E402

from database.models import Product  # noqa: E402
from database.sql_db import SessionLocal  # noqa: E402

mcp = FastMCP(
    name="store-stock",
    instructions="Read-only information about the store's products: names, prices and quantities in stock.",
)


class StockItem(BaseModel):
    id: int
    name: str
    category: str
    price_per_container: float
    containers_in_stock: float
    container: str
    container_amount: float
    unit: str  # unit of container_amount
    in_stock: bool


def _to_item(row: Product) -> StockItem:
    return StockItem(
        id=row.id, name=row.name, category=row.category,
        price_per_container=float(row.price), containers_in_stock=float(row.quantity),
        container=row.container, container_amount=float(row.container_amount), unit=row.unit,
        in_stock=row.quantity > 0,
    )


def _find_one(session, product_name: str) -> Product:
    """Exact (case-insensitive) name match, else a single partial match; raises otherwise."""
    name = product_name.strip().lower()
    if not name:
        raise ToolError("Product name must not be empty.")
    row = session.scalar(select(Product).where(func.lower(Product.name) == name))
    if row:
        return row
    rows = session.scalars(select(Product).where(func.lower(Product.name).contains(name))).all()
    if len(rows) == 1:
        return rows[0]
    if not rows:
        raise ToolError(f"No product named '{product_name}'.")
    options = ", ".join(r.name for r in rows)
    raise ToolError(f"'{product_name}' matches several products: {options}. Use the exact name.")


@mcp.tool
def search_stock(query: str) -> list[StockItem]:
    """Find products whose name or category contains the query (case-insensitive)."""
    q = query.strip().lower()
    if not q:
        raise ToolError("Query must not be empty.")
    with SessionLocal() as session:
        rows = session.scalars(
            select(Product)
            .where(func.lower(Product.name).contains(q) | func.lower(Product.category).contains(q))
            .order_by(Product.name)
        ).all()
        return [_to_item(r) for r in rows]


@mcp.tool
def get_stock_item(product_name: str) -> StockItem:
    """Get one product by name: its container (e.g. carton of 1 liter), price per container
    and how many containers are in stock."""
    with SessionLocal() as session:
        return _to_item(_find_one(session, product_name))


@mcp.tool
def list_stock(category: str | None = None) -> list[StockItem]:
    """List all products, optionally only one category (e.g. Dairy, Bakery, Produce)."""
    with SessionLocal() as session:
        stmt = select(Product).order_by(Product.category, Product.name)
        if category:
            stmt = stmt.where(func.lower(Product.category) == category.strip().lower())
        return [_to_item(r) for r in session.scalars(stmt).all()]


if __name__ == "__main__":
    import os

    # stdio (default): started by the backend as a subprocess.
    # MCP_TRANSPORT=http: its own service (Docker), the backend connects with MCP_URL.
    if os.getenv("MCP_TRANSPORT", "stdio") == "http":
        mcp.run(transport="http", host="0.0.0.0", port=int(os.getenv("MCP_PORT", "8002")))
    else:
        mcp.run()
