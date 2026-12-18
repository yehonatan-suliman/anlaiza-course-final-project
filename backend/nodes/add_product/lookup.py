"""Existing products close to a new one. The whole catalog is never loaded: ChromaDB finds the
closest products, their real rows come from the database by id, and one exact database query is
the safety net for the duplicate check (in case ChromaDB is out of date)."""
import re

from database.models import Product
from database.sql_db import SessionLocal
from database.vector_db import db
from sqlalchemy import func, select


def name_key(name: str) -> str:
    """'Cola 1.5 L' and 'cola 1.5l' are the same name."""
    return re.sub(r"[^a-z0-9%.]", "", name.lower())


def same_name_in_db(names: set[str]) -> str | None:
    """A product whose name, lower-case without spaces, is one of `names` (straight from the database)."""
    plain = {n.lower().replace(" ", "") for n in names}
    with SessionLocal() as session:
        return session.scalar(select(Product.name).where(func.replace(func.lower(Product.name), " ", "").in_(plain)))


def _closest_ids(queries: list[str]) -> dict[int, float]:
    """ChromaDB's top 5 for each query: product id -> its smallest distance."""
    best: dict[int, float] = {}
    for query in queries:
        for product_id, distance in db.closest_products(query, k=5):
            best[product_id] = min(distance, best.get(product_id, distance))
    return best


def closest_products(queries: list[str]) -> list[tuple[dict, float]]:
    """(product row, distance) of the closest products to any query, closest first, each product once."""
    best = _closest_ids(queries)
    if not best:
        return []
    with SessionLocal() as session:
        rows = session.scalars(select(Product).where(Product.id.in_(best))).unique().all()
    found = [({"id": p.id, "name": p.name, "category": p.category, "container": p.container,
               "container_amount": float(p.container_amount), "unit": p.unit}, best[p.id]) for p in rows]
    return sorted(found, key=lambda pair: pair[1])


def _for_ai(product: dict) -> str:
    """'- Apples (Produce): container 'by_weight' ...': the exact values the AI must answer with."""
    if product["container"] == "by_weight":
        packed = "container 'by_weight' (sold loose by the kg)"
    else:
        packed = f"container '{product['container']}', size {product['container_amount']:g}, unit '{product['unit']}'"
    return f"- {product['name']} ({product['category']}): {packed}"


def similar_text(query: str) -> str:
    """The closest existing products, one line each, for the AI's guesses of category and packaging."""
    return "\n".join(_for_ai(p) for p, _ in closest_products([query])) or "(none)"
