"""Small, JSON-persisted vector store with exact Euclidean nearest-neighbor search."""
import json, math, os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal, Sequence

from langchain_ollama import OllamaEmbeddings
from my_init import settings
from langchain_chroma import Chroma


@dataclass(frozen=True)
class VectorEntry:
    text: str
    vector: tuple[float, ...]


@dataclass(frozen=True)
class SearchResult:
    entry: VectorEntry
    distance: float


class VectorDB:
    """Catalog entries dont persist to disk; reference furniture vectors stay in memory.

    A linear scan is intentional for this small demonstration; it is not an ANN index.
    The API app serializes writes with an asyncio.Lock to prevent lost updates.
    """

    def __init__(self, db_path: str | Path, embedding_model: str):
        self.embeddings = OllamaEmbeddings(
            model=embedding_model, base_url=settings.ollama_base_url
        )
        self.reference_vector = Chroma(
            collection_name="reference",
            embedding_function=self.embeddings,
            persist_directory=db_path,  # leave this out to keep it in memory only
        )
        self.questions_vector = Chroma(
            collection_name="questions",
            embedding_function=self.embeddings,
            persist_directory=db_path,  # leave this out to keep it in memory only
        )
        # The store's products, for finding them by meaning (kept in step by sync_products)
        self.products_vector = Chroma(
            collection_name="products",
            embedding_function=self.embeddings,
            persist_directory=db_path,
        )

    def set_reference(self, texts: Iterable[str], metadatas: Iterable[dict] = []) -> None:
        return self.reference_vector.add_texts(texts, metadatas=metadatas)

    def add_reference(self, texts: list[str], metadatas: list[dict]) -> None:
        """Add new chunks (e.g. an admin's info, nodes/add_info_structure.py) to the reference collection."""
        self.reference_vector.add_texts(texts, metadatas=metadatas)

    def has_reference(self) -> bool:
        """True if the reference collection already has data (it persists between runs)."""
        return bool(self.reference_vector.get(limit=1)["ids"])

    def search_reference(self, query: str, k: int = 4) -> list[tuple[str, dict, float]]:
        """Closest reference chunks to the query: (text, metadata, distance), lower distance = closer."""
        results = self.reference_vector.similarity_search_with_score(query, k=k)
        return [(doc.page_content, doc.metadata, score) for doc, score in results]

    def headings(self) -> list[str]:
        """All distinct headings already stored in the reference collection (PDF chunks and admin entries)."""
        metadatas = self.reference_vector.get(include=["metadatas"])["metadatas"]
        return sorted({m["headings"] for m in metadatas if m and m.get("headings")})

    def add_question(self, text: str, metadata: dict | None = None) -> None:
        self.questions_vector.add_texts([text], metadatas=[metadata] if metadata else None)

    # ---------- products: semantic search over the catalog (buy / add-stock matching) ----------

    @staticmethod
    def _product_text(product: dict) -> str:
        return f"{product['name']} ({product['category']})"

    def sync_products(self, catalog: dict[int, dict]) -> None:
        """Make the products collection match the catalog: one entry per product, id = product id.
        Called once at startup (main.py). Only new, renamed or removed products are written."""
        stored = self.products_vector.get()
        have = dict(zip(stored["ids"], stored["documents"]))
        want = {str(p["id"]): self._product_text(p) for p in catalog.values()}
        if gone := [i for i in have if i not in want]:
            self.products_vector.delete(ids=gone)
        changed = {i: t for i, t in want.items() if have.get(i) != t}
        if changed:
            self.products_vector.add_texts(
                list(changed.values()), ids=list(changed),
                metadatas=[{"product_id": int(i)} for i in changed])

    def search_products(self, query: str, k: int = 5, margin: float = 0.2) -> list[int]:
        """Ids of the products closest in meaning to the query ('soda' -> Cola, 'meat' -> the meats).

        Only results within `margin` of the closest one are kept (at most k): the right product is
        always the closest, but how close varies a lot (0.1 for 'milk 1%', 1.2 for 'bananna'), so
        a fixed distance limit doesn't work. 'eggs' -> only Eggs, not Butter and Onions."""
        results = self.products_vector.similarity_search_with_score(query, k=k)
        if not results:
            return []
        best = results[0][1]
        return [doc.metadata["product_id"] for doc, score in results if score <= best + margin]




db = VectorDB(db_path=settings.db_path, embedding_model=settings.embedding_model)