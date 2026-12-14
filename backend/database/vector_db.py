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




db = VectorDB(db_path=settings.db_path, embedding_model=settings.embedding_model)