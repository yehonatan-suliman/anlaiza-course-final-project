import asyncio

from classes.my_chunker import DoclingChunker, DoclingConverter, DoclingItemsIterator
from classes.splitter_strategies import Splitter
from my_init import settings


async def build_references() -> tuple[list[str], list[dict]]:
    """Convert and chunk the store PDF.

    Reference examples are NOT catalog items, so they never trigger "already similar".
    They establish a rough furniture domain for the not-relevant distance check.
    Returns (texts, metadatas).
    """
    docling = DoclingChunker()
    # Docling conversion is CPU-heavy and blocking; run it in a thread.
    converter = await asyncio.to_thread(DoclingConverter, settings.reference_pdf)
    doc_iterator = DoclingItemsIterator(docling.tokenizer, Splitter())
    for i, chunk in enumerate(docling.chunker.chunk(converter.result.document)):
        # print(f"--- Chunk {i} ---")
        doc_iterator.run(i, chunk)
    return doc_iterator.texts, doc_iterator.chunks
