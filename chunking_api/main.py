"""Chunking API: turns a PDF into chunks (Docling conversion + chunking + sentence splitting).

Run from the project root:
    python chunking_api/main.py          (http://127.0.0.1:8001, docs at /docs)

POST /chunk  (multipart, field "file": a PDF) -> {"texts": [...], "metadatas": [...]}
  texts: the text to embed for every chunk (heading + chunk); metadatas: one record per chunk.
POST /split  (JSON: {"text": ..., "chunk_size": 100, "chunk_overlap": 0, "separators": [...], ...})
  -> {"method", "count", "pieces"}: one string split with the given parameters.
The backend calls it at startup to fill the vector DB (backend/utils/upload_data.py).
"""
import asyncio
import re
import sys
import tempfile
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so 'classes' imports from any cwd

from classes.my_chunker import DoclingChunker, DoclingConverter, DoclingItemsIterator  # noqa: E402
from classes.splitter_strategies import Splitter  # noqa: E402

app = FastAPI(title="Chunking API")
_docling: DoclingChunker | None = None  # the tokenizer is slow to load: once, on first use


class ChunkResponse(BaseModel):
    texts: list[str]
    metadatas: list[dict]


def _chunk_pdf(pdf_path: Path) -> ChunkResponse:
    global _docling
    if _docling is None:
        _docling = DoclingChunker()
    converter = DoclingConverter(pdf_path)
    doc_iterator = DoclingItemsIterator(_docling.tokenizer, Splitter())
    for i, chunk in enumerate(_docling.chunker.chunk(converter.result.document)):
        doc_iterator.run(i, chunk)
    return ChunkResponse(texts=doc_iterator.texts, metadatas=doc_iterator.chunks)


class SplitRequest(BaseModel):
    text: str
    chunk_size: int = Field(100, gt=0, description="Max characters per piece.")
    chunk_overlap: int = Field(0, ge=0, description="Characters shared by neighbouring pieces.")
    separators: list[str] | None = Field(None, description="Split points, tried in order. Default: sentence ends.")
    is_separator_regex: bool = Field(True, description="Treat the separators as regular expressions.")
    keep_separator: Literal["start", "end", False] = Field("end", description="Where the separator stays.")
    strip_whitespace: bool = True


class SplitResponse(BaseModel):
    method: str
    count: int
    pieces: list[str]


@app.post("/split", response_model=SplitResponse)
def split(req: SplitRequest):
    """Split one string with the sentence splitter, using the given parameters."""
    if req.chunk_overlap >= req.chunk_size:
        raise HTTPException(400, "chunk_overlap must be smaller than chunk_size.")
    params = req.model_dump(exclude={"text"})
    try:
        method, pieces = Splitter(**params).split(req.text)
    except re.error as e:
        raise HTTPException(400, f"Invalid separator regex: {e}")
    return SplitResponse(method=method, count=len(pieces), pieces=pieces)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chunk", response_model=ChunkResponse)
async def chunk(file: UploadFile):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Send a PDF file.")
    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / "upload.pdf"
        pdf_path.write_bytes(await file.read())
        try:
            # Docling is CPU-heavy and blocking: run it in a thread
            return await asyncio.to_thread(_chunk_pdf, pdf_path)
        except Exception as e:
            raise HTTPException(422, f"Could not chunk the PDF: {e}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8001)
