import httpx

from my_init import settings


async def build_references() -> tuple[list[str], list[dict]]:
    """Send the store PDF to the chunking API (chunking_api/main.py) and return its chunks.

    Returns (texts, metadatas).
    """
    pdf = settings.reference_pdf
    # Docling conversion can take minutes on the first run (model downloads)
    async with httpx.AsyncClient(base_url=settings.chunking_api_url, timeout=600) as client:
        response = await client.post("/chunk", files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")})
        response.raise_for_status()
    data = response.json()
    return data["texts"], data["metadatas"]
