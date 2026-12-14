# Chunking API: PDF -> chunks (/chunk) and text -> pieces (/split). Build context: chunking_api/.
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models

WORKDIR /app

# Libraries Docling's PDF/image pipeline needs on a slim image
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 8001

# Models (tokenizer, Docling layout models) are downloaded on first use into /models (a volume)
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8001"]
