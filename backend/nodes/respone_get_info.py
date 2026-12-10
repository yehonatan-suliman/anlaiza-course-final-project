"""Answers get_info requests from the store documents in the vector DB (RAG)."""
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from database.vector_db import db
from my_init import settings

NO_INFO_REPLY = "Sorry, I don't have that information."

# Chunks farther than this (Chroma L2 distance, lower = closer) are treated as not relevant
MAX_DISTANCE = 1.0

SYSTEM_PROMPT = (
    "You are a helpful store assistant. Answer the customer's question using ONLY "
    "the store information given below. Be short and friendly. "
    f"If the information does not answer the question, reply exactly: \"{NO_INFO_REPLY}\" "
    "Never make up prices, hours, products or policies.\n\n"
    "Store information:\n{context}"
)

_llm = ChatOllama(
    model=settings.llm_model,
    base_url=settings.ollama_base_url,
    temperature=0,
)


def retrieve_context(question: str) -> list[str]:
    """Reference chunks relevant enough to the question (closest first)."""
    results = db.search_reference(question)
    return [text for text, _, distance in results if distance <= MAX_DISTANCE]


def respone_get_info(question: str) -> str:
    """Answer a customer's question from the vector DB, or say we don't know."""
    chunks = retrieve_context(question)
    if not chunks:
        return NO_INFO_REPLY

    context = "\n\n---\n\n".join(chunks)
    response = _llm.invoke([
        SystemMessage(SYSTEM_PROMPT.replace("{context}", context)),
        HumanMessage(question),
    ])
    return response.content
