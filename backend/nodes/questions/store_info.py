"""get_info: questions about the store itself, answered from the store documents in the vector DB (RAG)."""
from database.vector_db import db
from graph.state import GraphState
from langchain_core.messages import HumanMessage, SystemMessage
from nodes.llm import llm
from nodes.shared.logs import log_step, short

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


def retrieve_context(question: str) -> list[str]:
    """Reference chunks relevant enough to the question (closest first)."""
    results = db.search_reference(question)
    return [text for text, _, distance in results if distance <= MAX_DISTANCE]


def answer_store_question(question: str) -> str:
    """Answer a question about the store from the vector DB, or say we don't know."""
    chunks = retrieve_context(question)
    if not chunks:
        return NO_INFO_REPLY
    context = "\n\n---\n\n".join(chunks)
    response = llm.invoke([
        SystemMessage(SYSTEM_PROMPT.replace("{context}", context)),
        HumanMessage(question),
    ])
    return response.content


def get_info_node(state: GraphState) -> GraphState:
    reply = answer_store_question(state["text"])
    return {"reply": reply, **log_step("get_info", "user=%s reply=%r", state["user_id"], short(reply))}
