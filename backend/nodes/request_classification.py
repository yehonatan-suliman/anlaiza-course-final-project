"""Classifies a user message into one of five request types with a local Ollama LLM."""
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

from my_init import settings

RequestType = Literal["buy", "add_stock", "add_info", "get_info", "stock_question"]


class RequestClassification(BaseModel):
    request_type: RequestType = Field(
        description=(
            "buy: the user wants to buy / order products. "
            "add_stock: the user wants to add stock (quantity) of a product to inventory. "
            "add_info: the user wants to add or update store information or a product's details. "
            "stock_question: the user asks whether a product is in stock / available, "
            "or how many units of a product are left. "
            "get_info: the user asks any other question or wants information "
            "(hours, prices, delivery, policies, product details)."
        )
    )


_prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "You classify messages sent to a store assistant. "
        "Pick exactly one request type that best matches the user's message. "
        "If unsure, choose get_info.\n\n"
        "Examples:\n"
        "\"I want 2 milk and a bread\" -> buy\n"
        "\"We received 30 kg of bananas\" -> add_stock\n"
        "\"Add that we are closed on Saturday\" -> add_info\n"
        "\"Do you have oat milk?\" -> stock_question\n"
        "\"How many bananas are left?\" -> stock_question\n"
        "\"Is the whole wheat bread available?\" -> stock_question\n"
        "\"When do you open on Friday?\" -> get_info\n"
        "\"How much is delivery?\" -> get_info"
    )),
    ("human", "{text}"),
])

_llm = ChatOllama(
    model=settings.llm_model,
    base_url=settings.ollama_base_url,
    temperature=0,
)

_classifier = _prompt | _llm.with_structured_output(RequestClassification)


def classify_request(text: str) -> RequestClassification:
    """Return the request type of `text` as a validated Pydantic object."""
    response = _classifier.invoke({"text": text})
    return response
