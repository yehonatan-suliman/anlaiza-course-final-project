"""Classifies the customer's answer to "Your order: ... confirm?" into an intent with a local LLM.

confirm: place the order. cancel: drop it. change: edit the order. other: not about the order.
Plain one-word answers ("yes", "cancel") are decided by code without calling the LLM.
"""
import re
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

from my_init import settings

AnswerIntent = Literal["confirm", "cancel", "change", "other"]


class AnswerClassification(BaseModel):
    intent: AnswerIntent = Field(
        description=(
            "confirm: the customer agrees to the order as shown. "
            "cancel: the customer doesn't want the order at all. "
            "change: the customer wants to add, remove or replace products or change amounts. "
            "other: the message isn't an answer to the order (a question about stock, prices or hours, "
            "a greeting, something unrelated)."
        )
    )


_prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "A supermarket assistant showed a customer their order and asked whether to continue "
        "with the order as it is, add or change something, or cancel it. "
        "Classify the customer's answer into exactly one intent.\n"
        "A question (about stock, prices, hours...) is 'other', even if it names a product, unless "
        "the customer explicitly asks to add, remove or replace something in the order.\n\n"
        "Examples:\n"
        "\"yes please\" -> confirm\n"
        "\"continue as it is\" -> confirm\n"
        "\"looks good, go ahead\" -> confirm\n"
        "\"forget it\" -> cancel\n"
        "\"I don't want anything anymore\" -> cancel\n"
        "\"no, I wanted milk 1%\" -> change\n"
        "\"add 2 hummus\" -> change\n"
        "\"yes, but without the bread\" -> change\n"
        "\"also a cola please\" -> change\n"
        "\"when do you close today?\" -> other\n"
        "\"is there cola?\" -> other\n"
        "\"how much is the hummus?\" -> other"
    )),
    ("human", "Order shown to the customer:\n{order}\n\nCustomer's answer: {answer}"),
])

_llm = ChatOllama(
    model=settings.llm_model,
    base_url=settings.ollama_base_url,
    temperature=0,
)

# One retry: a small local model occasionally returns output that doesn't match the schema
_classifier = (_prompt | _llm.with_structured_output(AnswerClassification)).with_retry(stop_after_attempt=2)

# Clear one-word answers: no need to ask the LLM
_CONFIRM_WORDS = {"yes", "y", "ok", "okay", "confirm", "sure", "yep", "yeah", "continue"}
_CANCEL_WORDS = {"no", "n", "cancel", "stop", "nope"}


async def classify_answer(answer: str, order_text: str) -> AnswerIntent:
    """The intent of the customer's answer to the order shown in `order_text`."""
    word = re.sub(r"[^\w\s]", "", answer).strip().lower()
    if word in _CONFIRM_WORDS:
        return "confirm"
    if word in _CANCEL_WORDS:
        return "cancel"
    try:
        result: AnswerClassification = await _classifier.ainvoke({"order": order_text, "answer": answer})
    except Exception:
        return "other"  # the customer is asked again
    return result.intent
