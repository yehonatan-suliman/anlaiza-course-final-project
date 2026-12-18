"""Classifies an answer to what the bot showed and is waiting on, with a local LLM:
- a customer's answer to their order ("Your order: ... continue?");
- an admin's answer to a new product's card ("New product: ... change, confirm or cancel?").

confirm: go on with it as it is. cancel: drop it. change: edit it. undo: back to how it was before
the last change. other: not an answer to it (a question, a new request).
Each kind has its own prompt: "we have 12" is a change to a product card, but would mean nothing
in an order. Plain one-word answers ("yes", "cancel") are decided by code without calling the LLM.
"""
import re
from typing import Literal

from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from nodes.llm import HISTORY, structured
from pydantic import BaseModel, Field

AnswerIntent = Literal["confirm", "cancel", "change", "undo", "other"]
Shown = Literal["order", "product"]


class AnswerClassification(BaseModel):
    intent: AnswerIntent = Field(
        description=(
            "confirm: agrees to what was shown, as it is. "
            "cancel: doesn't want it at all. "
            "change: wants to add, remove or change something in it (products, amounts; on a product "
            "card: its price, stock, category, packaging or name). "
            "undo: wants to go back to how it was before their last change. "
            "other: the message isn't an answer to what was shown (a question about the store or other "
            "products, a greeting, something unrelated)."
        )
    )


_ORDER_PROMPT = (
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
    "\"I was wrong, go back\" -> undo\n"
    "\"undo that\" -> undo\n"
    "\"no, put it back like before\" -> undo\n"
    "\"when do you close today?\" -> other\n"
    "\"is there cola?\" -> other\n"
    "\"how much is the hummus?\" -> other\n\n"
    "'cancel' is ONLY for dropping the whole order; going back to the order before the last change is 'undo'. "
    "The chat may start with earlier messages: use them only to understand the answer."
)

_PRODUCT_PROMPT = (
    "A supermarket admin is adding a NEW product to the store. The assistant showed them the "
    "product's card (name, category, packaging, price, starting stock), maybe with what is still "
    "missing, and asked whether to change or add something, confirm it, or cancel it. "
    "Classify the admin's answer into exactly one intent.\n"
    "Any value for the card is 'change': a price, how many are in stock, a category, a size or "
    "container, a new name. Also when it is written as a statement ('we have ...') or is just a "
    "number. A value is never 'confirm' and never 'other'.\n"
    "'confirm' only when the admin agrees to save the card as it is, giving no new value.\n"
    "'other' only for a question about the store or about other products, or an unrelated request.\n\n"
    "Examples:\n"
    "\"correct, go ahead\" -> confirm\n"
    "\"everything is right\" -> confirm\n"
    "\"forget it\" -> cancel\n"
    "\"don't add this product\" -> cancel\n"
    "\"it costs 4.90\" -> change\n"
    "\"we got 30 of them\" -> change\n"
    "\"nothing in stock yet\" -> change\n"
    "\"40\" -> change\n"
    "\"category snacks\" -> change\n"
    "\"it's a bag of 500 g\" -> change\n"
    "\"call it Choco cookies\" -> change\n"
    "\"is there cola?\" -> other\n"
    "\"how much is the hummus?\" -> other\n"
    "\"when do you close today?\" -> other\n\n"
    "The chat may start with earlier messages: use them only to understand the answer."
)

_HUMAN = {
    "order": "Order shown to the customer:\n{shown}\n\nCustomer's answer: {answer}",
    "product": "Product card shown to the admin:\n{shown}\n\nAdmin's answer: {answer}",
}


def _classifier(system_prompt: str, human: str):
    prompt = ChatPromptTemplate.from_messages([("system", system_prompt), HISTORY, ("human", human)])
    return structured(AnswerClassification, prompt)


_CLASSIFIERS = {
    "order": _classifier(_ORDER_PROMPT, _HUMAN["order"]),
    "product": _classifier(_PRODUCT_PROMPT, _HUMAN["product"]),
}

# Clear one-word answers: no need to ask the LLM
_CONFIRM_WORDS = {"yes", "y", "ok", "okay", "confirm", "sure", "yep", "yeah", "continue"}
_CANCEL_WORDS = {"no", "n", "cancel", "stop", "nope"}
_UNDO_WORDS = {"undo", "back", "go back", "revert"}


def _one_word_intent(answer: str) -> AnswerIntent | None:
    """'yes' / 'no' / 'undo'...: the intent without the LLM; None for anything longer."""
    word = re.sub(r"[^\w\s]", "", answer).strip().lower()
    for intent, words in (("confirm", _CONFIRM_WORDS), ("cancel", _CANCEL_WORDS), ("undo", _UNDO_WORDS)):
        if word in words:
            return intent
    return None


async def classify_answer(answer: str, shown_text: str, history: list[BaseMessage] | None = None,
                          shown: Shown = "order") -> AnswerIntent:
    """The intent of the answer to what was shown: `shown_text` is the order or the product card
    (`shown` says which). history: earlier chat messages, only to understand the answer."""
    if intent := _one_word_intent(answer):
        return intent
    try:
        result: AnswerClassification = await _CLASSIFIERS[shown].ainvoke(
            {"shown": shown_text, "answer": answer, "history": history or []})
    except Exception:
        return "other"  # asked again / handled as a new message
    return result.intent
