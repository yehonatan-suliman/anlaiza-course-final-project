"""Classifies a user message into one of five request types with a local Ollama LLM."""
from typing import Literal

from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import ChatOllama
from my_init import settings
from pydantic import BaseModel, Field

RequestType = Literal["buy", "add_stock", "add_product", "add_info", "get_info", "stock_question"]


class RequestClassification(BaseModel):
    request_type: RequestType = Field(
        description=(
            "buy: the user wants to buy / order products. "
            "add_stock: the user wants to add stock (quantity) of a product to inventory. "
            "add_product: the user wants to add a NEW product to the store's catalog (a product "
            "the store doesn't sell yet), usually with its price and size. "
            "add_info: the user wants to add or update store information or a product's details, "
            "or TELLS a fact as a statement (not a question) about the store or about you, "
            "the assistant (e.g. your name). "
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
        "If unsure, choose get_info.\n"
        "A STATEMENT that gives a fact about the store or about you, the assistant, is add_info; "
        "a QUESTION about them is get_info.\n\n"
        "Examples:\n"
        "\"I want 2 milk and a bread\" -> buy\n"
        "\"We received 30 kg of bananas\" -> add_stock\n"
        "\"Add a new product: almond milk, 14.90 per 1 liter carton\" -> add_product\n"
        "\"We now sell mango, 12.90 per kilo\" -> add_product\n"
        "\"Add that we are closed on Saturday\" -> add_info\n"
        "\"your name is Dana\" -> add_info\n"
        "\"The store manager is Avi\" -> add_info\n"
        "\"what is your name?\" -> get_info\n"
        "\"Do you have oat milk?\" -> stock_question\n"
        "\"How many bananas are left?\" -> stock_question\n"
        "\"Is the whole wheat bread available?\" -> stock_question\n"
        "\"When do you open on Friday?\" -> get_info\n"
        "\"How much is delivery?\" -> get_info\n\n"
        "The chat may start with earlier messages. Classify the LAST message, using the earlier ones "
        "to understand it: a short answer to the assistant's question continues the SAME request "
        "type as the message the assistant asked about:\n"
        "- 'I want milk' -> assistant: 'Which milk do you want?' -> user: '1%' -> buy\n"
        "- 'add more meat to the stock' -> assistant: 'Which meat do you want: Chicken breast or "
        "Ground beef?' -> user: 'beef' -> add_stock\n"
        "- 'add a new product: cookies' -> assistant: 'please tell me the price…' -> user: '9.90, "
        "a 200 g pack' -> add_product"
    )),
    MessagesPlaceholder("history", optional=True),  # earlier request + reply pairs, for context
    ("human", "{text}"),
])

_llm = ChatOllama(
    model=settings.llm_model,
    base_url=settings.ollama_base_url,
    temperature=0,
)

_classifier = _prompt | _llm.with_structured_output(RequestClassification)


def classify_request(text: str, history: list[BaseMessage] | None = None) -> RequestClassification:
    """Return the request type of `text` as a validated Pydantic object.
    history: earlier chat messages (HumanMessage / AIMessage), only to understand `text`."""
    response = _classifier.invoke({"text": text, "history": history or []})
    return response
