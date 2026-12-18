"""Classifies a user message into one of six request types with a local Ollama LLM.

get_info is only for questions about the store itself (hours, delivery, policies, the assistant):
a question about a product is stock_question, and wanting to order one is buy."""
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
            "buy: the user wants to buy / order products, also asked as a question "
            "('can I order a pizza?', 'I'd like to get 2 milks'). "
            "add_stock: the user wants to add stock (quantity) of a product to inventory. "
            "add_product: the user wants to add a NEW product to the store's catalog (a product "
            "the store doesn't sell yet), usually with its price and size. "
            "add_info: the user wants to add or update store information or a product's details, "
            "or TELLS a fact as a statement (not a question) about the store or about you, "
            "the assistant (e.g. your name). "
            "stock_question: ANY question about the products the store sells: whether a product "
            "is sold, in stock or available, how many are left, its price, its size or details. "
            "get_info: a question about the store itself, NOT about its products: opening hours, "
            "location, delivery, payment, policies, staff, or you, the assistant."
        )
    )


_prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "You classify messages sent to a store assistant. "
        "Pick exactly one request type that best matches the user's message. "
        "If unsure, choose get_info.\n"
        "A STATEMENT that gives a fact about the store or about you, the assistant, is add_info; "
        "a QUESTION about them is get_info.\n"
        "get_info is ONLY for questions about the store itself (hours, location, delivery, payment, "
        "policies, you). A question about products the store sells is never get_info: wanting to "
        "order is buy, anything else about a product is stock_question. Asking to GET a product is "
        "buy, also when it mentions delivery ('can you bring me 2 milks?'); delivery alone, without "
        "a product, is get_info.\n\n"
        "Examples:\n"
        "\"I want 2 milk and a bread\" -> buy\n"
        "\"can I order a pizza?\" -> buy\n"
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
        "\"Do you sell sushi?\" -> stock_question\n"
        "\"How much is the hummus?\" -> stock_question\n"
        "\"What size is the cola bottle?\" -> stock_question\n"
        "\"When do you open on Friday?\" -> get_info\n"
        "\"How much is delivery?\" -> get_info\n"
        "\"Can I pay with credit card?\" -> get_info\n\n"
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
