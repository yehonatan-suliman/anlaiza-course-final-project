"""Buy requests, step 1: an LLM that only turns the customer's message into structured items.

The customer can ask for several products in one message; each becomes one item.
The LLM only copies what the customer said: which catalog product (id), the number, and the
word after it ("6 eggs", "500 g", "2 cartons"). It doesn't convert amounts, change stock or
invent prices: step 2 (buy_request_validation.py) checks and converts the result with code.
"""
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import ChatOllama
from my_init import settings
from nodes.buy_request_validation import BuyRequest, container_size, containers_word
from pydantic import BaseModel, Field

# ---------- what the LLM fills ----------

class ExtractedItem(BaseModel):
    product_id: int = Field(description="The id of the matching product from the catalog.")
    product_name: str = Field(description="The product's name exactly as in the catalog, e.g. 'Milk 3%'.")
    amount: float = Field(gt=0, description="The number the customer wrote, as digits. 1 if not said.")
    unit_word: str | None = Field(default=None, description=(
        "The word the customer wrote right after the number, exactly as written: "
        "'kg', 'g', 'liters', 'cartons', 'bottles', 'eggs', 'hummus'... null if there is none."
    ))


class Extraction(BaseModel):
    items: list[ExtractedItem] = Field(
        default_factory=list,
        description="Every product the customer clearly wants to buy, one entry per product.",
    )
    unclear: str | None = Field(default=None, description=(
        "Short explanation, addressed to the customer, of what you couldn't understand "
        "(an unclear or unknown product, several products that could match, a message that "
        "isn't an order). null if everything was clear."
    ))


_SYSTEM = (
        "Extract the products a supermarket customer wants to buy. The customer may list "
        "MANY products in one message: return one item for EACH product, in the order written. "
        "Match every product to the catalog below and give its id and its catalog name. "
        "product_name is the catalog name only (e.g. 'Eggs L (12)', without the container). "
        "Only structure the request: don't add products, don't guess prices, don't answer the customer, "
        "and don't convert amounts: copy the number and the word written right after it. "
        "If no number is given use 1. Write numbers as digits ('two' -> 2, 'half a kilo' -> 0.5 kg).\n"
        "Examples:\n"
        "'6 eggs' -> amount 6, unit_word 'eggs'\n"
        "'2 milk 3%' -> amount 2, unit_word 'milk'\n"
        "'3 kg bananas' -> amount 3, unit_word 'kg'\n"
        "'2 cartons of eggs' -> amount 2, unit_word 'cartons'\n"
        "'cola' -> amount 1, unit_word null\n\n"
        "If a product isn't in the catalog, or several catalog products could match "
        "(e.g. 'milk' -> Milk 3%, Milk 1%, Oat milk), or anything else is unclear, leave it out of "
        "items and explain in 'unclear' what the customer should clarify. Write 'unclear' TO the "
        "customer ('you'), in at most 2 short sentences, and never mention the catalog or ids.\n"
        "Example unclear: \"Which milk do you want: Milk 3%, Milk 1% or Oat milk? "
        "Also, we don't sell pizza.\"\n\n"
        "The chat may start with a few earlier messages. Extract ONLY from the LAST message. Use the "
        "earlier ones ONLY when the last message is a direct answer to the store's last question "
        "(the store asked 'Which milk?' and the last message is '3%, 2 of them' -> 2 x Milk 3%). "
        "A new request is read on its own: 'I want milk' is unclear (which milk?) even if an earlier "
        "order had Milk 1%. Never add products from earlier messages that the last message doesn't ask for.\n\n"
        "Catalog (id: name, container):\n{catalog}"
)
_HISTORY = MessagesPlaceholder("history", optional=True)  # earlier Discord messages (Human/AI)
_prompt = ChatPromptTemplate.from_messages([("system", _SYSTEM), _HISTORY, ("human", "{text}")])

# add_stock: the same extraction, but a staff member lists products the store RECEIVED
_STOCK_SYSTEM = (
    _SYSTEM.replace("a supermarket customer wants to buy", "a supermarket staff member received and "
                    "wants to ADD to the stock")
    .replace("The customer may", "The staff member may")
    .replace("don't answer the customer", "don't answer the staff member")
    .replace("what the customer should clarify", "what the staff member should clarify")
    .replace("TO the customer", "TO the staff member")
    .replace("If no number is given use 1.", "If no number is given use 1. Amounts are what arrived "
             "(e.g. 'we received 30 kg bananas' -> amount 30, unit_word 'kg').")
)
_stock_prompt = ChatPromptTemplate.from_messages([("system", _STOCK_SYSTEM), _HISTORY, ("human", "{text}")])

_llm = ChatOllama(
    model=settings.llm_model,
    base_url=settings.ollama_base_url,
    temperature=0,
)

# One retry: a small local model occasionally returns output that doesn't match the schema
_extract_order = (_prompt | _llm.with_structured_output(Extraction)).with_retry(stop_after_attempt=2)
_extract_stock = (_stock_prompt | _llm.with_structured_output(Extraction)).with_retry(stop_after_attempt=2)


def _catalog_text(catalog: dict[int, dict]) -> str:
    return "\n".join(f"{p['id']}: {p['name']}, {p['container']} of {container_size(p)}" for p in catalog.values())


def _with_current_order(change: str, current: BuyRequest, catalog: dict[int, dict]) -> str:
    """Message for a correction: the current order (in containers, so it converts back 1:1) + the change."""
    lines = []
    for item in current.items:
        product = catalog[item.product_id]
        if product["container"] == "by_weight":
            lines.append(f"- {item.quantity:g} kg {product['name']}")
        else:
            lines.append(f"- {item.quantity:g} {containers_word(product, item.quantity)} of {product['name']}")
    return (
        "My current order:\n" + "\n".join(lines) + f"\n\nChange to my order: {change}\n\n"
        "(Return my COMPLETE updated order: keep the items I didn't change.)"
    )


async def structure_buy_request(
    text: str,
    catalog: dict[int, dict],
    current: BuyRequest | None = None,
    history: list[BaseMessage] | None = None,
) -> Extraction:
    """The customer's products as the LLM understood them (not checked yet).

    With `current`, `text` is a change to that order and the result is the full updated order.
    history: earlier chat messages (HumanMessage / AIMessage), only to understand `text`.
    """
    if current is not None:
        text = _with_current_order(text, current, catalog)
    try:
        return await _extract_order.ainvoke(
            {"text": text, "catalog": _catalog_text(catalog), "history": history or []})
    except Exception:
        return Extraction(unclear="I couldn't understand your order. Try e.g. '2 milk 3% and 1 kg bananas'.")


async def structure_stock_request(
    text: str, catalog: dict[int, dict], history: list[BaseMessage] | None = None,
) -> Extraction:
    """add_stock: the products a staff member wants to add to the stock (not checked yet).
    history: earlier chat messages (HumanMessage / AIMessage), only to understand `text`."""
    try:
        return await _extract_stock.ainvoke(
            {"text": text, "catalog": _catalog_text(catalog), "history": history or []})
    except Exception:
        return Extraction(unclear="I couldn't understand what to add. Try e.g. '20 cartons of milk 3% and 30 kg bananas'.")
