"""Buy requests, step 1: an LLM that only turns the message into a structured order.

The customer can ask for several products in one message; each becomes one item.
The LLM gets the store's catalog (id + name, read from the MCP server) so it can match
each item to a product id. The code then checks every id against the catalog, so a
made-up id never reaches the order. The LLM doesn't change stock or invent prices.
"""
import json

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

from my_init import settings
from nodes.stock_agent import _mcp_client


class OrderItem(BaseModel):
    product_id: int = Field(description="The id of the matching product from the catalog.")
    product_name: str = Field(description="The product's name exactly as in the catalog, e.g. 'Milk 3%'.")
    quantity: float = Field(gt=0, description="How many containers, or how many kg for loose produce. 1 if not said.")


class BuyRequest(BaseModel):
    items: list[OrderItem] = Field(
        default_factory=list,
        description="Every product the customer clearly wants to buy, one entry per product.",
    )
    unclear: str | None = Field(
        default=None,
        description=(
            "Short explanation, addressed to the customer, of what you couldn't understand "
            "(an unclear or unknown product, several products that could match, a missing or "
            "strange quantity, a message that isn't an order). null if everything was clear."
        ),
    )


_prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "Extract the products a supermarket customer wants to buy. The customer may list "
        "MANY products in one message: return one item for EACH product, in the order written. "
        "Match every product to the catalog below and give its id and its catalog name. "
        "Only structure the request: don't add products, don't guess prices, don't answer the customer. "
        "quantity counts the catalog container (cartons, bags, bottles...; kg for 'loose'). "
        "If no quantity is given use 1. Write numbers as digits ('two' -> 2, 'half a kilo' -> 0.5). "
        "If the customer counts something else than the container and it doesn't convert exactly "
        "(e.g. '6 eggs' when eggs come in cartons of 12), treat it as unclear. "
        "Put in items only what you understood and found in the catalog. If a product isn't in the "
        "catalog, or several catalog products could match (e.g. 'milk' -> Milk 3%, Milk 1%, Oat milk), "
        "or anything else is unclear, leave it out of items and explain in 'unclear' exactly what "
        "you didn't understand and what the customer should clarify. Write 'unclear' TO the "
        "customer ('you'), in at most 2 short sentences, and never mention the catalog or ids.\n"
        "Example unclear: \"Which milk do you want: Milk 3%, Milk 1% or Oat milk? "
        "Also, we don't sell pizza.\"\n\n"
        "Catalog (id: name, container):\n{catalog}"
    )),
    ("human", "{text}"),
])

_llm = ChatOllama(
    model=settings.llm_model,
    base_url=settings.ollama_base_url,
    temperature=0,
)

# One retry: a small local model occasionally returns output that doesn't match the schema
_extract_order = (_prompt | _llm.with_structured_output(BuyRequest)).with_retry(stop_after_attempt=2)


async def _load_catalog() -> dict[int, dict]:
    """All products from the MCP server, by id."""
    async with _mcp_client() as client:
        result = await client.call_tool("list_stock", {})
    data = result.structured_content or json.loads(result.content[0].text)
    if isinstance(data, dict):  # fastmcp wraps list results as {"result": [...]}
        data = data["result"]
    return {p["id"]: p for p in data}


def _catalog_text(catalog: dict[int, dict]) -> str:
    return "\n".join(
        f"{p['id']}: {p['name']}, {p['container']} of {p['container_amount']:g} {p['unit']}"
        for p in catalog.values()
    )


async def structure_buy_request(text: str) -> BuyRequest:
    """Return the order as {items: [{product_id, product_name, quantity}, ...], unclear}."""
    try:
        catalog = await _load_catalog()
        order: BuyRequest = await _extract_order.ainvoke({"text": text, "catalog": _catalog_text(catalog)})
    except Exception:
        return BuyRequest(unclear="I couldn't understand your order. Try e.g. '2 milk 3% and 1 kg bananas'.")

    # Keep only ids that really exist, and take the name from the catalog, not from the LLM
    items, unknown = [], []
    for item in order.items:
        product = catalog.get(item.product_id)
        if product is None:
            unknown.append(item.product_name)
        else:
            items.append(item.model_copy(update={"product_name": product["name"]}))

    unclear = order.unclear
    if unknown:
        note = f"I couldn't find these in our store: {', '.join(unknown)}."
        unclear = f"{unclear} {note}" if unclear else note
    return BuyRequest(items=items, unclear=unclear)
