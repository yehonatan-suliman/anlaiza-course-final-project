"""Stock handling through the MCP server (mcp_server/server.py, started over stdio per request).

- Stock questions: an agent that calls the MCP read tools.
- Stock updates: the LLM only extracts {action, product, quantity} as structured output;
  the code calls the MCP write tool and builds the reply from the real result, so the
  model can't claim an update that never happened.
The caller's user_id is injected by the code, never chosen by the LLM.
"""
import json
from typing import Literal

from fastmcp import Client
from fastmcp.client.transports import PythonStdioTransport
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

from my_init import ROOT_DIR, settings
from utils.mcp_tools import get_mcp_tools

MCP_SERVER = ROOT_DIR / "mcp_server" / "server.py"


def _mcp_client() -> Client:
    return Client(PythonStdioTransport(MCP_SERVER))

_llm = ChatOllama(
    model=settings.llm_model,
    base_url=settings.ollama_base_url,
    temperature=0,
)

STOCK_QUESTION_PROMPT = (
    "You are a supermarket assistant answering questions about product availability, "
    "quantities and prices. ALWAYS look products up with the tools; never guess. "
    "If a product is not found, say the store doesn't carry it. "
    "Always answer what was asked (price, size, etc.), even when the product is out of stock; "
    "then, if its quantity is 0, add that it is currently out of stock. "
    "Example: 'Cola 1.5L costs 8.90 NIS per bottle, but it is currently out of stock.' "
    "Answer briefly. Prices are in NIS. "
    "Stock is counted in containers: say e.g. '120 cartons of 1 liter, 6.90 NIS per carton'. "
    "For container 'loose', say it is sold by weight, e.g. '45 kg, 7.90 NIS per kg'."
)

NO_ANSWER_REPLY = "Sorry, I couldn't find an answer to that."


class StockUpdate(BaseModel):
    action: Literal["add", "remove"] = Field(
        description="add: goods were received / should be added. remove: goods should be taken out."
    )
    product_name: str = Field(description="The product name as the user wrote it, e.g. 'bananas'.")
    quantity: float = Field(gt=0, description="How much to add or remove, as a number.")


_extract_update = _llm.with_structured_output(StockUpdate)

EXTRACT_PROMPT = (
    "Extract the stock change from the staff member's message: the action "
    "(add or remove), the product name, and the quantity."
)


async def _call(client: Client, name: str, args: dict) -> str:
    """Call an MCP tool; return its text result, or the error message so the agent can react."""
    try:
        result = await client.call_tool(name, args)
    except Exception as e:
        return f"Error: {e}"
    return "\n".join(block.text for block in result.content if hasattr(block, "text"))


# def _read_tools(client: Client) -> list:
#     """The MCP server's read-only tools, wrapped for the LangChain agent."""
#     @tool
#     async def search_stock(query: str) -> str:
#         """Find products whose name or category contains the query."""
#         return await _call(client, "search_stock", {"query": query})

#     @tool
#     async def get_stock_item(product_name: str) -> str:
#         """Get one product's price, quantity and unit by its name."""
#         return await _call(client, "get_stock_item", {"product_name": product_name})

#     @tool
#     async def list_stock(category: str | None = None) -> str:
#         """List products, optionally only one category (Dairy, Bakery, Produce, Meat, Fish, Pantry, Drinks)."""
#         return await _call(client, "list_stock", {"category": category})

#     return [search_stock, get_stock_item, list_stock]

async def answer_stock_question(text: str) -> str:
    """Answer availability / quantity / price questions with an agent over the MCP read tools."""
    # One MCP session (one server process) per request, shared by all tool calls
    async with _mcp_client() as client:
        tools = await get_mcp_tools(client)
        agent = create_agent(model=_llm, tools=tools, system_prompt=STOCK_QUESTION_PROMPT)
        result = await agent.ainvoke({"messages": [{"role": "user", "content": text}]})
    return result["messages"][-1].content.strip() or NO_ANSWER_REPLY


# async def update_stock(text: str, user_id: str) -> str:
#     """Add or remove stock for admins (the MCP server re-checks admin rights)."""
#     try:
#         update: StockUpdate = await _extract_update.ainvoke([
#             ("system", EXTRACT_PROMPT),
#             ("human", text),
#         ])
#     except Exception:
#         return "Sorry, I couldn't tell which product and quantity to update. Try e.g. 'add 30 kg bananas'."

#     tool_name = "add_stock" if update.action == "add" else "remove_stock"
#     args = {"user_id": user_id, "product_name": update.product_name, "quantity": update.quantity}
#     async with _mcp_client() as client:
#         try:
#             result = await client.call_tool(tool_name, args)
#         except Exception as e:
#             return f"Stock not updated: {e}"

#     item = result.structured_content or json.loads(result.content[0].text)
#     verb = "Added" if update.action == "add" else "Removed"
#     return (
#         f"{verb} {update.quantity:g} {item['unit']} of {item['name']}. "
#         f"Now in stock: {item['quantity']:g} {item['unit']}."
#     )
