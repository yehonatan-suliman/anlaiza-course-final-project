"""Stock questions: an agent that answers with the MCP server's read tools (mcp_server/server.py).

Adding stock is not here: see nodes/confirm_add_stock.py (written in code, one transaction).
"""
from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from my_init import settings
from utils.mcp_tools import get_mcp_tools, mcp_client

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
    "For container 'by_weight', say it is sold by weight, e.g. '45 kg, 7.90 NIS per kg'."
)

NO_ANSWER_REPLY = "Sorry, I couldn't find an answer to that."


async def answer_stock_question(text: str) -> str:
    """Answer availability / quantity / price questions with an agent over the MCP read tools."""
    # One MCP session (one server process) per request, shared by all tool calls
    async with mcp_client() as client:
        tools = await get_mcp_tools(client)
        agent = create_agent(model=_llm, tools=tools, system_prompt=STOCK_QUESTION_PROMPT)
        result = await agent.ainvoke({"messages": [{"role": "user", "content": text}]})
    return result["messages"][-1].content.strip() or NO_ANSWER_REPLY

