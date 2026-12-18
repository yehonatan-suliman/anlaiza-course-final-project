"""stock_question: any question about the products, answered by an agent with the MCP server's
read tools (mcp_server/server.py). Adding stock is not here: see nodes/add_stock/.
A follow-up ('how much is it?') is first made a complete question from the history (standalone.py)."""
from graph.state import GraphState
from langchain.agents import create_agent
from nodes.llm import llm
from nodes.questions.standalone import standalone_question
from nodes.shared.logs import log_step, short
from utils.mcp_tools import get_mcp_tools, mcp_client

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
        agent = create_agent(model=llm, tools=tools, system_prompt=STOCK_QUESTION_PROMPT)
        result = await agent.ainvoke({"messages": [{"role": "user", "content": text}]})
    return result["messages"][-1].content.strip() or NO_ANSWER_REPLY


async def stock_question_node(state: GraphState) -> GraphState:
    question = await standalone_question(state["text"], state.get("history"))
    reply = await answer_stock_question(question)
    return {"reply": reply, **log_step("stock_question", "user=%s question=%r reply=%r", state["user_id"],
                                       short(question), short(reply))}
