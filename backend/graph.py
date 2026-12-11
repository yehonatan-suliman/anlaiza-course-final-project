"""LangGraph flow: classify the request -> router_auth picks the handler (or deny).

    START -> classify -?router_auth?-> buy | add_stock | add_info | get_info | stock_question | deny -> END
"""
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from nodes.buy_request_structure import structure_buy_request
from nodes.request_classification import RequestType, classify_request
from nodes.respone_get_info import respone_get_info
from nodes.router import router_auth
from nodes.stock_agent import answer_stock_question


class GraphState(TypedDict, total=False):
    user_id: str
    text: str
    request_type: RequestType
    reply: str


# ---------- nodes ----------

def classify_node(state: GraphState) -> GraphState:
    return {"request_type": classify_request(state["text"]).request_type}


async def buy_node(state: GraphState) -> GraphState:
    order = await structure_buy_request(state["text"])
    parts = []
    if order.items:
        # TODO: look the products up and create the order
        lines = [f"- {item.quantity:g} x {item.product_name} (id {item.product_id})" for item in order.items]
        parts.append("Your order:\n" + "\n".join(lines))
    if order.unclear:
        parts.append(order.unclear)
    return {"reply": "\n\n".join(parts) or "Sorry, I couldn't find any products in your message."}


# async def add_stock_node(state: GraphState) -> GraphState:
#     return {"reply": await update_stock(state["text"], state["user_id"])}


def add_info_node(state: GraphState) -> GraphState:
    # TODO: add the information to the vector DB
    return {"reply": f"[add_info] {state['text']}"}


def get_info_node(state: GraphState) -> GraphState:
    return {"reply": respone_get_info(state["text"])}


async def stock_question_node(state: GraphState) -> GraphState:
    return {"reply": await answer_stock_question(state["text"])}


def deny_node(state: GraphState) -> GraphState:
    return {"reply": "Sorry, only staff admins can do that."}


# ---------- graph ----------

HANDLERS = ("buy", "add_info", "get_info", "stock_question","deny")


def build_graph():
    graph = StateGraph(GraphState)

    graph.add_node("classify", classify_node)
    graph.add_node("buy", buy_node)
    # graph.add_node("add_stock", add_stock_node)
    graph.add_node("add_info", add_info_node)
    graph.add_node("get_info", get_info_node)
    graph.add_node("stock_question", stock_question_node)
    graph.add_node("deny", deny_node)

    graph.add_edge(START, "classify")
    # router_auth returns the next node: the request type, or "deny" for non-admins
    graph.add_conditional_edges("classify", router_auth, list(HANDLERS))
    for node in HANDLERS:
        graph.add_edge(node, END)

    return graph.compile()


app_graph = build_graph()


async def run_graph(user_id: str | int, text: str) -> str:
    """Run the whole flow for one message and return the reply text.

    Async because the stock nodes talk to the MCP server; LangGraph runs the
    sync nodes (classify, get_info, ...) in a thread so they don't block.
    """
    result = await app_graph.ainvoke({"user_id": str(user_id), "text": text})
    return result["reply"]
