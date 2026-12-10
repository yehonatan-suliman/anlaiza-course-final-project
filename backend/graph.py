"""LangGraph flow: classify the request -> router_auth picks the handler (or deny).

    START -> classify -?router_auth?-> buy | add_stock | add_info | get_info | deny -> END
"""
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from nodes.request_classification import RequestType, classify_request
from nodes.respone_get_info import respone_get_info
from nodes.router import router_auth


class GraphState(TypedDict, total=False):
    user_id: str
    text: str
    request_type: RequestType
    reply: str


# ---------- nodes ----------

def classify_node(state: GraphState) -> GraphState:
    return {"request_type": classify_request(state["text"]).request_type}


def buy_node(state: GraphState) -> GraphState:
    # TODO: search products and create the order
    return {"reply": f"[buy] {state['text']}"}


def add_stock_node(state: GraphState) -> GraphState:
    # TODO: update the product's stock in the SQL database
    return {"reply": f"[add_stock] {state['text']}"}


def add_info_node(state: GraphState) -> GraphState:
    # TODO: add the information to the vector DB
    return {"reply": f"[add_info] {state['text']}"}


def get_info_node(state: GraphState) -> GraphState:
    return {"reply": respone_get_info(state["text"])}


def deny_node(state: GraphState) -> GraphState:
    return {"reply": "Sorry, only staff admins can do that."}


# ---------- graph ----------

HANDLERS = ("buy", "add_stock", "add_info", "get_info", "deny")


def build_graph():
    graph = StateGraph(GraphState)

    graph.add_node("classify", classify_node)
    graph.add_node("buy", buy_node)
    graph.add_node("add_stock", add_stock_node)
    graph.add_node("add_info", add_info_node)
    graph.add_node("get_info", get_info_node)
    graph.add_node("deny", deny_node)

    graph.add_edge(START, "classify")
    # router_auth returns the next node: the request type, or "deny" for non-admins
    graph.add_conditional_edges("classify", router_auth, list(HANDLERS))
    for node in HANDLERS:
        graph.add_edge(node, END)

    return graph.compile()


app_graph = build_graph()


def run_graph(user_id: str | int, text: str) -> str:
    """Run the whole flow for one message and return the reply text."""
    result = app_graph.invoke({"user_id": str(user_id), "text": text})
    return result["reply"]
