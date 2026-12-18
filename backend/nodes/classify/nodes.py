"""The graph's first node: what kind of request the message is (router.py then picks the handler)."""
from graph.state import GraphState
from nodes.classify.request import classify_request
from nodes.shared.logs import log_step


def classify_node(state: GraphState) -> GraphState:
    request_type = classify_request(state["text"], state.get("history"))
    return {"request_type": request_type, **log_step("classify", "user=%s -> %s", state["user_id"], request_type)}
