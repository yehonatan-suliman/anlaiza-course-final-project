"""Graph nodes every flow shares: cancel, a message that isn't an answer, and deny."""
import logging

from graph.state import GraphState
from nodes.shared.logs import log_step, short

# What was cancelled, by the flow (request type) it was in
CANCEL_REPLIES = {
    "buy": "Order cancelled.",
    "add_stock": "Cancelled: nothing was added to the stock.",
    "add_product": "Cancelled: the product was not added.",
}


def cancel_node(state: GraphState) -> GraphState:
    """Cancel (button, 'cancel', 'no'): drop the waiting order / delivery / product. The reply says which."""
    flow = state.get("request_type", "buy")
    return {
        "reply": CANCEL_REPLIES.get(flow, "Cancelled."), "order": None, "new_product": None,
        **log_step("cancel", "user=%s flow=%s", state["user_id"], flow),
    }


def answer_other_node(state: GraphState) -> GraphState:
    """The answer to a waiting order / product card isn't about it: drop it and handle the message
    as a new request (it becomes `text`, and the graph goes back to classify)."""
    return {
        "text": state["answer"], "order": None, "new_product": None,
        **log_step("answer_other", "user=%s dropped what was waiting, new request %r",
                   state["user_id"], short(state["answer"])),
    }


def deny_node(state: GraphState) -> GraphState:
    """An admin-only request from a user who isn't an admin."""
    return {
        "reply": "Sorry, only staff admins can do that.",
        **log_step("deny", "user=%s is not an admin (request %s)", state["user_id"], state.get("request_type"),
                   level=logging.WARNING),
    }
