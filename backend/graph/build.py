"""The LangGraph flow: classify the request -> router_auth picks the handler (or deny). Wiring only:
every node lives with its flow in nodes/<flow>/nodes.py.

    START -> classify -?router_auth?-> get_info | stock_question | deny -> END
                                    -> buy | add_stock | add_product | add_info (below)

buy:  buy -> validate_order -> calculate_price -> confirm_order (pauses) -> classify_answer -?route_answer?
          confirm -> payment (Pay / Cancel buttons) -> confirm_buy | cancel -> END
          cancel  -> cancel -> END
          change  -> change_order -> validate_order
          undo    -> undo_change (the order before the last change) -> confirm_order
          other   -> answer_other (drops the order) -> classify
add_stock (admins): add_stock -> validate_stock -> stock_confirm (Confirm / Cancel) -> add_stock_done | cancel -> END
add_product (admins): add_product -> validate_product -> product_confirm (the card; pauses)
          Confirm -> add_product_done -> END;  Cancel -> cancel -> END
          typed -> classify_product_answer -> change_product -> validate_product | add_product_done | cancel | answer_other
add_info (admins): add_info -> add_info_simplify -> add_info_heading -> add_info_save -> END

Human in the loop: a pausing node only calls interrupt(), which saves the graph with the checkpointer
(database/checkpointer.py); the user's next message resumes it (graph/run.py).
"""
from graph.state import GraphState
from langgraph.graph import END, START, StateGraph
from nodes.add_info.nodes import add_info_heading_node, add_info_node, add_info_save_node, add_info_simplify_node
from nodes.add_product.nodes import (
    add_product_done_node,
    add_product_node,
    change_product_node,
    classify_product_answer_node,
    product_confirm_node,
    validate_product_node,
)
from nodes.add_stock.nodes import add_stock_done_node, add_stock_node, stock_confirm_node, validate_stock_node
from nodes.buy.nodes import (
    buy_node,
    calculate_price_node,
    change_order_node,
    classify_answer_node,
    confirm_buy_node,
    confirm_order_node,
    undo_change_node,
    validate_order_node,
)
from nodes.buy.pay import payment_node
from nodes.classify.nodes import classify_node
from nodes.classify.router import ANSWER_ROUTES, route_answer, router_auth
from nodes.questions.stock import stock_question_node
from nodes.questions.store_info import get_info_node
from nodes.shared.nodes import answer_other_node, cancel_node, deny_node

HANDLERS = ("buy", "add_stock", "add_product", "add_info", "get_info", "stock_question", "deny")
# Handlers that answer in one step and end the run
SIMPLE_HANDLERS = {"get_info": get_info_node, "stock_question": stock_question_node, "deny": deny_node}


def _add_shared(graph: StateGraph) -> None:
    """classify + the nodes every flow uses (cancel, answer_other) + the one-step handlers."""
    graph.add_node("classify", classify_node)
    graph.add_node("cancel", cancel_node)
    graph.add_node("answer_other", answer_other_node)
    graph.add_edge(START, "classify")
    # router_auth returns the next node: the request type, or "deny" for non-admins
    graph.add_conditional_edges("classify", router_auth, list(HANDLERS))
    graph.add_edge("cancel", END)
    graph.add_edge("answer_other", "classify")  # start over with the new message
    for name, node in SIMPLE_HANDLERS.items():
        graph.add_node(name, node)
        graph.add_edge(name, END)


def _add_buy(graph: StateGraph) -> None:
    graph.add_node("buy", buy_node)
    graph.add_node("validate_order", validate_order_node, destinations=("calculate_price", END))
    graph.add_node("calculate_price", calculate_price_node)
    graph.add_node("confirm_order", confirm_order_node)
    graph.add_node("classify_answer", classify_answer_node)
    graph.add_node("change_order", change_order_node)
    graph.add_node("undo_change", undo_change_node)
    graph.add_node("payment", payment_node, destinations=("confirm_buy", "cancel", "payment"))
    graph.add_node("confirm_buy", confirm_buy_node)
    graph.add_edge("buy", "validate_order")
    graph.add_edge("calculate_price", "confirm_order")  # always ask the customer
    graph.add_edge("confirm_order", "classify_answer")
    # route_answer returns the next node for the answer's intent
    graph.add_conditional_edges("classify_answer", route_answer, list(ANSWER_ROUTES.values()))
    graph.add_edge("change_order", "validate_order")
    graph.add_edge("undo_change", "confirm_order")
    graph.add_edge("confirm_buy", END)


def _add_stock(graph: StateGraph) -> None:
    graph.add_node("add_stock", add_stock_node)
    graph.add_node("validate_stock", validate_stock_node, destinations=("stock_confirm", END))
    graph.add_node("stock_confirm", stock_confirm_node, destinations=("add_stock_done", "cancel", "stock_confirm"))
    graph.add_node("add_stock_done", add_stock_done_node)
    graph.add_edge("add_stock", "validate_stock")
    graph.add_edge("add_stock_done", END)


def _add_product(graph: StateGraph) -> None:
    graph.add_node("add_product", add_product_node)
    graph.add_node("validate_product", validate_product_node, destinations=("product_confirm", END))
    graph.add_node("product_confirm", product_confirm_node,
                   destinations=("add_product_done", "cancel", "classify_product_answer", "product_confirm"))
    graph.add_node("classify_product_answer", classify_product_answer_node,
                   destinations=("add_product_done", "cancel", "change_product", "product_confirm", "answer_other"))
    graph.add_node("change_product", change_product_node)
    graph.add_node("add_product_done", add_product_done_node)
    graph.add_edge("add_product", "validate_product")
    graph.add_edge("change_product", "validate_product")
    graph.add_edge("add_product_done", END)


def _add_info(graph: StateGraph) -> None:
    graph.add_node("add_info", add_info_node, destinations=("add_info_simplify", END))
    graph.add_node("add_info_simplify", add_info_simplify_node, destinations=("add_info_heading", END))
    graph.add_node("add_info_heading", add_info_heading_node)
    graph.add_node("add_info_save", add_info_save_node)
    graph.add_edge("add_info_heading", "add_info_save")
    graph.add_edge("add_info_save", END)


def build_graph() -> StateGraph:
    """The whole flow, not compiled (graph/run.py compiles it with the checkpointer)."""
    graph = StateGraph(GraphState)
    for add_flow in (_add_shared, _add_buy, _add_stock, _add_product, _add_info):
        add_flow(graph)
    return graph
