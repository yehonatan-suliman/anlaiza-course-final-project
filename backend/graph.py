"""LangGraph flow: classify the request -> router_auth picks the handler (or deny).

    START -> classify -?router_auth?-> add_stock | add_info | get_info | stock_question | deny -> END
                                    -> buy -> validate_order -> confirm_order -> handle_answer -(yes)-> place_order -> END
                                                    ^                 (pauses)        |  -(cancel)-> END
                                                    +---------------------------------+ correction

buy / handle_answer: the LLM structures the customer's text (nodes/buy_request_structure.py).
validate_order: code checks it against the catalog and converts amounts (nodes/buy_request_validation.py).

Human in the loop: confirm_order only calls interrupt(), which pauses the graph and saves it with
the checkpointer (SQL, see database/checkpointer.py). The customer's next message in the same
channel resumes it instead of starting a new run (see run_graph).
"""
import logging
import re
import time
from typing import TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from nodes.buy_request_structure import Extraction, structure_buy_request
from nodes.buy_request_validation import BuyRequest, validate_buy_request
from nodes.request_classification import RequestType, classify_request
from nodes.respone_get_info import respone_get_info
from nodes.router import router_auth
from nodes.stock_agent import answer_stock_question
from utils.mcp_tools import load_catalog

log = logging.getLogger(__name__)


def _short(text: str, n: int = 80) -> str:
    """One line, at most n characters, for logs."""
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 3] + "..."


class GraphState(TypedDict, total=False):
    user_id: str
    text: str
    request_type: RequestType
    reply: str
    order: dict | None  # BuyRequest.model_dump(): the validated order waiting for confirmation
    extraction: dict | None  # Extraction.model_dump(): the LLM's output, not validated yet
    catalog: list[dict] | None  # products the extraction was made with (validated against the same)
    answer: str         # the customer's answer to the confirmation question


# ---------- nodes ----------

def classify_node(state: GraphState) -> GraphState:
    request_type = classify_request(state["text"]).request_type
    log.info("classify: user=%s -> %s", state["user_id"], request_type)
    return {"request_type": request_type}


def _order_lines(order: BuyRequest) -> str:
    return "\n".join(f"- {item.quantity:g} x {item.product_name}" for item in order.items)


async def buy_node(state: GraphState) -> GraphState:
    """Step 1: the LLM structures the order (not checked yet)."""
    catalog = await load_catalog()
    extraction = await structure_buy_request(state["text"], catalog)
    log.info("buy: user=%s extracted=%s", state["user_id"],
             [(i.product_id, i.amount, i.unit_word) for i in extraction.items])
    # order=None: a new order, not a correction
    return {"extraction": extraction.model_dump(), "catalog": list(catalog.values()), "order": None}


def validate_order_node(state: GraphState) -> Command:
    """Step 2: code checks the LLM's output (real products, quantities in containers)."""
    catalog = {p["id"]: p for p in state["catalog"]}
    order = validate_buy_request(Extraction.model_validate(state["extraction"]), catalog)
    log.info("validate_order: user=%s items=%s unclear=%s", state["user_id"],
             [(i.product_id, i.quantity) for i in order.items], _short(order.unclear or "-"))
    done = {"extraction": None, "catalog": None}

    if state.get("order"):  # a correction to an order that is waiting for confirmation
        if not order.items:  # couldn't understand the change: keep the old order and ask again
            current = BuyRequest.model_validate(state["order"])
            note = order.unclear or "I didn't understand the change."
            order = current.model_copy(update={"unclear": f"{note} Answer 'yes', 'cancel', or the change."})
        return Command(goto="confirm_order", update={**done, "order": order.model_dump()})

    if not order.items:  # a new order with nothing we could use
        reply = order.unclear or "Sorry, I couldn't find any products in your message."
        return Command(goto=END, update={**done, "reply": reply})
    return Command(goto="confirm_order", update={**done, "order": order.model_dump()})


YES = {"yes", "y", "ok", "okay", "confirm", "sure", "yep", "yeah"}
CANCEL = {"no", "n", "cancel", "stop", "nope"}


def confirm_order_node(state: GraphState) -> GraphState:
    """Human in the loop: show the order and pause until the customer answers.

    Only the interrupt lives here: on resume LangGraph runs this node again from the start,
    so it must stay cheap and without side effects (no LLM calls).
    """
    order = BuyRequest.model_validate(state["order"])
    question = f"Your order:\n{_order_lines(order)}"
    if order.unclear:
        question += f"\n\n{order.unclear}"
    question += "\n\nReply 'yes' to confirm, 'cancel' to cancel, or write what to change."

    return {"answer": interrupt(question)}


async def handle_answer_node(state: GraphState) -> Command:
    """The customer's answer: yes -> place the order, cancel -> stop, anything else -> a change."""
    order = BuyRequest.model_validate(state["order"])
    answer = state["answer"]
    word = re.sub(r"[^\w\s]", "", answer).strip().lower()

    if word in YES:
        log.info("handle_answer: user=%s -> confirmed", state["user_id"])
        return Command(goto="place_order")
    if word in CANCEL:
        log.info("handle_answer: user=%s -> cancelled", state["user_id"])
        return Command(goto=END, update={"reply": "Order cancelled.", "order": None})

    # Anything else is a correction: the LLM gets the current order + the change
    catalog = await load_catalog()
    extraction = await structure_buy_request(answer, catalog, current=order)
    log.info("handle_answer: user=%s -> change %r, extracted=%s", state["user_id"], _short(answer),
             [(i.product_id, i.amount, i.unit_word) for i in extraction.items])
    return Command(goto="validate_order", update={
        "extraction": extraction.model_dump(), "catalog": list(catalog.values()),
    })


def place_order_node(state: GraphState) -> GraphState:
    order = BuyRequest.model_validate(state["order"])
    # TODO: create the order and reduce stock (needs a write tool on the MCP server)
    log.info("place_order: user=%s items=%s", state["user_id"], [(i.product_id, i.quantity) for i in order.items])
    return {"reply": f"Order confirmed:\n{_order_lines(order)}", "order": None}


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
    log.warning("deny: user=%s is not an admin (request %s)", state["user_id"], state.get("request_type"))
    return {"reply": "Sorry, only staff admins can do that."}


# ---------- graph ----------

HANDLERS = ("buy", "add_info", "get_info", "stock_question", "deny")
# Handlers that end the run directly (buy goes on to validate_order)
SIMPLE_HANDLERS = ("add_info", "get_info", "stock_question", "deny")


def build_graph() -> StateGraph:
    graph = StateGraph(GraphState)

    graph.add_node("classify", classify_node)
    graph.add_node("buy", buy_node)
    graph.add_node("validate_order", validate_order_node, destinations=("confirm_order", END))
    graph.add_node("confirm_order", confirm_order_node)
    graph.add_node("handle_answer", handle_answer_node, destinations=("place_order", "validate_order", END))
    graph.add_node("place_order", place_order_node)
    # graph.add_node("add_stock", add_stock_node)
    graph.add_node("add_info", add_info_node)
    graph.add_node("get_info", get_info_node)
    graph.add_node("stock_question", stock_question_node)
    graph.add_node("deny", deny_node)

    graph.add_edge(START, "classify")
    # router_auth returns the next node: the request type, or "deny" for non-admins
    graph.add_conditional_edges("classify", router_auth, list(HANDLERS))
    for node in SIMPLE_HANDLERS:
        graph.add_edge(node, END)
    graph.add_edge("buy", "validate_order")
    graph.add_edge("confirm_order", "handle_answer")
    graph.add_edge("place_order", END)

    return graph


app_graph = None  # compiled at startup by init_graph(), once the checkpointer is open


def init_graph(checkpointer: BaseCheckpointSaver) -> None:
    global app_graph
    app_graph = build_graph().compile(checkpointer=checkpointer)


async def run_graph(user_id: str | int, text: str, channel_id: str | int | None = None) -> str:
    """Run the flow for one message and return the reply text.

    Each customer has one conversation per channel (thread_id = channel:user), so a pending
    order is only answered by the same customer in the same channel. If that conversation is
    paused (an order waiting for confirmation), the message resumes it.
    """
    if app_graph is None:
        raise RuntimeError("Graph not initialised: call init_graph(checkpointer) at startup.")

    thread_id = f"{channel_id}:{user_id}" if channel_id is not None else str(user_id)
    config = {"configurable": {"thread_id": thread_id}}

    start = time.perf_counter()
    snapshot = await app_graph.aget_state(config)
    resume = bool(snapshot.interrupts)
    log.info("run %s: thread=%s text=%r", "resume" if resume else "start", thread_id, _short(text))
    try:
        if resume:
            result = await app_graph.ainvoke(Command(resume=text), config)
        else:
            result = await app_graph.ainvoke({"user_id": str(user_id), "text": text}, config)
    except Exception:
        log.exception("run failed: thread=%s after %.1fs", thread_id, time.perf_counter() - start)
        raise

    elapsed = time.perf_counter() - start
    if result.get("__interrupt__"):  # paused again: the question for the customer
        log.info("run paused (waiting for the customer): thread=%s in %.1fs", thread_id, elapsed)
        return result["__interrupt__"][0].value
    log.info("run done: thread=%s in %.1fs reply=%r", thread_id, elapsed, _short(result["reply"]))
    return result["reply"]
