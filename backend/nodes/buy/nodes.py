"""The buy flow's graph nodes:

buy -> validate_order -> calculate_price -> confirm_order (pauses) -> classify_answer
  confirm -> payment (Pay / Cancel buttons, pay.py) -> confirm_buy
  change  -> change_order -> validate_order ...
  undo    -> undo_change (the order before the last change) -> confirm_order
  cancel / other -> nodes/shared/nodes.py

confirm_order only calls interrupt(): on resume LangGraph runs a node again from the start, so a
pausing node stays cheap and without side effects (no AI calls).
"""
import logging

from graph.state import GraphState
from langgraph.graph import END
from langgraph.types import Command, interrupt
from nodes.buy.lines import priced_lines
from nodes.buy.models import BuyRequest, Extraction, PricedOrder
from nodes.buy.pay import OutOfStockError, take_from_stock
from nodes.buy.price import price_order
from nodes.buy.understand import structure_buy_request
from nodes.buy.validate import validate_buy_request
from nodes.classify.answer import classify_answer
from nodes.shared.logs import log_step, short
from utils.mcp_tools import load_catalog

ORDER_CHOICES = (
    "\n\nWhat would you like to do?\n"
    "- Continue with the order as it is (reply 'continue')\n"
    "- Add or change something (write what, e.g. 'add 2 hummus')\n"
    "- Cancel the order (reply 'cancel')"
)


# ---------- shared with add_stock ----------

def understood(node: str, state: GraphState, extraction: Extraction, catalog: dict[int, dict]) -> GraphState:
    """The state update after an understanding step: the extraction + the catalog it was made with."""
    return {
        "extraction": extraction.model_dump(), "catalog": list(catalog.values()),
        **log_step(node, "user=%s extracted=%s", state["user_id"],
                   [(i.product_id, i.amount, i.unit_word) for i in extraction.items]),
    }


def checked(node: str, state: GraphState, check_stock: bool) -> tuple[BuyRequest, GraphState]:
    """(the checked order, the state update that clears the extraction) for a validate node."""
    catalog = {p["id"]: p for p in state["catalog"]}
    order = validate_buy_request(Extraction.model_validate(state["extraction"]), catalog, check_stock=check_stock)
    return order, {
        "extraction": None,
        **log_step(node, "user=%s items=%s unclear=%s", state["user_id"],
                   [(i.product_id, i.quantity) for i in order.items], short(order.unclear or "-")),
    }


# ---------- nodes ----------

async def buy_node(state: GraphState) -> GraphState:
    """The AI understands the order (not checked yet). order=None: a new order, not a change."""
    catalog = await load_catalog()
    extraction = await structure_buy_request(state["text"], catalog, history=state.get("history"))
    return {**understood("buy", state, extraction, catalog), "order": None}


async def change_order_node(state: GraphState) -> GraphState:
    """A change: the AI gets the current order + the change and returns the whole updated order."""
    catalog = await load_catalog()
    extraction = await structure_buy_request(state["answer"], catalog, current=BuyRequest.model_validate(state["order"]),
                                             history=state.get("history"))
    return understood("change_order", state, extraction, catalog)


def _change_result(state: GraphState, order: BuyRequest) -> tuple[BuyRequest, GraphState]:
    """A change that understood nothing keeps the old order (with a note); a change that worked
    remembers the order it replaces, for undo."""
    if not order.items:
        note = order.unclear or "I didn't understand the change."
        current = BuyRequest.model_validate(state["order"])
        return current.model_copy(update={"unclear": f"{note} Your order is still as below."}), {}
    return order, {"previous_orders": [*state.get("previous_orders", []), state["order"]]}


def validate_order_node(state: GraphState) -> Command:
    """Code checks the AI's output (real products, quantities in containers, stock)."""
    order, done = checked("validate_order", state, check_stock=True)
    if state.get("order"):  # a change to an order that is waiting for confirmation
        order, more = _change_result(state, order)
        done |= more
    elif not order.items:  # a new order with nothing we could use
        reply = order.unclear or "Sorry, I couldn't find any products in your message."
        return Command(goto=END, update={**done, "catalog": None, "reply": reply})
    return Command(goto="calculate_price", update={**done, "order": order.model_dump()})


def calculate_price_node(state: GraphState) -> GraphState:
    """The price of every product and the total, from the catalog (price.py)."""
    catalog = {p["id"]: p for p in state["catalog"]}
    order = price_order(BuyRequest.model_validate(state["order"]), catalog)
    return {
        "order": order.model_dump(), "catalog": None,
        **log_step("calculate_price", "user=%s lines=%s total=%.2f", state["user_id"],
                   [(i.product_id, i.line_total) for i in order.items], order.total),
    }


def _order_question(order: PricedOrder) -> str:
    """'Your order: ...' with the notes and what the customer can answer."""
    notes = f"\n\n{order.unclear}" if order.unclear else ""
    return f"Your order:\n{priced_lines(order)}{notes}{ORDER_CHOICES}"


def confirm_order_node(state: GraphState) -> GraphState:
    """Human in the loop: show the priced order and pause until the customer answers."""
    return {"answer": interrupt(_order_question(PricedOrder.model_validate(state["order"])))}


async def classify_answer_node(state: GraphState) -> GraphState:
    """The AI decides what the customer's answer means (nodes/classify/answer.py)."""
    order = PricedOrder.model_validate(state["order"])
    intent = await classify_answer(state["answer"], priced_lines(order), state.get("history"))
    return {"answer_intent": intent, **log_step("classify_answer", "user=%s answer=%r -> %s",
                                                state["user_id"], short(state["answer"]), intent)}


def undo_change_node(state: GraphState) -> GraphState:
    """'I was wrong, go back': the order before the last change, from previous_orders (code, no AI)."""
    previous = state.get("previous_orders") or []
    if not previous:
        order = PricedOrder.model_validate(state["order"])
        note = "There's nothing to undo: you haven't changed the order yet."
        return {"order": order.model_copy(update={"unclear": note}).model_dump(),
                **log_step("undo_change", "user=%s nothing to undo", state["user_id"])}
    order = PricedOrder.model_validate(previous[-1])
    return {
        "order": order.model_copy(update={"unclear": "I undid your last change."}).model_dump(),
        "previous_orders": previous[:-1],
        **log_step("undo_change", "user=%s back to %s", state["user_id"], [(i.product_id, i.quantity) for i in order.items]),
    }


def confirm_buy_node(state: GraphState) -> GraphState:
    """The customer clicked Pay: take the items from the stock; if something ran out meanwhile, nothing is taken."""
    try:
        order = take_from_stock(PricedOrder.model_validate(state["order"]))
    except OutOfStockError as e:
        return {"reply": str(e), "order": None,
                **log_step("confirm_buy", "user=%s out of stock: %s", state["user_id"], e, level=logging.WARNING)}
    return {
        "reply": f"Order confirmed:\n{priced_lines(order)}", "order": None,
        **log_step("confirm_buy", "user=%s items=%s total=%.2f", state["user_id"],
                   [(i.product_id, i.quantity) for i in order.items], order.total),
    }
