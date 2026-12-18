"""LangGraph flow: classify the request -> router_auth picks the handler (or deny).

    START -> classify -?router_auth?-> get_info | stock_question | deny -> END
                                    -> add_info (split, chunking API tool) -> add_info_simplify -> add_info_heading -> add_info_save -> END
                                    -> buy -> validate_order -> calculate_price -> confirm_order (pauses for the answer)
                                                    ^                                       |
                                                    |                               classify_answer (LLM: intent)
                                                    |                                       |
                                                    |                                ?route_answer?
                                                    |   confirm -> payment (Pay/Cancel buttons) -> confirm_buy | cancel_order -> END
                                                    |   cancel  -> cancel_order -> END
                                                    +-- change  -> change_order
                                                        undo    -> undo_change (the order before the last change) -> confirm_order
                                                        other   -> answer_other (drops the order) -> classify

add_stock (admins) -> validate_stock -> stock_confirm (Confirm/Cancel buttons) -> add_stock_done | cancel_order -> END
  add_stock is the same as buy, but the opposite at the end: no price/payment, and the items are
  ADDED to the stock (nodes/confirm_add_stock.py).

add_product (admins, AI reads + guesses category/packaging) -> validate_product (code checks)
  -> product_confirm (the product card, like a cart; pauses)
        typed text -> classify_product_answer (AI, like an order's answer):
            change -> change_product (AI: card + change) -> validate_product -> product_confirm
            'no' / cancel -> cancel_product; confirm -> add_product_done (when complete);
            other (a question, a new request) -> answer_other -> classify
        Confirm (only when price + stock are given and nothing is wrong) -> add_product_done
            (code inserts it, adds it to the vector search) -> END
        Cancel -> cancel_product -> END
  (nodes/add_product.py)

buy / change_order: the LLM structures the customer's text (nodes/buy_request_structure.py).
validate_order: code checks it against the catalog and converts amounts (nodes/buy_request_validation.py).
calculate_price: the price of every product and the total (nodes/order_price.py).
confirm_order: the customer always sees the priced order; it is only bought (confirm_buy,
  nodes/confirm_buy.py) when classify_answer says their answer is 'confirm'.

Human in the loop: confirm_order only calls interrupt(), which pauses the graph and saves it with
the checkpointer (SQL, see database/checkpointer.py). The customer's next message in the same
channel resumes it instead of starting a new run (see run_graph).
"""
import asyncio
import logging
import operator
import time
import uuid
from datetime import datetime
from typing import Annotated, TypedDict

import httpx
from database import interaction_store
from database.vector_db import db
from langchain_core.messages import BaseMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from nodes.add_info_structure import (
    SplitParams,
    heading_info,
    simplify_info,
    split_info,
    to_records,
)
from nodes.add_product import (
    NewProduct,
    product_card,
    product_confirm_node,
    product_summary,
    save_new_product,
    structure_new_product,
    validate_new_product,
)
from nodes.answer_classification import AnswerIntent, classify_answer
from nodes.buy_request_structure import (
    Extraction,
    structure_buy_request,
    structure_stock_request,
)
from nodes.buy_request_validation import BuyRequest, validate_buy_request
from nodes.confirm_add_stock import confirm_add_stock, stock_confirm_node, stock_lines
from nodes.confirm_buy import OutOfStockError, confirm_buy, payment_node
from nodes.order_price import PricedOrder, price_order
from nodes.request_classification import RequestType, classify_request
from nodes.respone_get_info import respone_get_info
from nodes.router import ANSWER_ROUTES, route_answer, router_auth
from nodes.stock_agent import answer_stock_question
from utils.mcp_tools import load_catalog

log = logging.getLogger(__name__)


def _short(text: str, n: int = 80) -> str:
    """One line, at most n characters, for logs."""
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 3] + "..."


def _log(node: str, msg: str, *args, level: int = logging.INFO) -> dict:
    """Write one step to the Python log AND return it as a state update for `log`.

    Usage in a node: return {..., **_log("buy", "items=%s", items)}
    """
    text = msg % args if args else msg
    log.log(level, "%s: %s", node, text)
    return {"log": [f"{datetime.now():%H:%M:%S} {node}: {text}"]}


class GraphState(TypedDict, total=False):
    user_id: str
    text: str
    request_type: RequestType
    reply: str
    order: dict | None  # the order: BuyRequest after validate_order, PricedOrder after calculate_price
    extraction: dict | None  # Extraction.model_dump(): the LLM's output, not validated yet
    catalog: list[dict] | None  # products the extraction was made with (validated against the same)
    info_pieces: list[str] | None  # add_info: the split pieces, waiting for their headings
    info_params: dict | None       # add_info: the split parameters used (SplitParams)
    info_texts: list[str] | None   # add_info: full texts (heading + piece), waiting for add_info_save
    info_metadatas: list[dict] | None  # add_info: their metadata (nodes/add_info_structure.py to_records)
    history: list[BaseMessage]  # the last Discord messages before this one (HumanMessage / AIMessage), for buy / add_stock
    product_extraction: dict | None  # add_product: NewProduct.model_dump(), the AI's output, not checked yet
    new_product: dict | None   # add_product: the checked product waiting for Confirm
    product_note: str | None   # add_product: e.g. a very similar product already exists
    product_problems: list[str] | None  # add_product: what is missing / wrong on the card (no Confirm until fixed)
    product_texts: list[str]   # add_product: what the admin wrote in this flow (written vs guessed)
    previous_orders: list[dict]  # the orders replaced by each change, oldest first (for undo)
    answer: str         # the customer's answer to the confirmation question
    answer_intent: AnswerIntent  # what that answer means: confirm / cancel / change / other
    # What each node did, in order. operator.add: every node's {"log": [...]} is appended
    # to the list instead of replacing it. Saved with the conversation by the checkpointer.
    log: Annotated[list[str], operator.add]


# ---------- nodes ----------

def classify_node(state: GraphState) -> GraphState:
    request_type = classify_request(state["text"], state.get("history")).request_type
    return {"request_type": request_type, **_log("classify", "user=%s -> %s", state["user_id"], request_type)}


def _order_lines(order: BuyRequest) -> str:
    """The order for the customer; with prices and the total once calculate_price has run."""
    if not isinstance(order, PricedOrder):
        return "\n".join(f"- {item.quantity:g} x {item.product_name}" for item in order.items)
    lines = []
    for item in order.items:
        amount = f"{item.quantity:g} kg" if item.price_unit == "kg" else f"{item.quantity:g} x"
        size = f" ({item.container} of {item.container_size})" if item.container_size else ""
        lines.append(f"- {amount} {item.product_name}{size}: {item.unit_price:.2f} NIS / {item.price_unit}"
                     f" = {item.line_total:.2f} NIS")
    lines.append(f"Total: {order.total:.2f} NIS")
    return "\n".join(lines)


async def buy_node(state: GraphState) -> GraphState:
    """Step 1: the LLM structures the order (not checked yet)."""
    catalog = await load_catalog()
    extraction = await structure_buy_request(state["text"], catalog, history=state.get("history"))
    # order=None: a new order, not a correction
    return {
        "extraction": extraction.model_dump(), "catalog": list(catalog.values()), "order": None,
        **_log("buy", "user=%s extracted=%s", state["user_id"],
               [(i.product_id, i.amount, i.unit_word) for i in extraction.items]),
    }


def validate_order_node(state: GraphState) -> Command:
    """Step 2: code checks the LLM's output (real products, quantities in containers)."""
    catalog = {p["id"]: p for p in state["catalog"]}
    order = validate_buy_request(Extraction.model_validate(state["extraction"]), catalog)
    done = {
        "extraction": None,
        **_log("validate_order", "user=%s items=%s unclear=%s", state["user_id"],
               [(i.product_id, i.quantity) for i in order.items], _short(order.unclear or "-")),
    }

    if state.get("order"):  # a correction to an order that is waiting for confirmation
        if not order.items:  # couldn't understand the change: keep the old order and ask again
            current = BuyRequest.model_validate(state["order"])
            note = order.unclear or "I didn't understand the change."
            order = current.model_copy(update={"unclear": f"{note} Your order is still as below."})
        else:  # the change worked: remember the order it replaces, for undo
            done["previous_orders"] = [*state.get("previous_orders", []), state["order"]]
    elif not order.items:  # a new order with nothing we could use
        reply = order.unclear or "Sorry, I couldn't find any products in your message."
        return Command(goto=END, update={**done, "catalog": None, "reply": reply})

    return Command(goto="calculate_price", update={**done, "order": order.model_dump()})


def calculate_price_node(state: GraphState) -> GraphState:
    """Step 3: the price of every product and the total, from the catalog (nodes/order_price.py).
    Then confirm_order shows it to the customer."""
    catalog = {p["id"]: p for p in state["catalog"]}
    order = price_order(BuyRequest.model_validate(state["order"]), catalog)
    return {
        "order": order.model_dump(), "catalog": None,
        **_log("calculate_price", "user=%s lines=%s total=%.2f", state["user_id"],
               [(i.product_id, i.line_total) for i in order.items], order.total),
    }


def confirm_order_node(state: GraphState) -> GraphState:
    """Human in the loop: show the order and pause until the customer answers.

    Only the interrupt lives here: on resume LangGraph runs this node again from the start,
    so it must stay cheap and without side effects (no LLM calls).
    """
    order = PricedOrder.model_validate(state["order"])
    question = f"Your order:\n{_order_lines(order)}"
    if order.unclear:
        question += f"\n\n{order.unclear}"
    question += (
        "\n\nWhat would you like to do?\n"
        "- Continue with the order as it is (reply 'continue')\n"
        "- Add or change something (write what, e.g. 'add 2 hummus')\n"
        "- Cancel the order (reply 'cancel')"
    )

    return {"answer": interrupt(question)}


async def classify_answer_node(state: GraphState) -> GraphState:
    """The LLM decides what the customer's answer means (nodes/answer_classification.py)."""
    order = PricedOrder.model_validate(state["order"])
    intent = await classify_answer(state["answer"], _order_lines(order), state.get("history"))
    return {"answer_intent": intent, **_log("classify_answer", "user=%s answer=%r -> %s",
                                            state["user_id"], _short(state["answer"]), intent)}


def cancel_order_node(state: GraphState) -> GraphState:
    return {"reply": "Order cancelled.", "order": None, **_log("cancel_order", "user=%s", state["user_id"])}


async def change_order_node(state: GraphState) -> GraphState:
    """A correction: the LLM gets the current order + the change; validate_order checks the result."""
    order = BuyRequest.model_validate(state["order"])
    catalog = await load_catalog()
    extraction = await structure_buy_request(state["answer"], catalog, current=order, history=state.get("history"))
    return {
        "extraction": extraction.model_dump(), "catalog": list(catalog.values()),
        **_log("change_order", "user=%s change=%r extracted=%s", state["user_id"], _short(state["answer"]),
               [(i.product_id, i.amount, i.unit_word) for i in extraction.items]),
    }


def undo_change_node(state: GraphState) -> GraphState:
    """'I was wrong, go back': the order as it was before the last change, from previous_orders
    (code, no LLM). confirm_order then shows it again."""
    previous = state.get("previous_orders") or []
    if not previous:
        order = PricedOrder.model_validate(state["order"])
        note = "There's nothing to undo: you haven't changed the order yet."
        return {"order": order.model_copy(update={"unclear": note}).model_dump(),
                **_log("undo_change", "user=%s nothing to undo", state["user_id"])}
    order = PricedOrder.model_validate(previous[-1])
    return {
        "order": order.model_copy(update={"unclear": "I undid your last change."}).model_dump(),
        "previous_orders": previous[:-1],
        **_log("undo_change", "user=%s back to %s", state["user_id"],
               [(i.product_id, i.quantity) for i in order.items]),
    }


def answer_other_node(state: GraphState) -> GraphState:
    """The answer wasn't about the order: drop the order and handle the message as a new request.

    The message becomes `text`, and the graph goes back to classify (like a new message).
    """
    return {
        "text": state["answer"], "order": None,
        **_log("answer_other", "user=%s dropped the waiting order, new request %r",
               state["user_id"], _short(state["answer"])),
    }


def confirm_buy_node(state: GraphState) -> GraphState:
    """The order is final: the customer clicked Pay. Removes the items from the stock
    (nodes/confirm_buy.py); if something ran out meanwhile, nothing is taken."""
    try:
        order = confirm_buy(PricedOrder.model_validate(state["order"]))
    except OutOfStockError as e:
        return {"reply": str(e), "order": None,
                **_log("confirm_buy", "user=%s out of stock: %s", state["user_id"], e, level=logging.WARNING)}
    return {
        "reply": f"Order confirmed:\n{_order_lines(order)}", "order": None,
        **_log("confirm_buy", "user=%s items=%s total=%.2f", state["user_id"],
               [(i.product_id, i.quantity) for i in order.items], order.total),
    }


async def add_stock_node(state: GraphState) -> GraphState:
    """add_stock step 1: the LLM structures what the staff member received (like buy_node)."""
    catalog = await load_catalog()
    extraction = await structure_stock_request(state["text"], catalog, history=state.get("history"))
    return {
        "extraction": extraction.model_dump(), "catalog": list(catalog.values()), "order": None,
        **_log("add_stock", "user=%s extracted=%s", state["user_id"],
               [(i.product_id, i.amount, i.unit_word) for i in extraction.items]),
    }


def validate_stock_node(state: GraphState) -> Command:
    """add_stock step 2: the same checks as validate_order, without the 'enough in stock' check."""
    catalog = {p["id"]: p for p in state["catalog"]}
    order = validate_buy_request(Extraction.model_validate(state["extraction"]), catalog, check_stock=False)
    done = {
        "extraction": None, "catalog": None,
        **_log("validate_stock", "user=%s items=%s unclear=%s", state["user_id"],
               [(i.product_id, i.quantity) for i in order.items], _short(order.unclear or "-")),
    }
    if not order.items:
        reply = order.unclear or "Sorry, I couldn't find any products to add in your message."
        return Command(goto=END, update={**done, "reply": reply})
    return Command(goto="stock_confirm", update={**done, "order": order.model_dump()})


def add_stock_done_node(state: GraphState) -> GraphState:
    """add_stock last step (the opposite of confirm_buy): adds the items to the stock."""
    order = confirm_add_stock(BuyRequest.model_validate(state["order"]))
    return {
        "reply": f"Added to the stock:\n{stock_lines(order)}", "order": None,
        **_log("add_stock_done", "user=%s items=%s", state["user_id"],
               [(i.product_id, i.quantity) for i in order.items]),
    }


async def add_info_node(state: GraphState) -> Command:
    """add_info step 1: the LLM cleans the admin's info and splits it with the chunking API's
    /split tool (nodes/add_info_structure.py split_info)."""
    try:
        pieces, params = await split_info(state["text"])
    except httpx.HTTPError as e:
        return Command(goto=END, update={
            "reply": "Sorry, I couldn't save that: the chunking service isn't available.",
            **_log("add_info", "user=%s chunking API error: %s", state["user_id"], e, level=logging.ERROR)})
    if not pieces:
        return Command(goto=END, update={
            "reply": "I couldn't find any information to save in your message.",
            **_log("add_info", "user=%s nothing to save", state["user_id"])})
    return Command(goto="add_info_simplify", update={
        "info_pieces": pieces, "info_params": params.model_dump(),
        **_log("add_info", "user=%s pieces=%d params=%s", state["user_id"], len(pieces),
               params.model_dump(exclude_defaults=True)),
    })


async def add_info_simplify_node(state: GraphState) -> Command:
    """add_info step 2: the LLM rewrites every piece as short, simple statements
    (nodes/add_info_structure.py simplify_info; no tools, no DB). No store facts left -> END."""
    pieces = await simplify_info(state["info_pieces"])
    log = _log("add_info_simplify", "user=%s pieces=%s", state["user_id"], [_short(p, 40) for p in pieces])
    if not pieces:
        return Command(goto=END, update={
            "reply": "I couldn't find any store information to save in your message.",
            "info_pieces": None, "info_params": None, **log})
    return Command(goto="add_info_heading", update={"info_pieces": pieces, **log})


async def add_info_heading_node(state: GraphState) -> GraphState:
    """add_info step 3: the LLM gives every piece a heading (its tool only READS the vector DB).
    Returns the full texts (heading + piece) and their metadata, for add_info_save."""
    pieces = state["info_pieces"]
    headings = await heading_info(pieces)
    texts, metadatas = to_records(pieces, headings, SplitParams(**state["info_params"]), state["user_id"])
    return {
        "info_texts": texts, "info_metadatas": metadatas, "info_pieces": None, "info_params": None,
        **_log("add_info_heading", "user=%s headings=%s", state["user_id"], headings),
    }


async def add_info_save_node(state: GraphState) -> GraphState:
    """add_info step 4: the code - not the LLM - adds the texts and metadata to the vector DB."""
    texts, metadatas = state["info_texts"], state["info_metadatas"]
    await asyncio.to_thread(db.add_reference, texts, metadatas)
    lines = "\n".join(f"- [{m['headings']}] {m['chunk']}" for m in metadatas)
    return {
        "reply": f"Saved:\n{lines}", "info_texts": None, "info_metadatas": None,
        **_log("add_info_save", "user=%s saved=%s", state["user_id"], [m["chunk_id"] for m in metadatas]),
    }


def get_info_node(state: GraphState) -> GraphState:
    reply = respone_get_info(state["text"])
    return {"reply": reply, **_log("get_info", "user=%s reply=%r", state["user_id"], _short(reply))}


async def stock_question_node(state: GraphState) -> GraphState:
    reply = await answer_stock_question(state["text"])
    return {"reply": reply, **_log("stock_question", "user=%s reply=%r", state["user_id"], _short(reply))}


def _extracted(new: NewProduct) -> dict:
    return new.model_dump(exclude={"admin_text"})


async def add_product_node(state: GraphState) -> GraphState:
    """add_product step 1 (AI): read the new product's details, guessing category and packaging
    (nodes/add_product.py). Not checked yet."""
    new = await structure_new_product(state["text"], state.get("history"))
    return {
        "product_extraction": new.model_dump(), "new_product": None, "product_texts": [state["text"]],
        **_log("add_product", "user=%s extracted=%s", state["user_id"], _extracted(new)),
    }


async def classify_product_answer_node(state: GraphState) -> Command:
    """The admin's typed answer to the product card, like an order's answer (nodes/answer_classification.py):
    'no' / 'forget it' -> cancel, 'yes' -> confirm (only when complete), 'price 5' -> change,
    a question or a new request -> other (the card is dropped, the message handled as new)."""
    card, problems = state["new_product"], state.get("product_problems") or []
    intent = await classify_answer(state["answer"], product_card(card, problems), state.get("history"))
    log = _log("classify_product_answer", "user=%s answer=%r -> %s", state["user_id"], _short(state["answer"]), intent)
    if intent == "cancel":
        return Command(goto="cancel_product", update=log)
    if intent == "confirm":
        # not complete yet: show the card again (it says what is missing)
        return Command(goto="product_confirm" if problems else "add_product_done", update=log)
    if intent == "other":
        return Command(goto="answer_other", update={**log, "new_product": None})
    return Command(goto="change_product", update=log)  # change (undo: also read as a change to the card)


async def change_product_node(state: GraphState) -> GraphState:
    """A typed change to the product card ('price 4.90', 'category snacks'): the AI gets the card +
    the change and returns the whole card; validate_product checks it again."""
    new = await structure_new_product(state["answer"], state.get("history"), current=state["new_product"],
                                      admin_texts=state.get("product_texts"))
    return {
        "product_extraction": new.model_dump(), "product_texts": [*state.get("product_texts", []), state["answer"]],
        **_log("change_product", "user=%s change=%r extracted=%s", state["user_id"], _short(state["answer"]),
               _extracted(new)),
    }


async def validate_product_node(state: GraphState) -> Command:
    """add_product step 2 (code): the card and all its problems -> product_confirm (the card).
    Only a message without any product name ends the run with a question."""
    new = NewProduct.model_validate(state["product_extraction"])
    card, problems, note = await asyncio.to_thread(validate_new_product, new)
    done = {
        "product_extraction": None,
        **_log("validate_product", "user=%s card=%s problems=%s", state["user_id"],
               card and {k: v for k, v in card.items() if k != "guessed"}, [_short(p, 40) for p in problems]),
    }
    if card is None:
        if state.get("new_product"):  # a change without a name: keep the card, ask again
            return Command(goto="product_confirm", update=done)
        return Command(goto=END, update={**done, "reply": problems[0]})
    return Command(goto="product_confirm", update={
        **done, "new_product": card, "product_problems": problems, "product_note": note or None})


async def add_product_done_node(state: GraphState) -> GraphState:
    draft = state["new_product"]
    try:
        await save_new_product(draft)
    except ValueError as e:  # the same name was added meanwhile
        return {"reply": str(e), "new_product": None,
                **_log("add_product_done", "user=%s failed: %s", state["user_id"], e)}
    return {
        "reply": f"Added the new product:\n{product_summary(draft)}", "new_product": None,
        **_log("add_product_done", "user=%s added %r", state["user_id"], draft["name"]),
    }


def cancel_product_node(state: GraphState) -> GraphState:
    return {"reply": "Cancelled: the product was not added.", "new_product": None,
            **_log("cancel_product", "user=%s", state["user_id"])}


def deny_node(state: GraphState) -> GraphState:
    return {
        "reply": "Sorry, only staff admins can do that.",
        **_log("deny", "user=%s is not an admin (request %s)", state["user_id"], state.get("request_type"),
               level=logging.WARNING),
    }


# ---------- graph ----------

HANDLERS = ("buy", "add_stock", "add_product", "add_info", "get_info", "stock_question", "deny")
# Handlers that end the run directly (buy goes on to validate_order)
SIMPLE_HANDLERS = ("get_info", "stock_question", "deny")


def build_graph() -> StateGraph:
    graph = StateGraph(GraphState)

    graph.add_node("classify", classify_node)
    graph.add_node("buy", buy_node)
    graph.add_node("validate_order", validate_order_node, destinations=("calculate_price", END))
    graph.add_node("calculate_price", calculate_price_node)
    graph.add_node("confirm_order", confirm_order_node)
    graph.add_node("classify_answer", classify_answer_node)
    graph.add_node("cancel_order", cancel_order_node)
    graph.add_node("change_order", change_order_node)
    graph.add_node("undo_change", undo_change_node)
    graph.add_node("answer_other", answer_other_node)
    graph.add_node("payment", payment_node, destinations=("confirm_buy", "cancel_order", "payment"))
    graph.add_node("confirm_buy", confirm_buy_node)
    graph.add_node("add_stock", add_stock_node)
    graph.add_node("validate_stock", validate_stock_node, destinations=("stock_confirm", END))
    graph.add_node("stock_confirm", stock_confirm_node, destinations=("add_stock_done", "cancel_order", "stock_confirm"))
    graph.add_node("add_stock_done", add_stock_done_node)
    graph.add_node("add_product", add_product_node)
    graph.add_node("validate_product", validate_product_node, destinations=("product_confirm", END))
    graph.add_node("product_confirm", product_confirm_node,
                   destinations=("add_product_done", "cancel_product", "classify_product_answer", "product_confirm"))
    graph.add_node("classify_product_answer", classify_product_answer_node,
                   destinations=("add_product_done", "cancel_product", "change_product", "product_confirm", "answer_other"))
    graph.add_node("change_product", change_product_node)
    graph.add_node("add_product_done", add_product_done_node)
    graph.add_node("cancel_product", cancel_product_node)
    graph.add_node("add_info", add_info_node, destinations=("add_info_simplify", END))
    graph.add_node("add_info_simplify", add_info_simplify_node, destinations=("add_info_heading", END))
    graph.add_node("add_info_heading", add_info_heading_node)
    graph.add_node("add_info_save", add_info_save_node)
    graph.add_edge("add_info_heading", "add_info_save")
    graph.add_edge("add_info_save", END)
    graph.add_node("get_info", get_info_node)
    graph.add_node("stock_question", stock_question_node)
    graph.add_node("deny", deny_node)

    graph.add_edge(START, "classify")
    # router_auth returns the next node: the request type, or "deny" for non-admins
    graph.add_conditional_edges("classify", router_auth, list(HANDLERS))
    for node in SIMPLE_HANDLERS:
        graph.add_edge(node, END)
    graph.add_edge("buy", "validate_order")
    graph.add_edge("calculate_price", "confirm_order")  # always ask the customer
    graph.add_edge("confirm_order", "classify_answer")
    # route_answer returns the next node for the answer's intent
    graph.add_conditional_edges("classify_answer", route_answer, list(ANSWER_ROUTES.values()))
    graph.add_edge("cancel_order", END)
    graph.add_edge("change_order", "validate_order")
    graph.add_edge("undo_change", "confirm_order")
    graph.add_edge("answer_other", "classify")  # start over with the new message
    graph.add_edge("confirm_buy", END)
    graph.add_edge("add_stock", "validate_stock")
    graph.add_edge("add_stock_done", END)
    graph.add_edge("add_product", "validate_product")
    graph.add_edge("change_product", "validate_product")
    graph.add_edge("add_product_done", END)
    graph.add_edge("cancel_product", END)

    return graph


app_graph = None  # compiled at startup by init_graph(), once the checkpointer is open


def init_graph(checkpointer: BaseCheckpointSaver) -> None:
    global app_graph
    app_graph = build_graph().compile(checkpointer=checkpointer)


def _new_interaction_id() -> str:
    return uuid.uuid4().hex


async def run_graph(
    user_id: str | int,
    text: str | dict,
    channel_id: str | int | None = None,
    interaction_id: str | None = None,
    history: list[BaseMessage] | None = None,
) -> str | dict:
    """Run the flow for one message and return the reply text.

    When the graph pauses, returns the interrupt value instead, with the interaction id added
    (payment_node gives {"question": ..., "buttons": [...], "interaction_id": ...}).
    text may be {"button": "pay"|"cancel"}: a button click, which resumes the paused graph.

    Interactions: every graph run gets its own interaction id, generated when the run starts
    (thread_id = channel:user:interaction). A typed message continues the customer's active
    interaction while it is paused; once the graph ends, the next message starts a new one.
    A button click passes interaction_id (from its custom_id) to resume exactly that one.
    """
    if app_graph is None:
        raise RuntimeError("Graph not initialised: call init_graph(checkpointer) at startup.")

    base = f"{channel_id}:{user_id}" if channel_id is not None else str(user_id)
    # the customer's active interaction is kept in Redis (database/interaction_store.py)
    iid = interaction_id or await interaction_store.get_active(base)

    resume = False
    if iid:
        config = {"configurable": {"thread_id": f"{base}:{iid}"}}
        resume = bool((await app_graph.aget_state(config)).interrupts)
    if not resume:
        if isinstance(text, dict):  # a button click, but that interaction is no longer waiting
            return "This order is no longer waiting for an answer."
        iid = _new_interaction_id()  # a new graph run: a new interaction
    thread_id = f"{base}:{iid}"
    config = {"configurable": {"thread_id": thread_id}}

    start = time.perf_counter()
    log.info("run %s: thread=%s text=%r", "resume" if resume else "start", thread_id, _short(text))
    try:
        if resume:
            # a typed answer brings fresh history (e.g. the order before the last change, for 'undo')
            resume_cmd = Command(resume=text, update={"history": history}) if history else Command(resume=text)
            result = await app_graph.ainvoke(resume_cmd, config)
        else:
            result = await app_graph.ainvoke(
                {"user_id": str(user_id), "text": text, "history": history or []}, config)
    except Exception:
        log.exception("run failed: thread=%s after %.1fs", thread_id, time.perf_counter() - start)
        raise

    elapsed = time.perf_counter() - start
    if result.get("__interrupt__"):  # paused again: the question for the customer
        log.info("run paused (waiting for the customer): thread=%s in %.1fs", thread_id, elapsed)
        await interaction_store.set_active(base, iid)
        value = result["__interrupt__"][0].value
        return {**value, "interaction_id": iid} if isinstance(value, dict) else value
    log.info("run done: thread=%s in %.1fs reply=%r", thread_id, elapsed, _short(result["reply"]))
    await interaction_store.clear_active(base, iid)  # the run ended: the next message starts a new one
    return result["reply"]
