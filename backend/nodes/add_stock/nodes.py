"""The add_stock flow's graph nodes (admins). The same understanding and checks as buying (without
the stock check), then a Confirm button, then the items are ADDED to the stock:

add_stock -> validate_stock -> stock_confirm (Confirm / Cancel buttons) -> add_stock_done | cancel
"""
from graph.state import GraphState
from langgraph.graph import END
from langgraph.types import Command
from nodes.add_stock.save import add_to_stock
from nodes.buy.lines import item_lines
from nodes.buy.models import BuyRequest
from nodes.buy.nodes import checked, understood
from nodes.buy.understand import structure_stock_request
from nodes.shared.buttons import ask_with_buttons
from nodes.shared.logs import log_step
from utils.mcp_tools import load_catalog


async def add_stock_node(state: GraphState) -> GraphState:
    """The AI understands what the staff member received (not checked yet)."""
    catalog = await load_catalog()
    extraction = await structure_stock_request(state["text"], catalog, history=state.get("history"))
    return {**understood("add_stock", state, extraction, catalog), "order": None}


def validate_stock_node(state: GraphState) -> Command:
    """The same checks as validate_order, without the 'enough in stock' check."""
    order, done = checked("validate_stock", state, check_stock=False)
    done["catalog"] = None
    if not order.items:
        reply = order.unclear or "Sorry, I couldn't find any products to add in your message."
        return Command(goto=END, update={**done, "reply": reply})
    return Command(goto="stock_confirm", update={**done, "order": order.model_dump()})


def stock_confirm_node(state: GraphState) -> Command:
    """Show what will be added and pause for Confirm / Cancel."""
    order = BuyRequest.model_validate(state["order"])
    notes = f"\n\n{order.unclear}" if order.unclear else ""
    question = f"Add to the stock:\n{item_lines(order)}{notes}"
    return ask_with_buttons(question, {"confirm": "add_stock_done", "cancel": "cancel"}, node="stock_confirm")


def add_stock_done_node(state: GraphState) -> GraphState:
    """Confirmed: add the items to the stock."""
    order = add_to_stock(BuyRequest.model_validate(state["order"]))
    return {
        "reply": f"Added to the stock:\n{item_lines(order)}", "order": None,
        **log_step("add_stock_done", "user=%s items=%s", state["user_id"], [(i.product_id, i.quantity) for i in order.items]),
    }
