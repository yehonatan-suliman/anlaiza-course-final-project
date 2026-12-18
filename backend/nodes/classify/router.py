"""Routing helpers (conditional edges) for the graph: incoming requests and order answers."""
from database.models import Staff
from database.sql_db import SessionLocal
from sqlalchemy import select

ADMIN_ROLE = "admin"

# Request types only admins may perform
ADMIN_ONLY = {"add_stock", "add_product", "add_info"}


def is_admin(user_id: str | int) -> bool:
    """Return True if the user is in the staff table with the admin role."""
    with SessionLocal() as session:
        role = session.scalar(select(Staff.role).where(Staff.user_id == str(user_id)))
    return role == ADMIN_ROLE


def router_auth(state: dict) -> str:
    """Conditional edge: name of the next node in the graph.

    Non-admins asking for add_stock / add_product / add_info go to "deny";
    everything else goes to the node named after the request type.
    """
    request_type = state["request_type"]
    if request_type in ADMIN_ONLY and not is_admin(state["user_id"]):
        return "deny"
    return request_type


# The customer's answer to "Your order: ... confirm?": intent -> next node
ANSWER_ROUTES: dict[str, str] = {
    "confirm": "payment",  # second confirmation: the Pay button (nodes/buy/pay.py)
    "cancel": "cancel",
    "change": "change_order",
    "undo": "undo_change",  # back to the order before the last change (code, no LLM)
    "other": "answer_other",
}


def route_answer(state: dict) -> str:
    """Conditional edge after classify_answer: the node for the answer's intent."""
    return ANSWER_ROUTES[state["answer_intent"]]
