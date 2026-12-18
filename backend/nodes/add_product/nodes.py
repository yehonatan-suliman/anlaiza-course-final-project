"""The add_product flow's graph nodes (admins). The product card works like a cart: the admin
changes it by writing, and confirms it.

add_product (AI reads, guesses category / packaging) -> validate_product (code checks)
  -> product_confirm (the card; pauses)
        Confirm button (only when nothing is missing or wrong) -> add_product_done -> END
        Cancel button -> cancel -> END
        typed text -> classify_product_answer (AI, like an order's answer):
            change -> change_product (AI: card + change) -> validate_product -> product_confirm
            confirm -> add_product_done (or the card again, while something is missing)
            cancel -> cancel;  other (a question, a new request) -> answer_other -> classify
"""
import asyncio

from graph.state import GraphState
from langgraph.graph import END
from langgraph.types import Command, interrupt
from nodes.add_product.card import product_card, product_summary
from nodes.add_product.checks import validate_new_product
from nodes.add_product.models import NewProduct
from nodes.add_product.read import structure_new_product
from nodes.add_product.save import save_new_product
from nodes.classify.answer import AnswerIntent, classify_answer
from nodes.shared.buttons import clicked
from nodes.shared.logs import log_step, short


def _read(new: NewProduct) -> dict:
    """What the AI read, for the log (without the admin's whole text)."""
    return new.model_dump(exclude={"admin_text"})


async def add_product_node(state: GraphState) -> GraphState:
    """The AI reads the new product, guessing the category and packaging. Not checked yet."""
    new = await structure_new_product(state["text"], state.get("history"))
    return {
        "product_extraction": new.model_dump(), "new_product": None, "product_texts": [state["text"]],
        **log_step("add_product", "user=%s extracted=%s", state["user_id"], _read(new)),
    }


async def change_product_node(state: GraphState) -> GraphState:
    """A typed change to the card ('price 4.90', 'category snacks'): the AI gets the card + the change
    and returns the whole card; validate_product checks it again."""
    texts = state.get("product_texts", [])
    new = await structure_new_product(state["answer"], state.get("history"), current=state["new_product"],
                                      admin_texts=texts)
    return {
        "product_extraction": new.model_dump(), "product_texts": [*texts, state["answer"]],
        **log_step("change_product", "user=%s change=%r extracted=%s", state["user_id"], short(state["answer"]),
                   _read(new)),
    }


async def validate_product_node(state: GraphState) -> Command:
    """Code checks: the card and all its problems -> product_confirm. Only a message without any
    product name ends the run with a question."""
    new = NewProduct.model_validate(state["product_extraction"])
    card, problems, note = await asyncio.to_thread(validate_new_product, new)
    done = {
        "product_extraction": None,
        **log_step("validate_product", "user=%s card=%s problems=%s", state["user_id"],
                   card and {k: v for k, v in card.items() if k != "guessed"}, [short(p, 40) for p in problems]),
    }
    if card is not None:
        return Command(goto="product_confirm", update={
            **done, "new_product": card, "product_problems": problems, "product_note": note or None})
    if state.get("new_product"):  # a change without a name: keep the card, ask again
        return Command(goto="product_confirm", update=done)
    return Command(goto=END, update={**done, "reply": problems[0]})


def product_confirm_node(state: GraphState) -> Command:
    """Show the card and pause. No side effects (re-run on resume). The buttons appear only when the
    product can be saved; while something is missing the admin just writes."""
    problems = state.get("product_problems") or []
    question = product_card(state["new_product"], problems, state.get("product_note") or "")
    answer = interrupt(question if problems else {"question": question, "buttons": ["confirm", "cancel"]})
    button = clicked(answer)
    if button is None:  # typed text: the AI reads it in the next node (no AI call in a pausing node)
        return Command(goto="classify_product_answer", update={"answer": answer})
    if button == "confirm" and not problems:
        return Command(goto="add_product_done")
    return Command(goto="cancel" if button == "cancel" else "product_confirm")


def _after_answer(intent: AnswerIntent, complete: bool) -> str:
    """The next node for the admin's answer to the card. 'confirm' while something is missing shows
    the card again (it says what is missing); 'undo' is read as a change to the card."""
    if intent == "confirm":
        return "add_product_done" if complete else "product_confirm"
    return {"cancel": "cancel", "other": "answer_other"}.get(intent, "change_product")


async def classify_product_answer_node(state: GraphState) -> Command:
    """The AI decides what the admin's typed answer means, like an order's answer: 'no' -> cancel,
    'yes' -> confirm, 'price 5' -> change, a question or a new request -> other."""
    problems = state.get("product_problems") or []
    intent = await classify_answer(state["answer"], product_card(state["new_product"], problems),
                                   state.get("history"), shown="product")
    return Command(goto=_after_answer(intent, complete=not problems), update=log_step(
        "classify_product_answer", "user=%s answer=%r -> %s", state["user_id"], short(state["answer"]), intent))


async def add_product_done_node(state: GraphState) -> GraphState:
    """Confirmed: save the product (code)."""
    card = state["new_product"]
    try:
        await save_new_product(card)
    except ValueError as e:  # the same name was added meanwhile
        return {"reply": str(e), "new_product": None,
                **log_step("add_product_done", "user=%s failed: %s", state["user_id"], e)}
    return {
        "reply": f"Added the new product:\n{product_summary(card)}", "new_product": None,
        **log_step("add_product_done", "user=%s added %r", state["user_id"], card["name"]),
    }
