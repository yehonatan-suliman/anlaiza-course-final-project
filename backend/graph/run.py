"""Running the graph for one Discord message: start a new interaction, or resume the paused one.

Interactions: every graph run gets its own interaction id, generated when the run starts
(thread_id = channel:user:interaction). A typed message continues the user's active interaction
while it is paused; once the graph ends, the next message starts a new one. A button click passes
interaction_id (from its custom_id) to resume exactly that one. The active interaction is kept in
Redis (database/interaction_store.py).
"""
import time
import uuid

from database import interaction_store
from graph.build import build_graph
from langchain_core.messages import BaseMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command
from nodes.shared.logs import log, short

NOT_WAITING = "This order is no longer waiting for an answer."

app_graph = None  # compiled at startup by init_graph(), once the checkpointer is open


def init_graph(checkpointer: BaseCheckpointSaver) -> None:
    global app_graph
    app_graph = build_graph().compile(checkpointer=checkpointer)


def _config(base: str, iid: str) -> dict:
    return {"configurable": {"thread_id": f"{base}:{iid}"}}


async def _is_paused(base: str, iid: str | None) -> bool:
    """Is this interaction waiting for the user's answer?"""
    return bool(iid) and bool((await app_graph.aget_state(_config(base, iid))).interrupts)


def _graph_input(user_id: str | int, text: str | dict, history: list[BaseMessage] | None, resume: bool):
    """What the graph is run with: the answer to the paused question, or a new message."""
    if not resume:
        return {"user_id": str(user_id), "text": text, "history": history or []}
    # a typed answer brings fresh history (e.g. the order before the last change, for 'undo')
    return Command(resume=text, update={"history": history}) if history else Command(resume=text)


async def _invoke(graph_input, config: dict, resume: bool) -> dict:
    """Run the graph, logging the start and failures."""
    thread_id = config["configurable"]["thread_id"]
    log.info("run %s: thread=%s", "resume" if resume else "start", thread_id)
    start = time.perf_counter()
    try:
        return await app_graph.ainvoke(graph_input, config)
    except Exception:
        log.exception("run failed: thread=%s after %.1fs", thread_id, time.perf_counter() - start)
        raise


async def _answer(result: dict, base: str, iid: str) -> str | dict:
    """The reply, or the paused question (a dict with buttons gets the interaction id). Records
    whether the interaction is still active."""
    if result.get("__interrupt__"):  # paused again: the question for the user
        log.info("run paused (waiting for the user): thread=%s:%s", base, iid)
        await interaction_store.set_active(base, iid)
        value = result["__interrupt__"][0].value
        return {**value, "interaction_id": iid} if isinstance(value, dict) else value
    log.info("run done: thread=%s:%s reply=%r", base, iid, short(result["reply"]))
    await interaction_store.clear_active(base, iid)  # the next message starts a new one
    return result["reply"]


async def run_graph(
    user_id: str | int,
    text: str | dict,
    channel_id: str | int | None = None,
    interaction_id: str | None = None,
    history: list[BaseMessage] | None = None,
) -> str | dict:
    """Run the flow for one message and return the reply text, or the question when it pauses
    ({"question": ..., "buttons": [...], "interaction_id": ...} for buttons).
    text may be {"button": "pay"|"cancel"|...}: a button click, which resumes the paused graph."""
    if app_graph is None:
        raise RuntimeError("Graph not initialised: call init_graph(checkpointer) at startup.")
    base = f"{channel_id}:{user_id}" if channel_id is not None else str(user_id)
    iid = interaction_id or await interaction_store.get_active(base)
    resume = await _is_paused(base, iid)
    if not resume:
        if isinstance(text, dict):  # a button click, but that interaction is no longer waiting
            return NOT_WAITING
        iid = uuid.uuid4().hex  # a new graph run: a new interaction
    start = time.perf_counter()
    result = await _invoke(_graph_input(user_id, text, history, resume), _config(base, iid), resume)
    log.info("run took %.1fs: thread=%s:%s", time.perf_counter() - start, base, iid)
    return await _answer(result, base, iid)
