"""The add_info flow's graph nodes (admins): new store information -> the store's knowledge base.

add_info (split, chunking API tool) -> add_info_simplify -> add_info_heading -> add_info_save -> END
The AI never changes the database: the last node (code) saves the result.
"""
import asyncio
import logging

import httpx
from database.vector_db import db
from graph.state import GraphState
from langgraph.graph import END
from langgraph.types import Command
from nodes.add_info.headings import heading_info
from nodes.add_info.records import saved_lines, to_records
from nodes.add_info.simplify import simplify_info
from nodes.add_info.split import SplitParams, split_info
from nodes.shared.logs import log_step, short


def _stop(reply: str, update: dict) -> Command:
    """End the flow with a reply (nothing is saved)."""
    return Command(goto=END, update={**update, "reply": reply})


async def add_info_node(state: GraphState) -> Command:
    """Step 1: the AI drops the request words and splits the info with the chunking API's /split tool."""
    try:
        pieces, params = await split_info(state["text"])
    except httpx.HTTPError as e:
        return _stop("Sorry, I couldn't save that: the chunking service isn't available.",
                     log_step("add_info", "user=%s chunking API error: %s", state["user_id"], e, level=logging.ERROR))
    if not pieces:
        return _stop("I couldn't find any information to save in your message.",
                     log_step("add_info", "user=%s nothing to save", state["user_id"]))
    return Command(goto="add_info_simplify", update={
        "info_pieces": pieces, "info_params": params.model_dump(),
        **log_step("add_info", "user=%s pieces=%d params=%s", state["user_id"], len(pieces),
                   params.model_dump(exclude_defaults=True)),
    })


async def add_info_simplify_node(state: GraphState) -> Command:
    """Step 2: the AI rewrites every piece as short, simple statements. No store facts left -> END."""
    pieces = await simplify_info(state["info_pieces"])
    log = log_step("add_info_simplify", "user=%s pieces=%s", state["user_id"], [short(p, 40) for p in pieces])
    if not pieces:
        return _stop("I couldn't find any store information to save in your message.",
                     {**log, "info_pieces": None, "info_params": None})
    return Command(goto="add_info_heading", update={"info_pieces": pieces, **log})


async def add_info_heading_node(state: GraphState) -> GraphState:
    """Step 3: the AI gives every piece a heading (its tool only READS the vector DB).
    Returns the full texts (heading + piece) and their metadata, for add_info_save."""
    pieces = state["info_pieces"]
    headings = await heading_info(pieces)
    texts, metadatas = to_records(pieces, headings, SplitParams(**state["info_params"]), state["user_id"])
    return {
        "info_texts": texts, "info_metadatas": metadatas, "info_pieces": None, "info_params": None,
        **log_step("add_info_heading", "user=%s headings=%s", state["user_id"], headings),
    }


async def add_info_save_node(state: GraphState) -> GraphState:
    """Step 4: the code - not the AI - adds the texts and metadata to the vector DB."""
    metadatas = state["info_metadatas"]
    await asyncio.to_thread(db.add_reference, state["info_texts"], metadatas)
    return {
        "reply": f"Saved:\n{saved_lines(metadatas)}", "info_texts": None, "info_metadatas": None,
        **log_step("add_info_save", "user=%s saved=%s", state["user_id"], [m["chunk_id"] for m in metadatas]),
    }
