"""What the graph remembers during one conversation (saved by the checkpointer while it is paused)."""
import operator
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from nodes.classify.answer import AnswerIntent
from nodes.classify.request import RequestType


class GraphState(TypedDict, total=False):
    user_id: str
    text: str
    request_type: RequestType
    reply: str
    history: list[BaseMessage]  # the last Discord messages before this one (HumanMessage / AIMessage)
    answer: str                 # the user's answer to a paused question (order, product card)
    answer_intent: AnswerIntent  # what that answer means: confirm / cancel / change / undo / other

    # buy / add_stock
    order: dict | None  # the order: BuyRequest after validate_order, PricedOrder after calculate_price
    extraction: dict | None  # Extraction.model_dump(): the AI's output, not validated yet
    catalog: list[dict] | None  # products the extraction was made with (validated against the same)
    previous_orders: list[dict]  # the orders replaced by each change, oldest first (for undo)

    # add_product
    product_extraction: dict | None  # NewProduct.model_dump(), the AI's output, not checked yet
    new_product: dict | None   # the product card waiting for Confirm
    product_note: str | None   # e.g. a very similar product already exists
    product_problems: list[str] | None  # what is missing / wrong on the card (no Confirm until fixed)
    product_texts: list[str]   # what the admin wrote in this flow (written vs guessed)

    # add_info
    info_pieces: list[str] | None  # the split pieces, waiting for their headings
    info_params: dict | None       # the split parameters used (SplitParams)
    info_texts: list[str] | None   # full texts (heading + piece), waiting for add_info_save
    info_metadatas: list[dict] | None  # their metadata (nodes/add_info/records.py)

    # What each node did, in order. operator.add: every node's {"log": [...]} is appended
    # to the list instead of replacing it. Saved with the conversation by the checkpointer.
    log: Annotated[list[str], operator.add]
