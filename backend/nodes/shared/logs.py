"""Logging for graph steps: one line in the Python log and one in the conversation's own log."""
import logging
from datetime import datetime

log = logging.getLogger("graph")


def short(text, n: int = 80) -> str:
    """One line, at most n characters, for logs."""
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 3] + "..."


def log_step(node: str, msg: str, *args, level: int = logging.INFO) -> dict:
    """Record one step: write it to the Python log and return it as a state update for `log`.

    Usage in a node: return {..., **log_step("buy", "items=%s", items)}
    """
    text = msg % args if args else msg
    log.log(level, "%s: %s", node, text)
    return {"log": [f"{datetime.now():%H:%M:%S} {node}: {text}"]}
