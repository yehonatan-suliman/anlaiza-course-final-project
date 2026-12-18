"""Discord buttons in the graph: a node pauses with interrupt({"question": ..., "buttons": [...]});
the bot shows the buttons, and a click resumes the graph with {"button": "<name>"}."""
from langgraph.types import Command, interrupt


def clicked(answer) -> str | None:
    """The button the user clicked, or None when they typed a message instead."""
    return answer.get("button") if isinstance(answer, dict) else None


def ask_with_buttons(question: str, routes: dict[str, str], node: str) -> Command:
    """Pause with one button per key of `routes` (button -> next node). A typed message instead of a
    click goes back to `node`, which shows the buttons again. No side effects: the node is re-run on resume."""
    answer = interrupt({"question": question, "buttons": list(routes)})
    return Command(goto=routes.get(clicked(answer), node))
