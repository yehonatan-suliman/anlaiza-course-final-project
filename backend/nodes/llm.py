"""The one local model (Ollama) every AI step uses, and what all prompts share."""
from langchain_core.prompts import MessagesPlaceholder
from langchain_ollama import ChatOllama
from my_init import settings

llm = ChatOllama(model=settings.llm_model, base_url=settings.ollama_base_url, temperature=0)

# Earlier Discord messages (HumanMessage / AIMessage), only to understand the current message
HISTORY = MessagesPlaceholder("history", optional=True)


def structured(schema, prompt=None):
    """The model answering as a validated `schema` object (after `prompt`, when given).
    One retry: a small local model occasionally returns output that doesn't match the schema."""
    model = llm.with_structured_output(schema)
    return (prompt | model if prompt is not None else model).with_retry(stop_after_attempt=2)


async def agent_answer(result: dict, schema, request: str):
    """An agent's final answer as `schema`. The local model often answers in plain text instead:
    then one more model call writes that text as `schema` (`request` says what it is)."""
    return result.get("structured_response") or await structured(schema).ainvoke(
        f"{request}\n{result['messages'][-1].content}")
