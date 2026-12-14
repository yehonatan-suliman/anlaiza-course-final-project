"""Helpers for the store's MCP server (mcp_server/server.py, started over stdio per client).

- mcp_client(): a new client for the server.
- load_catalog(): all products, by id.
- get_mcp_tools(): turn the server's tools into LangChain tools (works with mcp>=2).
"""
import copy
import json
from typing import Any

from fastmcp import Client
from fastmcp.client.transports import PythonStdioTransport
from langchain_core.tools import BaseTool, StructuredTool

from my_init import ROOT_DIR, settings

MCP_SERVER = ROOT_DIR / "mcp_server" / "server.py"


def mcp_client() -> Client:
    """A client for the MCP server (`async with mcp_client() as client:`).

    With MCP_URL set (Docker: the mcp service), it connects over HTTP; otherwise it starts
    mcp_server/server.py as a subprocess over stdio.
    """
    if settings.mcp_url:
        return Client(settings.mcp_url)
    return Client(PythonStdioTransport(MCP_SERVER))


async def load_catalog() -> dict[int, dict]:
    """All products from the MCP server, by id."""
    async with mcp_client() as client:
        result = await client.call_tool("list_stock", {})
    data = result.structured_content or json.loads(result.content[0].text)
    if isinstance(data, dict):  # fastmcp wraps list results as {"result": [...]}
        data = data["result"]
    return {p["id"]: p for p in data}


async def get_mcp_tools(
    client: Client,
    exclude: set[str] | None = None,
    injected_args: dict[str, Any] | None = None,
) -> list[BaseTool]:
    """Wrap the MCP server's tools as LangChain tools.

    client: an already-connected fastmcp Client (use inside `async with client:`);
        the tools call through it, so they only work while it stays open.
    exclude: names of tools to leave out.
    injected_args: values the code fills in (e.g. user_id). They are removed from the
        schema the LLM sees and added to every call that accepts them.
    """
    injected_args = injected_args or {}
    tools: list[BaseTool] = []

    for mcp_tool in await client.list_tools():
        if exclude and mcp_tool.name in exclude:
            continue

        schema = copy.deepcopy(mcp_tool.input_schema)
        props = schema.get("properties", {})
        hidden = {k: v for k, v in injected_args.items() if k in props}
        for key in hidden:
            props.pop(key)
        if "required" in schema:
            schema["required"] = [r for r in schema["required"] if r not in hidden]

        tools.append(StructuredTool.from_function(
            coroutine=_make_caller(client, mcp_tool.name, hidden),
            name=mcp_tool.name,
            description=mcp_tool.description or mcp_tool.name,
            args_schema=schema,
        ))
    return tools


def _make_caller(client: Client, name: str, hidden: dict[str, Any]):
    async def call(**kwargs: Any) -> str:
        """Call the MCP tool; return its text, or the error so the agent can react."""
        try:
            result = await client.call_tool(name, {**kwargs, **hidden})
        except Exception as e:
            return f"Error: {e}"
        return "\n".join(block.text for block in result.content if hasattr(block, "text"))
    return call
