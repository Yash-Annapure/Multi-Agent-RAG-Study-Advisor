"""MCP server exposing the supervisor as one tool, ask_advisor (stdio transport).

Start the A2A agents first (python a2a_server.py); the README has the Claude Desktop config.
MCP connects the client to the tool; A2A connects the supervisor to the agents.
"""

import asyncio
import contextlib
import sys

from mcp.server import MCPServer

import supervisor

mcp = MCPServer("study-advisor")


@mcp.tool()
async def ask_advisor(question: str) -> dict:
    """Answer a question about the ADSAI study program (curriculum, academic calendar,
    internship FAQ, internship process) from the official PDFs, with page sources."""
    # stdout is the MCP channel, so prints (e.g. "Loading LLM") go to stderr. supervisor.ask
    # runs its own event loop for the A2A calls, so it runs in a thread, off this one.
    with contextlib.redirect_stdout(sys.stderr):
        result = await asyncio.to_thread(supervisor.ask, question)
    return {
        "answer": result["answer"],
        "agents": [c["agent"] for c in result["calls"]],
        "sources": {c["agent"]: c["sources"] for c in result["calls"]},
    }


if __name__ == "__main__":
    mcp.run()
