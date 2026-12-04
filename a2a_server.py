"""Serve the specialist agents over A2A, each as its own process.

    python a2a_server.py                   # start all four (ports from AGENT_URLS in config.py)
    python a2a_server.py --agent calendar  # start one

Each server publishes its Agent Card at /.well-known/agent-card.json and answers
A2A messages (JSON-RPC at /). A text message gets Agent.ask(): the answer as a text
part, the page sources as a data part. A {"probe": query} data part gets Agent.probe():
the best-matching passage only, with no LLM call; the supervisor plans from these.
"""

import argparse
import asyncio
import subprocess
import sys
from urllib.parse import urlparse

import uvicorn
from a2a.helpers import get_data_parts, new_data_part, new_message, new_text_part
from a2a.server.agent_execution import AgentExecutor
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    UnsupportedOperationError,
)
from starlette.applications import Starlette

from config import AGENT_URLS, AGENTS, LLM_BACKEND


class RagExecutor(AgentExecutor):
    def __init__(self, agent):
        self.agent = agent

    async def execute(self, context, event_queue):
        data = get_data_parts(context.message.parts)
        if data and isinstance(data[0], dict) and "probe" in data[0]:
            best = await asyncio.to_thread(self.agent.probe, data[0]["probe"])
            parts = [new_data_part({"best": best})]
        else:
            result = await asyncio.to_thread(self.agent.ask, context.get_user_input())
            parts = [new_text_part(result["answer"]), new_data_part({"sources": result["sources"]})]
        await event_queue.enqueue_event(new_message(parts))

    async def cancel(self, context, event_queue):
        raise UnsupportedOperationError("Answers are a single step; there is nothing to cancel.")


def agent_card(cfg, url):
    return AgentCard(
        name=cfg["name"],
        description=cfg["description"],
        version="1.0.0",
        supported_interfaces=[AgentInterface(url=url, protocol_binding="JSONRPC", protocol_version="1.0")],
        capabilities=AgentCapabilities(streaming=False),
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain", "application/json"],
        skills=[
            AgentSkill(
                id=cfg["name"],
                name=f"Answer from {cfg['pdf']}",
                description=cfg["description"],
                tags=[cfg["name"], "rag"],
            ),
            AgentSkill(
                id="probe",
                name="Best matching passage",
                description=(
                    'Send a data part {"probe": "<query>"} to get the passage of this document '
                    "closest to the query and its distance, without an LLM call."
                ),
                tags=["retrieval"],
            ),
        ],
    )


def serve(name):
    from agent import Agent  # loads torch and the embedding model, so only in agent processes

    cfg = next(a for a in AGENTS if a["name"] == name)
    url = AGENT_URLS[name]
    card = agent_card(cfg, url)
    handler = DefaultRequestHandler(
        agent_executor=RagExecutor(Agent(**cfg).build_or_load()),
        task_store=InMemoryTaskStore(),
        agent_card=card,
    )
    app = Starlette(routes=create_agent_card_routes(card) + create_jsonrpc_routes(handler, "/"))
    uvicorn.run(app, host="localhost", port=urlparse(url).port)


def serve_all():
    if LLM_BACKEND != "openai":
        print("Warning: LLM_BACKEND is not 'openai', so each of the four processes loads its own model copy.")
    procs = [subprocess.Popen([sys.executable, __file__, "--agent", a["name"]]) for a in AGENTS]
    try:
        for p in procs:
            p.wait()
    except KeyboardInterrupt:
        for p in procs:
            p.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Serve specialist agents over A2A")
    parser.add_argument("--agent", choices=[a["name"] for a in AGENTS], help="Serve one agent (default: all four)")
    args = parser.parse_args()
    if args.agent:
        serve(args.agent)
    else:
        serve_all()
