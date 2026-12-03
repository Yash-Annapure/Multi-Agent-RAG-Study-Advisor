"""Supervisor agent: plans which specialist agents to ask, calls them, merges their answers.

By default it talks to the four agents over A2A: it reads their Agent Cards from
AGENT_URLS to plan, then sends each sub-question as an A2A message.
local=True calls Agent.ask() in-process instead (no servers needed).
"""

import asyncio
import json
import time

import httpx
from a2a.client import A2ACardResolver, ClientConfig, create_client
from a2a.helpers import get_data_parts, get_message_text, new_text_message
from a2a.types import Role, SendMessageRequest

import llm
from config import AGENTS, AGENT_URLS
from router import route

PLAN_SYSTEM = (
    "You are the supervisor of an academic advisor. Each specialist agent knows one "
    "document. Decide which agents to ask: one agent, or two if the question needs "
    "facts from two different documents. For each agent, write the part of the "
    "question it should answer. Reply with ONLY JSON in this form:\n"
    '{"calls": [{"agent": "<agent name>", "question": "<sub-question>"}]}'
)

MERGE_SYSTEM = (
    "You combine answers from specialist agents into one answer for a student. Use "
    "ONLY the agent answers given. Cite pages as (agent, page N). If an agent could "
    "not find its part of the answer, say which agent that was. Be concise."
)


def parse_plan(raw, names):
    """Return the plan's calls if `raw` is a valid plan for agents `names`, else None."""
    try:
        calls = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])["calls"]
    except (ValueError, KeyError, TypeError):
        return None
    valid = isinstance(calls, list) and 1 <= len(calls) <= 2 and all(
        isinstance(c, dict)
        and c.get("agent") in names
        and isinstance(c.get("question"), str)
        and c["question"].strip()
        for c in calls
    )
    return calls if valid else None


def plan(question, menu):
    """Return (calls, path): path is "plan", "retry" (second try) or "fallback" (router.py)."""
    agents = "\n".join(f"- {name}: {desc}" for name, desc in menu.items())
    user = f"Agents:\n{agents}\n\nQuestion: {question}\n\nJSON:"
    for path in ("plan", "retry"):
        raw = llm.chat(PLAN_SYSTEM, user, max_new_tokens=256)
        calls = parse_plan(raw, list(menu))
        if calls:
            return calls, path
        # Greedy decoding would repeat the same reply, so show the model its mistake.
        user += f" {raw}\n\nThat was not a valid plan. Reply with ONLY the JSON object.\nJSON:"
    return [{"agent": route(question), "question": question}], "fallback"


async def _fetch_cards():
    """Agent Cards of the agents that respond; the others count as unreachable."""
    async with httpx.AsyncClient(timeout=5) as http:
        cards = await asyncio.gather(
            *(A2ACardResolver(http, url).get_agent_card() for url in AGENT_URLS.values()),
            return_exceptions=True,  # down, wrong port or bad card: all mean unreachable
        )
    return {name: card for name, card in zip(AGENT_URLS, cards) if not isinstance(card, BaseException)}


async def _a2a_ask(url, question):
    """Send one question to an A2A agent; it replies with the answer text plus a sources data part."""
    async with httpx.AsyncClient(timeout=300) as http:
        client = await create_client(url, ClientConfig(httpx_client=http, streaming=False))
        request = SendMessageRequest(message=new_text_message(question, role=Role.ROLE_USER))
        async for response in client.send_message(request):
            reply = response.message
    sources = get_data_parts(reply.parts)[0]["sources"]
    for s in sources:  # A2A data parts carry numbers as floats: page 3 arrives as 3.0
        if isinstance(s["page"], float):
            s["page"] = int(s["page"])
    return {"answer": get_message_text(reply), "sources": sources}


def _call(name, question, local):
    start = time.perf_counter()
    error = None
    try:
        if local:
            from agent import load_agents  # only local mode needs the indexes in this process

            result = load_agents()[name].ask(question)
        else:
            result = asyncio.run(_a2a_ask(AGENT_URLS[name], question))
    except Exception as e:  # one failing agent must not sink the whole answer
        result, error = {"answer": None, "sources": []}, f"{type(e).__name__}: {e}"
    return {
        "agent": name,
        "question": question,
        "answer": result["answer"],
        "sources": result["sources"],
        "error": error,
        "latency_s": round(time.perf_counter() - start, 2),
    }


def merge(question, results):
    ok = [r for r in results if not r["error"]]
    if not ok:
        return "No agent could answer this question."
    if len(ok) == 1:
        return ok[0]["answer"]  # nothing to merge, so skip an LLM call
    parts = "\n\n".join(
        f"[{r['agent']}] (pages {', '.join(dict.fromkeys(str(s['page']) for s in r['sources']))}):\n"
        f"{r['answer']}"
        for r in ok
    )
    return llm.chat(MERGE_SYSTEM, f"Student question: {question}\n\nAgent answers:\n{parts}\n\nCombined answer:")


def ask(question, local=False):
    """Plan, call 1 or 2 agents, merge. Returns the answer plus the trace (plan, path, calls)."""
    start = time.perf_counter()
    if local:
        menu, unreachable = {a["name"]: a["description"] for a in AGENTS}, []
    else:
        cards = asyncio.run(_fetch_cards())
        menu = {name: card.description for name, card in cards.items()}
        unreachable = [name for name in AGENT_URLS if name not in cards]
        if not menu:
            raise RuntimeError("No agent reachable at AGENT_URLS. Start them with: python a2a_server.py")

    calls, path = plan(question, menu)
    results = [_call(c["agent"], c["question"], local) for c in calls]
    answer = merge(question, results)

    failed = sorted(set(unreachable + [r["agent"] for r in results if r["error"]]))
    if failed:
        answer += f"\n\n(Not used, unreachable or failed: {', '.join(failed)}.)"
    return {
        "answer": answer,
        "path": path,
        "plan": calls,
        "calls": results,
        "unreachable": unreachable,
        "latency_s": round(time.perf_counter() - start, 2),
    }
