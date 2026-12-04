"""Supervisor agent: plans which specialist agents to ask, calls them, merges their answers.

By default it talks to the four agents over A2A. For each question it reads every
agent's Agent Card and asks every agent for the passage of its document that best
matches the question (the "probe" skill: retrieval only, no LLM call). The LLM plans
from the descriptions plus those passages, then each sub-question goes to its agent
as an A2A message. local=True calls the agents in-process instead (no servers needed).
"""

import asyncio
import json
import time

import httpx
from a2a.client import A2ACardResolver, ClientConfig, create_client
from a2a.helpers import get_data_parts, get_message_text, new_data_part, new_message, new_text_part
from a2a.types import Role, SendMessageRequest

import llm
from config import AGENTS, AGENT_URLS
from router import route

PLAN_SYSTEM = (
    "You are the supervisor of an academic advisor. Each specialist agent knows one "
    "document. For each agent you get its description and the passage of its document "
    "that best matches the question. Choose the agent whose document answers the "
    "question. Choose two agents only if the question asks for two different things "
    "that are answered by two different documents. For each agent, write the part of "
    "the question it should answer. Reply with ONLY JSON in this form:\n"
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


def _menu(found):
    """Plan menu from {name: (description, best passage)}, closest passage first."""
    ranked = sorted(found.items(), key=lambda kv: kv[1][1]["distance"])
    return {name: f'{desc}\n  Best passage: "{best["text"]}"' for name, (desc, best) in ranked}


def _evidence(question, local):
    """{name: (description, best passage)} for every agent that responds; the rest are unreachable."""
    if local:
        from agent import load_agents  # only local mode needs the indexes in this process

        agents = load_agents()
        return {a["name"]: (a["description"], agents[a["name"]].probe(question)) for a in AGENTS}
    return asyncio.run(_a2a_evidence(question))


def _int_pages(items):
    for s in items:  # A2A data parts carry numbers as floats: page 3 arrives as 3.0
        if isinstance(s["page"], float):
            s["page"] = int(s["page"])
    return items


async def _a2a_send(url, parts):
    """Send one A2A message to the agent at `url` and return its reply message."""
    async with httpx.AsyncClient(timeout=300) as http:
        client = await create_client(url, ClientConfig(httpx_client=http, streaming=False))
        request = SendMessageRequest(message=new_message(parts, role=Role.ROLE_USER))
        async for response in client.send_message(request):
            reply = response.message
    return reply


async def _a2a_evidence(question):
    async def one(url):
        async with httpx.AsyncClient(timeout=30) as http:
            card = await A2ACardResolver(http, url).get_agent_card()
        reply = await _a2a_send(url, [new_data_part({"probe": question})])
        return card.description, _int_pages([get_data_parts(reply.parts)[0]["best"]])[0]

    found = await asyncio.gather(
        *(one(url) for url in AGENT_URLS.values()),
        return_exceptions=True,  # down, wrong port or bad reply: all mean unreachable
    )
    return {name: f for name, f in zip(AGENT_URLS, found) if not isinstance(f, BaseException)}


async def _a2a_ask(url, question):
    """Send one question to an A2A agent; it replies with the answer text plus a sources data part."""
    reply = await _a2a_send(url, [new_text_part(question)])
    return {"answer": get_message_text(reply), "sources": _int_pages(get_data_parts(reply.parts)[0]["sources"])}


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
    found = _evidence(question, local)
    if not found:
        raise RuntimeError("No agent reachable at AGENT_URLS. Start them with: python a2a_server.py")
    unreachable = [a["name"] for a in AGENTS if a["name"] not in found]

    calls, path = plan(question, _menu(found))
    results = [_call(c["agent"], c["question"], local) for c in calls]
    answer = merge(question, results)

    failed = sorted(set(unreachable + [r["agent"] for r in results if r["error"]]))
    if failed:
        answer += f"\n\n(Not used, unreachable or failed: {', '.join(failed)}.)"
    return {
        "answer": answer,
        "path": path,
        "probe": {name: {"page": best["page"], "distance": best["distance"]} for name, (_, best) in found.items()},
        "plan": calls,
        "calls": results,
        "unreachable": unreachable,
        "latency_s": round(time.perf_counter() - start, 2),
    }
