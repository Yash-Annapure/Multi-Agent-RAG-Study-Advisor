"""Supervisor agent: splits a question into parts, routes each part to one agent, merges the answers.

1. The LLM splits the question into one or two parts (JSON).
2. For each part, every agent returns the passage of its document closest to that part
   (the "probe" skill: retrieval only, no LLM call). The LLM names the agent whose
   passage answers the part; if it doesn't name exactly one, the closest passage wins.
3. Parts routed to the same agent become one call, so no agent is asked twice.
4. The calls run, and the LLM merges two answers into one, keeping the citations.

By default the agents are reached over A2A (Agent Cards from AGENT_URLS, then A2A
messages). local=True calls them in-process instead (no servers needed).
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

SPLIT_SYSTEM = (
    "You split a student's question into its separate parts. If it asks one thing, "
    "return it unchanged as a single part. Return at most two parts, each a complete "
    "question. Reply with ONLY JSON in this form:\n"
    '{"parts": ["<question part>"]}'
)

CHOOSE_SYSTEM = (
    "You pick which specialist agent should answer a student's question. Each agent "
    "knows one document. For each agent you get its description and the passage of its "
    "document that best matches the question. Reply with ONLY the name of the agent "
    "whose document answers the question."
)

MERGE_SYSTEM = (
    "You combine answers from specialist agents into one answer for a student. Use "
    "ONLY the agent answers given. Cite pages as (agent, page N). If an agent could "
    "not find its part of the answer, say which agent that was. Be concise."
)


def parse_parts(raw):
    """Return the parts if `raw` holds JSON with 1 or 2 non-empty string parts, else None."""
    try:
        parts = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])["parts"]
    except (ValueError, KeyError, TypeError):
        return None
    valid = isinstance(parts, list) and 1 <= len(parts) <= 2 and all(isinstance(p, str) and p.strip() for p in parts)
    return [p.strip() for p in parts] if valid else None


def split(question):
    """Return (parts, path): path is "plan", "retry" (second try) or "fallback" (the whole question)."""
    user = f"Question: {question}\n\nJSON:"
    for path in ("plan", "retry"):
        raw = llm.chat(SPLIT_SYSTEM, user, max_new_tokens=200)
        parts = parse_parts(raw)
        if parts:
            return parts, path
        # Greedy decoding would repeat the same reply, so show the model its mistake.
        user += f" {raw}\n\nThat was not valid. Reply with ONLY the JSON object.\nJSON:"
    return [question], "fallback"


def _menu(found):
    """Menu from {name: (description, best passage)}, closest passage first."""
    ranked = sorted(found.items(), key=lambda kv: kv[1][1]["distance"])
    return {name: f'{desc}\n  Best passage: "{best["text"]}"' for name, (desc, best) in ranked}


def choose(part, found):
    """Return (agent, how): the agent the LLM names ("llm"), else the closest passage ("closest")."""
    menu = _menu(found)
    agents = "\n".join(f"- {name}: {text}" for name, text in menu.items())
    raw = llm.chat(CHOOSE_SYSTEM, f"Agents:\n{agents}\n\nQuestion: {part}\n\nAgent name:", max_new_tokens=16)
    named = [name for name in menu if name in raw.lower()]
    if len(named) == 1:
        return named[0], "llm"
    return next(iter(menu)), "closest"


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
            from agent import load_agents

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
    """Split, route each part, call the agents, merge. Returns the answer plus the trace."""
    start = time.perf_counter()
    parts, path = split(question)
    steps, by_agent, reachable = [], {}, set()
    for part in parts:
        found = _evidence(part, local)
        if not found:
            raise RuntimeError("No agent reachable at AGENT_URLS. Start them with: python a2a_server.py")
        reachable |= set(found)
        agent, how = choose(part, found)
        by_agent.setdefault(agent, []).append(part)
        steps.append({
            "part": part,
            "agent": agent,
            "how": how,
            "probe": {name: {"page": best["page"], "distance": best["distance"]} for name, (_, best) in found.items()},
        })
    calls = [{"agent": agent, "question": " ".join(ps)} for agent, ps in by_agent.items()]
    results = [_call(c["agent"], c["question"], local) for c in calls]
    answer = merge(question, results)

    unreachable = [a["name"] for a in AGENTS if a["name"] not in reachable]
    failed = sorted(set(unreachable + [r["agent"] for r in results if r["error"]]))
    if failed:
        answer += f"\n\n(Not used, unreachable or failed: {', '.join(failed)}.)"
    return {
        "answer": answer,
        "path": path,
        "steps": steps,
        "plan": calls,
        "calls": results,
        "unreachable": unreachable,
        "latency_s": round(time.perf_counter() - start, 2),
    }
