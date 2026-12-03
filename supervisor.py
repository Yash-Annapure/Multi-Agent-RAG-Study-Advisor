"""Supervisor agent: plans which specialist agents to ask, calls them, merges their answers."""

import json
import time

import llm
from agent import load_agents
from config import AGENTS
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


def _call(name, question):
    start = time.perf_counter()
    error = None
    try:
        result = load_agents()[name].ask(question)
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


def ask(question):
    """Plan, call 1 or 2 agents, merge. Returns the answer plus the trace (plan, path, calls)."""
    start = time.perf_counter()
    menu = {a["name"]: a["description"] for a in AGENTS}
    calls, path = plan(question, menu)
    results = [_call(c["agent"], c["question"]) for c in calls]
    answer = merge(question, results)

    failed = sorted({r["agent"] for r in results if r["error"]})
    if failed:
        answer += f"\n\n(Not used, failed: {', '.join(failed)}.)"
    return {
        "answer": answer,
        "path": path,
        "plan": calls,
        "calls": results,
        "latency_s": round(time.perf_counter() - start, 2),
    }
