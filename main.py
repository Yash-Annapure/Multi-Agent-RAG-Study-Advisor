"""Academic Advisor: multi-agent RAG entry point.

A supervisor plans which of the four specialist agents to ask, calls them over A2A
(start them first with `python a2a_server.py`), and merges their cited answers.

Usage:
    python main.py                                      # interactive chat loop
    python main.py "When does the exam period start?"   # one-shot question
    python main.py --trace "..."                        # also print plan, path, latency per call
    python main.py --local "..."                        # agents in-process, no A2A servers
    python main.py --agent calendar "..."               # one agent, no supervisor
"""

import argparse
import json

import supervisor
from agent import load_agents
from router import route
from config import AGENTS


def answer(question, agent_name=None, verbose=True):
    """Route a question to one agent (router.py) and return its grounded answer.

    Pass `agent_name` to bypass the router. The eval's router baseline uses this.
    """
    agents = load_agents()
    if agent_name is None:
        agent_name = route(question, verbose=verbose)

    result = agents[agent_name].ask(question)

    if verbose:
        print(f"\n[answered by: {result['agent']}]\n")
        print(result["answer"])
        print("\n--- Sources ---")
        for i, s in enumerate(result["sources"], 1):
            print(f"[{i}] page {s['page']}: {s['snippet']}...")
    return result


def ask(question, local=False, trace=False):
    """Answer through the supervisor and print the answer, sources and optional trace."""
    result = supervisor.ask(question, local=local)
    print(f"\n{result['answer']}")
    for call in result["calls"]:
        print(f"\n--- Sources: {call['agent']} ---")
        for i, s in enumerate(call["sources"], 1):
            print(f"[{i}] page {s['page']}: {s['snippet']}...")
    if trace:
        print("\n--- Trace ---")
        print(json.dumps({k: v for k, v in result.items() if k != "answer"}, indent=2, ensure_ascii=False))
    return result


def interactive(local=False, trace=False):
    print("\nAcademic Advisor ready. Ask a question (type 'quit' to exit).\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in {"quit", "exit", "q", ""}:
            print("Goodbye!")
            break
        ask(question, local, trace)
        print("\n" + "=" * 60 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Academic Advisor multi-agent RAG")
    parser.add_argument(
        "question", nargs="*", help="Question to ask (omit to start interactive mode)"
    )
    parser.add_argument(
        "--agent",
        choices=[a["name"] for a in AGENTS],
        help="Ask one specific agent directly (skips the supervisor)",
    )
    parser.add_argument("--local", action="store_true", help="Call agents in-process instead of over A2A")
    parser.add_argument("--trace", action="store_true", help="Print the plan, path and latency per agent call")
    args = parser.parse_args()

    if args.question and args.agent:
        answer(" ".join(args.question), agent_name=args.agent)
    elif args.question:
        ask(" ".join(args.question), args.local, args.trace)
    else:
        interactive(args.local, args.trace)
