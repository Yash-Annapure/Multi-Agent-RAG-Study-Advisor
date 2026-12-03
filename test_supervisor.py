"""Self-check for plan parsing, the plan/retry/fallback path, failed-agent notes and eval scoring.

    python test_supervisor.py    (no model and no servers needed)
"""

import json
import sys

import supervisor

sys.path.insert(0, "eval")
from run_eval import score  # noqa: E402

names = ["calendar", "curriculum"]
call = {"agent": "calendar", "question": "When do exams start?"}

# parse_plan: 1 or 2 calls to known agents, each with a question; anything else is None.
assert supervisor.parse_plan(json.dumps({"calls": [call]}), names) == [call]
assert supervisor.parse_plan("```json\n" + json.dumps({"calls": [call, {**call, "agent": "curriculum"}]}) + "\n```", names)
for bad in [
    "calendar",
    json.dumps({"calls": []}),
    json.dumps({"calls": [call] * 3}),
    json.dumps({"calls": [{**call, "agent": "library"}]}),
    json.dumps({"calls": [{**call, "agent": ["calendar"]}]}),
    json.dumps({"calls": [{**call, "question": " "}]}),
    json.dumps({"calls": call}),
    json.dumps({"plan": [call]}),
]:
    assert supervisor.parse_plan(bad, names) is None, bad

# plan(): a bad first reply -> "retry"; two bad replies -> router.py "fallback".
replies = iter(["no idea", json.dumps({"calls": [call]})])
supervisor.llm.chat = lambda *a, **k: next(replies)
assert supervisor.plan("q", {"calendar": "dates"}) == ([call], "retry")
supervisor.llm.chat = lambda *a, **k: "no idea"
supervisor.route = lambda q: "curriculum"
assert supervisor.plan("q", {"calendar": "dates"}) == ([{"agent": "curriculum", "question": "q"}], "fallback")

# ask(): a failing agent is named in the answer, and the others still answer.
supervisor.llm.chat = lambda *a, **k: json.dumps({"calls": [call, {**call, "agent": "curriculum"}]})
supervisor._call = lambda name, q, local: {
    "agent": name, "question": q, "answer": "Exams start 2 Feb.", "sources": [],
    "error": "ConnectError" if name == "curriculum" else None, "latency_s": 0,
}
r = supervisor.ask("q", local=True)
assert r["path"] == "plan" and r["answer"].startswith("Exams start 2 Feb."), r
assert "unreachable or failed: curriculum" in r["answer"], r["answer"]

# score(): exact set match per question type, plan-valid rate, "not found" keyword check.
rows = [
    {"expected_agents": ["calendar"], "answerable": True, "called": ["calendar"], "path": "plan", "answer": "x", "latency_s": 1},
    {"expected_agents": ["calendar"], "answerable": True, "called": ["calendar", "curriculum"], "path": "retry", "answer": "x", "latency_s": 3},
    {"expected_agents": ["calendar", "curriculum"], "answerable": True, "called": ["curriculum", "calendar"], "path": "plan", "answer": "x", "latency_s": 2},
    {"expected_agents": [], "answerable": False, "called": ["calendar"], "path": "fallback", "answer": "I could not find that in the document.", "latency_s": 9},
]
s = score(rows, "supervisor")
assert s == {"single": "1/2 (50%)", "double": "1/1 (100%)", "plan_valid": "2/4 (50%)", "not_found": "1/1 (100%)", "median_latency_s": 2.5}, s
assert score(rows, "router")["plan_valid"] == "n/a"
print("ok")
