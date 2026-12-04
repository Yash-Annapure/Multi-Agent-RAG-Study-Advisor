"""Self-check for question splitting, agent choice, merging parts per agent, failed and
unreachable agent notes, and eval scoring.

    python test_supervisor.py    (no model and no servers needed)
"""

import sys

import supervisor

sys.path.insert(0, "eval")
from run_eval import score  # noqa: E402

# parse_parts: 1 or 2 non-empty string parts; anything else is None.
assert supervisor.parse_parts('{"parts": ["When do exams start?"]}') == ["When do exams start?"]
assert supervisor.parse_parts('```json\n{"parts": ["a?", " b? "]}\n```') == ["a?", "b?"]
for bad in ["calendar", '{"parts": []}', '{"parts": ["a", "b", "c"]}', '{"parts": [" "]}',
            '{"parts": "a"}', '{"calls": ["a"]}', '{"parts": [1]}']:
    assert supervisor.parse_parts(bad) is None, bad

# split(): a bad first reply -> "retry"; two bad replies -> the whole question, "fallback".
replies = iter(["no idea", '{"parts": ["a?"]}'])
supervisor.llm.chat = lambda *a, **k: next(replies)
assert supervisor.split("q") == (["a?"], "retry")
supervisor.llm.chat = lambda *a, **k: "no idea"
assert supervisor.split("q") == (["q"], "fallback")

# _menu(): closest passage first, each entry shows the description and the passage.
found = {
    "curriculum": ("modules", {"page": 2, "text": "Data Engineering (6 ECTS)", "distance": 0.9}),
    "calendar": ("dates", {"page": 0, "text": "Exams Feb 9", "distance": 0.4}),
    "internship_faq": ("faq", {"page": 1, "text": "No minimum wage", "distance": 1.3}),
}
menu = supervisor._menu(found)
assert list(menu) == ["calendar", "curriculum", "internship_faq"], menu
assert menu["calendar"] == 'dates\n  Best passage: "Exams Feb 9"', menu["calendar"]

# choose(): the one agent the LLM names, else the closest passage.
supervisor.llm.chat = lambda *a, **k: "Internship_FAQ"
assert supervisor.choose("q", found) == ("internship_faq", "llm")
supervisor.llm.chat = lambda *a, **k: "calendar or curriculum"
assert supervisor.choose("q", found) == ("calendar", "closest")


# ask(): parts go to their agents; parts for the same agent become one call; a failing
# agent and an agent missing from the evidence (unreachable) are named in the answer.
def fake_chat(parts):
    def chat(system, user, **k):
        if system == supervisor.SPLIT_SYSTEM:
            return '{"parts": %s}' % str(parts).replace("'", '"')
        return "calendar" if "exam" in user.split("Question:")[-1].lower() else "curriculum"
    return chat


supervisor._evidence = lambda q, local: found
supervisor._call = lambda name, q, local: {
    "agent": name, "question": q, "answer": "Exams start 2 Feb.", "sources": [],
    "error": "ConnectError" if name == "curriculum" else None, "latency_s": 0,
}
supervisor.llm.chat = fake_chat(["When are exams?", "Which modules?"])
r = supervisor.ask("q", local=True)
assert r["plan"] == [{"agent": "calendar", "question": "When are exams?"},
                     {"agent": "curriculum", "question": "Which modules?"}], r["plan"]
assert r["path"] == "plan" and r["answer"].startswith("Exams start 2 Feb."), r
assert "unreachable or failed: curriculum, internship_process" in r["answer"], r["answer"]
assert r["unreachable"] == ["internship_process"], r
assert r["steps"][0]["how"] == "llm" and r["steps"][0]["probe"]["calendar"] == {"page": 0, "distance": 0.4}, r

supervisor.llm.chat = fake_chat(["When are exams?", "And exam resits?"])
assert supervisor.ask("q", local=True)["plan"] == [{"agent": "calendar", "question": "When are exams? And exam resits?"}]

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
