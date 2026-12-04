"""Routing eval: the router baseline vs the supervisor, on hand-labelled questions.

    python eval/run_eval.py --mode router|supervisor [--model NAME] [--questions FILE]

Reads eval/questions.jsonl (the dev set) or another file in eval/ such as
test_questions.jsonl (the held-out set), one JSON object per line:
    {"question": "...", "expected_agents": ["calendar"], "answerable": true}
expected_agents has 1 or 2 names (use [] for questions no PDF answers).
Write every label from the PDFs BEFORE the first run, and don't change them after.

--model overrides LLM_MODEL (a served model name with LLM_BACKEND=openai), for the
model comparison. Agents run in-process: routing doesn't depend on the transport.
Appends one row to eval/results.md and writes every answer, with its sources, to
eval/out_<mode>_<model>_<questions>.jsonl for hand-checking.
"""

import argparse
import json
import os
import re
import statistics
import sys
import time
from datetime import date
from pathlib import Path

HERE = Path(__file__).parent

# ponytail: keyword check for "not found" answers; only 4 such questions, so confirm them by hand.
NOT_FOUND = re.compile(r"(?:n[o']t|cannot) (?:find|found|contain|mention|provide)|no (?:information|mention)", re.I)

HEADER = """# Eval results

Agents run in-process. Routing counts a question as correct when the set of agents
called equals the labelled set. The router always calls one agent, so it scores 0 on
two-agent questions by design. Plan valid = the supervisor's first reply parsed (the
question split), with no retry and no fallback. "Not found" is a keyword check on the
answers to the unanswerable questions; confirm those by hand in the out_*.jsonl files.

| date | questions | mode | model | single-agent routing | two-agent exact match | plan valid | unanswerable: "not found" | median latency (s) |
|---|---|---|---|---|---|---|---|---|
"""


def frac(k, n):
    return f"{k}/{n} ({k / n:.0%})" if n else "n/a"


def score(rows, mode):
    single = [r for r in rows if r["answerable"] and len(r["expected_agents"]) == 1]
    double = [r for r in rows if r["answerable"] and len(r["expected_agents"]) == 2]
    unanswerable = [r for r in rows if not r["answerable"]]

    def exact(rs):
        return sum(set(r["called"]) == set(r["expected_agents"]) for r in rs)

    return {
        "single": frac(exact(single), len(single)),
        "double": frac(exact(double), len(double)),
        "plan_valid": "n/a" if mode == "router" else frac(sum(r["path"] == "plan" for r in rows), len(rows)),
        "not_found": frac(sum(bool(NOT_FOUND.search(r["answer"])) for r in unanswerable), len(unanswerable)),
        "median_latency_s": round(statistics.median(r["latency_s"] for r in rows), 1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=["router", "supervisor"], required=True)
    parser.add_argument("--model", help="Override LLM_MODEL for this run")
    parser.add_argument("--questions", default="questions.jsonl", help="Question file in eval/")
    args = parser.parse_args()
    if args.model:
        os.environ["LLM_MODEL"] = args.model  # before config.py is imported

    sys.path.insert(0, str(HERE.parent))
    import main as advisor
    import supervisor
    from config import LLM_MODEL

    qfile = HERE / args.questions
    if not qfile.exists():
        sys.exit(f"Write {qfile} first; the format is at the top of {Path(__file__).name}.")
    questions = [json.loads(line) for line in qfile.read_text(encoding="utf-8").splitlines() if line.strip()]

    rows = []
    for i, q in enumerate(questions, 1):
        start = time.perf_counter()
        if args.mode == "router":
            result = advisor.answer(q["question"], verbose=False)
            called, path = [result["agent"]], "router"
        else:
            result = supervisor.ask(q["question"], local=True)
            called, path = [c["agent"] for c in result["plan"]], result["path"]
        latency = round(time.perf_counter() - start, 2)
        rows.append({**q, "called": called, "path": path, "answer": result["answer"], "latency_s": latency, "result": result})
        print(f"[{i}/{len(questions)}] {path:8} called={called} expected={q['expected_agents']} {latency}s")

    model = re.sub(r"[^\w.-]", "_", Path(LLM_MODEL).name)  # also keeps ':' out of Windows file names
    out = HERE / f"out_{args.mode}_{model}_{qfile.stem}.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    s = score(rows, args.mode)
    results = HERE / "results.md"
    if not results.exists():
        results.write_text(HEADER, encoding="utf-8")
    row = (
        f"| {date.today()} | {qfile.stem} | {args.mode} | {model} | {s['single']} | {s['double']} "
        f"| {s['plan_valid']} | {s['not_found']} | {s['median_latency_s']} |\n"
    )
    with results.open("a", encoding="utf-8") as f:
        f.write(row)
    print(f"\n{row}\nAppended to {results}; answers in {out}")


if __name__ == "__main__":
    main()
