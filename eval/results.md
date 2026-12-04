# Eval results

Agents run in-process. Routing counts a question as correct when the set of agents
called equals the labelled set. The router always calls one agent, so it scores 0 on
two-agent questions by design. Plan valid = the supervisor's first plan parsed, with
no retry and no fallback. "Not found" is a keyword check on the answers to the
unanswerable questions; confirm those by hand in the out_*.jsonl files.

| date | questions | mode | model | single-agent routing | two-agent exact match | plan valid | unanswerable: "not found" | median latency (s) |
|---|---|---|---|---|---|---|---|---|
| 2026-12-04 | questions | router | Qwen2.5-3B-Instruct | 22/28 (79%) | 0/8 (0%) | n/a | 3/4 (75%) | 1.1 |
| 2026-12-04 | questions | supervisor (v1, descriptions only) | Qwen2.5-3B-Instruct | 19/28 (68%) | 5/8 (62%) | 38/40 (95%) | 4/4 (100%) | 2.2 |
| 2026-12-04 | questions | router | Qwen2.5-3B-Instruct | 22/28 (79%) | 0/8 (0%) | n/a | 3/4 (75%) | 1.1 |
| 2026-12-04 | questions | router | Qwen2.5-3B-Instruct | 22/28 (79%) | 0/8 (0%) | n/a | 3/4 (75%) | 1.2 |
| 2026-12-04 | questions | supervisor (v1, descriptions only) | Qwen2.5-3B-Instruct | 19/28 (68%) | 5/8 (62%) | 38/40 (95%) | 4/4 (100%) | 2.2 |
