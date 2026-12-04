# Eval results

Agents run in-process. Routing counts a question as correct when the set of agents
called equals the labelled set. The router always calls one agent, so it scores 0 on
two-agent questions by design. Plan valid = the supervisor's first reply parsed (v1 and
v2: the plan; v3: the question split), with no retry and no fallback. "Not found" is a
keyword check on the answers to the unanswerable questions; confirm those by hand in the
out_*.jsonl files.

The script writes "supervisor" in the mode column; the version labels (v1, v2, v3) were
added by hand from the order of the runs and the commits they ran on. Rows are in run order.

| date | questions | mode | model | single-agent routing | two-agent exact match | plan valid | unanswerable: "not found" | median latency (s) |
|---|---|---|---|---|---|---|---|---|
| 2026-12-04 | questions | router | Qwen2.5-3B-Instruct | 22/28 (79%) | 0/8 (0%) | n/a | 3/4 (75%) | 1.1 |
| 2026-12-04 | questions | supervisor (v1, descriptions only) | Qwen2.5-3B-Instruct | 19/28 (68%) | 5/8 (62%) | 38/40 (95%) | 4/4 (100%) | 2.2 |
| 2026-12-04 | questions | router | Qwen2.5-3B-Instruct | 22/28 (79%) | 0/8 (0%) | n/a | 3/4 (75%) | 1.1 |
| 2026-12-04 | questions | router | Qwen2.5-3B-Instruct | 22/28 (79%) | 0/8 (0%) | n/a | 3/4 (75%) | 1.2 |
| 2026-12-04 | questions | supervisor (v1, descriptions only) | Qwen2.5-3B-Instruct | 19/28 (68%) | 5/8 (62%) | 38/40 (95%) | 4/4 (100%) | 2.2 |
| 2026-12-04 | questions | supervisor (v2, passages for the whole question) | Qwen2.5-3B-Instruct | 22/28 (79%) | 4/8 (50%) | 33/40 (82%) | 3/4 (75%) | 3.4 |
| 2026-12-04 | test_questions | router | Qwen2.5-3B-Instruct | 9/12 (75%) | 0/6 (0%) | n/a | 2/2 (100%) | 1.6 |
| 2026-12-04 | test_questions | supervisor (v2, passages for the whole question) | Qwen2.5-3B-Instruct | 9/12 (75%) | 1/6 (17%) | 15/20 (75%) | 2/2 (100%) | 4.2 |
| 2026-12-04 | test_questions | supervisor (v3, split then route each part) | Qwen2.5-3B-Instruct | 10/12 (83%) | 5/6 (83%) | 20/20 (100%) | 2/2 (100%) | 2.8 |
| 2026-12-04 | test2_questions | router | Qwen2.5-3B-Instruct | 6/12 (50%) | 0/6 (0%) | n/a | 2/2 (100%) | 1.4 |
| 2026-12-04 | test2_questions | supervisor (v3, split then route each part) | Qwen2.5-3B-Instruct | 9/12 (75%) | 5/6 (83%) | 20/20 (100%) | 1/2 (50%) | 3.6 |

Hand check of the unanswerable answers on test2_questions: router 2/2, supervisor 2/2. All four say
the information is not in the documents and invent nothing; the keyword check missed the supervisor's
"could not be found".
