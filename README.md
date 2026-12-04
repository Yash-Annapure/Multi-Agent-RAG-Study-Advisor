# Academic Advisor: a local multi-agent second brain

A supervisor agent splits a question into its parts, asks four specialist agents over A2A which of them holds each answer, sends each part to one agent, and merges their cited answers. Everything runs locally on four PDFs about the ADSAI program; no API key is needed.

```mermaid
flowchart LR
    U[CLI] --> S[Supervisor agent]
    S -- "A2A: Agent Cards, probe, ask" --> A1[curriculum agent]
    S -- A2A --> A2[calendar agent]
    S -- A2A --> A3[internship_faq agent]
    S -- A2A --> A4[internship_process agent]
    A1 & A2 & A3 & A4 --> L[(local LLM: Qwen2.5-3B-Instruct)]
```

**Agents** (one PDF each, own FAISS index):
- `curriculum`: course structure, modules, ECTS credits
- `calendar`: semester dates, holidays, exam periods
- `internship_faq`: common internship questions
- `internship_process`: step-by-step internship procedures

**How a question flows**

1. **Split.** The LLM splits the question into one or two parts: `{"parts": ["...", "..."]}`. Invalid JSON gets one retry with the bad reply shown to the model, then the whole question is used as one part. The trace records which path ran: `plan`, `retry` or `fallback`.
2. **Route each part.** The supervisor reads each agent's A2A Agent Card (`/.well-known/agent-card.json`) and calls each agent's `probe` skill with the part. The probe returns the passage of that agent's PDF closest to the part (retrieval only, no LLM call). The LLM gets every description plus its best passage, closest first, and names one agent. If it doesn't name exactly one, the agent with the closest passage is used. The passages are there because descriptions alone can't tell the two internship PDFs apart (see Results).
3. **Call.** Parts routed to the same agent become one call, so no agent is asked twice. Each call goes to its agent as an A2A message; the agent answers from its PDF and returns the answer as a text part and the page sources as a data part.
4. **Merge.** With two answers, the LLM merges them and keeps the page citations. An agent that is down is named in the answer, and the others still answer.

---

## Quickstart

Python 3.10+ and a GPU. Tested on Linux with an RTX A6000 (48 GB) and Python 3.11.

```bash
pip install -r requirements.txt
hf download Qwen/Qwen2.5-3B-Instruct --local-dir ../models/Qwen/Qwen2.5-3B-Instruct
```

**1. Model.** By default every process loads the model from `../models/Qwen/Qwen2.5-3B-Instruct` with `transformers` (about 6 GB in bf16). The four agents plus the supervisor take about 31 GB, which fits on a 48 GB GPU. With less memory, use one shared model server instead (see Untested options below).

**2. Start the four A2A agents** (ports 9101 to 9104, see `AGENT_URLS` in [config.py](config.py)):

```bash
python a2a_server.py                   # all four, each in its own process
python a2a_server.py --agent calendar  # or just one
curl localhost:9102/.well-known/agent-card.json   # the calendar agent's card
```

The first start builds a FAISS index per PDF (a minute or two) and caches it in `indexes/`.

**3. Ask.**

```bash
python main.py "When does the winter semester start, and when must I register my internship?"
python main.py --trace "..."   # also print the parts, the agent chosen for each and how, and latency per call
python main.py                 # interactive mode
```

Other modes:

```bash
python main.py --local "..."            # agents in-process, no A2A servers
python main.py --agent calendar "..."   # one agent, no supervisor
```

### Untested options

These are written but have not been run end to end.

**One shared model server.** Set `LLM_BACKEND=openai` and every process sends its chats to one OpenAI-compatible server (vLLM, Ollama), so the model is loaded once:

```bash
vllm serve Qwen/Qwen2.5-3B-Instruct --port 8000
export LLM_BACKEND=openai LLM_MODEL=Qwen/Qwen2.5-3B-Instruct   # OPENAI_BASE_URL defaults to http://localhost:8000/v1
```

**MCP.** `mcp_server.py` exposes the supervisor as one MCP tool, `ask_advisor(question)`, which returns the answer, the agents used and their sources. Start the A2A agents first, then add this to `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "study-advisor": {
      "command": "python",
      "args": ["/path/to/academic_advisor/mcp_server.py"]
    }
  }
}
```

MCP would connect a client to the supervisor (agent to tool), while A2A connects the supervisor to the specialists (agent to agent).

---

## Evaluation

The question files hold labelled questions written with an LLM (Claude) from the four PDFs, one JSON object per line:

```json
{"question": "...", "expected_agents": ["calendar"], "answerable": true}
```

`expected_agents` lists the one or two agents whose PDFs answer the question (empty if no PDF does). Labels were written before a set's first run and not changed after.

Each design change was made after looking at results, so each version gets a fresh held-out set written and committed before that version first ran on it. Sets used to make a change count as dev sets afterwards.

| file | questions | role |
|---|---|---|
| `eval/questions.jsonl` | 40 (7 per agent, 8 two-agent, 4 unanswerable) | dev (led to version 2) |
| `eval/test_questions.jsonl` | 20 (3 per agent, 6 two-agent, 2 unanswerable) | held-out for version 2, then dev (led to version 3) |
| `eval/test2_questions.jsonl` | 20 (3 per agent, 6 two-agent, 2 unanswerable) | held-out for version 3 |

```bash
python eval/run_eval.py --mode router
python eval/run_eval.py --mode supervisor
python eval/run_eval.py --mode supervisor --questions test2_questions.jsonl   # held-out set
python eval/run_eval.py --mode supervisor --model ../models/Qwen/Qwen2.5-7B-Instruct   # another model (not run yet)
```

Each run adds a row to [eval/results.md](eval/results.md) (routing accuracy on single-agent questions, exact set match on two-agent questions, plan-valid rate, unanswerable questions answered "not found", median latency) and saves every answer with its sources to `eval/out_<mode>_<model>_<questions>.jsonl`.

### Results

Qwen2.5-3B-Instruct (bf16, `transformers` backend) on one RTX A6000, greedy decoding. The eval calls the agents in-process: the split, agent choice and merge are the same code with or without A2A. A2A was tested separately with the four agents as separate processes: card discovery, the probe skill, answers with page sources, and, with the calendar agent stopped, the supervisor naming it unreachable and answering from the others. Routing is scored by exact set match between the agents called and the labelled agents. Every run's row is in [eval/results.md](eval/results.md); repeated runs gave identical scores.

**Current version (v3) on its held-out set** (`test2_questions.jsonl`, 20 questions written before v3 first ran on them):

| | router (baseline) | supervisor v3 |
|---|---|---|
| single-agent questions routed correctly | 6/12 (50%) | 9/12 (75%) |
| two-agent questions, both agents called | 0/6 (one agent by design) | 5/6 (83%) |
| all answerable questions | 6/18 (33%) | 14/18 (78%) |
| valid split on the first try | n/a | 20/20 (100%) |
| unanswerable questions answered "not found" (checked by hand) | 2/2 | 2/2 |
| median latency per question | 1.4 s | 3.6 s |

The script's keyword check scored the supervisor 1/2 on unanswerable questions; read by hand, both answers say the information is not in the documents and invent nothing (the missed one says "could not be found", which the keyword pattern doesn't match).

v3's remaining misses: on two of the single-agent questions the split produced two parts that went to two agents, one single-agent question went to the internship FAQ instead of the process document, and one two-agent question picked the FAQ instead of the process document. With 20 questions, one question moves a score by 6 to 17 points, so read these as rough.

**How it got there.** All answerable questions, exact set match; *held-out* marks a set the version had not been tuned on.

| version | planner | `questions` (dev, 36 answerable) | `test_questions` (18) | `test2_questions` (18) |
|---|---|---|---|---|
| router baseline | one agent from the descriptions | 22/36 (61%) | 9/18 (50%) | 6/18 (33%) |
| v1 | one plan from the descriptions | 24/36 (67%) | not run | not run |
| v2 | one plan from the descriptions plus each agent's best passage for the whole question | 26/36 (72%) | 10/18 (56%), *held-out* | not run |
| v3 | split the question, route each part by its best passages, one call per agent | not run | 15/18 (83%), dev | 14/18 (78%), *held-out* |

- **v1 → v2.** v1 confused the two internship PDFs (4 of its 9 single-agent misses on the dev set) because their descriptions overlap, so v2 showed the planner each agent's best passage.
- **v2 → v3.** On its held-out set v2 got only 1 of 6 two-agent questions: one search for a two-part question finds passages for one part only (the calendar part was dropped every time), the plan named the same agent twice in 3 of 20 questions, and the longer prompt broke the JSON more often (4 fallbacks). v3 splits first, searches per part, merges parts that go to the same agent, and asks the LLM only for a short split and one agent name per part.

---

## Limitations

- Four PDFs about one study program. This is a prototype, not a production or team system.
- Small local models: the results use Qwen2.5-3B-Instruct (bf16) on one RTX A6000 (48 GB). An invalid split falls back to the whole question, and an unclear agent choice falls back to the closest passage.
- The supervisor always calls at least one agent, so it cannot turn down an out-of-scope question itself; it relies on the agent answering "not found".
- The eval questions and labels were written with an LLM (Claude) from the PDFs, not by independent annotators. The sets are small (40, 20 and 20 questions), and the held-out result rests on 18 answerable questions. Each single-agent question asks for a fact that appears in only one PDF. Routing is scored by exact set match; answer quality was not scored by an LLM judge.
- Only one model (Qwen2.5-3B-Instruct) was evaluated. The shared-model-server backend and the MCP server are written but untested.
- Page numbers come from `PyPDFLoader` metadata, which counts from 0.

---

## Project structure

```
academic_advisor/
├── Data/               # the four source PDFs
├── indexes/            # FAISS indexes (built on first run, git-ignored)
├── eval/
│   ├── run_eval.py     # router vs supervisor eval, appends to results.md
│   ├── results.md      # every eval run
│   └── *questions.jsonl  # the three labelled question sets
├── a2a_server.py       # serves each agent over A2A (Agent Card + JSON-RPC)
├── agent.py            # one RAG agent per PDF (loader, chunker, retriever)
├── config.py           # models, LLM backend, agent list, A2A URLs
├── llm.py              # shared chat(): in-process transformers or an OpenAI-compatible server
├── main.py             # CLI: supervisor over A2A, --local, --trace, --agent
├── mcp_server.py       # MCP tool ask_advisor around the supervisor
├── router.py           # single-agent router (the eval baseline)
├── supervisor.py       # split, route each part by best passage, call agents over A2A, merge
└── test_supervisor.py  # self-check: python test_supervisor.py
```
