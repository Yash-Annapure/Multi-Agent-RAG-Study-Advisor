# Academic Advisor: a local multi-agent second brain

A supervisor agent plans which specialist agents to ask, talks to them over A2A, and merges their cited answers. Everything runs locally on four PDFs about the ADSAI program; no API key is needed.

```mermaid
flowchart LR
    U[CLI or MCP client] --> S[Supervisor agent]
    S -- "A2A: read Agent Cards, send messages" --> A1[curriculum agent]
    S -- A2A --> A2[calendar agent]
    S -- A2A --> A3[internship_faq agent]
    S -- A2A --> A4[internship_process agent]
    A1 & A2 & A3 & A4 --> L[(one local LLM server)]
```

**Agents** (one PDF each, own FAISS index):
- `curriculum`: course structure, modules, ECTS credits
- `calendar`: semester dates, holidays, exam periods
- `internship_faq`: common internship questions
- `internship_process`: step-by-step internship procedures

**How a question flows**

1. The supervisor reads each agent's A2A Agent Card (`/.well-known/agent-card.json`) and gives the descriptions to the LLM, which returns a plan: `{"calls": [{"agent": "calendar", "question": "..."}]}` with one or two calls.
2. An invalid plan gets one retry with the bad reply shown to the model, then falls back to the single-agent router (`router.py`). The trace records which path ran: `plan`, `retry` or `fallback`.
3. Each sub-question goes to its agent as an A2A message. The agent answers from its PDF and returns the answer as a text part and the page sources as a data part.
4. With two answers, the LLM merges them and keeps the page citations. An agent that is down is named in the answer, and the others still answer.

MCP and A2A sit side by side: `mcp_server.py` exposes the supervisor to MCP clients (agent to tool), while the supervisor talks to the specialists over A2A (agent to agent).

---

## Quickstart

Python 3.10+. A GPU is recommended.

```bash
pip install -r requirements.txt
```

**1. Start one OpenAI-compatible model server.** The four agent processes and the supervisor all send their chats to it, so the model is loaded once. Any server works, for example:

```bash
# vLLM (Linux/WSL)
vllm serve Qwen/Qwen2.5-3B-Instruct --port 8000
export LLM_BACKEND=openai LLM_MODEL=Qwen/Qwen2.5-3B-Instruct

# or Ollama (Windows/macOS/Linux)
ollama pull qwen2.5:3b
export LLM_BACKEND=openai LLM_MODEL=qwen2.5:3b OPENAI_BASE_URL=http://localhost:11434/v1
```

On Windows PowerShell set each variable with `$env:LLM_BACKEND="openai"` and so on, in every terminal you use below.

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
python main.py --trace "..."   # also print the plan, path, latency per agent call and sources
python main.py                 # interactive mode
```

Other modes:

```bash
python main.py --local "..."            # agents in-process, no A2A servers
python main.py --agent calendar "..."   # one agent, no supervisor
```

Without `LLM_BACKEND=openai` the model is loaded into the process with `transformers` from `../models/Qwen/Qwen2.5-3B-Instruct` (download it with `huggingface-cli download Qwen/Qwen2.5-3B-Instruct --local-dir ../models/Qwen/Qwen2.5-3B-Instruct`). That is fine with `--local`, but `a2a_server.py` would then load one copy per agent.

### MCP (Claude Desktop or any MCP client)

`mcp_server.py` exposes one tool, `ask_advisor(question)`, which returns the answer, the agents used and their sources. Start the model server and the A2A agents first, then add this to `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "study-advisor": {
      "command": "python",
      "args": ["C:/path/to/academic_advisor/mcp_server.py"],
      "env": {"LLM_BACKEND": "openai", "LLM_MODEL": "qwen2.5:3b", "OPENAI_BASE_URL": "http://localhost:11434/v1"}
    }
  }
}
```

---

## Evaluation

`eval/questions.jsonl` holds labelled questions written with an LLM (Claude) from the four PDFs, one JSON object per line:

```json
{"question": "...", "expected_agents": ["calendar"], "answerable": true}
```

The set: 28 single-agent questions (7 per agent), 8 that need two agents, and 4 that no PDF answers. The labels were written before the first run and not changed after.

```bash
python eval/run_eval.py --mode router
python eval/run_eval.py --mode supervisor
python eval/run_eval.py --mode supervisor --model qwen2.5:7b   # model comparison: one run per served model
```

Each run adds a row to [eval/results.md](eval/results.md) (routing accuracy on single-agent questions, exact set match on two-agent questions, plan-valid rate, unanswerable questions answered "not found", median latency) and saves every answer with its sources to `eval/out_<mode>_<model>.jsonl`.

### Results

_Pending: run the eval and paste the table from eval/results.md here._

---

## Limitations

- Four PDFs about one study program. This is a prototype, not a production or team system.
- Small local models (Qwen2.5 3B by default). Invalid plans fall back to the single-agent router.
- The eval questions and labels were written with an LLM (Claude) from the PDFs, not by independent annotators, n = 40. Each single-agent question asks for a fact that appears in only one PDF. Routing is scored by exact set match; answer quality was not scored by an LLM judge.
- Page numbers come from `PyPDFLoader` metadata, which counts from 0.

---

## Project structure

```
academic_advisor/
├── Data/               # the four source PDFs
├── indexes/            # FAISS indexes (built on first run, git-ignored)
├── eval/run_eval.py    # router vs supervisor eval, writes eval/results.md
├── a2a_server.py       # serves each agent over A2A (Agent Card + JSON-RPC)
├── agent.py            # one RAG agent per PDF (loader, chunker, retriever)
├── config.py           # models, LLM backend, agent list, A2A URLs
├── llm.py              # shared chat(): in-process transformers or an OpenAI-compatible server
├── main.py             # CLI: supervisor over A2A, --local, --trace, --agent
├── mcp_server.py       # MCP tool ask_advisor around the supervisor
├── router.py           # single-agent router (baseline and fallback)
├── supervisor.py       # plan, call agents over A2A, merge
└── test_supervisor.py  # self-check: python test_supervisor.py
```
