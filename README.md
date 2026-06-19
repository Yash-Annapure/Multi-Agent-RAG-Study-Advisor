# Academic Advisor

A local multi-agent RAG chatbot that answers student questions about the ADSAI program. It routes each question to the right agent based on the topic, and each agent answers using only its own PDF document.

**Agents:**
- `curriculum` — course structure, modules, ECTS credits
- `calendar` — semester dates, holidays, exam periods
- `internship_faq` — common internship questions
- `internship_process` — step-by-step internship procedures

Everything runs locally — no API key needed.

---

## Requirements

- Python 3.10+
- ~6 GB of free disk space for the LLM model
- A GPU is recommended but not required (CPU will be slow)

---

## Setup

### 1. Clone the repo

```bash
git clone <repo-url>
cd academic_advisor
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the LLM model

The project uses **Qwen2.5-3B-Instruct** by default. The model should be placed at:

```
../models/Qwen/Qwen2.5-3B-Instruct/
```

That is, one level above the project folder. You can download it with:

```bash
pip install huggingface_hub
huggingface-cli download Qwen/Qwen2.5-3B-Instruct --local-dir ../models/Qwen/Qwen2.5-3B-Instruct
```

> To use a different model, edit `LLM_MODEL` in [config.py](config.py).

---

## Running

### Interactive mode

```bash
python main.py
```

Type your question and press Enter. Type `quit` to exit.

### One-shot question

```bash
python main.py "When does the exam period start?"
```

### Force a specific agent (skip the router)

```bash
python main.py --agent calendar "When does the exam period start?"
```

Available agent names: `curriculum`, `calendar`, `internship_faq`, `internship_process`

---

## First run

On the first run, the system will build a FAISS vector index for each PDF. This takes a minute or two. The indexes are cached in the `indexes/` folder so subsequent runs are fast.

---

## Project structure

```
academic_advisor/
├── Data/                  # PDF source documents
├── indexes/               # Auto-generated FAISS indexes (created on first run)
├── agent.py               # RAG agent (PDF loader, chunker, retriever)
├── config.py              # Model names, paths, chunking settings
├── llm.py                 # Shared LLM loader and chat helper
├── router.py              # Routes questions to the right agent
├── main.py                # Entry point (CLI + interactive loop)
└── requirements.txt
```
