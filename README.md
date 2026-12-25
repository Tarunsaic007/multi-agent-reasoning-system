# Multi-Agent Reasoning System

A command-line multi-agent reasoning assistant built during my AI Research
Internship at Kinectrics (May–Sep 2025). Three LLM agents — a **Planner**, a
**Reasoner**, and a **Critic** — collaborate in an AutoGen group chat to break
down a task, solve it, and critique the answer, optionally grounded in an
uploaded document. Everything runs locally through [Ollama](https://ollama.com);
no cloud API keys are needed.

## What it does

- You type a task; the Planner outlines steps, the Reasoner follows the plan,
  and the Critic evaluates the result (round-robin group chat, max 6 rounds).
- Type `upload` to load a **PDF, DOCX, TXT, or image** file. Text is
  extracted, embedded images are pulled out and described with the LLaVA
  vision model, and the combined content becomes context for your questions.
- For follow-up questions, relevant chunks of the uploaded document are
  retrieved with TF-IDF and checked for semantic relevance with a
  sentence-transformer (`all-MiniLM-L6-v2`, similarity threshold 0.6). If the
  retrieved context is not relevant, the agents fall back to the LLM alone.
- Each session's conversation is saved to `memory_<timestamp>.json`.

## Architecture

```mermaid
flowchart TD
    U[User task / upload] --> FH[File handler<br/>PDF · DOCX · TXT · image]
    FH --> TXT[Text extraction<br/>PyPDF2 · python-docx]
    FH --> IMG[Image extraction +<br/>LLaVA descriptions]
    TXT --> CTX[Uploaded context]
    IMG --> CTX
    CTX --> RAG[TF-IDF retrieval top-3<br/>+ MiniLM relevance check]
    U --> GC[AutoGen GroupChat<br/>round-robin, max 6 rounds]
    RAG --> GC
    GC --> P[Planner<br/>breaks task into steps]
    P --> R[Reasoner<br/>solves following the plan]
    R --> C[Critic<br/>evaluates / corrects]
    C --> OUT[Summary to user]
    OUT --> MEM[memory_&lt;timestamp&gt;.json]
    GC -. local inference .-> OL[Ollama · llama3]
```

## Tech stack

- **Python**, **AutoGen** (`pyautogen`) for the multi-agent group chat
- **Ollama** serving `llama3` (reasoning) and `llava` (image description) locally
- **scikit-learn** TF-IDF + cosine similarity for chunk retrieval
- **sentence-transformers** (`all-MiniLM-L6-v2`) for relevance checking
- **PyPDF2**, **python-docx**, **PyMuPDF**, **Pillow** for document/image handling

## Setup

1. Install [Ollama](https://ollama.com) and pull the models:

   ```bash
   ollama pull llama3
   ollama pull llava
   ```

2. Install Python dependencies:

   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

## Usage

```bash
python main.py
```

- Type any task or question and press Enter.
- Type `upload`, then enter the full path to a PDF/DOCX/TXT/image file, then
  ask questions about it.
- Type `exit` to quit; the session is saved to `memory_<timestamp>.json`.

## Project structure

```
main.py                  CLI loop, group-chat wiring, session memory
agents/
  config.py              Ollama/llama3 LLM configuration
  planner.py             Planner agent factory
  reasoner.py            Reasoner agent factory
  critic.py              Critic agent factory
  file_handler.py        Upload handling (text + image descriptions)
  images_utils.py        PDF/DOCX image extraction, LLaVA calls
  rag_utils.py           Chunking, TF-IDF retrieval, relevance check
  utils.py               PDF/DOCX/TXT text extraction
tests/                   pytest suite (no Ollama/model download needed)
```

## Tests

16 tests cover chunking, TF-IDF retrieval ordering and edge cases, text
extraction (including PDF pages with no extractable text), agent factory
prompts, and upload error handling. Heavy dependencies (AutoGen,
sentence-transformers, PyMuPDF) are stubbed in `tests/conftest.py`, so the
suite runs without Ollama or model downloads:

```bash
pip install pytest scikit-learn PyPDF2 python-docx numpy
python -m pytest tests/ -q   # 16 passed
```

## Limitations

- CLI only — no web UI or API.
- Requires local Ollama with `llama3` (and `llava` for images); answer
  quality and speed depend on the local model and hardware.
- Retrieval is TF-IDF over a single uploaded document, not a persistent
  vector store.
- The agent roster in this codebase is Planner, Reasoner, and Critic.

## Context

Built by Tarunsai Chukkala as internship project work (AI Research Intern,
Multi-Agent Reasoning Systems, Kinectrics, 2025), exploring how role-specialized
local LLM agents plus document grounding handle reasoning tasks.
