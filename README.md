# Multi-Agent Reasoning System

A multi-agent reasoning assistant (CLI + Streamlit web UI) built during my AI Research
Internship at Kinectrics (May–Sep 2025). A **Classifier** first labels each
task factual or procedural; then a **Planner**, a **Reasoner**, and a
**Critic** collaborate in an AutoGen group chat to break down the task,
solve it, and critique the answer, optionally grounded in an uploaded
document and in live web search. Everything runs locally through [Ollama](https://ollama.com);
no cloud API keys are needed.

![Research Assistant demo](assets/demo.gif)

*Demo (from the original project video): the Streamlit Research Assistant
classifying a question, generating a web-search query, scraping and
relevance-checking results, then answering from an uploaded document (RAG).*

![Live CLI run](assets/live-run.gif)

*Live run of the cleaned-up CLI on a small local model (llama3.2:1b demo
model; default config is llama3): Classifier → Planner → Reasoner → Critic.*

## What it does

- You type a task; the Classifier labels it **factual** or **procedural**,
  the Planner outlines steps, the Reasoner follows the plan, and the Critic
  evaluates the result (round-robin group chat, max 6 rounds; the chat ends
  as soon as the Critic approves, and continues for another Reasoner turn
  if the Critic rejects the answer).
- Optional **web search**: a SearchDecider agent judges whether fresh data is
  needed; if so, a QueryGenerator writes a Google query, a ResultAnalyzer
  picks the best result, the page is scraped, and a ContentAnalyzer checks
  it actually answers the question before it becomes context (up to 3
  attempts). Needs the optional dependencies below; skipped gracefully
  without them.
- Two front ends share the same agent modules: a **CLI** (`main.py`) and a
  **Streamlit "Research Assistant" web UI** (`app.py`) with a document-upload
  sidebar, chat input, live status lines (classification, search query,
  scraping, Critic evaluation) and the Critic verdict shown with each answer.
- Type `upload` (CLI) or use the sidebar (web UI) to load a **PDF, DOCX, TXT,
  or image** file. Text is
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
    U[User task / upload] --> CL[Classifier<br/>factual vs procedural]
    CL --> SD{SearchDecider<br/>fresh data needed?}
    SD -- yes, optional deps --> WS[QueryGenerator → Google search<br/>→ ResultAnalyzer → scrape<br/>→ ContentAnalyzer check]
    WS --> GC
    U --> FH[File handler<br/>PDF · DOCX · TXT · image]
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
    C -- approves --> OUT[Answer + Critic summary to user]
    C -- rejects --> R
    OUT --> MEM[memory_&lt;timestamp&gt;.json]
    GC -. local inference .-> OL[Ollama · llama3]
```

## Tech stack

- **Python**, **AutoGen** (`pyautogen`) for the multi-agent group chat
- **Ollama** serving `llama3` (reasoning) and `llava` (image description) locally
- **scikit-learn** TF-IDF + cosine similarity for chunk retrieval
- **sentence-transformers** (`all-MiniLM-L6-v2`) for relevance checking
- **PyPDF2**, **python-docx**, **PyMuPDF**, **Pillow** for document/image handling
- Optional: **ollama** client, **googlesearch-python**, **trafilatura**,
  **beautifulsoup4** for the web-search pipeline, and **Streamlit** for the
  web UI (the CLI does not need it)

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

3. (Optional) Enable the Classifier/search one-shot calls, web search and
   the Streamlit web UI:

   ```bash
   pip install -r requirements-optional.txt
   ```

   Without these, the app still runs: classification and web search are
   skipped with a message, and the Planner/Reasoner/Critic chat proceeds.

## Usage

### Web UI (Streamlit)

```bash
pip install -r requirements.txt -r requirements-optional.txt
streamlit run app.py
```

Open the local URL Streamlit prints. Upload a PDF/DOCX/TXT document in the
sidebar, click **Process Document**, then ask questions in the chat input.
**Clear Memory** resets the conversation and uploaded document. If Ollama
is not running, the UI shows a setup hint instead of crashing.

### CLI

```bash
python main.py
```

- Type any task or question and press Enter.
- Type `upload`, then enter the full path to a PDF/DOCX/TXT/image file, then
  ask questions about it.
- Type `exit` to quit; the session is saved to `memory_<timestamp>.json`.

## Project structure

```
main.py                  CLI loop, session memory
app.py                   Streamlit "Research Assistant" web UI
agents/
  group_chat.py          Shared Planner/Reasoner/Critic wiring, Critic-
                         approval termination, summary extraction
  config.py              Ollama/llama3 LLM configuration
  classifier.py          Classifier agent (factual vs procedural)
  search_agents.py       SearchDecider / QueryGenerator / ResultAnalyzer /
                         ContentAnalyzer agents
  web_search.py          Google search + scraping pipeline (optional deps)
  ollama_chat.py         Lazy one-shot Ollama chat helper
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

51 tests cover chunking, TF-IDF retrieval ordering and edge cases, text
extraction (including PDF pages with no extractable text), agent factory
prompts (including Classifier and the four search agents), classification
parsing, search-pipeline decisions with injected fake chat replies,
missing-optional-dependency degradation, upload error handling, Critic-
approval termination (approval ends the chat, rejection continues it),
summary extraction (Critic verdict, not the original task), and Streamlit
app import-safety/pipeline wiring. Heavy dependencies (AutoGen,
sentence-transformers, PyMuPDF, Streamlit) are stubbed in
`tests/conftest.py`, so the suite runs without Ollama, network access, or
model downloads:

```bash
pip install pytest scikit-learn PyPDF2 python-docx numpy
python -m pytest tests/ -q   # 51 passed
```

## Limitations

- Requires local Ollama with `llama3` (and `llava` for images); answer
  quality and speed depend on the local model and hardware.
- Retrieval is TF-IDF over a single uploaded document, not a persistent
  vector store.
- Web search depends on Google result scraping via `googlesearch-python`,
  which can be rate-limited or blocked; failures degrade to no web context.
- The Classifier and search agents make one-shot local-model calls, so
  their decisions are only as reliable as the local `llama3` model.

## Context

Built by Tarunsai Chukkala as internship project work (AI Research Intern,
Multi-Agent Reasoning Systems, Kinectrics, 2025), exploring how role-specialized
local LLM agents plus document grounding handle reasoning tasks.
